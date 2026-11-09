"""Native-grid tissue-label import, comparison and review primitives."""

from pathlib import Path
import hashlib, itertools, json, math, os, tempfile
import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
from nibabel.processing import resample_from_to

CONNECTIVITY = ndi.generate_binary_structure(3, 1)


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(value, indent=2, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
        stage = Path(stream.name)
    try:
        os.replace(stage, path)
    finally:
        stage.unlink(missing_ok=True)


def validate_image(image, label=False, *, selected_form=None):
    if (
        not isinstance(image, (nib.Nifti1Image, nib.Nifti2Image))
        or len(image.shape) != 3
        or any(s < 3 for s in image.shape)
    ):
        raise ValueError(
            "A single-file3D NIfTI with at least3 voxels per axis is required"
        )
    if image.header.get_xyzt_units()[0] != "mm":
        raise ValueError("Millimeter spatial units are required")
    if not int(image.header["qform_code"]) and not int(image.header["sform_code"]):
        raise ValueError("Explicit coded spatial geometry is required")
    if selected_form not in [None, "qform", "sform"]:
        raise ValueError("Unknown geometry policy")
    if selected_form:
        chosen, code = getattr(image, "get_" + selected_form)(coded=True)
        if not code:
            raise ValueError("Selected spatial form is not coded")
        affine = np.asarray(chosen)
    else:
        affine = np.asarray(image.affine)
    if not np.isfinite(affine).all() or abs(np.linalg.det(affine[:3, :3])) < 1e-12:
        raise ValueError("Finite nonsingular image geometry is required")
    steps = nib.affines.voxel_sizes(affine)
    if not np.isfinite(steps).all() or np.any(steps <= 0):
        raise ValueError("Positive physical voxel spacing required")
    unit = affine[:3, :3] / steps
    if not np.allclose(unit.T @ unit, np.eye(3), atol=1e-4, rtol=0):
        raise ValueError("Sheared grids require explicit geometry correction")
    q, qc = image.get_qform(coded=True)
    s, sc = image.get_sform(coded=True)
    limit = min(0.01, float(steps.min()) * 0.01)
    if selected_form is None and qc and sc and corner_error(q, s, image.shape) > limit:
        raise ValueError("Coded qform and sform disagree")
    data = np.asanyarray(image.dataobj)
    if (
        not np.issubdtype(data.dtype, np.number)
        or np.iscomplexobj(data)
        or not np.isfinite(data).all()
    ):
        raise ValueError("Finite real image values required")
    if label and (
        data.min() < 0 or data.max() > 65535 or np.any(data != np.rint(data))
    ):
        raise ValueError("Labels must be integer-valued in0..65535")
    return data


def corners(shape):
    return np.array(list(itertools.product(*[(0, n - 1) for n in shape])), dtype=float)


def corner_error(left, right, shape):
    return float(
        np.linalg.norm(
            nib.affines.apply_affine(left, corners(shape))
            - nib.affines.apply_affine(right, corners(shape)),
            axis=1,
        ).max()
    )


def validate_schema(schema):
    if (
        not isinstance(schema, dict)
        or not isinstance(schema.get("labels"), list)
        or not schema["labels"]
    ):
        raise ValueError("Schema must contain a nonempty labels list")
    seen = set()
    names = set()
    for row in schema["labels"]:
        identifier = row.get("id")
        name = row.get("name")
        if (
            type(identifier) is not int
            or not 1 <= identifier <= 65535
            or identifier in seen
        ):
            raise ValueError("Positive unique integer label IDs required")
        if (
            not isinstance(name, str)
            or not name.strip()
            or any(c in name for c in "\r\n\x00")
            or name in names
        ):
            raise ValueError("Unique nonempty single-line label names required")
        for field in ["rgba", "display_rgba"]:
            if field not in row and field == "display_rgba":
                continue
            value = row.get(field)
            if (
                not isinstance(value, list)
                or len(value) != 4
                or any(
                    isinstance(v, bool)
                    or not isinstance(v, (int, float))
                    or not math.isfinite(v)
                    or not 0 <= v <= 1
                    for v in value
                )
            ):
                raise ValueError("Finite RGBA values in0..1 required")
        seen.add(identifier)
        names.add(name)
    groups = schema.get("groups", {})
    if not isinstance(groups, dict):
        raise ValueError("Schema groups must be a dictionary")
    for name, ids in groups.items():
        if (
            not isinstance(name, str)
            or not name.strip()
            or any(c in name for c in "\r\n\x00")
            or not isinstance(ids, list)
            or any(type(k) is not int or k not in seen for k in ids)
        ):
            raise ValueError("Schema group IDs must refer to declared labels")
    return seen


def align_labels(
    label_image, mri_image, allowed_ids, allow_resampling=False, *, allow_empty=False
):
    original = validate_image(label_image, label=True)
    validate_image(mri_image)
    original_ids, original_counts = np.unique(original, return_counts=True)
    observed = set(int(x) for x in original_ids)
    if observed == {0} and not allow_empty:
        raise ValueError("Reference labels must contain foreground")
    if not observed.issubset({0} | set(allowed_ids)):
        raise ValueError(
            "Unknown labels: " + str(sorted(observed - ({0} | set(allowed_ids))))
        )
    limit = min(0.01, 0.01 * float(nib.affines.voxel_sizes(mri_image.affine).min()))
    exact_shape = label_image.shape == mri_image.shape
    direct = (
        corner_error(label_image.affine, mri_image.affine, mri_image.shape)
        if exact_shape
        else None
    )
    audit = dict(
        original_shape=list(label_image.shape),
        target_shape=list(mri_image.shape),
        original_affine=label_image.affine.tolist(),
        target_affine=mri_image.affine.tolist(),
        corner_rounding_tolerance_mm=limit,
        original_labels=sorted(observed),
        MRI_resampled=False,
        label_values_reclassified=False,
    )
    if exact_shape and direct <= limit:
        output = original
        audit.update(
            method="same_grid"
            if np.array_equal(label_image.affine, mri_image.affine)
            else "same_voxel_grid_header_rounding",
            maximum_corner_displacement_mm=direct,
            interpolation=False,
        )
    else:
        orientation = nib.orientations.ornt_transform(
            nib.orientations.io_orientation(label_image.affine),
            nib.orientations.io_orientation(mri_image.affine),
        )
        reordered = nib.orientations.apply_orientation(original, orientation)
        reordered_affine = label_image.affine @ nib.orientations.inv_ornt_aff(
            orientation, label_image.shape
        )
        error = (
            corner_error(reordered_affine, mri_image.affine, mri_image.shape)
            if reordered.shape == mri_image.shape
            else None
        )
        if error is not None and error <= limit:
            output = reordered
            audit.update(
                method="axis_permutation_and_reflection",
                orientation=orientation.tolist(),
                maximum_corner_displacement_mm=error,
                interpolation=False,
            )
        elif allow_resampling:
            output = np.asanyarray(
                resample_from_to(
                    label_image,
                    (mri_image.shape, mri_image.affine),
                    order=0,
                    mode="constant",
                    cval=0,
                ).dataobj
            )
            audit.update(
                method="explicit_nearest_neighbor_labels_only",
                interpolation=True,
                transform_target_voxel_to_source_voxel=(
                    np.linalg.inv(label_image.affine) @ mri_image.affine
                ).tolist(),
                maximum_corner_displacement_mm=error,
            )
        else:
            raise ValueError(
                "Label and MRI physical grids differ; no automatic registration or resampling. Align externally or explicitly allow nearest-neighbor mapping for already registered labels."
            )
    if not np.isin(output, [0, *allowed_ids]).all():
        raise ValueError("Label mapping produced unexpected values")
    mapped_ids, mapped_counts = np.unique(output, return_counts=True)
    audit.update(
        source_label_voxel_counts={
            str(int(k)): int(n) for k, n in zip(original_ids, original_counts)
        },
        mapped_label_voxel_counts={
            str(int(k)): int(n) for k, n in zip(mapped_ids, mapped_counts)
        },
    )
    return np.ascontiguousarray(output, dtype=np.uint16), audit


def forms_equal(left, right):
    for name in ["qform", "sform"]:
        a, c = getattr(left, "get_" + name)(coded=True)
        b, d = getattr(right, "get_" + name)(coded=True)
        if (
            int(c) != int(d)
            or (a is None) != (b is None)
            or (a is not None and not np.array_equal(a, b))
        ):
            return False
    return True


def copy_geometry_header(output, source):
    """Copy coded geometry fields without recomputing double-precision quaternions."""
    for field in [
        "qform_code",
        "sform_code",
        "quatern_b",
        "quatern_c",
        "quatern_d",
        "qoffset_x",
        "qoffset_y",
        "qoffset_z",
        "srow_x",
        "srow_y",
        "srow_z",
        "pixdim",
    ]:
        output.header[field] = source.header[field]


def save_native_labels(values, mri_image, path):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    if (
        values.shape != mri_image.shape
        or not np.isfinite(values).all()
        or values.min() < 0
        or values.max() > 65535
        or np.any(values != np.rint(values))
    ):
        raise ValueError("Valid integer labels on the MRI grid are required")
    dtype = np.uint8 if values.max() <= 255 else np.uint16
    header = mri_image.header.copy()
    header.set_data_dtype(dtype)
    header.set_slope_inter(1, 0)
    header.set_intent("label")
    out = mri_image.__class__(values.astype(dtype), mri_image.affine, header)
    copy_geometry_header(out, mri_image)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".label-") as folder:
        staged = Path(folder) / path.name
        nib.save(out, staged)
        check = nib.load(staged)
        if (
            check.__class__ is not mri_image.__class__
            or not np.array_equal(check.affine, mri_image.affine)
            or not forms_equal(check, mri_image)
            or not np.array_equal(np.asanyarray(check.dataobj), values)
        ):
            raise ValueError("Exact native label roundtrip failed")
        os.link(staged, path)


def save_native_mri_values(image, path):
    """Write physical source intensities at their original interpreted precision."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    values = validate_image(image)
    header = image.header.copy()
    header.set_data_dtype(values.dtype)
    output = image.__class__(values, image.affine, header)
    copy_geometry_header(output, image)
    output.header.set_slope_inter(1.0, 0.0)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".MRI-values-") as folder:
        staged = Path(folder) / path.name
        nib.save(output, staged)
        check = nib.load(staged)
        if (
            not np.array_equal(np.asanyarray(check.dataobj), values)
            or not forms_equal(check, image)
            or not np.array_equal(check.affine, image.affine)
        ):
            raise ValueError(
                "Source MRI physical-value copy changed values or geometry"
            )
        os.link(staged, path)
    return dict(
        source_storage_dtype=str(image.get_data_dtype()),
        physical_values_dtype=str(values.dtype),
        source_scaling_slope=float(getattr(image.dataobj, "slope", 1.0)),
        source_scaling_intercept=float(getattr(image.dataobj, "inter", 0.0)),
        source_values_exact=True,
        source_geometry_exact=True,
        source_file_unchanged=True,
        spatial_resampling=False,
    )


def assess(labels, uniform, affine, schema):
    if labels.shape != uniform.shape or uniform.dtype != np.bool_ or not uniform.any():
        raise ValueError("Nonempty boolean Uniform on the tissue grid required")
    components = ndi.label(uniform, structure=CONNECTIVITY)[1]
    holes = int((ndi.binary_fill_holes(uniform) & ~uniform).sum())
    if components != 1 or holes:
        raise ValueError("Uniform must be one6-connected solid component")
    labelled = labels > 0
    envelope = ndi.binary_fill_holes(labelled)
    missing = labelled & ~uniform
    unlabelled = uniform & ~labelled
    voxel_ml = float(abs(np.linalg.det(affine[:3, :3])) / 1000)
    counts = np.bincount(
        labels.ravel(), minlength=max(row["id"] for row in schema["labels"]) + 1
    )
    excluded = np.bincount(labels[~uniform].ravel(), minlength=len(counts))
    present = [row["id"] for row in schema["labels"] if counts[row["id"]] > 0]
    centers = (
        dict(zip(present, ndi.center_of_mass(labelled, labels, present)))
        if present
        else {}
    )
    rows = []
    for row in schema["labels"]:
        count = int(counts[row["id"]])
        outside = int(excluded[row["id"]])
        rows.append(
            dict(
                id=row["id"],
                name=row["name"],
                voxels=count,
                volume_ml=count * voxel_ml,
                voxels_inside_uniform=count - outside,
                voxels_outside_uniform=outside,
                uniform_coverage_fraction=(count - outside) / count if count else None,
                center_RAS_mm=nib.affines.apply_affine(
                    affine, centers[row["id"]]
                ).tolist()
                if count
                else None,
                metric_role="Coverage by binary Uniform, not tissue classification accuracy",
            )
        )
    stats = dict(
        labelled_voxels=int(labelled.sum()),
        filled_reference_envelope_voxels=int(envelope.sum()),
        reference_enclosure_fill_voxels=int((envelope & ~labelled).sum()),
        uniform_voxels=int(uniform.sum()),
        labelled_outside_uniform_voxels=int(missing.sum()),
        unlabelled_inside_uniform_voxels=int(unlabelled.sum()),
        uniform_components=int(components),
        uniform_enclosed3D_cavity_voxels=holes,
        voxel_volume_ml=voxel_ml,
        internal_air_included_in_head=True,
        reference_labels_clipped_or_relabelled=False,
        anatomical_truth_established=False,
    )
    return (
        rows,
        stats,
        dict(
            reference_envelope=envelope,
            labelled_outside_uniform=missing,
            unlabelled_inside_uniform=unlabelled,
        ),
    )


def review_findings(mask, affine, kind, maximum=12):
    components, count = ndi.label(mask, structure=CONNECTIVITY)
    if not count:
        return []
    sizes = np.bincount(components.ravel())
    sizes[0] = 0
    ids = np.argsort(sizes[1:], kind="stable")[-maximum:][::-1] + 1
    centers = ndi.center_of_mass(mask, components, ids)
    boxes = ndi.find_objects(components)
    return [
        dict(
            kind=kind,
            voxels=int(sizes[k]),
            center_voxel=[float(x) for x in center],
            center_RAS_mm=nib.affines.apply_affine(affine, center).tolist(),
            bounds_voxel=[[int(s.start), int(s.stop)] for s in boxes[k - 1]],
        )
        for k, center in zip(ids, centers)
    ]


def verify_case(directory):
    root = Path(directory)
    manifest = json.loads((root / "case.json").read_text())
    if manifest.get("status") != "complete":
        raise ValueError("Case is incomplete")
    for relative, digest in manifest["sha256"].items():
        path = root / relative
        if (
            path.resolve().is_relative_to(root.resolve()) is False
            or not path.is_file()
            or sha256(path) != digest
        ):
            raise ValueError("Case artifact changed or missing: " + relative)
    return manifest
