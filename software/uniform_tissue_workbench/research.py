"""Opt-in, immutable research analyses. Never called by the default pipeline."""

from pathlib import Path
import csv, hashlib, html, io, json, os, shutil, tempfile, time
import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
from .core import validate_image, sha256, json_write, save_native_labels, forms_equal

FORMAT = "auto-uniform-research-v1"
SCHEMAS = {"forknet14": "forknet15_labels.json", "grace11": "grace11_labels.json"}


def check_output_location(paths, output):
    markers = (
        "anatomy.json",
        "prediction.json",
        "case.json",
        "pipeline.json",
        "regions.json",
        "review.json",
        "research.json",
    )
    for path in paths:
        path = Path(path).resolve()
        if path.is_relative_to(output):
            raise ValueError("Output cannot contain source inputs")
        for parent in path.parents:
            if output.is_relative_to(parent) and any(
                (parent / name).is_file() for name in markers
            ):
                raise ValueError(
                    "New analysis outputs must remain outside the frozen input case"
                )


def labels_for(schema):
    if schema == "binary":
        return [dict(id=1, name="Positive_mask")]
    if schema not in SCHEMAS:
        raise ValueError("Select forknet14, grace11 or binary explicitly")
    rows = json.loads(Path(__file__).with_name(SCHEMAS[schema]).read_text())["labels"]
    return [r for r in rows if not (schema == "forknet14" and r["id"] == 13)]


def _grid(image, other):
    if other.header.get_xyzt_units()[0] != "mm":
        raise ValueError(
            "Millimeter spatial units are required for all research inputs"
        )
    if (
        other.shape[:3] != image.shape
        or not np.array_equal(other.affine, image.affine)
        or not forms_equal(other, image)
    ):
        raise ValueError(
            "Exact native MRI geometry required; align and review inputs before comparison"
        )


def _label(values, schema):
    if (
        values.ndim != 3
        or not np.isin(values, [0, *[r["id"] for r in labels_for(schema)]]).all()
    ):
        raise ValueError("Unknown or noninteger labels for " + schema)


def _binary(values):
    if values.ndim != 3 or not np.isin(values, [0, 1]).all():
        raise ValueError("Native binary mask required")
    return values.astype(bool)


def _ml(image):
    return abs(float(np.linalg.det(image.affine[:3, :3]))) / 1000


def _valid_provenance_value(key, value):
    if not isinstance(value, str) or not value.strip() or len(value) > 500:
        return False
    return (
        not key.endswith("_sha256")
        or len(value) == 64
        and all(c in "0123456789abcdef" for c in value)
    )


def qc(values, uniform, image, schema, regions=None):
    _label(values, schema)
    u = _binary(uniform)
    boundary = np.zeros(values.shape, bool)
    for axis in range(3):
        for end in [0, -1]:
            sl = [slice(None)] * 3
            sl[axis] = end
            boundary[tuple(sl)] = True
    flags = np.zeros(values.shape, np.uint8)
    flags[(values > 0) & ~u] |= 1
    flags[(values == 0) & u] |= 2
    flags[(values > 0) & boundary] |= 4
    laterality = None
    if regions is not None:
        from .region_metrics import checked_labels, SCHEMA

        checked_labels(regions, image)
        laterality = {
            side: np.isin(
                regions,
                [r["id"] for r in SCHEMA["labels"] if r.get("hemisphere") == side],
            )
            for side in ["left", "right"]
        }
        if schema == "forknet14":
            cerebral = np.isin(regions, [2, 41]) | (
                (regions >= 1000) & (regions < 3000)
            )
            cerebellar = np.isin(regions, [7, 8, 46, 47])
            flags[
                (np.isin(values, [6, 7]) & cerebellar)
                | (np.isin(values, [8, 9]) & cerebral)
            ] |= 16
    rows = []
    locations = []
    ml = _ml(image)
    for definition in labels_for(schema):
        k = definition["id"]
        mask = values == k
        cc, n = ndi.label(mask, structure=np.ones((3, 3, 3), bool))
        counts = np.bincount(cc.ravel(), minlength=n + 1)
        counts[0] = 0
        holes = ndi.binary_fill_holes(mask) & ~mask
        if n:
            small = np.flatnonzero((counts > 0) & (counts < 10))
            flags[np.isin(cc, small)] |= 8
        brain_ids = [6, 7, 8, 9] if schema == "forknet14" else [1, 2]
        sides = (
            {
                side: int(np.count_nonzero(mask & laterality[side]))
                for side in ["left", "right"]
            }
            if laterality is not None and k in brain_ids
            else None
        )
        side_total = sum(sides.values()) if sides is not None else 0
        rows.append(
            dict(
                id=k,
                name=definition["name"],
                voxels=int(mask.sum()),
                volume_ml=int(mask.sum()) * ml,
                inside_head_voxels=int(np.count_nonzero(mask & u)),
                outside_head_voxels=int(np.count_nonzero(mask & ~u)),
                components_26=int(n),
                largest_component_voxels=int(counts.max()),
                components_below_10_voxels=int(
                    np.count_nonzero((counts > 0) & (counts < 10))
                ),
                enclosed_complement_voxels=int(holes.sum()),
                FOV_boundary_voxels=int(np.count_nonzero(mask & boundary)),
                absent=not bool(mask.any()),
                left_atlas_overlap_voxels=sides["left"] if sides else None,
                right_atlas_overlap_voxels=sides["right"] if sides else None,
                left_minus_right_percent=100
                * (sides["left"] - sides["right"])
                / side_total
                if side_total
                else None,
                atlas_overlap_fraction=side_total / int(mask.sum())
                if sides is not None and mask.any()
                else None,
            )
        )
        review = mask & (flags > 0)
        if review.any():
            points = np.argwhere(review)
            center = points[
                np.argmin(np.sum((points - points.mean(axis=0)) ** 2, axis=1))
            ]
            locations.append(
                dict(
                    tissue_id=k,
                    voxels=len(points),
                    RAS_mm=nib.affines.apply_affine(image.affine, center).tolist(),
                )
            )
    return dict(
        rows=rows,
        review_locations=locations,
        foreground_voxels=int(u.sum()),
        unclassified_foreground_voxels=int(np.count_nonzero(u & (values == 0))),
        flags={
            "1": "Label outside head",
            "2": "Unknown foreground",
            "4": "Field-of-view contact",
            "8": "Small component",
            "16": "Cerebral/cerebellar compartment disagreement",
        },
        independent_atlas_laterality_available=regions is not None,
        laterality_and_compartment_predictions_are_not_ground_truth=True,
        interpretation="Topology, absence and size are review signals, not verified mistakes. Anatomical cavities and small structures can be legitimate.",
        automatic_corrections=False,
        anatomical_accuracy_established=False,
    ), {"qc_flags": flags}


def _crosswalk(a, b):
    if a == b:
        return [
            dict(name=r["name"], a=[r["id"]], b=[r["id"]], scope="same_declared_schema")
            for r in labels_for(a)
        ]
    if {a, b} != {"forknet14", "grace11"}:
        raise ValueError("No declared crosswalk for these schemas")
    # Candidate correspondences only; GRACE eyes and ForkNet vitreous are not equivalent.
    rows = [
        ("White_matter", [6, 8], [1], "scope_mismatch"),
        ("Grey_matter", [7, 9], [2], "scope_mismatch"),
        ("CSF", [10], [4], "name_correspondence"),
        ("Blood_vessels", [15], [6], "name_correspondence"),
        ("Cancellous_bone", [5], [7], "name_correspondence"),
        ("Cortical_bone", [4], [8], "name_correspondence"),
        ("Skin", [1], [9], "name_correspondence"),
        ("Fat", [2], [10], "name_correspondence"),
        ("Muscle", [3], [11], "name_correspondence"),
        ("Eyes_vs_vitreous", [12], [3], "scope_mismatch"),
    ]
    return [
        dict(
            name=n,
            a=x if a == "forknet14" else y,
            b=y if b == "grace11" else x,
            scope=s,
        )
        for n, x, y, s in rows
    ]


def compare(a, b, image, schema_a, schema_b):
    _label(a, schema_a)
    _label(b, schema_b)
    ml = _ml(image)
    rows = []
    maps = {}
    crosswalk = _crosswalk(schema_a, schema_b)
    for row in crosswalk:
        x = np.isin(a, row["a"])
        y = np.isin(b, row["b"])
        nx = int(x.sum())
        ny = int(y.sum())
        both = int(np.count_nonzero(x & y))
        union = nx + ny - both
        rows.append(
            dict(
                **row,
                voxels_a=nx,
                voxels_b=ny,
                volume_a_ml=nx * ml,
                volume_b_ml=ny * ml,
                volume_b_minus_a_ml=(ny - nx) * ml,
                intersection_voxels=both,
                dice=2 * both / (nx + ny) if nx + ny else None,
                jaccard=both / union if union else None,
                status="both_empty" if nx + ny == 0 else "compared",
            )
        )
        difference = np.zeros(a.shape, np.uint8)
        difference[x & y] = 1
        difference[x & ~y] = 2
        difference[~x & y] = 3
        maps["comparison_" + row["name"]] = difference
    if schema_a == schema_b:
        maps["disagreement"] = (a != b).astype(np.uint8)
    return dict(
        rows=rows,
        schema_a=schema_a,
        schema_b=schema_b,
        whole_native_FOV=True,
        map_codes={
            "0": "Neither candidate class",
            "1": "Agreement",
            "2": "A only",
            "3": "B only",
        },
        unpaired_a=[
            r["id"]
            for r in labels_for(schema_a)
            if r["id"] not in sum([v["a"] for v in crosswalk], [])
        ],
        unpaired_b=[
            r["id"]
            for r in labels_for(schema_b)
            if r["id"] not in sum([v["b"] for v in crosswalk], [])
        ],
        accuracy_measured=False,
        reference_ground_truth_supplied=False,
        interpretation="Inter-method agreement only. Scope differences remain explicit. Empty classes receive null scores; no cross-ontology global Dice.",
    ), maps


def lesions(values, uniform, lesion, image, schema, assumption):
    if schema not in ["forknet14", "grace11"]:
        raise ValueError("A declared ForkNet or GRACE tissue model is required")
    _label(values, schema)
    u = _binary(uniform)
    wmh = _binary(lesion)
    if assumption not in ["separate_candidate", "csf_proxy"]:
        raise ValueError("Explicit lesion-model assumption required")
    csf = 10 if schema == "forknet14" else 4
    selected = wmh & u
    model = values.astype(np.uint8, copy=True)
    model[selected] = 16 if assumption == "separate_candidate" else csf
    rows = [
        dict(
            id=r["id"],
            name=r["name"],
            overlap_voxels=int(np.count_nonzero(wmh & (values == r["id"]))),
            overlap_volume_ml=int(np.count_nonzero(wmh & (values == r["id"])))
            * _ml(image),
        )
        for r in [dict(id=0, name="Zero_or_unknown"), *labels_for(schema)]
    ]
    return dict(
        rows=rows,
        assumption=assumption,
        lesion_model_label=16 if assumption == "separate_candidate" else csf,
        mapped_T1_candidate_voxels=int(wmh.sum()),
        mapped_T1_candidate_volume_ml=int(wmh.sum()) * _ml(image),
        candidate_voxels_outside_head=int(np.count_nonzero(wmh & ~u)),
        model_replaced_voxels=int(selected.sum()),
        original_segmentation_changed=False,
        native_FLAIR_burden_not_recomputed=True,
        interpretation="Separate simulation assumption. Lesion candidates are not verified tissue identities. Mapped T1 counts are distinct from native FLAIR burden.",
    ), {"lesion_model": model, "modeled_candidates": selected.astype(np.uint8)}


def fields(
    nonlesion, lesion, roi, image, metadata, valid_a=None, valid_b=None, exclude=None
):
    if (
        metadata.get("format") != "auto-uniform-field-pair-v1"
        or metadata.get("quantity") != "current_density"
        or metadata.get("units") != "A/m^2"
    ):
        raise ValueError(
            "Current-density pair metadata with explicit A/m^2 units required; electric-field data cannot be substituted"
        )
    for key in [
        "MRI_sha256",
        "montage_sha256",
        "electrode_geometry_sha256",
        "boundary_conditions_sha256",
        "solver",
        "solver_version",
    ]:
        a = metadata.get("nonlesion", {}).get(key)
        b = metadata.get("lesion", {}).get(key)
        if not _valid_provenance_value(key, a) or a != b:
            raise ValueError(
                "Paired simulation provenance differs or is missing: " + key
            )
    if metadata.get("comparison_assumption") != "lesion_model_only":
        raise ValueError("Declare that only the lesion model differs")
    if isinstance(roi, dict):
        regions = {str(k): _binary(v) for k, v in roi.items()}
    else:
        if (
            roi.ndim != 3
            or not np.isfinite(roi).all()
            or np.any(roi < 0)
            or not np.equal(roi, np.floor(roi)).all()
            or roi.max() > 65535
        ):
            raise ValueError("Integer ROI labels 0..65535 required")
        regions = {str(int(k)): roi == k for k in np.unique(roi) if k != 0}
    if not regions:
        raise ValueError("At least one nonempty anatomical ROI definition required")

    def magnitude(value):
        if value.dtype.kind not in "fiu":
            raise ValueError("Real numeric current-density maps required")
        if value.ndim == 5 and value.shape[-2:] == (1, 3):
            value = value[..., 0, :]
        if value.ndim == 4 and value.shape[-1] == 3:
            if metadata.get("vector_basis") != "RAS":
                raise ValueError("Explicit RAS vector basis required")
            return np.linalg.norm(value.astype(np.float64), axis=-1)
        if value.ndim != 3:
            raise ValueError("Scalar magnitudes or three-component vectors required")
        if np.any(np.isfinite(value) & (value < 0)):
            raise ValueError("Current-density magnitudes cannot be negative")
        return value.astype(np.float64)

    a, b = magnitude(nonlesion), magnitude(lesion)
    va = np.isfinite(a)
    vb = np.isfinite(b)
    if valid_a is not None:
        va &= _binary(valid_a)
    if valid_b is not None:
        vb &= _binary(valid_b)
    excluded = np.zeros(image.shape, bool) if exclude is None else _binary(exclude)
    common = va & vb & ~excluded
    rows = []
    for k, region in regions.items():
        if region.shape != image.shape:
            raise ValueError("Native ROI grid required")
        domain = region & ~excluded
        sample = domain & common
        n = int(sample.sum())
        ja = float(np.median(a[sample])) if n else None
        jb = float(np.median(b[sample])) if n else None
        pdj = 100 * (ja - jb) / jb if n and jb != 0 else None
        rows.append(
            dict(
                roi=k,
                roi_voxels=int(region.sum()),
                excluded_voxels=int(np.count_nonzero(region & excluded)),
                scoring_domain_voxels=int(domain.sum()),
                paired_valid_voxels=n,
                paired_coverage_fraction=n / int(domain.sum())
                if domain.any()
                else None,
                J_nonlesion_median_A_per_m2=ja,
                J_lesion_median_A_per_m2=jb,
                PDJ_percent=pdj,
                status="no_paired_valid_samples"
                if not n
                else "zero_denominator"
                if jb == 0
                else "computed",
            )
        )
    return dict(
        rows=rows,
        formula="100 * (median(J_nonlesion) - median(J_lesion)) / median(J_lesion)",
        quantity="Current-density magnitude",
        units="A/m^2",
        same_ROI_and_paired_valid_voxels=True,
        excluded_mask_applied_to_both_simulations=exclude is not None,
        simulation_metadata=metadata,
        simulation_provenance_is_user_declared=True,
        interpretation="Median magnitudes on the same paired-valid ROI voxels. This is a ratio of medians, not a median voxelwise percentage. Null means undefined, not zero.",
    ), {"paired_field_coverage": common.astype(np.uint8)}


def current_density(
    electric, conductivity, labels, image, metadata, schema, valid=None
):
    """Isotropic Ohm's law only: J=sigma*E, with explicit physical units."""
    _label(labels, schema)
    if (
        metadata.get("format") != "auto-uniform-current-density-v1"
        or metadata.get("electric_field_units") != "V/m"
        or metadata.get("conductivity_units") != "S/m"
    ):
        raise ValueError(
            "Current-density metadata must declare electric field in V/m and isotropic conductivity in S/m"
        )
    for key in [
        "MRI_sha256",
        "montage_sha256",
        "electrode_geometry_sha256",
        "boundary_conditions_sha256",
        "solver",
        "solver_version",
    ]:
        if not _valid_provenance_value(key, metadata.get(key)):
            raise ValueError("Missing or invalid current-density provenance: " + key)
    electric = np.asarray(electric)
    sigma = np.asarray(conductivity)
    if electric.dtype.kind not in "fiu" or sigma.dtype.kind not in "fiu":
        raise ValueError("Real numeric electric fields and conductivity required")
    if sigma.shape != image.shape or np.any(np.isfinite(sigma) & (sigma < 0)):
        raise ValueError(
            "Nonnegative isotropic conductivity on the native MRI grid required"
        )
    if electric.ndim == 5 and electric.shape[-2:] == (1, 3):
        electric = electric[..., 0, :]
    if electric.ndim == 4 and electric.shape[-1] == 3:
        if metadata.get("components") != "RAS":
            raise ValueError("Declare RAS electric-field vector components")
        magnitude = np.linalg.norm(electric.astype(np.float64), axis=-1)
    elif electric.ndim == 3:
        if metadata.get("components") != "magnitude" or np.any(
            np.isfinite(electric) & (electric < 0)
        ):
            raise ValueError("Declare a nonnegative scalar electric-field magnitude")
        magnitude = electric.astype(np.float64)
    else:
        raise ValueError("Scalar or three-component electric field required")
    if magnitude.shape != image.shape:
        raise ValueError("Native electric-field grid required")
    good = np.isfinite(magnitude) & np.isfinite(sigma)
    if valid is not None:
        good &= _binary(valid)
    with np.errstate(over="ignore", invalid="ignore"):
        density = magnitude * sigma.astype(np.float64)
    if np.any(good & ~np.isfinite(density)):
        raise ValueError("Current-density calculation overflowed")
    density[~good] = np.nan
    wm, gm = (
        ([6, 8], [7, 9])
        if schema == "forknet14"
        else ([1], [2])
        if schema == "grace11"
        else ([], [])
    )
    if not wm:
        raise ValueError("GRACE or ForkNet brain tissue definitions required")
    brain = np.isin(labels, wm + gm)
    jbrain = density.copy()
    jbrain[~brain] = np.nan
    rows = []
    for name, ids in [("WM", wm), ("GM", gm), ("Brain_WM_GM", wm + gm)]:
        mask = np.isin(labels, ids)
        values = density[mask & good]
        count = len(values)
        rows.append(
            dict(
                ROI=name,
                ROI_voxels=int(mask.sum()),
                valid_voxels=count,
                valid_coverage_fraction=count / int(mask.sum()) if mask.any() else None,
                median_J_A_per_m2=float(np.median(values)) if count else None,
                mean_J_A_per_m2=float(np.mean(values)) if count else None,
            )
        )
    return dict(
        rows=rows,
        formula="J_magnitude_A_per_m2 = isotropic_conductivity_S_per_m * E_magnitude_V_per_m",
        provenance=metadata,
        invalid_or_outside_brain_Jbrain_values="NaN",
        brain_definition="Declared WM plus GM identities from the same original label model",
        anisotropic_conductivity_supported=False,
        source_solver_correctness_verified=False,
        interpretation="Current-density magnitudes derived by isotropic Ohm\u2019s law. Jbrain contains WM and GM only. NaN marks invalid or outside-domain samples; it is excluded from measurements.",
    ), {
        "J_magnitude_A_per_m2": density,
        "Jbrain_magnitude_A_per_m2": jbrain,
        "current_density_valid": good.astype(np.uint8),
    }


def roast_export(values, uniform, image, schema, mapping):
    _label(values, schema)
    u = _binary(uniform)
    definitions = labels_for(schema)
    if (
        mapping.get("format") != "auto-uniform-roast-map-v1"
        or mapping.get("schema") != schema
    ):
        raise ValueError("An explicit ROAST tissue mapping for this schema is required")
    declared = mapping.get("labels", {})
    if set(declared) != {str(r["id"]) for r in definitions}:
        raise ValueError("Map every declared tissue ID exactly once")
    if any(type(v) is not int or v not in range(1, 7) for v in declared.values()):
        raise ValueError("ROAST targets must be 1=WM,2=GM,3=CSF,4=bone,5=skin,6=air")
    unknown = (values == 0) & u
    target = mapping.get("unknown_foreground_target")
    if unknown.any() and (
        type(target) is not int
        or target not in range(1, 7)
        or mapping.get("unknown_is_proxy") is not True
    ):
        raise ValueError(
            "Unknown foreground needs an explicit acknowledged conductivity-class proxy; it is not known air"
        )
    if (
        not isinstance(mapping.get("assumption_description"), str)
        or not mapping["assumption_description"].strip()
    ):
        raise ValueError("Describe the tissue-collapsing assumptions")
    output = np.zeros(values.shape, np.uint8)
    for source, dest in declared.items():
        output[values == int(source)] = dest
    if unknown.any():
        output[unknown] = target
    names = ["White_matter", "Grey_matter", "CSF", "Bone", "Skin", "Air"]
    rows = []
    for k, name in enumerate(names, 1):
        rows.append(
            dict(
                id=k,
                name=name,
                voxels=int(np.count_nonzero(output == k)),
                volume_ml=int(np.count_nonzero(output == k)) * _ml(image),
            )
        )
    return dict(
        rows=rows,
        declared_mapping=mapping,
        original_ontology=schema,
        output_classes=6,
        unknown_foreground_proxy_voxels=int(unknown.sum()),
        native_multitissue_source_preserved=True,
        MATLAB_ROAST_execution_tested=False,
        automatically_runnable_ROAST_case=False,
        interpretation="Experimental six-compartment compatibility masks. Stock ROAST also requires its own registration, landmarks and meshing state. This export is not a validated 14/15-tissue ROAST solver.",
    ), {"roast_six_tissues": output}


def _render(operation, result):
    rows = result["rows"]
    columns = list(rows[0]) if rows else ["status"]
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns)
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {
                k: json.dumps(v) if isinstance(v, (list, dict)) else v
                for k, v in row.items()
            }
        )
    body = "".join(
        "<tr>"
        + "".join("<td>" + html.escape(str(row.get(k, ""))) + "</td>" for k in columns)
        + "</tr>"
        for row in rows
    )
    report = (
        '<html><meta charset="utf-8"><title>Rosales research</title><style>body{font:16px system-ui;margin:32px;color:#18313d}table{border-collapse:collapse}td,th{border:1px solid #ccd5da;padding:8px}th{background:#eaf3f6}p{max-width:900px}</style><h1>'
        + html.escape(operation.replace("_", " ").title())
        + "</h1><p>"
        + html.escape(result["interpretation"])
        + "</p><p>Original images and labels remain unchanged. Optional research output; no automatic anatomical correction or clinical validation.</p><table><thead><tr>"
        + "".join("<th>" + html.escape(k) + "</th>" for k in columns)
        + "</tr></thead><tbody>"
        + body
        + "</tbody></table></html>"
    )
    return stream.getvalue().encode("utf-8"), report.encode("utf-8")


def _signature(operation, settings, hashes, code):
    return hashlib.sha256(
        json.dumps(
            [operation, settings, hashes, code], sort_keys=True, allow_nan=False
        ).encode()
    ).hexdigest()


def _map_schema(name, values, request):
    if name == "lesion_model":
        rows = [dict(r) for r in labels_for(request["settings"]["schema"])]
        if request["settings"]["assumption"] == "separate_candidate":
            rows.append(
                dict(
                    id=16,
                    name="FLAIR_candidate_simulation_class",
                    rgba=[1, 0.1, 0.3, 1],
                )
            )
    elif name == "roast_six_tissues":
        rows = [
            dict(id=i + 1, name=n, rgba=[0.2 + 0.1 * i, 0.65, 0.85 - 0.1 * i, 1])
            for i, n in enumerate(
                ["White_matter", "Grey_matter", "CSF", "Bone", "Skin", "Air"]
            )
        ]
    elif name.startswith("comparison_"):
        rows = [
            dict(id=1, name="Agreement", rgba=[0.1, 0.8, 0.4, 1]),
            dict(id=2, name="A_only", rgba=[1, 0.45, 0.1, 1]),
            dict(id=3, name="B_only", rgba=[0.2, 0.5, 1, 1]),
        ]
    else:
        ids = [int(v) for v in np.unique(values) if v > 0] or [1]
        rows = [
            dict(
                id=k,
                name=("Review_signal_bits_" if name == "qc_flags" else name + "_")
                + str(k),
                rgba=[1, 0.3, 0.2, 1],
            )
            for k in ids
        ]
    return dict(labels=rows, groups={})


def _compute(root, request):
    inputs = request["sources"]
    settings = request["settings"]
    image = nib.load(root / inputs["MRI"])
    validate_image(image)
    arrays = {}
    operation = request["operation"]
    for key, path in inputs.items():
        if key in ["MRI", "metadata", "mapping"]:
            continue
        other = nib.load(root / path)
        if key == "FLAIR":
            validate_image(other)
            continue
        _grid(image, other)
        vector = (operation == "fields" and key in ["nonlesion", "lesion"]) or (
            operation == "current_density" and key == "electric_field"
        )
        shape = other.shape
        if len(shape) != 3 and not (
            vector
            and (
                len(shape) == 4
                and shape[-1] == 3
                or len(shape) == 5
                and shape[-2:] == (1, 3)
            )
        ):
            raise ValueError(
                "Expected a 3D scalar or three-component native field: " + key
            )
        if other.get_data_dtype().kind not in "fiu":
            raise ValueError("Real numeric NIfTI data required: " + key)
        arrays[key] = np.asanyarray(other.dataobj)
    if operation == "qc":
        result, maps = qc(
            arrays["labels"],
            arrays["uniform"],
            image,
            settings["schema"],
            arrays.get("regions"),
        )
    elif operation == "compare":
        result, maps = compare(
            arrays["a"], arrays["b"], image, settings["schema_a"], settings["schema_b"]
        )
    elif operation == "lesions":
        if "FLAIR" not in inputs:
            raise ValueError(
                "A source FLAIR scan is required; T1-only cannot establish FLAIR-derived candidates"
            )
        result, maps = lesions(
            arrays["labels"],
            arrays["uniform"],
            arrays["lesion"],
            image,
            settings["schema"],
            settings["assumption"],
        )
    elif operation == "fields":
        metadata = json.loads((root / inputs["metadata"]).read_text())
        if metadata.get("nonlesion", {}).get("MRI_sha256") != sha256(
            root / inputs["MRI"]
        ):
            raise ValueError("Field metadata belongs to a different source MRI")
        if "roi" in arrays:
            roi = arrays["roi"]
        else:
            _label(arrays["labels"], settings["schema"])
            wm, gm = (
                ([6, 8], [7, 9])
                if settings["schema"] == "forknet14"
                else ([1], [2])
                if settings["schema"] == "grace11"
                else ([], [])
            )
            if not wm:
                raise ValueError("A brain ROI preset requires ForkNet or GRACE tissues")
            roi = {
                "WM": np.isin(arrays["labels"], wm),
                "GM": np.isin(arrays["labels"], gm),
                "Brain_WM_GM": np.isin(arrays["labels"], wm + gm),
            }
            if "regions" in arrays:
                from .region_metrics import checked_labels

                checked_labels(arrays["regions"], image)
                roi.update(
                    SFG_left=arrays["regions"] == 1028,
                    SFG_right=arrays["regions"] == 2028,
                    SFG_bilateral=np.isin(arrays["regions"], [1028, 2028]),
                )
        result, maps = fields(
            arrays["nonlesion"],
            arrays["lesion"],
            roi,
            image,
            metadata,
            arrays.get("valid_a"),
            arrays.get("valid_b"),
            arrays.get("exclude"),
        )
        result["SFG_available"] = (
            "regions" in arrays if "roi" not in arrays else "user_defined_ROIs"
        )
    elif operation == "current_density":
        metadata = json.loads((root / inputs["metadata"]).read_text())
        if metadata.get("MRI_sha256") != sha256(root / inputs["MRI"]):
            raise ValueError(
                "Current-density metadata belongs to a different source MRI"
            )
        result, maps = current_density(
            arrays["electric_field"],
            arrays["conductivity"],
            arrays["labels"],
            image,
            metadata,
            settings["schema"],
            arrays.get("valid_a"),
        )
    elif operation == "roast_export":
        result, maps = roast_export(
            arrays["labels"],
            arrays["uniform"],
            image,
            settings["schema"],
            json.loads((root / inputs["mapping"]).read_text()),
        )
    else:
        raise ValueError("Unknown research analysis")
    return image, result, maps


def verify(directory):
    root = Path(directory).resolve()
    manifest = json.loads((root / "research.json").read_text())
    if manifest.get("format") != FORMAT or manifest.get("status") != "complete":
        raise ValueError("Incomplete research output")
    required = {
        "request.json",
        "results.json",
        "REPORT.html",
        "results.csv",
        *manifest["sources"].values(),
        *[n + ".nii.gz" for n in manifest["maps"]],
        *[n + ".seg.nrrd" for n in manifest.get("overlays", {})],
    }
    if set(manifest["sha256"]) != required:
        raise ValueError("Research inventory differs")
    for name, digest in manifest["sha256"].items():
        p = (root / name).resolve()
        if not p.is_relative_to(root) or not p.is_file() or sha256(p) != digest:
            raise ValueError("Research artifact changed: " + name)
    request = json.loads((root / "request.json").read_text())
    if request["sources"] != manifest["sources"]:
        raise ValueError("Research source roles differ")
    if any(
        sha256(root / path) != manifest["input_sha256"][key]
        for key, path in request["sources"].items()
    ):
        raise ValueError("Research input identities differ")
    if manifest["signature"] != _signature(
        request["operation"],
        request["settings"],
        manifest["input_sha256"],
        manifest["implementation_sha256"],
    ):
        raise ValueError("Research signature does not bind its settings")
    image, result, maps = _compute(root, request)
    if result != json.loads((root / "results.json").read_text()) or set(maps) != set(
        manifest["maps"]
    ):
        raise ValueError("Research metrics fail exact replay")
    if set(manifest.get("overlays", {})) != {
        k for k, v in maps.items() if not np.issubdtype(v.dtype, np.floating)
    }:
        raise ValueError("Research overlay inventory differs")
    expected_csv, expected_html = _render(request["operation"], result)
    if (root / "results.csv").read_bytes() != expected_csv or (
        root / "REPORT.html"
    ).read_bytes() != expected_html:
        raise ValueError("Research report fails exact replay")
    for name, expected in maps.items():
        saved = nib.load(root / (name + ".nii.gz"))
        _grid(image, saved)
        if np.asarray(saved.dataobj).dtype != expected.dtype or not np.array_equal(
            np.asarray(saved.dataobj), expected, equal_nan=True
        ):
            raise ValueError("Research map fails exact replay: " + name)
        if np.issubdtype(expected.dtype, np.floating):
            continue
        from .viewer_format import verify_native_nrrd
        from .desktop_api import image_info

        schema = _map_schema(name, expected, request)
        verify_native_nrrd(
            root / (name + ".seg.nrrd"), expected, image.affine, schema=schema
        )
        asset = dict(
            path=name + ".seg.nrrd",
            kind="segmentation",
            key="research",
            sha256=sha256(root / (name + ".seg.nrrd")),
            labels=schema["labels"],
            image=image_info(root / (name + ".nii.gz")),
        )
        if manifest.get("overlays", {}).get(name) != asset:
            raise ValueError("Research viewing metadata differs from native values")
    return manifest


def run(operation, inputs, settings, output, *, resume=False):
    paths = {k: Path(p).resolve() for k, p in inputs.items()}
    out = Path(output).resolve()
    if any(not p.is_file() for p in paths.values()):
        raise ValueError("All declared input files must exist")
    check_output_location(paths.values(), out)
    hashes = {k: sha256(p) for k, p in paths.items()}
    code = sha256(Path(__file__))
    signature = _signature(operation, settings, hashes, code)
    if out.exists():
        if not resume:
            raise FileExistsError(
                "Choose a new research output or request verified resume"
            )
        previous = verify(out)
        if previous["signature"] != signature:
            raise ValueError(
                "Inputs, settings or research implementation changed; choose a new output"
            )
        return previous
    out.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix=".research-", dir=out.parent) as temporary:
        stage = Path(temporary) / "result"
        stage.mkdir()
        (stage / "source").mkdir()
        sources = {}
        for key, path in paths.items():
            if not key.isidentifier():
                raise ValueError("Invalid source role")
            suffix = (
                ".json"
                if key in ["metadata", "mapping"]
                else ".nii.gz"
                if path.name.endswith(".nii.gz")
                else ".nii"
                if path.name.endswith(".nii")
                else None
            )
            if suffix is None:
                raise ValueError("Single-file NIfTI inputs required")
            sources[key] = "source/" + key + suffix
            shutil.copyfile(path, stage / sources[key])
            if sha256(stage / sources[key]) != hashes[key]:
                raise ValueError("Input changed while snapshotting")
        request = dict(operation=operation, settings=settings, sources=sources)
        json_write(stage / "request.json", request)
        image, result, maps = _compute(stage, request)
        json_write(stage / "results.json", result)
        from .viewer_format import write_segmentation
        from .desktop_api import image_info

        overlays = {}
        for name, values in maps.items():
            if np.issubdtype(values.dtype, np.floating):
                from .fem_exports import save_field

                save_field(
                    values,
                    image,
                    stage / (name + ".nii.gz"),
                    description=name + "; A/m^2; NaN invalid",
                )
                continue
            save_native_labels(values, image, stage / (name + ".nii.gz"))
            schema = _map_schema(name, values, request)
            p = stage / (name + ".seg.nrrd")
            write_segmentation(values, image.affine, p, schema)
            overlays[name] = dict(
                path=p.name,
                kind="segmentation",
                key="research",
                sha256=sha256(p),
                labels=schema["labels"],
                image=image_info(stage / (name + ".nii.gz")),
            )
        csv_bytes, html_bytes = _render(operation, result)
        (stage / "results.csv").write_bytes(csv_bytes)
        (stage / "REPORT.html").write_bytes(html_bytes)
        manifest = dict(
            format=FORMAT,
            status="complete",
            operation=operation,
            signature=signature,
            input_sha256=hashes,
            implementation_sha256=code,
            sources=sources,
            maps=list(maps),
            overlays=overlays,
            elapsed_seconds=time.perf_counter() - started,
            default_pipeline_changed=False,
            mask_smoothing=False,
            sha256={
                p.relative_to(stage).as_posix(): sha256(p)
                for p in stage.rglob("*")
                if p.is_file()
            },
        )
        json_write(stage / "research.json", manifest)
        verify(stage)
        if any(sha256(p) != hashes[k] for k, p in paths.items()):
            raise ValueError("Original input changed during analysis")
        if out.exists():
            raise FileExistsError("Research output appeared during processing")
        os.replace(stage, out)
    return manifest
