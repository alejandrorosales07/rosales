"""Conservative full-field agreement with the original IT'IS IXI025 labels.

This evaluates a frozen prediction; it does not train, correct, clip, smooth,
or feed reference labels into the model. Candidate correspondences are explicit.
"""

from pathlib import Path
import csv, datetime, json, os, shutil, tempfile
import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from . import __version__
from .core import (
    CONNECTIVITY,
    align_labels,
    forms_equal,
    json_write,
    save_native_labels,
    save_native_mri_values,
    sha256,
    validate_image,
)

PROFILE = Path(__file__).with_name("ixi025_grace11_crosswalk.json")
STATUSES = {"name_correspondence", "scope_mismatch", "unavailable"}
ERROR_CODES = {
    "0": "Neither candidate class",
    "1": "Agreement (TP)",
    "2": "Prediction only (FP)",
    "3": "Reference only (FN)",
}


def validate_profile(profile):
    """Reject ambiguous mappings; unavailable is distinct from background."""
    if profile.get("prediction_allowed_ids") != list(range(12)):
        raise ValueError("This evaluator requires the GRACE 0..11 prediction IDs")
    if profile.get("reference_allowed_ids") != list(range(16)):
        raise ValueError("This evaluator requires the ITIS 0..15 reference IDs")
    rows = profile.get("rows", [])
    if len(rows) != 11:
        raise ValueError("Crosswalk must account for all eleven prediction classes")
    prediction_ids, reference_ids = set(), set()
    for row in rows:
        k, ids = row.get("prediction_id"), row.get("reference_ids")
        if type(k) is not int or k not in range(1, 12) or k in prediction_ids:
            raise ValueError("Unique prediction IDs 1..11 required")
        prediction_ids.add(k)
        if row.get("status") not in STATUSES:
            raise ValueError("Unknown correspondence status")
        if not isinstance(ids, list) or any(
            type(v) is not int or v not in range(1, 16) for v in ids
        ):
            raise ValueError("Positive reference IDs 1..15 required")
        if len(ids) != len(set(ids)) or reference_ids.intersection(ids):
            raise ValueError(
                "Reference labels cannot be reused across candidate classes"
            )
        reference_ids.update(ids)
        if (row["status"] == "unavailable") != (not ids):
            raise ValueError(
                "Unavailable classes must have no reference IDs; other classes require IDs"
            )
        if not isinstance(row.get("name"), str) or not row["name"].strip():
            raise ValueError("Class name required")
        if not isinstance(row.get("reason"), str) or not row["reason"].strip():
            raise ValueError("Correspondence rationale required")
    return profile


def mapped_reference(reference, profile):
    """A DISPLAY copy only: unmapped foreground is 65535, never background."""
    validate_profile(profile)
    values = np.asarray(reference)
    if not np.isin(values, profile["reference_allowed_ids"]).all():
        raise ValueError("Unknown reference label ID")
    out = np.full(values.shape, 65535, dtype=np.uint16)
    out[values == 0] = 0
    for row in profile["rows"]:
        if row["reference_ids"]:
            out[np.isin(values, row["reference_ids"])] = row["prediction_id"]
    return out


def _mask(mask):
    value = np.asarray(mask)
    if value.ndim != 3 or value.dtype != np.bool_:
        raise ValueError("A 3D boolean mask is required")
    return value


def _surface_points(mask, affine):
    # Border voxels count as boundary even when the image is cropped there.
    surface = mask & ~ndi.binary_erosion(mask, structure=CONNECTIVITY, border_value=0)
    return nib.affines.apply_affine(affine, np.column_stack(np.nonzero(surface)))


def binary_agreement(prediction, reference, affine):
    """One candidate class over the full image, including original reference 0.

    Distances use actual RAS coordinates of foreground boundary voxel centers.
    They are not area-weighted continuous-surface metrics. No ignored domains.
    """
    p, r = _mask(prediction), _mask(reference)
    a = np.asarray(affine, dtype=float)
    if p.shape != r.shape:
        raise ValueError("Masks must share a voxel grid")
    if (
        a.shape != (4, 4)
        or not np.isfinite(a).all()
        or not np.array_equal(a[3], [0, 0, 0, 1])
        or abs(np.linalg.det(a[:3, :3])) < 1e-12
    ):
        raise ValueError("Finite nonsingular affine required")
    pn, rn = int(p.sum()), int(r.sum())
    tp = int(np.count_nonzero(p & r))
    fp, fn = pn - tp, rn - tp
    status = (
        "both_present"
        if pn and rn
        else (
            "both_empty"
            if not pn and not rn
            else ("prediction_empty" if not pn else "reference_empty")
        )
    )
    result = dict(
        status=status,
        prediction_voxels=pn,
        reference_voxels=rn,
        TP=tp,
        FP=fp,
        FN=fn,
        dice=2 * tp / (pn + rn) if pn + rn else None,
        precision=tp / pn if pn else None,
        recall=tp / rn if rn else None,
        mean_symmetric_surface_distance_mm=None,
        HD95_mm=None,
        prediction_surface_voxels=0,
        reference_surface_voxels=0,
        prediction_touches_FOV_boundary=bool(
            any(np.any(np.take(p, v, axis=k)) for k in range(3) for v in [0, -1])
        ),
        reference_touches_FOV_boundary=bool(
            any(np.any(np.take(r, v, axis=k)) for k in range(3) for v in [0, -1])
        ),
    )
    pp = _surface_points(p, a) if pn else np.empty((0, 3))
    rp = _surface_points(r, a) if rn else np.empty((0, 3))
    result.update(prediction_surface_voxels=len(pp), reference_surface_voxels=len(rp))
    if pn and rn:
        p_to_r = cKDTree(rp).query(pp, workers=1)[0]
        r_to_p = cKDTree(pp).query(rp, workers=1)[0]
        result.update(
            prediction_surface_voxels=len(pp),
            reference_surface_voxels=len(rp),
            mean_symmetric_surface_distance_mm=float(
                (p_to_r.mean() + r_to_p.mean()) / 2
            ),
            HD95_mm=float(
                max(
                    np.percentile(p_to_r, 95, method="linear"),
                    np.percentile(r_to_p, 95, method="linear"),
                )
            ),
        )
    return result


def error_codes(prediction, reference):
    p, r = _mask(prediction), _mask(reference)
    if p.shape != r.shape:
        raise ValueError("Masks must share a voxel grid")
    out = np.zeros(p.shape, dtype=np.uint8)
    out[p & r] = 1
    out[p & ~r] = 2
    out[~p & r] = 3
    return out


def confusion_counts(prediction, reference):
    p, r = np.asarray(prediction), np.asarray(reference)
    if (
        p.shape != r.shape
        or not np.isin(p, range(12)).all()
        or not np.isin(r, range(16)).all()
    ):
        raise ValueError("Expected matching arrays with GRACE 0..11 and ITIS 0..15 IDs")
    return np.bincount(
        (p.astype(np.int64) * 16 + r).ravel(), minlength=12 * 16
    ).reshape(12, 16)


def _write_report(root, report):
    lines = [
        "# IXI025 tissue agreement — development comparison",
        "",
        "Frozen GRACE inference from the T1 MRI only. No reference labels were supplied to inference. No smoothing or Uniform clipping.",
        "",
        "**These are reference-agreement measurements, not proof of anatomical correctness.** IXI025 has been used in Uniform development; this is not a held-out validation case.",
        "",
        "Five broad-name correspondences, four comparisons with known or unresolved scope differences, and two unavailable tissue references. No eleven-class average is calculated.",
        "",
        "| Tissue | Correspondence | Dice | Precision | Recall | HD95 (mm) | Mean distance (mm) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]

    def fmt(v):
        return "—" if v is None else f"{v:.4f}"

    for row in report["tissues"]:
        m = row.get("metrics") or {}
        lines.append(
            "| "
            + row["name"].replace("_", " ")
            + " | "
            + row["status"].replace("_", " ")
            + " | "
            + " | ".join(
                fmt(m.get(k))
                for k in [
                    "dice",
                    "precision",
                    "recall",
                    "HD95_mm",
                    "mean_symmetric_surface_distance_mm",
                ]
            )
            + " |"
        )
    lines += [
        "",
        "All scored comparisons use the full native MRI field of view. Reference labels that are not represented by a candidate class are retained and not masked away. A candidate prediction there counts as prediction-only disagreement. This is particularly important for scope-mismatched comparisons.",
        "",
        "The correspondence volume is for display only: 65535 means **unmapped reference tissue**, not background. Original reference 0 remains background. Original reference IDs and their full 12×16 confusion counts are also saved.",
        "",
        "Error codes: 0 neither candidate class, 1 agreement, 2 prediction-only, 3 reference-only. “FP” and “FN” describe agreement relative to this reference convention, not an adjudicated anatomical mistake.",
        "",
        "Boundary distances use actual physical coordinates of 6-neighbor boundary voxel centers, including crop boundaries. HD95 is the larger of the two directed 95th percentiles; the mean is the mean of two directed means. These are not area-weighted continuous-surface measurements. Empty-mask distances and undefined ratios are null. Cropped structures are flagged.",
        "",
        "## Correspondence cautions",
        "",
    ]
    lines += [
        f"- **{row['name'].replace('_', ' ')}:** {row['reason']}"
        for row in report["tissues"]
    ]
    lines += [
        "",
        "## Review",
        "",
        "Open `Review_Evaluation_in_Slicer.py` in 3D Slicer or inspect `review/overview.png` and the per-tissue error maps. Neither a red difference nor a high Dice independently establishes anatomical truth.",
        "",
        "The normalization (5th/95th percentile adapter), age/scanner shift, original reference construction, and tissue conventions may affect agreement. The pretrained checkpoint’s individual training-subject membership has not been audited. This one case cannot establish generalization, superiority, or complete eleven-tissue correctness.",
        "",
        "## Sources and data terms",
        "",
        "IXI MRI: https://brain-development.org/ixi-dataset/ . IT’IS IXI025 reference: https://github.com/ITISFoundation/IXI025 . MRI, reference, and derived example data: CC BY-SA 3.0, https://creativecommons.org/licenses/by-sa/3.0/ . GRACE: https://github.com/lab-smile/GRACE ; tissue definitions: https://doi.org/10.1162/imag_a_00090 . Model weights are not bundled; their separate non-commercial research terms apply.",
        "",
    ]
    (root / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def verify_evaluation(directory):
    root = Path(directory).resolve()
    manifest = json.loads((root / "evaluation.json").read_text())
    if manifest.get("status") != "complete":
        raise ValueError("Evaluation is incomplete")
    for relative, digest in manifest["sha256"].items():
        path = root / relative
        if (
            not path.resolve().is_relative_to(root)
            or not path.is_file()
            or sha256(path) != digest
        ):
            raise ValueError("Evaluation artifact changed or missing: " + relative)
    return manifest


def evaluate_case(
    mri_path,
    prediction_path,
    reference_path,
    output,
    *,
    profile_path=None,
    protocol_path=None,
    case_name="Head",
    make_preview=True,
):
    paths = {
        name: Path(p).resolve()
        for name, p in [
            ("MRI", mri_path),
            ("prediction", prediction_path),
            ("reference", reference_path),
        ]
    }
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(
            "Evaluation output already exists; choose a new directory"
        )
    if any(p.is_relative_to(output) for p in paths.values()):
        raise ValueError("Input cannot be inside the evaluation output")
    before = {k: sha256(v) for k, v in paths.items()}
    source = nib.load(paths["MRI"])
    validate_image(source)
    profile_path = Path(profile_path or PROFILE)
    profile = validate_profile(json.loads(profile_path.read_text()))
    pred, pred_audit = align_labels(
        nib.load(paths["prediction"]),
        source,
        set(range(1, 12)),
        allow_resampling=False,
        allow_empty=True,
    )
    ref, ref_audit = align_labels(
        nib.load(paths["reference"]),
        source,
        set(range(1, 16)),
        allow_resampling=False,
        allow_empty=True,
    )
    protocol = json.loads(Path(protocol_path).read_text()) if protocol_path else None
    if protocol and (
        protocol["MRI_sha256"] != before["MRI"]
        or protocol["reference_sha256"] != before["reference"]
        or protocol["crosswalk_sha256"] != sha256(profile_path)
    ):
        raise ValueError("Inputs or crosswalk differ from the frozen protocol")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=output.parent, prefix=".evaluate-"
    ) as stage_name:
        stage = Path(stage_name)
        (stage / "inputs").mkdir()
        (stage / "volumes").mkdir()
        (stage / "errors").mkdir()
        for key, path in paths.items():
            name = {
                "MRI": "MRI",
                "prediction": "prediction_original",
                "reference": "reference_original",
            }[key] + (".nii.gz" if str(path).endswith(".gz") else ".nii")
            shutil.copyfile(path, stage / "inputs" / name)
            if sha256(stage / "inputs" / name) != before[key]:
                raise ValueError("Input snapshot changed")
        json_write(stage / "crosswalk.json", profile)
        if protocol:
            json_write(stage / "protocol.json", protocol)
        display_audit = save_native_mri_values(
            source, stage / "volumes/MRI_values_exact.nii.gz"
        )
        save_native_labels(
            pred, source, stage / "volumes/prediction_on_MRI_grid.nii.gz"
        )
        save_native_labels(
            ref, source, stage / "volumes/reference_original_ids_on_MRI_grid.nii.gz"
        )
        display = mapped_reference(ref, profile)
        save_native_labels(
            display,
            source,
            stage / "volumes/reference_correspondences_DISPLAY_ONLY.nii.gz",
        )
        counts = confusion_counts(pred, ref)
        json_write(
            stage / "confusion_original_ids.json",
            dict(
                row_prediction_ids=list(range(12)),
                column_original_reference_ids=list(range(16)),
                counts=counts.tolist(),
                domain="Full native MRI field of view; no ignored voxels",
                total_voxels=int(counts.sum()),
            ),
        )
        voxel_ml = float(abs(np.linalg.det(source.affine[:3, :3])) / 1000)
        results, review_slices = [], []
        for row in sorted(profile["rows"], key=lambda x: x["prediction_id"]):
            k = row["prediction_id"]
            result = dict(row, predicted_voxels=int(np.count_nonzero(pred == k)))
            center = (
                ndi.center_of_mass(pred == k) if result["predicted_voxels"] else None
            )
            result["prediction_center_RAS_mm"] = (
                nib.affines.apply_affine(source.affine, center).tolist()
                if center is not None
                else None
            )
            if row["status"] == "unavailable":
                result.update(metrics=None, error_map=None)
                results.append(result)
                continue
            pmask, rmask = pred == k, np.isin(ref, row["reference_ids"])
            result["reference_center_RAS_mm"] = (
                nib.affines.apply_affine(
                    source.affine, ndi.center_of_mass(rmask)
                ).tolist()
                if rmask.any()
                else None
            )
            result["metrics"] = binary_agreement(pmask, rmask, source.affine)
            result["metrics"].update(
                prediction_volume_ml=result["metrics"]["prediction_voxels"] * voxel_ml,
                reference_volume_ml=result["metrics"]["reference_voxels"] * voxel_ml,
            )
            result["error_map"] = f"errors/id_{k:02d}_error_codes.nii.gz"
            codes = error_codes(pmask, rmask)
            save_native_labels(codes, source, stage / result["error_map"])
            code_counts = np.bincount(codes.ravel(), minlength=4)
            if [int(code_counts[i]) for i in [1, 2, 3]] != [
                result["metrics"][v] for v in ["TP", "FP", "FN"]
            ]:
                raise ValueError("Error-map counts disagree with metrics")
            # Every slice, every source array axis; no visual judgement is inferred.
            for axis in range(3):
                axes = tuple(v for v in range(3) if v != axis)
                pn = pmask.sum(axis=axes)
                rn = rmask.sum(axis=axes)
                tp = (codes == 1).sum(axis=axes)
                fp = (codes == 2).sum(axis=axes)
                fn = (codes == 3).sum(axis=axes)
                assert (
                    int(pn.sum()) == result["metrics"]["prediction_voxels"]
                    and int(rn.sum()) == result["metrics"]["reference_voxels"]
                )
                for i in range(source.shape[axis]):
                    review_slices.append(
                        dict(
                            prediction_id=k,
                            tissue=row["name"],
                            correspondence=row["status"],
                            source_array_axis=axis,
                            source_slice_index=i,
                            TP=int(tp[i]),
                            FP=int(fp[i]),
                            FN=int(fn[i]),
                            disagreement_voxels=int(fp[i] + fn[i]),
                            dice=float(2 * tp[i] / (pn[i] + rn[i]))
                            if pn[i] + rn[i]
                            else None,
                        )
                    )
            results.append(result)
        fields = [
            "prediction_id",
            "name",
            "status",
            "predicted_voxels",
            "TP",
            "FP",
            "FN",
            "dice",
            "precision",
            "recall",
            "HD95_mm",
            "mean_symmetric_surface_distance_mm",
            "reason",
        ]
        with (stage / "tissue_agreement.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for row in results:
                writer.writerow(
                    {
                        key: row.get(key, (row.get("metrics") or {}).get(key))
                        for key in fields
                    }
                )
        with (stage / "slice_disagreement.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(review_slices[0]))
            writer.writeheader()
            writer.writerows(review_slices)
        priorities = sorted(
            review_slices,
            key=lambda r: (
                -r["disagreement_voxels"],
                r["prediction_id"],
                r["source_array_axis"],
                r["source_slice_index"],
            ),
        )
        json_write(
            stage / "review_priorities.json",
            dict(
                role="Quantitative review candidates, not confirmed anatomical errors",
                coordinates="Original source array indices; world orientation from MRI affine",
                top_60=priorities[:60],
                every_source_slice_counted=True,
                total_slice_rows=len(review_slices),
            ),
        )
        report = dict(
            MRI_display="volumes/MRI_values_exact.nii.gz",
            MRI_display_audit=display_audit,
            software_version=__version__,
            status="complete",
            case_name=case_name,
            comparison_type="development_reference_agreement",
            original_shape=list(source.shape),
            original_affine=source.affine.tolist(),
            voxel_volume_ml=voxel_ml,
            sources_sha256=before,
            original_inputs_unchanged=True,
            smoothing=False,
            reference_clipping=False,
            label_resampling=False,
            prediction_alignment=pred_audit,
            reference_alignment=ref_audit,
            crosswalk_profile=profile["profile_id"],
            crosswalk_status_counts={
                s: sum(row["status"] == s for row in results) for s in sorted(STATUSES)
            },
            scoring_domain="Full native MRI field of view; no class-dependent masking; original reference background and unmapped labels are retained",
            error_codes=ERROR_CODES,
            tissues=results,
            tissue_classification_correctness_established=False,
            complete_eleven_class_accuracy_available=False,
            held_out_validation=False,
            frozen_protocol_included=protocol is not None,
            boundary_definition="6-neighbor foreground boundary voxel centers in source RAS millimeters; FOV border treated as background. Mean of directed means; HD95=max of directed 95th percentiles, numpy linear percentile. Not area-weighted.",
            created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        )
        _write_report(stage, report)
        shutil.copyfile(
            Path(__file__).with_name("evaluation_slicer.py"),
            stage / "Review_Evaluation_in_Slicer.py",
        )
        for src, dst in [
            ("slicer_viewer.py", "viewer_helpers.py"),
            ("scene_geometry.py", "scene_geometry.py"),
            ("grace11_labels.json", "grace11_labels.json"),
        ]:
            shutil.copyfile(Path(__file__).with_name(src), stage / dst)

        def array_hash(a):
            import hashlib

            return hashlib.sha256(
                np.ascontiguousarray(a, dtype=np.float64).tobytes()
            ).hexdigest()

        expected = dict(
            shape=list(source.shape),
            affine=source.affine.tolist(),
            forms={
                name: a.tolist()
                for name in ["qform", "sform"]
                for a, c in [getattr(source, "get_" + name)(coded=True)]
                if c
            },
            hashes=dict(
                MRI=array_hash(np.asarray(source.dataobj)),
                prediction=array_hash(pred),
                reference_correspondences=array_hash(display),
                reference_original=array_hash(ref),
                errors={
                    str(row["prediction_id"]): array_hash(
                        np.asarray(nib.load(stage / row["error_map"]).dataobj)
                    )
                    for row in results
                    if row.get("error_map")
                },
            ),
        )
        json_write(stage / "native_expectations.json", expected)
        if make_preview:
            from .evaluation_visual import make_overview

            make_overview(stage, source, pred, ref, profile, report)
        for name, path in paths.items():
            if sha256(path) != before[name]:
                raise ValueError("An input changed during evaluation")
        # Recheck saved comparison volumes independently of in-memory counts.
        for file, values in [
            ("volumes/prediction_on_MRI_grid.nii.gz", pred),
            ("volumes/reference_original_ids_on_MRI_grid.nii.gz", ref),
            ("volumes/reference_correspondences_DISPLAY_ONLY.nii.gz", display),
        ]:
            image = nib.load(stage / file)
            if (
                not np.array_equal(image.dataobj, values)
                or not forms_equal(image, source)
                or not np.array_equal(image.affine, source.affine)
            ):
                raise ValueError("Saved evaluation grid or voxel values changed")
        slicer_inputs = dict(
            MRI=report["MRI_display"],
            prediction="volumes/prediction_on_MRI_grid.nii.gz",
            reference_correspondences="volumes/reference_correspondences_DISPLAY_ONLY.nii.gz",
            reference_original="volumes/reference_original_ids_on_MRI_grid.nii.gz",
            errors={
                str(row["prediction_id"]): row["error_map"]
                for row in results
                if row.get("error_map")
            },
        )
        report["Slicer_NIfTI2_compatibility_copy"] = isinstance(source, nib.Nifti2Image)
        if isinstance(source, nib.Nifti2Image):
            from .viewer_format import write_native_nrrd

            for key, path in list(slicer_inputs.items()):
                if key == "errors":
                    continue
                target = "slicer_compat/" + key + ".nrrd"
                write_native_nrrd(
                    np.asarray(nib.load(stage / path).dataobj),
                    source.affine,
                    stage / target,
                )
                slicer_inputs[key] = target
            for key, path in list(slicer_inputs["errors"].items()):
                target = "slicer_compat/error_" + key + ".nrrd"
                write_native_nrrd(
                    np.asarray(nib.load(stage / path).dataobj),
                    source.affine,
                    stage / target,
                )
                slicer_inputs["errors"][key] = target
        report["Slicer_inputs"] = slicer_inputs
        report["sha256"] = {
            p.relative_to(stage).as_posix(): sha256(p)
            for p in sorted(stage.rglob("*"))
            if p.is_file()
        }
        json_write(stage / "evaluation.json", report)
        verify_evaluation(stage)
        os.rename(stage, output)
    return verify_evaluation(output)


def attach_scene_evidence(directory):
    """Extend a complete immutable evaluation only after prior hashes pass."""
    root = Path(directory).resolve()
    report = verify_evaluation(root)
    path = root / "slicer_evaluation_verification.json"
    record = json.loads(path.read_text())
    if (
        not record.get("all_native_arrays_match_independent_NIfTI")
        or not record.get("all_11_tissue_and_4_mode_choices_tested")
        or record.get("smoothing") is not False
    ):
        raise ValueError("Native Slicer verification did not pass")
    scene = root / record["scene"]
    if (
        not scene.resolve().is_relative_to(root)
        or sha256(scene) != record["scene_sha256"]
    ):
        raise ValueError("Verified scene changed or missing")
    if record["viewer_source_sha256"] != sha256(
        root / "Review_Evaluation_in_Slicer.py"
    ):
        raise ValueError("Viewer source differs from scene evidence")
    reopened_path = root / "slicer_evaluation_reopen.json"
    reopened = json.loads(reopened_path.read_text())
    if (
        not reopened.get("saved_scene_roundtrip_verified")
        or not reopened.get("all_native_arrays_match_independent_NIfTI")
        or reopened["array_hashes"] != record["array_hashes"]
    ):
        raise ValueError("Saved scene did not preserve native arrays")
    for artifact in [path, scene, reopened_path]:
        report["sha256"][artifact.relative_to(root).as_posix()] = sha256(artifact)
    report["Slicer_review"] = record
    report["saved_scene_roundtrip_verified"] = True
    json_write(root / "evaluation.json", report)
    return verify_evaluation(root)


def build_evaluation_scene(directory, slicer_executable, timeout=600):
    """Save and independently reopen a portable comparison scene."""
    import subprocess

    root = Path(directory).resolve()
    report = verify_evaluation(root)
    if report.get("saved_scene_roundtrip_verified"):
        return report
    exe = Path(slicer_executable).expanduser().resolve()
    if not exe.is_file():
        raise FileNotFoundError("Supply an installed Slicer executable")
    env = os.environ.copy()
    env.update(UNIFORM_EVALUATION_CASE=str(root), UNIFORM_EVALUATION_BATCH="1")
    command = [
        str(exe),
        "--no-main-window",
        "--ignore-slicerrc",
        "--no-splash",
        "--disable-cli-modules",
        "--python-script",
        str(root / "Review_Evaluation_in_Slicer.py"),
    ]
    for reopen in [False, True]:
        evidence = root / (
            "slicer_evaluation_reopen.json"
            if reopen
            else "slicer_evaluation_verification.json"
        )
        if evidence.exists():
            continue
        if reopen:
            env["UNIFORM_EVALUATION_REOPEN"] = "1"
        else:
            env.pop("UNIFORM_EVALUATION_REOPEN", None)
        index = 0
        while True:
            log_path = root / (
                "slicer_"
                + ("reopen" if reopen else "build")
                + "_"
                + str(index)
                + ".log"
            )
            try:
                log = log_path.open("x")
                break
            except FileExistsError:
                index += 1
        with log:
            result = subprocess.run(
                command, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=timeout
            )
        if result.returncode or not evidence.is_file():
            raise RuntimeError("Slicer verification failed; see " + log_path.name)
    report = attach_scene_evidence(root)
    for path in root.glob("slicer_*.log"):
        report["sha256"][path.name] = sha256(path)
    json_write(root / "evaluation.json", report)
    return verify_evaluation(root)
