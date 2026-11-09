"""Explicit native 14-tissue reference agreement, independent of inference.

Partial annotations never receive full-volume surface scores. Unclassified
predictions remain false negatives where the declared reference names tissue.
"""

from pathlib import Path
import hashlib, json, csv, shutil, tempfile, os
import numpy as np
import nibabel as nib
from .anatomy import NAMED_IDS
from .core import validate_image, sha256, json_write, save_native_labels, forms_equal
from .evaluation import binary_agreement

FORMAT = "native-tissue-reference-v1"


def schema_identity():
    data = json.loads(Path(__file__).with_name("forknet15_labels.json").read_text())
    rows = [
        dict(id=r["id"], name=r["name"]) for r in data["labels"] if r["id"] in NAMED_IDS
    ]
    return rows, hashlib.sha256(
        json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def validate_annotation(record, mri_sha256):
    _, identity = schema_identity()
    if not isinstance(record, dict) or record.get("format") != FORMAT:
        raise ValueError("Explicit native reference annotation record required")
    if (
        record.get("MRI_sha256") != mri_sha256
        or record.get("schema_sha256") != identity
    ):
        raise ValueError("Reference MRI or tissue schema identity mismatch")
    role = record.get("reference_role")
    if (
        role not in ["manual_expert", "manual_nonexpert", "algorithm_output"]
        or type(record.get("independent_of_prediction")) is not bool
    ):
        raise ValueError("Reference role and independence must be declared")
    if (
        record.get("coverage") not in ["full_volume", "partial_annotation"]
        or type(record.get("zero_label_is_valid")) is not bool
    ):
        raise ValueError("Reference domain and zero-label meaning required")
    if (
        not isinstance(record.get("description"), str)
        or not record["description"].strip()
        or len(record["description"]) > 5000
    ):
        raise ValueError("Bounded reference provenance description required")
    if role.startswith("manual_") and (
        type(record.get("rater_count")) is not int or record["rater_count"] < 1
    ):
        raise ValueError("Manual reference requires declared rater count")
    if role == "algorithm_output" and (
        not isinstance(record.get("algorithm"), str) or not record["algorithm"].strip()
    ):
        raise ValueError("Algorithm reference requires its method name")
    if record["coverage"] == "full_volume" and not record["zero_label_is_valid"]:
        raise ValueError("Full reference cannot declare all zeros unannotated")
    return record


def compute(prediction, reference, image, annotation, *, domain=None):
    validate_image(image)
    p = np.asarray(prediction)
    r = np.asarray(reference)
    if (
        p.shape != image.shape
        or r.shape != image.shape
        or not np.isin(p, [0, *NAMED_IDS]).all()
        or not np.isin(r, [0, *NAMED_IDS, 65535]).all()
    ):
        raise ValueError(
            "Known native tissue IDs required; 65535 marks unannotated voxels only"
        )
    if annotation["coverage"] == "partial_annotation" and domain is None:
        raise ValueError("Partial annotation requires explicit valid-domain mask")
    valid = np.ones(image.shape, dtype=bool) if domain is None else np.asarray(domain)
    if (
        valid.shape != image.shape
        or not np.isin(valid, [0, 1]).all()
        or not valid.any()
    ):
        raise ValueError("Nonempty binary annotation domain required")
    valid = valid.astype(bool)
    if annotation["coverage"] == "full_volume" and not valid.all():
        raise ValueError("Full reference has partial annotation domain")
    if np.any(valid & (r == 65535)):
        raise ValueError("Valid domain contains unannotated voxels")
    if not annotation["zero_label_is_valid"]:
        valid &= r != 0
    if not valid.any():
        raise ValueError("No scored annotation voxels remain")
    full = annotation["coverage"] == "full_volume" and bool(valid.all())
    definitions, _ = schema_identity()
    ml = abs(float(np.linalg.det(image.affine[:3, :3]))) / 1000
    rows = []
    for definition in definitions:
        k = definition["id"]
        pm = (p == k) & valid
        rm = (r == k) & valid
        pn = int(pm.sum())
        rn = int(rm.sum())
        tp = int(np.count_nonzero(pm & rm))
        if full:
            metrics = binary_agreement(pm, rm, image.affine)
        else:
            metrics = dict(
                status="both_present"
                if pn and rn
                else "both_empty"
                if not pn and not rn
                else "prediction_empty"
                if not pn
                else "reference_empty",
                prediction_voxels=pn,
                reference_voxels=rn,
                TP=tp,
                FP=pn - tp,
                FN=rn - tp,
                dice=2 * tp / (pn + rn) if pn + rn else None,
                precision=tp / pn if pn else None,
                recall=tp / rn if rn else None,
                HD95_mm=None,
                mean_symmetric_surface_distance_mm=None,
            )
        metrics.update(prediction_volume_ml=pn * ml, reference_volume_ml=rn * ml)
        rows.append(dict(**definition, metrics=metrics))
    ids = np.r_[0, NAMED_IDS].astype(np.uint8)
    matrix = np.bincount(
        p[valid].astype(np.int64) * 16 + r[valid].astype(np.int64), minlength=256
    ).reshape(16, 16)[np.ix_(ids, ids)]
    positive = valid & (r > 0)
    named = positive & (p > 0)
    tp = sum(row["metrics"]["TP"] for row in rows)
    fp = sum(row["metrics"]["FP"] for row in rows)
    fn = sum(row["metrics"]["FN"] for row in rows)
    present = [
        row["metrics"]["dice"] for row in rows if row["metrics"]["dice"] is not None
    ]
    n = int(positive.sum())
    named_n = int(named.sum())
    errors = np.zeros(image.shape, dtype=np.uint8)
    errors[valid & (p == 0) & (r == 0)] = 1
    errors[valid & (p == r) & (r > 0)] = 2
    errors[valid & (p > 0) & (r > 0) & (p != r)] = 3
    errors[valid & (p > 0) & (r == 0)] = 4
    errors[positive & (p == 0)] = 5
    report = dict(
        status="reference_agreement_computed",
        format=FORMAT,
        annotation=annotation,
        shape=list(image.shape),
        affine=image.affine.tolist(),
        scoring_domain="Full native MRI field of view"
        if full
        else "Explicit partial annotation domain only",
        scored_voxels=int(valid.sum()),
        excluded_voxels=int((~valid).sum()),
        predicted_named_voxels_outside_scoring_domain=int(
            np.count_nonzero((p > 0) & ~valid)
        ),
        full_volume_surface_metrics_available=full,
        partial_domain_surfaces_are_not_scored=True,
        tissue_micro_dice=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
        macro_dice_present_classes=float(np.mean(present)) if present else None,
        classes_in_macro_mean=len(present),
        both_empty_classes_are_not_perfect_scores=True,
        reference_positive_voxels=n,
        unclassified_prediction_at_reference_tissue_voxels=int(
            np.count_nonzero(positive & (p == 0))
        ),
        named_prediction_coverage_of_reference_tissue=named_n / n if n else None,
        accuracy_among_named_predictions_on_reference_tissue=int(
            np.count_nonzero(named & (p == r))
        )
        / named_n
        if named_n
        else None,
        conditional_named_accuracy_must_be_read_with_coverage=True,
        unknown_predictions_count_as_false_negatives=True,
        complete_reference_truth_verified_by_software=False,
        clinical_accuracy_established=False,
        held_out_validation_established=False,
        prediction_changed=False,
        reference_changed=False,
        labels_resampled=False,
        label_smoothing=False,
        boundary_definition="6-neighbor foreground boundary voxel centers in RAS mm; FOV edge is background; HD95=max of directed 95th percentiles; not area-weighted",
        error_codes={
            "0": "Excluded/unannotated",
            "1": "Agreement on valid zero label",
            "2": "Agreement on tissue",
            "3": "Wrong named tissue",
            "4": "Named tissue against valid reference zero",
            "5": "Unclassified/missing prediction at reference tissue",
        },
        label_ids=ids.tolist(),
        tissues=rows,
    )
    return report, matrix, errors, valid.astype(np.uint8)


def _evaluate_sources(root, paths):
    image = nib.load(root / paths["MRI"])
    validate_image(image)

    def on_grid(name):
        other = nib.load(root / paths[name])
        values = validate_image(other, label=True)
        if other.shape != image.shape or not np.array_equal(other.affine, image.affine):
            raise ValueError(
                "Exact native reference grid required; no automatic resampling"
            )
        return values

    annotation = validate_annotation(
        json.loads((root / paths["annotation"]).read_text()),
        sha256(root / paths["MRI"]),
    )
    result = compute(
        on_grid("prediction"),
        on_grid("reference"),
        image,
        annotation,
        domain=on_grid("domain") if "domain" in paths else None,
    )
    return image, result


def evaluate(case, reference, annotation, output, *, domain=None):
    from .anatomy_workflow import verify as verify_case

    root = Path(case).resolve()
    out = Path(output).resolve()
    if out.exists() or out.is_relative_to(root):
        raise ValueError(
            "Choose a new reference-comparison directory outside the frozen case"
        )
    verified = verify_case(root)
    inputs = dict(
        MRI=root / "source/T1.nii.gz",
        prediction=root / "tissues_revised.nii.gz",
        reference=Path(reference).resolve(),
        annotation=Path(annotation).resolve(),
    )
    if domain is not None:
        inputs["domain"] = Path(domain).resolve()
    before = {key: sha256(path) for key, path in inputs.items()}
    out.parent.mkdir(parents=True, exist_ok=True)
    paths = {}
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".reference-") as folder:
        stage = Path(folder)
        (stage / "source").mkdir()
        for key, path in inputs.items():
            suffix = (
                ".json"
                if key == "annotation"
                else ".nii.gz"
                if path.name.endswith(".nii.gz")
                else ".nii"
                if path.name.endswith(".nii")
                else None
            )
            if suffix is None:
                raise ValueError("Reference/domain must be single-file native NIfTI")
            paths[key] = "source/" + key + suffix
            shutil.copyfile(path, stage / paths[key])
        image, (report, confusion, errors, valid) = _evaluate_sources(stage, paths)
        report.update(
            case_name=verified["case_name"],
            source_case_manifest_sha256=sha256(root / "anatomy.json"),
            sources=paths,
            source_sha256=before,
        )
        np.savez_compressed(
            stage / "confusion.npz",
            counts=confusion,
            label_ids=np.array(report["label_ids"]),
        )
        save_native_labels(errors, image, stage / "reference_errors.nii.gz")
        save_native_labels(valid, image, stage / "scoring_domain.nii.gz")
        with (stage / "tissue_agreement.csv").open("w", newline="") as f:
            fields = [
                "id",
                "name",
                "status",
                "prediction_voxels",
                "reference_voxels",
                "TP",
                "FP",
                "FN",
                "dice",
                "precision",
                "recall",
                "HD95_mm",
                "mean_symmetric_surface_distance_mm",
            ]
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for row in report["tissues"]:
                writer.writerow(
                    {
                        key: row[key] if key in row else row["metrics"][key]
                        for key in fields
                    }
                )
        report["sha256"] = {
            p.relative_to(stage).as_posix(): sha256(p)
            for p in stage.rglob("*")
            if p.is_file()
        }
        json_write(stage / "reference_evaluation.json", report)
        verify(stage)
        if any(sha256(path) != before[key] for key, path in inputs.items()):
            raise RuntimeError("Comparison input changed")
        os.replace(stage, out)
    return report


def verify(directory):
    root = Path(directory).resolve()
    report = json.loads((root / "reference_evaluation.json").read_text())
    from .review_integrity import _same_json, csv_equal

    if set(report.get("sources", {})) not in [
        {"MRI", "prediction", "reference", "annotation"},
        {"MRI", "prediction", "reference", "annotation", "domain"},
    ]:
        raise ValueError("Complete reference source roles required")
    required = {
        *report["sources"].values(),
        "confusion.npz",
        "reference_errors.nii.gz",
        "scoring_domain.nii.gz",
        "tissue_agreement.csv",
    }
    if not required.issubset(report.get("sha256", {})):
        raise ValueError("Required reference outputs omitted from checksum inventory")
    for name, digest in report["sha256"].items():
        path = (root / name).resolve()
        if (
            not path.is_relative_to(root)
            or not path.is_file()
            or sha256(path) != digest
        ):
            raise ValueError("Changed reference artifact: " + name)
    if any(
        not (root / name).resolve().is_relative_to(root)
        for name in report["sources"].values()
    ):
        raise ValueError("Reference path escapes output")
    image, (replay, matrix, errors, valid) = _evaluate_sources(root, report["sources"])
    if not _same_json({key: report.get(key) for key in replay}, replay):
        raise ValueError("Reference metrics fail exact replay")
    if any(
        sha256(root / name) != report["source_sha256"][key]
        for key, name in report["sources"].items()
    ):
        raise ValueError("Reference source bytes changed")
    with np.load(root / "confusion.npz", allow_pickle=False) as data:
        if not np.array_equal(data["counts"], matrix) or not np.array_equal(
            data["label_ids"], report["label_ids"]
        ):
            raise ValueError("Reference confusion counts mismatch")
    for name, expected in [
        ("reference_errors.nii.gz", errors),
        ("scoring_domain.nii.gz", valid),
    ]:
        other = nib.load(root / name)
        if (
            not forms_equal(other, image)
            or not np.array_equal(other.affine, image.affine)
            or not np.array_equal(np.asarray(other.dataobj), expected)
        ):
            raise ValueError("Reference diagnostic geometry/values mismatch")
    fields = [
        "id",
        "name",
        "status",
        "prediction_voxels",
        "reference_voxels",
        "TP",
        "FP",
        "FN",
        "dice",
        "precision",
        "recall",
        "HD95_mm",
        "mean_symmetric_surface_distance_mm",
    ]
    csv_equal(
        root / "tissue_agreement.csv",
        fields,
        (
            {key: row[key] if key in row else row["metrics"][key] for key in fields}
            for row in replay["tissues"]
        ),
    )
    return report
