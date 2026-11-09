"""Predict from T1 only, then independently generate Uniform and a verified review case."""

from pathlib import Path
import json, math, shutil, time
import numpy as np, nibabel as nib
from . import __version__
from .models import MODEL, verify_weights
from .core import (
    sha256,
    json_write,
    validate_image,
    verify_case,
    save_native_labels,
    review_findings,
)
from .build import build_case, PACKAGE


def verify_prediction(directory):
    root = Path(directory).resolve()
    m = json.loads((root / "prediction.json").read_text())
    if m.get("status") != "complete":
        raise ValueError("Prediction incomplete")
    for relative, digest in m["sha256"].items():
        p = root / relative
        if (
            not p.resolve().is_relative_to(root)
            or not p.is_file()
            or sha256(p) != digest
        ):
            raise ValueError("Prediction artifact changed or missing: " + relative)
    verify_case(root / "review_case")
    return m


def predict_case(
    mri_path,
    weights,
    output,
    case_name="Head",
    device="auto",
    threads=4,
    overlap=0.8,
    normalization="percentile",
    uncertain_threshold=0.55,
    resume=False,
    make_preview=True,
    progress=None,
):
    if not math.isfinite(uncertain_threshold) or not 0 <= uncertain_threshold <= 1:
        raise ValueError("Uncertainty threshold must be in[0,1]")
    if not math.isfinite(overlap) or not 0 <= overlap < 1:
        raise ValueError("Overlap must be in[0,1)")
    if type(threads) is not int or not 1 <= threads <= 64:
        raise ValueError("Invalid threads")
    if device not in ["auto", "cpu", "cuda"] or normalization not in [
        "percentile",
        "fixed255",
    ]:
        raise ValueError("Unknown inference policy")
    if (
        not isinstance(case_name, str)
        or not case_name.strip()
        or any(c in case_name for c in "\r\n\x00")
    ):
        raise ValueError("Nonempty single-line case name required")
    source = Path(mri_path).resolve()
    weights = verify_weights(weights)
    source_hash = sha256(source)
    image = nib.load(source)
    validate_image(image)
    out = Path(output).absolute()
    settings = dict(
        backend=MODEL["id"],
        model_sha256=MODEL["sha256"],
        device=device,
        threads=threads,
        overlap=overlap,
        normalization=normalization,
        uncertain_threshold=uncertain_threshold,
        case_name=case_name,
        preview=bool(make_preview),
    )
    if out.exists():
        if not resume:
            raise FileExistsError(
                "Output exists; choose a new directory or verify a complete matching result with --resume"
            )
        old = verify_prediction(out)
        if old["input_MRI_sha256"] != source_hash or old["settings"] != settings:
            raise ValueError("Resume inputs or settings differ")
        return old
    out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    json_write(out / "status.json", dict(status="running", stage="inference"))

    def report(state):
        json_write(out / "status.json", dict(status="running", **state))
        if progress:
            progress(state)

    try:
        (out / "source").mkdir()
        suffix = ".nii.gz" if str(source).lower().endswith(".nii.gz") else ".nii"
        snapshot = out / "source" / ("MRI" + suffix)
        shutil.copyfile(source, snapshot)
        if sha256(snapshot) != source_hash:
            raise ValueError("MRI snapshot differs")
        from .inference import infer

        audit = infer(
            nib.load(snapshot),
            weights,
            out / "inference",
            device=device,
            threads=threads,
            overlap=overlap,
            normalization=normalization,
            progress=report,
        )
        report(dict(stage="building_review"))
        provenance = dict(
            model=MODEL["name"],
            model_id=MODEL["id"],
            weights_sha256=MODEL["sha256"],
            ontology=MODEL["ontology"],
            classes=11,
            reference_labels_used=False,
            uncertainty=audit["uncertainty"],
            weight_license=MODEL["weight_license"],
            inference=audit,
        )
        case = build_case(
            snapshot,
            out / "inference/tissues_predicted.nii.gz",
            out / "review_case",
            schema_path=PACKAGE / "grace11_labels.json",
            case_name=case_name,
            make_preview=make_preview,
            label_role="prediction",
            label_provenance=provenance,
        )
        u = np.asarray(
            nib.load(out / "review_case" / case["artifacts"]["Uniform"]).dataobj,
            dtype=bool,
        )
        labels = np.asarray(
            nib.load(out / "inference/tissues_predicted.nii.gz").dataobj
        )
        confidence = np.asarray(
            nib.load(out / "inference/model_confidence.nii.gz").dataobj
        )
        uncertain = (confidence < uncertain_threshold) & (u | (labels > 0))
        save_native_labels(
            uncertain, image, out / "review_case/volumes/low_confidence.nii.gz"
        )
        for name in ["model_confidence.nii.gz", "model_entropy.nii.gz"]:
            shutil.copyfile(
                out / "inference" / name, out / "review_case/volumes" / name
            )
        case["artifacts"].update(
            low_confidence="volumes/low_confidence.nii.gz",
            model_confidence="volumes/model_confidence.nii.gz",
            model_entropy="volumes/model_entropy.nii.gz",
        )
        case["quality"].update(
            low_confidence_threshold=uncertain_threshold,
            low_confidence_review_voxels=int(uncertain.sum()),
            confidence_is_calibrated=False,
            reference_accuracy_measured=False,
        )
        case["review_findings"] += review_findings(
            uncertain, image.affine, "Low model confidence (not a proven error)"
        )
        json_write(out / "review_case/quality.json", case["quality"])
        for p in [
            out / "review_case/quality.json",
            *(
                out / "review_case/volumes" / n
                for n in [
                    "low_confidence.nii.gz",
                    "model_confidence.nii.gz",
                    "model_entropy.nii.gz",
                ]
            ),
        ]:
            case["sha256"][p.relative_to(out / "review_case").as_posix()] = sha256(p)
        json_write(out / "review_case/case.json", case)
        verify_case(out / "review_case")
        if sha256(source) != source_hash or sha256(snapshot) != source_hash:
            raise ValueError("Source MRI changed during run")
        result = dict(
            status="complete",
            software_version=__version__,
            case_name=case_name,
            input_MRI_sha256=source_hash,
            model=MODEL,
            settings=settings,
            elapsed_seconds=time.perf_counter() - started,
            reference_labels_used=False,
            input_MRI_bytes_preserved=True,
            tissue_inference=audit,
            review_case="review_case",
            reference_accuracy_measured=False,
            human_anatomical_review="pending",
            sha256={
                p.relative_to(out).as_posix(): sha256(p)
                for p in sorted(out.rglob("*"))
                if p.is_file() and p.name != "status.json"
            },
        )
        json_write(out / "prediction.json", result)
        json_write(out / "status.json", dict(status="complete"))
        verify_prediction(out)
        return result
    except BaseException as error:
        json_write(
            out / "status.json",
            dict(status="failed", error_type=type(error).__name__, message=str(error)),
        )
        raise
