"""Verify an existing complete prediction and its portable Slicer review scene."""

from pathlib import Path
import argparse, hashlib, json, os, subprocess, time
import nibabel as nib, numpy as np
from uniform_tissue_workbench.predict import verify_prediction
from uniform_tissue_workbench.core import verify_case, json_write
from uniform_tissue_workbench.scene import build_scene, update_prediction_after_scene


def digest(a):
    return hashlib.sha256(
        np.ascontiguousarray(a, dtype=np.float64).tobytes()
    ).hexdigest()


def finish(directory, slicer_executable, records, wait=False):
    directory = Path(directory).resolve()
    records = Path(records).resolve()
    if wait:
        while not (directory / "prediction.json").is_file():
            status = directory / "status.json"
            if (
                status.is_file()
                and json.loads(status.read_text()).get("status") == "failed"
            ):
                raise RuntimeError("Prediction failed")
            time.sleep(2)
    verify_prediction(directory)
    build_scene(directory, slicer_executable)
    case = verify_case(directory / "review_case")
    r = directory / "review_case"
    source = nib.load(r / case["artifacts"]["MRI"])
    keys = [
        "MRI",
        "tissue_labels",
        "Uniform",
        "model_confidence",
        "model_entropy",
        "low_confidence",
        "labelled_outside_uniform",
        "unlabelled_inside_uniform",
    ]
    expected = dict(
        shape=list(source.shape),
        affine=source.affine.tolist(),
        forms={
            name: a.tolist()
            for name in ["qform", "sform"]
            for a, c in [getattr(source, "get_" + name)(coded=True)]
            if c
        },
        arrays={
            key: digest(np.asarray(nib.load(r / case["artifacts"][key]).dataobj))
            for key in keys
        },
    )
    path = records / (case["case_name"] + "_native_expectations.json")
    json_write(path, expected)
    env = os.environ.copy()
    env.update(UNIFORM_TISSUE_CASE=str(r), UNIFORM_NATIVE_EXPECTATIONS=str(path))
    command = [
        str(slicer_executable),
        "--no-main-window",
        "--ignore-slicerrc",
        "--no-splash",
        "--disable-cli-modules",
        "--python-script",
        str(Path(__file__).with_name("verify_native_scene.py").resolve()),
    ]
    with (records / (case["case_name"] + "_native_verification.log")).open("w") as log:
        process = subprocess.run(
            command, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=600
        )
    if process.returncode:
        raise RuntimeError("Independent native scene verification failed; see log")
    m = update_prediction_after_scene(directory)
    native = json.loads((r / "native_software_verification.json").read_text())
    json_write(
        records / (case["case_name"] + "_completed.json"),
        dict(
            status="complete",
            case_name=case["case_name"],
            predicted_classes=11,
            elapsed_seconds=m["elapsed_seconds"],
            reference_labels_used=False,
            anatomical_accuracy_measured=False,
            native_software_verification=native,
        ),
    )
    print("CASE_VERIFIED", case["case_name"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", type=Path, required=True)
    p.add_argument("--slicer", type=Path, required=True)
    p.add_argument("--records", type=Path, required=True)
    p.add_argument("--wait", action="store_true")
    a = p.parse_args()
    finish(a.case, a.slicer, a.records, a.wait)
