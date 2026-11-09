"""Build portable scenes with an explicitly supplied Slicer installation."""

from pathlib import Path
import json, os, subprocess
from .core import sha256, json_write, verify_case
from .predict import verify_prediction


def update_prediction_after_scene(directory):
    root = Path(directory).resolve()
    old = json.loads((root / "prediction.json").read_text())
    for relative, digest in old["sha256"].items():
        if relative == "review_case/case.json":
            continue
        path = root / relative
        if (
            not path.resolve().is_relative_to(root)
            or not path.is_file()
            or sha256(path) != digest
        ):
            raise ValueError("Previously verified prediction changed: " + relative)
    case = verify_case(root / "review_case")
    for key in ["Slicer_scene", "Slicer_reference_segmentation"]:
        if key not in case["artifacts"]:
            raise ValueError("Missing verified Slicer output")
    old["sha256"] = {
        p.relative_to(root).as_posix(): sha256(p)
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.name not in ["status.json", "prediction.json"]
    }
    old["Slicer_scene"] = "review_case/" + case["artifacts"]["Slicer_scene"]
    json_write(root / "prediction.json", old)
    return verify_prediction(root)


def build_scene(directory, slicer_executable, timeout=600):
    root = Path(directory).resolve()
    m = verify_prediction(root)
    case = verify_case(root / "review_case")
    if "Slicer_scene" in case["artifacts"]:
        return m
    exe = Path(slicer_executable).expanduser().resolve()
    if not exe.is_file():
        raise FileNotFoundError("Supply installed Slicer executable with --slicer")
    env = os.environ.copy()
    env.update(
        UNIFORM_TISSUE_CASE=str(root / "review_case"), UNIFORM_TISSUE_BATCH_BUILD="1"
    )
    command = [
        str(exe),
        "--no-main-window",
        "--ignore-slicerrc",
        "--no-splash",
        "--disable-cli-modules",
        "--python-script",
        str(root / "review_case/Open_in_Slicer.py"),
    ]
    attempt = 0
    while True:
        log_path = root / (
            "slicer_scene_build.log"
            if attempt == 0
            else "slicer_scene_build_" + str(attempt) + ".log"
        )
        try:
            log = log_path.open("x")
            break
        except FileExistsError:
            attempt += 1
    with log:
        r = subprocess.run(
            command, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=timeout
        )
    if r.returncode:
        raise RuntimeError("Slicer scene build failed; see " + log_path.name)
    return update_prediction_after_scene(root)
