"""Prepare a portable Slicer review and independently verify its scene round trip."""

from pathlib import Path
import hashlib, json, os, shutil, subprocess, tempfile
import nibabel as nib
import numpy as np
from .core import sha256, json_write
from .pipeline import verify_pipeline
from .viewer_format import write_native_nrrd

PACKAGE = Path(__file__).resolve().parent

from .performance import timed_phase


def array_hash(values):
    return hashlib.sha256(
        np.ascontiguousarray(values, dtype=np.float64).tobytes()
    ).hexdigest()


def verify_review(directory):
    root = Path(directory).resolve()
    r = json.loads((root / "review.json").read_text())
    if r.get("status") != "complete":
        raise ValueError("Review incomplete")
    for name, h in r["sha256"].items():
        p = root / name
        if not p.resolve().is_relative_to(root) or not p.is_file() or sha256(p) != h:
            raise ValueError("Changed review artifact: " + name)
    return r


@timed_phase("preparing_review_files")
def prepare_review(directory):
    case = Path(directory).resolve()
    pipeline = verify_pipeline(case)
    target = case / "review"
    if target.exists():
        result = verify_review(target)
        if result["pipeline_manifest_sha256"] != sha256(case / "pipeline.json"):
            raise ValueError("Review refers to a different pipeline")
        return target
    with tempfile.TemporaryDirectory(prefix=".review-", dir=case) as folder:
        root = Path(folder)
        volumes = {}
        expectations = {}
        keys = [
            "T1",
            "T2",
            "T2_on_T1",
            "Uniform",
            "tissues",
            "confidence",
            "disagreement",
            "unassigned_candidate",
        ]
        if pipeline["FLAIR_available"]:
            keys += ["FLAIR", "FLAIR_on_T1", "WMH_native_FLAIR", "WMH_on_T1"]
        for key in keys:
            im = nib.load(case / pipeline["artifacts"][key])
            values = np.asarray(im.dataobj)
            name = key + ".nrrd"
            write_native_nrrd(values, im.affine, root / name)
            volumes[key] = name
            expectations[key] = dict(
                shape=list(im.shape),
                affine=im.affine.tolist(),
                hash=array_hash(values),
                dtype=str(values.dtype),
                counts={
                    str(int(k)): int(n)
                    for k, n in zip(*np.unique(values, return_counts=True))
                }
                if key in ["tissues", "Uniform", "WMH_native_FLAIR", "WMH_on_T1"]
                else None,
            )
        for source, dest in [
            ("slicer_pipeline.py", "Open_in_Slicer.py"),
            ("slicer_viewer.py", "viewer_helpers.py"),
            ("scene_geometry.py", "scene_geometry.py"),
        ]:
            shutil.copyfile(PACKAGE / source, root / dest)
        tissue_report = json.loads(
            (case / pipeline["artifacts"]["tissue_volumes"]).read_text()
        )
        wmh_report = json.loads(
            (case / pipeline["artifacts"]["WMH_volumes"]).read_text()
        )
        schema = json.loads((case / pipeline["artifacts"]["schema"]).read_text())
        json_write(root / "native_expectations.json", expectations)
        result = dict(
            status="complete",
            case_name=pipeline["case_name"],
            pipeline_manifest_sha256=sha256(case / "pipeline.json"),
            pipeline_signature=pipeline["signature"],
            volumes=volumes,
            FLAIR_available=pipeline["FLAIR_available"],
            schema=schema,
            tissues=tissue_report,
            WMH=wmh_report,
            extra_output="Unassigned G4 Output4; lens identity unverified; separate overlay",
            source="Original input MRI retained; see supplied data provenance and reuse terms",
            source_MRI_values_preserved=True,
            added_smoothing=False,
        )
        if "quality" in pipeline["artifacts"]:
            result["quality"] = json.loads(
                (case / pipeline["artifacts"]["quality"]).read_text()
            )
        result["sha256"] = {p.name: sha256(p) for p in root.iterdir() if p.is_file()}
        json_write(root / "review.json", result)
        verify_review(root)
        # Do not let TemporaryDirectory remove the committed review.
        root.rename(target)
    return target


def refresh_viewer(directory):
    """Upgrade only review scripts after verifying existing data and every old hash."""
    case = Path(directory).resolve()
    pipeline = verify_pipeline(case)
    root = prepare_review(case)
    r = verify_review(root)
    helpers = [
        ("slicer_pipeline.py", "Open_in_Slicer.py"),
        ("slicer_viewer.py", "viewer_helpers.py"),
        ("scene_geometry.py", "scene_geometry.py"),
    ]
    changed = [(s, d) for s, d in helpers if sha256(PACKAGE / s) != sha256(root / d)]
    if not changed:
        return root
    if (root / "scene_verification.json").exists():
        raise ValueError(
            "A scene is already verified; retain it and prepare a separate review for a viewer upgrade"
        )
    history = {d: r["sha256"][d] for s, d in changed}
    for source, dest in changed:
        shutil.copyfile(PACKAGE / source, root / dest)
        r["sha256"][dest] = sha256(root / dest)
    r.setdefault("viewer_update_history", []).append(
        dict(replaced_script_sha256=history, data_files_changed=False)
    )
    r["source"] = (
        "Original input MRI retained; see supplied data provenance and reuse terms"
    )
    if "quality" in pipeline["artifacts"]:
        r["quality"] = json.loads((case / pipeline["artifacts"]["quality"]).read_text())
    json_write(root / "review.json", r)
    verify_review(root)
    return root


def build_scene(directory, slicer_executable, timeout=900):
    directory = Path(directory)
    root = (
        directory.resolve()
        if (directory / "review.json").is_file()
        else prepare_review(directory)
    )
    report = verify_review(root)
    exe = Path(slicer_executable).expanduser().absolute()
    if not exe.is_file():
        raise FileNotFoundError("Slicer executable required")
    if (root / "scene_verification.json").exists():
        saved = json.loads((root / "scene_verification.json").read_text())
        if sha256(root / saved["scene"]) != saved["scene_sha256"]:
            raise ValueError("Saved scene changed")
    for reopen in [False, True]:
        if reopen and (root / "scene_reopen_verification.json").exists():
            continue
        if not reopen and (root / "scene_verification.json").exists():
            continue
        env = os.environ.copy()
        env.update(
            UNIFORM_PIPELINE_REVIEW=str(root),
            UNIFORM_PIPELINE_BATCH="1",
            UNIFORM_PIPELINE_REOPEN="1" if reopen else "0",
        )
        command = [
            str(exe),
            "--no-main-window",
            "--ignore-slicerrc",
            "--no-splash",
            "--disable-cli-modules",
            "--python-script",
            str(root / "Open_in_Slicer.py"),
        ]
        attempt = 0
        while True:
            path = root / (
                "Slicer_"
                + ("reopen" if reopen else "build")
                + "_"
                + str(attempt)
                + ".log"
            )
            try:
                log = path.open("x")
                break
            except FileExistsError:
                attempt += 1
        with log:
            process = subprocess.run(
                command, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=timeout
            )
        if process.returncode:
            raise RuntimeError("Slicer review failed; inspect " + str(path))
    result = json.loads((root / "scene_verification.json").read_text())
    reopened = json.loads((root / "scene_reopen_verification.json").read_text())
    if not reopened.get("saved_scene_roundtrip_verified"):
        raise ValueError("Slicer scene did not pass roundtrip verification")
    return dict(
        status="verified",
        case_name=report["case_name"],
        scene=str(root / result["scene"]),
        review_script=str(root / "Open_in_Slicer.py"),
        verification=result,
        reopen_verification=reopened,
    )
