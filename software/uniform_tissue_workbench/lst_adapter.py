"""Verified, isolated LST-AI adapter; total lesion burden remains on native FLAIR."""

from pathlib import Path
import importlib.metadata, json, os, shutil, subprocess, sys, tempfile, time
import nibabel as nib
import numpy as np
from .core import (
    sha256,
    json_write,
    validate_image,
    align_labels,
    save_native_labels,
    corner_error,
)
from .grid import save_native_scalar

PACKAGE = Path(__file__).resolve().parent
LST_COMMIT = "69e1ad0c57fd2b16e04cabae038a16749965e069"


def verify_runtime():
    import lst_ai

    if importlib.metadata.version("lst-ai") != "2.0.0rc1":
        raise ValueError(
            "This adapter requires the audited LST-AI 2.0.0rc1 source revision"
        )
    root = Path(lst_ai.__file__).resolve().parent
    script = Path(sys.executable).absolute().parent / "lst"
    if not script.is_file():
        raise ValueError("LST-AI CLI not found beside selected Python")
    registry = json.loads((PACKAGE / "lst_source_registry.json").read_text())
    import hashlib

    for name, digest in registry["files"].items():
        path = script if name == "lst" else root / name
        data = path.read_bytes()
        if name == "lst":
            data = data.split(b"\n", 1)[1]
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("LST-AI source differs from audited revision: " + name)
    return script


def verify_models(directory, hdbet):
    models = Path(directory).resolve()
    hd = Path(hdbet).resolve()
    registry = json.loads((PACKAGE / "lst_models_registry.json").read_text())
    for name, digest in registry["files"].items():
        p = models / name
        if not p.is_file() or sha256(p) != digest:
            raise ValueError("Missing or changed LST model/atlas: " + name)
    hd_registry = json.loads((PACKAGE / "hd_bet_registry.json").read_text())
    for r in hd_registry:
        p = hd / r["filename"]
        if not p.is_file() or sha256(p) != r["sha256"]:
            raise ValueError("Missing or changed HD-BET weight: " + r["filename"])
    return models, hd, registry, hd_registry


def run(
    t1,
    flair,
    models,
    hdbet,
    output,
    threads=4,
    device="cpu",
    threshold=0.5,
    progress=None,
):
    if (
        not 1 <= threads <= 64
        or device not in ["cpu", "cuda"]
        or not np.isfinite(threshold)
        or not 0 < threshold < 1
    ):
        raise ValueError("Invalid LST settings")
    script = verify_runtime()
    models, hd, registry, hd_registry = verify_models(models, hdbet)
    native = nib.load(flair)
    validate_image(native)
    validate_image(nib.load(t1))
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    # Greedy upstream accepts an argument string. Keep ALL of its data paths free
    # of whitespace, independent of the user's input/output/model folder names.
    with tempfile.TemporaryDirectory(prefix="au-lst-") as folder:
        safe = Path(folder)
        input_t1 = safe / "T1.nii.gz"
        input_flair = safe / "FLAIR.nii.gz"
        for source, target in [(t1, input_t1), (flair, input_flair)]:
            # Handle uncompressed NIfTI correctly; a .nii file is not a .nii.gz.
            image = nib.load(source)
            nib.save(image, target)
        (safe / "models").symlink_to(models, target_is_directory=True)
        (safe / "hd").symlink_to(hd, target_is_directory=True)
        work = safe / "work"
        result = safe / "out"
        work.mkdir()
        result.mkdir()
        command = [
            sys.executable,
            str(PACKAGE / "lst_worker.py"),
            "--script",
            str(script),
            "--models",
            str(safe / "models"),
            "--hdbet",
            str(safe / "hd"),
            "--threads",
            str(threads),
            "--t1",
            str(input_t1),
            "--flair",
            str(input_flair),
            "--output",
            str(result),
            "--temp",
            str(work),
            "--segment_only",
            "--probability_map",
            "--device",
            "cpu" if device == "cpu" else "0",
            "--threads",
            str(threads),
            "--lesion_threshold",
            "0",
            "--threshold",
            str(threshold),
        ]
        env = os.environ.copy()
        env.pop("PYTHONHOME", None)
        env.pop("PYTHONPATH", None)
        env["PYTHONUNBUFFERED"] = "1"
        if progress:
            progress(
                dict(
                    stage="LST-AI", detail="Registration, HD-BET, three-model ensemble"
                )
            )
        with (out / "LST.log").open("w") as log:
            process = subprocess.run(
                command, stdout=log, stderr=subprocess.STDOUT, env=env
            )
        if process.returncode:
            raise RuntimeError(
                "LST-AI failed; see LST.log in the failed stage directory"
            )
        mask = nib.load(result / "space-flair_seg-lst.nii.gz")
        values, alignment = align_labels(mask, native, {1}, False, allow_empty=True)
        save_native_labels(values, native, out / "WMH_native_FLAIR.nii.gz")
        probability = nib.load(work / "sub-X_ses-Y_space-FLAIR_seg-lst_prob.nii.gz")
        if (
            probability.shape != native.shape
            or corner_error(probability.affine, native.affine, native.shape) > 0.01
        ):
            raise ValueError("LST probability grid does not match original FLAIR")
        p = np.asarray(probability.dataobj, dtype=np.float32)
        if not np.isfinite(p).all() or p.min() < -1e-5 or p.max() > 1.00001:
            raise ValueError("Invalid LST probabilities")
        save_native_scalar(
            np.clip(p, 0, 1), native, out / "WMH_probability_native_FLAIR.nii.gz"
        )
        shutil.copyfile(result / "lesion_stats.csv", out / "upstream_lesion_stats.csv")
        (out / "transforms").mkdir()
        for transform in sorted(work.glob("affine*.mat")):
            shutil.copyfile(transform, out / "transforms" / transform.name)
    versions = {
        k: importlib.metadata.version(k)
        for k in [
            "lst-ai",
            "torch",
            "numpy",
            "scipy",
            "nibabel",
            "picsl-greedy",
            "brainles-hd-bet",
        ]
    }
    audit = dict(
        method="LST-AI",
        source_commit=LST_COMMIT,
        versions=versions,
        model_bundle=registry,
        HD_BET_weights=hd_registry,
        threshold=threshold,
        ensemble_models=3,
        HD_BET_mode="accurate",
        HD_BET_test_time_augmentation=(device == "cuda"),
        device=device,
        threads=threads,
        Greedy_registration_threads=1,
        random_seed=1729,
        Greedy_registration_seed=1729,
        torch_deterministic_algorithms=True,
        elapsed_seconds=time.perf_counter() - started,
        native_alignment=alignment,
        original_MRI_files_unchanged=True,
        Uniform_not_used_as_brain_mask=True,
        added_mask_smoothing=False,
        added_minimum_lesion_size_filter=False,
        upstream_native_binary_interpolation="Greedy LABEL 0.2vox",
        native_probability_interpolation="Upstream linear",
        interpretation="Model trained for MS lesions; vascular WMH accuracy not established by this implementation",
        anatomical_accuracy_measured=False,
    )
    json_write(out / "LST.json", audit)
    return audit
