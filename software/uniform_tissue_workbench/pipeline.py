"""Resumable whole-head / tissues / optional FLAIR-LST research pipeline."""

from pathlib import Path
import hashlib, json, os, shutil, subprocess, sys, time, uuid
import nibabel as nib
import numpy as np
from . import __version__
from .core import sha256, json_write, validate_image, save_native_labels, forms_equal

PACKAGE = Path(__file__).resolve().parent

from .performance import timed_phase


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def verify_stage(path, signature):
    path = Path(path)
    r = json.loads((path / "stage.json").read_text())
    if r.get("status") != "complete" or r.get("signature") != signature:
        raise ValueError("Stage settings or inputs differ: " + path.name)
    for name, h in r["sha256"].items():
        p = path / name
        if (
            not p.resolve().is_relative_to(path.resolve())
            or not p.is_file()
            or sha256(p) != h
        ):
            raise ValueError("Changed stage artifact: " + name)
    return r


def stage(root, name, signature, operation, progress):
    target = root / name
    if target.exists():
        r = verify_stage(target, signature)
        if progress:
            progress(dict(stage=name, status="verified_existing"))
        return r
    working = root / (".pending-" + name + "-" + uuid.uuid4().hex)
    working.mkdir()
    json_write(
        working / "ownership.json",
        dict(pipeline="auto-uniform-015", stage=name, signature=signature),
    )
    if progress:
        progress(dict(stage=name, status="running"))
    started = time.perf_counter()
    try:
        operation(working)
        r = dict(
            status="complete",
            signature=signature,
            elapsed_seconds=time.perf_counter() - started,
            sha256={
                p.relative_to(working).as_posix(): sha256(p)
                for p in sorted(working.rglob("*"))
                if p.is_file() and p.name != "stage.json"
            },
        )
        json_write(working / "stage.json", r)
        verify_stage(working, signature)
        # Atomic completion; never treat half-written outputs as a finished stage.
        working.rename(target)
        return r
    except BaseException as e:
        json_write(
            working / "failure.json",
            dict(status="failed", error_type=type(e).__name__, message=str(e)),
        )
        raise


def verify_pipeline(directory):
    root = Path(directory).resolve()
    r = json.loads((root / "pipeline.json").read_text())
    if r.get("status") != "complete":
        raise ValueError("Pipeline incomplete")
    for name, h in r["sha256"].items():
        p = root / name
        if not p.resolve().is_relative_to(root) or not p.is_file() or sha256(p) != h:
            raise ValueError("Changed pipeline artifact: " + name)
    for name, sig in r["stage_signatures"].items():
        verify_stage(root / name, sig)
    return r


@timed_phase("core_MRI_and_FLAIR_analysis")
def run(
    t1,
    t2,
    weights,
    output,
    *,
    flair=None,
    lst_models=None,
    hdbet=None,
    case_name="Head",
    threads=4,
    device="cpu",
    tissue_threshold=0.3,
    lesion_threshold=0.5,
    include_unverified_lens=False,
    resume=False,
    progress=None,
):
    from .forknet import verify_weights, REGISTRY

    if (
        not isinstance(case_name, str)
        or not case_name.strip()
        or any(c in case_name for c in "\n\r\0")
    ):
        raise ValueError("Single-line case name required")
    if (
        type(threads) is not int
        or not 1 <= threads <= 64
        or device not in ["cpu", "cuda"]
    ):
        raise ValueError("Invalid runtime settings")
    if any(
        not np.isfinite(v) or not 0 < v < 1
        for v in [tissue_threshold, lesion_threshold]
    ):
        raise ValueError("Thresholds must lie strictly between zero and one")
    if flair and (lst_models is None or hdbet is None):
        raise ValueError("FLAIR requires explicit LST and HD-BET model caches")
    paths = {
        k: Path(v).resolve()
        for k, v in [("T1", t1), ("T2", t2), ("FLAIR", flair)]
        if v is not None
    }
    hashes = {k: sha256(p) for k, p in paths.items()}
    for p in paths.values():
        validate_image(nib.load(p))
    weights = verify_weights(weights)
    runtime_models = {}
    if flair:
        from .lst_adapter import verify_runtime, verify_models

        verify_runtime()
        _, _, lst_registry, hd_registry = verify_models(lst_models, hdbet)
        runtime_models = dict(LST=lst_registry, HD_BET=hd_registry)
    # Changes to adapter code invalidate stage reuse as well as input/settings changes.
    code_files = [
        "pipeline.py",
        "processing.py",
        "harmonize.py",
        "quality.py",
        "forknet.py",
        "forknet_graph.py",
        "lst_adapter.py",
        "lst_worker.py",
        "quantify.py",
        "core.py",
        "grid.py",
        "generate_uniform_worker.py",
    ]
    code_hashes = {name: sha256(PACKAGE / name) for name in code_files}
    code_hashes["intensity_profile.json"] = sha256(PACKAGE / "intensity_profile.json")
    schema_hash = sha256(PACKAGE / "forknet15_labels.json")
    settings = dict(
        software_version=__version__,
        case_name=case_name,
        threads=threads,
        device=device,
        tissue_threshold=tissue_threshold,
        lesion_threshold=lesion_threshold,
        include_unverified_lens=bool(include_unverified_lens),
        ForkNet_weights=REGISTRY,
        LST=runtime_models,
        source_sha256=hashes,
        adapter_code=code_hashes,
        schema_sha256=schema_hash,
    )
    signature = digest(settings)
    root = Path(output).absolute()
    started = time.perf_counter()
    if root.exists():
        if not resume:
            raise FileExistsError(
                "Output exists; use a new folder or --resume for identical inputs and settings"
            )
        existing = json.loads((root / "run.json").read_text())
        if existing.get("signature") != signature:
            raise ValueError("Resume inputs, code, or settings differ")
        if (root / "pipeline.json").exists():
            return verify_pipeline(root)
    else:
        root.mkdir(parents=True)
        json_write(root / "run.json", dict(signature=signature, settings=settings))

    def report(state):
        json_write(root / "status.json", state)
        if progress:
            progress(state)

    signatures = {}
    records = {}

    def perform(name, operation):
        s = digest(dict(pipeline=signature, stage=name))
        signatures[name] = s
        records[name] = stage(root, name, s, operation, report)

    def snapshot(out):
        for name, path in paths.items():
            suffix = ".nii.gz" if path.name.lower().endswith(".nii.gz") else ".nii"
            target = out / (name + suffix)
            shutil.copyfile(path, target)
            if sha256(target) != hashes[name]:
                raise ValueError("Source changed during snapshot")
        json_write(
            out / "sources.json",
            dict(
                source_sha256=hashes,
                original_paths={k: str(v) for k, v in paths.items()},
            ),
        )

    try:
        perform("source", snapshot)
        sources = {name: next((root / "source").glob(name + ".nii*")) for name in paths}
        # LST starts from original whole-head MRI, independent of Uniform.
        if flair:
            from .lst_adapter import run as run_lst

            perform(
                "LST",
                lambda out: run_lst(
                    sources["T1"],
                    sources["FLAIR"],
                    lst_models,
                    hdbet,
                    out,
                    threads,
                    device,
                    lesion_threshold,
                    report,
                ),
            )

        def uniform(out):
            runtime = PACKAGE / "vendor/uniform0100"
            freeze = json.loads((runtime / "runtime_freeze.json").read_text())
            if any(
                sha256(runtime / n) != h for n, h in freeze["runtime_sha256"].items()
            ):
                raise ValueError("Frozen Uniform generator changed")
            env = os.environ.copy()
            env.update(
                {
                    k: str(threads)
                    for k in [
                        "OMP_NUM_THREADS",
                        "MKL_NUM_THREADS",
                        "NUMEXPR_NUM_THREADS",
                    ]
                }
            )
            env["OPENBLAS_NUM_THREADS"] = "1"
            with (out / "generation.log").open("w") as log:
                result = subprocess.run(
                    [
                        sys.executable,
                        str(PACKAGE / "generate_uniform_worker.py"),
                        str(sources["T1"]),
                        str(out / "Uniform.nii.gz"),
                        str(out / "generation.json"),
                    ],
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            if result.returncode:
                raise RuntimeError("Uniform generation failed; inspect generation.log")
            image = nib.load(out / "Uniform.nii.gz")
            base = nib.load(sources["T1"])
            a = validate_image(image, label=True)
            if (
                not np.isin(a, [0, 1]).all()
                or not a.any()
                or not forms_equal(image, base)
                or not np.array_equal(image.affine, base.affine)
            ):
                raise ValueError("Uniform native roundtrip failed")

        perform("Uniform", uniform)
        from .processing import prepare

        perform(
            "prepared",
            lambda out: prepare(
                sources["T1"],
                sources["T2"],
                root / "Uniform/Uniform.nii.gz",
                out,
                threads,
                report,
            ),
        )
        from .forknet import infer

        perform(
            "tissues",
            lambda out: infer(
                root / "prepared",
                weights,
                sources["T1"],
                out,
                threads,
                device,
                tissue_threshold,
                include_unverified_lens,
                report,
            ),
        )

        def quantify(out):
            from .quantify import (
                tissue_volumes,
                lesion_volumes,
                lesion_tissue_overlap,
                write_reports,
            )
            from .processing import rigid_registration, resample
            from .grid import save_native_scalar

            base = nib.load(sources["T1"])
            labels = np.asarray(nib.load(root / "tissues/tissues.nii.gz").dataobj)
            u = np.asarray(
                nib.load(root / "Uniform/Uniform.nii.gz").dataobj, dtype=bool
            )
            schema = json.loads((root / "tissues/labels.json").read_text())
            rows, summary = tissue_volumes(labels, u, base, schema)
            wmh = None
            if flair:
                f = nib.load(sources["FLAIR"])
                raw = np.asarray(nib.load(root / "LST/WMH_native_FLAIR.nii.gz").dataobj)
                prob = np.asarray(
                    nib.load(root / "LST/WMH_probability_native_FLAIR.nii.gz").dataobj
                )
                wmh = lesion_volumes(raw, f, "LST-AI", lesion_threshold, prob)
                matrix, registration = rigid_registration(base, f, threads=threads)
                mapped = resample(raw, f.affine, base.shape, base.affine, matrix, 0)
                save_native_labels(mapped, base, out / "WMH_on_T1.nii.gz")
                registered = resample(
                    np.asarray(f.dataobj, dtype=np.float32),
                    f.affine,
                    base.shape,
                    base.affine,
                    matrix,
                    1,
                )
                save_native_scalar(registered, base, out / "FLAIR_on_T1.nii.gz")
                wmh["tissue_overlap"] = lesion_tissue_overlap(
                    mapped, labels, u, base, schema
                )
                json_write(out / "FLAIR_registration.json", registration)
            write_reports(out, rows, summary, wmh)
            from .quality import assess

            quality = assess(
                labels,
                u,
                np.asarray(
                    nib.load(root / "tissues/plane_disagreement.nii.gz").dataobj
                ),
                schema,
            )
            json_write(out / "quality.json", quality)

        perform("measurements", quantify)
        # All original paths and their snapshots are independently checked again.
        if any(
            sha256(path) != hashes[k] or sha256(sources[k]) != hashes[k]
            for k, path in paths.items()
        ):
            raise ValueError("Input MRI changed during processing")
        artifacts = dict(
            T1=sources["T1"].relative_to(root).as_posix(),
            T2=sources["T2"].relative_to(root).as_posix(),
            Uniform="Uniform/Uniform.nii.gz",
            tissues="tissues/tissues.nii.gz",
            confidence="tissues/maximum_sigmoid.nii.gz",
            disagreement="tissues/plane_disagreement.nii.gz",
            unassigned_candidate="tissues/unassigned_G4_candidate.nii.gz",
            schema="tissues/labels.json",
            tissue_volumes="measurements/tissue_volumes.json",
            WMH_volumes="measurements/WMH_volumes.json",
            T2_on_T1="prepared/T2_on_T1.nii.gz",
        )
        if flair:
            artifacts.update(
                FLAIR=sources["FLAIR"].relative_to(root).as_posix(),
                WMH_native_FLAIR="LST/WMH_native_FLAIR.nii.gz",
                WMH_on_T1="measurements/WMH_on_T1.nii.gz",
                FLAIR_on_T1="measurements/FLAIR_on_T1.nii.gz",
            )
        artifacts["quality"] = "measurements/quality.json"
        result = dict(
            status="complete",
            software_version=__version__,
            case_name=case_name,
            settings=settings,
            signature=signature,
            stage_signatures=signatures,
            stages={
                k: dict(elapsed_seconds=v["elapsed_seconds"])
                for k, v in records.items()
            },
            source_sha256=hashes,
            input_MRI_bytes_preserved=True,
            FLAIR_available=bool(flair),
            artifacts=artifacts,
            elapsed_seconds=time.perf_counter() - started,
            reference_accuracy_measured=False,
            anatomical_review="pending",
            named_tissue_channels=14,
            unassigned_channel="G4 Output4 preserved separately; lens identity unverified",
            smoothing_added_to_masks=False,
        )
        result["sha256"] = {
            p.relative_to(root).as_posix(): sha256(p)
            for name in signatures
            for p in sorted((root / name).rglob("*"))
            if p.is_file()
        }
        json_write(root / "pipeline.json", result)
        report(dict(status="complete"))
        verify_pipeline(root)
        return result
    except BaseException as e:
        report(dict(status="failed", error_type=type(e).__name__, message=str(e)))
        raise
