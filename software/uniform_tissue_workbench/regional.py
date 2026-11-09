"""Add independent anatomical regions and native FLAIR location reports to a case."""

from pathlib import Path
import json, os, shutil, subprocess, sys, tempfile
import nibabel as nib
import numpy as np
from . import __version__
from .core import (
    sha256,
    json_write,
    validate_image,
    validate_schema,
    save_native_labels,
)
from .pipeline import digest, stage
from .region_metrics import (
    SCHEMA,
    checked_labels,
    map_labels,
    region_volumes,
    wm_cortical_territories,
    tissue_region_quality,
    lesion_locations,
    write_region_reports,
)

PACKAGE = Path(__file__).resolve().parent


from .performance import timed_phase


def input_case(directory):
    root = Path(directory).resolve()
    if (root / "pipeline.json").is_file():
        from .pipeline import verify_pipeline

        report = verify_pipeline(root)
        paths = {k: root / v for k, v in report["artifacts"].items()}
        manifest = root / "pipeline.json"
        schema = json.loads(paths["schema"].read_text())
        registration = root / "measurements/FLAIR_registration.json"
        kind = "pipeline"
    elif (root / "review.json").is_file():
        from .scene_pipeline import verify_review

        report = verify_review(root)
        paths = {k: root / v for k, v in report["volumes"].items()}
        # NIfTI-2 and scaled exports use NRRD for Slicer display, while retaining
        # the exact original NIfTI alongside it. Computation must use that original.
        for key in paths:
            candidates = [
                root / "volumes" / (key + suffix) for suffix in [".nii", ".nii.gz"]
            ]
            candidates = [
                p
                for p in candidates
                if p.is_file() and p.relative_to(root).as_posix() in report["sha256"]
            ]
            if len(candidates) > 1:
                raise ValueError("Ambiguous original NIfTI volumes for " + key)
            if candidates:
                paths[key] = candidates[0]
        manifest = root / "review.json"
        schema = report["schema"]
        kind = "portable_review"
        registration = root / "reports/FLAIR_registration.json"
    else:
        raise ValueError(
            "Choose a completed pipeline or an extracted portable participant review"
        )
    if report.get("regions"):
        raise ValueError(
            "This review already has regions; use its original source or a new output folder"
        )
    for name in ["T1", "tissues", "Uniform"]:
        if name not in paths or not paths[name].is_file():
            raise ValueError("Missing case data: " + name)
        if not paths[name].name.lower().endswith((".nii", ".nii.gz")):
            raise ValueError(
                "Choose the full pipeline folder or a portable export with original NIfTI volumes, not its viewer-only NRRD folder"
            )
        validate_image(nib.load(paths[name]), label=name != "T1")
    base = nib.load(paths["T1"])
    allowed = validate_schema(schema)
    definitions = {row["id"]: row["name"] for row in schema["labels"]}
    expected = {
        6: "Cerebral_white_matter",
        7: "Cerebral_grey_matter",
        8: "Cerebellar_white_matter",
        9: "Cerebellar_grey_matter",
    }
    if any(definitions.get(k) != value for k, value in expected.items()):
        raise ValueError(
            "Region/tissue comparison requires the declared ForkNet+ tissue schema"
        )
    for name in ["tissues", "Uniform"]:
        image = nib.load(paths[name])
        values = np.asarray(image.dataobj)
        if image.shape != base.shape or not np.array_equal(image.affine, base.affine):
            raise ValueError(name + " must use the exact original T1 grid")
        if name == "tissues" and not np.isin(values, [0, *allowed]).all():
            raise ValueError("Unknown source tissue label")
        if name == "Uniform" and (
            not np.isin(values, [0, 1]).all() or not values.any()
        ):
            raise ValueError("A nonempty binary Uniform is required")
    flair = bool(report["FLAIR_available"])
    if flair:
        for name in ["FLAIR", "WMH_native_FLAIR"]:
            if name not in paths or not paths[name].is_file():
                raise ValueError("Missing FLAIR data: " + name)
            validate_image(nib.load(paths[name]), label=name == "WMH_native_FLAIR")
        if not registration.is_file():
            raise ValueError(
                "Native FLAIR region analysis requires the recorded T1-to-FLAIR registration"
            )
        f = nib.load(paths["FLAIR"])
        lesion = nib.load(paths["WMH_native_FLAIR"])
        if (
            f.shape != lesion.shape
            or not np.array_equal(f.affine, lesion.affine)
            or not np.isin(np.asarray(lesion.dataobj), [0, 1]).all()
        ):
            raise ValueError(
                "The lesion mask must be binary on the exact original FLAIR grid"
            )
    return dict(
        root=root,
        report=report,
        paths=paths,
        manifest=manifest,
        schema=schema,
        registration=registration,
        kind=kind,
        FLAIR_available=flair,
    )


def verify_regions(directory):
    root = Path(directory).resolve()
    report = json.loads((root / "regions.json").read_text())
    if report.get("status") != "complete":
        raise ValueError("Region analysis incomplete")
    for relative, expected in report["sha256"].items():
        path = root / relative
        if (
            not path.resolve().is_relative_to(root)
            or not path.is_file()
            or sha256(path) != expected
        ):
            raise ValueError("Changed region artifact: " + relative)
    from .scene_pipeline import verify_review

    verify_review(root / "review")
    from .pipeline import verify_stage

    for name, signature in report["stage_signatures"].items():
        verify_stage(root / name, signature)
    return report


def backend_image(path):
    image = nib.load(path)
    if not isinstance(image, (nib.Nifti1Image, nib.Nifti2Image)):
        raise ValueError("FastSurfer NIfTI output required")
    # FastSurfer's conformed coordinates are explicitly millimetres. Some upstream
    # NIfTI writers omit that unit field; record the interpretation instead of altering raw output.
    if image.header.get_xyzt_units()[0] == "unknown":
        image = image.__class__(
            np.asarray(image.dataobj), image.affine, image.header.copy()
        )
        image.header.set_xyzt_units("mm")
    validate_image(image, label=True)
    return image


def analyze(case, backend, output, ventricle_distance_mm=10.0, support_margin_mm=3.0):
    output = Path(output)
    paths = case["paths"]
    base = nib.load(paths["T1"])
    predicted = backend_image(Path(backend) / "regions_model.nii.gz")
    support_image = backend_image(Path(backend) / "brain_support_model.nii.gz")
    regions, mapping = map_labels(np.asarray(predicted.dataobj), predicted, base)
    checked_labels(regions, base)
    support, support_mapping = map_labels(
        np.asarray(support_image.dataobj), support_image, base
    )
    if not np.isin(support, [0, 1]).all():
        raise ValueError("Backend brain support must be binary")
    tissues = np.asarray(nib.load(paths["tissues"]).dataobj)
    uniform = np.asarray(nib.load(paths["Uniform"]).dataobj)
    territories, territories_audit = wm_cortical_territories(regions, base)
    volumes = region_volumes(regions, base)
    quality, disagreement = tissue_region_quality(
        tissues, regions, support, uniform, base, support_margin_mm
    )
    for key, values in [
        ("regions", regions),
        ("region_support", support),
        ("WM_nearest_cortex", territories),
        ("region_disagreement", disagreement),
    ]:
        save_native_labels(values, base, output / (key + ".nii.gz"))
    wmh = dict(
        status="not_requested",
        native_lesion_volume_ml=None,
        regions=None,
        lateral_ventricle_distance=None,
        WM_nearest_cortex_territories=None,
    )
    if case["FLAIR_available"]:
        flair = nib.load(paths["FLAIR"])
        mask = np.asarray(nib.load(paths["WMH_native_FLAIR"]).dataobj)
        registration = json.loads(case["registration"].read_text())
        wmh, regions_on_flair, bands = lesion_locations(
            mask,
            flair,
            regions,
            base,
            registration["fixed_RAS_to_moving_RAS"],
            territories,
            ventricle_distance_mm,
        )
        save_native_labels(
            regions_on_flair, flair, output / "regions_native_FLAIR.nii.gz"
        )
        save_native_labels(
            bands, flair, output / "WMH_distance_bands_native_FLAIR.nii.gz"
        )
    write_region_reports(output, volumes, quality, wmh, territories_audit)
    json_write(
        output / "mapping.json",
        dict(
            regions=mapping,
            brain_support=support_mapping,
            backend_geometry_units="FastSurfer millimetres",
            native_MRI_values_changed=False,
        ),
    )
    json_write(output / "schema.json", SCHEMA)
    return dict(
        volumes=volumes, quality=quality, WMH=wmh, territories=territories_audit
    )


def prepare_region_review(case, analysis, output):
    from .export import export_review
    from .scene_pipeline import verify_review, array_hash
    from .viewer_format import write_native_nrrd

    output = Path(output)
    analysis = Path(analysis)
    if case["kind"] == "pipeline":
        temporary = output / "base"
        export_review(case["root"], temporary)
        for path in temporary.iterdir():
            path.rename(output / path.name)
        temporary.rmdir()
    else:
        # Only declared verified files are copied; stale scenes and logs are omitted.
        original = case["report"]
        for relative in [*original["sha256"], "review.json"]:
            source = case["root"] / relative
            target = output / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        if not (output / "native_expectations.json").is_file():
            raise ValueError("Portable review is missing its native array expectations")
    report = verify_review(output)
    metadata = case["root"] / "DATA_SOURCE.json"
    if metadata.is_file():
        json.loads(metadata.read_text())
        shutil.copyfile(metadata, output / "DATA_SOURCE.json")
        report["source_metadata"] = "DATA_SOURCE.json"
        report["source_metadata_sha256"] = sha256(metadata)
    expectations = json.loads((output / "native_expectations.json").read_text())
    keys = ["regions", "region_support", "WM_nearest_cortex", "region_disagreement"]
    if case["FLAIR_available"]:
        keys += ["regions_native_FLAIR", "WMH_distance_bands_native_FLAIR"]
    for key in keys:
        source = analysis / (key + ".nii.gz")
        target = output / "volumes" / (key + ".nii.gz")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        image = nib.load(source)
        values = np.asarray(image.dataobj)
        viewer = target
        if isinstance(image, nib.Nifti2Image):
            viewer = output / "viewer" / (key + ".nrrd")
            write_native_nrrd(values, image.affine, viewer)
        report["volumes"][key] = viewer.relative_to(output).as_posix()
        expectations[key] = dict(
            shape=list(image.shape),
            affine=image.affine.tolist(),
            hash=array_hash(values),
            dtype=str(values.dtype),
            counts={
                str(int(k)): int(n)
                for k, n in zip(*np.unique(values, return_counts=True))
            },
        )
    for path in analysis.iterdir():
        if path.suffix in [".json", ".csv"]:
            dest = output / "reports" / path.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest)
    report["regions"] = dict(
        schema=SCHEMA,
        **{
            key: json.loads((analysis / name).read_text())
            for key, name in [
                ("volumes", "region_volumes.json"),
                ("quality", "region_quality.json"),
                ("WMH_locations", "WMH_locations.json"),
                ("WM_territories", "WM_territories_method.json"),
            ]
        },
    )
    report["software_version"] = __version__
    report["regional_review_script"] = "Open_Regions_in_Slicer.py"
    report["region_original_tissues_changed"] = False
    for source, dest in [
        ("slicer_regions.py", "Open_Regions_in_Slicer.py"),
        ("slicer_pipeline.py", "Open_in_Slicer.py"),
        ("slicer_viewer.py", "viewer_helpers.py"),
        ("scene_geometry.py", "scene_geometry.py"),
    ]:
        shutil.copyfile(PACKAGE / source, output / dest)
    json_write(output / "native_expectations.json", expectations)
    report["sha256"] = {
        p.relative_to(output).as_posix(): sha256(p)
        for p in sorted(output.rglob("*"))
        if p.is_file() and p.name != "review.json"
    }
    json_write(output / "review.json", report)
    verify_review(output)


def copy_verified_inference(previous, output, t1_hash, runtime, threads):
    """Reuse a verified model run; never accept a free-standing, unverified labelmap."""
    from .pipeline import verify_stage
    from .regions_backend import REGISTRY

    previous = Path(previous).resolve()
    previous = (
        previous / "parcellation" if (previous / "parcellation").is_dir() else previous
    )
    record = json.loads((previous / "stage.json").read_text())
    verify_stage(previous, record["signature"])
    verification = json.loads((previous / "backend_verification.json").read_text())
    execution = json.loads((previous / "backend/runtime.json").read_text())
    expected_weights = {r["filename"]: r["sha256"] for r in REGISTRY["weights"]}
    if (
        verification["original_T1_sha256"] != t1_hash
        or verification["source_commit"] != REGISTRY["source_commit"]
        or verification["model_sha256"] != expected_weights
        or verification["inference_code_sha256"]
        != sha256(PACKAGE / "regions_worker.py")
        or verification["runtime"]["versions"] != runtime["versions"]
        or execution["threads"] != threads
        or execution.get("status") != "complete"
    ):
        raise ValueError(
            "The reused inference does not match this T1, models, runtime and worker"
        )
    output = Path(output)
    if output.resolve().is_relative_to(previous):
        raise ValueError(
            "New inference output must be outside the source parcellation folder"
        )
    for source in previous.rglob("*"):
        relative = source.relative_to(previous)
        if not source.is_file() or relative.as_posix() in [
            "stage.json",
            "ownership.json",
        ]:
            continue
        target = output / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    json_write(
        output / "reuse_provenance.json",
        dict(
            source_stage_sha256=sha256(previous / "stage.json"),
            source_stage_signature=record["signature"],
            T1_sha256=t1_hash,
            all_original_inference_artifacts_verified=True,
            worker_and_model_checksums_match=True,
        ),
    )


@timed_phase("anatomical_regions_and_measurements")
def run(
    case_directory,
    output,
    *,
    python=None,
    cache=None,
    threads=4,
    ventricle_distance_mm=10.0,
    support_margin_mm=3.0,
    resume=False,
    progress=None,
    reuse_inference_from=None,
):
    from .regions_backend import infer, doctor, verify_cache, REGISTRY, default_cache

    if type(threads) is not int or not 1 <= threads <= 16:
        raise ValueError("Use 1 to 16 region inference threads")
    if (
        not np.isfinite(ventricle_distance_mm)
        or ventricle_distance_mm <= 0
        or not np.isfinite(support_margin_mm)
        or support_margin_mm < 0
    ):
        raise ValueError(
            "Valid positive ventricle distance and nonnegative support margin required"
        )
    case = input_case(case_directory)
    python = Path(python or sys.executable).expanduser().absolute()
    cache = Path(cache or default_cache()).expanduser().resolve()
    runtime = doctor(python, cache)
    code = {
        name: sha256(PACKAGE / name)
        for name in [
            "regional.py",
            "region_metrics.py",
            "spatial_cache.py",
            "regions_backend.py",
            "regions_worker.py",
            "regions_backend.json",
            "regions_labels.json",
            "core.py",
            "scene_pipeline.py",
            "scene_geometry.py",
            "slicer_regions.py",
            "slicer_pipeline.py",
            "slicer_viewer.py",
            "viewer_format.py",
            "export.py",
        ]
    }
    source_hashes = {
        key: sha256(value)
        for key, value in case["paths"].items()
        if key in ["T1", "tissues", "Uniform", "FLAIR", "WMH_native_FLAIR"]
    }
    manifest_hash = sha256(case["manifest"])
    registration_hash = (
        sha256(case["registration"]) if case["FLAIR_available"] else None
    )
    settings = dict(
        software_version=__version__,
        source_manifest_sha256=manifest_hash,
        source_sha256=source_hashes,
        source_FLAIR_registration_sha256=registration_hash,
        adapter_code=code,
        backend_release=REGISTRY["release"],
        backend_commit=REGISTRY["source_commit"],
        runtime=runtime["versions"],
        threads=threads,
        ventricle_distance_mm=ventricle_distance_mm,
        support_margin_mm=support_margin_mm,
    )
    signature = digest(settings)
    root = Path(output).absolute()
    if root.exists():
        if not resume:
            raise FileExistsError(
                "Choose a new region output directory or resume identical settings"
            )
        old = json.loads((root / "run.json").read_text())
        if old.get("signature") != signature:
            raise ValueError("Region resume inputs, code or settings differ")
        if (root / "regions.json").exists():
            return verify_regions(root)
    else:
        root.mkdir(parents=True)
        json_write(root / "run.json", dict(signature=signature, settings=settings))
    signatures = {}

    def report(event):
        json_write(root / "status.json", event)
        if progress:
            progress(event)

    def perform(name, operation):
        sig = digest(dict(pipeline=signature, stage=name))
        signatures[name] = sig
        return stage(root, name, sig, operation, report)

    try:
        if reuse_inference_from:
            perform(
                "parcellation",
                lambda p: copy_verified_inference(
                    reuse_inference_from, p, source_hashes["T1"], runtime, threads
                ),
            )
        else:
            perform(
                "parcellation",
                lambda p: infer(case["paths"]["T1"], p, python, cache, threads, report),
            )
        perform(
            "analysis",
            lambda p: analyze(
                case,
                root / "parcellation/backend",
                p,
                ventricle_distance_mm,
                support_margin_mm,
            ),
        )
        perform("review", lambda p: prepare_region_review(case, root / "analysis", p))
        if any(
            sha256(case["paths"][key]) != value for key, value in source_hashes.items()
        ):
            raise ValueError("Input data changed during region analysis")
        if sha256(case["manifest"]) != manifest_hash or (
            registration_hash is not None
            and sha256(case["registration"]) != registration_hash
        ):
            raise ValueError(
                "Source manifest or FLAIR registration changed during region analysis"
            )
        quality = json.loads((root / "analysis/region_quality.json").read_text())
        result = dict(
            status="complete",
            software_version=__version__,
            case_name=case["report"]["case_name"],
            signature=signature,
            settings=settings,
            stage_signatures=signatures,
            FLAIR_available=case["FLAIR_available"],
            review="review",
            region_label_count=95,
            source_MRI_bytes_preserved=True,
            source_tissue_and_lesion_masks_changed=False,
            anatomical_accuracy_established=False,
            inference_reused_from_verified_stage=bool(reuse_inference_from),
            quality=quality,
            mesh_and_ROAST_added=False,
        )
        result["sha256"] = {
            p.relative_to(root).as_posix(): sha256(p)
            for name in signatures
            for p in sorted((root / name).rglob("*"))
            if p.is_file()
        }
        json_write(root / "regions.json", result)
        verify_regions(root)
        report(dict(status="complete"))
        return result
    except BaseException as error:
        report(
            dict(status="failed", error_type=type(error).__name__, message=str(error))
        )
        raise


def build_scene(directory, slicer_executable, timeout=1200):
    directory = Path(directory).resolve()
    if (directory / "regions.json").is_file():
        verify_regions(directory)
        root = directory / "review"
    else:
        root = directory
    from .scene_pipeline import verify_review

    report = verify_review(root)
    if not report.get("regions"):
        raise ValueError("An anatomical-region review is required")
    exe = Path(slicer_executable).expanduser().absolute()
    if not exe.is_file():
        raise FileNotFoundError("Slicer executable required")
    for reopen in [False, True]:
        receipt = root / (
            "regional_scene_reopen_verification.json"
            if reopen
            else "regional_scene_verification.json"
        )
        if receipt.exists():
            continue
        env = os.environ.copy()
        env.update(
            UNIFORM_REGIONAL_REVIEW=str(root),
            UNIFORM_REGIONAL_BATCH="1",
            UNIFORM_REGIONAL_REOPEN="1" if reopen else "0",
        )
        command = [
            str(exe),
            "--no-main-window",
            "--ignore-slicerrc",
            "--no-splash",
            "--disable-cli-modules",
            "--python-script",
            str(root / "Open_Regions_in_Slicer.py"),
        ]
        with (
            root
            / ("Slicer_regions_reopen.log" if reopen else "Slicer_regions_build.log")
        ).open("w") as log:
            result = subprocess.run(
                command, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=timeout
            )
        if result.returncode:
            raise RuntimeError("Slicer region review failed; inspect the review log")
    saved = json.loads((root / "regional_scene_verification.json").read_text())
    reopened = json.loads(
        (root / "regional_scene_reopen_verification.json").read_text()
    )
    if sha256(root / saved["scene"]) != saved["scene_sha256"] or not reopened.get(
        "saved_scene_roundtrip_verified"
    ):
        raise ValueError("Region scene round-trip verification failed")
    return dict(
        status="verified",
        case_name=report["case_name"],
        scene=str(root / saved["scene"]),
        review_script=str(root / "Open_Regions_in_Slicer.py"),
        verification=saved,
        reopen_verification=reopened,
    )
