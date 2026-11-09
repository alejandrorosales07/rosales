"""Verified, data-only boundary between processing workers and the desktop UI."""

from pathlib import Path
import hashlib, json, os, sys, tempfile, shutil
import numpy as np
import nibabel as nib
from . import __version__
from .core import sha256, validate_image
from .desktop_workflow import (
    PROTOCOL,
    NAMED_IDS,
    select_result,
    relative_path,
    atomic_json,
    validate_descriptor,
)


def image_info(path):
    image = nib.load(path)
    values = validate_image(image)
    return dict(
        shape=list(image.shape),
        affine_RAS=image.affine.tolist(),
        data_sha256=hashlib.sha256(
            np.ascontiguousarray(values, dtype="<f8").tobytes()
        ).hexdigest(),
        data_hash_format="little-endian-float64-C-order-IJK",
        source_forms={
            k: a.tolist()
            for k in ["qform", "sform"]
            if (a := getattr(image, "get_" + k)(coded=True)[0]) is not None
        },
    )


def _labels():
    schema = json.loads(Path(__file__).with_name("forknet15_labels.json").read_text())
    return [r for r in schema["labels"] if r["id"] in NAMED_IDS]


def _verify_pipeline_links(root):
    from .pipeline import verify_pipeline

    pipeline = verify_pipeline(root)
    if (root / "regional").exists():
        from .regional import verify_regions

        regional = verify_regions(root / "regional")
        if regional["settings"]["source_manifest_sha256"] != sha256(
            root / "pipeline.json"
        ):
            raise ValueError("Regions refer to another pipeline")
    return pipeline


def inspect(directory, output, *, require_refined=False):
    requested = Path(directory).expanduser().resolve()
    output = Path(output).expanduser().resolve()
    if output.is_relative_to(requested):
        raise ValueError(
            "Desktop verification records must be outside the frozen result"
        )
    selected, kind = select_result(requested, require_refined=require_refined)
    if kind == "grace":
        from .grace_desktop import inspect as inspect_grace

        return inspect_grace(selected, output)
    labels = _labels()
    assets = []

    def add(key, path, asset_kind, *, native=None, schema=None, version=None):
        path = Path(path).resolve()
        if not path.is_relative_to(requested) or not path.is_file():
            raise ValueError(
                "Review asset is outside the selected result or missing: " + key
            )
        asset = dict(
            key=key,
            path=path.relative_to(requested).as_posix(),
            kind=asset_kind,
            sha256=sha256(path),
        )
        if native is not None:
            asset["image"] = image_info(native)
        if schema is not None:
            asset["labels"] = schema
        if version is not None:
            asset["version"] = version
        assets.append(asset)

    def load(path):
        return json.loads(Path(path).read_text())

    regions_schema = load(Path(__file__).with_name("regions_labels.json"))["labels"]
    if kind == "anatomy":
        from .anatomy_workflow import verify

        if selected != requested and (requested / "pipeline.json").is_file():
            _verify_pipeline_links(requested)
        report = verify(selected)
        manifest = selected / "anatomy.json"
        if (
            selected != requested
            and (requested / "regional/review/review.json").is_file()
            and report["source_manifest_sha256"]
            != sha256(requested / "regional/review/review.json")
        ):
            raise ValueError("Refined result refers to another regional review")
        primary = selected / "source/T1.nii.gz"
        tissue = selected / "tissues_revised.nii.gz"
        add("T1", selected / report["viewer_mri"], "volume", native=primary)
        add(
            "tissues",
            selected / "Tissues_Revised.seg.nrrd",
            "segmentation",
            native=tissue,
            schema=labels,
            version="revised",
        )
        add(
            "original",
            selected / "Tissues_Original.seg.nrrd",
            "segmentation",
            native=selected / "source/tissues.nii.gz",
            schema=labels,
            version="original",
        )
        if (selected / "Tissues_Previous.seg.nrrd").is_file():
            add(
                "previous",
                selected / "Tissues_Previous.seg.nrrd",
                "segmentation",
                native=selected / "evidence/previous_tissues.nii.gz",
                schema=labels,
                version="previous",
            )
        for key, name in [("T2", "T2_on_T1"), ("FLAIR", "FLAIR_on_T1")]:
            p = selected / "source" / (name + ".nii.gz")
            if p.is_file():
                add(key, p, "volume", native=p)
        for key, name, schema in [
            (
                "Uniform",
                "Uniform",
                [dict(id=1, name="Whole_head_foreground", rgba=[0, 0.85, 0.9, 1])],
            ),
            (
                "WMH",
                "WMH_on_T1",
                [dict(id=1, name="LST_candidate", rgba=[1, 0.1, 0.2, 1])],
            ),
            ("regions", "regions", regions_schema),
        ]:
            p = selected / "source" / (name + ".nii.gz")
            if p.is_file():
                add(key, p, "labelmap", native=p, schema=schema)
        for key, stem, name in [
            ("withheld", "Unclassified_head", "unclassified_head"),
            ("changes", "Tissue_changes", "changes"),
            ("pending", "Unresolved_candidates", "unresolved_candidates"),
        ]:
            p = selected / (stem + ".seg.nrrd")
            if p.is_file():
                add(key, p, "segmentation", native=selected / (name + ".nii.gz"))
        volumes = load(selected / "tissue_volumes.json")
        wmh = load(selected / "WMH_final_tissue_review.json")
        queue = load(selected / "spatial_review_queue.json")
        quality = load(selected / "all_tissue_quality_after.json")
        for key, name, ft in [
            ("queue", "spatial_review_queue.json", "json"),
            ("review_support", "review_support.json", "json"),
            ("volumes", "tissue_volumes.json", "json"),
            ("tissue_table", "all_label_volumes_and_review.csv", "csv"),
            ("lesion_report", "WMH_final_tissue_review.json", "json"),
        ]:
            add(key, selected / name, ft)
        summary = dict(
            changed_voxels=report["changed_voxels"],
            withheld_voxels=report["quarantined_voxels"],
            native_voxels=report["all_voxels_inspected"],
            orthogonal_slices=report["orthogonal_slices_inspected"],
            priority_regions=len(queue["items"]),
            priority_voxels=queue["priority_voxels"],
        )
    else:
        if kind == "pipeline":
            pipeline = _verify_pipeline_links(selected)
            if (selected / "regional/regions.json").is_file():
                from .regional import verify_regions

                verify_regions(selected / "regional")
                review = selected / "regional/review"
            else:
                review = selected / "review"
        elif kind == "regions":
            from .regional import verify_regions

            verify_regions(selected)
            review = selected / "review"
        else:
            review = selected
        from .scene_pipeline import verify_review

        report = verify_review(review)
        manifest = review / "review.json"
        paths = {
            k: relative_path(review, v, must_exist=True)
            for k, v in report["volumes"].items()
        }
        primary = paths["T1"]
        tissue = paths["tissues"]
        if primary.suffix == ".nrrd":
            if kind != "pipeline":
                raise ValueError("Native NIfTI source is required for this review type")
            native = {
                k: relative_path(selected, pipeline["artifacts"][k], must_exist=True)
                for k in ["T1", "tissues", "Uniform"]
            }
            add("T1", primary, "volume", native=native["T1"])
            add(
                "tissues",
                tissue,
                "labelmap",
                native=native["tissues"],
                schema=labels,
                version="original",
            )
            primary = native["T1"]
            tissue = native["tissues"]
            for key, name in [("T2", "T2_on_T1"), ("FLAIR", "FLAIR_on_T1")]:
                if name in paths:
                    add(
                        key,
                        paths[name],
                        "volume",
                        native=relative_path(
                            selected, pipeline["artifacts"][name], must_exist=True
                        ),
                    )
            for key, name, schema in [
                (
                    "Uniform",
                    "Uniform",
                    [dict(id=1, name="Whole_head_foreground", rgba=[0, 0.85, 0.9, 1])],
                ),
                (
                    "WMH",
                    "WMH_on_T1",
                    [dict(id=1, name="LST_candidate", rgba=[1, 0.1, 0.2, 1])],
                ),
            ]:
                if name in paths:
                    add(
                        key,
                        paths[name],
                        "labelmap",
                        native=relative_path(
                            selected, pipeline["artifacts"][name], must_exist=True
                        ),
                        schema=schema,
                    )
        else:
            add("T1", primary, "volume", native=primary)
            add(
                "tissues",
                tissue,
                "labelmap",
                native=tissue,
                schema=labels,
                version="original",
            )
            for key, name in [("T2", "T2_on_T1"), ("FLAIR", "FLAIR_on_T1")]:
                if name in paths:
                    add(key, paths[name], "volume", native=paths[name])
            for key, name, schema in [
                (
                    "Uniform",
                    "Uniform",
                    [dict(id=1, name="Whole_head_foreground", rgba=[0, 0.85, 0.9, 1])],
                ),
                (
                    "WMH",
                    "WMH_on_T1",
                    [dict(id=1, name="LST_candidate", rgba=[1, 0.1, 0.2, 1])],
                ),
                ("regions", "regions", regions_schema),
            ]:
                if name in paths:
                    add(key, paths[name], "labelmap", native=paths[name], schema=schema)
        volumes = report["tissues"]
        wmh = report.get("WMH", {})
        quality = report.get("quality", {})
        shape = nib.load(primary).shape
        summary = dict(
            native_voxels=int(np.prod(shape)),
            orthogonal_slices=sum(shape),
            priority_regions=None,
        )
    values = validate_image(nib.load(tissue), label=True)
    if not np.isin(values, [0, *NAMED_IDS]).all():
        raise ValueError(
            "Desktop review requires confirmed tissue identities; channel 13 remains unverified"
        )
    image = nib.load(primary)
    ml = abs(float(np.linalg.det(image.affine[:3, :3]))) / 1000
    rows = [
        dict(
            id=r["id"],
            name=r.get("tissue", r.get("name")),
            voxels=r["voxels"],
            volume_ml=r["volume_ml"],
            inside_head_voxels=r["voxels_inside_Uniform"],
            inside_head_volume_ml=float(r["voxels_inside_Uniform"] * ml),
            outside_head_volume_ml=r["volume_outside_Uniform_ml"],
        )
        for r in volumes["tissues"]
        if r["id"] in NAMED_IDS
    ]
    result = dict(
        format=PROTOCOL,
        status="verified",
        software_version=__version__,
        source_software_version=report.get("software_version"),
        case_name=report["case_name"],
        result_kind=kind,
        refinement_verified=kind == "anatomy",
        result_relative=selected.relative_to(requested).as_posix(),
        manifest_path=manifest.relative_to(requested).as_posix(),
        manifest_sha256=sha256(manifest),
        labels=labels,
        assets=assets,
        tissues=rows,
        summary=summary,
        quality=quality,
        FLAIR_available=bool(
            wmh.get("FLAIR_available", report.get("FLAIR_available", False))
        ),
        native_LST_candidate_volume_ml=wmh.get(
            "native_candidate_volume_ml", wmh.get("total_lesion_volume_ml")
        ),
        lesion_report=wmh,
        anatomical_accuracy_established=False,
        mask_smoothing=False,
        review_required=True,
        source_files_modified=False,
        notes_edit_voxels=False,
    )
    # Slicer's native reader does not accept NIfTI-2. Keep the scientific
    # files frozen and place exact, independently verified viewing copies
    # beside the descriptor. A fresh directory preserves earlier reviews.
    output.parent.mkdir(parents=True, exist_ok=True)
    viewer_dir = None
    try:
        from .viewer_format import write_native_nrrd, verify_native_nrrd

        for asset in assets:
            if asset["kind"] not in ["volume", "labelmap"]:
                continue
            source = relative_path(requested, asset["path"], must_exist=True)
            if not source.name.endswith((".nii", ".nii.gz")):
                continue
            image = nib.load(source)
            if not isinstance(image, nib.Nifti2Image):
                continue
            if viewer_dir is None:
                viewer_dir = Path(tempfile.mkdtemp(prefix="viewer-", dir=output.parent))
            path = viewer_dir / (asset["key"] + ".nrrd")
            values = np.asarray(image.dataobj)
            write_native_nrrd(values, image.affine, path)
            verify_native_nrrd(path, values, image.affine)
            asset.update(
                viewer_path=path.relative_to(output.parent).as_posix(),
                viewer_sha256=sha256(path),
            )
        validate_descriptor(
            requested, result, check_hashes=True, cache_directory=output.parent
        )
        atomic_json(output, result)
    except BaseException:
        if viewer_dir is not None:
            shutil.rmtree(viewer_dir)
        raise
    return dict(
        format=PROTOCOL,
        status="verified",
        output=str(output),
        descriptor_sha256=sha256(output),
        case_name=result["case_name"],
        result_kind=kind,
        refinement_verified=kind == "anatomy",
    )


def check_runtime(
    cache,
    *,
    regions_python=None,
    regions_cache=None,
    flair=False,
    output_directory=None,
):
    from .pipeline_models import doctor

    cache = Path(cache).expanduser().resolve()
    if sys.version_info[:2] != (3, 12) or sys.platform != "linux":
        raise ValueError(
            "The current processing environment requires Linux/WSL and Python 3.12"
        )
    runtime = doctor(
        cache / "forknet",
        cache / "lst" if flair else None,
        cache / "hd-bet" if flair else None,
    )
    if runtime["status"] != "ready":
        raise ValueError(
            "Processing dependencies are missing: " + ", ".join(runtime["missing"])
        )
    expected = {
        "numpy": "2.3.5",
        "scipy": "1.17.0",
        "nibabel": "5.4.0",
        "torch": "2.6.0",
        "h5py": "3.15.1",
        "SimpleITK": "2.5.3",
    }
    for name, version in expected.items():
        if runtime["versions"].get(name, "").split("+")[0] != version:
            raise ValueError(
                "The desktop processing runtime does not match the pinned version: "
                + name
            )
    region = None
    if regions_python:
        from .regions_backend import doctor as region_doctor

        region = region_doctor(regions_python, regions_cache or cache / "regions")
    from .resources import resource_snapshot

    resources = resource_snapshot(output_directory or Path.home())
    return dict(
        format=PROTOCOL,
        status="ready",
        software_version=__version__,
        python=sys.executable,
        home=str(Path.home()),
        runtime=runtime,
        regions=region,
        FLAIR_ready=bool(flair),
        resources=resources,
    )


def job_status(control, token):
    from .desktop_workflow import read_json
    from .job import process_identity

    path = Path(control)
    if not path.is_file():
        return dict(format=PROTOCOL, status="not_started", running=False)
    record = read_json(path, 1024 * 1024)
    if record.get("token") != token:
        raise ValueError("Private job identity differs")
    active = False
    if record.get("status") == "running":
        try:
            active = process_identity(int(record["pid"])) == record["identity"]
        except (OSError, ProcessLookupError):
            pass
    return dict(
        format=PROTOCOL, status="running" if active else "stopped", running=active
    )
