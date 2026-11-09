"""Strict, distinct GRACE-11 viewing contract; never reuses ForkNet identities."""

from pathlib import Path
import json, tempfile, shutil
import numpy as np
import nibabel as nib
from .core import sha256, verify_case
from .desktop_workflow import PROTOCOL, relative_path, validate_descriptor, atomic_json
from .desktop_api import image_info


def inspect(root, output):
    from .predict import verify_prediction
    from .models import MODEL
    from .viewer_format import write_native_nrrd, verify_native_nrrd

    root = Path(root).resolve()
    output = Path(output).resolve()
    if output.is_relative_to(root):
        raise ValueError("Place viewing descriptors outside the frozen GRACE result")
    prediction = verify_prediction(root)
    if prediction.get("model") != MODEL:
        raise ValueError("The pinned GRACE model identity is required")
    case = root / "review_case"
    report = verify_case(case)
    schema = json.loads(Path(__file__).with_name("grace11_labels.json").read_text())
    if (
        report["schema"] != schema
        or report.get("label_role") != "prediction"
        or report.get("label_provenance", {}).get("model_id") != MODEL["id"]
    ):
        raise ValueError("GRACE prediction ontology/provenance mismatch")
    assets = []
    paths = {}
    for key, role, kind in [
        ("T1", "MRI", "volume"),
        ("tissues", "tissue_labels", "labelmap"),
        ("Uniform", "Uniform", "labelmap"),
    ]:
        p = relative_path(case, report["artifacts"][role], must_exist=True)
        paths[key] = p
        asset = dict(
            key=key,
            path=p.relative_to(root).as_posix(),
            kind=kind,
            sha256=sha256(p),
            image=image_info(p),
        )
        if key == "tissues":
            asset.update(labels=schema["labels"], version="GRACE original")
        if key == "Uniform":
            asset["labels"] = [
                dict(id=1, name="Whole_head_foreground", rgba=[0, 0.85, 0.9, 1])
            ]
        assets.append(asset)
    image = nib.load(paths["T1"])
    ml = abs(float(np.linalg.det(image.affine[:3, :3]))) / 1000
    rows = [
        dict(
            id=r["id"],
            name=r["name"],
            voxels=r["voxels"],
            volume_ml=r["volume_ml"],
            inside_head_voxels=r["voxels_inside_uniform"],
            inside_head_volume_ml=r["voxels_inside_uniform"] * ml,
            outside_head_volume_ml=r["voxels_outside_uniform"] * ml,
        )
        for r in report["tissue_coverage"]
    ]
    result = dict(
        format=PROTOCOL,
        status="verified",
        software_version=__import__("uniform_tissue_workbench").__version__,
        source_software_version=prediction.get("software_version"),
        case_name=prediction["case_name"],
        result_kind="grace",
        ontology="grace-11-v1",
        refinement_verified=False,
        result_relative=".",
        manifest_path="prediction.json",
        manifest_sha256=sha256(root / "prediction.json"),
        labels=schema["labels"],
        assets=assets,
        tissues=rows,
        summary=dict(
            native_voxels=int(np.prod(image.shape)),
            orthogonal_slices=sum(image.shape),
            priority_regions=None,
        ),
        quality=report["quality"],
        FLAIR_available=False,
        native_LST_candidate_volume_ml=None,
        lesion_report={},
        anatomical_accuracy_established=False,
        mask_smoothing=False,
        review_required=True,
        source_files_modified=False,
        notes_edit_voxels=False,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    viewer_dir = None
    try:
        for asset in assets:
            im = nib.load(paths[asset["key"]])
            if not isinstance(im, nib.Nifti2Image):
                continue
            if viewer_dir is None:
                viewer_dir = Path(
                    tempfile.mkdtemp(prefix="grace-viewer-", dir=output.parent)
                )
            p = viewer_dir / (asset["key"] + ".nrrd")
            values = np.asarray(im.dataobj)
            write_native_nrrd(values, im.affine, p)
            verify_native_nrrd(p, values, im.affine)
            asset.update(
                viewer_path=p.relative_to(output.parent).as_posix(),
                viewer_sha256=sha256(p),
            )
        validate_descriptor(
            root, result, check_hashes=True, cache_directory=output.parent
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
        result_kind="grace",
        refinement_verified=False,
    )
