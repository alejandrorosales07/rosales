"""Freeze explicitly supplied MRI, tissue labels and head envelope for FEM input."""

from pathlib import Path
import shutil
import tempfile
import nibabel as nib
import numpy as np
from . import __version__
from .core import json_write, sha256, validate_image
from .fem_materials import read_materials, inspect_labels
from .fem_domain import load_case


def verify(directory):
    import json

    root = Path(directory).resolve()
    report = json.loads((root / "fem_input.json").read_text())
    if report.get("status") != "complete":
        raise ValueError("FEM input import incomplete")
    for name, expected in report["sha256"].items():
        path = root / name
        if (
            not path.resolve().is_relative_to(root)
            or not path.is_file()
            or sha256(path) != expected
        ):
            raise ValueError("Changed FEM input artifact: " + name)
    return report


def run(t1, tissues, uniform, output, *, materials=None, case_name="Imported_head"):
    if (
        not isinstance(case_name, str)
        or not case_name.strip()
        or any(c in case_name for c in "\n\r\0")
    ):
        raise ValueError("Single-line case name required")
    paths = {
        k: Path(v).expanduser().resolve()
        for k, v in [("T1", t1), ("tissues", tissues), ("Uniform", uniform)]
    }
    for path in paths.values():
        if not path.name.lower().endswith((".nii", ".nii.gz")):
            raise ValueError("Single-file NIfTI inputs required")
    hashes = {k: sha256(p) for k, p in paths.items()}
    images = {k: nib.load(p) for k, p in paths.items()}
    validate_image(images["T1"])
    arrays = {k: validate_image(images[k], label=True) for k in ["tissues", "Uniform"]}
    if any(
        im.shape != images["T1"].shape
        or not np.array_equal(im.affine, images["T1"].affine)
        for im in images.values()
    ):
        raise ValueError("Imported images must have identical original native grids")
    profile = read_materials(materials)
    audit = inspect_labels(
        arrays["tissues"], images["T1"], profile, arrays["Uniform"], exploratory=True
    )
    target = Path(output).expanduser().absolute()
    if target.exists():
        raise FileExistsError("Choose a new import folder")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".fem-input-", dir=target.parent
    ) as directory:
        work = Path(directory)
        (work / "volumes").mkdir()
        volumes = {}
        for key, path in paths.items():
            suffix = ".nii.gz" if path.name.lower().endswith(".nii.gz") else ".nii"
            destination = work / "volumes" / (key + suffix)
            shutil.copyfile(path, destination)
            if sha256(destination) != hashes[key] or sha256(path) != hashes[key]:
                raise ValueError("Input changed during import")
            volumes[key] = destination.relative_to(work).as_posix()
        json_write(work / "materials.json", profile)
        record = dict(
            status="complete",
            software_version=__version__,
            case_name=case_name,
            source="Explicit user-supplied MRI and segmentation; no new inference or anatomical validation",
            input_mode="frozen_native_NIfTI_import",
            volumes=volumes,
            FLAIR_available=False,
            imported_source_sha256=hashes,
            preflight=audit,
            source_MRI_values_preserved=True,
            source_labels_changed=False,
            anatomical_accuracy_established=False,
            clinical_validation=False,
            materials_file="materials.json",
            note="Pass --materials materials.json when using this custom definition set",
        )
        record["sha256"] = {
            p.relative_to(work).as_posix(): sha256(p)
            for p in work.rglob("*")
            if p.is_file()
            and not any(part.startswith(".") for part in p.relative_to(work).parts)
        }
        json_write(work / "fem_input.json", record)
        load_case(work)
        work.rename(target)
    return record
