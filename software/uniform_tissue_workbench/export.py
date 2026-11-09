"""Portable review export: native results and provenance without working model cubes."""

from pathlib import Path
import json, shutil, tempfile
import nibabel as nib
import numpy as np
from .core import sha256, json_write
from .pipeline import verify_pipeline
from .scene_pipeline import prepare_review, verify_review
from .viewer_format import write_native_nrrd

PACKAGE = Path(__file__).resolve().parent


def export_review(directory, output):
    case = Path(directory).resolve()
    pipeline = verify_pipeline(case)
    original_review = prepare_review(case)
    review = verify_review(original_review)
    out = Path(output).absolute()
    if out.exists():
        raise FileExistsError("Choose a new export directory")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".export-", dir=out.parent) as folder:
        root = Path(folder)
        (root / "volumes").mkdir()
        (root / "reports").mkdir()
        (root / "provenance").mkdir()
        volume_paths = {}
        for key in review["volumes"]:
            source = case / pipeline["artifacts"][key]
            suffix = ".nii.gz" if source.name.endswith(".nii.gz") else ".nii"
            target = root / "volumes" / (key + suffix)
            shutil.copyfile(source, target)
            if sha256(source) != sha256(target):
                raise ValueError("Export changed a native volume")
            image = nib.load(source)
            scaled = (
                float(getattr(image.dataobj, "slope", 1)) != 1
                or float(getattr(image.dataobj, "inter", 0)) != 0
            )
            if isinstance(image, nib.Nifti2Image) or scaled:
                viewer = root / "viewer" / (key + ".nrrd")
                write_native_nrrd(np.asarray(image.dataobj), image.affine, viewer)
                volume_paths[key] = viewer.relative_to(root).as_posix()
            else:
                volume_paths[key] = target.relative_to(root).as_posix()
        for name in [
            "tissue_volumes.json",
            "tissue_volumes.csv",
            "WMH_volumes.json",
            "WMH_summary.csv",
            "quality.json",
            "FLAIR_registration.json",
        ]:
            if (case / "measurements" / name).is_file():
                shutil.copyfile(case / "measurements" / name, root / "reports" / name)
        diagnostics = {}
        for source, key in [
            ("LST/WMH_probability_native_FLAIR.nii.gz", "WMH_probability_native_FLAIR"),
            ("tissues/unassigned_G4_output4.nii.gz", "unassigned_G4_probability"),
            ("tissues/ForkNet_head.nii.gz", "ForkNet_head"),
        ]:
            if (case / source).is_file():
                target = root / "volumes" / (key + ".nii.gz")
                shutil.copyfile(case / source, target)
                if sha256(target) != sha256(case / source):
                    raise ValueError("Export changed a diagnostic volume")
                diagnostics[key] = target.relative_to(root).as_posix()
        for source, dest in [
            ("pipeline.json", "source_pipeline.json"),
            ("prepared/preprocessing.json", "preprocessing.json"),
            ("tissues/inference.json", "ForkNet_inference.json"),
            ("tissues/labels.json", "labels.json"),
            ("LST/LST.json", "LST_inference.json"),
        ]:
            if (case / source).is_file():
                shutil.copyfile(case / source, root / "provenance" / dest)
        for source, dest in [
            ("slicer_pipeline.py", "Open_in_Slicer.py"),
            ("slicer_viewer.py", "viewer_helpers.py"),
            ("scene_geometry.py", "scene_geometry.py"),
        ]:
            shutil.copyfile(PACKAGE / source, root / dest)
        shutil.copyfile(
            original_review / "native_expectations.json",
            root / "native_expectations.json",
        )
        result = {
            k: v
            for k, v in review.items()
            if k not in ["sha256", "volumes", "viewer_update_history"]
        }
        result.update(
            software_version=pipeline["software_version"],
            volumes=volume_paths,
            optional_native_diagnostics=diagnostics,
            export_role="Native-volume review export; source_pipeline.json is provenance, not a manifest of all exported files",
            source_MRI_bytes_preserved=True,
        )
        result["sha256"] = {
            p.relative_to(root).as_posix(): sha256(p)
            for p in sorted(root.rglob("*"))
            if p.is_file()
        }
        json_write(root / "review.json", result)
        verify_review(root)
        root.rename(out)
    return out
