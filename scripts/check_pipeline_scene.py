"""Engineering geometry/empty-class scene fixture; no model accuracy is measured."""

from pathlib import Path
import argparse, json, tempfile
import numpy as np, nibabel as nib
from uniform_tissue_workbench.core import json_write, sha256
from uniform_tissue_workbench.forknet import SCHEMA
from uniform_tissue_workbench.quantify import (
    tissue_volumes,
    lesion_volumes,
    lesion_tissue_overlap,
    write_reports,
)
from uniform_tissue_workbench.scene_pipeline import build_scene


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--slicer", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--no-flair", action="store_true")
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="scene_fixture_", dir=a.output))
    artifacts = {}
    affine = np.array(
        [[0, -0.8, 0, 12], [-1.2, 0, 0, -22], [0, 0, 1.4, 13], [0, 0, 0, 1.0]]
    )
    shape = (8, 9, 10)
    values = (
        np.arange(np.prod(shape), dtype=np.float64).reshape(shape) * 0.123456789 + 0.137
    )
    base = nib.Nifti2Image(values, affine)
    base.header.set_xyzt_units("mm")
    base.set_qform(affine, 1)
    base.set_sform(affine, 1)
    flair_affine = affine.copy()
    flair_affine[:3, 3] += [2, 3, 1]
    native_flair = nib.Nifti1Image(values.astype(np.float32), flair_affine)
    native_flair.header.set_xyzt_units("mm")
    native_flair.set_qform(flair_affine, 1)
    native_flair.set_sform(flair_affine, 1)
    u = np.zeros(shape, np.uint8)
    u[1:-1, 1:-1, 1:-1] = 1
    labels = np.zeros_like(u)
    labels[2:5, 2:5, 2:5] = 6
    labels[4:6, 4:6, 4:6] = 7

    def save(key, array=None, template=base):
        filename = key + ".nii.gz"
        if array is None:
            im = template
        else:
            im = template.__class__(array, template.affine, template.header.copy())
            im.set_data_dtype(array.dtype)
        nib.save(im, root / filename)
        artifacts[key] = filename

    for key in ["T1", "T2", "T2_on_T1"]:
        save(key)
    save("Uniform", u)
    save("tissues", labels)
    save("confidence", np.ones(shape, np.float32) * 0.9)
    save("disagreement", np.zeros_like(u))
    save("unassigned_candidate", np.zeros_like(u))
    lesion = np.zeros_like(u)
    lesion[2, 2, 2] = 1
    lesion[3, 3, 3] = 1
    wmh = None
    if not a.no_flair:
        save("FLAIR", template=native_flair)
        save("FLAIR_on_T1")
        save("WMH_native_FLAIR", lesion, native_flair)
        save("WMH_on_T1", lesion)
        wmh = lesion_volumes(lesion, native_flair, "LST-AI engineering fixture", 0.5)
        wmh["tissue_overlap"] = lesion_tissue_overlap(lesion, labels, u, base, SCHEMA)
    rows, summary = tissue_volumes(labels, u.astype(bool), base, SCHEMA)
    write_reports(root / "measurements", rows, summary, wmh)
    artifacts.update(
        schema="labels.json",
        tissue_volumes="measurements/tissue_volumes.json",
        WMH_volumes="measurements/WMH_volumes.json",
    )
    json_write(root / "labels.json", SCHEMA)
    report = dict(
        status="complete",
        software_version="0.15.0",
        case_name="Engineering fixture",
        signature="engineering_fixture_not_inference",
        stage_signatures={},
        FLAIR_available=not a.no_flair,
        artifacts=artifacts,
        sha256={
            p.relative_to(root).as_posix(): sha256(p)
            for p in root.rglob("*")
            if p.is_file()
        },
    )
    json_write(root / "pipeline.json", report)
    result = build_scene(root, a.slicer)
    json_write(
        a.output
        / ("scene_fixture_no_FLAIR.json" if a.no_flair else "scene_fixture_FLAIR.json"),
        result,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
