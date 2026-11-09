"""Small engineering fixture for region UI and geometry; never an anatomical benchmark."""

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
from uniform_tissue_workbench.regional import (
    input_case,
    analyze,
    prepare_region_review,
    build_scene,
)


def make_fixture(output, flair=True):
    root = Path(tempfile.mkdtemp(prefix="regional_fixture_", dir=output))
    artifacts = {}
    affine = np.array(
        [[0, -0.8, 0, 12], [-1.2, 0, 0, -22], [0, 0, 1.4, 13], [0, 0, 0, 1.0]]
    )
    shape = (12, 13, 14)
    values = (
        np.arange(np.prod(shape), dtype=np.float64).reshape(shape) * 0.123456789 + 0.137
    )
    base = nib.Nifti2Image(values, affine)
    base.header.set_xyzt_units("mm")
    base.set_qform(affine, 1)
    base.set_sform(affine, 1)
    fa = affine.copy()
    fa[:3, 3] += [2, 3, 1]
    f = nib.Nifti1Image(values.astype(np.float32), fa)
    f.header.set_xyzt_units("mm")
    f.set_qform(fa, 1)
    f.set_sform(fa, 1)

    def save(key, array=None, template=base):
        filename = key + ".nii.gz"
        im = (
            template
            if array is None
            else template.__class__(array, template.affine, template.header.copy())
        )
        if array is not None:
            im.set_data_dtype(array.dtype)
        nib.save(im, root / filename)
        artifacts[key] = filename

    uniform = np.zeros(shape, np.uint8)
    uniform[1:-1, 1:-1, 1:-1] = 1
    tissues = np.zeros(shape, np.uint8)
    tissues[3:8, 2:6, 2:6] = 6
    tissues[7:9, 3:7, 3:7] = 7
    tissues[0, 0, 0] = 6
    for key in ["T1", "T2", "T2_on_T1"]:
        save(key)
    for key, array in [
        ("Uniform", uniform),
        ("tissues", tissues),
        ("confidence", np.full(shape, 0.9, np.float32)),
        ("disagreement", np.zeros(shape, np.uint8)),
        ("unassigned_candidate", np.zeros(shape, np.uint8)),
    ]:
        save(key, array)
    lesion = np.zeros(shape, np.uint8)
    lesion[3, 2, 2] = lesion[4, 5, 5] = lesion[0, 0, 0] = 1
    wmh = None
    if flair:
        save("FLAIR", template=f)
        save("FLAIR_on_T1")
        save("WMH_native_FLAIR", lesion, f)
        save("WMH_on_T1", lesion)
        wmh = lesion_volumes(lesion, f, "LST-AI engineering fixture", 0.5)
        wmh["tissue_overlap"] = lesion_tissue_overlap(
            lesion, tissues, uniform, base, SCHEMA
        )
        matrix = np.eye(4)
        matrix[:3, 3] = [2, 3, 1]
        json_write(
            root / "measurements/FLAIR_registration.json",
            dict(fixed_RAS_to_moving_RAS=matrix.tolist()),
        )
    rows, summary = tissue_volumes(tissues, uniform.astype(bool), base, SCHEMA)
    write_reports(root / "measurements", rows, summary, wmh)
    json_write(root / "labels.json", SCHEMA)
    artifacts.update(
        schema="labels.json",
        tissue_volumes="measurements/tissue_volumes.json",
        WMH_volumes="measurements/WMH_volumes.json",
    )
    manifest = dict(
        status="complete",
        software_version="0.16.0",
        case_name="Engineering fixture",
        signature="engineering_fixture_not_neural_inference",
        stage_signatures={},
        FLAIR_available=flair,
        artifacts=artifacts,
        sha256={
            p.relative_to(root).as_posix(): sha256(p)
            for p in root.rglob("*")
            if p.is_file()
        },
    )
    json_write(root / "pipeline.json", manifest)
    regions = np.zeros(shape, np.uint16)
    regions[3:6, 2:4, 2:4] = 2
    regions[7:9, 2:4, 2:4] = 41
    for point, label in [
        ((2, 3, 3), 1002),
        ((9, 3, 3), 2002),
        ((4, 5, 5), 17),
        ((8, 5, 5), 53),
        ((6, 4, 4), 4),
        ((3, 8, 8), 1028),
        ((8, 8, 8), 2028),
    ]:
        regions[point] = label
    backend = root / "backend"
    backend.mkdir()
    support = np.zeros(shape, np.uint8)
    support[2:-2, 2:-2, 2:-2] = 1
    for name, array in [("regions_model", regions), ("brain_support_model", support)]:
        im = base.__class__(array, base.affine, base.header.copy())
        im.set_data_dtype(array.dtype)
        nib.save(im, backend / (name + ".nii.gz"))
    case = input_case(root)
    analysis = root / "analysis"
    analysis.mkdir()
    analyze(case, backend, analysis)
    review = root / "regional_review"
    review.mkdir()
    prepare_region_review(case, analysis, review)
    return root, review


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--slicer", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--no-flair", action="store_true")
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    root, review = make_fixture(a.output, not a.no_flair)
    result = build_scene(review, a.slicer)
    json_write(root / "fixture_result.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
