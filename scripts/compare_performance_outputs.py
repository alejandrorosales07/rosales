"""Compare scientific payloads across releases, excluding version/timing prose."""

from pathlib import Path
import argparse, hashlib, json
import nibabel as nib
import numpy as np


def compare(before, after):
    before, after = Path(before), Path(after)
    names = {
        p.relative_to(before)
        for p in before.rglob("*")
        if p.is_file()
        and not any(v.startswith(".") for v in p.relative_to(before).parts)
    }
    other = {
        p.relative_to(after)
        for p in after.rglob("*")
        if p.is_file()
        and not any(v.startswith(".") for v in p.relative_to(after).parts)
    }
    assert names == other, ("file inventory changed", names ^ other)
    checks = []
    scientific_reports = {
        "audit.json",
        "all_label_review.json",
        "class_inventory.json",
        "refinement.json",
        "tissue_volumes.json",
        "transitions.json",
        "quality_before.json",
        "quality_after.json",
        "all_tissue_quality_before.json",
        "all_tissue_quality_after.json",
        "spatial_review_queue.json",
        "WMH_final_tissue_review.json",
        "contact_sheet_coverage.json",
    }
    for name in sorted(names):
        a, b = before / name, after / name
        if str(name).endswith((".nii", ".nii.gz")):
            x, y = nib.load(a), nib.load(b)
            vx, vy = np.asanyarray(x.dataobj), np.asanyarray(y.dataobj)
            assert x.header.binaryblock == y.header.binaryblock, str(name) + " header"
            assert np.array_equal(x.affine, y.affine), str(name) + " affine"
            assert (
                vx.dtype == vy.dtype
                and vx.shape == vy.shape
                and vx.tobytes() == vy.tobytes()
            ), str(name) + " voxels"
            checks.append(
                dict(
                    path=str(name),
                    kind="native_image_exact",
                    file_bytes_identical=a.read_bytes() == b.read_bytes(),
                )
            )
        elif name.suffix in [".csv", ".nrrd"]:
            assert a.read_bytes() == b.read_bytes(), str(name)
            checks.append(dict(path=str(name), kind="bytes_exact"))
        elif name.suffix == ".npz":
            with (
                np.load(a, allow_pickle=False) as x,
                np.load(b, allow_pickle=False) as y,
            ):
                assert set(x.files) == set(y.files), str(name)
                for key in x.files:
                    assert (
                        x[key].dtype == y[key].dtype
                        and x[key].shape == y[key].shape
                        and x[key].tobytes() == y[key].tobytes()
                    ), (str(name), key)
            checks.append(dict(path=str(name), kind="arrays_exact"))
        elif name.name in scientific_reports:
            assert json.loads(a.read_text()) == json.loads(b.read_text()), str(name)
            checks.append(dict(path=str(name), kind="measurements_exact"))
    assert any(x["kind"] == "native_image_exact" for x in checks)
    assert any(x["path"].endswith(".csv") for x in checks)
    return dict(
        status="passed",
        checks=checks,
        compared_artifacts=len(checks),
        version_and_provenance_metadata_may_differ=True,
        neural_inference_rerun=False,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--before", type=Path, required=True)
    p.add_argument("--after", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    result = compare(a.before, a.after)
    a.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))
