"""Independent native-file, count and offline-viewer release checks.

Requires nibabel, NumPy, slicerio 1.4 and Node. This checks engineering
consistency; it does not determine anatomical truth or execute the Slicer GUI.
"""

from pathlib import Path
import argparse, base64, csv, gzip, hashlib, json, subprocess
import numpy as np
import nibabel as nib
import slicerio


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(root, previous):
    root = Path(root).resolve()
    previous = Path(previous).resolve()
    load = lambda name: np.asarray(nib.load(root / name).dataobj)
    report = json.loads((root / "anatomy.json").read_text())
    schema = json.loads((root / "schema.json").read_text())
    image = nib.load(root / "source/T1.nii.gz")
    raw = load("source/tissues.nii.gz")
    new = load("tissues_revised.nii.gz")
    u = load("source/Uniform.nii.gz")
    change = load("changes.nii.gz")
    flags = load("all_label_flags.nii.gz")
    prior = load("evidence/previous_tissues.nii.gz")
    unknown = load("unclassified_head.nii.gz")
    pending = load("unresolved_candidates.nii.gz")
    assert (
        flags.dtype == np.uint16
        and set(np.unique(new)) <= {0, *[r["id"] for r in schema["labels"]]}
        and len(schema["labels"]) == 14
    )
    assert all(r["id"] != 13 for r in schema["labels"])
    assert np.array_equal(raw != new, change > 0) and np.array_equal(
        unknown > 0, np.isin(change, [4, 5, 7, 9])
    )
    assert not np.any((unknown > 0) & ((u == 0) | (new != 0)))
    for key, expected in report["source_sha256"].items():
        path = root / "source" / (key + ".nii.gz")
        assert digest(path) == expected == digest(previous / "source" / path.name)
    for name in [
        "tissues_revised.nii.gz",
        "changes.nii.gz",
        "unclassified_head.nii.gz",
        "unresolved_candidates.nii.gz",
        "all_label_flags.nii.gz",
    ]:
        other = nib.load(root / name)
        assert other.shape == image.shape and np.array_equal(other.affine, image.affine)
        for kind in ["qform", "sform"]:
            actual, code = getattr(other, "get_" + kind)(coded=True)
            expected, expected_code = getattr(image, "get_" + kind)(coded=True)
            assert code == expected_code and (
                actual is None and expected is None or np.array_equal(actual, expected)
            )
    segs = {}
    for name, expected in [
        ("Tissues_Original", raw),
        ("Tissues_Previous", prior),
        ("Tissues_Revised", new),
        ("Unclassified_head", unknown),
        ("Tissue_changes", change),
        ("Unresolved_candidates", pending),
    ]:
        path = root / (name + ".seg.nrrd")
        if not path.is_file():
            assert not expected.any()
            continue
        segmentation = slicerio.read_segmentation(str(path))
        assert np.array_equal(segmentation["voxels"], expected)
        assert np.array_equal(
            np.diag([-1, -1, 1, 1]) @ segmentation["ijkToLPS"], image.affine
        )
        if name.startswith("Tissues_"):
            assert {v["labelValue"]: v["name"] for v in segmentation["segments"]} == {
                v["id"]: v["name"] for v in schema["labels"]
            }
        parameters = {
            v["name"]: v["value"] for v in segmentation["conversionParameters"]
        }
        assert (
            float(parameters["Smoothing factor"])
            == float(parameters["Decimation factor"])
            == 0
        )
        segs[name] = dict(
            array_exact=True,
            geometry_exact=True,
            names_and_IDs_checked=name.startswith("Tissues_"),
            smoothing=0,
        )
    coverage = json.loads((root / "contact_sheet_coverage.json").read_text())
    covered = {axis: [] for axis in range(3)}
    for name in coverage["files"]:
        _, axis, _, first, last = Path(name).stem.split("_")
        covered[int(axis)].extend(range(int(first), int(last) + 1))
        assert (root / "all_slice_contact_sheets" / name).is_file()
    assert all(
        covered[axis] == list(range(image.shape[axis])) for axis in range(3)
    ) and coverage["slices"] == sum(image.shape)
    with (root / "all_label_slice_review.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 14 * sum(image.shape)
    for definition in schema["labels"]:
        k = definition["id"]
        mask = new == k
        signals = mask & (flags > 0)
        for axis in range(3):
            selected = [
                r for r in rows if int(r["label_id"]) == k and int(r["axis"]) == axis
            ]
            assert [int(v["slice"]) for v in selected] == list(range(image.shape[axis]))
            axes = tuple(i for i in range(3) if i != axis)
            assert np.array_equal(
                [int(v["label_voxels"]) for v in selected], mask.sum(axis=axes)
            )
            assert np.array_equal(
                [int(v["review_signal_voxels"]) for v in selected],
                signals.sum(axis=axes),
            )
    volumes = json.loads((root / "tissue_volumes.json").read_text())
    ml = abs(np.linalg.det(image.affine[:3, :3])) / 1000
    for row in volumes["tissues"]:
        mask = new == row["id"]
        assert row["voxels"] == int(mask.sum()) and row["voxels_inside_Uniform"] == int(
            (mask & (u > 0)).sum()
        )
        assert np.isclose(row["volume_ml"], mask.sum() * ml, rtol=0, atol=1e-10)
    html = (root / "review.html").read_text()
    payload = json.loads(
        html.split('<script type="application/json" id="data">')[1].split("</script>")[
            0
        ]
    )
    exact = dict(
        original=raw,
        revised=new,
        previous=prior,
        flags=flags,
        changes=change,
        foreground=u,
    )
    if (root / "source/WMH_on_T1.nii.gz").is_file():
        exact["WMH"] = load("source/WMH_on_T1.nii.gz")
    for key, expected in exact.items():
        dtype = "<u2" if key == "flags" else "u1"
        restored = np.frombuffer(
            gzip.decompress(base64.b64decode(payload["arrays"][key])), dtype=dtype
        ).reshape(image.shape)
        assert np.array_equal(restored, expected)
    for key, window in payload["meta"]["windows"].items():
        values = load(
            "source/"
            + ({"T2": "T2_on_T1", "FLAIR": "FLAIR_on_T1"}.get(key, key))
            + ".nii.gz"
        )
        expected = np.rint(
            np.clip(values / max(window["high"], 1e-10), 0, 1) * 255
        ).astype(np.uint8)
        restored = np.frombuffer(
            gzip.decompress(base64.b64decode(payload["arrays"][key])), dtype=np.uint8
        ).reshape(image.shape)
        assert np.array_equal(restored, expected)
    queue = json.loads((root / "spatial_review_queue.json").read_text())
    with np.load(root / "review_region_ids.npz", allow_pickle=False) as z:
        regions = z["region_ids"]
    counts = np.bincount(regions.ravel())
    assert counts[1:].sum() == queue["priority_voxels"]
    for item in queue["items"]:
        assert (
            counts[item["region_id"]] == item["voxels"]
            and regions[tuple(item["representative_ijk"])] == item["region_id"]
        )
    wmh = json.loads((root / "WMH_final_tissue_review.json").read_text())
    if wmh["FLAIR_available"]:
        native = nib.load(root / "source/WMH_native_FLAIR.nii.gz")
        native_values = np.asarray(native.dataobj)
        assert wmh["native"]["lesion_voxels"] == int(native_values.sum())
        assert np.isclose(
            wmh["native_candidate_volume_ml"],
            native_values.sum() * abs(np.linalg.det(native.affine[:3, :3])) / 1000,
        )
        assert (
            not np.any((raw != new) & (exact["WMH"] > 0))
            and wmh["tissue_at_candidate_voxels_unchanged"]
        )
    else:
        assert wmh["native_candidate_volume_ml"] is None
    fixture = Path(__file__).with_name("check_anatomy_review.cjs")
    result = subprocess.run(
        ["node", str(fixture), str(root / "review.html")],
        check=True,
        text=True,
        capture_output=True,
    )
    return dict(
        case=report["case_name"],
        shape=list(image.shape),
        native_voxels=raw.size,
        orthogonal_slices=sum(image.shape),
        every_label_slice_rows=len(rows),
        original_sources_byte_exact=True,
        head_foreground_changed=False,
        protected_LST_tissue_changed=False,
        segmentations=segs,
        HTML_categorical_payloads_exact=True,
        HTML_MRI_quantization_display_only=True,
        modalities=list(payload["meta"]["windows"]),
        spatial_queue_exact_native_coverage=True,
        review_regions=len(queue["items"]),
        priority_voxels=queue["priority_voxels"],
        native_LST_candidate_volume_ml=wmh["native_candidate_volume_ml"],
        Node_functional_result=json.loads(result.stdout.strip().splitlines()[-1]),
        Slicer_GUI_executed=False,
        browser_layout_executed=False,
        expert_anatomical_truth_available=False,
        anatomical_accuracy_established=False,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", type=Path, required=True)
    p.add_argument("--previous", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    result = check(a.case, a.previous)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "segmentations"}))


if __name__ == "__main__":
    main()
