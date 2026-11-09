import json, copy, subprocess, shutil
from pathlib import Path
import nibabel as nib
import numpy as np
import pytest
from uniform_tissue_workbench.spatial_review import build, validate_ledger, QueuePolicy
from uniform_tissue_workbench.core import save_native_labels, json_write
from uniform_tissue_workbench.forknet import SCHEMA
from uniform_tissue_workbench.anatomy import NAMED_IDS


def example():
    raw = np.full((9, 10, 11), 6, dtype=np.uint8)
    t = raw.copy()
    f = np.zeros(t.shape, dtype=np.uint16)
    c = np.zeros(t.shape, dtype=np.uint8)
    t[2, 3, 4] = 0
    raw[2, 3, 4] = 2
    c[2, 3, 4] = 9
    f[4, 5, 6] = 4096
    f[5, 6, 7] = 4096
    f[7, 7, 7] = 1024
    f[1, 1, 1] = 32 | 64 | 512
    a = np.array([[0, -2.0, 0, 20], [1.5, 0, 0, -40], [0, 0, -3.0, 60], [0, 0, 0, 1.0]])
    return t, raw, f, c, a


def test_spatial_queue_exact_coverage_physical_representative_and_no_label_edits():
    data = example()
    before = [v.copy() for v in data]
    report, ids = build(*data)
    assert (
        report["priority_voxels"] == 4
        and report["review_regions"] == 3
        and ids.dtype == np.uint32
        and ids[4, 5, 6] == ids[5, 6, 7]
        and ids[1, 1, 1] == 0
    )
    assert [r["priority_tier"] for r in report["items"]] == [1, 2, 3]
    for row in report["items"]:
        point = row["representative_ijk"]
        assert ids[tuple(point)] == row["region_id"]
        np.testing.assert_array_equal(
            row["representative_RAS_mm"], (data[-1] @ np.r_[point, 1])[:3]
        )
    assert sum(r["voxels"] for r in report["items"]) == np.count_nonzero(ids)
    assert all(np.array_equal(a, b) for a, b in zip(data, before))


def test_fortran_and_readonly_native_arrays_produce_identical_queue():
    data = example()
    expected, ids = build(*data)
    other = [np.asfortranarray(v) for v in data]
    for value in other:
        value.flags.writeable = False
    actual, actual_ids = build(*other)
    assert actual == expected and np.array_equal(actual_ids, ids)


@pytest.mark.parametrize(
    "bad", ["label", "unknown", "geometry", "flags", "changes", "lesion", "policy"]
)
def test_spatial_queue_rejects_invalid_inputs(bad):
    t, r, f, c, a = example()
    kwargs = {}
    if bad == "label":
        t[0, 0, 0] = 16
    if bad == "unknown":
        r[0, 0, 0] = 13
    if bad == "geometry":
        a[0] = 0
    if bad == "flags":
        f[0, 0, 0] = 32768
    if bad == "changes":
        c[0, 0, 0] = 10
    if bad == "lesion":
        kwargs["lesion"] = np.full(t.shape, 2, dtype=np.uint8)
    if bad == "policy":
        kwargs["policy"] = QueuePolicy(connectivity=6)
    with pytest.raises(ValueError):
        build(t, r, f, c, a, **kwargs)


@pytest.mark.parametrize(
    "bad", ["none", "queue", "tissue", "duplicate", "unknown", "status", "note", "type"]
)
def test_review_ledger_is_bound_to_exact_data_and_is_not_a_certificate(bad):
    j = dict(
        format="native-review-ledger-v1",
        queue_sha256="a" * 64,
        tissues_sha256="b" * 64,
        reviews=[dict(region_id=2, status="uncertain", note="Boundary")],
    )
    if bad == "queue":
        j["queue_sha256"] = "c" * 64
    if bad == "tissue":
        j["tissues_sha256"] = "c" * 64
    if bad == "duplicate":
        j["reviews"] *= 2
    if bad == "unknown":
        j["reviews"][0]["region_id"] = 9
    if bad == "status":
        j["reviews"][0]["status"] = "perfect"
    if bad == "note":
        j["reviews"][0]["note"] = None
    if bad == "type":
        j["reviews"][0]["region_id"] = True
    if bad == "none":
        assert not validate_ledger(j, "a" * 64, "b" * 64, [1, 2, 3])[
            "anatomical_accuracy_certified"
        ]
    else:
        with pytest.raises(ValueError):
            validate_ledger(j, "a" * 64, "b" * 64, [1, 2, 3])


def lesion_case(tmp_path, empty=False):
    source = tmp_path / "source"
    source.mkdir()
    (tmp_path / "evidence").mkdir()
    a = np.diag([1.5, 2.0, 3.0, 1.0])
    image = nib.Nifti2Image(np.ones((7, 8, 9), dtype=np.float32), a)
    image.header.set_xyzt_units("mm")
    image.set_qform(a, 1)
    image.set_sform(a, 1)
    mask = np.zeros(image.shape, dtype=np.uint8)
    if not empty:
        mask[2, 3, 4] = 1
        mask[3, 4, 5] = 1
    nib.save(image, source / "FLAIR.nii.gz")
    save_native_labels(mask, image, source / "WMH_native_FLAIR.nii.gz")
    save_native_labels(mask, image, source / "WMH_on_T1.nii.gz")
    t = np.full(image.shape, 6, dtype=np.uint8)
    t[2, 3, 4] = 7
    raw = t.copy()
    u = np.ones(t.shape, dtype=np.uint8)
    c = np.zeros(t.shape, dtype=np.uint8)
    schema = copy.deepcopy(SCHEMA)
    schema["labels"] = [r for r in schema["labels"] if r["id"] in NAMED_IDS]
    schema["groups"] = {
        k: [v for v in ids if v in NAMED_IDS] for k, ids in schema["groups"].items()
    }
    json_write(
        tmp_path / "evidence/original_review.json",
        dict(
            WMH=dict(
                status="measured",
                method="LST-AI",
                probability_threshold=0.5,
                lesion_voxels=int(mask.sum()),
                total_lesion_volume_ml=float(mask.sum() * 0.009),
            )
        ),
    )
    return image, t, raw, u, schema, c, mask


def test_lesion_native_burden_is_separate_from_tissue_overlap(tmp_path):
    from uniform_tissue_workbench.lesion_review import summarize

    image, t, raw, u, schema, c, mask = lesion_case(tmp_path)
    r, w = summarize(tmp_path, t, raw, u, image, schema, c)
    assert (
        r["native_candidate_volume_ml"] == pytest.approx(0.018)
        and r["mapped_T1"]["lesion_voxels_outside_predicted_WM"] == 1
    )
    assert (
        r["mapped_T1_clusters"][0]["voxels"] == 2
        and np.array_equal(w, mask)
        and not r["lesions_forced_into_WM"]
    )


@pytest.mark.parametrize(
    "bad",
    [
        "probability",
        "head",
        "protected_label",
        "protected_change",
        "frozen_count",
        "missing_pair",
    ],
)
def test_lesion_review_refuses_silent_casts_and_stale_measurements(tmp_path, bad):
    from uniform_tissue_workbench.lesion_review import summarize
    from uniform_tissue_workbench.quantify import lesion_tissue_overlap

    image, t, raw, u, schema, c, mask = lesion_case(tmp_path)
    if bad == "probability":
        with pytest.raises(ValueError, match="Binary"):
            lesion_tissue_overlap(mask * 0.5, t, u, image, schema)
        return
    if bad == "head":
        u[0, 0, 0] = 2
        with pytest.raises(ValueError, match="Binary"):
            lesion_tissue_overlap(mask, t, u, image, schema)
        return
    if bad == "protected_label":
        t[2, 3, 4] = 6
    if bad == "protected_change":
        c[2, 3, 4] = 6
    if bad == "frozen_count":
        p = tmp_path / "evidence/original_review.json"
        j = json.loads(p.read_text())
        j["WMH"]["lesion_voxels"] = 8
        json_write(p, j)
    if bad == "missing_pair":
        (tmp_path / "source/WMH_native_FLAIR.nii.gz").unlink()
    with pytest.raises(ValueError):
        summarize(tmp_path, t, raw, u, image, schema, c)


def test_missing_lesions_are_not_zero_burden_but_measured_empty_is_zero(tmp_path):
    from uniform_tissue_workbench.lesion_review import summarize

    image, t, raw, u, schema, c, mask = lesion_case(tmp_path, empty=True)
    r, _ = summarize(tmp_path, t, raw, u, image, schema, c)
    assert r["status"] == "measured" and r["native_candidate_volume_ml"] == 0
    for p in (tmp_path / "source").iterdir():
        p.unlink()
    r, w = summarize(tmp_path, t, raw, u, image, schema, c)
    assert r["native_candidate_volume_ml"] is None and w is None


def test_offline_review_queue_notes_previous_flair_and_lesion_controls(tmp_path):
    from uniform_tissue_workbench.anatomy_review import write_html

    t, raw, f, c, a = example()
    queue, _ = build(t, raw, f, c, a)
    image = nib.Nifti2Image(np.ones(t.shape), a)
    schema = dict(labels=[r for r in SCHEMA["labels"] if r["id"] in NAMED_IDS])
    wmh = np.zeros(t.shape, dtype=np.uint8)
    wmh[4, 5, 6] = 1
    write_html(
        tmp_path,
        image,
        np.ones(t.shape),
        np.ones(t.shape),
        raw,
        t,
        f,
        c,
        schema,
        "Synthetic queue",
        uniform=np.ones(t.shape, dtype=np.uint8),
        previous=raw,
        review_queue=queue,
        review_support=dict(spatial_queue_sha256="a" * 64, tissue_sha256="b" * 64),
        lesion_review=dict(
            status="measured",
            native_candidate_volume_ml=0.001,
            mapped_T1_clusters=[dict(representative_ijk=[4, 5, 6])],
        ),
        wmh=wmh,
        flair=np.ones(t.shape),
    )
    if shutil.which("node"):
        script = (
            Path(__file__).resolve().parents[2] / "scripts/check_anatomy_review.cjs"
        )
        subprocess.run(
            ["node", str(script), str(tmp_path / "review.html")],
            check=True,
            text=True,
            capture_output=True,
        )


@pytest.mark.parametrize("name", ["A < B & C", "</script><script>untrusted()</script>"])
def test_viewer_embedded_metadata_roundtrips_without_script_delimiters(tmp_path, name):
    from uniform_tissue_workbench.anatomy_review import write_html

    t, raw, f, c, a = example()
    image = nib.Nifti2Image(np.ones(t.shape), a)
    schema = dict(labels=[r for r in SCHEMA["labels"] if r["id"] in NAMED_IDS])
    write_html(
        tmp_path, image, np.ones(t.shape), np.ones(t.shape), raw, t, f, c, schema, name
    )
    html = (tmp_path / "review.html").read_text()
    embedded = html.split('<script type="application/json" id="data">')[1].split(
        "</script>"
    )[0]
    assert "<" not in embedded and json.loads(embedded)["meta"]["case_name"] == name


@pytest.mark.parametrize(
    "bad",
    [
        "fractional_flags",
        "negative_flags",
        "overflow_flags",
        "flags_shape",
        "unknown_change",
        "fractional_change",
        "changes_shape",
    ],
)
def test_viewer_refuses_lossy_flags_and_undefined_change_codes(tmp_path, bad):
    from uniform_tissue_workbench.anatomy_review import write_html

    t, raw, f, c, a = example()
    image = nib.Nifti2Image(np.ones(t.shape), a)
    schema = dict(labels=[r for r in SCHEMA["labels"] if r["id"] in NAMED_IDS])
    f = f.astype(float)
    c = c.astype(float)
    if bad == "fractional_flags":
        f[0, 0, 0] = 0.5
    if bad == "negative_flags":
        f[0, 0, 0] = -1
    if bad == "overflow_flags":
        f[0, 0, 0] = 65536
    if bad == "flags_shape":
        f = f[:-1]
    if bad == "unknown_change":
        c[0, 0, 0] = 10
    if bad == "fractional_change":
        c[0, 0, 0] = 0.5
    if bad == "changes_shape":
        c = c[:-1]
    with pytest.raises(ValueError):
        write_html(
            tmp_path,
            image,
            np.ones(t.shape),
            np.ones(t.shape),
            raw,
            t,
            f,
            c,
            schema,
            "Synthetic invalid review",
        )
    assert not (tmp_path / "review.html").exists()
