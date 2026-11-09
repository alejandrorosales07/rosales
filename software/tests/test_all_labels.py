import json, copy, gzip, base64, subprocess, shutil
from pathlib import Path
import numpy as np
import nibabel as nib
import pytest
from uniform_tissue_workbench.all_labels import (
    AllLabelPolicy,
    refine,
    audit,
    prediction_summary,
    REVIEW_BITS,
)
from uniform_tissue_workbench.all_label_evidence import validate_statistics
from uniform_tissue_workbench.anatomy import NAMED_IDS, Policy, candidates, propose
from uniform_tissue_workbench.forknet import SCHEMA


def fixture():
    t = np.full((32, 32, 32), 2, dtype=np.uint8)
    u = np.ones(t.shape, dtype=np.uint8)
    r = np.zeros(t.shape, dtype=np.uint16)
    r[10:22, 10:22, 12:26] = 2
    r[10:20, 10:20, 5:10] = 8
    r[14:17, 14:17, 2:6] = 16
    t[r == 2] = 6
    t[r == 8] = 9
    t[r == 16] = 6
    x = (100 + np.indices(t.shape).sum(0)).astype(np.float32)
    return t, u, r, (r > 0).astype(np.uint8), np.eye(4), x, x.copy()


def schema():
    return dict(labels=[row for row in SCHEMA["labels"] if row["id"] in NAMED_IDS])


def summary(t, u, overrides=None):
    idx = np.flatnonzero(u)
    v = np.full((len(idx), 3, 14), 0.01, dtype=np.float32)
    for k in NAMED_IDS:
        v[t.ravel()[idx] == k, :, int(np.flatnonzero(NAMED_IDS == k)[0])] = 0.99
    for point, k in (overrides or {}).items():
        row = np.searchsorted(idx, np.ravel_multi_index(point, t.shape))
        v[row] = 0.01
        v[row, :, int(np.flatnonzero(NAMED_IDS == k)[0])] = 0.99
    return prediction_summary(idx, v, u), v


def call(data, *, evidence=None, policy=None, lesion=None):
    t, u, r, s, a, x, y = data
    return refine(
        t,
        t.copy(),
        u,
        r,
        s,
        a,
        x,
        y,
        evidence=evidence,
        policy=policy or AllLabelPolicy(neural_enabled=evidence is not None),
        lesion=lesion,
    )


def test_strong_all_three_plane_refinement_and_exact_sparse_audit():
    data = fixture()
    t, u, *_ = data
    t[15, 15, 18] = 7
    p, _ = summary(t, u, {(15, 15, 18): 6, (3, 15, 20): 1})
    before = [v.copy() for v in data]
    out, change, record, d, _ = call(data, evidence=p)
    assert (
        out[15, 15, 18] == 6
        and out[3, 15, 20] == 1
        and record["named_refinements"] == 2
    )
    assert (
        np.array_equal(d["flat_indices"], np.flatnonzero(t != out))
        and d["decision_uses_neural_evidence"].all()
        and np.all(change[t != out] == 6)
    )
    assert all(np.array_equal(a, b) for a, b in zip(data, before))


@pytest.mark.parametrize(
    "problem",
    [
        "margin",
        "votes",
        "plane",
        "wrong_core",
        "near_brain",
        "dura",
        "vessel",
        "lesion",
        "no_T2",
        "air",
    ],
)
def test_refinement_refuses_insufficient_or_protected_evidence(problem):
    data = fixture()
    t, u, r, s, a, x, y = data
    point = (15, 15, 18)
    winner = 7
    if problem == "wrong_core":
        winner = 8
    if problem == "near_brain":
        point = (8, 15, 20)
        t[point] = 6
        winner = 2
    if problem in ["dura", "vessel"]:
        point = (3, 15, 20)
        t[point] = 11 if problem == "dura" else 15
        winner = 2
    if problem == "air":
        point = (3, 15, 20)
        t[point] = 0
        x[point] = y[point] = 1
        winner = 2
    if problem == "no_T2":
        y[point] = 0
    if problem not in ["wrong_core", "near_brain", "dura", "vessel", "air"]:
        r[13:21, 13:21, 15:23] = 1002
    p, v = summary(t, u, {point: winner})
    row = np.searchsorted(p["indices"], np.ravel_multi_index(point, t.shape))
    col = int(np.flatnonzero(NAMED_IDS == winner)[0])
    if problem == "margin":
        v[row, :, int(np.flatnonzero(NAMED_IDS == 3)[0])] = 0.9
    if problem == "votes":
        v[row, 0, int(np.flatnonzero(NAMED_IDS == 3)[0])] = 1
    if problem == "plane":
        v[row, 0, col] = 0.79
    p = prediction_summary(p["indices"], v, u)
    lesion = np.zeros(t.shape, dtype=np.uint8)
    if problem == "lesion":
        lesion[point] = 1
    out, change, *_ = call(data, evidence=p, lesion=lesion)
    assert out[point] == t[point] and change[point] == 0


@pytest.mark.parametrize("label", [1, 2, 3, 4, 5, 12, 14])
def test_combined_brain_envelope_crosses_internal_boundaries(label):
    data = fixture()
    t, u, r, *_ = data
    r[15:22, 10:22, 12:26] = 1002
    t[15, 15, 18] = label
    out, change, record, d, _ = call(data)
    assert (
        out[15, 15, 18] == 0
        and change[15, 15, 18] == 9
        and record["brain_envelope_conflicts_withheld"] == 1
        and not d["decision_uses_neural_evidence"].any()
    )


@pytest.mark.parametrize(
    "protect", ["lesion", "boundary", "outside_head", "inferior", "vessel", "dura"]
)
def test_brain_envelope_protects_boundaries_and_thin_identities(protect):
    data = fixture()
    t, u, r, s, a, *_ = data
    point = (15, 15, 18)
    t[point] = 2
    lesion = np.zeros(t.shape, dtype=np.uint8)
    if protect == "lesion":
        lesion[point] = 1
    if protect == "boundary":
        t[point] = 6
        point = (10, 15, 18)
        t[point] = 2
    if protect == "outside_head":
        u[point] = 0
    if protect == "inferior":
        a[2, 2] = -1
    if protect == "vessel":
        t[point] = 15
    if protect == "dura":
        t[point] = 11
    out, change, *_ = call(data, lesion=lesion)
    assert out[point] == t[point] and change[point] == 0


@pytest.mark.parametrize(
    "protect",
    ["none", "lesion", "near_support", "outside_head", "inferior", "diagonal"],
)
def test_gray_family_withholding_is_whole_component_and_not_size_cleanup(protect):
    data = fixture()
    t, u, r, s, a, *_ = data
    point = (2, 15, 20)
    t[point] = 7
    lesion = np.zeros(t.shape, dtype=np.uint8)
    if protect == "lesion":
        lesion[point] = 1
    if protect == "outside_head":
        u[point] = 0
    if protect == "near_support":
        t[point] = 2
        point = (9, 15, 20)
        t[point] = 7
    if protect == "inferior":
        t[point] = 2
        point = (2, 15, 1)
        t[point] = 7
    if protect == "diagonal":
        for i in range(2, 10):
            t[i, 15 + (i % 2), 20] = 7
    out, change, record, d, _ = call(data, lesion=lesion)
    if protect == "none":
        assert (
            out[point] == 0
            and change[point] == 7
            and not d["neural_evidence_available"].any()
        )
    else:
        assert out[point] == 7 and change[point] == 0


@pytest.mark.parametrize(
    "excepted", ["none", "T1", "T2", "near", "inside", "lesion", "support"]
)
def test_exterior_exclusion_requires_both_unobserved_measurements(excepted):
    data = fixture()
    t, u, r, s, a, x, y = data
    u[:4] = 0
    point = (0, 15, 20)
    x[point] = y[point] = 0
    lesion = np.zeros(t.shape, dtype=np.uint8)
    if excepted == "T1":
        x[point] = 1
    if excepted == "T2":
        y[point] = 1
    if excepted == "near":
        point = (3, 15, 20)
        x[point] = y[point] = 0
    if excepted == "inside":
        u[point] = 1
    if excepted == "lesion":
        lesion[point] = 1
    if excepted == "support":
        s[point] = 1
    out, change, *_ = call(data, lesion=lesion)
    if excepted == "none":
        assert out[point] == 0 and change[point] == 8
    else:
        assert out[point] == t[point]


def test_full_label_audit_and_high_bits_are_exact():
    t, u, r, s, a, x, y = fixture()
    for i, k in enumerate(NAMED_IDS):
        t[2, i + 2, 20] = k
    r[11:21, 11:21, 13:23] = 4
    t[15, 15, 18] = 6
    y[15, 15, 18] = 0
    report, flags = audit(t, u, r, s, a, x, y, schema(), previous=t)
    assert (
        flags.dtype == np.uint16
        and flags[15, 15, 18] & 4096
        and flags[15, 15, 18] & 2048
        and len(report["labels"]) == 14
    )
    for row in report["labels"]:
        assert (
            row["voxels"] == np.count_nonzero(t == row["id"])
            and not row["expert_validated"]
        )
        for bit in REVIEW_BITS:
            assert row["review_signal_counts"][str(bit)] == np.count_nonzero(
                (t == row["id"]) & ((flags & bit) > 0)
            )


@pytest.mark.parametrize(
    "bad", ["coverage", "schema", "geometry", "planes", "quantized", "unknown"]
)
def test_compact_evidence_inputs_match_raw_and_refuse_inconsistency(bad):
    t, u, r, s, a, *_ = fixture()
    p, v = summary(t, u)
    winner = v.mean(1).argmax(1)
    arrays = dict(
        flat_indices=p["indices"],
        mean_scores=v.mean(1),
        plane_winner_ids=NAMED_IDS[v.argmax(2)],
        winning_class_plane_scores=np.take_along_axis(
            v, np.broadcast_to(winner[:, None, None], (len(winner), 3, 1)), axis=2
        )[:, :, 0],
        shape=np.array(t.shape),
        affine=a.copy(),
        label_ids=NAMED_IDS.copy(),
    )
    checked = validate_statistics(arrays, u, a)
    for key in p:
        assert np.array_equal(p[key], checked[key])
    if bad == "coverage":
        arrays["flat_indices"] = arrays["flat_indices"][::-1]
    if bad == "schema":
        arrays["label_ids"] = arrays["label_ids"][::-1]
    if bad == "geometry":
        arrays["affine"][0, 3] = 1
    if bad == "planes":
        arrays["winning_class_plane_scores"][0] = 0
    if bad == "quantized":
        arrays["mean_scores"] = arrays["mean_scores"].astype(np.float16)
    if bad == "unknown":
        arrays["plane_winner_ids"][0] = 13
    with pytest.raises(ValueError):
        validate_statistics(arrays, u, a)


@pytest.mark.parametrize("direction", ["Axi", "Cor", "Sag"])
def test_grouped_sampling_preserves_brute_force_scores_bit_for_bit(direction):
    from uniform_tissue_workbench.forknet_scores import (
        plane_sample_groups,
        sample_plane,
    )

    rng = np.random.default_rng(421)
    coords = np.r_[
        rng.uniform(0, 255, (100, 3)), [[0, 0, 0], [255, 255, 255], [100, 101, 102]]
    ]
    expected = np.zeros(len(coords), dtype=np.float32)
    actual = expected.copy()
    groups = plane_sample_groups(coords, direction)
    for index in range(256):
        plane = rng.random((256, 256), dtype=np.float32)
        selected, values = sample_plane(plane, coords, direction, index)
        expected[selected] += values
        if index in groups:
            rows = groups[index]
            selected, values = sample_plane(plane, coords[rows], direction, index)
            actual[rows[selected]] += values
    assert np.array_equal(expected, actual)


@pytest.mark.parametrize("bad", ["head", "labels", "disagreement"])
def test_quality_rejects_silent_binary_or_label_casts(bad):
    from uniform_tissue_workbench.quality import assess

    t, u, r, s, a, *_ = fixture()
    d = np.zeros(t.shape, dtype=np.uint8)
    u[0] = 0
    t[0] = 6
    correct = assess(t, u, d, schema())
    assert 0 <= correct["white_matter_fraction_of_Uniform"] <= 1
    if bad == "head":
        u[0, 0, 0] = 2
    if bad == "labels":
        t = t.astype(float)
        t[0, 0, 0] = 6.1
    if bad == "disagreement":
        d[0, 0, 0] = 2
    with pytest.raises(ValueError):
        assess(t, u, d, schema())


@pytest.mark.parametrize(
    "mode", ["stronger_disallowed", "global_margin", "global_votes"]
)
def test_base_replacement_uses_global_class_competition(mode):
    t, u, r, s, a, *_ = fixture()
    point = (2, 15, 20)
    t[point] = 6
    p = Policy(quarantine_unsupported_wm=False)
    context = candidates(t, u, r, s, a, policy=p)
    idx = np.flatnonzero(context["reason"])
    v = np.full((len(idx), 3, 14), 0.01, dtype=np.float32)
    row = np.searchsorted(idx, np.ravel_multi_index(point, t.shape))
    fat = int(np.flatnonzero(NAMED_IDS == 2)[0])
    brain = int(np.flatnonzero(NAMED_IDS == 6)[0])
    v[row, :, fat] = 0.9
    if mode == "stronger_disallowed":
        v[row, :, brain] = 0.99
    if mode == "global_margin":
        v[row, :, brain] = 0.85
    if mode == "global_votes":
        v[row, :2, brain] = 0.95
    out, change, *_ = propose(t, context, idx, v, policy=p)
    assert out[point] == 0 and change[point] == 4


@pytest.mark.parametrize("kind", ["labels", "segmentation"])
@pytest.mark.parametrize("fail", [False, True])
def test_atomic_replacement_keeps_prior_output_until_complete(
    tmp_path, monkeypatch, kind, fail
):
    import uniform_tissue_workbench.all_label_workflow as flow
    import uniform_tissue_workbench.viewer_format as viewer

    t, u, r, s, a, x, y = fixture()
    image = nib.Nifti2Image(x, a)
    image.header.set_xyzt_units("mm")
    image.set_qform(a, 1)
    image.set_sform(a, 1)
    target = tmp_path / ("review.nii.gz" if kind == "labels" else "review.seg.nrrd")
    target.write_bytes(b"previous complete review")
    before = target.read_bytes()
    if kind == "labels":
        original = flow.save_native_labels

        def writer(values, base, path):
            assert Path(path) != target and target.read_bytes() == before
            if fail:
                raise OSError("Interrupted export")
            return original(values, base, path)

        monkeypatch.setattr(flow, "save_native_labels", writer)
        operation = lambda: flow._replace_labels(t, image, target)
    else:
        original = viewer.write_segmentation

        def writer(values, affine, path, definitions):
            assert Path(path) != target and target.read_bytes() == before
            if fail:
                raise OSError("Interrupted export")
            return original(values, affine, path, definitions)

        monkeypatch.setattr(viewer, "write_segmentation", writer)
        operation = lambda: flow._replace_segmentation(t, image, target, schema())
    if fail:
        with pytest.raises(OSError):
            operation()
        assert target.read_bytes() == before
    else:
        operation()
        assert target.read_bytes() != before


@pytest.mark.parametrize("failure", ["none", "base", "extension"])
def test_public_export_publishes_only_complete_two_stage_case(
    tmp_path, monkeypatch, failure
):
    import uniform_tissue_workbench.anatomy_workflow as flow
    import uniform_tissue_workbench.all_label_workflow as added

    source = tmp_path / "source"
    source.mkdir()
    out = tmp_path / "final"

    def base(case, target, **kwargs):
        assert not out.exists()
        target.mkdir()
        (target / "base").write_text("preserved evidence")
        if failure == "base":
            raise OSError("base interrupted")

    def extend(target, **kwargs):
        assert not out.exists() and (target / "base").is_file()
        if failure == "extension":
            raise OSError("second stage interrupted")
        (target / "complete").write_text("verified second stage")
        return {"status": "review_required"}

    monkeypatch.setattr(flow, "_run_base", base)
    monkeypatch.setattr(added, "extend", extend)
    if failure == "none":
        assert flow.run(source, out) == {"status": "review_required"}
        assert (out / "base").is_file() and (out / "complete").is_file()
    else:
        with pytest.raises(OSError):
            flow.run(source, out)
        assert not out.exists()
    assert not list(tmp_path.glob(".anatomy-export-*"))


@pytest.mark.parametrize("target", ["existing", "inside_source", "invalid_threads"])
def test_invalid_export_is_refused_before_inference(tmp_path, monkeypatch, target):
    import uniform_tissue_workbench.anatomy_workflow as flow
    import uniform_tissue_workbench.forknet_scores as scores_module

    source = tmp_path / "source"
    source.mkdir()
    out = tmp_path / "out"
    kwargs = {}
    if target == "existing":
        out.mkdir()
    if target == "inside_source":
        out = source / "child"
    if target == "invalid_threads":
        kwargs["threads"] = True

    def forbid(*args, **kwargs):
        raise AssertionError("Inference must not start")

    monkeypatch.setattr(flow, "source_case", forbid)
    monkeypatch.setattr(scores_module, "collect", forbid)
    with pytest.raises((ValueError, FileExistsError)):
        flow.run(source, out, weights=tmp_path / "weights", **kwargs)


def test_frozen_upgrade_can_use_prepared_cubes_for_new_whole_head_evidence(
    tmp_path, monkeypatch
):
    import uniform_tissue_workbench.anatomy_workflow as flow
    import uniform_tissue_workbench.all_label_workflow as added
    import uniform_tissue_workbench.forknet_scores as scores_module
    import uniform_tissue_workbench.all_label_evidence as evidence_module
    import uniform_tissue_workbench.processing as processing_module

    source = tmp_path / "frozen"
    source.mkdir()
    (source / "anatomy.json").write_text("{}")
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    out = tmp_path / "out"
    events = []
    temporary = []
    paths = {k: tmp_path / (k + ".nii.gz") for k in ["T1", "T2", "Uniform"]}
    monkeypatch.setattr(
        flow, "source_case", lambda case: (source, {}, paths, None, None)
    )
    monkeypatch.setattr(
        flow, "verify_prepared", lambda p, q: events.append(("prepared", p, q))
    )

    def forbid(*args, **kwargs):
        raise AssertionError("Verified supplied cubes must not be re-prepared")

    monkeypatch.setattr(processing_module, "prepare", forbid)

    def collect(p, w, m, c, target, **kwargs):
        assert p == prepared and c == paths["Uniform"]
        target.mkdir()
        temporary.append(target.parent)

    def compact(scores, p, q, target):
        assert p == prepared
        target.mkdir()
        (target / "complete").write_text("evidence")

    def base(case, target, **kwargs):
        assert kwargs["weights"] is kwargs["prepared"] is kwargs["scores"] is None
        target.mkdir()

    def extend(target, **kwargs):
        assert (kwargs["all_label_evidence"] / "complete").is_file()
        return {"status": "review_required"}

    monkeypatch.setattr(scores_module, "collect", collect)
    monkeypatch.setattr(evidence_module, "compact", compact)
    monkeypatch.setattr(flow, "_run_base", base)
    monkeypatch.setattr(added, "extend", extend)
    assert (
        flow.run(source, out, weights=tmp_path / "weights", prepared=prepared)["status"]
        == "review_required"
    )
    assert len(events) == 1 and out.is_dir() and all(not p.exists() for p in temporary)
