import gzip, json
from pathlib import Path
import numpy as np
import pytest
from scipy import ndimage as ndi
from uniform_tissue_workbench.anatomy import candidates, propose, Policy, NAMED_IDS
from uniform_tissue_workbench.forknet_scores import sample_plane
from uniform_tissue_workbench.forknet import slice_view
from uniform_tissue_workbench.viewer_format import write_segmentation


def example():
    t = np.full((32, 32, 32), 2, dtype=np.uint8, order="F")
    u = np.ones(t.shape, dtype=np.uint8)
    r = np.zeros(t.shape, dtype=np.uint16)
    r[10:22, 10:22, 12:26] = 2
    r[10:20, 10:20, 5:10] = 8
    r[14:17, 14:17, 2:6] = 16
    t[r == 2] = 6
    t[r == 8] = 9
    t[r == 16] = 6
    t[2, 15, 20] = 6
    t[15, 15, 18] = 2
    t[2, 15, 1] = 6
    return t, u, r, (r > 0).astype(np.uint8), np.eye(4)


def supported_scores(c, tissue):
    idx = np.flatnonzero(c["reason"])
    s = np.full((len(idx), 3, len(NAMED_IDS)), 0.01, dtype=np.float32)
    reason = c["reason"].ravel()[idx]
    for i, rr in enumerate(reason):
        s[i, :, np.flatnonzero(NAMED_IDS == (tissue if rr == 1 else 6))[0]] = 0.9
    return idx, s


def test_actual_reassignment_of_fortran_input_and_exact_preservation():
    t, u, r, s, a = example()
    original = t.copy()
    c = candidates(t, u, r, s, a)
    idx, scores = supported_scores(c, 2)
    result, changed, audit, sparse = propose(t, c, idx, scores)
    assert result[2, 15, 20] == 2 and result[15, 15, 18] == 6
    assert np.array_equal(t, original) and np.array_equal(
        result[changed == 0], t[changed == 0]
    )
    assert audit["changed_voxels"] == 2 and audit["mask_smoothing"] is False
    assert np.array_equal(np.flatnonzero(changed), idx[sparse["accepted"]])


def test_inferior_cord_and_lesion_protection():
    t, u, r, s, a = example()
    lesion = np.zeros(t.shape, dtype=np.uint8)
    lesion[15, 15, 18] = 1
    c = candidates(t, u, r, s, a, lesion=lesion)
    assert c["reason"][15, 15, 18] == 0 and c["reason"][2, 15, 1] == 0
    assert c["flags"][2, 15, 1] & 1


def test_compartment_fix_keeps_white_grey_kind_and_requires_atlas_agreement():
    t, u, r, s, a = example()
    r[10:22, 10:22, 6:12] = 7
    t[r == 7] = 8
    t[15, 15, 9] = 6
    s = (r > 0).astype(np.uint8)
    c = candidates(t, u, r, s, a)
    assert c["reason"][15, 15, 9] == 3
    idx, score = supported_scores(c, 2)
    row = np.flatnonzero(idx == np.ravel_multi_index((15, 15, 9), t.shape))[0]
    score[row] = 0.01
    score[row, :, NAMED_IDS == 8] = 0.9
    result, changed, _, _ = propose(t, c, idx, score)
    assert result[15, 15, 9] == 8 and changed[15, 15, 9] == 3


@pytest.mark.parametrize(
    "mode", ["low_score", "one_plane", "ambiguous", "atlas_disagrees"]
)
def test_abstains_without_sufficient_independent_evidence(mode):
    # Explicit legacy policy retains uncertain predictions, so frozen 0.18
    # exports remain reproducible after the default policy changes.
    p = Policy(quarantine_incompatible=False, quarantine_unsupported_wm=False)
    t, u, r, s, a = example()
    c = candidates(t, u, r, s, a, policy=p)
    idx, scores = supported_scores(c, 2)
    if mode == "low_score":
        scores[:] = 0.05
    if mode == "one_plane":
        scores[:, 1:] = 0.01
    if mode == "ambiguous":
        reason = c["reason"].ravel()[idx]
        for i, rr in enumerate(reason):
            scores[i, :, np.flatnonzero(NAMED_IDS == (3 if rr == 1 else 7))[0]] = 0.85
    if mode == "atlas_disagrees":
        rows = c["reason"].ravel()[idx] == 2
        scores[rows] = 0.01
        scores[np.ix_(rows, np.arange(3), np.flatnonzero(NAMED_IDS == 7))] = 0.9
    result, changed, _, _ = propose(t, c, idx, scores, policy=p)
    if mode == "atlas_disagrees":
        assert not changed[15, 15, 18]
    else:
        assert np.array_equal(result, t) and not changed.any()


@pytest.mark.parametrize(
    "mode", ["low_score", "one_plane", "ambiguous", "atlas_disagrees"]
)
def test_incompatible_nonzero_labels_are_withheld_without_guessing(mode):
    t, u, r, s, a = example()
    source = t.copy()
    foreground = u.copy()
    c = candidates(t, u, r, s, a)
    idx, scores = supported_scores(c, 2)
    if mode == "low_score":
        scores[:] = 0.05
    if mode == "one_plane":
        scores[:, 1:] = 0.01
    if mode == "ambiguous":
        for i, rr in enumerate(c["reason"].ravel()[idx]):
            scores[i, :, NAMED_IDS == (3 if rr == 1 else 7)] = 0.85
    if mode == "atlas_disagrees":
        scores[:] = 0.01
        scores[:, :, NAMED_IDS == 7] = 0.9
    result, changed, audit, sparse = propose(t, c, idx, scores)
    assert result[2, 15, 20] == result[15, 15, 18] == 0
    assert changed[2, 15, 20] == changed[15, 15, 18] == 4
    assert audit["quarantined_voxels"] == 2 and audit["named_relabelled_voxels"] == 0
    assert (
        audit["changed_voxels"] == audit["uncertain_voxels"] == 2
        and audit["abstained_voxels"] == 0
    )
    assert (
        sparse["quarantined"].all()
        and sparse["changed"].all()
        and not sparse["accepted"].any()
    )
    assert np.all(sparse["decision"] == 2) and not sparse["proposed_labels"].any()
    assert np.array_equal(t, source) and np.array_equal(u, foreground)
    assert np.array_equal(result[changed == 0], t[changed == 0])
    assert (
        audit["unclassified_is_background"] is False
        and audit["Uniform_foreground_changed"] is False
    )


def test_withholding_preserves_lesions_cord_boundaries_and_existing_unknowns():
    t, u, r, s, a = example()
    t[15, 15, 18] = 0
    t[9, 15, 20] = 6
    lesion = np.zeros(t.shape, dtype=np.uint8)
    lesion[2, 15, 20] = 1
    c = candidates(t, u, r, s, a, lesion=lesion)
    idx, scores = supported_scores(c, 2)
    scores[:] = 0.01
    result, changed, audit, _ = propose(t, c, idx, scores)
    assert not changed.any() and np.array_equal(result, t)
    assert result[2, 15, 20] == 6 and result[2, 15, 1] == 6 and result[9, 15, 20] == 6
    assert audit["quarantined_voxels"] == 0 and audit["abstained_voxels"] == 1


@pytest.mark.parametrize("value", [0, 1, "true", None])
def test_withholding_policy_requires_explicit_boolean(value):
    with pytest.raises(ValueError, match="Boolean"):
        Policy(quarantine_incompatible=value).validate()


@pytest.mark.parametrize("size", [1, 4, 27])
def test_unsupported_white_matter_wholly_outside_support_has_exact_unscored_audit(size):
    t, u, r, s, a = example()
    if size == 1:
        t[8, 15, 20] = 6
    if size == 4:
        t[8, 14:16, 19:21] = 6
    if size == 27:
        t[6:9, 14:17, 19:22] = 6
    outside = (t == 6) & (s == 0)
    outside[:, :, 0:6] = False
    c = candidates(t, u, r, s, a)
    idx, scores = supported_scores(c, 2)
    result, changed, audit, sparse = propose(t, c, idx, scores)
    expected = outside & (c["reason"] == 0)
    assert (
        expected.sum() == size
        and np.all(result[expected] == 0)
        and np.all(changed[expected] == 5)
    )
    selected = np.flatnonzero(expected)
    positions = np.searchsorted(sparse["flat_indices"], selected)
    assert not sparse["neural_evidence_available"][positions].any()
    assert not sparse["alternative_named_labels"][positions].any()
    assert np.all(sparse["decision"][positions] == 3) and np.all(
        sparse["reason"][positions] == 4
    )
    assert np.all(sparse["component_id_26"][positions] > 0)
    assert audit["unsupported_WM_withheld_voxels"] == size
    assert (
        audit["unsupported_WM_review"]["component_size_is_selection_criterion"] is False
    )
    assert np.array_equal(
        np.flatnonzero(changed), sparse["flat_indices"][sparse["changed"]]
    )


@pytest.mark.parametrize(
    "protection",
    ["supported", "diagonal_connection", "lesion", "inferior", "outside_Uniform"],
)
def test_unsupported_wm_review_preserves_entire_protected_components(protection):
    t, u, r, s, a = example()
    t[8, 15, 20] = 6
    t[8, 15, 21] = 6
    lesion = np.zeros(t.shape, dtype=np.uint8)
    if protection == "supported":
        s[8, 15, 20] = 1
    if protection == "diagonal_connection":
        t[9, 14, 19] = 6  # corner connects to supported WM at I=10
    if protection == "lesion":
        lesion[8, 15, 20] = 1
    if protection == "outside_Uniform":
        u[8, 15, 20] = 0
    if protection == "inferior":
        t[8, 15, 4:22] = 6
    c = candidates(t, u, r, s, a, lesion=lesion)
    idx, scores = supported_scores(c, 2)
    result, changed, audit, _ = propose(t, c, idx, scores)
    assert result[8, 15, 20] == result[8, 15, 21] == 6 and not changed[8, 15, 21]
    assert audit["unsupported_WM_withheld_voxels"] == 0


def test_tiny_disconnected_wm_inside_brain_support_and_other_tissues_preserved():
    t, u, r, s, a = example()
    t[14:17, 14:17, 17:20] = 7
    t[15, 15, 18] = 6
    t[8, 15, 20] = 7
    t[8, 15, 21] = 15
    c = candidates(t, u, r, s, a)
    idx, scores = supported_scores(c, 2)
    result, changed, _, _ = propose(t, c, idx, scores)
    assert (
        result[15, 15, 18] == 6 and result[8, 15, 20] == 7 and result[8, 15, 21] == 15
    )
    assert not changed[15, 15, 18] and not changed[8, 15, 20] and not changed[8, 15, 21]


def test_broad_white_matter_support_failure_is_refused_without_mutation():
    from uniform_tissue_workbench.anatomy import unsupported_white_matter

    t = np.zeros((9, 9, 9), dtype=np.uint8)
    t[1:3, 1:3, 1:3] = 6
    original = t.copy()
    s = np.zeros(t.shape, dtype=bool)
    s[5:8, 5:8, 5:8] = True
    context = dict(
        support=s,
        foreground=np.ones(t.shape, dtype=bool),
        above_guard=np.ones(t.shape, dtype=bool),
        protected=np.zeros(t.shape, dtype=bool),
    )
    with pytest.raises(ValueError, match="disagree broadly"):
        unsupported_white_matter(t, context)
    assert np.array_equal(t, original)


@pytest.mark.parametrize("value", [0, 1, "true", None])
def test_unsupported_wm_policy_requires_explicit_boolean(value):
    with pytest.raises(ValueError, match="Boolean"):
        Policy(quarantine_unsupported_wm=value).validate()


def test_no_component_cleanup_hole_fill_or_boundary_replacement():
    t, u, r, s, a = example()
    t[12, 12, 14] = 7
    t[10, 13, 15] = 0
    t[4, 4, 20] = 15
    c = candidates(t, u, r, s, a)
    idx, scores = supported_scores(c, 2)
    result, _, _, _ = propose(t, c, idx, scores)
    assert (
        result[12, 12, 14] == 7 and result[10, 13, 15] == 0 and result[4, 4, 20] == 15
    )


def test_physical_distances_and_reflected_superior_axis():
    t, u, r, s, a = example()
    a = np.diag([1.0, 1.0, 2.0, 1.0])
    a[2, 3] = -80
    c = candidates(t, u, r, s, a)
    assert c["audit"]["inferior_guard_RAS_S_mm"] == -73
    assert c["reason"][2, 15, 1] == 0 and c["reason"][2, 15, 20] == 1
    # Reflect the data and affine together; physical decisions must be identical.
    b = a.copy()
    b[:3, 2] *= -1
    b[:3, 3] += a[:3, 2] * 31
    reflected = candidates(
        t[:, :, ::-1], u[:, :, ::-1], r[:, :, ::-1], s[:, :, ::-1], b
    )
    assert np.array_equal(reflected["reason"][:, :, ::-1], c["reason"])


@pytest.mark.parametrize(
    "problem",
    ["lens", "bad_region", "missing_stem", "shear", "nonbinary", "unsupported"],
)
def test_invalid_or_incomplete_context_refused(problem):
    t, u, r, s, a = example()
    if problem == "lens":
        t[1, 1, 1] = 13
    if problem == "bad_region":
        r[1, 1, 1] = 65535
    if problem == "missing_stem":
        r[r == 16] = 2
    if problem == "shear":
        a[0, 1] = 0.1
    if problem == "nonbinary":
        s[0, 0, 0] = 2
    if problem == "unsupported":
        s[r == 16] = 0
    with pytest.raises(ValueError):
        candidates(t, u, r, s, a)


@pytest.mark.parametrize("problem", ["reordered", "nan", "range", "missing_plane"])
def test_mismatched_scores_rejected(problem):
    t, u, r, s, a = example()
    c = candidates(t, u, r, s, a)
    idx, score = supported_scores(c, 2)
    if problem == "reordered":
        idx = idx[::-1]
    if problem == "nan":
        score[0, 0, 0] = np.nan
    if problem == "range":
        score[0, 0, 0] = 1.1
    if problem == "missing_plane":
        score = score[:, :2]
    with pytest.raises(ValueError):
        propose(t, c, idx, score)


def test_empty_candidates():
    t, u, r, s, a = example()
    t[2, 15, 20] = 2
    t[15, 15, 18] = 6
    c = candidates(t, u, r, s, a)
    assert not c["reason"].any()
    result, changed, audit, _ = propose(
        t, c, np.array([], dtype=np.int64), np.zeros((0, 3, len(NAMED_IDS)))
    )
    assert (
        np.array_equal(result, t) and not changed.any() and audit["changed_voxels"] == 0
    )


@pytest.mark.parametrize("direction", ["Axi", "Cor", "Sag"])
def test_sparse_interpolation_matches_full_volume(direction):
    # Independently compare the sparse sampler with SciPy's 3D interpolation.
    x, y, z = np.ogrid[:256, :256, :256]
    cube = (x * 0.001 + y * 0.002 + z * 0.0003).astype(np.float32)
    coords = np.array(
        [[3.2, 6.7, 12.8], [0, 0, 0], [255, 255, 255], [2, 8, 17], [40.9, 23.1, 222.5]]
    )
    axis = {"Axi": 2, "Cor": 1, "Sag": 0}[direction]
    slices = np.unique(
        np.r_[np.floor(coords[:, axis]), np.ceil(coords[:, axis])]
    ).astype(int)
    got = np.zeros(len(coords), dtype=np.float32)
    for i in slices:
        positions, values = sample_plane(
            slice_view(cube, direction, i), coords, direction, i
        )
        got[positions] += values
    expected = ndi.map_coordinates(cube, coords.T, order=1, prefilter=False)
    np.testing.assert_allclose(got, expected, atol=1e-7)


def test_named_segmentation_roundtrip_geometry_sparse_ids_and_no_smoothing(tmp_path):
    v = np.zeros((5, 6, 7), dtype=np.uint8)
    v[1, 2, 3] = 6
    v[2, 3, 4] = 15
    a = np.array(
        [
            [-1.0, 0, 0, 99.123456789],
            [0, 2.0, 0, -75.123456789],
            [0, 0, 3.0, -85.123456789],
            [0, 0, 0, 1],
        ]
    )
    schema = {
        "labels": [
            dict(id=6, name="White_matter", rgba=[1.0, 1.0, 1.0, 1.0]),
            dict(id=15, name="Blood_vessels", rgba=[1.0, 0.0, 0.0, 1.0]),
        ]
    }
    p = tmp_path / "named.seg.nrrd"
    write_segmentation(v, a, p, schema)
    header, payload = p.read_bytes().split(b"\n\n", 1)
    h = header.decode()
    restored = np.frombuffer(gzip.decompress(payload), dtype=np.uint8).reshape(
        v.shape, order="F"
    )
    assert np.array_equal(restored, v) and "Segment1_LabelValue:=15" in h
    assert "Smoothing factor|0.0" in h and "space origin: (99.123456789" in h
    assert "Segment0_Extent:=1 1 2 2 3 3" in h
    with pytest.raises(FileExistsError):
        write_segmentation(v, a, p, schema)


def test_complete_child_export_preserves_sources_and_catches_stale_inputs(
    tmp_path, monkeypatch
):
    import csv, nibabel as nib
    from uniform_tissue_workbench.core import save_native_labels, sha256, json_write
    from uniform_tissue_workbench.anatomy_workflow import run, verify
    from uniform_tissue_workbench.forknet import SCHEMA

    t, u, r, s, a = example()
    t[8, 15, 20] = 6
    a = np.diag([-1.0, 1.0, 2.0, 1.0])
    a[:3, 3] = [45.123456789, -60.123456789, -80.123456789]
    case = tmp_path / "source_case"
    v = case / "volumes"
    v.mkdir(parents=True)
    xyz = np.indices(t.shape)
    mri = (100 + xyz[0] * 3 + xyz[1] * 2 + xyz[2]).astype(np.float32)
    base = nib.Nifti2Image(mri, a)
    base.header.set_xyzt_units("mm")
    base.set_qform(a, 1)
    base.set_sform(a, 1)
    nib.save(base, v / "T1.nii.gz")
    nib.save(base, v / "T2.nii.gz")
    for name, values in [
        ("tissues", t),
        ("Uniform", u),
        ("regions", r),
        ("region_support", s),
    ]:
        save_native_labels(values, base, v / (name + ".nii.gz"))
    paths = {p.name.removesuffix(".nii.gz"): p for p in v.iterdir()}
    source_hashes = {k: sha256(p) for k, p in paths.items()}
    json_write(
        case / "review.json",
        dict(
            status="complete",
            case_name="Synthetic_geometry_fixture",
            FLAIR_available=False,
            schema=SCHEMA,
            volumes={k: "volumes/" + p.name for k, p in paths.items()},
            sha256={"volumes/" + p.name: source_hashes[k] for k, p in paths.items()},
        ),
    )
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    # Cached-score fixtures test export integrity, not neural-network accuracy.
    for name in ["T1_model", "T2_model"]:
        nib.save(base, prepared / (name + ".nii.gz"))
    json_write(prepared / "preprocessing.json", dict(test_fixture=True))
    identity = dict(
        source_sha256={k: sha256(paths[k]) for k in ["T1", "T2", "Uniform"]},
        model_sha256={
            k: sha256(prepared / (k + ".nii.gz")) for k in ["T1_model", "T2_model"]
        },
        preprocessing_sha256=sha256(prepared / "preprocessing.json"),
    )
    json_write(prepared / "inputs.json", identity)
    c = candidates(t, u, r, s, a)
    idx, scores = supported_scores(c, 2)
    reason = tmp_path / "reason.nii.gz"
    save_native_labels(c["reason"], base, reason)
    cache = tmp_path / "scores"
    cache.mkdir()
    np.savez_compressed(
        cache / "scores.npz",
        flat_indices=idx,
        per_plane_scores=scores,
        label_ids=NAMED_IDS,
        shape=np.array(t.shape),
        affine=a,
    )
    json_write(
        cache / "scores.json",
        dict(
            status="complete",
            MRI_sha256=sha256(paths["T1"]),
            candidate_sha256=sha256(reason),
            preparation_sha256=sha256(prepared / "preprocessing.json"),
            scores_sha256=sha256(cache / "scores.npz"),
        ),
    )
    child = tmp_path / "child"
    report = run(case, child, prepared=prepared, scores=cache, make_html=False)
    assert report["changed_voxels"] == 3 and report["viewer_mri"] == "T1_viewer.nrrd"
    assert (
        all(sha256(p) == source_hashes[k] for k, p in paths.items())
        and verify(child)["status"] == "review_required"
    )
    with (child / "all_slices.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert (
        len(rows) == sum(t.shape) and sum(int(x["changed_voxels"]) for x in rows) == 9
    )
    compile(
        (child / "Open_Anatomy_Review_in_Slicer.py").read_text(), "review.py", "exec"
    )
    assert (child / "Tissues_Original.seg.nrrd").is_file() and (
        child / "Tissue_changes.seg.nrrd"
    ).is_file()
    # A frozen export upgrades without model weights, prepared model cubes or
    # neural inference. Preserve its prior corrected mask and all source bytes.
    import uniform_tissue_workbench.anatomy_workflow as workflow

    parent_hashes = {
        p.relative_to(child): sha256(p) for p in child.rglob("*") if p.is_file()
    }
    with monkeypatch.context() as m:

        def forbid(*args, **kwargs):
            raise AssertionError("Frozen replay must not rerun preprocessing/inference")

        import uniform_tissue_workbench.forknet_scores as score_module
        import uniform_tissue_workbench.processing as processing_module

        m.setattr(score_module, "collect", forbid)
        m.setattr(processing_module, "prepare", forbid)
        upgraded = tmp_path / "upgraded"
        upgrade = run(child, upgraded, make_html=False)
    assert (
        upgrade["inference_evidence_reused"] is True
        and verify(upgraded)["changed_voxels"] == 3
    )
    assert sha256(upgraded / "Tissues_Previous.seg.nrrd") == sha256(
        child / "Tissues_Revised.seg.nrrd"
    )
    assert all(
        sha256(child / relative) == digest for relative, digest in parent_hashes.items()
    )
    assert upgrade["source_sha256"] == source_hashes
    # Construct a genuine legacy abstention outcome from the same weak scores.
    # Its missing policy field must retain old behavior until explicitly upgraded.
    scores[:] = 0.01
    np.savez_compressed(
        cache / "scores.npz",
        flat_indices=idx,
        per_plane_scores=scores,
        label_ids=NAMED_IDS,
        shape=np.array(t.shape),
        affine=a,
    )
    j = json.loads((cache / "scores.json").read_text())
    j["scores_sha256"] = sha256(cache / "scores.npz")
    json_write(cache / "scores.json", j)
    with monkeypatch.context() as m:

        def legacy_policy(**kwargs):
            kwargs.setdefault("quarantine_incompatible", False)
            kwargs.setdefault("quarantine_unsupported_wm", False)
            return Policy(**kwargs)

        m.setattr(workflow, "Policy", legacy_policy)
        legacy = tmp_path / "legacy"
        legacy_report = workflow._run_base(
            case, legacy, prepared=prepared, scores=cache, make_html=False
        )
    assert legacy_report["changed_voxels"] == 0
    j = json.loads((legacy / "anatomy.json").read_text())
    del j["policy"]["quarantine_incompatible"]
    json_write(legacy / "anatomy.json", j)
    assert verify(legacy)["changed_voxels"] == 0
    withheld = tmp_path / "withheld"
    updated = run(legacy, withheld, make_html=False)
    assert (
        updated["quarantined_voxels"] == 3 and updated["named_relabelled_voxels"] == 0
    )
    q = np.asarray(nib.load(withheld / "unclassified_head.nii.gz").dataobj)
    assert q.sum() == 3 and q[8, 15, 20] and q[2, 15, 20] and q[15, 15, 18]
    assert (withheld / "Unclassified_head.seg.nrrd").is_file() and verify(withheld)[
        "status"
    ] == "review_required"
    identity["source_sha256"]["T2"] = "0" * 64
    json_write(prepared / "inputs.json", identity)
    with pytest.raises(ValueError, match="different source"):
        run(case, tmp_path / "stale", prepared=prepared, scores=cache, make_html=False)
    assert not (tmp_path / "stale").exists()
    # Even a self-consistently rehashed score edit cannot make unsupported
    # accepted labels pass the independent policy replay.
    archive = child / "evidence/scores.npz"
    with np.load(archive, allow_pickle=False) as z:
        payload = {k: z[k].copy() for k in z.files}
    payload["per_plane_scores"][:] = 0.01
    np.savez_compressed(archive, **payload)
    score_record = child / "evidence/scores.json"
    j = json.loads(score_record.read_text())
    j["scores_sha256"] = sha256(archive)
    json_write(score_record, j)
    manifest = child / "anatomy.json"
    j = json.loads(manifest.read_text())
    for name in ["evidence/scores.npz", "evidence/scores.json"]:
        j["sha256"][name] = sha256(child / name)
    json_write(manifest, j)
    with pytest.raises(ValueError, match="policy replay"):
        verify(child)
    with (child / "source/T1.nii.gz").open("ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError, match="Changed anatomical"):
        verify(child)
