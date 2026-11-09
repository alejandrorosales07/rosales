from pathlib import Path
import json
import nibabel as nib
import numpy as np
import pytest
from uniform_tissue_workbench import research as r
from uniform_tissue_workbench.core import save_native_labels, sha256


def image(values=None):
    values = np.ones((9, 10, 11), np.float32) if values is None else values
    im = nib.Nifti2Image(values, np.diag([-1.0, 1.5, 2.0, 1.0]))
    im.header.set_xyzt_units("mm")
    im.set_qform(im.affine, 1)
    im.set_sform(im.affine, 1)
    return im


def fixture(tmp_path):
    im = image()
    p = tmp_path / "MRI.nii.gz"
    nib.save(im, p)
    labels = np.zeros(im.shape, np.uint8)
    labels[2:7, 2:8, 2:9] = 6
    labels[3:6, 3:7, 3:8] = 7
    uniform = np.zeros(im.shape, np.uint8)
    uniform[1:-1, 1:-1, 1:-1] = 1
    paths = {"MRI": p}
    for k, v in [
        ("labels", labels),
        ("uniform", uniform),
        ("a", labels),
        ("b", labels),
        ("lesion", np.zeros(im.shape, np.uint8)),
    ]:
        path = tmp_path / (k + ".nii.gz")
        save_native_labels(v, im, path)
        paths[k] = path
    return im, paths, labels, uniform


def metadata():
    provenance = dict(
        MRI_sha256="a" * 64,
        montage_sha256="b" * 64,
        electrode_geometry_sha256="c" * 64,
        boundary_conditions_sha256="d" * 64,
        solver="test analytical",
        solver_version="1",
    )
    return dict(
        format="auto-uniform-field-pair-v1",
        quantity="current_density",
        units="A/m^2",
        comparison_assumption="lesion_model_only",
        vector_basis="RAS",
        nonlesion=dict(provenance),
        lesion=dict(provenance),
    )


def test_qc_never_changes_labels_and_flags_are_diagnostic():
    im = image()
    a = np.zeros(im.shape, np.uint8)
    a[0, 1, 1] = 6
    u = np.ones(im.shape, np.uint8)
    old = a.copy()
    report, maps = r.qc(a, u, im, "forknet14")
    assert np.array_equal(a, old) and not report["automatic_corrections"]
    row = next(v for v in report["rows"] if v["id"] == 6)
    assert (
        row["components_26"] == 1
        and row["components_below_10_voxels"] == 1
        and row["FOV_boundary_voxels"] == 1
    )
    assert maps["qc_flags"][0, 1, 1] == 12
    assert report["unclassified_foreground_voxels"] == a.size - 1


@pytest.mark.parametrize("bad", [13, 16, -1, 0.5, np.nan])
def test_unknown_label_ids_rejected(bad):
    a = np.zeros((9, 10, 11))
    a[2, 2, 2] = bad
    with pytest.raises(ValueError):
        r.qc(a, np.ones_like(a), image(), "forknet14")


def test_comparison_empty_and_known_dice():
    a = np.zeros((9, 10, 11), np.uint8)
    b = a.copy()
    a[:2] = 1
    b[1:3] = 1
    result, maps = r.compare(a, b, image(), "binary", "binary")
    assert result["rows"][0]["dice"] == 0.5 and result["rows"][0][
        "jaccard"
    ] == pytest.approx(1 / 3)
    assert (
        not result["accuracy_measured"]
        and np.count_nonzero(maps["disagreement"]) == 220
    )
    result, _ = r.compare(
        np.zeros_like(a), np.zeros_like(a), image(), "grace11", "grace11"
    )
    assert all(v["dice"] is None for v in result["rows"])


def test_crosswalk_is_symmetric_and_keeps_scope_differences():
    a = np.zeros((9, 10, 11), np.uint8)
    b = a.copy()
    a[2:5] = 6
    b[2:5] = 1
    x, _ = r.compare(a, b, image(), "forknet14", "grace11")
    y, _ = r.compare(b, a, image(), "grace11", "forknet14")
    assert [v["dice"] for v in x["rows"]] == [v["dice"] for v in y["rows"]]
    assert (
        x["rows"][0]["scope"] == "scope_mismatch"
        and x["unpaired_a"] == [11, 14]
        and x["unpaired_b"] == [5]
    )


def test_lesion_model_preserves_unknown_and_original_outside_assumption():
    a = np.full((9, 10, 11), 6, np.uint8)
    u = np.ones_like(a)
    u[0] = 0
    w = np.zeros_like(a)
    w[:2, 2, 2] = 1
    old = a.copy()
    report, maps = r.lesions(a, u, w, image(), "forknet14", "separate_candidate")
    assert report["candidate_voxels_outside_head"] == 1
    assert maps["lesion_model"][1, 2, 2] == 16 and maps["lesion_model"][0, 2, 2] == 6
    assert np.array_equal(a, old) and np.count_nonzero(maps["lesion_model"] != a) == 1
    report, maps = r.lesions(a, u, w, image(), "forknet14", "csf_proxy")
    assert maps["lesion_model"][1, 2, 2] == 10


def test_pdj_ratio_of_medians_common_domain_excludes_lesions():
    im = image()
    a = np.full(im.shape, 4.0)
    b = np.full(im.shape, 2.0)
    roi = np.ones(im.shape, np.uint8)
    excluded = np.zeros(im.shape, np.uint8)
    excluded[0] = 1
    a[0] = 999
    b[0] = 0.001
    a[1, 0, 0] = np.nan
    report, maps = r.fields(a, b, roi, im, metadata(), exclude=excluded)
    row = report["rows"][0]
    assert row["PDJ_percent"] == 100 and row["J_nonlesion_median_A_per_m2"] == 4
    assert row["paired_valid_voxels"] == im.get_fdata().size - 111
    assert row["excluded_voxels"] == 110 and maps["paired_field_coverage"][1, 0, 0] == 0


def test_field_vectors_empty_rois_and_zero_denominator():
    im = image()
    a = np.zeros((*im.shape, 3))
    b = a.copy()
    a[..., 0] = 3
    a[..., 1] = 4
    report, _ = r.fields(
        a,
        b,
        {"WM": np.ones(im.shape, np.uint8), "Empty": np.zeros(im.shape, np.uint8)},
        im,
        metadata(),
    )
    assert (
        report["rows"][0]["J_nonlesion_median_A_per_m2"] == 5
        and report["rows"][0]["PDJ_percent"] is None
    )
    assert (
        report["rows"][0]["status"] == "zero_denominator"
        and report["rows"][1]["status"] == "no_paired_valid_samples"
    )


@pytest.mark.parametrize("mutation", ["quantity", "units", "montage", "solver", "MRI"])
def test_incompatible_simulations_refused(mutation):
    im = image()
    a = np.ones(im.shape)
    m = metadata()
    if mutation == "quantity":
        m["quantity"] = "electric_field"
    elif mutation == "units":
        m["units"] = "V/m"
    else:
        m["lesion"][
            {"montage": "montage_sha256", "solver": "solver", "MRI": "MRI_sha256"}[
                mutation
            ]
        ] = "different"
    with pytest.raises(ValueError):
        r.fields(a, a, np.ones(im.shape, np.uint8), im, m)


def test_export_resume_input_bytes_geometry_and_report_replay(tmp_path):
    im, paths, a, u = fixture(tmp_path)
    inputs = {k: paths[k] for k in ["MRI", "labels", "uniform"]}
    old = {k: sha256(p) for k, p in inputs.items()}
    out = tmp_path / "qc"
    report = r.run("qc", inputs, dict(schema="forknet14"), out)
    assert (
        r.verify(out)["status"] == "complete"
        and {k: sha256(p) for k, p in inputs.items()} == old
    )
    assert r.run("qc", inputs, dict(schema="forknet14"), out, resume=True) == report
    with pytest.raises(FileExistsError):
        r.run("qc", inputs, dict(schema="forknet14"), out)
    bad = nib.load(paths["labels"])
    values = np.asarray(bad.dataobj).copy()
    values[2, 2, 2] = 3
    paths["labels"].unlink()
    save_native_labels(values, bad, paths["labels"])
    with pytest.raises(ValueError, match="changed"):
        r.run("qc", inputs, dict(schema="forknet14"), out, resume=True)
    manifest = json.loads((out / "research.json").read_text())
    (out / "results.csv").write_text("forged")
    manifest["sha256"]["results.csv"] = sha256(out / "results.csv")
    (out / "research.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="replay"):
        r.verify(out)


def test_forged_metrics_fail_replay_even_with_updated_hash(tmp_path):
    im, paths, _, _ = fixture(tmp_path)
    out = tmp_path / "comparison"
    r.run(
        "compare",
        {k: paths[k] for k in ["MRI", "a", "b"]},
        dict(schema_a="forknet14", schema_b="forknet14"),
        out,
    )
    report = json.loads((out / "results.json").read_text())
    report["rows"][0]["voxels_a"] = 999
    (out / "results.json").write_text(json.dumps(report))
    manifest = json.loads((out / "research.json").read_text())
    manifest["sha256"]["results.json"] = sha256(out / "results.json")
    (out / "research.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="replay"):
        r.verify(out)


def test_mismatched_grid_rejected_before_publish(tmp_path):
    im, paths, a, u = fixture(tmp_path)
    other = image(a)
    other.affine[0, 3] = 20
    other.set_qform(other.affine, 1)
    other.set_sform(other.affine, 1)
    nib.save(other, paths["b"])
    out = tmp_path / "bad"
    with pytest.raises(ValueError, match="geometry"):
        r.run(
            "compare",
            {k: paths[k] for k in ["MRI", "a", "b"]},
            dict(schema_a="forknet14", schema_b="forknet14"),
            out,
        )
    assert not out.exists()


def test_lesion_export_requires_FLAIR_and_is_separate(tmp_path):
    im, paths, a, u = fixture(tmp_path)
    inputs = {k: paths[k] for k in ["MRI", "labels", "uniform", "lesion"]}
    out = tmp_path / "lesions"
    with pytest.raises(ValueError, match="FLAIR"):
        r.run(
            "lesions",
            inputs,
            dict(schema="forknet14", assumption="separate_candidate"),
            out,
        )
    inputs["FLAIR"] = paths["MRI"]
    r.run(
        "lesions",
        inputs,
        dict(schema="forknet14", assumption="separate_candidate"),
        out,
    )
    assert r.verify(out)["status"] == "complete"


def test_roast_unknown_requires_explicit_proxy():
    im = image()
    a = np.full(im.shape, 6, np.uint8)
    a[2, 2, 2] = 0
    u = np.ones(im.shape, np.uint8)
    mapping = dict(
        format="auto-uniform-roast-map-v1",
        schema="forknet14",
        labels={str(v["id"]): 1 for v in r.labels_for("forknet14")},
        assumption_description="Mathematical mapping test",
    )
    with pytest.raises(ValueError, match="proxy"):
        r.roast_export(a, u, im, "forknet14", mapping)
    mapping.update(unknown_is_proxy=True, unknown_foreground_target=6)
    result, maps = r.roast_export(a, u, im, "forknet14", mapping)
    assert (
        result["unknown_foreground_proxy_voxels"] == 1
        and maps["roast_six_tissues"][2, 2, 2] == 6
    )
    assert not result["automatically_runnable_ROAST_case"]


def test_field_preset_export_and_exclusion(tmp_path):
    im, paths, a, u = fixture(tmp_path)
    files = {k: paths[k] for k in ["MRI", "labels"]}
    files["exclude"] = paths["lesion"]
    m = metadata()
    m["nonlesion"]["MRI_sha256"] = m["lesion"]["MRI_sha256"] = sha256(paths["MRI"])
    p = tmp_path / "pair.json"
    p.write_text(json.dumps(m))
    files["metadata"] = p
    for name, value in [("nonlesion", 4.0), ("lesion", 2.0)]:
        p = tmp_path / (name + "_J.nii.gz")
        nib.save(image(np.full(im.shape, value)), p)
        files[name] = p
    out = tmp_path / "fields"
    r.run("fields", files, dict(schema="forknet14"), out)
    result = json.loads((out / "results.json").read_text())
    assert len(result["rows"]) == 3 and not result["SFG_available"]
    assert (
        all(v["PDJ_percent"] == 100 for v in result["rows"])
        and r.verify(out)["status"] == "complete"
    )


def test_grace_atomic_failure_never_publishes_partial_result(tmp_path, monkeypatch):
    from uniform_tissue_workbench.grace_research import run
    import uniform_tissue_workbench.predict as predict

    def fail(*args, **kwargs):
        p = Path(args[2])
        p.mkdir()
        (p / "partial").write_text("partial")
        raise RuntimeError("inference failed")

    monkeypatch.setattr(predict, "predict_case", fail)
    with pytest.raises(RuntimeError, match="inference"):
        run(tmp_path / "T1.nii.gz", tmp_path / "weights.pth", tmp_path / "result")
    assert not (tmp_path / "result").exists()


def test_current_density_isotropic_ohms_law_and_Jbrain_domain():
    im = image()
    labels = np.zeros(im.shape, np.uint8)
    labels[1:3] = 6
    labels[3:5] = 7
    electric = np.zeros((*im.shape, 1, 3))
    electric[..., 0, 0] = 3
    electric[..., 0, 1] = 4
    sigma = np.full(im.shape, 0.2)
    sigma[0, 0, 0] = np.nan
    m = dict(
        format="auto-uniform-current-density-v1",
        electric_field_units="V/m",
        conductivity_units="S/m",
        components="RAS",
        **metadata()["nonlesion"],
    )
    result, maps = r.current_density(electric, sigma, labels, im, m, "forknet14")
    assert all(row["median_J_A_per_m2"] == 1 for row in result["rows"])
    assert np.isnan(maps["J_magnitude_A_per_m2"][0, 0, 0])
    assert np.isnan(maps["Jbrain_magnitude_A_per_m2"][0]).all()
    assert np.all(maps["Jbrain_magnitude_A_per_m2"][1:5] == 1)


def test_current_density_export_replays_nan_fields_and_units(tmp_path):
    im, paths, a, u = fixture(tmp_path)
    m = dict(
        format="auto-uniform-current-density-v1",
        electric_field_units="V/m",
        conductivity_units="S/m",
        components="magnitude",
        **metadata()["nonlesion"],
    )
    m["MRI_sha256"] = sha256(paths["MRI"])
    p = tmp_path / "provenance.json"
    p.write_text(json.dumps(m))
    files = {k: paths[k] for k in ["MRI", "labels"]}
    files["metadata"] = p
    for key, value in [("electric_field", 5.0), ("conductivity", 0.2)]:
        p = tmp_path / (key + ".nii.gz")
        nib.save(image(np.full(im.shape, value)), p)
        files[key] = p
    out = tmp_path / "current"
    r.run("current_density", files, dict(schema="forknet14"), out)
    assert r.verify(out)["status"] == "complete"
    data = np.asarray(nib.load(out / "Jbrain_magnitude_A_per_m2.nii.gz").dataobj)
    assert np.isnan(data[a == 0]).all() and np.all(data[a > 0] == 1)
    manifest = json.loads((out / "research.json").read_text())
    assert set(manifest["overlays"]) == {"current_density_valid"}


@pytest.mark.parametrize(
    "change", ["negative_sigma", "units", "vector_basis", "complex"]
)
def test_current_density_rejects_invalid_physics_metadata(change):
    im = image()
    a = np.ones(im.shape)
    sigma = a.copy()
    labels = np.full(im.shape, 6, np.uint8)
    m = dict(
        format="auto-uniform-current-density-v1",
        electric_field_units="V/m",
        conductivity_units="S/m",
        components="magnitude",
        **metadata()["nonlesion"],
    )
    if change == "negative_sigma":
        sigma[0, 0, 0] = -0.1
    elif change == "units":
        m["conductivity_units"] = "mS/cm"
    elif change == "vector_basis":
        a = np.ones((*im.shape, 3))
        m["components"] = "voxel"
    else:
        a = a.astype(np.complex128) + 1j
    with pytest.raises(ValueError):
        r.current_density(a, sigma, labels, im, m, "forknet14")


def test_standard_NIfTI_fifth_axis_current_vectors():
    im = image()
    a = np.zeros((*im.shape, 1, 3))
    b = a.copy()
    a[..., 0, 0] = 4
    b[..., 0, 1] = 2
    result, _ = r.fields(a, b, np.ones(im.shape, np.uint8), im, metadata())
    assert result["rows"][0]["PDJ_percent"] == 100


def test_QC_atlas_laterality_and_compartment_disagreement():
    im = image()
    labels = np.zeros(im.shape, np.uint8)
    regions = np.zeros(im.shape, np.uint16)
    labels[1:3] = 6
    labels[3:4] = 6
    regions[1:3] = 2
    regions[3:4] = 41
    labels[6, 5, 5] = 6
    regions[6, 5, 5] = 8
    result, maps = r.qc(labels, np.ones(im.shape, np.uint8), im, "forknet14", regions)
    row = next(v for v in result["rows"] if v["id"] == 6)
    assert (
        result["independent_atlas_laterality_available"]
        and row["left_atlas_overlap_voxels"] == 221
    )
    assert maps["qc_flags"][6, 5, 5] & 16


def test_identical_numeric_affines_with_different_spatial_units_are_refused(tmp_path):
    im, paths, a, u = fixture(tmp_path)
    other = nib.load(paths["b"])
    other.header.set_xyzt_units("meter")
    nib.save(other, paths["b"])
    with pytest.raises(ValueError, match="Millimeter"):
        r.run(
            "compare",
            {k: paths[k] for k in ["MRI", "a", "b"]},
            dict(schema_a="forknet14", schema_b="forknet14"),
            tmp_path / "bad_units",
        )


def test_research_cannot_add_outputs_inside_a_frozen_input_case(tmp_path):
    im, paths, a, u = fixture(tmp_path)
    (tmp_path / "anatomy.json").write_text("{}")
    with pytest.raises(ValueError, match="outside the frozen"):
        r.run(
            "qc",
            {k: paths[k] for k in ["MRI", "labels", "uniform"]},
            dict(schema="forknet14"),
            tmp_path / "nested_result",
        )
    assert not (tmp_path / "nested_result").exists()


def test_GRACE_lesion_proxy_uses_GRACE_CSF_identity_and_separate_candidate():
    im = image()
    values = np.ones(im.shape, np.uint8)
    u = np.ones_like(values)
    w = np.zeros_like(values)
    w[2, 3, 4] = 1
    record, maps = r.lesions(values, u, w, im, "grace11", "csf_proxy")
    assert record["lesion_model_label"] == 4 and maps["lesion_model"][2, 3, 4] == 4
    record, maps = r.lesions(values, u, w, im, "grace11", "separate_candidate")
    assert maps["lesion_model"][2, 3, 4] == 16 and np.all(values == 1)


def test_time_series_is_rejected_before_loading_field_payload(tmp_path, monkeypatch):
    im = image()

    class TimeSeries:
        shape = (*im.shape, 1000)
        header = im.header
        affine = im.affine
        get_qform = im.get_qform
        get_sform = im.get_sform
        get_data_dtype = im.get_data_dtype

        @property
        def dataobj(self):
            raise AssertionError("Invalid time series must not be materialized")

    monkeypatch.setattr(
        r.nib,
        "load",
        lambda path: TimeSeries() if Path(path).name == "series.nii.gz" else im,
    )
    with pytest.raises(ValueError, match="three-component"):
        r._compute(
            tmp_path,
            dict(
                operation="current_density",
                sources=dict(MRI="MRI.nii.gz", electric_field="series.nii.gz"),
                settings=dict(schema="forknet14"),
            ),
        )
