import base64, csv, gzip, json, shutil
from pathlib import Path
import numpy as np
import nibabel as nib
import pytest
from anatomy_case_factory import make_case
from uniform_tissue_workbench.core import sha256, json_write
from uniform_tissue_workbench.anatomy_workflow import verify
from uniform_tissue_workbench.viewer_format import (
    write_native_nrrd,
    write_segmentation,
    verify_native_nrrd,
    segment_extent,
)


def small_schema():
    return dict(
        labels=[
            dict(id=2, name="Fat", rgba=[1.0, 0.5, 0.25, 1.0]),
            dict(id=15, name="Blood_vessels", rgba=[0.9, 0.1, 0.2, 1.0]),
        ]
    )


def native_values():
    values = np.zeros((7, 8, 9), dtype=np.uint8)
    values[1:4, 2:7, 3:9] = 2
    values[6, 0, 1] = 15
    affine = np.array(
        [[0, -0.9, 0, 14.125], [1.2, 0, 0, -35.5], [0, 0, -1.7, 60.75], [0, 0, 0, 1.0]]
    )
    return values, affine


@pytest.mark.parametrize("layout", ["C", "F", "readonly", "strided"])
def test_native_segmentation_roundtrip_sparse_IDs_extents_and_oblique_geometry(
    tmp_path, layout
):
    values, affine = native_values()
    if layout in ["C", "F"]:
        values = np.array(values, order=layout)
    if layout == "readonly":
        values.flags.writeable = False
    if layout == "strided":
        values = values[::-1]
    path = tmp_path / "native.seg.nrrd"
    write_segmentation(values, affine, path, small_schema())
    result = verify_native_nrrd(
        path, values, affine, schema=small_schema(), match_colors=True
    )
    assert result["voxel_values_exact"] and result["native_geometry_exact"]
    assert segment_extent(values, 99) == [0, -1, 0, -1, 0, -1]
    positions = np.argwhere(values == 2)
    assert segment_extent(values, 2) == [
        int(v) for pair in zip(positions.min(0), positions.max(0)) for v in pair
    ]


@pytest.mark.parametrize("dtype", ["int16", "float32", "float64"])
def test_native_MRI_viewer_copy_is_not_quantized(tmp_path, dtype):
    _, affine = native_values()
    values = np.arange(7 * 8 * 9).reshape(7, 8, 9).astype(dtype)
    if "float" in dtype:
        values = values / 13 - 0.25
    path = tmp_path / "MRI.nrrd"
    write_native_nrrd(values, affine, path)
    verify_native_nrrd(path, values, affine)


@pytest.mark.parametrize(
    "bad",
    [
        "name",
        "label_ID",
        "layer",
        "extent",
        "color",
        "smoothing",
        "state",
        "origin",
        "directions",
        "units",
        "size",
        "duplicate_header",
        "payload",
        "truncated_payload",
        "excess_payload",
    ],
)
def test_native_viewer_rejects_semantic_corruption_even_with_valid_file_bytes(
    tmp_path, bad
):
    values, affine = native_values()
    path = tmp_path / "native.seg.nrrd"
    write_segmentation(values, affine, path, small_schema())
    header, payload = path.read_bytes().split(b"\n\n", 1)
    substitutions = {
        "name": (b"Segment0_Name:=Fat", b"Segment0_Name:=WRONG_TISSUE"),
        "label_ID": (b"Segment0_LabelValue:=2", b"Segment0_LabelValue:=15"),
        "layer": (b"Segment0_Layer:=0", b"Segment0_Layer:=1"),
        "extent": (b"Segment0_Extent:=1 3 2 6 3 8", b"Segment0_Extent:=0 6 0 7 0 8"),
        "color": (b"Segment0_Color:=1 0.5 0.25", b"Segment0_Color:=0 0 0"),
        "smoothing": (b"Smoothing factor|0.0|", b"Smoothing factor|0.5|"),
        "state": (
            b"Segmentation.Status:inprogress|",
            b"Segmentation.Status:completed|",
        ),
        "origin": (b"space origin: (14.125,-35.5,60.75)", b"space origin: (0,0,0)"),
        "directions": (b"(0,1.2,0)", b"(0,nan,0)"),
        "units": (b'space units: "mm" "mm" "mm"', b'space units: "m" "m" "m"'),
        "size": (b"sizes: 7 8 9", b"sizes: 7 8 8"),
    }
    if bad in substitutions:
        before, after = substitutions[bad]
        assert before in header
        header = header.replace(before, after)
    if bad == "duplicate_header":
        header += b"\nsizes: 7 8 9"
    if bad == "payload":
        other = values.copy()
        other[0, 0, 0] = 15
        payload = gzip.compress(other.tobytes(order="F"), mtime=0)
    if bad == "truncated_payload":
        payload = payload[:-5]
    if bad == "excess_payload":
        payload = gzip.compress(values.tobytes(order="F") + b"excess", mtime=0)
    path.write_bytes(header + b"\n\n" + payload)
    with pytest.raises(ValueError):
        verify_native_nrrd(
            path, values, affine, schema=small_schema(), match_colors=True
        )


@pytest.fixture(scope="module")
def original_case(tmp_path_factory):
    return make_case(tmp_path_factory.mktemp("integrity-fixture"), make_html=True)


def refreshed(root, relative):
    report = json.loads((root / "anatomy.json").read_text())
    report["sha256"][relative] = sha256(root / relative)
    json_write(root / "anatomy.json", report)


def test_complete_reports_reconcile_known_native_volume_without_expert_accuracy_claim(
    original_case,
):
    report = verify(original_case)
    volume = json.loads((original_case / "tissue_volumes.json").read_text())
    assert volume["summary"]["Uniform_voxels"] == 32**3
    assert volume["summary"]["Uniform_volume_ml"] == pytest.approx(
        32**3 * 1.1 * 0.9 * 1.4 / 1000
    )
    assert report["reference_accuracy_measured"] is False
    assert report["review_integrity_format"] == "native-review-integrity-v1"


@pytest.mark.parametrize(
    "relative",
    [
        "tissue_volumes.json",
        "class_inventory.json",
        "transitions.json",
        "quality_before.json",
        "quality_after.json",
        "all_tissue_quality_before.json",
        "all_tissue_quality_after.json",
        "all_label_review_original.json",
        "audit.json",
        "evidence/base_audit.json",
        "evidence/base_anatomy.json",
        "contact_sheet_coverage.json",
    ],
)
def test_refuses_rehashed_incorrect_scientific_JSON(original_case, tmp_path, relative):
    root = tmp_path / "case"
    shutil.copytree(original_case, root)
    path = root / relative
    data = json.loads(path.read_text())
    if relative == "tissue_volumes.json":
        data["tissues"][0]["voxels"] += 123
        data["tissues"][0]["volume_ml"] += 12.3
    elif isinstance(data, list):
        data[0]["voxels" if "voxels" in data[0] else "revised_voxels"] += 1
    elif relative == "contact_sheet_coverage.json":
        data["files"] = data["files"][:-1]
    else:
        data["deliberately_incorrect_scientific_report"] = True
    json_write(path, data)
    refreshed(root, relative)
    with pytest.raises(ValueError):
        verify(root)


@pytest.mark.parametrize(
    "relative",
    [
        "all_label_volumes_and_review.csv",
        "all_label_slice_review.csv",
        "all_slices.csv",
        "spatial_review_queue.csv",
    ],
)
def test_refuses_rehashed_incorrect_or_extra_CSV_rows(
    original_case, tmp_path, relative
):
    root = tmp_path / "case"
    shutil.copytree(original_case, root)
    path = root / relative
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        rows = list(reader)
    assert rows
    if relative == "all_slices.csv":
        rows[0]["plane_origin_RAS_S_mm"] = "999999"
    elif relative == "spatial_review_queue.csv":
        rows[0]["I"] = "999999"
    else:
        rows[-1][
            "inside_Uniform_voxels"
            if relative == "all_label_volumes_and_review.csv"
            else "label_voxels"
        ] = "999999"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    refreshed(root, relative)
    with pytest.raises(ValueError):
        verify(root)


@pytest.mark.parametrize(
    "relative",
    [
        "tissue_volumes.json",
        "Tissues_Revised.seg.nrrd",
        "spatial_review_queue.csv",
        "all_label_flags.nii.gz",
    ],
)
def test_required_outputs_cannot_be_removed_from_checksum_inventory(
    original_case, tmp_path, relative
):
    root = tmp_path / "case"
    shutil.copytree(original_case, root)
    report = json.loads((root / "anatomy.json").read_text())
    del report["sha256"][relative]
    json_write(root / "anatomy.json", report)
    with pytest.raises(ValueError, match="omitted"):
        verify(root)


@pytest.mark.parametrize(
    "field,value",
    [
        ("reference_accuracy_measured", True),
        ("mask_smoothing", True),
        ("original_sources_changed", True),
        ("no_expert_anatomical_accuracy_claim", False),
        ("all_voxels_inspected", 1),
        ("orthogonal_slices_inspected", 1),
        ("base_stage_abstained_voxels", 999),
        ("source_manifest_sha256", "f" * 64),
    ],
)
def test_false_claims_and_coverage_metadata_do_not_pass_replay(
    original_case, tmp_path, field, value
):
    root = tmp_path / "case"
    shutil.copytree(original_case, root)
    report = json.loads((root / "anatomy.json").read_text())
    report[field] = value
    json_write(root / "anatomy.json", report)
    with pytest.raises(ValueError):
        verify(root)


@pytest.mark.parametrize(
    "relative",
    ["Tissues_Revised.seg.nrrd", "Tissues_Original.seg.nrrd", "T1_viewer.nrrd"],
)
def test_actual_Slicer_and_MRI_viewer_data_are_checked_after_rehash(
    original_case, tmp_path, relative
):
    root = tmp_path / "case"
    shutil.copytree(original_case, root)
    path = root / relative
    header, payload = path.read_bytes().split(b"\n\n", 1)
    if relative.endswith(".seg.nrrd"):
        header = header.replace(b"Segment0_Name:=Skin", b"Segment0_Name:=WRONG_TISSUE")
    else:
        values = np.asarray(nib.load(root / "source/T1.nii.gz").dataobj).copy()
        values[0, 0, 0] += 1
        payload = gzip.compress(values.tobytes(order="F"), mtime=0)
    path.write_bytes(header + b"\n\n" + payload)
    refreshed(root, relative)
    with pytest.raises(ValueError):
        verify(root)


@pytest.mark.parametrize(
    "field,value",
    [
        ("diagnostic_accuracy_established", True),
        ("lesion_masks_modified", True),
        ("stale_human_notes_rejected", False),
        ("human_review_status", "expert_verified"),
    ],
)
def test_review_support_cannot_claim_unperformed_expert_work(
    original_case, tmp_path, field, value
):
    root = tmp_path / "case"
    shutil.copytree(original_case, root)
    path = root / "review_support.json"
    record = json.loads(path.read_text())
    record[field] = value
    json_write(path, record)
    refreshed(root, "review_support.json")
    with pytest.raises(ValueError):
        verify(root)


@pytest.mark.parametrize(
    "bad",
    [
        "revised",
        "original",
        "flags",
        "foreground",
        "T1",
        "metadata",
        "missing_array",
        "extra_array",
        "template",
    ],
)
def test_rehashed_HTML_cannot_display_different_labels_or_reports(
    original_case, tmp_path, bad
):
    root = tmp_path / "case"
    shutil.copytree(original_case, root)
    path = root / "review.html"
    text = path.read_text()
    opening = '<script type="application/json" id="data">'
    before, rest = text.split(opening, 1)
    payload, after = rest.split("</script>", 1)
    pack = json.loads(payload)
    if bad in ["revised", "original", "flags", "foreground", "T1"]:
        decoded = bytearray(gzip.decompress(base64.b64decode(pack["arrays"][bad])))
        decoded[0] ^= 1
        pack["arrays"][bad] = base64.b64encode(gzip.compress(decoded, mtime=0)).decode()
    if bad == "metadata":
        pack["meta"]["case_name"] = "WRONG_PARTICIPANT"
    if bad == "missing_array":
        del pack["arrays"]["changes"]
    if bad == "extra_array":
        pack["arrays"]["unverified_display"] = pack["arrays"]["revised"]
    if bad == "template":
        assert "window.reviewReady=true" in after
        after = after.replace("window.reviewReady=true", "window.reviewReady=false")
    path.write_text(
        before + opening + json.dumps(pack, separators=(",", ":")) + "</script>" + after
    )
    refreshed(root, "review.html")
    with pytest.raises(ValueError):
        verify(root)


def test_source_role_cannot_be_omitted_while_its_image_is_used(original_case, tmp_path):
    root = tmp_path / "case"
    shutil.copytree(original_case, root)
    report = json.loads((root / "anatomy.json").read_text())
    del report["source_sha256"]["T2_on_T1"]
    del report["sha256"]["source/T2_on_T1.nii.gz"]
    json_write(root / "anatomy.json", report)
    with pytest.raises(ValueError, match="source"):
        verify(root)


def test_JSON_booleans_cannot_masquerade_as_zero_tissue_measurements(
    original_case, tmp_path
):
    root = tmp_path / "case"
    shutil.copytree(original_case, root)
    path = root / "tissue_volumes.json"
    record = json.loads(path.read_text())
    assert record["tissues"][0]["voxels"] == 0
    record["tissues"][0]["voxels"] = False
    json_write(path, record)
    refreshed(root, "tissue_volumes.json")
    with pytest.raises(ValueError, match="voxel replay"):
        verify(root)


@pytest.mark.parametrize("value", [False, None, 0, 1, "true", "omitted"])
def test_every_label_stage_cannot_be_disabled_by_metadata(
    original_case, tmp_path, value
):
    root = tmp_path / "case"
    shutil.copytree(original_case, root)
    report = json.loads((root / "anatomy.json").read_text())
    if value == "omitted":
        del report["all_label_stage"]
    else:
        report["all_label_stage"] = value
    path = root / "tissue_volumes.json"
    data = json.loads(path.read_text())
    data["tissues"][0]["volume_ml"] += 7
    json_write(path, data)
    report["sha256"]["tissue_volumes.json"] = sha256(path)
    json_write(root / "anatomy.json", report)
    with pytest.raises(ValueError, match="stage declaration"):
        verify(root)


@pytest.mark.parametrize("strip_inventory", [False, True])
def test_existing_stage_artifacts_prevent_an_inventory_downgrade(
    original_case, tmp_path, strip_inventory
):
    root = tmp_path / "case"
    shutil.copytree(original_case, root)
    report = json.loads((root / "anatomy.json").read_text())
    for key in [
        "all_label_stage",
        "all_label_policy",
        "base_stage",
        "all_confirmed_labels_audited",
        "review_integrity_format",
    ]:
        report.pop(key, None)
    if strip_inventory:
        for key in list(report["sha256"]):
            if key.startswith("all_label_") or key.startswith("evidence/base_"):
                del report["sha256"][key]
    json_write(root / "anatomy.json", report)
    with pytest.raises(ValueError, match="stage declaration"):
        verify(root)


@pytest.mark.parametrize("value", [False, None, "", 1, "unsupported", "omitted"])
def test_linked_review_verification_cannot_be_disabled_by_metadata(
    original_case, tmp_path, value
):
    root = tmp_path / "case"
    shutil.copytree(original_case, root)
    report = json.loads((root / "anatomy.json").read_text())
    if value == "omitted":
        del report["review_support_version"]
    else:
        report["review_support_version"] = value
    json_write(root / "anatomy.json", report)
    with pytest.raises(ValueError, match="review-support declaration"):
        verify(root)


@pytest.mark.parametrize(
    "relative", ["spatial_review_queue.json", "WMH_final_tissue_review.json"]
)
def test_linked_reports_preserve_scalar_types_without_HTML(
    original_case, tmp_path, relative
):
    root = tmp_path / "case"
    shutil.copytree(original_case, root)
    report = json.loads((root / "anatomy.json").read_text())
    (root / "review.html").unlink()
    del report["sha256"]["review.html"]
    report["html_review_available"] = False
    path = root / relative
    record = json.loads(path.read_text())
    if relative == "spatial_review_queue.json":
        assert record["all_label_voxels_preserved"] is True
        record["all_label_voxels_preserved"] = 1
        binding = "spatial_queue_sha256"
    else:
        assert record["new_model_inference"] is False
        record["new_model_inference"] = 0
        binding = "WMH_review_sha256"
    json_write(path, record)
    info = json.loads((root / "review_support.json").read_text())
    info[binding] = sha256(path)
    json_write(root / "review_support.json", info)
    for name in [relative, "review_support.json"]:
        report["sha256"][name] = sha256(root / name)
    json_write(root / "anatomy.json", report)
    with pytest.raises(ValueError, match="exact regeneration"):
        verify(root)


@pytest.mark.parametrize(
    "supplied",
    [
        "weights",
        "prepared",
        "both",
        "different_prepared",
        "invalid_weights",
        "external_base_scores",
    ],
)
def test_frozen_reuse_validates_redundant_arguments_before_publishing(
    tmp_path, monkeypatch, supplied
):
    import uniform_tissue_workbench.anatomy_workflow as flow
    import uniform_tissue_workbench.all_label_workflow as added
    import uniform_tissue_workbench.forknet as model

    source = tmp_path / "frozen"
    cache = source / "evidence/all_labels"
    (cache / "prepared").mkdir(parents=True)
    (source / "anatomy.json").write_text("{}")
    (cache / "evidence.json").write_text("{}")
    identity = dict(
        model_sha256={"T1_model": "a" * 64, "T2_model": "b" * 64},
        preprocessing_sha256="c" * 64,
    )
    json_write(cache / "prepared/inputs.json", identity)
    events = []
    kwargs = {}
    out = tmp_path / "output"
    if supplied in ["weights", "both", "invalid_weights"]:
        kwargs["weights"] = tmp_path / "weights"
    if supplied in ["prepared", "both", "different_prepared"]:
        kwargs["prepared"] = tmp_path / "prepared"
    if supplied == "external_base_scores":
        kwargs["scores"] = tmp_path / "scores"

    def weights(path):
        events.append("weights_checked")
        if supplied == "invalid_weights":
            raise ValueError("Invalid pinned weights")

    def prepared(path, paths):
        events.append("prepared_checked")
        return (
            identity
            if supplied != "different_prepared"
            else {**identity, "preprocessing_sha256": "d" * 64}
        )

    def base(case, target, **options):
        assert options["weights"] is options["prepared"] is options["scores"] is None
        events.append("base_replayed")
        target.mkdir()

    monkeypatch.setattr(flow, "source_case", lambda case: (source, {}, {}, None, None))
    monkeypatch.setattr(flow, "verify_prepared", prepared)
    monkeypatch.setattr(model, "verify_weights", weights)
    monkeypatch.setattr(flow, "_run_base", base)
    monkeypatch.setattr(
        added, "extend", lambda target, **options: {"status": "review_required"}
    )
    if supplied in ["different_prepared", "invalid_weights", "external_base_scores"]:
        with pytest.raises(ValueError):
            flow.run(source, out, **kwargs)
        assert not out.exists() and "base_replayed" not in events
    else:
        assert (
            flow.run(source, out, **kwargs)["status"] == "review_required"
            and out.is_dir()
        )
        assert "base_replayed" in events
        if "weights" in kwargs:
            assert events.index("weights_checked") < events.index("base_replayed")
        if "prepared" in kwargs:
            assert events.index("prepared_checked") < events.index("base_replayed")
