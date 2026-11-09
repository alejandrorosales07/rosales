import copy, csv, json
from pathlib import Path
import numpy as np
import nibabel as nib
import pytest
from uniform_tissue_workbench.reference_native import (
    schema_identity,
    validate_annotation,
    compute,
    evaluate,
    verify,
    FORMAT,
)
from uniform_tissue_workbench.core import sha256, json_write, save_native_labels


def image():
    a = np.diag([1.5, 2.0, 3.0, 1.0])
    a[:3, 3] = [-10, 20, 30]
    im = nib.Nifti2Image(np.ones((7, 8, 9), dtype=np.float32), a)
    im.header.set_xyzt_units("mm")
    im.set_qform(a, 1)
    im.set_sform(a, 1)
    return im


def annotation(mri_sha="a" * 64):
    return dict(
        format=FORMAT,
        MRI_sha256=mri_sha,
        schema_sha256=schema_identity()[1],
        reference_role="manual_nonexpert",
        independent_of_prediction=True,
        coverage="full_volume",
        zero_label_is_valid=True,
        description="Synthetic software test; not anatomical validation",
        rater_count=1,
    )


def test_exact_tissue_agreement_and_both_empty_is_not_a_perfect_score():
    im = image()
    t = np.zeros(im.shape, dtype=np.uint8)
    t[2:5, 2:5, 2:5] = 6
    before = t.copy()
    report, matrix, error, valid = compute(t, t, im, annotation())
    assert (
        report["tissue_micro_dice"] == 1
        and report["named_prediction_coverage_of_reference_tissue"] == 1
        and report["classes_in_macro_mean"] == 1
    )
    assert next(r for r in report["tissues"] if r["id"] == 7)["metrics"]["dice"] is None
    assert (
        matrix.sum() == t.size
        and np.count_nonzero(error == 2) == 27
        and np.array_equal(t, before)
        and valid.all()
    )
    assert not report["clinical_accuracy_established"] and len(report["tissues"]) == 14


def test_abstaining_everywhere_cannot_game_overlap_or_coverage():
    im = image()
    ref = np.zeros(im.shape, dtype=np.uint8)
    ref[2:5, 2:5, 2:5] = 6
    pred = np.zeros_like(ref)
    report, _, error, _ = compute(pred, ref, im, annotation())
    assert (
        report["tissue_micro_dice"] == 0
        and report["named_prediction_coverage_of_reference_tissue"] == 0
        and report["accuracy_among_named_predictions_on_reference_tissue"] is None
    )
    assert (
        np.count_nonzero(error == 5) == 27
        and report["unclassified_prediction_at_reference_tissue_voxels"] == 27
    )


def test_wrong_class_is_false_positive_and_false_negative():
    im = image()
    ref = np.zeros(im.shape, dtype=np.uint8)
    ref[2, 3, 4] = 6
    pred = ref.copy()
    pred[2, 3, 4] = 7
    report, matrix, error, _ = compute(pred, ref, im, annotation())
    assert report["tissue_micro_dice"] == 0 and error[2, 3, 4] == 3
    assert (
        report["accuracy_among_named_predictions_on_reference_tissue"] == 0
        and matrix.sum() == ref.size
    )


def test_partial_reference_exposes_exclusions_and_disables_surface_metrics():
    im = image()
    ref = np.full(im.shape, 65535, dtype=np.uint16)
    domain = np.zeros(im.shape, dtype=np.uint8)
    domain[2:5, 2:5, 2:5] = 1
    ref[domain > 0] = 6
    pred = np.full(im.shape, 6, dtype=np.uint8)
    j = annotation()
    j["coverage"] = "partial_annotation"
    j["zero_label_is_valid"] = False
    report, _, error, valid = compute(pred, ref, im, j, domain=domain)
    assert (
        report["scored_voxels"] == 27
        and report["predicted_named_voxels_outside_scoring_domain"] == pred.size - 27
        and not report["full_volume_surface_metrics_available"]
    )
    assert (
        next(r for r in report["tissues"] if r["id"] == 6)["metrics"]["HD95_mm"] is None
        and np.count_nonzero(error == 0) == pred.size - 27
    )


@pytest.mark.parametrize(
    "bad",
    [
        "MRI",
        "schema",
        "role",
        "independence",
        "coverage",
        "zero",
        "description",
        "rater",
        "full_zero",
        "algorithm",
    ],
)
def test_reference_provenance_is_explicit_and_bound_to_MRI(bad):
    j = annotation()
    if bad == "MRI":
        j["MRI_sha256"] = "b" * 64
    if bad == "schema":
        j["schema_sha256"] = "b" * 64
    if bad == "role":
        j["reference_role"] = "ground_truth_because_model_agrees"
    if bad == "independence":
        j["independent_of_prediction"] = 1
    if bad == "coverage":
        j["coverage"] = "assume_full"
    if bad == "zero":
        j["zero_label_is_valid"] = 1
    if bad == "description":
        j["description"] = ""
    if bad == "rater":
        j["rater_count"] = True
    if bad == "full_zero":
        j["zero_label_is_valid"] = False
    if bad == "algorithm":
        j["reference_role"] = "algorithm_output"
    with pytest.raises(ValueError):
        validate_annotation(j, "a" * 64)


@pytest.mark.parametrize(
    "bad",
    [
        "partial_without_domain",
        "full_with_partial",
        "nonbinary",
        "unannotated_inside",
        "unknown_class",
        "empty_domain",
        "only_ignored_zeros",
    ],
)
def test_annotation_domain_errors_are_refused(bad):
    im = image()
    p = np.zeros(im.shape, dtype=np.uint8)
    r = p.astype(np.uint16)
    j = annotation()
    domain = None
    if bad == "partial_without_domain":
        j["coverage"] = "partial_annotation"
    if bad == "full_with_partial":
        domain = np.zeros(im.shape, dtype=np.uint8)
        domain[2, 3, 4] = 1
    if bad == "nonbinary":
        domain = np.full(im.shape, 2, dtype=np.uint8)
    if bad == "unannotated_inside":
        r[2, 3, 4] = 65535
    if bad == "unknown_class":
        r[2, 3, 4] = 13
    if bad == "empty_domain":
        j["coverage"] = "partial_annotation"
        domain = np.zeros(im.shape, dtype=np.uint8)
    if bad == "only_ignored_zeros":
        j["coverage"] = "partial_annotation"
        j["zero_label_is_valid"] = False
        domain = np.ones(im.shape, dtype=np.uint8)
    with pytest.raises(ValueError):
        compute(p, r, im, j, domain=domain)


@pytest.mark.parametrize(
    "mutation", ["changed_file", "rehashed_table", "omitted_table", "metric_boolean"]
)
def test_portable_reference_export_replays_and_detects_tampering(
    tmp_path, monkeypatch, mutation
):
    import uniform_tissue_workbench.anatomy_workflow as workflow

    # Reference-processing integration only. Frozen-case verification itself is
    # exercised by the independent anatomical export/replay tests.
    monkeypatch.setattr(
        workflow, "verify", lambda root: dict(case_name="Synthetic reference fixture")
    )
    case = tmp_path / "case"
    (case / "source").mkdir(parents=True)
    im = image()
    nib.save(im, case / "source/T1.nii.gz")
    json_write(case / "anatomy.json", dict(synthetic=True))
    t = np.zeros(im.shape, dtype=np.uint8)
    t[2:5, 2:5, 2:5] = 6
    save_native_labels(t, im, case / "tissues_revised.nii.gz")
    ref = tmp_path / "reference.nii.gz"
    save_native_labels(t, im, ref)
    meta = tmp_path / "annotation.json"
    json_write(meta, annotation(sha256(case / "source/T1.nii.gz")))
    before = {
        p: sha256(p)
        for p in [ref, meta, case / "source/T1.nii.gz", case / "tissues_revised.nii.gz"]
    }
    out = tmp_path / "comparison"
    report = evaluate(case, ref, meta, out)
    assert report["tissue_micro_dice"] == 1 and verify(out)["scored_voxels"] == t.size
    assert all(sha256(p) == digest for p, digest in before.items())
    if mutation == "changed_file":
        (out / "confusion.npz").write_bytes(b"changed")
    else:
        saved = json.loads((out / "reference_evaluation.json").read_text())
        table = out / "tissue_agreement.csv"
        if mutation == "metric_boolean":
            saved["tissue_micro_dice"] = True
        if mutation == "omitted_table":
            del saved["sha256"]["tissue_agreement.csv"]
            table.write_text("unverified values")
        if mutation == "rehashed_table":
            with table.open(newline="") as stream:
                reader = csv.DictReader(stream)
                fields = reader.fieldnames
                rows = list(reader)
            rows[5]["dice"] = "123"
            with table.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
            saved["sha256"]["tissue_agreement.csv"] = sha256(table)
        json_write(out / "reference_evaluation.json", saved)
    with pytest.raises(ValueError):
        verify(out)
