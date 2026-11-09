"""Verified two-stage export, retaining source data and exact policy evidence."""

from pathlib import Path
from dataclasses import asdict
import json, csv, shutil, tempfile, os
import numpy as np
import nibabel as nib
from .core import sha256, json_write, save_native_labels, forms_equal, validate_image
from .all_labels import (
    AllLabelPolicy,
    refine,
    audit,
    WITHHELD_CODES,
    NAMED_CODES,
    REVIEW_BITS,
)

VOLUME_FIELDS = [
    "id",
    "name",
    "voxels",
    "inside_Uniform_voxels",
    "volume_ml_inside_Uniform",
    "outside_Uniform_voxels",
    "added_voxels",
    "removed_voxels",
    "neural_audited_head_voxels",
    "review_status",
]
SLICE_FIELDS = [
    "label_id",
    "name",
    "axis",
    "slice",
    "label_voxels",
    "review_signal_voxels",
]

from .performance import timed_phase


def diagnostic_schemas():
    names = {
        1: "Exterior_named_correction",
        2: "Core_named_correction",
        3: "Compartment_named_correction",
        4: "Incompatible_identity_withheld",
        5: "Unsupported_WM_withheld",
        6: "Strong_global_named_refinement",
        7: "Unsupported_GM_withheld",
        8: "Unobserved_exterior_exclusion",
        9: "Combined_brain_envelope_identity_withheld",
    }
    changes = {
        "labels": [
            dict(
                id=k,
                name=name,
                rgba=[0.1, 0.95, 0.4, 1.0]
                if k in NAMED_CODES
                else [1.0, 0.25, 0.25, 1.0]
                if k == 8
                else [1.0, 0.4, 0.05, 1.0],
            )
            for k, name in names.items()
        ]
    }
    unknown = {
        "labels": [
            dict(
                id=1,
                name="Withheld_prediction_unclassified_head",
                rgba=[1.0, 0.4, 0.05, 1.0],
            )
        ]
    }
    pending = {
        "labels": [
            dict(id=k, name=name, rgba=[1.0, 0.65, 0.1, 1.0])
            for k, name in [
                (1, "Exterior_identity_unresolved"),
                (2, "Core_identity_unresolved"),
                (3, "Compartment_uncertain"),
                (4, "Unsupported_WM_unknown"),
                (5, "Unsupported_GM_unknown"),
                (6, "Combined_brain_envelope_unknown"),
            ]
        ]
    }
    return changes, unknown, pending


def _replace_labels(values, image, path):
    path = Path(path)
    with tempfile.TemporaryDirectory(
        dir=path.parent, prefix=".review-label-"
    ) as folder:
        staged = Path(folder) / path.name
        save_native_labels(values, image, staged)
        with staged.open("rb") as f:
            os.fsync(f.fileno())
        os.replace(staged, path)


def _replace_segmentation(values, image, path, schema):
    from .viewer_format import write_segmentation

    path = Path(path)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".review-seg-") as folder:
        staged = Path(folder) / path.name
        write_segmentation(values, image.affine, staged, schema)
        with staged.open("rb") as f:
            os.fsync(f.fileno())
        os.replace(staged, path)


def _load_sources(root):
    image = nib.load(root / "source/T1.nii.gz")
    load = lambda name: np.asarray(
        nib.load(root / "source" / (name + ".nii.gz")).dataobj
    )
    optional = lambda name: (
        load(name) if (root / "source" / (name + ".nii.gz")).is_file() else None
    )
    path = root / "source/T2_on_T1.nii.gz"
    if not path.is_file():
        path = root / "source/T2.nii.gz"
    t2 = nib.load(path)
    if t2.shape != image.shape or not np.array_equal(t2.affine, image.affine):
        raise ValueError("Aligned native T2 required for every-label review")
    return (
        image,
        load("tissues"),
        load("Uniform"),
        load("regions"),
        load("region_support"),
        load("T1"),
        np.asarray(t2.dataobj),
        optional("WMH_on_T1"),
        optional("disagreement"),
        optional("confidence"),
    )


def _combine(base, post, raw, final):
    out = base.copy()
    out[post > 0] = post[post > 0]
    out[raw == final] = 0
    return out


def _counts(changes):
    return dict(
        changed_voxels=int(np.count_nonzero(changes)),
        named_relabelled_voxels=int(np.count_nonzero(np.isin(changes, NAMED_CODES))),
        quarantined_voxels=int(np.count_nonzero(np.isin(changes, WITHHELD_CODES))),
        unsupported_WM_withheld_voxels=int(np.count_nonzero(changes == 5)),
        base_incompatible_withheld_voxels=int(np.count_nonzero(changes == 4)),
        unsupported_GM_withheld_voxels=int(np.count_nonzero(changes == 7)),
        brain_envelope_incompatible_withheld_voxels=int(np.count_nonzero(changes == 9)),
        unobserved_outside_head_excluded_voxels=int(np.count_nonzero(changes == 8)),
    )


def _unresolved(root, post, changes):
    values = np.zeros(changes.shape, dtype=np.uint8)
    with np.load(root / "evidence/voxel_decisions.npz", allow_pickle=False) as d:
        pending = ~d["accepted"]
        values.ravel()[d["flat_indices"][pending]] = d["reason"][pending]
    values[(post == 6) | np.isin(changes, NAMED_CODES) | (changes == 8)] = 0
    for change, reason in [(5, 4), (7, 5), (9, 6)]:
        values[changes == change] = reason
    return values


def _tables(root, report, labels, flags):
    fields = VOLUME_FIELDS
    with (root / "all_label_volumes_and_review.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows({k: row[k] for k in fields} for row in report["labels"])
    with (root / "all_label_slice_review.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SLICE_FIELDS)
        w.writeheader()
        for row in report["labels"]:
            mask = labels == row["id"]
            signals = mask & (flags > 0)
            for axis in range(3):
                axes = tuple(i for i in range(3) if i != axis)
                count = mask.sum(axis=axes)
                flagged = signals.sum(axis=axes)
                for index in range(labels.shape[axis]):
                    w.writerow(
                        dict(
                            label_id=row["id"],
                            name=row["name"],
                            axis=axis,
                            slice=index,
                            label_voxels=int(count[index]),
                            review_signal_voxels=int(flagged[index]),
                        )
                    )


from .spatial_cache import scoped_geometry


@scoped_geometry
@timed_phase("all_label_refinement_export")
def extend(directory, *, all_label_evidence=None, make_html=True):
    from .anatomy_workflow import verify, class_inventory, slice_inventory
    from .all_label_evidence import load as load_evidence
    from .region_metrics import tissue_region_quality
    from .quality import assess
    from .quantify import tissue_volumes
    from .anatomy import candidates, Policy
    from .anatomy_review import write_html, write_contact_sheets, write_slicer_script

    root = Path(directory).resolve()
    base_report = verify(root)
    if base_report.get("all_label_stage"):
        raise ValueError("Review already extended; use a new child export")
    image, raw, u, r, s, x, y, lesion, dis, confidence = _load_sources(root)
    evidence = root / "evidence"
    base = np.asarray(nib.load(root / "tissues_revised.nii.gz").dataobj)
    base_changes = np.asarray(nib.load(root / "changes.nii.gz").dataobj)
    for source, dest in [
        ("tissues_revised.nii.gz", "base_tissues.nii.gz"),
        ("changes.nii.gz", "base_changes.nii.gz"),
        ("unclassified_head.nii.gz", "base_unclassified.nii.gz"),
        ("audit.json", "base_audit.json"),
    ]:
        shutil.copyfile(root / source, evidence / dest)
    json_write(evidence / "base_anatomy.json", base_report)
    paths = {k: root / "source" / (k + ".nii.gz") for k in base_report["source_sha256"]}
    prediction = None
    if all_label_evidence is not None:
        prediction = load_evidence(all_label_evidence, paths)
        shutil.copytree(
            all_label_evidence,
            evidence / "all_labels",
            ignore=lambda folder, names: [n for n in names if n.startswith(".")],
        )
    policy = AllLabelPolicy(neural_enabled=prediction is not None)
    final, post, post_audit, decisions, prediction = refine(
        base,
        raw,
        u,
        r,
        s,
        image.affine,
        x,
        y,
        evidence=prediction,
        lesion=lesion,
        policy=policy,
    )
    changes = _combine(base_changes, post, raw, final)
    counts = _counts(changes)
    quarantine = np.isin(changes, WITHHELD_CODES).astype(np.uint8)
    schema = json.loads((root / "schema.json").read_text())
    for row in schema["labels"]:
        if row["id"] == 7:
            row["rgba"] = [0.32, 0.66, 1.0, 1.0]
    json_write(root / "schema.json", schema)
    previous = (
        np.asarray(nib.load(evidence / "previous_tissues.nii.gz").dataobj)
        if (evidence / "previous_tissues.nii.gz").is_file()
        else raw
    )
    review, flags = audit(
        final,
        u,
        r,
        s,
        image.affine,
        x,
        y,
        schema,
        disagreement=dis,
        confidence=confidence,
        lesion=lesion,
        prediction=prediction,
        previous=previous,
    )
    before, _ = audit(
        raw,
        u,
        r,
        s,
        image.affine,
        x,
        y,
        schema,
        disagreement=dis,
        confidence=confidence,
        lesion=lesion,
        prediction=prediction,
    )
    json_write(root / "all_label_review.json", review)
    json_write(root / "all_label_review_original.json", before)
    json_write(root / "all_label_refinement.json", post_audit)
    with tempfile.TemporaryDirectory(dir=evidence, prefix=".post-decisions-") as folder:
        staged = Path(folder) / "post_voxel_decisions.npz"
        np.savez_compressed(staged, **decisions)
        os.replace(staged, evidence / "post_voxel_decisions.npz")
    for name, values in [
        ("tissues_revised.nii.gz", final),
        ("changes.nii.gz", changes),
        ("unclassified_head.nii.gz", quarantine),
        ("all_label_flags.nii.gz", flags),
        ("evidence/post_changes.nii.gz", post),
    ]:
        _replace_labels(values, image, root / name)
    _replace_segmentation(final, image, root / "Tissues_Revised.seg.nrrd", schema)
    diagnostic, unknown_schema, pending_schema = diagnostic_schemas()
    if changes.any():
        _replace_segmentation(
            changes, image, root / "Tissue_changes.seg.nrrd", diagnostic
        )
    else:
        (root / "Tissue_changes.seg.nrrd").unlink(missing_ok=True)
    if quarantine.any():
        _replace_segmentation(
            quarantine, image, root / "Unclassified_head.seg.nrrd", unknown_schema
        )
    else:
        (root / "Unclassified_head.seg.nrrd").unlink(missing_ok=True)
    after = candidates(
        final,
        u,
        r,
        s,
        image.affine,
        disagreement=dis,
        lesion=lesion,
        policy=Policy(**base_report["policy"]),
    )
    _replace_labels(after["flags"], image, root / "review_flags.nii.gz")
    quality, _ = tissue_region_quality(final, r, s, u, image)
    json_write(root / "quality_after.json", quality)
    json_write(
        root / "all_tissue_quality_after.json",
        assess(
            final,
            u,
            dis if dis is not None else np.zeros(final.shape, dtype=np.uint8),
            schema,
        ),
    )
    json_write(
        root / "class_inventory.json",
        class_inventory(raw, final, after["flags"], image, schema),
    )
    rows, summary = tissue_volumes(final, u.astype(bool), image, schema)
    summary.update(
        quarantined_prediction_voxels=counts["quarantined_voxels"],
        quarantined_prediction_volume_ml=float(
            quarantine.sum() * abs(np.linalg.det(image.affine[:3, :3])) / 1000
        ),
        quarantined_foreground_is_background=False,
        biological_tissue_class_added=False,
    )
    json_write(root / "tissue_volumes.json", dict(tissues=rows, summary=summary))
    (root / "all_slices.csv").unlink()
    slice_inventory(raw, final, flags, changes, image.affine, root / "all_slices.csv")
    transition = np.bincount(
        (raw[changes > 0].astype(int) * 16 + final[changes > 0]).ravel(), minlength=256
    )
    json_write(
        root / "transitions.json",
        [
            dict(
                old_label=int(k // 16), new_label=int(k % 16), voxels=int(transition[k])
            )
            for k in np.flatnonzero(transition)
        ],
    )
    _tables(root, review, final, flags)
    json_write(
        root / "audit.json",
        dict(
            base_stage=json.loads((evidence / "base_audit.json").read_text()),
            all_label_stage=post_audit,
            net_change_counts=counts,
        ),
    )
    pending = _unresolved(root, post, changes)
    _replace_labels(pending, image, root / "unresolved_candidates.nii.gz")
    if pending.any():
        _replace_segmentation(
            pending, image, root / "Unresolved_candidates.seg.nrrd", pending_schema
        )
    else:
        (root / "Unresolved_candidates.seg.nrrd").unlink(missing_ok=True)
    json_write(
        root / "contact_sheet_coverage.json",
        write_contact_sheets(root, x, final, changes, pending, schema),
    )
    write_slicer_script(root)
    from .review_support import write as write_support, FORMAT as SUPPORT_FORMAT

    queue, support_info, lesion_info, wmh = write_support(
        root, image, final, raw, u, flags, changes, schema
    )
    if make_html:
        write_html(
            root,
            image,
            x,
            y,
            raw,
            final,
            flags,
            changes,
            schema,
            base_report["case_name"],
            uniform=u,
            audit_report=review,
            flag_definitions=REVIEW_BITS,
            previous=previous,
            review_queue=queue,
            review_support=support_info,
            lesion_review=lesion_info,
            wmh=wmh,
            flair=np.asarray(nib.load(root / "source/FLAIR_on_T1.nii.gz").dataobj)
            if (root / "source/FLAIR_on_T1.nii.gz").is_file()
            else None,
        )
    report = dict(base_report, **counts)
    report.update(
        all_label_stage=True,
        all_label_policy=asdict(policy),
        base_stage={k: v for k, v in base_report.items() if k != "sha256"},
        all_confirmed_labels_audited=14,
        neural_audited_head_voxels=review["summary"]["neural_coverage_head_voxels"],
        all_label_stage_named_refinements=post_audit["named_refinements"],
        base_stage_abstained_voxels=base_report["abstained_voxels"],
        abstained_voxels=int(np.count_nonzero((pending > 0) & (quarantine == 0))),
        uncertain_voxels=int(np.count_nonzero(pending)),
        FEM_recompute_required=bool(changes.any()),
        no_expert_anatomical_accuracy_claim=True,
        review_support_version=SUPPORT_FORMAT,
    )
    from .review_integrity import FORMAT as INTEGRITY_FORMAT

    report.update(
        review_integrity_format=INTEGRITY_FORMAT, html_review_available=bool(make_html)
    )
    (root / "README.md").write_text(
        f"""# {report["case_name"]} — every-label review {report["software_version"]}

Load source/T1.nii.gz and Tissues_Revised.seg.nrrd in Slicer. Hide earlier segmentation versions. No smoothing or size cleanup is applied. Original source data, Uniform and lesion masks remain unchanged.

All {raw.size:,} native voxels, {sum(raw.shape)} orthogonal slices and 14 confirmed tissue classes were audited. Whole-head neural evidence covers {report["neural_audited_head_voxels"]:,} foreground voxels. The unverified channel 13 remains excluded. Net changes from the raw source: {counts["named_relabelled_voxels"]:,} named relabels, {counts["quarantined_voxels"]:,} withheld tissue identities inside unchanged head foreground, and {counts["unobserved_outside_head_excluded_voxels"]:,} narrowly excluded unobserved exterior predictions.

Green identifies supported named corrections, orange identifies withheld head-foreground identities, and red identifies the exterior exclusion. Codes 4/5/7/9 are withheld; code 6 is a named correction and code 8 is exterior. Zero inside Uniform is unknown, not known air or outside the head. No biological tissue class is invented.

all_label_review.json describes every class. all_label_slice_review.csv covers every label and every native orthogonal slice, including empty slices. all_label_flags.nii.gz contains exact review bits. The offline review.html provides individual labels, T1/T2, before/after and review signals. Every decision is replayable from the separate base and added stage evidence. The compact neural evidence retains exact prepared MRI cubes, unquantized all-class means, global plane winners and selected-class plane scores; all policy inputs were compared bit-for-bit to raw scores.

The offline viewer also provides optional aligned FLAIR, protected LST candidate clusters and a tissue-filtered spatial review queue. Priority regions are possible problems, not verified errors. Download review notes before closing and import them to resume; notes are bound to this exact segmentation and do not edit labels or certify anatomy. WMH_final_tissue_review.json retains native-FLAIR burden separately from mapped T1 counts. Missing FLAIR is unavailable, not zero burden.

Use all_label_volumes_and_review.csv for inside-Uniform tissue quantities. Legacy tissue_volumes.json reports all stored label voxels and separately counts those inside/outside Uniform. All unknown foreground is reported separately; newly withheld foreground is a subset of it.

The added named stage requires all three global plane winners, mean at least .90, margin at least .20, minimum winning-class plane score .80, positive T1/T2, protected lesions and anatomical gates. Dura/vessels are preserved from added neural self-reassignment. Intracranial extracranial identities more than 2 mm inside the combined brain envelope and separate GM-family components wholly at least 2 mm outside support can be withheld without guessing identity. Component size does not trigger deletion; Uniform is never edited. Source defacing or missing anatomy cannot be reconstructed from absent measurements.

These are research predictions with no expert voxelwise tissue reference. Thin anatomy, bone subclasses, boundaries and remaining conflicts need independent review. Outputs remain review_required; engineering checks do not prove anatomical accuracy or perfection. Historical FEM fields are excluded and need new review/meshing/solving for corrected labels.
""",
        encoding="utf-8",
    )
    report["sha256"] = {
        p.relative_to(root).as_posix(): sha256(p)
        for p in root.rglob("*")
        if p.is_file()
        and p.name != "anatomy.json"
        and not any(v.startswith(".") for v in p.relative_to(root).parts)
    }
    json_write(root / "anatomy.json", report)
    verify(root)
    return report


def verify_extension(
    root, report, base, base_changes, *, skip_review_support=False, base_audit=None
):
    from .all_label_evidence import load as load_evidence

    image, raw, u, r, s, x, y, lesion, dis, confidence = _load_sources(root)
    policy = AllLabelPolicy(**report["all_label_policy"])
    paths = {k: root / "source" / (k + ".nii.gz") for k in report["source_sha256"]}
    prediction = (
        load_evidence(root / "evidence/all_labels", paths)
        if policy.neural_enabled
        else None
    )
    final, post, record, decisions, _ = refine(
        base,
        raw,
        u,
        r,
        s,
        image.affine,
        x,
        y,
        evidence=prediction,
        lesion=lesion,
        policy=policy,
    )
    changes = _combine(base_changes, post, raw, final)
    for name, expected in [
        ("tissues_revised.nii.gz", final),
        ("changes.nii.gz", changes),
        ("unclassified_head.nii.gz", np.isin(changes, WITHHELD_CODES)),
        ("evidence/post_changes.nii.gz", post),
        ("unresolved_candidates.nii.gz", _unresolved(root, post, changes)),
    ]:
        actual = nib.load(root / name)
        values = validate_image(actual, label=True)
        if (
            not np.array_equal(values, expected)
            or not np.array_equal(actual.affine, image.affine)
            or not forms_equal(actual, image)
        ):
            raise ValueError("Every-label replay/geometry mismatch: " + name)
    with np.load(
        root / "evidence/post_voxel_decisions.npz", allow_pickle=False
    ) as saved:
        if set(saved.files) != set(decisions) or any(
            not np.array_equal(saved[k], decisions[k]) for k in saved.files
        ):
            raise ValueError("Post-stage decisions fail exact replay")
    if json.loads((root / "all_label_refinement.json").read_text()) != record:
        raise ValueError("Post-stage summary fails replay")
    for key, value in _counts(changes).items():
        if report[key] != value:
            raise ValueError("Net decision count mismatch: " + key)
    if lesion is not None and np.any((raw != final) & (lesion > 0)):
        raise ValueError("Protected lesion tissue was changed")
    schema = json.loads((root / "schema.json").read_text())
    canonical = json.loads(
        Path(__file__).with_name("forknet15_labels.json").read_text()
    )
    names = {row["id"]: row["name"] for row in canonical["labels"]}
    from .anatomy import NAMED_IDS

    if [row["id"] for row in schema["labels"]] != NAMED_IDS.tolist():
        raise ValueError("Complete canonical 14-tissue inventory required")
    if any(row["name"] != names.get(row["id"]) for row in schema["labels"]):
        raise ValueError("Declared tissue identity names changed")
    previous = (
        np.asarray(nib.load(root / "evidence/previous_tissues.nii.gz").dataobj)
        if (root / "evidence/previous_tissues.nii.gz").is_file()
        else raw
    )
    expected, flags = audit(
        final,
        u,
        r,
        s,
        image.affine,
        x,
        y,
        schema,
        disagreement=dis,
        confidence=confidence,
        lesion=lesion,
        prediction=prediction,
        previous=previous,
    )
    flag_image = nib.load(root / "all_label_flags.nii.gz")
    if (
        json.loads((root / "all_label_review.json").read_text())
        != json.loads(json.dumps(expected))
        or not np.array_equal(np.asarray(flag_image.dataobj), flags)
        or not forms_equal(flag_image, image)
        or not np.array_equal(flag_image.affine, image.affine)
    ):
        raise ValueError("Every-label voxel audit fails independent regeneration")
    if (
        report["all_confirmed_labels_audited"] != 14
        or report["neural_audited_head_voxels"]
        != expected["summary"]["neural_coverage_head_voxels"]
    ):
        raise ValueError("Every-label coverage mismatch")
    pending = _unresolved(root, post, changes)
    if report["uncertain_voxels"] != int(np.count_nonzero(pending)) or report[
        "abstained_voxels"
    ] != int(np.count_nonzero((pending > 0) & ~np.isin(changes, WITHHELD_CODES))):
        raise ValueError("Stale unresolved review count")
    from .review_integrity import verify_snapshot

    if base_audit is None:
        raise ValueError("Replayed base audit required for report verification")
    verify_snapshot(
        root,
        report,
        image,
        raw,
        final,
        u,
        r,
        s,
        x,
        y,
        changes,
        flags,
        schema,
        expected,
        record,
        base_audit,
        disagreement=dis,
        confidence=confidence,
        lesion=lesion,
        prediction=prediction,
        skip_review_support=skip_review_support,
    )
    if report.get("review_support_version") and not skip_review_support:
        from .review_support import verify as verify_support, FORMAT as SUPPORT_FORMAT

        if report["review_support_version"] != SUPPORT_FORMAT:
            raise ValueError("Unknown linked review-support version")
        verify_support(root, image, final, raw, u, flags, changes, schema)
    return True
