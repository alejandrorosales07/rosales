"""Broad model-failure review signals, explicitly not anatomical validation."""

import numpy as np


def assess(labels, uniform, disagreement, schema):
    a = np.asarray(labels)
    u = np.asarray(uniform)
    d = np.asarray(disagreement)
    if not (a.shape == u.shape == d.shape) or not u.any():
        raise ValueError("Aligned tissue and review masks required")
    if (
        not np.isin(u, [0, 1]).all()
        or not np.isin(d, [0, 1]).all()
        or not np.isin(a, [0, *[row["id"] for row in schema["labels"]]]).all()
    ):
        raise ValueError("Known integer labels and binary review masks required")
    u = u.astype(bool)
    d = d.astype(bool)
    counts = np.bincount(a[u].astype(np.int64), minlength=16)
    head = int(u.sum())
    flags = []
    wm = int(counts[6] + counts[8])
    cortical = int(counts[4])
    cancellous = int(counts[5])
    if wm / head < 0.01:
        flags.append(
            dict(
                code="very_small_WM_prediction",
                severity="high",
                reason="Predicted white matter occupies less than 1% of the whole-head mask; inspect input contrast and model generalization. This is a broad adult whole-head review rule, not a diagnostic reference range.",
            )
        )
    if max(cancellous, cortical) > 3 * max(min(cancellous, cortical), 1):
        flags.append(
            dict(
                code="bone_class_imbalance",
                severity="high",
                reason="The two bone-class volumes differ by more than a factor of three; inspect class mapping and cross-tissue confusion. This heuristic is not a biological normal range and does not establish either bone volume.",
            )
        )
    outside = int(np.count_nonzero((a > 0) & ~u))
    fraction = outside / max(int(np.count_nonzero(a)), 1)
    if fraction > 0.05:
        flags.append(
            dict(
                code="tissues_outside_Uniform",
                severity="high",
                reason="More than 5% of predicted tissue lies outside Uniform; review both masks.",
            )
        )
    disagreement_fraction = float(np.count_nonzero(d & u) / head)
    if disagreement_fraction > 0.5:
        flags.append(
            dict(
                code="large_plane_disagreement",
                severity="high",
                reason="The three plane predictions disagree in more than half of Uniform.",
            )
        )
    return dict(
        heuristic_status="flags_present" if flags else "no_simple_flags",
        flags=flags,
        white_matter_fraction_of_Uniform=wm / head,
        plane_disagreement_fraction_of_Uniform=disagreement_fraction,
        labelled_tissue_fraction_outside_Uniform=fraction,
        anatomical_accuracy_established=False,
        anatomical_review="required",
        review_rules_scope="Broad adult whole-head implementation-failure checks; not validated biological normal ranges or a quality certificate",
        no_labels_changed_by_QC=True,
    )
