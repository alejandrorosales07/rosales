"""Every-label native audit and conservative replayable refinement.

All models are predictions. Unknown tissue remains explicit. No smoothing,
component-size deletion, hole filling or head-foreground editing is performed.
"""

from dataclasses import dataclass, asdict
import numpy as np
from scipy import ndimage as ndi
from .spatial_cache import cached_array, distance_threshold
from .anatomy import checked_inputs, atlas_targets, NAMED_IDS, BRAIN

WITHHELD_CODES = (4, 5, 7, 9)
NAMED_CODES = (1, 2, 3, 6)
REVIEW_BITS = {
    1: "Named prediction outside Uniform",
    2: "Unclassified head foreground; not known air",
    4: "Brain prediction more than 3 mm outside independent support",
    8: "Extracranial identity in strict brain core",
    16: "Cerebral/cerebellar compartment disagreement",
    32: "Original plane disagreement",
    64: "Low original uncalibrated maximum sigmoid",
    128: "Within-class intensity tail; diagnostic only",
    256: "Acquisition-boundary prediction",
    512: "Small component; not a deletion criterion",
    1024: "Strong global neural alternative; not truth",
    2048: "Nonpositive T1 or aligned T2 measurement",
    4096: "Non-CSF prediction in strict ventricle core",
    8192: "Extracranial identity deep inside combined brain envelope",
}


@dataclass(frozen=True)
class AllLabelPolicy:
    neural_enabled: bool = True
    mean_score: float = 0.9
    plane_score: float = 0.8
    score_margin: float = 0.2
    agreeing_planes: int = 3
    core_margin_mm: float = 2.0
    original_brain_exterior_margin_mm: float = 3.0
    quarantine_separate_gm: bool = True
    gm_exterior_margin_mm: float = 2.0
    quarantine_brain_envelope_conflicts: bool = True
    brain_envelope_margin_mm: float = 2.0
    exclude_unobserved_outside_head: bool = True
    outside_head_margin_mm: float = 2.0
    fill_minimum_head_percentile: float = 50.0

    def validate(self):
        for name in [
            "neural_enabled",
            "quarantine_separate_gm",
            "quarantine_brain_envelope_conflicts",
            "exclude_unobserved_outside_head",
        ]:
            if type(getattr(self, name)) is not bool:
                raise ValueError("Explicit Boolean all-label policy required")
        if not all(np.isfinite(v) for v in asdict(self).values()):
            raise ValueError("Finite policy required")
        if (
            not 0.8 <= self.mean_score < 1
            or not 0.7 <= self.plane_score < 1
            or not 0.1 <= self.score_margin < 1
            or self.agreeing_planes != 3
        ):
            raise ValueError("Conservative all-three-plane global competition required")
        if (
            min(
                self.core_margin_mm,
                self.gm_exterior_margin_mm,
                self.brain_envelope_margin_mm,
                self.outside_head_margin_mm,
            )
            < 2
            or self.original_brain_exterior_margin_mm < 3
            or not 50 <= self.fill_minimum_head_percentile <= 99
        ):
            raise ValueError("Unsafe distance or observable-fill policy")


def core_targets(regions, spacing, margin=2.0):
    return cached_array(
        "core_targets",
        [regions],
        [tuple(float(v) for v in spacing), float(margin)],
        lambda: _core_targets(regions, spacing, margin),
    )


def _core_targets(regions, spacing, margin):
    target = atlas_targets(regions)
    core = np.zeros(target.shape, dtype=np.uint8)
    for k in [6, 7, 8, 9, 10]:
        mask = target == k
        if mask.any():
            core[ndi.distance_transform_edt(mask, sampling=spacing) > margin] = k
    return core


def prediction_summary(indices, scores, uniform):
    idx = np.asarray(indices)
    v = np.asarray(scores, dtype=np.float32)
    u = np.asarray(uniform)
    if (
        not np.isin(u, [0, 1]).all()
        or idx.ndim != 1
        or not np.issubdtype(idx.dtype, np.integer)
        or not np.array_equal(idx, np.flatnonzero(u))
    ):
        raise ValueError("Exact ordered whole-head score coverage required")
    if (
        v.shape != (len(idx), 3, 14)
        or not np.isfinite(v).all()
        or np.any((v < 0) | (v > 1))
    ):
        raise ValueError(
            "Finite three-plane scores for all 14 confirmed classes required"
        )
    mean = v.mean(axis=1)
    winner = mean.argmax(axis=1)
    top = mean[np.arange(len(idx)), winner]
    selected = np.take_along_axis(
        v, np.broadcast_to(winner[:, None, None], (len(idx), 3, 1)), axis=2
    )[:, :, 0]
    return dict(
        indices=idx,
        mean_scores=mean,
        winner=NAMED_IDS[winner],
        top=top,
        margin=top - np.partition(mean, -2, axis=1)[:, -2],
        votes=(v.argmax(axis=2) == winner[:, None]).sum(axis=1).astype(np.uint8),
        minimum_winning_plane_score=selected.min(axis=1),
    )


def _inputs(tissues, source_tissues, uniform, regions, support, affine, t1, t2, lesion):
    t, u, r, s, a, spacing = checked_inputs(
        tissues, uniform, regions, support, affine, lesion=lesion
    )
    raw = np.asarray(source_tissues)
    x = np.asarray(t1)
    y = np.asarray(t2)
    if (
        raw.shape != t.shape
        or not np.isin(raw, [0, *NAMED_IDS]).all()
        or any(v.shape != t.shape or not np.isfinite(v).all() for v in [x, y])
    ):
        raise ValueError("Known original labels and finite aligned T1/T2 required")
    protected = (
        np.zeros(t.shape, dtype=bool)
        if lesion is None
        else np.asarray(lesion, dtype=bool)
    )
    stem = np.column_stack(np.nonzero(r == 16))
    guard = float((stem @ a[2, :3] + a[2, 3]).min()) + 3.0
    superior = (
        a[2, 0] * np.arange(t.shape[0])[:, None, None]
        + a[2, 1] * np.arange(t.shape[1])[None, :, None]
        + a[2, 2] * np.arange(t.shape[2])[None, None, :]
        + a[2, 3]
    )
    return (
        t,
        raw,
        u,
        r,
        s,
        a,
        spacing,
        x,
        y,
        protected,
        np.broadcast_to(superior > guard, t.shape),
    )


def refine(
    tissues,
    source_tissues,
    uniform,
    regions,
    support,
    affine,
    t1,
    t2,
    *,
    evidence=None,
    indices=None,
    scores=None,
    lesion=None,
    policy=None,
):
    p = policy or AllLabelPolicy()
    p.validate()
    t, raw, u, r, s, a, spacing, x, y, protected, above = _inputs(
        tissues, source_tissues, uniform, regions, support, affine, t1, t2, lesion
    )
    out = np.array(t, copy=True, order="C")
    changes = np.zeros(t.shape, dtype=np.uint8)
    filled = 0
    strong_count = 0
    if p.neural_enabled:
        if evidence is None:
            if indices is None or scores is None:
                raise ValueError("Whole-head neural evidence required")
            evidence = prediction_summary(indices, scores, u)
        if not np.array_equal(evidence["indices"], np.flatnonzero(u)):
            raise ValueError("Whole-head evidence coverage mismatch")
        idx = evidence["indices"]
        winner = evidence["winner"]
        current = t.ravel()[idx]
        core = core_targets(r, spacing, p.core_margin_mm).ravel()[idx]
        outer = np.isin(winner, [1, 2, 3, 4, 5, 12, 14]) & ~s.ravel()[idx]
        allowed = outer | (np.isin(winner, [6, 7, 8, 9, 10]) & (core == winner))
        allowed &= ~np.isin(current, [11, 15])
        original_brain = np.isin(raw.ravel()[idx], BRAIN) | np.isin(current, BRAIN)
        outside = distance_threshold(
            ~s, spacing, p.original_brain_exterior_margin_mm
        ).ravel()[idx]
        allowed &= ~(outer & original_brain & ((~outside) | ~above.ravel()[idx]))
        positive = []
        for image in [x, y]:
            values = image[u & (image > 0)]
            positive.append(
                float(np.percentile(values, p.fill_minimum_head_percentile))
                if len(values)
                else np.inf
            )
        fill = above.ravel()[idx] & (
            (x.ravel()[idx] >= positive[0]) | (y.ravel()[idx] >= positive[1])
        )
        allowed &= (current != 0) | fill
        strong = (
            (evidence["top"] >= p.mean_score)
            & (evidence["margin"] >= p.score_margin)
            & (evidence["votes"] == 3)
            & (evidence["minimum_winning_plane_score"] >= p.plane_score)
        )
        strong_count = int(np.count_nonzero(strong & (winner != current)))
        accepted = (
            strong
            & allowed
            & (x.ravel()[idx] > 0)
            & (y.ravel()[idx] > 0)
            & ~protected.ravel()[idx]
            & (winner != current)
        )
        out.ravel()[idx[accepted]] = winner[accepted]
        changes.ravel()[idx[accepted]] = 6
        filled = int(np.count_nonzero(accepted & (current == 0)))
    if p.quarantine_brain_envelope_conflicts:
        depth = distance_threshold(r > 0, spacing, p.brain_envelope_margin_mm)
        conflict = (
            np.isin(out, [1, 2, 3, 4, 5, 12, 14]) & u & above & ~protected & depth
        )
        out[conflict] = 0
        changes[conflict] = 9
    gm_audit = dict(
        enabled=p.quarantine_separate_gm, withheld_voxels=0, withheld_components=0
    )
    if p.quarantine_separate_gm:
        gm = np.isin(out, [7, 9])
        count = int(gm.sum())
        overlap = float(np.count_nonzero(gm & s) / count) if count else 1.0
        if overlap < 0.5:
            raise ValueError(
                "GM and independent support disagree broadly; refinement refused"
            )
        cc, n = ndi.label(gm, structure=np.ones((3, 3, 3), dtype=bool))
        blocked = np.zeros(n + 1, dtype=bool)
        blocked[0] = True
        outside = distance_threshold(
            ~s, spacing, p.gm_exterior_margin_mm, comparison="lt"
        )
        for mask in [outside, ~u, ~above, protected]:
            blocked[np.unique(cc[mask])] = True
        withheld = (~blocked)[cc]
        out[withheld] = 0
        changes[withheld] = 7
        gm_audit.update(
            withheld_voxels=int(withheld.sum()),
            withheld_components=int((~blocked).sum()),
            connectivity=26,
            minimum_exterior_distance_mm=p.gm_exterior_margin_mm,
            GM_support_overlap=overlap,
            component_size_is_selection_criterion=False,
        )
    if p.exclude_unobserved_outside_head:
        distance = distance_threshold(~u, spacing, p.outside_head_margin_mm)
        excluded = (out > 0) & ~u & ~s & ~protected & distance & (x <= 0) & (y <= 0)
        out[excluded] = 0
        changes[excluded] = 8
    changes[t == out] = 0
    idx = np.flatnonzero(changes)
    codes = changes.ravel()[idx]
    available = u.ravel()[idx].copy()
    winning = np.zeros(len(idx), dtype=np.uint8)
    score = np.zeros(len(idx), dtype=np.float32)
    margin = score.copy()
    votes = np.zeros(len(idx), dtype=np.uint8)
    if evidence is not None:
        positions = np.searchsorted(evidence["indices"], idx[available])
        winning[available] = evidence["winner"][positions]
        score[available] = evidence["top"][positions]
        margin[available] = evidence["margin"][positions]
        votes[available] = evidence["votes"][positions]
    else:
        available[:] = False
    decisions = dict(
        flat_indices=idx,
        old_labels=t.ravel()[idx].astype(np.uint8),
        new_labels=out.ravel()[idx],
        change_code=codes,
        neural_evidence_available=available,
        decision_uses_neural_evidence=codes == 6,
        global_winner=winning,
        global_mean_score=score,
        global_mean_margin=margin,
        global_agreeing_planes=votes,
    )
    record = dict(
        policy=asdict(p),
        all_native_voxels_inspected=int(t.size),
        all_head_voxels_with_neural_alternatives=int(u.sum())
        if evidence is not None
        else 0,
        named_refinements=int(np.count_nonzero(changes == 6)),
        unclassified_foreground_filled=filled,
        withheld_GM_voxels=int(np.count_nonzero(changes == 7)),
        brain_envelope_conflicts_withheld=int(np.count_nonzero(changes == 9)),
        unobserved_outside_head_excluded=int(np.count_nonzero(changes == 8)),
        strong_alternative_voxels_before_anatomical_gates=strong_count,
        separate_GM_review=gm_audit,
        thin_identity_ids_preserved_from_neural_self_reassignment=[11, 15],
        model_scores_calibrated=False,
        independent_anatomical_ground_truth_available=False,
        original_sources_changed=False,
        Uniform_foreground_changed=False,
        protected_lesion_voxels_changed=0,
        label_smoothing=False,
        component_size_cleanup=False,
        status="review_required",
    )
    return out, changes, record, decisions, evidence


def audit(
    tissues,
    uniform,
    regions,
    support,
    affine,
    t1,
    t2,
    schema,
    *,
    disagreement=None,
    confidence=None,
    lesion=None,
    prediction=None,
    previous=None,
):
    t, raw, u, r, s, a, spacing, x, y, protected, above = _inputs(
        tissues, tissues, uniform, regions, support, affine, t1, t2, lesion
    )
    flags = np.zeros(t.shape, dtype=np.uint16)
    flags[(t > 0) & ~u] |= 1
    flags[(t == 0) & u] |= 2
    distance = distance_threshold(~s, spacing, 3)
    flags[np.isin(t, BRAIN) & distance] |= 4
    cores = core_targets(r, spacing)
    flags[(cores > 0) & np.isin(t, [1, 2, 3, 4, 5, 12, 14])] |= 8
    depth = distance_threshold(r > 0, spacing, 2)
    flags[depth & np.isin(t, [1, 2, 3, 4, 5, 12, 14])] |= 8192
    target = atlas_targets(r)
    flags[
        (np.isin(t, [6, 7]) & np.isin(target, [8, 9]))
        | (np.isin(t, [8, 9]) & np.isin(target, [6, 7]))
    ] |= 16
    flags[(cores == 10) & (t != 10)] |= 4096
    if disagreement is not None:
        d = np.asarray(disagreement)
        if d.shape != t.shape or not np.isin(d, [0, 1]).all():
            raise ValueError("Aligned binary disagreement required")
        flags[(d > 0) & u] |= 32
    if confidence is not None:
        c = np.asarray(confidence)
        if c.shape != t.shape or not np.isfinite(c).all() or np.any((c < 0) | (c > 1)):
            raise ValueError("Aligned finite confidence required")
        flags[(c < 0.6) & u] |= 64
    boundary = np.zeros(t.shape, dtype=bool)
    for axis in range(3):
        sl = [slice(None)] * 3
        for end in [0, -1]:
            sl[axis] = end
            boundary[tuple(sl)] = True
    flags[(t > 0) & boundary] |= 256
    flags[(t > 0) & ((x <= 0) | (y <= 0))] |= 2048
    selected = t.ravel()[prediction["indices"]] if prediction is not None else None
    if prediction is not None:
        alternative = (
            (prediction["winner"] != selected)
            & (prediction["top"] >= 0.9)
            & (prediction["margin"] >= 0.2)
            & (prediction["votes"] == 3)
            & (prediction["minimum_winning_plane_score"] >= 0.8)
        )
        flags.ravel()[prediction["indices"][alternative]] |= 1024
    old = np.asarray(previous) if previous is not None else None
    if old is not None and (
        old.shape != t.shape or not np.isin(old, [0, *NAMED_IDS]).all()
    ):
        raise ValueError("Known aligned previous labels required")
    definitions = {int(row["id"]): row for row in schema["labels"]}
    if set(definitions) != set(NAMED_IDS.tolist()):
        raise ValueError("Exactly 14 confirmed named definitions required")
    rows = []
    ml = abs(float(np.linalg.det(a[:3, :3]))) / 1000
    for k in NAMED_IDS:
        mask = t == k
        head = mask & u
        cc, n = ndi.label(mask, structure=np.ones((3, 3, 3), dtype=bool))
        sizes = np.bincount(cc.ravel(), minlength=n + 1)
        tiny = np.flatnonzero((sizes < 10) & (np.arange(n + 1) > 0))
        flags[np.isin(cc, tiny)] |= 512
        profiles = {}
        for name, image in [("T1", x), ("T2_on_T1", y)]:
            values = image[head & (image > 0)]
            if len(values):
                q = np.percentile(values, [0.5, 25, 50, 75, 99.5])
                profiles[name] = dict(
                    percentiles=[0.5, 25, 50, 75, 99.5], values=[float(v) for v in q]
                )
                flags[head & (image > 0) & ((image < q[0]) | (image > q[-1]))] |= 128
            else:
                profiles[name] = dict(positive_samples=0)
        row = dict(
            id=int(k),
            name=definitions[int(k)]["name"],
            voxels=int(mask.sum()),
            inside_Uniform_voxels=int(head.sum()),
            volume_ml_inside_Uniform=float(head.sum() * ml),
            outside_Uniform_voxels=int((mask & ~u).sum()),
            components_26_connected=int(n),
            components_smaller_than_10_voxels=len(tiny),
            component_size_is_error_or_deletion_criterion=False,
            review_signal_counts={},
            intensity_profiles=profiles,
            review_status="anatomical_reference_required",
            expert_validated=False,
        )
        if old is not None:
            row.update(
                previous_voxels=int((old == k).sum()),
                added_voxels=int((mask & (old != k)).sum()),
                removed_voxels=int(((old == k) & ~mask).sum()),
            )
        if prediction is not None:
            selection = selected == k
            column = int(np.flatnonzero(NAMED_IDS == k)[0])
            total = int(selection.sum())
            row.update(
                neural_audited_head_voxels=total,
                current_identity_is_global_mean_winner_voxels=int(
                    np.count_nonzero(selection & (prediction["winner"] == k))
                ),
                current_identity_mean_sigmoid_median=float(
                    np.median(prediction["mean_scores"][selection, column])
                )
                if total
                else None,
                score_is_calibrated_probability=False,
            )
        else:
            row["neural_audited_head_voxels"] = 0
        rows.append(row)
    # Count each flag once over the volume, then distribute by tissue ID.
    # This preserves integer counts while avoiding 14 scans per bit.
    for bit in REVIEW_BITS:
        counts = np.bincount(
            t[(flags & bit) > 0].astype(np.intp, copy=False), minlength=16
        )
        for row in rows:
            row["review_signal_counts"][str(bit)] = int(counts[row["id"]])
    summary = dict(
        status="review_required",
        all_native_voxels_inspected=int(t.size),
        all_head_voxels_inspected=int(u.sum()),
        orthogonal_slices=sum(t.shape),
        confirmed_named_labels_audited=14,
        excluded_unverified_channel=13,
        unclassified_foreground_voxels=int(((t == 0) & u).sum()),
        unclassified_foreground_volume_ml=float(((t == 0) & u).sum() * ml),
        acquisition_boundary_predicted_voxels=int(np.count_nonzero((t > 0) & boundary)),
        neural_coverage_head_voxels=len(prediction["indices"])
        if prediction is not None
        else 0,
        review_signal_definitions=REVIEW_BITS,
        review_signals_are_not_verified_errors=True,
        thin_structures_and_small_components_not_automatically_deleted=True,
        all_anatomical_boundaries_expert_verified=False,
        anatomical_accuracy_measured=False,
        label_smoothing=False,
        head_foreground_changed=False,
    )
    return dict(summary=summary, labels=rows), flags
