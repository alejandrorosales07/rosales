"""Conservative, reversible anatomical consistency proposals, without mask smoothing.

The independent parcellation and the ForkNet scores are predictions, not ground
truth. Named replacements require agreement between planes. Exterior brain
predictions without a supported replacement are withheld as unclassified head
foreground, rather than kept as a confident brain label. Unsupported separate WM-family predictions may be withheld as unknown inside
the unchanged head mask. No size-based cleanup, smoothing or hole filling is performed. Brainstem and spinal-cord continuation are protected.
"""

from dataclasses import asdict, dataclass
import numpy as np
from scipy import ndimage as ndi
from .spatial_cache import cached_array, distance_threshold

NAMED_IDS = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15], dtype=np.uint8)
BRAIN = (6, 7, 8, 9)
OUTER = (1, 2, 3, 4, 5, 10, 11, 12, 14, 15)
DEEP_IMPOSSIBLE = (0, 1, 2, 3, 4, 5, 12, 14)
FLAG_DEFINITIONS = {
    1: "Brain tissue more than 3 mm outside independent brain support",
    2: "Extracranial or unclassified label in an independent brain/ventricle core",
    4: "Unclassified voxel inside Uniform (may include internal air)",
    8: "Tissue label outside Uniform (either mask may be wrong)",
    16: "Cerebral/cerebellar compartment disagreement",
    32: "ForkNet plane disagreement",
    64: "WMH candidate outside independent brain support",
}


@dataclass(frozen=True)
class Policy:
    exterior_margin_mm: float = 5.0
    core_margin_mm: float = 2.0
    inferior_guard_mm: float = 3.0
    mean_score: float = 0.60
    plane_score: float = 0.50
    score_margin: float = 0.10
    agreeing_planes: int = 2
    quarantine_incompatible: bool = True
    quarantine_unsupported_wm: bool = True
    require_global_winner: bool = True

    def validate(self):
        if type(self.require_global_winner) is not bool:
            raise ValueError("Boolean global-competition policy required")
        if type(self.quarantine_incompatible) is not bool:
            raise ValueError("Boolean incompatible-label abstention policy required")
        if type(self.quarantine_unsupported_wm) is not bool:
            raise ValueError("Boolean unsupported-WM policy required")
        if not all(np.isfinite(v) for v in asdict(self).values()):
            raise ValueError("Finite anatomical policy required")
        if (
            self.exterior_margin_mm < 3
            or self.core_margin_mm < 1
            or self.inferior_guard_mm < 0
        ):
            raise ValueError("Unsafe anatomical distance policy")
        if (
            not 0 < self.mean_score < 1
            or not 0 < self.plane_score < 1
            or not 0 <= self.score_margin < 1
        ):
            raise ValueError("Invalid score policy")
        if self.agreeing_planes not in (2, 3):
            raise ValueError("At least two agreeing planes required")


def checked_inputs(
    tissues, uniform, regions, support, affine, disagreement=None, lesion=None
):
    t = np.asarray(tissues)
    u = np.asarray(uniform)
    r = np.asarray(regions)
    s = np.asarray(support)
    a = np.asarray(affine, dtype=float)
    if t.ndim != 3 or min(t.shape) < 3 or any(v.shape != t.shape for v in (u, r, s)):
        raise ValueError("Aligned nontrivial 3D arrays required")
    if not np.isin(t, [0, *NAMED_IDS]).all():
        raise ValueError("Unknown/unverified tissue label")
    for v in (u, s):
        if not np.isin(v, [0, 1]).all() or not v.any():
            raise ValueError("Nonempty binary masks required")
    if not np.isfinite(r).all() or np.any(r < 0) or not np.equal(r, np.floor(r)).all():
        raise ValueError("Nonnegative integer regions required")
    # Unknown atlas labels must not silently become background or a tissue.
    from .region_metrics import SCHEMA

    if not np.isin(r, [0, *[v["id"] for v in SCHEMA["labels"]]]).all():
        raise ValueError("Unknown independent region label")
    if (
        a.shape != (4, 4)
        or not np.isfinite(a).all()
        or not np.array_equal(a[3], [0, 0, 0, 1])
    ):
        raise ValueError("Valid native affine required")
    spacing = np.linalg.norm(a[:3, :3], axis=0)
    if np.any(spacing <= 0) or not np.allclose(
        (a[:3, :3] / spacing).T @ (a[:3, :3] / spacing), np.eye(3), atol=1e-5
    ):
        raise ValueError("Orthogonal nonsingular native geometry required")
    if np.any((r > 0) & ~s.astype(bool)):
        raise ValueError("Independent region labels must lie within their support mask")
    if not (
        np.isin(r, [2, 41]).any() and np.isin(r, [8, 47]).any() and (r == 16).any()
    ):
        raise ValueError("Independent brain coverage incomplete; correction refused")
    for v in (disagreement, lesion):
        if v is not None and (np.shape(v) != t.shape or not np.isin(v, [0, 1]).all()):
            raise ValueError("Aligned binary disagreement/lesion mask required")
    return t, u.astype(bool), r, s.astype(bool), a, spacing


def atlas_targets(regions):
    """Strict subsets only: no all-WM brainstem, ventral DC, or lesion mapping."""
    return cached_array("atlas_targets", [regions], {}, lambda: _atlas_targets(regions))


def _atlas_targets(regions):
    r = np.asarray(regions)
    target = np.zeros(r.shape, dtype=np.uint8)
    for ids, label in [
        ((2, 41), 6),
        ((7, 46), 8),
        ((8, 47), 9),
        ((10, 11, 12, 13, 17, 18, 26, 49, 50, 51, 52, 53, 54, 58), 7),
        ((4, 5, 14, 15, 24, 43, 44), 10),
    ]:
        target[np.isin(r, ids)] = label
    target[((r >= 1000) & (r < 3000))] = 7
    return target


def candidates(
    tissues,
    uniform,
    regions,
    support,
    affine,
    *,
    disagreement=None,
    lesion=None,
    policy=None,
):
    """Inspect every voxel. Reasons 1=exterior, 2=impossible core, 3=compartment.

    Distances select candidates; they do not erode, dilate, smooth or fill the
    output labels. The inferior guard is measured in physical superior RAS.
    """
    p = policy or Policy()
    p.validate()
    t, u, r, s, a, spacing = checked_inputs(
        tissues, uniform, regions, support, affine, disagreement, lesion
    )
    flags = np.zeros(t.shape, dtype=np.uint8)
    flags[np.isin(t, BRAIN) & distance_threshold(~s, spacing, 3)] |= 1
    flags[(t == 0) & u] |= 4
    flags[(t != 0) & ~u] |= 8
    cerebral = np.isin(r, [2, 41]) | ((r >= 1000) & (r < 3000))
    cerebellar = np.isin(r, [7, 8, 46, 47])
    flags[(np.isin(t, [6, 7]) & cerebellar) | (np.isin(t, [8, 9]) & cerebral)] |= 16
    if disagreement is not None:
        flags[np.asarray(disagreement, dtype=bool)] |= 32
    if lesion is not None:
        flags[np.asarray(lesion, dtype=bool) & ~s] |= 64
    from .all_labels import core_targets

    targets = atlas_targets(r)
    cores = core_targets(r, spacing, p.core_margin_mm) > 0
    impossible = cores & np.isin(t, DEEP_IMPOSSIBLE)
    flags[impossible] |= 2
    # Do not classify the spinal cord as scalp merely because FastSurfer's
    # brain mask ends at the inferior brainstem.
    stem = np.column_stack(np.nonzero(r == 16))
    inferior = float(np.min(stem @ a[2, :3] + a[2, 3])) + p.inferior_guard_mm
    superior = (
        a[2, 0] * np.arange(t.shape[0])[:, None, None]
        + a[2, 1] * np.arange(t.shape[1])[None, :, None]
        + a[2, 2] * np.arange(t.shape[2])[None, None, :]
        + a[2, 3]
    )
    reason = np.zeros(t.shape, dtype=np.uint8)
    reason[
        np.isin(t, BRAIN)
        & distance_threshold(~s, spacing, p.exterior_margin_mm)
        & (superior > inferior)
        & u
    ] = 1
    reason[impossible & u] = 2
    compartment = (
        ((t == 6) & (targets == 8))
        | ((t == 8) & (targets == 6))
        | ((t == 7) & (targets == 9))
        | ((t == 9) & (targets == 7))
    )
    reason[compartment & cores & u] = 3
    if lesion is not None:
        reason[np.asarray(lesion, dtype=bool)] = 0
    return dict(
        reason=reason,
        flags=flags,
        targets=targets,
        wm_context=dict(
            support=s,
            foreground=u,
            above_guard=np.broadcast_to(superior > inferior, t.shape),
            protected=np.asarray(lesion, dtype=bool)
            if lesion is not None
            else np.zeros(t.shape, dtype=bool),
        ),
        audit=dict(
            policy=asdict(p),
            inferior_guard_RAS_S_mm=inferior,
            flag_definitions=FLAG_DEFINITIONS,
            candidate_counts={str(k): int((reason == k).sum()) for k in (1, 2, 3)},
            all_voxels_inspected=int(t.size),
            mask_smoothing=False,
            head_foreground_component_deletion=False,
            blanket_component_cleanup=False,
            hole_filling=False,
            expert_ground_truth_available=False,
            independent_atlas_is_ground_truth=False,
            original_lesion_voxels_protected=int(np.count_nonzero(lesion))
            if lesion is not None
            else 0,
        ),
    )


def unsupported_white_matter(values, context):
    """Withhold whole 26-connected WM-family predictions lacking any support.

    Size is never a selection criterion. Any overlap with brain support, any
    voxel outside Uniform, any protected lesion or any inferior-guard voxel
    preserves the entire component. This changes tissue identity to unknown,
    never the head foreground. A broad disagreement refuses the operation.
    """
    t = np.asarray(values)
    masks = {
        k: np.asarray(context[k])
        for k in ["support", "foreground", "above_guard", "protected"]
    }
    if any(v.shape != t.shape or not np.isin(v, [0, 1]).all() for v in masks.values()):
        raise ValueError("Aligned binary context required for unsupported WM review")
    support = masks["support"].astype(bool)
    foreground = masks["foreground"].astype(bool)
    wm = np.isin(t, [6, 8])
    total = int(wm.sum())
    overlap = float(np.count_nonzero(wm & support) / total) if total else 1.0
    if overlap < 0.5:
        raise ValueError(
            "WM and independent brain support disagree broadly; separate-component withholding refused"
        )
    cc, n = ndi.label(wm, structure=np.ones((3, 3, 3), dtype=bool))
    blocked = np.zeros(n + 1, dtype=bool)
    blocked[0] = True
    for mask in [
        support,
        ~foreground,
        ~masks["above_guard"].astype(bool),
        masks["protected"].astype(bool),
    ]:
        blocked[np.unique(cc[mask])] = True
    selected = ~blocked
    withheld = selected[cc]
    counts = np.bincount(cc.ravel(), minlength=n + 1)
    audit = dict(
        connectivity=26,
        WM_family_ids=[6, 8],
        WM_voxels=total,
        WM_fraction_overlapping_independent_support=overlap,
        minimum_global_overlap_for_operation=0.5,
        components=int(n),
        withheld_components=int(selected.sum()),
        withheld_voxels=int(withheld.sum()),
        component_size_is_selection_criterion=False,
        every_withheld_component_wholly_outside_brain_support=True,
        every_withheld_component_wholly_inside_Uniform_and_above_inferior_guard=True,
        components_intersecting_lesions_preserved=True,
        selected_components=[
            dict(id=int(k), voxels=int(counts[k])) for k in np.flatnonzero(selected)
        ],
        anatomical_accuracy_established=False,
    )
    return withheld, cc, audit


def propose(tissues, candidate_info, indices, per_plane_scores, *, policy=None):
    """Return a copy and an exact sparse audit; never mutate the source array.

    Scores are independent, uncalibrated sigmoid outputs. Thresholds express a
    conservative operational rule, not a probability of anatomical correctness.
    """
    p = policy or Policy()
    p.validate()
    t = np.asarray(tissues)
    reason = np.asarray(candidate_info["reason"])
    target = np.asarray(candidate_info["targets"])
    if candidate_info["audit"].get("policy") != asdict(p):
        raise ValueError("Candidate and replacement policies differ")
    if (
        t.ndim != 3
        or not np.isin(t, [0, *NAMED_IDS]).all()
        or not np.isin(reason, [0, 1, 2, 3]).all()
    ):
        raise ValueError("Known native tissues and candidate reasons required")
    idx = np.asarray(indices)
    scores = np.asarray(per_plane_scores, dtype=np.float32)
    expected = np.flatnonzero(reason)
    if (
        idx.ndim != 1
        or not np.issubdtype(idx.dtype, np.integer)
        or not np.array_equal(idx, expected)
    ):
        raise ValueError("Scores must cover the exact ordered candidate mask")
    if (
        scores.shape != (len(idx), 3, len(NAMED_IDS))
        or not np.isfinite(scores).all()
        or np.any((scores < 0) | (scores > 1))
    ):
        raise ValueError(
            "Finite candidate scores in [0,1] required for all three planes and named classes"
        )
    if reason.shape != t.shape or target.shape != t.shape:
        raise ValueError("Candidate geometry mismatch")
    mean = scores.mean(axis=1)
    allowed = np.zeros(mean.shape, dtype=bool)
    rr = reason.ravel()[idx]
    tt = target.ravel()[idx]
    allowed[rr == 1] = np.isin(NAMED_IDS, OUTER)
    # For impossible deep labels permit a neural brain class, and then require
    # agreement with the independent atlas's specific tissue compartment.
    allowed[rr == 2] = np.isin(NAMED_IDS, [6, 7, 8, 9, 10])
    for ids in [(6, 8), (7, 9)]:
        selected = (rr == 3) & np.isin(t.ravel()[idx], ids)
        allowed[selected] = np.isin(NAMED_IDS, ids)
    masked = mean if p.require_global_winner else np.where(allowed, mean, -np.inf)
    best = masked.argmax(axis=1)
    label = NAMED_IDS[best]
    rows = np.arange(len(idx))
    top = masked[rows, best]
    runner = masked.copy()
    runner[rows, best] = -np.inf
    second = runner.max(axis=1)
    planes = (
        scores
        if p.require_global_winner
        else np.where(allowed[:, None, :], scores, -np.inf)
    )
    plane_best = planes.argmax(axis=2)
    plane_top = np.take_along_axis(
        planes, best[:, None, None].repeat(3, axis=1), axis=2
    )[:, :, 0]
    votes = ((plane_best == best[:, None]) & (plane_top >= p.plane_score)).sum(axis=1)
    accepted = (
        (top >= p.mean_score)
        & ((top - second) >= p.score_margin)
        & (votes >= p.agreeing_planes)
        & allowed[np.arange(len(indices)), best]
    )
    accepted &= (rr == 1) | (np.isin(rr, [2, 3]) & (label == tt))
    accepted &= label != t.ravel()[idx]
    quarantined = (
        np.isin(rr, [1, 2]) & ~accepted & (t.ravel()[idx] != 0)
        if p.quarantine_incompatible
        else np.zeros(len(idx), dtype=bool)
    )
    changed_decision = accepted | quarantined
    final_label = label.copy()
    final_label[quarantined] = 0
    out = np.array(t, copy=True, order="C")
    out.ravel()[idx[changed_decision]] = final_label[changed_decision]
    changed = np.zeros(t.shape, dtype=np.uint8)
    changed.ravel()[idx[accepted]] = rr[accepted]
    changed.ravel()[idx[quarantined]] = 4
    audit = dict(
        candidate_info["audit"],
        changed_voxels=int(changed_decision.sum()),
        named_relabelled_voxels=int(accepted.sum()),
        quarantined_voxels=int(quarantined.sum()),
        abstained_voxels=int((~changed_decision).sum()),
        uncertain_voxels=int((~accepted).sum()),
        unclassified_is_background=False,
        Uniform_foreground_changed=False,
        quarantine_rule=f"Unsupported nonzero labels in candidate reasons 1/2 only; exterior >{p.exterior_margin_mm:g} mm with inferior guard, or strict >{p.core_margin_mm:g} mm compartment core; inside Uniform and outside protected lesions",
        quarantine_is_anatomical_ground_truth=False,
        scores_calibrated=False,
        correction_is_anatomically_validated=False,
        status="review_required",
        old_FEM_fields_valid_for_changed_labels=False,
    )
    sparse = dict(
        flat_indices=idx,
        old_labels=t.ravel()[idx].astype(np.uint8),
        proposed_labels=final_label,
        alternative_named_labels=label,
        accepted=accepted,
        changed=changed_decision,
        quarantined=quarantined,
        decision=np.where(accepted, 1, np.where(quarantined, 2, 0)).astype(np.uint8),
        reason=rr,
        mean_score=top,
        runner_up_score=second,
        agreeing_planes=votes.astype(np.uint8),
    )
    sparse["neural_evidence_available"] = np.ones(len(idx), dtype=bool)
    sparse["component_id_26"] = np.zeros(len(idx), dtype=np.int32)
    if p.quarantine_unsupported_wm:
        withheld, components, component_audit = unsupported_white_matter(
            out, candidate_info["wm_context"]
        )
        extra = np.flatnonzero(withheld)
        full = np.union1d(idx, extra)
        positions = np.searchsorted(full, idx)
        # The new positions need no guessed score or replacement tissue. Zero
        # score placeholders explicitly have neural_evidence_available=False.
        sparse = {
            key: np.zeros(len(full), dtype=value.dtype)
            for key, value in sparse.items()
            if key != "flat_indices"
        } | {"flat_indices": full}
        original = dict(
            old_labels=t.ravel()[idx].astype(np.uint8),
            proposed_labels=final_label,
            alternative_named_labels=label,
            accepted=accepted,
            changed=changed_decision,
            quarantined=quarantined,
            decision=np.where(accepted, 1, np.where(quarantined, 2, 0)).astype(
                np.uint8
            ),
            reason=rr,
            mean_score=top,
            runner_up_score=second,
            agreeing_planes=votes.astype(np.uint8),
            neural_evidence_available=np.ones(len(idx), dtype=bool),
            component_id_26=np.zeros(len(idx), dtype=np.int32),
        )
        for key, value in original.items():
            sparse[key][positions] = value
        e = np.searchsorted(full, extra)
        sparse["old_labels"][e] = t.ravel()[extra]
        sparse["proposed_labels"][e] = 0
        sparse["changed"][e] = True
        sparse["quarantined"][e] = True
        sparse["accepted"][e] = False
        sparse["decision"][e] = 3
        sparse["reason"][e] = 4
        sparse["component_id_26"][e] = components.ravel()[extra]
        out.ravel()[extra] = 0
        changed.ravel()[extra] = 5
        audit.update(
            unsupported_WM_review=component_audit,
            component_based_WM_identity_withholding=True,
            unsupported_WM_withheld_voxels=len(extra),
            base_incompatible_withheld_voxels=int(quarantined.sum()),
            changed_voxels=int(sparse["changed"].sum()),
            quarantined_voxels=int(sparse["quarantined"].sum()),
            abstained_voxels=int((~sparse["changed"]).sum()),
            uncertain_voxels=int((~sparse["accepted"]).sum()),
        )
        audit["quarantine_rule"] += (
            "; plus separate 26-connected WM-family predictions wholly outside brain support and wholly inside unprotected superior head foreground"
        )
    else:
        audit.update(
            component_based_WM_identity_withholding=False,
            unsupported_WM_withheld_voxels=0,
            base_incompatible_withheld_voxels=int(quarantined.sum()),
        )
    audit["union_candidate_voxels"] = len(sparse["flat_indices"])
    return out, changed, audit, sparse
