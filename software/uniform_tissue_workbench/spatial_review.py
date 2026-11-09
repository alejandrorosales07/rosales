"""Spatial review priorities and data-bound human notes; never edits tissue."""

from dataclasses import dataclass, asdict
import numpy as np
from scipy import ndimage as ndi
from .anatomy import NAMED_IDS
from .all_labels import WITHHELD_CODES, REVIEW_BITS

FORMAT = "native-spatial-review-v1"
STATUSES = ("unreviewed", "looks_consistent", "needs_correction", "uncertain")


@dataclass(frozen=True)
class QueuePolicy:
    core_signal_bits: int = 8 | 4096 | 8192
    other_anatomical_signal_bits: int = 4 | 16 | 1024
    connectivity: int = 26

    def validate(self):
        if (
            self.connectivity != 26
            or self.core_signal_bits != (8 | 4096 | 8192)
            or self.other_anatomical_signal_bits != (4 | 16 | 1024)
        ):
            raise ValueError("Fixed review-priority policy required")


def build(labels, original, flags, changes, affine, *, lesion=None, policy=None):
    # NIfTI arrays are often Fortran-contiguous. Flattening them repeatedly
    # inside a component loop would copy the whole MRI for every small region.
    p = policy or QueuePolicy()
    p.validate()
    t = np.ascontiguousarray(labels)
    raw = np.ascontiguousarray(original)
    f = np.ascontiguousarray(flags)
    c = np.ascontiguousarray(changes)
    a = np.asarray(affine, dtype=float)
    if (
        t.ndim != 3
        or min(t.shape) < 3
        or any(v.shape != t.shape for v in [raw, f, c])
        or not np.isin(t, [0, *NAMED_IDS]).all()
        or not np.isin(raw, [0, *NAMED_IDS]).all()
    ):
        raise ValueError("Known aligned native tissue arrays required")
    if (
        not np.issubdtype(f.dtype, np.integer)
        or np.any(f < 0)
        or np.any(f > 16383)
        or not np.isin(c, range(10)).all()
    ):
        raise ValueError("Known review bits/change codes required")
    if (
        a.shape != (4, 4)
        or not np.isfinite(a).all()
        or not np.array_equal(a[3], [0, 0, 0, 1])
        or not np.isfinite(np.linalg.det(a[:3, :3]))
        or abs(np.linalg.det(a[:3, :3])) < 1e-12
    ):
        raise ValueError("Finite nonsingular native affine required")
    w = (
        np.zeros(t.shape, dtype=bool)
        if lesion is None
        else np.ascontiguousarray(lesion)
    )
    if w.shape != t.shape or not np.isin(w, [0, 1]).all():
        raise ValueError("Aligned binary protected-lesion mask required")
    tier = np.zeros(t.shape, dtype=np.uint8)
    tier[(f & p.other_anatomical_signal_bits) > 0] = 3
    tier[np.isin(c, WITHHELD_CODES)] = 2
    tier[(f & p.core_signal_bits) > 0] = 1
    eligible = np.flatnonzero(tier)
    identity = np.where(t > 0, t, raw).ravel()[eligible]
    keys = identity.astype(np.uint16) * 4 + tier.ravel()[eligible]
    regions = np.zeros(t.shape, dtype=np.uint32)
    items = []
    offset = 0
    ml = abs(float(np.linalg.det(a[:3, :3]))) / 1000
    for key in np.unique(keys):
        flat = eligible[keys == key]
        coords = np.column_stack(np.unravel_index(flat, t.shape))
        lo = coords.min(0)
        hi = coords.max(0) + 1
        local = coords - lo
        mask = np.zeros(tuple(hi - lo), dtype=bool)
        mask[tuple(local.T)] = True
        cc, n = ndi.label(mask, structure=np.ones((3, 3, 3), dtype=bool))
        regions.ravel()[flat] = cc[tuple(local.T)].astype(np.uint32) + offset
        for k, box in enumerate(ndi.find_objects(cc), 1):
            positions = (
                np.column_stack(np.nonzero(cc[box] == k))
                + np.array([v.start for v in box])
                + lo
            )
            linear = np.ravel_multi_index(positions.T, t.shape)
            center = positions.mean(0)
            rep = positions[
                np.argmin(np.sum(((positions - center) @ a[:3, :3].T) ** 2, axis=1))
            ]
            signal = f.ravel()[linear]
            distribution = lambda values: [
                dict(id=int(k), voxels=int(n))
                for k, n in zip(*np.unique(values, return_counts=True))
            ]
            items.append(
                dict(
                    region_id=offset + k,
                    review_identity_id=int(key // 4),
                    priority_tier=int(key % 4),
                    voxels=len(linear),
                    volume_ml=float(len(linear) * ml),
                    bounds_ijk=[
                        [int(v.start + lo[i]), int(v.stop + lo[i])]
                        for i, v in enumerate(box)
                    ],
                    representative_ijk=rep.tolist(),
                    representative_RAS_mm=(a @ np.r_[rep, 1])[:3].tolist(),
                    centroid_RAS_mm=(a @ np.r_[center, 1])[:3].tolist(),
                    source_identities=distribution(raw.ravel()[linear]),
                    revised_identities=distribution(t.ravel()[linear]),
                    review_signal_counts={
                        str(bit): int(np.count_nonzero(signal & bit))
                        for bit in REVIEW_BITS
                    },
                    newly_withheld_voxels=int(
                        np.count_nonzero(np.isin(c.ravel()[linear], WITHHELD_CODES))
                    ),
                    protected_lesion_voxels=int(np.count_nonzero(w.ravel()[linear])),
                    human_review_status="unreviewed",
                )
            )
        offset += n
    items.sort(
        key=lambda row: (
            row["priority_tier"],
            -row["voxels"],
            row["review_identity_id"],
            row["region_id"],
        )
    )
    for k, row in enumerate(items, 1):
        row["review_order"] = k
    if not np.array_equal(regions > 0, tier > 0) or sum(
        v["voxels"] for v in items
    ) != len(eligible):
        raise RuntimeError("Review coverage failed")
    report = dict(
        format=FORMAT,
        policy=asdict(p),
        shape=list(t.shape),
        affine=a.tolist(),
        priority_voxels=len(eligible),
        review_regions=len(items),
        priority_voxels_covered_once=True,
        all_label_voxels_preserved=True,
        regions_are_review_groups_not_anatomical_truth=True,
        grouping_changes_labels=False,
        ranking_by_tier_then_volume_is_not_component_deletion=True,
        raw_disagreement_intensity_and_small_component_flags_remain_in_full_volume=True,
        tiers={
            "1": "Retained core/envelope/ventricle conflict",
            "2": "Newly withheld identity",
            "3": "Exterior/compartment conflict or strong neural alternative",
        },
        statuses=list(STATUSES),
        items=items,
    )
    return report, regions


def validate_ledger(ledger, queue_sha256, tissues_sha256, region_ids):
    if (
        not isinstance(ledger, dict)
        or ledger.get("format") != "native-review-ledger-v1"
    ):
        raise ValueError("Unknown review-ledger format")
    if (
        ledger.get("queue_sha256") != queue_sha256
        or ledger.get("tissues_sha256") != tissues_sha256
    ):
        raise ValueError("Notes belong to different or revised data")
    rows = ledger.get("reviews")
    allowed = set(int(v) for v in region_ids)
    if not isinstance(rows, list):
        raise ValueError("Review records required")
    seen = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Review object required")
        k = row.get("region_id")
        if type(k) is not int or k not in allowed or k in seen:
            raise ValueError("Unknown or duplicate reviewed region")
        if (
            row.get("status") not in STATUSES
            or not isinstance(row.get("note", ""), str)
            or len(row.get("note", "")) > 5000
        ):
            raise ValueError("Known status and bounded text note required")
        seen.add(k)
    return dict(
        valid=True,
        reviewed_records=len(rows),
        human_notes_are_not_expert_reference_labels=True,
        labels_modified=False,
        anatomical_accuracy_certified=False,
    )
