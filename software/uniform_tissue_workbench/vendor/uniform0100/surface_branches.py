"""Conservative MRI/shape evidence for pruning weak external branches.

This development heuristic proposes edits; it does not establish anatomical
truth. A local contrast-to-spread score is not a calibrated probability.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import numpy as np
from scipy import ndimage as ndi


@dataclass(frozen=True)
class BranchCleanupParameters:
    bulk_radius_mm: float = 5.0
    protrusion_margin_mm: float = 1.0
    background_ring_mm: float = 3.0
    minimum_region_volume_mm3: float = 500.0
    maximum_region_volume_mm3: float = 12000.0
    maximum_supported_fraction: float = 0.15
    maximum_contrast_to_spread: float = 3.0
    minimum_fraction_above_background_p90: float = 0.90
    minimum_background_voxels: int = 32
    minimum_spread_fraction: float = 0.02
    cut_face_margin_mm: float = 10.0
    maximum_removed_fraction: float = 0.005
    root_refit_radius_mm: float = 20.0

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            try:
                valid = (not isinstance(value, (bool, np.bool_))
                         and math.isfinite(value) and value > 0)
            except (TypeError, ValueError, OverflowError):
                valid = False
            if not valid:
                raise ValueError(f'{name} must be finite and positive')
        if self.minimum_region_volume_mm3 >= self.maximum_region_volume_mm3:
            raise ValueError('Region volume limits are reversed')
        for name in ('maximum_supported_fraction', 'minimum_spread_fraction',
                     'minimum_fraction_above_background_p90',
                     'maximum_removed_fraction'):
            if getattr(self, name) >= 1:
                raise ValueError(f'{name} must be below one')
        if not isinstance(self.minimum_background_voxels, int):
            raise ValueError('minimum_background_voxels must be an integer')


def prune_weak_surface_branches(
    image: np.ndarray,
    mask: np.ndarray,
    spacing: tuple[float, float, float],
    signal_threshold: float,
    protected: np.ndarray | None = None,
    enabled: bool = True,
    parameters: BranchCleanupParameters | None = None,
    protected_cut_axes: tuple[int, ...] = (0, 1, 2),
) -> tuple[np.ndarray, dict]:
    """Propose bounded external-branch removals without case IDs or labels.

    Retain strongly supported regions, high-contrast faint sheets, protected fold regions,
    broad truncated cross-sections and all noncandidate foreground. Candidate
    components require BOTH a small supported-voxel fraction and weak contrast
    against a physical background ring. Budget/connectivity failures retain the
    input mask and produce explicit flags. No new foreground is introduced.
    A 10 mm acquisition margin (two default bulk radii) is protected, not only
    voxels touching the array face. This prevents near-cut neck tissue from
    being treated as a weak external branch. All acquired faces are protected
    by default. Exempt an axis only when
    verified physical orientation justifies it; broad cut caps stay protected.
    """
    # Imported at call time to avoid a module initialization cycle. These are
    # shared, tested geometry and connectivity helpers in the core package.
    from auto_uniform import (
        CONNECTIVITY, interior_distance_with_cut_caps, largest_component,
        physical_ball, preserve_supported_connections, validate_grid,
    )

    if not isinstance(enabled, bool):
        raise ValueError('enabled must be boolean')
    validate_grid(image, spacing)
    if not isinstance(mask, np.ndarray) or mask.shape != image.shape or mask.dtype != np.bool_:
        raise ValueError('Mask must be boolean on the MRI grid')
    try:
        threshold_valid = (not isinstance(signal_threshold, (bool, np.bool_))
                           and math.isfinite(signal_threshold))
    except (TypeError, ValueError, OverflowError):
        threshold_valid = False
    if not threshold_valid:
        raise ValueError('signal_threshold must be finite')
    if protected is not None and (not isinstance(protected, np.ndarray)
                                  or protected.shape != mask.shape or protected.dtype != np.bool_):
        raise ValueError('Protected regions must be boolean on the mask grid')
    if parameters is not None and not isinstance(parameters, BranchCleanupParameters):
        raise ValueError('parameters must be BranchCleanupParameters')
    if (not isinstance(protected_cut_axes, tuple)
            or any(type(axis) is not int or axis not in (0, 1, 2) for axis in protected_cut_axes)
            or len(set(protected_cut_axes)) != len(protected_cut_axes)):
        raise ValueError('protected_cut_axes must contain unique integer axes from 0, 1, 2')
    params = parameters or BranchCleanupParameters()
    info = {
        'enabled': enabled, 'parameters': asdict(params), 'removed_voxels': 0,
        'added_voxels': 0, 'regions': [], 'review_points_zyx': [], 'flags': [],
        'scope': 'Image/geometry development heuristic; anatomical review required',
        'contrast_score_is_calibrated_probability': False,
        'supported_voxels_removed': 0,
        'candidate_region_decisions': {},
        'protected_acquisition_axes_zyx': list(protected_cut_axes),
    }
    if not enabled or not mask.any():
        return mask, info
    protected = np.zeros_like(mask) if protected is None else protected
    steps = np.asarray(spacing, dtype=np.float64)
    voxel_volume = float(np.prod(steps))
    inside, caps = interior_distance_with_cut_caps(mask, spacing, params.bulk_radius_mm)
    info['protected_truncated_faces'] = caps
    core = inside >= params.bulk_radius_mm
    if not core.any():
        info['flags'].append('weak_branches_insufficient_bulk_skipped')
        return mask, info
    core, _ = largest_component(core)
    distance = ndi.distance_transform_edt(~core, sampling=steps)
    candidates = mask & (distance > params.bulk_radius_mm + params.protrusion_margin_mm + 1e-6)
    del distance, inside
    labels, count = ndi.label(candidates, structure=CONNECTIVITY)
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    boxes = ndi.find_objects(labels)
    ring_kernel = physical_ball(params.background_ring_mm, spacing)
    padding = np.ceil(params.background_ring_mm / steps).astype(int) + 1
    cap_mask = np.zeros_like(mask)
    for axis, names in enumerate((('z0', 'zmax'), ('y0', 'ymax'), ('x0', 'xmax'))):
        width = int(math.ceil(params.cut_face_margin_mm / steps[axis]))
        for index, name in enumerate(names):
            if name not in caps and axis not in protected_cut_axes:
                continue
            selection = [slice(None)] * 3
            selection[axis] = slice(0, width) if index == 0 else slice(mask.shape[axis] - width, None)
            cap_mask[tuple(selection)] = True
    cut = np.zeros_like(mask)
    selected_rows = []
    decisions = info['candidate_region_decisions']

    def decision(reason):
        decisions[reason] = decisions.get(reason, 0) + 1

    for label, box in enumerate(boxes, start=1):
        volume = sizes[label] * voxel_volume
        if box is None or not (params.minimum_region_volume_mm3 <= volume <= params.maximum_region_volume_mm3):
            decision('outside_volume_limits_retained')
            continue
        selected = labels[box] == label
        if np.any(selected & (protected[box] | cap_mask[box])):
            decision('protected_fold_or_truncated_face_retained')
            continue
        values = image[box][selected].astype(np.float64)
        supported_fraction = float(np.mean(values >= signal_threshold))
        if supported_fraction >= params.maximum_supported_fraction:
            decision('supported_region_retained')
            continue
        region = tuple(slice(max(0, p.start - int(padding[a])),
                             min(mask.shape[a], p.stop + int(padding[a])))
                       for a, p in enumerate(box))
        local_candidate = labels[region] == label
        background = ndi.binary_dilation(local_candidate, structure=ring_kernel) & ~mask[region]
        bg = image[region][background].astype(np.float64)
        if bg.size < params.minimum_background_voxels:
            decision('insufficient_background_retained')
            continue
        background_median = float(np.median(bg))
        if background_median >= signal_threshold:
            decision('ambiguous_background_polarity_retained')
            continue
        background_mad = float(1.4826 * np.median(np.abs(bg - background_median)))
        gap = float(signal_threshold) - background_median
        if not math.isfinite(gap) or not math.isfinite(background_mad):
            decision('unresolved_numeric_scale_retained')
            continue
        # A remote extreme voxel must not lower a local contrast score. This
        # floor depends on local foreground/background separation alone.
        floor = max(params.minimum_spread_fraction * gap, np.finfo(np.float64).tiny)
        spread = max(background_mad, floor)
        candidate_median = float(np.median(values))
        score = abs(candidate_median - background_median) / spread
        background_p90 = float(np.percentile(bg, 90))
        above_background_p90 = float(np.mean(values > background_p90))
        weak_contrast = score < params.maximum_contrast_to_spread
        background_overlap = above_background_p90 < params.minimum_fraction_above_background_p90
        if not weak_contrast and not background_overlap:
            decision('high_contrast_region_retained')
            continue
        decision('removal_proposed')
        cut[box] |= selected
        coords = np.argwhere(selected)
        center = coords.mean(axis=0)
        nearest = coords[np.argmin(np.sum(((coords - center) * steps) ** 2, axis=1))]
        point = nearest + np.array([p.start for p in box])
        row = {
            'bounds_zyx': [[p.start, p.stop - 1] for p in box],
            'candidate_voxels': int(sizes[label]),
            'candidate_volume_mm3': float(volume),
            'supported_fraction': supported_fraction,
            'candidate_signal_median': candidate_median,
            'background_signal_median': background_median,
            'background_MAD_scale': background_mad,
            'contrast_to_local_spread': float(score),
            'background_signal_p90': background_p90,
            'fraction_above_background_p90': above_background_p90,
            'selection_evidence': ('weak_local_contrast' if weak_contrast
                                   else 'local_background_distribution_overlap'),
            'review_point_zyx': point.tolist(),
        }
        selected_rows.append(row)
    from branch_roots import refit_branch_root
    owners = np.where(cut, labels, 0)
    info['initial_geometric_candidate_voxels'] = int(cut.sum())
    root_padding = np.ceil(params.root_refit_radius_mm / steps).astype(int) + 2
    for row in selected_rows:
        label = int(labels[tuple(row['review_point_zyx'])])
        original_box = tuple(slice(a, b + 1) for a, b in row['bounds_zyx'])
        region = tuple(slice(max(0, p.start - int(root_padding[a])),
                             min(mask.shape[a], p.stop + int(root_padding[a])))
                       for a, p in enumerate(original_box))
        seed = cut[region] & (labels[region] == label)
        fixed = (core[region] | protected[region] | cap_mask[region]) & mask[region]
        refined, root_info = refit_branch_root(image[region], mask[region], seed,
            fixed, spacing, signal_threshold, row['background_signal_median'],
            radius_mm=params.root_refit_radius_mm)
        added_cut = refined & ~cut[region]
        owner_view = owners[region]
        owner_view[added_cut & (owner_view == 0)] = label
        cut[region] |= refined
        row['geometric_candidate_bounds_zyx'] = row['bounds_zyx']
        row['bounds_zyx'] = [[p.start, p.stop - 1] for p in region]
        row['root_refit'] = root_info
        if root_info['status'] not in ('completed', 'no_unknowns'):
            info['flags'].append('branch_root_refit_skipped_review_required')
    info['root_refit_additional_candidate_voxels'] = int(cut.sum()) - info['initial_geometric_candidate_voxels']
    info['regions'] = selected_rows
    info['candidate_removed_voxels'] = int(cut.sum())
    if not cut.any():
        return mask, info
    fraction = float(cut.sum() / mask.sum())
    info['proposed_removed_fraction'] = fraction
    if fraction > params.maximum_removed_fraction:
        info['flags'].append('weak_branches_large_removal_skipped')
        return mask, info
    filled = ndi.binary_fill_holes(mask & ~cut) & mask
    proposed, _ = largest_component(filled)
    noncandidate = mask & ~cut
    if np.any(noncandidate & ~proposed):
        if any(row['selection_evidence'] == 'local_background_distribution_overlap'
               for row in selected_rows):
            from branch_roots import reconnect_retained_fragments
            proposed, repair = reconnect_retained_fragments(
                image, mask, filled, noncandidate | protected, spacing, signal_threshold,
                min(row['background_signal_median'] for row in selected_rows))
        else:
            proposed, repair = preserve_supported_connections(mask, filled, noncandidate | protected)
        info['connection_protection'] = repair
        if 'fallback' in repair.get('status', ''):
            info['flags'].append('weak_branch_connection_conservative_fallback_review_required')
    if (np.any(noncandidate & ~proposed) or np.any(protected & mask & ~proposed)
            or np.any(proposed & ~mask) or ndi.label(proposed, structure=CONNECTIVITY)[1] != 1
            or np.any(ndi.binary_fill_holes(proposed) & ~proposed)):
        info['flags'].append('weak_branches_topology_or_protection_skipped')
        return mask, info
    removed = mask & ~proposed
    info['removed_voxels'] = int(removed.sum())
    info['supported_voxels_removed'] = int(np.count_nonzero(removed & (image >= signal_threshold)))
    for row in selected_rows:
        box = tuple(slice(a, b + 1) for a, b in row['bounds_zyx'])
        selected = owners[box] == labels[tuple(row['review_point_zyx'])]
        actual = selected & removed[box]
        row['actual_removed_voxels'] = int(actual.sum())
        row['supported_voxels_removed'] = int(np.count_nonzero(actual & (image[box] >= signal_threshold)))
    if removed.any():
        for row in sorted(selected_rows, key=lambda row: row['candidate_voxels'], reverse=True):
            point = row['review_point_zyx']
            if removed[tuple(point)] and all(
                np.linalg.norm((np.asarray(point) - old) * steps) >= 5
                for old in info['review_points_zyx']
            ):
                info['review_points_zyx'].append(point)
        info['flags'].append('weak_surface_branches_pruned_review_required')
        if info['supported_voxels_removed']:
            info['flags'].append('weak_branch_removals_include_supported_signal_review_required')
    return proposed, info
