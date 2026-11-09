"""Bounded raw-MRI classification at accepted external-branch attachments.

The head interior is fixed foreground. This operates on the solid label volume,
without filtering MRI values, smoothing a mask/mesh, or adding foreground.
"""
from __future__ import annotations
import math
from numbers import Real
import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_flow, breadth_first_order


def reconnect_retained_fragments(image, allowed, proposed, protected, spacing,
                                 signal_threshold, background_median,
                                 maximum_editable_voxels=150000):
    """Restore the union of minimum-cost connections within original foreground.

    Positive quantized raw-MRI and physical-step costs avoid arbitrary path
    ties. This does not filter MRI or smooth masks. Bounded failures retain the
    conservative whole-cut restoration behavior.
    """
    from scipy.sparse.csgraph import dijkstra
    from auto_uniform import CONNECTIVITY, preserve_supported_connections, validate_grid
    try:
        steps = np.asarray(spacing, dtype=np.float64)
        invalid_steps = (steps.shape != (3,) or not np.isfinite(steps).all()
                         or np.any(steps <= 0)
                         or any(isinstance(x, (bool, np.bool_))
                                for x in np.asarray(spacing, dtype=object).flat))
    except (TypeError, ValueError):
        invalid_steps = True
    if invalid_steps:
        raise ValueError('Three positive finite numeric spacing values required')
    validate_grid(image, tuple(steps))
    for name, a in [('allowed', allowed), ('proposed', proposed), ('protected', protected)]:
        if not isinstance(a, np.ndarray) or a.dtype != np.bool_ or a.shape != image.shape:
            raise ValueError(name + ' must be boolean on the MRI grid')
    if np.any(proposed & ~allowed) or np.any(protected & ~allowed):
        raise ValueError('Proposed and protected labels must be subsets of allowed foreground')
    if type(maximum_editable_voxels) is not int or maximum_editable_voxels < 1:
        raise ValueError('maximum_editable_voxels must be a positive integer')
    for value in (signal_threshold, background_median):
        if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
                or not math.isfinite(value)):
            raise ValueError('Finite numeric signal and background values are required')
    if signal_threshold <= background_median:
        raise ValueError('Signal threshold must exceed background median')
    info = {'method': 'original_foreground_raw_MRI_shortest_path_union',
            'restored_voxels': 0, 'original_foreground_only': True,
            'MRI_filtering': False, 'mask_smoothing': False,
            'maximum_editable_voxels': maximum_editable_voxels}

    def fallback(reason):
        repaired, audit = preserve_supported_connections(allowed, proposed, protected)
        info.update(status=reason, fallback=audit,
                    restored_voxels=int(np.count_nonzero(repaired & ~proposed)))
        return repaired, info

    result = proposed | protected
    labels, count = ndi.label(result, structure=CONNECTIVITY)
    if not count:
        return fallback('empty_proposal_conservative_fallback')
    sizes = np.bincount(labels.ravel()); sizes[0] = 0
    main_id = int(np.argmax(sizes)); main = labels == main_id
    needed_ids = np.unique(labels[protected & ~main]); needed_ids = needed_ids[needed_ids != 0]
    info['retained_fragments'] = int(len(needed_ids))
    if not len(needed_ids):
        info.update(status='already_connected', restored_voxels=int(np.count_nonzero(main & ~proposed)))
        return main, info
    editable = allowed & ~main; n = int(editable.sum()); info['editable_voxels'] = n
    if n > maximum_editable_voxels:
        return fallback('resource_limit_conservative_fallback')
    box = ndi.find_objects(editable.astype(np.uint8))[0]
    roi = tuple(slice(max(0, p.start - 1), min(allowed.shape[a], p.stop + 1)) for a, p in enumerate(box))
    local = editable[roi]; ids = np.full(local.shape, -1, dtype=np.int32)
    ids[local] = np.arange(n, dtype=np.int32)
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        normalized = (image[roi][local].astype(np.float64) - background_median) / (signal_threshold - background_median)
    if not np.isfinite(normalized).all():
        return fallback('numeric_scale_conservative_fallback')
    penalties = np.maximum(1, np.rint(np.clip(1 - normalized, .05, 4) * 256)).astype(np.int64)
    with np.errstate(over='ignore', invalid='ignore'):
        scaled_steps = steps * 128
    if (not np.isfinite(scaled_steps).all()
            or np.max(scaled_steps) >= (2**51) / (2048 * (n + 1))):
        return fallback('physical_cost_range_conservative_fallback')
    step_costs = np.maximum(1, np.rint(scaled_steps)).astype(np.int64)
    rows, cols, weights = [], [], []; terminal = np.full(n, np.inf, dtype=np.float64)
    local_main = main[roi]
    for axis in range(3):
        lo, hi = [slice(None)] * 3, [slice(None)] * 3
        lo[axis], hi[axis] = slice(None, -1), slice(1, None); lo, hi = tuple(lo), tuple(hi)
        left, right = ids[lo], ids[hi]; both = (left >= 0) & (right >= 0)
        u, v = left[both], right[both]; w = step_costs[axis] * (penalties[u] + penalties[v])
        rows.extend([u, v]); cols.extend([v, u]); weights.extend([w, w])
        for selected, node in [((left >= 0) & local_main[hi], left), ((right >= 0) & local_main[lo], right)]:
            nodes = node[selected]; np.minimum.at(terminal, nodes, step_costs[axis] * penalties[nodes])
    targets = np.flatnonzero(np.isfinite(terminal)).astype(np.int32)
    if not len(targets):
        return fallback('no_original_connection_conservative_fallback')
    source = n
    rows.extend([np.full(len(targets), source, np.int32), targets])
    cols.extend([targets, np.full(len(targets), source, np.int32)])
    weights.extend([terminal[targets], terminal[targets]])
    graph = coo_matrix((np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))), shape=(n + 1, n + 1)).tocsr()
    if graph.data.max() * (n + 1) >= 2**52:
        return fallback('cost_range_conservative_fallback')
    from_main = dijkstra(graph, directed=True, indices=source); restore = np.zeros(n, dtype=bool)
    local_labels = labels[roi]
    for fragment_id in needed_ids:
        seeds = ids[local_labels == fragment_id]; seeds = seeds[seeds >= 0]
        shortest = float(from_main[seeds].min())
        if not math.isfinite(shortest):
            return fallback('unreachable_fragment_conservative_fallback')
        from_fragment = dijkstra(graph, directed=True, indices=seeds, min_only=True)
        restore |= (from_main[:n] + from_fragment[:n]) == shortest
    local_result = result[roi].copy(); local_result[local] |= restore; result[roi] = local_result
    result = ndi.binary_fill_holes(result) & allowed
    _, out_count = ndi.label(result, structure=CONNECTIVITY)
    if out_count != 1 or np.any(protected & ~result) or np.any(result & ~allowed):
        return fallback('topology_conservative_fallback')
    info.update(status='completed', restored_voxels=int(np.count_nonzero(result & ~proposed)), foreground_grown_beyond_original_voxels=0)
    return result, info


def refit_branch_root(image, mask, branch_cut, fixed_foreground, spacing,
                     signal_threshold, background_median, radius_mm=20.0,
                     data_weight=2.0, boundary_weight=0.6,
                     maximum_unknown_voxels=150000):
    """Classify an attachment neighborhood; return removed labels and audit.

    Branch seeds and exterior are background. Solid bulk, protection margins
    and all nonlocal foreground are fixed. Costs use raw intensity differences
    and physical voxel/face measures, quantized before addition for reproducible
    axis permutations. Costs are development heuristics, not probabilities.
    """
    if (not isinstance(image, np.ndarray) or image.ndim != 3
            or not np.issubdtype(image.dtype, np.number)
            or not np.isrealobj(image) or not np.isfinite(image).all()):
        raise ValueError('Finite real 3D MRI required')
    for name, a in [('mask', mask), ('branch_cut', branch_cut),
                    ('fixed_foreground', fixed_foreground)]:
        if not isinstance(a, np.ndarray) or a.dtype != np.bool_ or a.shape != image.shape:
            raise ValueError(name + ' must be boolean on the MRI grid')
    steps = np.asarray(spacing, dtype=np.float64)
    if (steps.shape != (3,) or not np.isfinite(steps).all() or np.any(steps <= 0)
            or any(isinstance(x, (bool, np.bool_)) for x in np.asarray(spacing, dtype=object).flat)):
        raise ValueError('Three positive finite spacing values required')
    for name, value in [('radius_mm', radius_mm), ('data_weight', data_weight),
                        ('boundary_weight', boundary_weight)]:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not math.isfinite(value) or value <= 0:
            raise ValueError(name + ' must be finite and positive')
    if type(maximum_unknown_voxels) is not int or maximum_unknown_voxels <= 0:
        raise ValueError('maximum_unknown_voxels must be a positive integer')
    if (not isinstance(signal_threshold, Real) or not isinstance(background_median, Real)
            or isinstance(signal_threshold, (bool, np.bool_))
            or isinstance(background_median, (bool, np.bool_))
            or not math.isfinite(signal_threshold) or not math.isfinite(background_median)
            or signal_threshold <= background_median):
        raise ValueError('Foreground threshold must exceed finite background median')
    if np.any(branch_cut & ~mask) or np.any(fixed_foreground & ~mask) or np.any(branch_cut & fixed_foreground):
        raise ValueError('Branch and fixed foreground must be disjoint subsets of mask')
    info = {'method': 'local_raw_MRI_binary_min_cut', 'radius_mm': float(radius_mm),
            'data_weight': float(data_weight), 'boundary_weight': float(boundary_weight),
            'MRI_filtering': False, 'mask_smoothing': False,
            'seed_cut_voxels': int(branch_cut.sum()), 'additional_removed_voxels': 0,
            'unknown_voxels': 0, 'interpretation': 'Development costs, not probabilities'}
    if not branch_cut.any():
        info['status'] = 'no_branch_seeds'
        return branch_cut.copy(), info
    distance = ndi.distance_transform_edt(~branch_cut, sampling=steps)
    editable = mask & (distance <= radius_mm + 1e-6) & ~fixed_foreground
    unknown = editable & ~branch_cut
    fixed_fg, fixed_bg = mask & ~editable, ~mask | branch_cut
    count = int(unknown.sum())
    info['unknown_voxels'] = count
    if count == 0 or count > maximum_unknown_voxels:
        info['status'] = 'no_unknowns' if count == 0 else 'resource_limit_branch_only'
        return branch_cut.copy(), info
    ids = np.full(mask.shape, -1, dtype=np.int32)
    ids[unknown] = np.arange(count, dtype=np.int32)
    separation = float(signal_threshold - background_median)
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        normalized = (image.astype(np.float64) - background_median) / separation
    if not np.isfinite(normalized).all():
        info['status'] = 'numeric_scale_unresolved_branch_only'
        return branch_cut.copy(), info
    volume, scale = float(np.prod(steps)), 128.0
    foreground_cost = np.rint(np.clip(1 - normalized[unknown], 0, 3) * data_weight * volume * scale).astype(np.int64)
    background_cost = np.rint(np.clip(normalized[unknown] - 1, 0, 3) * data_weight * volume * scale).astype(np.int64)
    rows, cols, capacities = [], [], []
    for axis in range(3):
        low, high = [slice(None)] * 3, [slice(None)] * 3
        low[axis], high[axis] = slice(None, -1), slice(1, None)
        low, high = tuple(low), tuple(high)
        left, right = ids[low], ids[high]
        weight = boundary_weight * (volume / steps[axis]) / (1 + np.abs(normalized[low] - normalized[high]))
        integer_weight = np.maximum(1, np.rint(weight * scale)).astype(np.int64)
        both = (left >= 0) & (right >= 0)
        u, v, w = left[both], right[both], integer_weight[both]
        rows.extend([u, v]); cols.extend([v, u]); capacities.extend([w, w])
        left_only, right_only = (left >= 0) & (right < 0), (right >= 0) & (left < 0)
        for selected, node, neighbor_fg, neighbor_bg in [
                (left_only, left, fixed_fg[high], fixed_bg[high]),
                (right_only, right, fixed_fg[low], fixed_bg[low])]:
            f, b = selected & neighbor_fg, selected & neighbor_bg
            np.add.at(background_cost, node[f], integer_weight[f])
            np.add.at(foreground_cost, node[b], integer_weight[b])
    source, sink = count, count + 1
    index = np.arange(count, dtype=np.int32)
    rows.extend([np.full(count, source, dtype=np.int32), index])
    cols.extend([index, np.full(count, sink, dtype=np.int32)])
    capacities.extend([background_cost, foreground_cost])
    graph = coo_matrix((np.concatenate(capacities), (np.concatenate(rows), np.concatenate(cols))),
                       shape=(count + 2, count + 2)).tocsr()
    graph.eliminate_zeros()
    if graph.data.size and graph.data.max() >= np.iinfo(np.int32).max:
        raise ValueError('Graph capacity exceeds supported range')
    flow = maximum_flow(graph, source, sink, method='dinic')
    residual = (graph - flow.flow).tocsr()
    residual.data[residual.data <= 0] = 0
    residual.eliminate_zeros()
    reachable = breadth_first_order(residual, source, directed=True, return_predecessors=False)
    foreground = np.zeros(count + 2, dtype=bool); foreground[reachable] = True
    extra = np.zeros_like(mask); extra[unknown] = ~foreground[:count]
    result = ndi.binary_propagation(branch_cut, mask=branch_cut | extra,
                                    structure=ndi.generate_binary_structure(3, 1))
    if np.any(result & fixed_foreground) or np.any(result & ~mask):
        raise RuntimeError('Fixed solid foreground changed')
    info.update(status='completed', additional_removed_voxels=int((result & ~branch_cut).sum()),
                flow_value=int(flow.flow_value), capacity_scale=scale, foreground_grown_voxels=0)
    return np.asarray(result, bool), info
