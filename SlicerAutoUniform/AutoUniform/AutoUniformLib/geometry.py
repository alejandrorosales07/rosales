"""Preserve a native reader's lossless index reordering when selecting a frame."""

import itertools
import numpy as np


def _affine(value):
    a = np.asarray(value, dtype=float)
    if (
        a.shape != (4, 4)
        or not np.isfinite(a).all()
        or not np.allclose(a[3], [0, 0, 0, 1], atol=1e-12, rtol=0)
        or abs(np.linalg.det(a[:3, :3])) < 1e-12
    ):
        raise ValueError("Finite nonsingular4x4 spatial affine required")
    return a


def _shape(value):
    a = tuple(value)
    if len(a) != 3 or any(
        isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n < 1
        for n in a
    ):
        raise ValueError("Three positive integer image dimensions required")
    return a


def choose_scene_affine(
    active_file_affine,
    source_forms,
    source_shape,
    reader_affine,
    reader_shape,
    tolerance_mm=0.01,
):
    """Return a selected file frame composed with the reader's index mapping.

    Only signed axis permutations with exact full-grid extents are accepted.
    No image sampling occurs. The closest declared coded form must explain
    the reader geometry before another declared frame can be selected.
    """
    active = _affine(active_file_affine)
    reader = _affine(reader_affine)
    source_shape = _shape(source_shape)
    reader_shape = _shape(reader_shape)
    if (
        isinstance(tolerance_mm, (bool, np.bool_))
        or not isinstance(tolerance_mm, (int, float, np.integer, np.floating))
        or not np.isfinite(tolerance_mm)
        or tolerance_mm <= 0
    ):
        raise ValueError("Positive finite geometry tolerance required")
    points = np.array(
        list(itertools.product(*[(0, n - 1) for n in reader_shape])), dtype=float
    )
    points = np.column_stack([points, np.ones(len(points))])
    candidates = []
    for name, form in source_forms.items():
        if form is None:
            continue
        source = _affine(form)
        approx = np.linalg.solve(source, reader)
        mapping = np.rint(approx).astype(np.int64)
        if not np.array_equal(mapping[3], [0, 0, 0, 1]):
            continue
        rotation = mapping[:3, :3]
        if not np.array_equal(np.abs(rotation).sum(0), [1, 1, 1]) or not np.array_equal(
            np.abs(rotation).sum(1), [1, 1, 1]
        ):
            continue
        valid = True
        for scene_axis in range(3):
            source_axis = int(np.abs(rotation[:, scene_axis]).argmax())
            sign = int(rotation[source_axis, scene_axis])
            expected_offset = 0 if sign == 1 else source_shape[source_axis] - 1
            valid &= (
                reader_shape[scene_axis] == source_shape[source_axis]
                and mapping[source_axis, 3] == expected_offset
            )
        if not valid:
            continue
        error = float(
            np.linalg.norm(
                ((source @ mapping - reader) @ points.T).T[:, :3], axis=1
            ).max()
        )
        if error <= tolerance_mm:
            candidates.append((error, str(name), mapping))
    if not candidates:
        raise ValueError(
            "Reader geometry is not an explained lossless reordering of a declared source frame"
        )
    error, name, mapping = min(candidates, key=lambda v: (v[0], v[1]))
    target = active @ mapping
    if np.linalg.det(target[:3, :3]) <= 0:
        raise ValueError(
            "Selected frame would create a left-handed scene grid; explicit image reorientation is required"
        )
    return target, dict(
        matched_reader_form=name,
        maximum_reader_form_corner_error_mm=error,
        scene_IJK_to_source_IJK=mapping.tolist(),
        MRI_resampled=False,
        voxel_values_changed=False,
    )
