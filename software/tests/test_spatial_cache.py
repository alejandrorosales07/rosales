import csv
import numpy as np
import pytest
from scipy import ndimage as ndi
from uniform_tissue_workbench.spatial_cache import (
    geometry_cache,
    cached_array,
    distance_threshold,
    scoped_geometry,
)
from uniform_tissue_workbench.all_labels import core_targets
from uniform_tissue_workbench.anatomy import atlas_targets, NAMED_IDS
from uniform_tissue_workbench.anatomy_workflow import slice_inventory


@pytest.mark.parametrize("comparison", ["gt", "lt"])
@pytest.mark.parametrize("spacing", [(1, 1, 1), (0.7, 1.2, 2.5)])
def test_threshold_exact_and_private(comparison, spacing):
    mask = np.zeros((17, 18, 19), bool)
    mask[2:14, 3:15, 4:16] = True
    distance = ndi.distance_transform_edt(mask, sampling=spacing)
    expected = distance > 2 if comparison == "gt" else distance < 2
    stats = {}
    with geometry_cache(statistics=stats):
        first = distance_threshold(mask, spacing, 2, comparison)
        assert np.array_equal(first, expected)
        first[:] = ~first
        assert np.array_equal(
            distance_threshold(np.asfortranarray(mask), spacing, 2, comparison),
            expected,
        )
    assert stats["hits"] == 1 and stats["misses"] == 1


def test_input_mutation_parameters_and_lifetime():
    a = np.arange(12, dtype=np.uint8)
    calls = []

    def get(parameter=1):
        return cached_array("test", [a], parameter, lambda: calls.append(1) or a.copy())

    with geometry_cache():
        get()
        get()
        a[0] = 99
        get()
        get(2)
    get()
    assert len(calls) == 4


def test_nested_disable_and_exception_cleanup():
    calls = []

    @scoped_geometry
    def get():
        return cached_array(
            "x", [np.arange(4)], {}, lambda: calls.append(1) or np.arange(4)
        )

    with geometry_cache():
        get()
        get()
        with geometry_cache(enabled=False):
            get()
            get()
        get()
    assert len(calls) == 3
    with pytest.raises(RuntimeError):
        with geometry_cache():
            get()
            raise RuntimeError("stop")
    get()
    assert len(calls) == 5


def test_bounded_cache_and_oversized_values():
    stats = {}
    with geometry_cache(budget_bytes=16, statistics=stats):
        for k in [1, 2, 3, 1]:
            cached_array("a", [], k, lambda: np.ones(12, np.uint8))
        cached_array("large", [], 0, lambda: np.ones(100, np.uint8))
    assert stats == dict(hits=0, misses=5, evictions=3, peak_bytes=12)


@pytest.mark.parametrize("spacing", [(1, 1, 1), (0.5, 1.5, 2)])
def test_cores_match_original_independent_distance_union(spacing):
    regions = np.zeros((28, 29, 30), np.int16)
    for k, label in enumerate([2, 7, 8, 10, 4]):
        regions[k * 5 : k * 5 + 5, 3:25, 2:28] = label
    targets = atlas_targets(regions)
    expected = np.zeros(regions.shape, np.uint8)
    for label in [6, 7, 8, 9, 10]:
        m = targets == label
        if m.any():
            expected[ndi.distance_transform_edt(m, sampling=spacing) > 2] = label
    with geometry_cache():
        assert np.array_equal(core_targets(regions, spacing), expected)
        assert np.array_equal(core_targets(regions, spacing), expected)


@pytest.mark.parametrize("order", ["C", "F", "strided"])
def test_slice_csv_byte_identical_to_legacy(tmp_path, order):
    rng = np.random.default_rng(29)
    old = rng.choice(np.r_[0, NAMED_IDS], size=(9, 10, 11)).astype(np.uint8)
    new = old.copy()
    new[::2, ::3, ::2] = 0
    flags = rng.integers(0, 4, size=old.shape, dtype=np.uint8)
    changed = old != new
    arrays = [old, new, flags, changed]
    if order == "F":
        arrays = [np.asfortranarray(a) for a in arrays]
    if order == "strided":
        arrays = [a[::-1, ::2, :] for a in arrays]
    old, new, flags, changed = arrays
    affine = np.diag([-1.2, 2.0, 1.5, 1.0])
    affine[:3, 3] = [4, 8, -12]
    actual = tmp_path / "actual.csv"
    expected = tmp_path / "expected.csv"
    slice_inventory(old, new, flags, changed, affine, actual)
    fields = [
        "axis",
        "slice",
        "plane_origin_RAS_S_mm",
        "changed_voxels",
        "flagged_voxels",
    ] + [f"{side}_label_{int(k)}" for side in ["old", "new"] for k in [0, *NAMED_IDS]]
    with expected.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for axis in range(3):
            for index in range(old.shape[axis]):
                a = old.take(index, axis)
                b = new.take(index, axis)
                ijk = np.zeros(3)
                ijk[axis] = index
                row = dict(
                    axis=axis,
                    slice=index,
                    plane_origin_RAS_S_mm=float((affine @ np.r_[ijk, 1])[2]),
                    changed_voxels=int(np.count_nonzero(changed.take(index, axis))),
                    flagged_voxels=int(np.count_nonzero(flags.take(index, axis))),
                )
                for side, values in [("old", a), ("new", b)]:
                    counts = np.bincount(
                        values.ravel().astype(np.intp, copy=False), minlength=16
                    )
                    row.update(
                        {
                            f"{side}_label_{int(k)}": int(counts[k])
                            for k in [0, *NAMED_IDS]
                        }
                    )
                writer.writerow(row)
    assert actual.read_bytes() == expected.read_bytes()
