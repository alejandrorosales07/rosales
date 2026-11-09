"""Analytical layered-conductor benchmark; no biological segmentation is implied."""

from pathlib import Path
import numpy as np
from .core import json_write
from .fem_mesh import orient_tets
from .fem_solver import solve


def slab(divisions=2, material_count=15):
    if type(divisions) is not int or divisions < 1:
        raise ValueError("Positive integer subdivisions required")
    shape = (material_count * divisions + 1, divisions + 1, divisions + 1)
    axes = [
        np.linspace(0, material_count * 0.003, shape[0]),
        np.linspace(0, 0.02, shape[1]),
        np.linspace(0, 0.02, shape[2]),
    ]
    nodes = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    grid = np.arange(len(nodes)).reshape(shape)
    patterns = [
        [0, 1, 3, 7],
        [0, 3, 2, 7],
        [0, 2, 6, 7],
        [0, 6, 4, 7],
        [0, 4, 5, 7],
        [0, 5, 1, 7],
    ]
    tetrahedra, tags = [], []
    for i in range(shape[0] - 1):
        for j in range(divisions):
            for k in range(divisions):
                corners = grid[i : i + 2, j : j + 2, k : k + 2].ravel(order="F")
                tetrahedra.extend(corners[patterns])
                tags.extend([i // divisions + 1] * 6)
    tets = orient_tets(nodes, np.asarray(tetrahedra, np.int32))
    return nodes, tets, np.asarray(tags, np.int32)


def run(executable, output, *, divisions=2, current_mA=1.0):
    output = Path(output)
    nodes, tets, tags = slab(divisions)
    materials = [
        dict(
            physical_tag=i,
            name="Mathematical_layer_" + str(i),
            conductivity_S_per_m=0.05 + 0.02 * i,
            basis="mathematical_fixture",
        )
        for i in range(1, 16)
    ]
    electrodes = [
        dict(
            name="Input",
            physical_tag=1,
            current_mA=current_mA,
            boundary_plane=dict(normal=[1, 0, 0], offset_m=0),
        ),
        dict(
            name="Return",
            physical_tag=15,
            current_mA=-current_mA,
            boundary_plane=dict(normal=[1, 0, 0], offset_m=0.045),
        ),
    ]
    potential, e, j, checks = solve(
        nodes, tets, tags, materials, electrodes, executable, output
    )
    sigmas = np.array([r["conductivity_S_per_m"] for r in materials])
    current_density = current_mA / 1000 / (0.02 * 0.02)
    slopes = -current_density / sigmas
    interfaces = np.r_[0, np.cumsum(0.003 * slopes)]
    layer = np.minimum(np.floor((nodes[:, 0] + 1e-12) / 0.003).astype(int), 14)
    exact = interfaces[layer] + slopes[layer] * (nodes[:, 0] - layer * 0.003)
    expected_e = current_density / sigmas[tags - 1]
    voltage_error = float(
        np.max(abs(potential - exact)) / max(abs(interfaces[-1]), 1e-30)
    )
    field_error = float(
        np.max(abs(e[:, 0] - expected_e)) / max(np.max(abs(expected_e)), 1e-30)
    )
    transverse = float(np.max(abs(e[:, 1:])) / max(np.max(abs(expected_e)), 1e-30))
    passed = max(voltage_error, field_error, transverse) < 1e-8
    report = dict(
        passed=passed,
        material_count=15,
        fixture_not_human=True,
        actual_GetDP_executed=True,
        subdivisions=divisions,
        current_mA=current_mA,
        exact_voltage_drop_V=float(interfaces[-1]),
        relative_voltage_error=voltage_error,
        relative_E_error=field_error,
        relative_transverse_E=transverse,
        numerical_checks=checks,
    )
    json_write(output / "analytical_comparison.json", report)
    if not passed:
        raise RuntimeError("15-material analytical benchmark failed")
    return report
