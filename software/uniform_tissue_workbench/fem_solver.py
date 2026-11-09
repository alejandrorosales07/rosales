"""SI current-driven GetDP solve, independently checked with P1 FEM assembly."""

from pathlib import Path
import os, subprocess
import numpy as np
from scipy import sparse
from .core import json_write
from .fem_mesh import tetra_geometry, components, write_gmsh, boundary_faces


def prepare_boundaries(nodes, tets, tags, electrodes):
    faces, owners = boundary_faces(tets)
    surfaces = {}
    rows = []
    labels, anchors = components(nodes, tets)
    balance = np.zeros(len(anchors))
    force = np.zeros(len(nodes))
    for i, r in enumerate(electrodes):
        selected = faces[tags[owners] == r["physical_tag"]]
        if r.get("boundary_plane"):
            plane = r["boundary_plane"]
            normal = np.asarray(plane["normal"], float)
            offset = float(plane["offset_m"])
            tol = float(plane.get("tolerance_m", 1e-10))
            if (
                normal.shape != (3,)
                or not np.isfinite(normal).all()
                or not np.isclose(np.linalg.norm(normal), 1)
                or not np.isfinite(offset)
                or not np.isfinite(tol)
                or tol <= 0
            ):
                raise ValueError("Finite unit-normal boundary plane required")
            selected = selected[
                np.all(abs(nodes[selected] @ normal - offset) <= tol, axis=1)
            ]
        if not len(selected):
            raise ValueError("Electrode has no exposed boundary: " + r["name"])
        v = nodes[selected]
        area = (
            np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1) / 2
        )
        if np.any(area <= 0):
            raise ValueError("Degenerate current boundary")
        tag = 10000 + i
        surfaces[tag] = selected
        total = float(area.sum())
        current = r["current_mA"] / 1000
        flux = current / total
        np.add.at(force, selected.ravel(), np.repeat(flux * area / 3, 3))
        np.add.at(balance, labels[selected[:, 0]], flux * area)
        rows.append(
            dict(
                r,
                source_boundary_tag=tag,
                exposed_surface_area_m2=total,
                current_A=current,
                inward_current_density_A_per_m2=flux,
                boundary_condition="Uniform inward current on selected exposed surface",
                mesh_connected_components=sorted(set(map(int, labels[selected[:, 0]]))),
            )
        )
    scale = sum(abs(r["current_A"]) for r in rows)
    if scale <= 0 or np.max(abs(balance)) > max(1e-14, scale * 1e-10):
        raise ValueError(
            "Current is unbalanced within a disconnected mesh component; inspect electrode contact and segmentation gaps"
        )
    return surfaces, anchors, force, rows, labels


def write_problem(path, materials, boundaries):
    groups = [
        "Domain = Region[{"
        + ",".join(str(r["physical_tag"]) for r in materials)
        + "}];",
        "Gauge = Region[999999];",
    ]
    functions = []
    loads = []
    for r in materials:
        functions.append(
            f"sigma[Region[{r['physical_tag']}]] = {r['conductivity_S_per_m']:.17g};"
        )
    for i, r in enumerate(boundaries):
        groups.append(f"Source{i} = Region[{r['source_boundary_tag']}];")
        functions.append(f"q{i}[] = {r['inward_current_density_A_per_m2']:.17g};")
        loads.append(
            f"Galerkin {{ [ -q{i}[], {{v}} ]; In Source{i}; Jacobian Sur; Integration Int; }}"
        )
    groups.append(
        "AllDomain = Region[{Domain,"
        + ",".join("Source" + str(i) for i in range(len(boundaries)))
        + "}];"
    )
    text = (
        "Group {\n"
        + "\n".join(groups)
        + "\n}\nFunction {\n"
        + "\n".join(functions)
        + """\n}
Constraint { { Name Ground; Type Assign; Case { { Region Gauge; Value 0; } } } }
Jacobian { { Name Vol; Case { { Region All; Jacobian Vol; } } }
 { Name Sur; Case { { Region All; Jacobian Sur; } } } }
Integration { { Name Int; Case { { Type Gauss; Case {
 { GeoElement Triangle; NumberOfPoints 3; } { GeoElement Tetrahedron; NumberOfPoints 4; }
} } } } }
FunctionSpace { { Name H1; Type Form0; BasisFunction {
 { Name sn; NameOfCoef vn; Function BF_Node; Support AllDomain; Entity NodesOf[All]; }
} Constraint { { NameOfCoef vn; EntityType NodesOf; NameOfConstraint Ground; } } } }
Formulation { { Name Electrostatics; Type FemEquation; Quantity { { Name v; Type Local; NameOfSpace H1; } }
Equation { Galerkin { [ sigma[] * Dof{d v}, {d v} ]; In Domain; Jacobian Vol; Integration Int; }
"""
        + "\n".join(loads)
        + """
} } }
Resolution { { Name Solve; System { { Name Sys; NameOfFormulation Electrostatics; } }
 Operation { Generate[Sys]; Solve[Sys]; SaveSolution[Sys]; } } }
PostProcessing { { Name Fields; NameOfFormulation Electrostatics;
 Quantity { { Name Voltage; Value { Local { [ {v} ]; In Domain; Jacobian Vol; } } } } } }
PostOperation { { Name Export; NameOfPostProcessing Fields; Operation {
 Print [ Voltage, OnElementsOf Domain, File "potential.txt", Format NodeTable ];
} } }
"""
    )
    Path(path).write_text(text)


def independent_check(nodes, tets, tags, materials, potential, force, anchors):
    d = {r["physical_tag"]: r for r in materials}
    if set(map(int, np.unique(tags))) - set(d):
        raise ValueError("Missing solver material")
    # Reconstruct the weak residual in bounded chunks. A second global sparse
    # matrix is unnecessary for checking K*u=f and can consume many GiB.
    e = np.empty((len(tets), 3))
    j = np.empty_like(e)
    internal = np.zeros(len(nodes))
    power = 0.0
    for start in range(0, len(tets), 100000):
        ts = tets[start : start + 100000]
        ks = tags[start : start + 100000]
        volume, gradient, _ = tetra_geometry(nodes, ts)
        sigma = np.array([d[int(k)]["conductivity_S_per_m"] for k in ks])
        electric = -np.einsum("mi,mij->mj", potential[ts], gradient)
        density = sigma[:, None] * electric
        action = -volume[:, None] * np.einsum("mij,mj->mi", gradient, density)
        np.add.at(internal, ts.ravel(), action.ravel())
        e[start : start + len(ts)] = electric
        j[start : start + len(ts)] = density
        power += float(np.sum(sigma * volume * np.sum(electric * electric, axis=1)))
    residual = internal - force
    valid = np.ones(len(nodes), bool)
    valid[anchors] = False
    relative = float(
        np.linalg.norm(residual[valid]) / max(np.linalg.norm(force[valid]), 1e-30)
    )
    boundary = float(potential @ force)
    error = abs(power - boundary) / max(abs(power), abs(boundary), 1e-30)
    if (
        not np.isfinite(e).all()
        or not np.isfinite(j).all()
        or relative > 2e-5
        or error > 2e-5
        or power <= 0
    ):
        raise RuntimeError(
            f"Independent FEM check failed: residual={relative:.4g}, energy={error:.4g}"
        )
    audit = dict(
        independent_P1_assembly_relative_residual=relative,
        volume_dissipation_W=power,
        boundary_power_W=boundary,
        relative_energy_balance_error=error,
        total_injected_current_A=float(force.sum()),
        gauge_node_count=len(anchors),
        voltage_unit="V",
        electric_field_unit="V/m",
        current_density_unit="A/m^2",
        field_representation="Constant P1 tetrahedron gradients; no cross-tissue nodal smoothing",
        numerical_checks_passed=True,
        clinical_validation=False,
    )
    return e, j, audit


def solve(
    nodes,
    tets,
    tags,
    materials,
    electrodes,
    executable,
    output,
    *,
    timeout=1800,
    linear_solver="direct",
):
    if linear_solver not in ["direct", "cg-gamg"]:
        raise ValueError("Choose direct or cg-gamg linear solver")
    output = Path(output)
    if any(
        (output / name).exists()
        for name in ["model.pro", "model.msh", "potential.txt", "fields.npz"]
    ):
        raise FileExistsError(
            "Choose a fresh solve directory; existing numerical artifacts are never overwritten"
        )
    output.mkdir(parents=True, exist_ok=True)
    surfaces, anchors, force, boundaries, component = prepare_boundaries(
        nodes, tets, tags, electrodes
    )
    write_gmsh(output / "model.msh", nodes, tets, tags, surfaces, anchors)
    write_problem(output / "model.pro", materials, boundaries)
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    cmd = [
        str(Path(executable).absolute()),
        "model.pro",
        "-msh",
        "model.msh",
        "-solve",
        "Solve",
        "-pos",
        "Export",
    ]
    if linear_solver == "direct":
        cmd += [
            "-ksp_type",
            "preonly",
            "-pc_type",
            "lu",
            "-pc_factor_mat_solver_type",
            "mumps",
        ]
    # Highly contrasting metal/body coefficients can produce transient residual
    # growth. Permit that transient without relaxing convergence or the separate
    # physical-residual/energy checks (validated against a direct reversed solve).
    else:
        cmd += [
            "-ksp_type",
            "cg",
            "-pc_type",
            "gamg",
            "-ksp_rtol",
            "1e-11",
            "-ksp_atol",
            "1e-16",
            "-ksp_divtol",
            "1e12",
            "-ksp_max_it",
            "3000",
            "-ksp_error_if_not_converged",
            "-ksp_converged_reason",
            "-ksp_monitor_short",
        ]
    with (output / "GetDP.log").open("w") as log:
        r = subprocess.run(
            cmd,
            cwd=output,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=timeout,
        )
    if r.returncode or not (output / "potential.txt").is_file():
        raise RuntimeError("GetDP failed; inspect GetDP.log")
    records = []
    for line in (output / "potential.txt").read_text().splitlines():
        f = line.split()
        if len(f) == 2:
            try:
                records.append((int(f[0]), float(f[1])))
            except ValueError:
                continue
    potential = np.full(len(nodes), np.nan)
    ids = np.array([r[0] - 1 for r in records], int)
    if (
        len(ids) != len(nodes)
        or len(set(ids)) != len(ids)
        or ids.min() < 0
        or ids.max() >= len(nodes)
    ):
        raise RuntimeError("Incomplete or ambiguous nodal solution")
    potential[ids] = [r[1] for r in records]
    if not np.isfinite(potential).all():
        raise RuntimeError("Nonfinite GetDP potential")
    e, j, audit = independent_check(
        nodes, tets, tags, materials, potential, force, anchors
    )
    audit.update(
        electrodes=boundaries,
        connected_components=int(component.max() + 1),
        gauge_node_ids_zero_based=anchors.tolist(),
        GetDP_version="3.5.0",
        linear_solver=linear_solver,
        solver_options=cmd[8:],
    )
    np.savez_compressed(
        output / "fields.npz",
        potential_V=potential,
        E_V_per_m=e,
        J_A_per_m2=j,
        tetrahedra=tets,
        physical_tags=tags,
        nodes_m=nodes,
    )
    json_write(output / "solver_verification.json", audit)
    return potential, e, j, audit
