"""Label-preserving CGAL meshing with explicit physical tags and SI coordinates."""

from pathlib import Path
import os, subprocess
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from .core import json_write


def write_inr(path, values, spacing):
    values = np.asarray(values)
    spacing = np.asarray(spacing, float)
    if (
        values.ndim != 3
        or values.dtype != np.uint8
        or spacing.shape != (3,)
        or not np.isfinite(spacing).all()
        or np.any(spacing <= 0)
    ):
        raise ValueError("uint8 volume and positive millimetre spacings required")
    header = "#INRIMAGE-4#{\n" + "".join(
        f"{k}={v}\n" for k, v in zip(["XDIM", "YDIM", "ZDIM"], values.shape)
    )
    header += "VDIM=1\nTYPE=unsigned fixed\nPIXSIZE=8 bits\nCPU=decm\n" + "".join(
        f"{k}={v:.17g}\n" for k, v in zip(["VX", "VY", "VZ"], spacing)
    )
    b = header.encode()
    size = ((len(b) + 259) // 256) * 256
    with Path(path).open("wb") as f:
        f.write(b + b"\n" * (size - len(b) - 4) + b"##}\n")
        f.write(values.tobytes(order="F"))


def read_medit(path, *, max_nodes=2000000, max_tets=12000000):
    nodes = tets = tags = None
    with Path(path).open() as f:
        for line in f:
            word = line.strip()
            if word in ["Vertices", "Triangles", "Tetrahedra"]:
                n = int(next(s for s in f if s.strip() and not s.startswith("#")))
                if not 0 <= n <= 10_000_000:
                    raise ValueError("Unexpected mesh size")
                if word == "Vertices" and n > max_nodes:
                    raise ValueError(
                        "Mesh node count exceeds the explicit memory budget: " + str(n)
                    )
                if word == "Tetrahedra" and n > max_tets:
                    raise ValueError(
                        "Mesh element count exceeds the explicit memory budget: "
                        + str(n)
                    )
                if not n:
                    continue
                if word == "Triangles":
                    for _ in range(n):
                        next(f)
                    continue
                a = np.loadtxt(f, max_rows=n, ndmin=2)
                if word == "Vertices":
                    nodes = a[:, :3]
                elif word == "Tetrahedra":
                    if a.shape[1] != 5 or np.any(a != np.rint(a)):
                        raise ValueError("Invalid tetrahedra")
                    tets = a[:, :4].astype(np.int32) - 1
                    tags = a[:, 4].astype(np.int32)
            elif word == "End":
                break
    if nodes is None or tets is None or not len(tets):
        raise ValueError("No volumetric mesh returned")
    return nodes, tets, tags


def tetra_geometry(nodes, tets):
    nodes = np.asarray(nodes, float)
    tets = np.asarray(tets)
    if (
        nodes.ndim != 2
        or nodes.shape[1] != 3
        or not np.isfinite(nodes).all()
        or tets.ndim != 2
        or tets.shape[1] != 4
        or not len(tets)
        or tets.min() < 0
        or tets.max() >= len(nodes)
    ):
        raise ValueError("Finite tetrahedral geometry required")
    if np.any(np.diff(np.sort(tets, axis=1), axis=1) == 0):
        raise ValueError("Repeated tetrahedron vertex")
    v = nodes[tets]
    jac = np.swapaxes(v[:, 1:] - v[:, 0, None], 1, 2)
    det = np.linalg.det(jac)
    if np.any(abs(det) < 1e-24):
        raise ValueError("Degenerate tetrahedra")
    gradient = np.empty((len(tets), 4, 3))
    gradient[:, 1:] = np.linalg.inv(jac)
    gradient[:, 0] = -gradient[:, 1:].sum(axis=1)
    return abs(det) / 6, gradient, det


def orient_tets(nodes, tets):
    tets = tets.copy()
    for start in range(0, len(tets), 100000):
        block = tets[start : start + 100000]
        _, _, det = tetra_geometry(nodes, block)
        bad = det < 0
        block[bad, 1], block[bad, 2] = block[bad, 2].copy(), block[bad, 1].copy()
    return tets


def volume_quality(nodes, tets):
    volumes = np.empty(len(tets))
    quality = np.empty(len(tets))
    for start in range(0, len(tets), 100000):
        block = tets[start : start + 100000]
        v = nodes[block]
        volumes[start : start + len(block)] = (
            abs(np.linalg.det(np.swapaxes(v[:, 1:] - v[:, 0, None], 1, 2))) / 6
        )
        edge_sum = sum(
            np.sum((v[:, i] - v[:, j]) ** 2, axis=1) for i in range(4) for j in range(i)
        )
        quality[start : start + len(block)] = (
            12 * (3 * volumes[start : start + len(block)]) ** (2 / 3) / edge_sum
        )
    if (
        not np.isfinite(volumes).all()
        or not np.isfinite(quality).all()
        or np.any(volumes < 1e-24)
    ):
        raise ValueError("Invalid mesh geometry")
    return volumes, quality


def boundary_faces(tets):
    order = np.array([[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]])
    faces = tets[:, order].reshape(-1, 3)
    _, first, counts = np.unique(
        np.sort(faces, axis=1), axis=0, return_index=True, return_counts=True
    )
    if np.any(counts > 2):
        raise ValueError("Nonmanifold tetrahedral face")
    pick = first[counts == 1]
    return faces[pick], pick // 4


def components(nodes, tets):
    edges = np.stack(
        [tets[:, [0, 1]], tets[:, [0, 2]], tets[:, [0, 3]]], axis=1
    ).reshape(-1, 2)
    graph = sparse.coo_matrix(
        (np.ones(len(edges), bool), (edges[:, 0], edges[:, 1])),
        shape=(len(nodes), len(nodes)),
    ).tocsr()
    n, labels = connected_components(graph, directed=False)
    anchors = np.full(n, len(nodes), int)
    np.minimum.at(anchors, labels, np.arange(len(nodes)))
    return labels, anchors


def generate_mesh(
    volume,
    affine,
    executable,
    output,
    *,
    facet_mm=3.0,
    cell_mm=4.0,
    distance_mm=0.3,
    seed=1729,
    timeout=1800,
    max_nodes=350000,
    max_tets=2000000,
):
    if any(not np.isfinite(v) or v <= 0 for v in [facet_mm, cell_mm, distance_mm]):
        raise ValueError("Positive meshing length criteria required")
    output = Path(output)
    if any(
        (output / name).exists() for name in ["domain.inr", "domain.mesh", "mesh.npz"]
    ):
        raise FileExistsError(
            "Choose a fresh mesh directory; existing numerical artifacts are never overwritten"
        )
    output.mkdir(parents=True, exist_ok=True)
    spacing = np.linalg.norm(np.asarray(affine)[:3, :3], axis=0)
    write_inr(output / "domain.inr", volume, spacing)
    cmd = [
        str(Path(executable).absolute()),
        str((output / "domain.inr").absolute()),
        str((output / "domain.mesh").absolute()),
        "30",
        str(facet_mm),
        str(distance_mm),
        "3",
        str(cell_mm),
        str(seed),
    ]
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    with (output / "CGAL.log").open("w") as log:
        r = subprocess.run(
            cmd, stdout=log, stderr=subprocess.STDOUT, env=env, timeout=timeout
        )
    if r.returncode:
        raise RuntimeError("CGAL failed; inspect CGAL.log")
    raw, tets, tags = read_medit(
        output / "domain.mesh", max_nodes=max_nodes, max_tets=max_tets
    )
    if len(raw) > max_nodes or len(tets) > max_tets:
        raise ValueError("Mesh exceeds the explicit memory budget")
    # Calibrated against an anisotropic box: the pinned reader uses i*spacing.
    nodes = (
        (raw / spacing) @ np.asarray(affine)[:3, :3].T + np.asarray(affine)[:3, 3]
    ) / 1000
    used, inverse = np.unique(tets, return_inverse=True)
    nodes = nodes[used]
    tets = inverse.reshape(tets.shape).astype(np.int32)
    tets = orient_tets(nodes, tets)
    volume_m3, quality = volume_quality(nodes, tets)
    present = set(map(int, np.unique(tags)))
    expected = set(map(int, np.unique(volume))) - {0}
    if present != expected:
        raise ValueError(
            "CGAL lost or introduced material regions: "
            + str((expected - present, present - expected))
        )
    audit = dict(
        nodes=len(nodes),
        tetrahedra=len(tets),
        physical_tags=sorted(present),
        coordinate_unit="m",
        native_affine_unit="mm",
        facet_size_mm=facet_mm,
        cell_radius_mm=cell_mm,
        distance_bound_mm=distance_mm,
        seed=seed,
        native_label_resampling=False,
        source_mask_smoothing=False,
        CGAL_to_native_voxel_offset=[0, 0, 0],
        minimum_tetrahedron_mean_ratio=float(quality.min()),
        tetrahedron_mean_ratio_p01=float(np.percentile(quality, 1)),
        fraction_tetrahedron_mean_ratio_below_005=float(np.mean(quality < 0.05)),
        volume_m3_by_tag={
            str(k): float(volume_m3[tags == k].sum()) for k in sorted(present)
        },
    )
    np.savez_compressed(
        output / "mesh.npz", nodes_m=nodes, tetrahedra=tets, physical_tags=tags
    )
    json_write(output / "mesh_quality.json", audit)
    return nodes, tets, tags, audit


def write_gmsh(path, nodes, tets, tags, surfaces, anchors):
    triangles = [
        (tag, face) for tag, faces in sorted(surfaces.items()) for face in faces
    ]
    with Path(path).open("w") as f:
        f.write(
            "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n" + str(len(nodes)) + "\n"
        )
        for i, p in enumerate(nodes, 1):
            f.write(str(i) + " " + " ".join(format(float(v), ".17g") for v in p) + "\n")
        f.write(
            "$EndNodes\n$Elements\n"
            + str(len(tets) + len(triangles) + len(anchors))
            + "\n"
        )
        index = 0
        for p in anchors:
            index += 1
            f.write(f"{index} 15 2 999999 999999 {int(p) + 1}\n")
        for tag, face in triangles:
            index += 1
            f.write(
                f"{index} 2 2 {tag} {tag} "
                + " ".join(str(int(k) + 1) for k in face)
                + "\n"
            )
        for tag, tet in zip(tags, tets):
            index += 1
            f.write(
                f"{index} 4 2 {int(tag)} {int(tag)} "
                + " ".join(str(int(k) + 1) for k in tet)
                + "\n"
            )
        f.write("$EndElements\n")
