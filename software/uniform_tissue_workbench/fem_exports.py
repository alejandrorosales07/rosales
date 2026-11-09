"""Material-aware FEM sampling and reports on the unchanged native MRI grid."""

from pathlib import Path
import csv
import json
import numpy as np
import nibabel as nib
from scipy.spatial import cKDTree
from .core import copy_geometry_header, json_write, forms_equal
from .fem_mesh import volume_quality


def locate(points, nodes, tets, *, batch_size=2048):
    """Containing tetrahedra and barycentric coordinates, without extrapolation.

    A fast nearest-centroid pass is followed by a bounding-sphere search for
    every unresolved point. The latter includes every possible containing tet,
    including stretched elements whose centroids are relatively far away.
    Call separately for each physical material to avoid interface averaging.
    """
    points = np.asarray(points, float)
    found = np.full(len(points), -1, np.int32)
    weights = np.full((len(points), 4), np.nan)
    if not len(tets) or not len(points):
        return found, weights
    vertices = nodes[tets]
    centers = vertices.mean(axis=1)
    inv = np.linalg.inv(np.swapaxes(vertices[:, 1:] - vertices[:, 0, None], 1, 2))
    radius = float(np.max(np.linalg.norm(vertices - centers[:, None], axis=2)))
    tree = cKDTree(centers)
    tolerance = 1e-9  # dimensionless barycentric tolerance, not a voxel dilation

    def test(p, candidates):
        delta = p[:, None, :] - vertices[candidates, 0]
        b = np.einsum("nkij,nkj->nki", inv[candidates], delta)
        w = np.concatenate((1 - b.sum(axis=2, keepdims=True), b), axis=2)
        good = np.all((w >= -tolerance) & (w <= 1 + tolerance), axis=2)
        chosen = good.argmax(axis=1)
        return good.any(axis=1), chosen, w

    for start in range(0, len(points), batch_size):
        p = points[start : start + batch_size]
        _, cand = tree.query(p, k=min(24, len(tets)), workers=1)
        cand = np.asarray(cand).reshape(len(p), -1)
        good, chosen, w = test(p, cand)
        index = np.arange(len(p))
        found[start + index[good]] = cand[index[good], chosen[good]]
        weights[start + index[good]] = w[index[good], chosen[good]]
        for row in index[~good]:
            # All containing tets must have their centroid within max radius.
            candidates = tree.query_ball_point(p[row], radius * (1 + 1e-10))
            if not candidates:
                continue
            candidates = np.asarray(sorted(candidates), int)[None, :]
            ok, choose, bary = test(p[row : row + 1], candidates)
            if ok[0]:
                found[start + row] = candidates[0, choose[0]]
                weights[start + row] = bary[0, choose[0]]
    return found, weights


def save_field(values, image, path, *, description, vector=False):
    header = image.header.copy()
    header.set_data_dtype(values.dtype)
    header.set_slope_inter(1.0, 0.0)
    header["descrip"] = description.encode("ascii")[:79]
    if np.isfinite(values).any():
        header["cal_min"] = float(np.nanmin(values))
        header["cal_max"] = float(np.nanmax(values))
    else:
        header["cal_min"] = header["cal_max"] = 0
    if vector:
        # NIfTI vector intent requires components on the fifth axis.
        values = values[..., None, :]
        header.set_intent("vector", (), "RAS physical")
    else:
        header.set_intent("none")
    result = image.__class__(values, image.affine.copy(), header=header)
    copy_geometry_header(result, image)
    nib.save(result, path)
    reopened = nib.load(path)
    if not np.array_equal(reopened.affine, image.affine) or not forms_equal(
        reopened, image
    ):
        raise RuntimeError("Native field export changed coded MRI geometry")


def statistics(values):
    a = np.asarray(values)
    if not len(a):
        return dict(mean=None, median=None, p95=None, p99=None, max=None)
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite valid field sample")
    return dict(
        mean=float(np.mean(a)),
        median=float(np.median(a)),
        p95=float(np.percentile(a, 95)),
        p99=float(np.percentile(a, 99)),
        max=float(np.max(a)),
    )


def weighted_mean(values, weights):
    return float(np.sum(values * weights) / weights.sum()) if len(values) else None


def csv_write(path, rows):
    if not rows:
        return
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def export(case, nodes, tets, tags, potential, e, j, materials, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    image = case["image"]
    labels = case["labels"]
    shape = image.shape
    valid = np.zeros(shape, np.uint8)
    voltage = np.full(shape, np.nan, np.float32)
    electric = np.full(shape + (3,), np.nan, np.float32)
    current = np.full(shape + (3,), np.nan, np.float32)
    rows = []
    voxel_ml = abs(np.linalg.det(image.affine[:3, :3])) / 1000
    tet_volume, _ = volume_quality(nodes, tets)
    e_norm = np.linalg.norm(e, axis=1)
    j_norm = np.linalg.norm(j, axis=1)
    for material in materials:
        if material["kind"] != "tissue":
            continue
        source_id = material["source_id"]
        voxels = np.argwhere(labels == source_id)
        mask = tags == material["physical_tag"]
        subset = np.flatnonzero(mask)
        world = nib.affines.apply_affine(image.affine, voxels) / 1000
        index, bary = locate(world, nodes, tets[mask])
        ok = index >= 0
        coords = tuple(voxels[ok].T)
        selected = subset[index[ok]]
        valid[coords] = 1
        voltage[coords] = np.einsum("ni,ni->n", potential[tets[selected]], bary[ok])
        electric[coords] = e[selected]
        current[coords] = j[selected]
        en = np.linalg.norm(electric[coords], axis=1)
        jn = np.linalg.norm(current[coords], axis=1)
        rows.append(
            dict(
                source_id=source_id,
                name=material["name"],
                conductivity_S_per_m=material["conductivity_S_per_m"],
                conductivity_basis=material["basis"],
                brain=material["brain"],
                native_tissue_voxels=len(voxels),
                valid_field_voxels=int(ok.sum()),
                field_coverage_fraction=float(ok.mean()),
                source_volume_ml=float(len(voxels) * voxel_ml),
                mesh_volume_ml=float(tet_volume[mask].sum() * 1e6),
                mesh_volume_relative_error=float(
                    tet_volume[mask].sum() * 1e6 / (len(voxels) * voxel_ml) - 1
                ),
                native_mean_E_V_per_m=statistics(en)["mean"],
                native_p99_E_V_per_m=statistics(en)["p99"],
                native_max_E_V_per_m=statistics(en)["max"],
                native_mean_J_A_per_m2=statistics(jn)["mean"],
                mesh_volume_weighted_mean_E_V_per_m=weighted_mean(
                    e_norm[mask], tet_volume[mask]
                ),
                mesh_volume_weighted_mean_J_A_per_m2=weighted_mean(
                    j_norm[mask], tet_volume[mask]
                ),
            )
        )
    e_magnitude = np.linalg.norm(electric, axis=-1)
    j_magnitude = np.linalg.norm(current, axis=-1)
    brain_ids = [
        r["source_id"] for r in materials if r["kind"] == "tissue" and r["brain"]
    ]
    brain = np.isin(labels, brain_ids)
    foreground = labels > 0
    fields = [
        ("potential_V", voltage, "Potential V; NaN invalid; gauge dependent", False),
        (
            "E_RAS_V_per_m",
            electric,
            "Electric field V/m; components RAS; NaN invalid",
            True,
        ),
        (
            "J_RAS_A_per_m2",
            current,
            "Current density A/m^2; components RAS; NaN invalid",
            True,
        ),
        (
            "E_magnitude_V_per_m",
            e_magnitude,
            "Electric field magnitude V/m; NaN invalid",
            False,
        ),
        (
            "J_magnitude_A_per_m2",
            j_magnitude,
            "Current density magnitude A/m^2; NaN invalid",
            False,
        ),
        (
            "field_valid",
            valid,
            "1=located inside matching material tetrahedron; 0=invalid",
            False,
        ),
    ]
    for key, values, description, vector in fields:
        save_field(
            values,
            image,
            output / (key + ".nii.gz"),
            description=description,
            vector=vector,
        )
    roi_rows = []
    region_names = {
        r["id"]: r["name"]
        for r in json.loads(
            Path(__file__).with_name("regions_labels.json").read_text()
        )["labels"]
    }
    for key in ["regions", "WMH_on_T1"]:
        path = case["paths"].get(key)
        if path is None:
            continue
        roi_image = nib.load(path)
        if roi_image.shape != shape or not np.array_equal(
            roi_image.affine, image.affine
        ):
            raise ValueError("Optional ROI must be on the exact native T1 grid: " + key)
        roi = np.asarray(roi_image.dataobj)
        if not np.isfinite(roi).all() or np.any(roi != np.rint(roi)) or roi.min() < 0:
            raise ValueError("Integer native ROI labels required")
        for k in np.unique(roi):
            if k == 0:
                continue
            selected = roi == k
            covered = selected & (valid > 0)
            stats = statistics(e_magnitude[covered])
            roi_rows.append(
                dict(
                    roi_type=key,
                    roi_id=int(k),
                    roi_name=region_names.get(int(k), "Unmapped_region")
                    if key == "regions"
                    else "WMH_candidate",
                    roi_voxels=int(selected.sum()),
                    valid_field_voxels=int(covered.sum()),
                    field_coverage_fraction=float(covered.sum() / selected.sum()),
                    mean_E_V_per_m=stats["mean"],
                    p99_E_V_per_m=stats["p99"],
                    max_E_V_per_m=stats["max"],
                    mean_J_A_per_m2=statistics(j_magnitude[covered])["mean"],
                )
            )
    candidates = np.flatnonzero((brain & (valid > 0)).ravel())
    count = min(20, len(candidates))
    top = (
        candidates[np.argpartition(e_magnitude.ravel()[candidates], -count)[-count:]]
        if count
        else []
    )
    hotspots = []
    for flat in sorted(top, key=lambda k: float(e_magnitude.ravel()[k]), reverse=True):
        ijk = np.array(np.unravel_index(flat, shape))
        hotspots.append(
            dict(
                voxel_ijk=ijk.tolist(),
                center_RAS_mm=nib.affines.apply_affine(image.affine, ijk).tolist(),
                source_tissue_id=int(labels[tuple(ijk)]),
                E_V_per_m=float(e_magnitude[tuple(ijk)]),
            )
        )
    report = dict(
        native_shape=list(shape),
        native_affine_RAS_mm=image.affine.tolist(),
        voxel_grid_unchanged=True,
        field_source="P1 potential and per-tetrahedron gradients",
        field_components="RAS physical axes, irrespective of voxel storage orientation",
        mapping="Containing tetrahedron of the same material; no field extrapolation or interface smoothing",
        invalid_policy="NaN in every field; field_valid=0. Excluded from all field statistics.",
        tissue_voxels=int(foreground.sum()),
        valid_field_voxels=int(valid.sum()),
        field_coverage_fraction=float(valid.sum() / foreground.sum()),
        brain_source_ids=brain_ids,
        brain_field_coverage_fraction=float(valid[brain].mean())
        if brain.any()
        else None,
        brain_E_V_per_m=statistics(e_magnitude[brain & (valid > 0)]),
        brain_highest_field_samples_for_review=hotspots,
        tissues=rows,
        ROIs=roi_rows,
        source_labels_changed=False,
        WMH_conductivity_override=False,
        clinical_validation=False,
    )
    json_write(output / "field_summary.json", report)
    csv_write(output / "fields_by_tissue.csv", rows)
    csv_write(output / "fields_by_ROI.csv", roi_rows)
    return report
