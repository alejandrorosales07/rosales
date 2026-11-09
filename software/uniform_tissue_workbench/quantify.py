"""Voxel-count volumes on declared native physical grids, never surface estimates."""

from pathlib import Path
import csv
import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
from .core import validate_image, validate_schema, json_write


def voxel_ml(image):
    validate_image(image)
    return float(abs(np.linalg.det(image.affine[:3, :3])) / 1000)


def tissue_volumes(labels, uniform, image, schema):
    allowed = validate_schema(schema)
    a = np.asarray(labels)
    u = np.asarray(uniform)
    if (
        a.shape != image.shape
        or u.shape != image.shape
        or u.dtype != np.bool_
        or not u.any()
        or not np.isin(a, [0, *allowed]).all()
    ):
        raise ValueError(
            "Valid labels and nonempty boolean Uniform on the MRI grid required"
        )
    ml = voxel_ml(image)
    total = int(np.count_nonzero(a))
    head = int(u.sum())
    rows = []
    for r in schema["labels"]:
        mask = a == r["id"]
        n = int(mask.sum())
        outside = int(np.count_nonzero(mask & ~u))
        rows.append(
            dict(
                id=r["id"],
                tissue=r["name"],
                voxels=n,
                volume_ml=n * ml,
                volume_mm3=n * ml * 1000,
                percent_of_labelled_tissue=100 * n / total if total else None,
                voxels_inside_Uniform=n - outside,
                voxels_outside_Uniform=outside,
                volume_outside_Uniform_ml=outside * ml,
                center_RAS_mm=nib.affines.apply_affine(
                    image.affine, ndi.center_of_mass(mask)
                ).tolist()
                if n
                else None,
            )
        )
    return rows, dict(
        voxel_volume_ml=ml,
        labelled_tissue_volume_ml=total * ml,
        labelled_tissue_voxels=total,
        Uniform_volume_ml=head * ml,
        Uniform_voxels=head,
        unlabelled_inside_Uniform_voxels=int(np.count_nonzero(u & (a == 0))),
        labelled_outside_Uniform_voxels=int(np.count_nonzero((a > 0) & ~u)),
        measurement_space="Original T1 grid; all voxels retained",
        WMH_is_a_separate_overlay_not_an_extra_tissue_to_sum=True,
        anatomical_correctness_established=False,
    )


def lesion_volumes(mask, image, method, threshold, probabilities=None):
    a = np.asarray(mask)
    if (
        a.shape != image.shape
        or not np.isin(a, [0, 1]).all()
        or not isinstance(method, str)
        or not method
        or not np.isfinite(threshold)
        or not 0 <= threshold <= 1
    ):
        raise ValueError(
            "Binary native lesion mask, method and valid threshold required"
        )
    a = a.astype(bool)
    ml = voxel_ml(image)
    cc, n = ndi.label(a, ndi.generate_binary_structure(3, 3))
    counts = np.bincount(cc.ravel(), minlength=n + 1)
    clusters = []
    if n:
        centers = ndi.center_of_mass(a, cc, list(range(1, n + 1)))
        boxes = ndi.find_objects(cc)
        for k, (center, box) in enumerate(zip(centers, boxes), 1):
            clusters.append(
                dict(
                    cluster_id=k,
                    voxels=int(counts[k]),
                    volume_ml=int(counts[k]) * ml,
                    center_RAS_mm=nib.affines.apply_affine(
                        image.affine, center
                    ).tolist(),
                    bounds_ijk=[[int(v.start), int(v.stop)] for v in box],
                )
            )
    result = dict(
        status="measured",
        method=method,
        probability_threshold=float(threshold),
        measurement_space="Original FLAIR grid",
        lesion_voxels=int(a.sum()),
        total_lesion_volume_ml=int(a.sum()) * ml,
        total_lesion_volume_mm3=int(a.sum()) * ml * 1000,
        voxel_volume_ml=ml,
        connected_cluster_count=int(n),
        cluster_connectivity=26,
        clusters=sorted(clusters, key=lambda r: (-r["voxels"], r["cluster_id"])),
        minimum_size_filter_added=False,
        mask_smoothing_added=False,
        interpretation="LST-estimated FLAIR hyperintense lesion burden; anatomical review required. Cluster count is not a clinical lesion count.",
    )
    if probabilities is not None:
        p = np.asarray(probabilities)
        if (
            p.shape != image.shape
            or not np.isfinite(p).all()
            or p.min() < -1e-6
            or p.max() > 1.000001
        ):
            raise ValueError("Native probability map in 0..1 required")
        result["uncalibrated_probability_weighted_volume_ml"] = float(
            np.clip(p, 0, 1).sum(dtype=np.float64) * ml
        )
    return result


def lesion_tissue_overlap(mask, labels, uniform, image, schema):
    a = np.asarray(mask)
    labels = np.asarray(labels)
    u = np.asarray(uniform)
    if any(v.shape != image.shape for v in [a, labels, u]):
        raise ValueError("T1-grid overlap arrays required")
    if not np.isin(a, [0, 1]).all() or not np.isin(u, [0, 1]).all():
        raise ValueError("Binary lesion and Uniform masks required")
    a = a.astype(bool)
    u = u.astype(bool)
    allowed = validate_schema(schema)
    if not np.isin(labels, [0, *allowed]).all():
        raise ValueError("Unknown tissue ID")
    wm_ids = schema.get("groups", {}).get("White matter", [])
    if not wm_ids:
        raise ValueError("Schema must declare White matter IDs")
    ml = voxel_ml(image)
    wm = np.isin(labels, wm_ids)
    within = int(np.count_nonzero(a & wm))
    denominator = int(wm.sum())
    counts = np.bincount(labels[a].astype(np.int64), minlength=max(allowed) + 1)
    return dict(
        measurement_space="T1 grid after rigid transform and nearest-neighbor label mapping",
        mapped_lesion_volume_ml=int(a.sum()) * ml,
        mapped_lesion_voxels=int(a.sum()),
        lesion_volume_within_predicted_WM_ml=within * ml,
        predicted_WM_volume_ml=denominator * ml,
        percent_predicted_WM_labelled_lesion=100 * within / denominator
        if denominator
        else None,
        lesion_voxels_outside_Uniform=int(np.count_nonzero(a & ~u)),
        lesion_voxels_outside_predicted_WM=int(np.count_nonzero(a & ~wm)),
        original_LST_mask_not_restricted_to_WM=True,
        tissue_labels_not_reclassified=True,
        per_tissue=[
            dict(id=k, voxels=int(counts[k]), volume_ml=int(counts[k]) * ml)
            for k in [0, *sorted(allowed)]
        ],
    )


def write_reports(root, rows, summary, wmh=None):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    json_write(root / "tissue_volumes.json", dict(tissues=rows, summary=summary))
    with (root / "tissue_volumes.csv").open("w", newline="", encoding="utf-8") as f:
        fields = [k for k in rows[0] if k != "center_RAS_mm"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows({k: r[k] for k in fields} for r in rows)
    result = wmh or dict(
        status="not_requested", method=None, total_lesion_volume_ml=None
    )
    json_write(root / "WMH_volumes.json", result)
    with (root / "WMH_summary.csv").open("w", newline="", encoding="utf-8") as f:
        fields = [
            "status",
            "method",
            "probability_threshold",
            "lesion_voxels",
            "total_lesion_volume_ml",
            "connected_cluster_count",
        ]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerow({k: result.get(k) for k in fields})
