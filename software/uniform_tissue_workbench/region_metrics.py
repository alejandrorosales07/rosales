"""Native voxel measurements and explicitly defined geometric lesion locations."""

from pathlib import Path
import csv, json
import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from .core import validate_image, validate_schema, json_write, copy_geometry_header
from .quantify import voxel_ml

SCHEMA = json.loads((Path(__file__).with_name("regions_labels.json")).read_text())


def checked_labels(values, image, schema=SCHEMA):
    allowed = validate_schema(schema)
    a = np.asarray(values)
    validate_image(image)
    if (
        a.shape != image.shape
        or not np.isfinite(a).all()
        or not np.isin(a, [0, *allowed]).all()
    ):
        raise ValueError(
            "Known integer region labels on the declared MRI grid required"
        )
    return a


def checked_rigid(matrix):
    m = np.asarray(matrix, dtype=float)
    if (
        m.shape != (4, 4)
        or not np.isfinite(m).all()
        or not np.allclose(m[3], [0, 0, 0, 1], atol=1e-8)
    ):
        raise ValueError("Finite homogeneous rigid RAS transform required")
    r = m[:3, :3]
    if not np.allclose(r.T @ r, np.eye(3), atol=1e-4) or not np.isclose(
        np.linalg.det(r), 1, atol=1e-4
    ):
        raise ValueError("The MRI registration must be a proper rigid transform")
    return m


def map_labels(values, source_image, target_image, source_RAS_to_target_RAS=None):
    validate_image(source_image, label=True)
    validate_image(target_image)
    a = np.asarray(values)
    if (
        a.shape != source_image.shape
        or np.any(a != np.rint(a))
        or a.min() < 0
        or a.max() > 65535
    ):
        raise ValueError("Integer source labels required")
    transform = (
        np.eye(4)
        if source_RAS_to_target_RAS is None
        else checked_rigid(source_RAS_to_target_RAS)
    )
    target_to_source = (
        np.linalg.inv(source_image.affine)
        @ np.linalg.inv(transform)
        @ target_image.affine
    )
    mapped = ndi.affine_transform(
        a,
        target_to_source[:3, :3],
        target_to_source[:3, 3],
        output_shape=target_image.shape,
        order=0,
        mode="constant",
        cval=0,
        prefilter=False,
        output=np.uint16,
    )
    if (
        not np.isin(mapped, np.unique(a)).all()
        and not np.isin(mapped, [0, *np.unique(a)]).all()
    ):
        raise ValueError("Region resampling introduced an unknown label")
    return mapped, dict(
        method="Nearest-neighbor labels; zero outside source field",
        source_RAS_to_target_RAS=transform.tolist(),
        target_IJK_to_source_IJK=target_to_source.tolist(),
        original_MRI_resampled=False,
    )


def region_volumes(values, image, schema=SCHEMA):
    a = checked_labels(values, image, schema)
    ml = voxel_ml(image)
    rows = []
    count = int(np.count_nonzero(a))
    for definition in schema["labels"]:
        coordinates = np.argwhere(a == definition["id"])
        n = len(coordinates)
        center = representative = None
        if n:
            mean = coordinates.mean(axis=0)
            point = coordinates[np.argmin(np.sum((coordinates - mean) ** 2, axis=1))]
            center = nib.affines.apply_affine(image.affine, mean).tolist()
            representative = nib.affines.apply_affine(image.affine, point).tolist()
        rows.append(
            dict(
                id=definition["id"],
                name=definition["name"],
                hemisphere=definition["hemisphere"],
                pair_key=definition["pair_key"],
                kind=definition["kind"],
                voxels=n,
                volume_ml=n * ml,
                volume_mm3=n * ml * 1000,
                percent_of_parcellated_volume=100 * n / count if count else None,
                center_RAS_mm=center,
                review_point_RAS_mm=representative,
            )
        )
    summary = dict(
        voxel_volume_ml=ml,
        total_parcellated_voxels=count,
        total_parcellated_volume_ml=count * ml,
        measurement_space="Original T1 grid",
        method="Discrete assigned-voxel count",
        partial_volume_correction=False,
        intracranial_volume_estimated=False,
        anatomical_accuracy_established=False,
        source_MRI_changed=False,
    )
    return dict(regions=rows, summary=summary, bilateral=bilateral_volumes(rows))


def bilateral_volumes(rows):
    pairs = {}
    for row in rows:
        if row["hemisphere"] in ["left", "right"]:
            pairs.setdefault(row["pair_key"], {})[row["hemisphere"]] = row
    result = []
    for name, pair in sorted(pairs.items()):
        if set(pair) != {"left", "right"}:
            continue
        l, r = pair["left"], pair["right"]
        total = l["volume_ml"] + r["volume_ml"]
        result.append(
            dict(
                name=name,
                left_id=l["id"],
                right_id=r["id"],
                left_volume_ml=l["volume_ml"],
                right_volume_ml=r["volume_ml"],
                total_volume_ml=total,
                left_minus_right_ml=l["volume_ml"] - r["volume_ml"],
                asymmetry_percent=200 * (l["volume_ml"] - r["volume_ml"]) / total
                if total
                else None,
                asymmetry_definition="100*(left-right)/mean(left,right); descriptive, no diagnostic threshold",
            )
        )
    return result


def wm_cortical_territories(values, image):
    """Assign cerebral WM to its nearest same-hemisphere cortical parcel, geometrically."""
    a = checked_labels(values, image)
    out = np.zeros(a.shape, np.uint16)
    missing = []
    spacing = nib.affines.voxel_sizes(image.affine)
    for hemisphere, wm_id, low, high in [
        ("left", 2, 1000, 2000),
        ("right", 41, 2000, 3000),
    ]:
        wm = a == wm_id
        cortex = (a > low) & (a < high)
        if not cortex.any():
            missing.append(hemisphere)
            continue
        if not wm.any():
            continue
        indices = ndi.distance_transform_edt(
            ~cortex, sampling=spacing, return_distances=False, return_indices=True
        )
        points = tuple(index[wm] for index in indices)
        out[wm] = a[points]
        del indices
    return out, dict(
        method="Euclidean nearest cortical parcel, restricted to same-hemisphere cerebral WM",
        missing_cortical_hemispheres=missing,
        anatomical_tract_labels=False,
        cortical_GM_labels_extended_only_within_predicted_cerebral_WM=True,
        original_region_labels_changed=False,
        downstream_smoothing=False,
    )


def tissue_region_quality(
    tissues, regions, brain_support, uniform, image, margin_mm=3.0
):
    a = checked_labels(regions, image)
    t = np.asarray(tissues)
    b = np.asarray(brain_support)
    u = np.asarray(uniform)
    if (
        any(x.shape != image.shape for x in [t, b, u])
        or not np.isin(b, [0, 1]).all()
        or not b.any()
        or not np.isin(u, [0, 1]).all()
    ):
        raise ValueError(
            "Binary nonempty brain support and native-grid comparison arrays required"
        )
    if not np.isfinite(margin_mm) or margin_mm < 0:
        raise ValueError("Nonnegative support margin required")
    from .spatial_cache import distance_threshold

    b = b.astype(bool)
    far_distance = distance_threshold(
        ~b, nib.affines.voxel_sizes(image.affine), margin_mm
    )
    brain_tissue = np.isin(t, [6, 7, 8, 9])
    outside = brain_tissue & ~b
    far = outside & (far_distance)
    flags = []
    ml = voxel_ml(image)
    if far.any():
        flags.append(
            dict(
                code="brain_tissue_far_outside_region_support",
                voxels=int(far.sum()),
                volume_ml=int(far.sum()) * ml,
                margin_mm=margin_mm,
                interpretation="Automated methods disagree; review possible extracranial brain-tissue labels",
            )
        )
    if np.any((a > 0) & ~u.astype(bool)):
        flags.append(
            dict(
                code="regions_outside_Uniform",
                voxels=int(np.count_nonzero((a > 0) & ~u.astype(bool))),
            )
        )
    for key, ids in [
        ("left_cerebral_WM", [2]),
        ("right_cerebral_WM", [41]),
        ("lateral_ventricles", [4, 5, 43, 44]),
    ]:
        if not np.isin(a, ids).any():
            flags.append(dict(code="missing_region_group", group=key))
    per_tissue = [
        dict(
            id=k,
            voxels_outside_brain_support=int(np.count_nonzero((t == k) & ~b)),
            voxels_beyond_margin=int(np.count_nonzero((t == k) & far)),
        )
        for k in [6, 7, 8, 9]
    ]
    review_point = None
    if far.any():
        coordinates = np.argwhere(far)
        mean = coordinates.mean(axis=0)
        point = coordinates[np.argmin(np.sum((coordinates - mean) ** 2, axis=1))]
        review_point = nib.affines.apply_affine(image.affine, point).tolist()
    return dict(
        status="flags_present" if flags else "no_simple_flags",
        flags=flags,
        per_tissue=per_tissue,
        support_margin_mm=margin_mm,
        brain_tissue_voxels_outside_support=int(outside.sum()),
        brain_tissue_voxels_beyond_margin=int(far.sum()),
        review_point_RAS_mm=review_point,
        anatomical_accuracy_established=False,
        automated_region_model_is_not_ground_truth=True,
        tissue_voxels_relabelled=False,
        mask_smoothing_added=False,
    ), far.astype(np.uint8)


def lesion_locations(
    lesions,
    flair,
    regions,
    t1,
    t1_RAS_to_FLAIR_RAS,
    territories=None,
    ventricle_distance_mm=10.0,
):
    a = checked_labels(regions, t1)
    lesion = np.asarray(lesions)
    validate_image(flair)
    if lesion.shape != flair.shape or not np.isin(lesion, [0, 1]).all():
        raise ValueError("Binary native FLAIR lesion mask required")
    if not np.isfinite(ventricle_distance_mm) or ventricle_distance_mm <= 0:
        raise ValueError("Positive ventricular distance band required")
    transform = checked_rigid(t1_RAS_to_FLAIR_RAS)
    lesion = lesion.astype(bool)
    ml = voxel_ml(flair)
    # Retain NIfTI-2 geometry precision; rounding a working label header to
    # NIfTI-1 can change nearest-neighbour assignment at a half-voxel boundary.
    header = t1.header.copy()
    header.set_data_dtype(np.uint16)
    header.set_slope_inter(1, 0)
    region_image = t1.__class__(a.astype(np.uint16), t1.affine, header)
    copy_geometry_header(region_image, t1)
    mapped, audit = map_labels(a, region_image, flair, transform)
    schema = {row["id"]: row for row in SCHEMA["labels"]}

    def distribution(labelmap):
        ids, counts = np.unique(labelmap[lesion], return_counts=True)
        return [
            dict(
                id=int(k),
                name=schema[int(k)]["name"]
                if k
                else "Unassigned or outside labelled anatomy",
                hemisphere=schema[int(k)]["hemisphere"] if k else "unassigned",
                voxels=int(n),
                volume_ml=int(n) * ml,
                percent_of_all_lesion_candidates=100 * int(n) / int(lesion.sum())
                if lesion.any()
                else None,
            )
            for k, n in zip(ids, counts)
        ]

    coordinates = np.argwhere(lesion)
    world_flair = nib.affines.apply_affine(flair.affine, coordinates)
    world_t1 = nib.affines.apply_affine(np.linalg.inv(transform), world_flair)
    ventricles = np.argwhere(np.isin(a, [4, 5, 43, 44]))
    distances = None
    bands = np.zeros(lesion.shape, np.uint8)
    if len(ventricles):
        tree = cKDTree(nib.affines.apply_affine(t1.affine, ventricles))
        distances = (
            tree.query(world_t1, workers=1)[0] if len(coordinates) else np.empty(0)
        )
        near = distances <= ventricle_distance_mm
        bands[lesion] = np.where(near, 1, 2)
        distance_summary = dict(
            status="measured",
            threshold_mm=float(ventricle_distance_mm),
            within_band_voxels=int(near.sum()),
            beyond_band_voxels=int((~near).sum()),
            within_band_volume_ml=int(near.sum()) * ml,
            beyond_band_volume_ml=int((~near).sum()) * ml,
            minimum_mm=float(distances.min()) if distances.size else None,
            median_mm=float(np.median(distances)) if distances.size else None,
            method="Native FLAIR voxel centres to nearest classified lateral-ventricle voxel centre in T1 RAS",
            ventricle_labels=[4, 5, 43, 44],
            clinical_periventricular_or_deep_WMH_classification=False,
        )
    else:
        bands[lesion] = 3
        distance_summary = dict(
            status="ventricles_unavailable",
            threshold_mm=float(ventricle_distance_mm),
            within_band_volume_ml=None,
            beyond_band_volume_ml=None,
        )
    cc, count = ndi.label(lesion, ndi.generate_binary_structure(3, 3))
    clusters = []
    cluster_at_lesions = cc[lesion]
    labels_at_lesions = mapped[lesion]
    # Group once instead of scanning the entire lesion mask for each cluster.
    # Stable ordering retains the original inside-cluster review-point tie break.
    order = np.argsort(cluster_at_lesions, kind="stable")
    cluster_sizes = np.bincount(cluster_at_lesions, minlength=count + 1)
    ends = np.cumsum(cluster_sizes)
    starts = np.r_[0, ends[:-1]]
    for k in range(1, count + 1):
        selected = order[starts[k] : ends[k]]
        n = len(selected)
        center = world_flair[selected].mean(axis=0)
        point = world_flair[selected][
            np.argmin(np.sum((world_flair[selected] - center) ** 2, axis=1))
        ]
        labels, counts = np.unique(labels_at_lesions[selected], return_counts=True)
        clusters.append(
            dict(
                cluster_id=k,
                voxels=n,
                volume_ml=n * ml,
                review_point_FLAIR_RAS_mm=point.tolist(),
                review_point_T1_RAS_mm=nib.affines.apply_affine(
                    np.linalg.inv(transform), point
                ).tolist(),
                regions=[
                    dict(id=int(i), voxels=int(c), volume_ml=int(c) * ml)
                    for i, c in zip(labels, counts)
                ],
                minimum_ventricle_distance_mm=float(distances[selected].min())
                if distances is not None
                else None,
            )
        )
    territory_rows = None
    if territories is not None:
        territories = checked_labels(territories, t1)
        territory_image = t1.__class__(
            territories.astype(np.uint16), t1.affine, header.copy()
        )
        copy_geometry_header(territory_image, t1)
        territory_map, _ = map_labels(territories, territory_image, flair, transform)
        territory_rows = distribution(territory_map)
    rows = distribution(mapped)
    if sum(r["voxels"] for r in rows) != int(lesion.sum()):
        raise RuntimeError("Regional counts failed native lesion conservation")
    if sum(r["voxels"] for r in clusters) != int(lesion.sum()):
        raise RuntimeError("Cluster counts failed native lesion conservation")
    result = dict(
        status="measured",
        measurement_space="Original FLAIR grid",
        native_lesion_voxels=int(lesion.sum()),
        native_lesion_volume_ml=int(lesion.sum()) * ml,
        voxel_volume_ml=ml,
        regions=rows,
        WM_nearest_cortex_territories=territory_rows,
        lateral_ventricle_distance=distance_summary,
        clusters=sorted(clusters, key=lambda r: (-r["voxels"], r["cluster_id"])),
        cluster_connectivity=26,
        cluster_count_is_not_a_clinical_lesion_count=True,
        region_mapping=audit,
        native_lesion_mask_changed=False,
        lesions_clipped_to_WM=False,
        FastSurfer_label_77_is_not_used_as_FLAIR_WMH=True,
        anatomical_registration_review="required",
        anatomical_accuracy_established=False,
    )
    return result, mapped, bands


def write_csv(path, rows, fields):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row.get(key) for key in fields} for row in rows)


def write_region_reports(output, volumes, quality, wmh, territories_audit):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for name, value in [
        ("region_volumes", volumes),
        ("region_quality", quality),
        ("WMH_locations", wmh),
        ("WM_territories_method", territories_audit),
    ]:
        json_write(output / (name + ".json"), value)
    write_csv(
        output / "region_volumes.csv",
        volumes["regions"],
        [
            "id",
            "name",
            "hemisphere",
            "voxels",
            "volume_ml",
            "volume_mm3",
            "percent_of_parcellated_volume",
        ],
    )
    write_csv(
        output / "bilateral_volumes.csv",
        volumes["bilateral"],
        [
            "name",
            "left_id",
            "right_id",
            "left_volume_ml",
            "right_volume_ml",
            "total_volume_ml",
            "left_minus_right_ml",
            "asymmetry_percent",
        ],
    )
    write_csv(
        output / "WMH_by_region.csv",
        wmh.get("regions") or [],
        [
            "id",
            "name",
            "hemisphere",
            "voxels",
            "volume_ml",
            "percent_of_all_lesion_candidates",
        ],
    )
    write_csv(
        output / "WMH_by_nearest_cortex.csv",
        wmh.get("WM_nearest_cortex_territories") or [],
        [
            "id",
            "name",
            "hemisphere",
            "voxels",
            "volume_ml",
            "percent_of_all_lesion_candidates",
        ],
    )
    clusters = []
    for row in wmh.get("clusters", []):
        value = {
            key: row[key]
            for key in [
                "cluster_id",
                "voxels",
                "volume_ml",
                "minimum_ventricle_distance_mm",
            ]
        }
        for space in ["FLAIR", "T1"]:
            for axis, number in zip("RAS", row["review_point_" + space + "_RAS_mm"]):
                value[space + "_" + axis + "_mm"] = number
        clusters.append(value)
    write_csv(
        output / "WMH_clusters.csv",
        clusters,
        [
            "cluster_id",
            "voxels",
            "volume_ml",
            "minimum_ventricle_distance_mm",
            "FLAIR_R_mm",
            "FLAIR_A_mm",
            "FLAIR_S_mm",
            "T1_R_mm",
            "T1_A_mm",
            "T1_S_mm",
        ],
    )
