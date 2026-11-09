"""Immutable source labels and explicitly derived electrode geometry."""

from pathlib import Path
import json, math
import numpy as np
import nibabel as nib
from scipy import ndimage as ndi
from .core import validate_image, json_write
from .fem_materials import inspect_labels, physical_materials


def load_case(directory):
    root = Path(directory).expanduser().resolve()
    if (root / "regional/regions.json").is_file():
        root = root / "regional"
    if (root / "regions.json").is_file():
        from .regional import verify_regions

        verify_regions(root)
        root = root / "review"
    if (root / "fem_input.json").is_file():
        from .fem_import import verify as verify_input

        report = verify_input(root)
        paths = {k: root / v for k, v in report["volumes"].items()}
        manifest = root / "fem_input.json"
    elif (root / "review.json").is_file():
        from .scene_pipeline import verify_review

        report = verify_review(root)
        paths = {k: root / v for k, v in report["volumes"].items()}
        manifest = root / "review.json"
        for key in paths:
            candidates = [root / "volumes" / (key + ext) for ext in [".nii", ".nii.gz"]]
            candidates = [
                p
                for p in candidates
                if p.is_file() and p.relative_to(root).as_posix() in report["sha256"]
            ]
            if len(candidates) > 1:
                raise ValueError("Ambiguous original NIfTI: " + key)
            if candidates:
                paths[key] = candidates[0]
    elif (root / "pipeline.json").is_file():
        from .pipeline import verify_pipeline

        report = verify_pipeline(root)
        paths = {k: root / v for k, v in report["artifacts"].items()}
        manifest = root / "pipeline.json"
    else:
        raise ValueError("Choose a completed pipeline or extracted participant review")
    for key, path in paths.items():
        if (
            not path.resolve().is_relative_to(root)
            or path.relative_to(root).as_posix() not in report["sha256"]
        ):
            raise ValueError(
                "Source volume is outside its verified case manifest: " + key
            )
    for key in ["T1", "tissues", "Uniform"]:
        if key not in paths or not paths[key].name.lower().endswith(
            (".nii", ".nii.gz")
        ):
            raise ValueError("Verified original " + key + " NIfTI required")
    image = nib.load(paths["T1"])
    seg = nib.load(paths["tissues"])
    u = nib.load(paths["Uniform"])
    validate_image(image)
    values = validate_image(seg, label=True)
    uniform = validate_image(u, label=True)
    if any(
        o.shape != image.shape or not np.array_equal(o.affine, image.affine)
        for o in [seg, u]
    ):
        raise ValueError("FEM inputs must share the exact original T1 grid")
    provenance = {
        name: root / name
        for name in ["DATA_SOURCE.json", "DATA_ATTRIBUTION.txt"]
        if name in report["sha256"]
    }
    return dict(
        root=root,
        report=report,
        paths=paths,
        image=image,
        labels=values,
        uniform=uniform,
        manifest=manifest,
        provenance=provenance,
    )


def check_montage(d):
    if (
        d.get("coordinate_system") != "RAS"
        or d.get("length_unit") != "mm"
        or d.get("current_unit") != "mA"
    ):
        raise ValueError("Explicit RAS, mm and mA montage units required")
    rows = d.get("electrodes", [])
    names = set()
    checked = []
    if not 2 <= len(rows) <= 16:
        raise ValueError("Define 2 to 16 electrodes")
    for r in rows:
        name = r.get("name")
        point = np.asarray(r.get("center_RAS_mm"), float)
        normal = np.asarray(r.get("normal_RAS"), float)
        if (
            not isinstance(name, str)
            or not name.strip()
            or name in names
            or any(c in name for c in "\n\r\0")
        ):
            raise ValueError("Unique electrode names required")
        if (
            point.shape != (3,)
            or normal.shape != (3,)
            or not np.isfinite(point).all()
            or not np.isfinite(normal).all()
            or np.linalg.norm(normal) < 1e-8
        ):
            raise ValueError("Finite electrode centre and normal required")
        values = [
            r.get(k)
            for k in [
                "radius_mm",
                "gel_thickness_mm",
                "electrode_thickness_mm",
                "current_mA",
            ]
        ]
        if any(
            isinstance(x, bool)
            or not isinstance(x, (int, float))
            or not math.isfinite(x)
            for x in values
        ):
            raise ValueError("Finite electrode dimensions and currents required")
        if any(x <= 0 for x in values[:3]) or max(values[:3]) > 80 or values[3] == 0:
            raise ValueError(
                "Positive dimensions up to 80 mm and nonzero currents required"
            )
        names.add(name)
        checked.append(
            dict(
                r,
                normal_RAS=(normal / np.linalg.norm(normal)).tolist(),
                center_RAS_mm=point.tolist(),
            )
        )
    scale = sum(abs(r["current_mA"]) for r in checked)
    if abs(sum(r["current_mA"] for r in checked)) > max(1e-10, scale * 1e-10):
        raise ValueError("Electrode currents must sum to zero")
    return dict(d, electrodes=checked)


def lateral_demo(case, materials):
    a = case["labels"]
    u = case["uniform"].astype(bool)
    image = case["image"]
    brain = np.isin(a, [r["id"] for r in materials["materials"] if r["brain"]])
    skin = [
        r["id"]
        for r in materials["materials"]
        if r["name"].lower() in ["skin", "scalp"]
    ]
    candidates = np.argwhere(np.isin(a, skin) & u & ~ndi.binary_erosion(u))
    if len(candidates) < 20 or not brain.any():
        raise ValueError(
            "Insufficient skin/brain landmarks for lateral engineering demo"
        )
    world = nib.affines.apply_affine(image.affine, candidates)
    center = nib.affines.apply_affine(image.affine, np.argwhere(brain).mean(axis=0))
    target = center.copy()
    target[2] += 20
    rows = []
    for side in [-1, 1]:
        score = (
            ((world[:, 1] - target[1]) / 12) ** 2
            + ((world[:, 2] - target[2]) / 12) ** 2
            + ((world[:, 0] - (center[0] + side * 150)) / 40) ** 2
        )
        score[(world[:, 0] - center[0]) * side < 20] = np.inf
        if not np.isfinite(score).any():
            raise ValueError("Missing lateral scalp landmark")
        point = world[np.argmin(score)]
        rows.append(
            dict(
                name="Left_lateral_demo" if side < 0 else "Right_lateral_demo",
                center_RAS_mm=point.tolist(),
                normal_RAS=[side, 0, 0],
                radius_mm=15,
                gel_thickness_mm=3,
                electrode_thickness_mm=2,
                current_mA=1 if side < 0 else -1,
            )
        )
    return check_montage(
        dict(
            coordinate_system="RAS",
            length_unit="mm",
            current_unit="mA",
            placement="Geometric lateral engineering demo; not fitted F3/F4 or a treatment montage",
            electrodes=rows,
        )
    )


def domain(case, materials, montage, output, *, exploratory=False):
    image = case["image"]
    source = case["labels"]
    uniform = case["uniform"]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    preflight = inspect_labels(
        source, image, materials, uniform, exploratory=exploratory
    )
    montage = check_montage(montage)
    definitions = physical_materials(materials, set(map(int, np.unique(source))) - {0})
    number = len(definitions)
    n = len(montage["electrodes"])
    spacing = nib.affines.voxel_sizes(image.affine)
    padmm = (
        max(
            r["gel_thickness_mm"] + r["electrode_thickness_mm"]
            for r in montage["electrodes"]
        )
        + 4
    )
    padding = np.ceil(padmm / spacing).astype(int)
    lut = np.zeros(max(int(source.max()), 1) + 1, np.uint8)
    for r in definitions:
        lut[r["source_id"]] = r["physical_tag"]
    volume = np.pad(lut[source.astype(int)], [(p, p) for p in padding])
    head = np.pad((uniform > 0) | (source > 0), [(p, p) for p in padding])
    affine = image.affine.copy()
    affine[:3, 3] = nib.affines.apply_affine(image.affine, -padding)
    distance = ndi.distance_transform_edt(~head, sampling=spacing)
    axes = np.ogrid[tuple(slice(0, k) for k in volume.shape)]
    added = []
    skin_ids = [
        r["id"]
        for r in materials["materials"]
        if r["name"].lower() in ["skin", "scalp"]
    ]
    for i, r in enumerate(montage["electrodes"]):
        normal = np.array(r["normal_RAS"])
        center = np.array(r["center_RAS_mm"])
        index = nib.affines.apply_affine(np.linalg.inv(affine), center)
        p = np.rint(
            nib.affines.apply_affine(np.linalg.inv(image.affine), center)
        ).astype(int)
        if (
            np.any(p < 0)
            or np.any(p >= np.array(source.shape))
            or int(source[tuple(p)]) not in skin_ids
        ):
            raise ValueError(
                "Electrode centre must identify a declared skin/scalp voxel: "
                + r["name"]
            )
        offsets = [axes[k] - index[k] for k in range(3)]
        norm2 = sum((offsets[k] * spacing[k]) ** 2 for k in range(3))
        projection = sum(offsets[k] * (affine[:3, k] @ normal) for k in range(3))
        cap = (
            (norm2 - projection**2 <= r["radius_mm"] ** 2)
            & (projection >= -r["radius_mm"] / 2)
            & ~head
        )
        gel = cap & (distance > 0) & (distance <= r["gel_thickness_mm"])
        metal = (
            cap
            & (distance > r["gel_thickness_mm"])
            & (distance <= r["gel_thickness_mm"] + r["electrode_thickness_mm"])
        )
        if np.any((gel | metal) & (volume > 0)):
            raise ValueError("Electrode geometries overlap")
        if min(int(gel.sum()), int(metal.sum())) < 3:
            raise ValueError("Electrode geometry is below native voxel resolution")
        gt = number + i + 1
        mt = number + n + i + 1
        volume[gel] = gt
        volume[metal] = mt
        for kind, tag, sigma in [
            ("gel", gt, materials["gel_conductivity_S_per_m"]),
            ("electrode", mt, materials["electrode_conductivity_S_per_m"]),
        ]:
            definitions.append(
                dict(
                    name=r["name"] + "_" + kind,
                    kind=kind,
                    physical_tag=tag,
                    source_id=None,
                    brain=False,
                    conductivity_S_per_m=sigma,
                    basis="literature",
                    source="https://github.com/andypotatohy/roast",
                )
            )
        added.append(
            dict(
                r,
                physical_tag=mt,
                gel_physical_tag=gt,
                gel_voxels=int(gel.sum()),
                electrode_voxels=int(metal.sum()),
            )
        )
    slices = tuple(slice(p, p + s) for p, s in zip(padding, source.shape))
    inside = volume[slices]
    if not np.array_equal(inside[source > 0], lut[source[source > 0].astype(int)]):
        raise RuntimeError("Electrode construction changed original tissue labels")
    template = image.__class__(volume, affine)
    template.header.set_xyzt_units("mm")
    template.set_qform(affine, 1)
    template.set_sform(affine, 1)
    nib.save(template, output / "working_domain.nii.gz")
    audit = dict(
        preflight,
        padding_voxels=padding.tolist(),
        working_shape=list(volume.shape),
        working_affine_RAS_mm=affine.tolist(),
        material_definitions=definitions,
        electrodes=added,
        declared_tissue_count=len(materials["materials"]),
        present_tissue_count=number,
        original_nonzero_labels_preserved=True,
        source_spatial_resampling=False,
        native_label_changes_from_electrodes=0,
        montage=montage,
    )
    json_write(output / "domain.json", audit)
    return volume, affine, definitions, added, audit
