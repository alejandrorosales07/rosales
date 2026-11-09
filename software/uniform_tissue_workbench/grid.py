"""Explicit model-grid preparation and native-grid restoration."""

from pathlib import Path
import math, os, tempfile
import numpy as np, nibabel as nib
from nibabel.processing import resample_to_output
from scipy import ndimage as ndi
from .core import validate_image, corners, forms_equal, copy_geometry_header

MAX_MODEL_VOXELS = 25000000


def normalize(values, policy="percentile"):
    x = np.asarray(values, dtype=np.float32)
    if policy not in ["percentile", "fixed255"]:
        raise ValueError("Unknown normalization policy")
    if not np.isfinite(x).all():
        raise ValueError("Finite MRI required")
    low, high = (
        (0.0, 255.0)
        if policy == "fixed255"
        else tuple(float(v) for v in np.percentile(x, [5, 95]))
    )
    if high - low <= np.finfo(np.float32).eps * max(1.0, abs(high)):
        raise ValueError("MRI has insufficient intensity variation")
    result = np.ascontiguousarray(
        np.clip((x - low) / (high - low), 0.0, 1.0), dtype=np.float32
    )
    return result, dict(
        policy=policy,
        low=low,
        high=high,
        percentiles=[5, 95] if policy == "percentile" else None,
        clipped_fraction=float(np.count_nonzero((x < low) | (x > high)) / x.size),
        input_min=float(x.min()),
        input_max=float(x.max()),
        policy_status="Explicit adapter preprocessing; not a separately validated GRACE protocol",
    )


def prepare_grid(image, policy="percentile", max_voxels=MAX_MODEL_VOXELS):
    raw = validate_image(image)
    world = nib.affines.apply_affine(image.affine, corners(image.shape))
    shape = np.ceil(world.max(0) - world.min(0)).astype(np.int64) + 1
    if np.any(shape < 1) or math.prod(int(n) for n in shape) > max_voxels:
        raise ValueError("Model field of view exceeds voxel budget")
    values, normalization = normalize(raw, policy)
    working = nib.Nifti1Image(values, image.affine)
    working.header.set_xyzt_units("mm")
    grid = resample_to_output(
        working, voxel_sizes=(1.0,) * 3, order=1, mode="constant", cval=0.0
    )
    data = np.ascontiguousarray(grid.dataobj, dtype=np.float32)
    if (
        data.size > max_voxels
        or not np.isfinite(data).all()
        or data.min() < -1e-6
        or data.max() > 1.0 + 1e-6
    ):
        raise ValueError("Invalid or excessive model grid")
    audit = dict(
        source_shape=list(image.shape),
        source_affine=image.affine.tolist(),
        model_shape=list(grid.shape),
        model_affine=grid.affine.tolist(),
        model_axis_codes=list(nib.aff2axcodes(grid.affine)),
        model_spacing_mm=[1.0] * 3,
        model_input_interpolation="Linear, without antialias or smoothing filter",
        original_MRI_resampled=False,
        temporary_model_input_resampled=True,
        normalization=normalization,
        native_to_model_voxel=(np.linalg.inv(grid.affine) @ image.affine).tolist(),
    )
    return data, grid.affine, audit


def restore_native(values, model_affine, image):
    values = np.asarray(values)
    if values.ndim != 3 or not np.isfinite(values).all():
        raise ValueError("Finite 3D output required")
    t = np.linalg.inv(model_affine) @ image.affine
    return np.ascontiguousarray(
        ndi.affine_transform(
            values,
            t[:3, :3],
            offset=t[:3, 3],
            output_shape=image.shape,
            order=0,
            mode="nearest",
            prefilter=False,
        )
    )


def save_native_scalar(values, image, path):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    if values.shape != image.shape or not np.isfinite(values).all():
        raise ValueError("Finite scalar map on native grid required")
    header = image.header.copy()
    header.set_data_dtype(np.float32)
    header.set_slope_inter(1.0, 0.0)
    header.set_intent("none")
    out = image.__class__(values.astype(np.float32), image.affine, header)
    copy_geometry_header(out, image)
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        stage = Path(folder) / path.name
        nib.save(out, stage)
        check = nib.load(stage)
        if (
            not forms_equal(check, image)
            or not np.array_equal(check.affine, image.affine)
            or not np.array_equal(np.asarray(check.dataobj), values.astype(np.float32))
        ):
            raise ValueError("Native scalar-map roundtrip failed")
        os.link(stage, path)
