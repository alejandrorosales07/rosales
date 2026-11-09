"""Explicit physical-space preparation; originals and output native grids stay intact."""

from pathlib import Path
import numpy as np
import nibabel as nib
from scipy import ndimage as ndi
from .core import validate_image, json_write, sha256

RAS_LPS = np.diag([-1.0, -1.0, 1.0, 1.0])


def as_sitk(image, values=None):
    import SimpleITK as sitk

    a = image.affine
    spacing = nib.affines.voxel_sizes(a)
    x = np.asarray(image.dataobj if values is None else values, dtype=np.float32)
    out = sitk.GetImageFromArray(np.transpose(x, (2, 1, 0)).copy())
    out.SetSpacing(tuple(spacing))
    out.SetOrigin(tuple((RAS_LPS @ a)[:3, 3]))
    out.SetDirection(tuple(((RAS_LPS @ a)[:3, :3] / spacing).ravel()))
    return out


def sitk_matrix(transform):
    """Map fixed RAS physical coordinates to moving RAS physical coordinates."""
    origin = np.asarray(transform.TransformPoint((0.0, 0.0, 0.0)))
    a = np.eye(4)
    a[:3, 3] = origin
    a[:3, :3] = np.column_stack(
        [np.asarray(transform.TransformPoint(tuple(v))) - origin for v in np.eye(3)]
    )
    return RAS_LPS @ a @ RAS_LPS


def resample(
    values, source_affine, target_shape, target_affine, fixed_to_moving=None, order=1
):
    t = (
        np.linalg.inv(source_affine)
        @ (np.eye(4) if fixed_to_moving is None else fixed_to_moving)
        @ target_affine
    )
    return ndi.affine_transform(
        values,
        t[:3, :3],
        offset=t[:3, 3],
        output_shape=tuple(target_shape),
        order=order,
        mode="constant",
        cval=0,
        prefilter=False,
    )


def n4_correct(image, mask=None, threads=4):
    import SimpleITK as sitk

    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(threads)
    values = validate_image(image).astype(np.float32)
    itk = as_sitk(image, values)
    if mask is None:
        mask_itk = sitk.OtsuThreshold(itk, 0, 1, 200)
    else:
        mask_itk = sitk.Cast(
            as_sitk(image, np.asarray(mask, dtype=np.float32)), sitk.sitkUInt8
        )
    # N4 requires positive intensities in its fitting mask. Background stays zero.
    positive = sitk.Cast(itk > 0, sitk.sitkUInt8)
    mask_itk = mask_itk * positive
    if int(sitk.GetArrayViewFromImage(mask_itk).sum()) < 100:
        raise ValueError("Insufficient positive tissue for bias correction")
    corrector = sitk.N4BiasFieldCorrectionImageFilter()
    corrector.SetMaximumNumberOfIterations([50, 50, 30])
    small = sitk.Shrink(itk, [2] * 3)
    small_mask = sitk.Shrink(mask_itk, [2] * 3)
    corrector.Execute(small, small_mask)
    bias = corrector.GetLogBiasFieldAsImage(itk)
    corrected = itk / sitk.Exp(bias)
    result = np.transpose(sitk.GetArrayFromImage(corrected), (2, 1, 0)).copy()
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite bias correction")
    return result


def rigid_registration(fixed, moving, fixed_values=None, moving_values=None, threads=4):
    import SimpleITK as sitk

    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(threads)
    f = as_sitk(fixed, fixed_values)
    m = as_sitk(moving, moving_values)
    initial = sitk.CenteredTransformInitializer(
        f, m, sitk.Euler3DTransform(), sitk.CenteredTransformInitializerFilter.GEOMETRY
    )
    r = sitk.ImageRegistrationMethod()
    r.SetMetricAsMattesMutualInformation(50)
    r.SetMetricSamplingStrategy(r.RANDOM)
    r.SetMetricSamplingPercentage(0.15, 42)
    r.SetInterpolator(sitk.sitkLinear)
    r.SetShrinkFactorsPerLevel([4, 2, 1])
    r.SetSmoothingSigmasPerLevel([2, 1, 0])
    r.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    r.SetOptimizerAsGradientDescent(
        learningRate=1.0,
        numberOfIterations=150,
        convergenceMinimumValue=1e-6,
        convergenceWindowSize=15,
    )
    r.SetOptimizerScalesFromPhysicalShift()
    r.SetInitialTransform(initial, inPlace=False)
    result = r.Execute(f, m)
    matrix = sitk_matrix(result)
    if not np.isfinite(matrix).all() or not np.allclose(
        np.linalg.det(matrix[:3, :3]), 1.0, atol=1e-5
    ):
        raise ValueError("Invalid rigid registration")
    return matrix, dict(
        fixed_RAS_to_moving_RAS=matrix.tolist(),
        metric="Mattes mutual information",
        metric_value=float(r.GetMetricValue()),
        stop_condition=r.GetOptimizerStopConditionDescription(),
        sampling_seed=42,
        optimization_uses_temporary_multiscale_images=True,
        output_mask_smoothing=False,
        anatomical_registration_review="required",
    )


def model_grid(image, uniform, shape=(256, 256, 256)):
    """One-mm RAS cube; refuse silent anatomical cropping or implicit scaling."""
    indexes = np.column_stack(np.nonzero(uniform))
    if not len(indexes):
        raise ValueError("Empty Uniform")
    world = nib.affines.apply_affine(image.affine, indexes)
    lower, upper = world.min(0), world.max(0)
    if np.any(upper - lower > np.array(shape) - 5):
        raise ValueError(
            "Uniform does not fit the 256-mm model field of view with margin; review acquisition coverage"
        )
    a = np.eye(4)
    a[:3, 3] = (lower + upper) / 2 - (np.array(shape) - 1) / 2
    return a, dict(
        shape=list(shape),
        affine_RAS=a.tolist(),
        spacing_mm=[1.0, 1.0, 1.0],
        Uniform_bounds_RAS_mm=[lower.tolist(), upper.tolist()],
        anatomical_cropping=False,
        model_scaling=False,
    )


def normalize_head(values, mask):
    inside = np.asarray(values)[mask & (values > 0)]
    if len(inside) < 100:
        raise ValueError("Insufficient head intensities")
    low, high = np.percentile(inside, [0.5, 99.5])
    if high <= low:
        raise ValueError("Insufficient head intensity variation")
    x = np.clip((values - low) / (high - low), 0, 0.99).astype(np.float32)
    x[~mask] = 0
    return x, dict(
        percentiles=[0.5, 99.5],
        low=float(low),
        high=float(high),
        range=[0.0, 0.99],
        outside_Uniform_zero=True,
        exact_author_preprocessing_equivalence_established=False,
    )


def prepare(t1_path, t2_path, uniform_path, output, threads=4, progress=None):
    from .grid import save_native_scalar

    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    t1 = nib.load(t1_path)
    t2 = nib.load(t2_path)
    validate_image(t1)
    validate_image(t2)
    uimg = nib.load(uniform_path)
    validate_image(uimg, label=True)
    if uimg.shape != t1.shape or not np.array_equal(uimg.affine, t1.affine):
        raise ValueError("Uniform must share exact T1 grid")
    u = np.asarray(uimg.dataobj, dtype=bool)
    if progress:
        progress(dict(stage="N4_T1"))
    x = n4_correct(t1, u, threads)
    save_native_scalar(x, t1, out / "T1_N4.nii.gz")
    if progress:
        progress(dict(stage="N4_T2"))
    y = n4_correct(t2, None, threads)
    if progress:
        progress(dict(stage="register_T2_to_T1"))
    transform, registration = rigid_registration(t1, t2, x, y, threads)
    aligned = resample(y, t2.affine, t1.shape, t1.affine, transform)
    save_native_scalar(aligned, t1, out / "T2_on_T1.nii.gz")
    a, grid = model_grid(t1, u)
    mask = resample(u.astype(np.uint8), t1.affine, (256,) * 3, a, order=0).astype(bool)
    xx = resample(x, t1.affine, (256,) * 3, a)
    yy = resample(y, t2.affine, (256,) * 3, a, transform)
    xx, norm1 = normalize_head(xx, mask)
    yy, norm2 = normalize_head(yy, mask)
    from .harmonize import harmonize

    xx, harm1 = harmonize(xx, mask, "T1")
    yy, harm2 = harmonize(yy, mask, "T2")
    for name, v in [
        ("T1_model", xx),
        ("T2_model", yy),
        ("Uniform_model", mask.astype(np.uint8)),
    ]:
        im = nib.Nifti1Image(v, a)
        im.header.set_xyzt_units("mm")
        im.set_qform(a, 1)
        im.set_sform(a, 1)
        nib.save(im, out / (name + ".nii.gz"))
    audit = dict(
        registration=registration,
        model_grid=grid,
        T1_normalization=norm1,
        T2_normalization=norm2,
        T1_harmonization=harm1,
        T2_harmonization=harm2,
        N4=dict(iterations=[50, 50, 30], shrink=2, working_copies_only=True),
        interpolation="Linear MRI; nearest-neighbor masks; no added mask smoothing",
        source_MRI_bytes_preserved=True,
    )
    json_write(out / "preprocessing.json", audit)
    json_write(
        out / "inputs.json",
        dict(
            source_sha256={
                "T1": sha256(t1_path),
                "T2": sha256(t2_path),
                "Uniform": sha256(uniform_path),
            },
            model_sha256={
                k: sha256(out / (k + ".nii.gz")) for k in ["T1_model", "T2_model"]
            },
            preprocessing_sha256=sha256(out / "preprocessing.json"),
        ),
    )
    return audit
