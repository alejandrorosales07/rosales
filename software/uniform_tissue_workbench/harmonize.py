"""MRI intensity harmonization on working model inputs; no spatial filtering."""

from pathlib import Path
import json
import numpy as np
from .core import sha256

PROFILE = Path(__file__).resolve().parent / "intensity_profile.json"


def central_roi(mask, bounds):
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 3 or not mask.any():
        raise ValueError("Nonempty head mask required")
    # Bounding extents without allocating a full three-coordinate int64 grid.
    limits = []
    for axis in range(3):
        occupied = np.flatnonzero(
            np.any(mask, axis=tuple(k for k in range(3) if k != axis))
        )
        limits.append((int(occupied[0]), int(occupied[-1])))
    roi = mask.copy()
    for axis, ((lower, upper), (lo, hi)) in enumerate(zip(bounds, limits)):
        if not 0 <= lower < upper <= 1:
            raise ValueError("Invalid ROI fractions")
        coords = np.arange(mask.shape[axis]).reshape(
            tuple(mask.shape[axis] if k == axis else 1 for k in range(3))
        )
        roi &= (coords >= lo + lower * (hi - lo)) & (coords <= lo + upper * (hi - lo))
    return roi


def harmonize(values, mask, modality, profile=None):
    profile = json.loads(PROFILE.read_text()) if profile is None else profile
    values = np.asarray(values, dtype=np.float32)
    mask = np.asarray(mask, dtype=bool)
    if (
        values.shape != mask.shape
        or not np.isfinite(values).all()
        or values.min() < 0
        or values.max() > 1
        or modality not in ["T1", "T2"]
    ):
        raise ValueError("Normalized model MRI and matching head mask required")
    roi = central_roi(mask, profile["ROI_relative_bounds"])
    samples = values[roi & (values > 0)]
    if len(samples) < 1000:
        raise ValueError(
            "Insufficient central-head support for intensity harmonization"
        )
    q = np.asarray(profile["percentiles"], float)
    target = np.asarray(profile[modality], float)
    if (
        q.ndim != 1
        or q.shape != target.shape
        or not (np.diff(q) > 0).all()
        or not (np.diff(target) >= 0).all()
        or target.min() < 0
        or target.max() > 1
    ):
        raise ValueError("Invalid intensity profile")
    source = np.percentile(samples, q)
    if source[-1] - source[0] < 0.02:
        raise ValueError("Central MRI contrast is insufficient for harmonization")
    # Author float32 0.99 is 0.9900000095 in JSON. Remove that representation
    # overshoot before adding the explicit upper endpoint.
    source = np.r_[0.0, source, 1.0]
    target = np.r_[0.0, np.minimum(target, 0.99), 0.99]
    # Coincident percentile landmarks may occur in quantized MRI; retain their
    # last target deterministically. Reject any nonmonotone transfer function.
    keep = np.r_[np.diff(source) > 1e-7, True]
    source = source[keep]
    target = target[keep]
    if len(source) < 4 or (np.diff(target) < 0).any():
        raise ValueError("Invalid intensity transfer function")
    result = np.interp(values, source, target).astype(np.float32)
    result[~mask] = 0
    audit = dict(
        policy="Central-head percentile landmark transfer",
        profile_id=profile["profile_id"],
        profile_sha256=sha256(PROFILE),
        source_landmarks=source.tolist(),
        target_landmarks=target.tolist(),
        ROI_voxels=int(roi.sum()),
        positive_ROI_samples=len(samples),
        modality=modality,
        training_population_calibration=False,
        reference_type=profile["reference_type"],
        tissue_labels_used=False,
        spatial_filtering=False,
        source_MRI_changed=False,
        interpretation="Single author-demo intensity reference; model-input harmonization is an experimental adapter policy, not proof of tissue accuracy",
    )
    return result, audit
