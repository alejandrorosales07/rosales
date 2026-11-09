"""Frozen native FLAIR/LST burden against the final tissue predictions."""

from pathlib import Path
import json
import numpy as np
import nibabel as nib
from scipy import ndimage as ndi
from .core import validate_image, sha256, forms_equal
from .quantify import lesion_volumes, lesion_tissue_overlap


def summarize(root, labels, original, uniform, image, schema, changes):
    root = Path(root)
    source = root / "source"
    flair = source / "FLAIR.nii.gz"
    native = source / "WMH_native_FLAIR.nii.gz"
    mapped = source / "WMH_on_T1.nii.gz"
    if not native.is_file() and not mapped.is_file():
        return dict(
            status="not_available",
            FLAIR_available=flair.is_file(),
            native_candidate_volume_ml=None,
            missing_lesion_data_is_not_zero_burden=True,
            new_model_inference=False,
        ), None
    if not all(v.is_file() for v in [flair, native, mapped]):
        raise ValueError("Both native FLAIR and mapped T1 lesion masks required")
    ni = nib.load(native)
    fi = nib.load(flair)
    mi = nib.load(mapped)
    a = validate_image(ni, label=True)
    w = validate_image(mi, label=True)
    if (
        ni.shape != fi.shape
        or not np.array_equal(ni.affine, fi.affine)
        or mi.shape != image.shape
        or not np.array_equal(mi.affine, image.affine)
        or not forms_equal(mi, image)
    ):
        raise ValueError("Native/mapped lesion geometry mismatch")
    if not np.isin(a, [0, 1]).all() or not np.isin(w, [0, 1]).all():
        raise ValueError("Binary frozen lesion masks required")
    frozen = json.loads((root / "evidence/original_review.json").read_text()).get(
        "WMH", {}
    )
    if (
        frozen.get("status") != "measured"
        or not frozen.get("method")
        or frozen.get("probability_threshold") is None
    ):
        raise ValueError("Frozen lesion method/threshold provenance required")
    burden = lesion_volumes(a, fi, frozen["method"], frozen["probability_threshold"])
    if burden["lesion_voxels"] != frozen["lesion_voxels"] or not np.isclose(
        burden["total_lesion_volume_ml"],
        frozen["total_lesion_volume_ml"],
        rtol=1e-12,
        atol=1e-12,
    ):
        raise ValueError("Frozen native lesion burden changed")
    overlap = lesion_tissue_overlap(w, labels, uniform, image, schema)
    protected = w > 0
    if np.any((labels != original) & protected) or np.any((changes > 0) & protected):
        raise ValueError("Protected lesion tissue changed")
    count = int(protected.sum())
    ml = abs(float(np.linalg.det(image.affine[:3, :3]))) / 1000
    if not a.any() and count:
        raise ValueError("Empty native lesions cannot produce mapped candidates")
    native_ml = burden["total_lesion_volume_ml"]
    drift = (count * ml - native_ml) / native_ml if native_ml else None
    cc, n = ndi.label(protected, structure=np.ones((3, 3, 3), dtype=bool))
    clusters = []
    wm = np.isin(labels, schema["groups"]["White matter"])
    u = np.asarray(uniform, dtype=bool)
    for k, box in enumerate(ndi.find_objects(cc), 1):
        local = cc[box] == k
        pos = np.column_stack(np.nonzero(local)) + np.array([v.start for v in box])
        center = pos.mean(0)
        rep = pos[
            np.argmin(np.sum(((pos - center) @ image.affine[:3, :3].T) ** 2, axis=1))
        ]
        clusters.append(
            dict(
                cluster_id=k,
                voxels=len(pos),
                volume_ml=float(len(pos) * ml),
                representative_ijk=rep.tolist(),
                representative_RAS_mm=(image.affine @ np.r_[rep, 1])[:3].tolist(),
                within_predicted_WM_voxels=int(np.count_nonzero(wm[box] & local)),
                outside_Uniform_voxels=int(np.count_nonzero(~u[box] & local)),
                unclassified_tissue_voxels=int(
                    np.count_nonzero(labels[box][local] == 0)
                ),
            )
        )
    clusters.sort(key=lambda row: (-row["voxels"], row["cluster_id"]))
    return dict(
        status="measured",
        FLAIR_available=True,
        method=frozen["method"],
        probability_threshold=frozen["probability_threshold"],
        primary_measurement_space="Original FLAIR grid",
        native_candidate_volume_ml=native_ml,
        native=burden,
        mapped_T1=overlap,
        mapped_T1_clusters=clusters,
        mapped_volume_signed_relative_difference=drift,
        mapping_review_required=bool(
            (drift is not None and abs(drift) > 0.2) or (a.any() and not count)
        ),
        mapping_difference_threshold_is_operational_not_a_clinical_normal_range=True,
        T1_and_FLAIR_voxel_counts_need_not_match_after_nearest_neighbor_mapping=True,
        candidate_masks_changed=False,
        tissue_at_candidate_voxels_unchanged=True,
        lesions_forced_into_WM=False,
        new_model_inference=False,
        new_FLAIR_normalization=False,
        candidates_are_not_confirmed_diagnoses=True,
        sources_sha256={p.name: sha256(p) for p in [flair, native, mapped]},
    ), w.astype(np.uint8)
