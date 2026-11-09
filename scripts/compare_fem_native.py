"""Compare native fields only at common valid samples, without regridding."""

from pathlib import Path
import argparse
import json
import numpy as np
import nibabel as nib
from uniform_tissue_workbench.core import sha256, json_write


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--reference",
        type=Path,
        required=True,
        help="Reference native/ field directory",
    )
    p.add_argument(
        "--comparison",
        type=Path,
        required=True,
        help="Comparison native/ field directory",
    )
    p.add_argument(
        "--labels", type=Path, required=True, help="Unchanged original tissue labels"
    )
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    label_image = nib.load(a.labels)
    labels = np.asarray(label_image.dataobj)
    fields = []
    valid = []
    hashes = {}
    for name, root in [("reference", a.reference), ("comparison", a.comparison)]:
        for key in ["E_RAS_V_per_m", "field_valid"]:
            path = root / (key + ".nii.gz")
            im = nib.load(path)
            if im.shape[:3] != label_image.shape or not np.array_equal(
                im.affine, label_image.affine
            ):
                raise ValueError(
                    "Exact original grids required; comparison performs no resampling"
                )
            hashes[name + "/" + path.name] = sha256(path)
            values = np.asarray(im.dataobj)
            if key == "E_RAS_V_per_m":
                if values.shape != labels.shape + (1, 3):
                    raise ValueError("RAS NIfTI vector intent layout required")
                fields.append(values[..., 0, :])
            else:
                if values.shape != labels.shape or not np.isin(values, [0, 1]).all():
                    raise ValueError("Binary field validity required")
                valid.append(values > 0)
    summaries = [
        json.loads((root / "field_summary.json").read_text())
        for root in [a.reference, a.comparison]
    ]
    if summaries[0]["brain_source_ids"] != summaries[1]["brain_source_ids"]:
        raise ValueError("Brain definitions differ")
    common = valid[0] & valid[1]
    brain = np.isin(labels, summaries[0]["brain_source_ids"])
    rows = []
    for name, mask in [("All_tissues", labels > 0), ("Brain_tissue_labels", brain)]:
        selected = mask & common
        if not selected.any():
            raise ValueError("No common valid field samples: " + name)
        reference = fields[0][selected].astype(np.float64)
        comparison = fields[1][selected].astype(np.float64)
        if not np.isfinite(reference).all() or not np.isfinite(comparison).all():
            raise ValueError("Nonfinite valid field")
        difference = reference - comparison
        r = np.linalg.norm(reference, axis=1)
        c = np.linalg.norm(comparison, axis=1)
        rows.append(
            dict(
                ROI=name,
                common_voxels=int(selected.sum()),
                source_ROI_voxels=int(mask.sum()),
                common_coverage_fraction=float(selected.sum() / mask.sum()),
                relative_vector_L2_error=float(
                    np.linalg.norm(difference) / max(np.linalg.norm(reference), 1e-30)
                ),
                reference_mean_magnitude_V_per_m=float(r.mean()),
                comparison_mean_magnitude_V_per_m=float(c.mean()),
                mean_absolute_magnitude_difference_V_per_m=float(np.mean(abs(r - c))),
                p95_absolute_magnitude_difference_V_per_m=float(
                    np.percentile(abs(r - c), 95)
                ),
            )
        )
    report = dict(
        method="Identical native grids, same source tissue definitions, intersection of validity masks",
        mesh_convergence_established=False,
        clinical_validation=False,
        source_labels_sha256=sha256(a.labels),
        field_sha256=hashes,
        comparisons=rows,
    )
    json_write(a.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
