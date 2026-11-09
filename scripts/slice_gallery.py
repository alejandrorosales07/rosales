"""Create exhaustive native-voxel axial review sheets; no anatomical correctness verdict."""

from pathlib import Path
import argparse, json, os, tempfile
import numpy as np, nibabel as nib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from uniform_tissue_workbench.core import verify_case, json_write, sha256
from uniform_tissue_workbench.predict import verify_prediction
from uniform_tissue_workbench.scene import update_prediction_after_scene


def make_gallery(directory):
    directory = Path(directory).resolve()
    verify_prediction(directory)
    root = directory / "review_case"
    case = verify_case(root)
    target = root / "review/all_axial_slices"
    if target.exists():
        if (target / "index.json").is_file():
            return json.loads((target / "index.json").read_text())
        raise FileExistsError("Partial review gallery exists")
    mri = nib.load(root / case["artifacts"]["MRI"])
    raw = np.asanyarray(mri.dataobj)
    labels = np.asarray(nib.load(root / case["artifacts"]["tissue_labels"]).dataobj)
    uniform = np.asarray(
        nib.load(root / case["artifacts"]["Uniform"]).dataobj, dtype=bool
    )
    low = np.asarray(
        nib.load(root / case["artifacts"]["low_confidence"]).dataobj, dtype=bool
    )
    orientation = nib.orientations.ornt_transform(
        nib.orientations.io_orientation(mri.affine),
        nib.orientations.axcodes2ornt(("R", "A", "S")),
    )
    arrays = [
        nib.orientations.apply_orientation(a, orientation)
        for a in [raw, labels, uniform, low]
    ]
    data, lab, u, uncertain = arrays
    aff = mri.affine @ nib.orientations.inv_ornt_aff(orientation, mri.shape)
    spacing = nib.affines.voxel_sizes(aff)
    schema = case["schema"]["labels"]
    palette = np.zeros((max(r["id"] for r in schema) + 1, 4))
    for row in schema:
        palette[row["id"]] = row.get("display_rgba", row["rgba"])
        palette[row["id"], 3] = 0.34
    signal = data[u]
    vmin, vmax = np.percentile(signal, [1, 99])
    rows = []
    sheets = []
    totals = np.zeros(len(palette), np.int64)
    handles = [
        Patch(
            facecolor=r.get("display_rgba", r["rgba"]),
            label=str(r["id"]) + " " + r["name"].replace("_", " "),
        )
        for r in schema
    ]
    for k in range(data.shape[2]):
        counts = np.bincount(lab[:, :, k].ravel().astype(int), minlength=len(palette))
        totals += counts
        rows.append(
            dict(
                slice_index=k,
                class_voxels=counts.tolist(),
                low_confidence_voxels=int(uncertain[:, :, k].sum()),
                labelled_outside_uniform_voxels=int(
                    ((lab[:, :, k] > 0) & ~u[:, :, k]).sum()
                ),
                unlabelled_inside_uniform_voxels=int(
                    ((lab[:, :, k] == 0) & u[:, :, k]).sum()
                ),
                center_RAS_mm=nib.affines.apply_affine(
                    aff, [(data.shape[0] - 1) / 2, (data.shape[1] - 1) / 2, k]
                ).tolist(),
            )
        )
    np.testing.assert_array_equal(
        totals, np.bincount(labels.ravel().astype(int), minlength=len(palette))
    )
    with tempfile.TemporaryDirectory(
        prefix=".slices-stage-", dir=root / "review"
    ) as temp:
        stage = Path(temp) / "complete"
        stage.mkdir()
        for first in range(0, data.shape[2], 16):
            fig, axes = plt.subplots(4, 4, figsize=(12, 15))
            for index, ax in enumerate(axes.ravel()):
                k = first + index
                ax.axis("off")
                if k >= data.shape[2]:
                    continue
                image = data[:, :, k].T
                sl = lab[:, :, k].T
                head = u[:, :, k].T
                ax.imshow(
                    image,
                    cmap="gray",
                    origin="lower",
                    vmin=vmin,
                    vmax=vmax,
                    interpolation="nearest",
                    aspect=spacing[1] / spacing[0],
                )
                ax.imshow(
                    palette[sl],
                    origin="lower",
                    interpolation="nearest",
                    aspect=spacing[1] / spacing[0],
                )
                if head.any() and not head.all():
                    ax.contour(head, levels=[0.5], colors=["#00d9df"], linewidths=0.35)
                ax.set_title(
                    str(k).zfill(3)
                    + " | low confidence "
                    + str(rows[k]["low_confidence_voxels"]),
                    fontsize=8,
                )
                ax.text(
                    0.03, 0.5, "L", transform=ax.transAxes, color="white", fontsize=7
                )
                ax.text(
                    0.96, 0.5, "R", transform=ax.transAxes, color="white", fontsize=7
                )
            fig.suptitle(
                case["case_name"] + " | Predicted tissues; cyan Uniform | No smoothing",
                fontsize=13,
            )
            fig.legend(
                handles=handles,
                loc="lower center",
                ncol=4,
                fontsize=7,
                frameon=False,
                bbox_to_anchor=(0.5, 0.012),
            )
            fig.text(
                0.5,
                0.002,
                "Reoriented native planes, no resampling. Scores uncalibrated. Anatomical review pending.",
                ha="center",
                fontsize=8,
            )
            fig.tight_layout(rect=[0, 0.065, 1, 0.965])
            name = (
                "slices_"
                + str(first).zfill(3)
                + "_"
                + str(min(first + 15, data.shape[2] - 1)).zfill(3)
                + ".png"
            )
            fig.savefig(stage / name, dpi=120)
            plt.close(fig)
            sheets.append(name)
        index = dict(
            case_name=case["case_name"],
            role="All native voxel positions represented in axial contact sheets; not a correctness verdict",
            smoothing=False,
            interpolation="nearest display; axis permutation/reflection only",
            native_voxels=int(labels.size),
            all_native_voxels_accounted_for=True,
            display_shape=list(data.shape),
            orientation=orientation.tolist(),
            all_slice_class_counts_match_volume=True,
            classes=schema,
            sheets=sheets,
            slices=rows,
        )
        json_write(stage / "index.json", index)
        os.rename(stage, target)
    for path in target.iterdir():
        case["sha256"][path.relative_to(root).as_posix()] = sha256(path)
    case["artifacts"]["all_axial_review"] = "review/all_axial_slices/index.json"
    json_write(root / "case.json", case)
    update_prediction_after_scene(directory)
    return index


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", type=Path)
    a = p.parse_args()
    m = make_gallery(a.case)
    print(
        json.dumps(
            dict(
                case_name=m["case_name"],
                sheets=len(m["sheets"]),
                all_native_voxels_accounted_for=True,
            )
        )
    )
