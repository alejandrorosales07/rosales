"""Native-voxel comparison figures; orientation reorder only, no interpolation."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from .core import json_write


def make_overview(root, source, prediction, reference, profile, report):
    (root / "review").mkdir(exist_ok=True)
    orientation = nib.orientations.ornt_transform(
        nib.orientations.io_orientation(source.affine),
        nib.orientations.axcodes2ornt(("R", "A", "S")),
    )
    transform = nib.orientations.inv_ornt_aff(orientation, source.shape)
    image = nib.orientations.apply_orientation(np.asarray(source.dataobj), orientation)
    pred = nib.orientations.apply_orientation(prediction, orientation)
    ref = nib.orientations.apply_orientation(reference, orientation)
    signal = image[image > 0]
    low, high = np.percentile(signal, [1, 99]) if signal.size else (0, 1)
    records = []
    for status, filename in [
        ("name_correspondence", "overview.png"),
        ("scope_mismatch", "scope_comparisons.png"),
    ]:
        rows = [r for r in report["tissues"] if r["status"] == status]
        fig, axes = plt.subplots(
            len(rows),
            4,
            figsize=(12, 3.1 * len(rows)),
            facecolor="#11131a",
            squeeze=False,
        )
        for i, row in enumerate(rows):
            rm = np.isin(ref, row["reference_ids"])
            pm = pred == row["prediction_id"]
            areas = rm.sum(axis=(0, 1))
            index = int(np.argmax(areas))
            raw = image[:, :, index].T
            rp = rm[:, :, index].T
            pp = pm[:, :, index].T
            native = nib.affines.apply_affine(
                transform, [(image.shape[0] - 1) / 2, (image.shape[1] - 1) / 2, index]
            )
            source_axis = int(np.flatnonzero(abs(transform[:3, 2]) > 0.5)[0])
            source_index = int(round(native[source_axis]))
            records.append(
                dict(
                    prediction_id=row["prediction_id"],
                    file=filename,
                    reoriented_slice_index=index,
                    source_array_axis=source_axis,
                    source_slice_index=source_index,
                    selection="Largest reference area, closest native axial plane; all voxels retained",
                )
            )
            rgba_ref = np.zeros((*raw.shape, 4))
            rgba_ref[rp] = [0.12, 0.8, 1, 0.55]
            rgba_pred = np.zeros((*raw.shape, 4))
            rgba_pred[pp] = [1, 0.82, 0.1, 0.55]
            rgba_error = np.zeros((*raw.shape, 4))
            rgba_error[pp & ~rp] = [1, 0.2, 0.2, 0.85]
            rgba_error[rp & ~pp] = [0.2, 0.55, 1, 0.85]
            for j in range(4):
                ax = axes[i, j]
                ax.imshow(
                    raw,
                    origin="lower",
                    cmap="gray",
                    vmin=low,
                    vmax=high,
                    interpolation="none",
                )
                ax.axis("off")
                if j == 1:
                    ax.imshow(rgba_ref, origin="lower", interpolation="none")
                if j == 2:
                    ax.imshow(rgba_pred, origin="lower", interpolation="none")
                if j == 3:
                    ax.imshow(rgba_error, origin="lower", interpolation="none")
                if i == 0:
                    ax.set_title(
                        [
                            "Original MRI",
                            "Candidate reference",
                            "Frozen prediction",
                            "Red: prediction only\nBlue: reference only",
                        ][j],
                        color="white",
                        fontsize=11,
                    )
            dice = row["metrics"]["dice"]
            hd = row["metrics"]["HD95_mm"]
            text = (
                f"{row['name'].replace('_', ' ')} | Dice {dice:.3f}"
                if dice is not None
                else row["name"].replace("_", " ")
            )
            if hd is not None:
                text += f" | HD95 {hd:.2f} mm"
            axes[i, 0].text(
                0,
                0,
                text
                + "\nSource axis "
                + str(source_axis)
                + ", slice "
                + str(source_index),
                transform=axes[i, 0].transAxes,
                color="white",
                fontsize=8,
                va="bottom",
                bbox=dict(facecolor="#11131a", alpha=0.8, pad=3),
            )
        title = (
            "Five broad-name tissue correspondences"
            if status == "name_correspondence"
            else "Four comparisons with scope differences"
        )
        fig.suptitle(
            "IXI025 | "
            + title
            + "\nDevelopment reference agreement — no anatomical certification",
            color="white",
            fontsize=14,
            y=0.998,
        )
        fig.text(
            0.5,
            0.006,
            "Native voxels; orientation reordered only. No smoothing. Full-field metrics; displayed slice chosen by largest reference area.",
            ha="center",
            color="#c9ced8",
            fontsize=8,
        )
        fig.tight_layout(rect=(0, 0.015, 1, 0.965))
        fig.savefig(root / "review" / filename, dpi=160, facecolor=fig.get_facecolor())
        plt.close(fig)
    json_write(
        root / "review/figure_slices.json",
        dict(
            slice_selection=records,
            spatial_interpolation=False,
            MRI_modified=False,
            visual_anatomical_review_completed=False,
        ),
    )
