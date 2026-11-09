"""Actual MRI/label review figures; interpolation is disabled for label display."""

import numpy as np, nibabel as nib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def render_preview(
    mri, labels, uniform, schema, path, case_name="Head", label_role="reference"
):
    orientation = nib.orientations.ornt_transform(
        nib.orientations.io_orientation(mri.affine),
        nib.orientations.axcodes2ornt(("R", "A", "S")),
    )
    image = nib.orientations.apply_orientation(np.asanyarray(mri.dataobj), orientation)
    labels = nib.orientations.apply_orientation(labels, orientation)
    uniform = nib.orientations.apply_orientation(uniform, orientation)
    affine = mri.affine @ nib.orientations.inv_ornt_aff(orientation, mri.shape)
    steps = nib.affines.voxel_sizes(affine)
    positions = np.argwhere(labels > 0)
    center = np.rint((positions.min(0) + positions.max(0)) / 2).astype(int)
    palette = np.zeros((max(r["id"] for r in schema["labels"]) + 1, 4))
    for row in schema["labels"]:
        palette[row["id"]] = row.get("display_rgba", row["rgba"])
        palette[row["id"], 3] = 0.45
    low, high = np.percentile(image[labels > 0], [1, 99])
    fig, axs = plt.subplots(3, 3, figsize=(12, 11))
    for row, (axis, title) in enumerate(
        [(2, "Axial"), (1, "Coronal"), (0, "Sagittal")]
    ):
        source = np.take(image, center[axis], axis).T
        lab = np.take(labels, center[axis], axis).T
        head = np.take(uniform, center[axis], axis).T
        dimensions = [a for a in range(3) if a != axis]
        aspect = steps[dimensions[1]] / steps[dimensions[0]]
        for col in range(3):
            ax = axs[row, col]
            ax.imshow(
                source,
                cmap="gray",
                origin="lower",
                vmin=low,
                vmax=high,
                interpolation="nearest",
                aspect=aspect,
            )
            ax.axis("off")
            if col == 1:
                ax.imshow(
                    palette[lab], origin="lower", interpolation="nearest", aspect=aspect
                )
            if col == 2:
                if head.any():
                    ax.contour(head, levels=[0.5], colors=["#00d9df"], linewidths=0.8)
                if (lab > 0).any():
                    ax.contour(
                        lab > 0, levels=[0.5], colors=["#ffae42"], linewidths=0.65
                    )
                overlay = np.zeros((*lab.shape, 4))
                overlay[(lab > 0) & ~head] = [1, 0.15, 0.2, 0.75]
                overlay[head & (lab == 0)] = [0.9, 0.5, 0.1, 0.5]
                ax.imshow(
                    overlay, origin="lower", interpolation="nearest", aspect=aspect
                )
            if row == 0:
                ax.set_title(
                    [
                        "Original T1",
                        ("Predicted " if label_role == "prediction" else "Imported ")
                        + str(len(schema["labels"]))
                        + " tissue labels",
                        "Uniform and tissue boundary",
                    ][col],
                    fontsize=11,
                )
            if col == 0:
                ax.text(
                    0.02,
                    0.02,
                    title,
                    transform=ax.transAxes,
                    color="white",
                    fontsize=10,
                )
    fig.suptitle(case_name + " | Cyan: Uniform; orange: tissue boundary", fontsize=15)
    fig.text(
        0.5,
        0.072,
        (
            "Model predictions; anatomical review pending."
            if label_role == "prediction"
            else "Imported reference labels."
        )
        + " Original MRI retained. No smoothing.",
        ha="center",
        fontsize=9,
    )
    from matplotlib.patches import Patch

    fig.legend(
        handles=[
            Patch(
                facecolor=r.get("display_rgba", r["rgba"]),
                label=str(r["id"]) + " " + r["name"].replace("_", " "),
            )
            for r in schema["labels"]
        ],
        loc="lower center",
        ncol=4,
        fontsize=8,
        frameon=False,
        bbox_to_anchor=(0.5, 0.002),
    )
    fig.tight_layout(rect=[0, 0.1, 1, 0.95])
    fig.savefig(path, dpi=150)
    plt.close(fig)
