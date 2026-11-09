"""Render native MRI review figures from actual maps; does not edit any image."""

from pathlib import Path
import argparse, json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np


def canonical(path):
    image = nib.as_closest_canonical(nib.load(path))
    return np.asarray(image.dataobj), nib.affines.voxel_sizes(image.affine)


def rgba(values, definitions, opacity=0.45):
    colours = np.zeros(
        (max(int(values.max()), max(r["id"] for r in definitions)) + 1, 4), np.float32
    )
    for row in definitions:
        colours[row["id"]] = row.get("display_rgba", row["rgba"])
    colours[:, 3] *= opacity
    return colours[values.astype(int)]


def make_figure(root, output):
    report = json.loads((root / "review.json").read_text())
    region = report["regions"]

    def load(key):
        return canonical(root / "volumes" / (key + ".nii.gz"))[0]

    t1, spacing = canonical(root / "volumes/T1.nii.gz")
    regions = load("regions")
    tissues = load("tissues")
    issue = load("region_disagreement")
    uniform = load("Uniform")
    bounds = np.argwhere(uniform > 0)
    lo = np.maximum(0, bounds.min(axis=0) - np.ceil(8 / spacing).astype(int))
    hi = np.minimum(t1.shape, bounds.max(axis=0) + np.ceil(8 / spacing).astype(int) + 1)
    slices = tuple(slice(a, b) for a, b in zip(lo, hi))
    t1, regions, tissues, issue = [a[slices] for a in [t1, regions, tissues, issue]]
    centers = np.rint(np.argwhere(regions > 0).mean(axis=0)).astype(int)
    low, high = np.percentile(t1[t1 > 0], [2, 99.5])
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 9), facecolor="#12191f")
    fig.subplots_adjust(top=0.88, bottom=0.12, wspace=0.035, hspace=0.16)
    for j, (axis, name, aspect) in enumerate(
        [
            (2, "Axial", spacing[1] / spacing[0]),
            (1, "Coronal", spacing[2] / spacing[0]),
            (0, "Sagittal", spacing[2] / spacing[1]),
        ]
    ):
        gray = np.rot90(np.take(t1, centers[axis], axis=axis))
        for i, (labels, definitions) in enumerate(
            [
                (regions, region["schema"]["labels"]),
                (tissues, report["schema"]["labels"]),
            ]
        ):
            ax = axes[i, j]
            ax.set_facecolor("black")
            ax.imshow(
                gray,
                cmap="gray",
                vmin=low,
                vmax=high,
                interpolation="nearest",
                aspect=aspect,
            )
            ax.imshow(
                rgba(np.rot90(np.take(labels, centers[axis], axis=axis)), definitions),
                interpolation="nearest",
                aspect=aspect,
            )
            if i:
                marked = np.rot90(np.take(issue, centers[axis], axis=axis))
                if marked.any() and not marked.all():
                    ax.contour(
                        marked, levels=[0.5], colors=["#ff8b2d"], linewidths=0.65
                    )
            ax.set_axis_off()
            ax.set_title(
                name
                + (
                    " · anatomical regions"
                    if i == 0
                    else " · original tissues / review flags"
                ),
                color="#eef4f6",
                fontsize=10,
            )
    volume = region["volumes"]["summary"]["total_parcellated_volume_ml"]
    wmh = region["WMH_locations"]
    burden = (
        f"Native FLAIR candidates: {wmh['native_lesion_volume_ml']:.3f} mL"
        if report["FLAIR_available"]
        else "FLAIR not supplied; WMH not measured"
    )
    fig.suptitle(
        f"{report['case_name']}  |  Auto Uniform 0.16.0\n95 declared region labels · {volume:.3f} mL parcellated volume · {burden}",
        color="white",
        fontsize=13,
        y=0.97,
    )
    fig.text(
        0.04,
        0.052,
        "Actual native voxel slices, axis-permuted for display without resampling. Label colours follow the supplied schemas.\nOrange contours mark disagreement with independent brain support; original tissue labels remain unchanged.\nModel predictions require anatomical review. These images do not establish accuracy or clinical validity.",
        color="#bbc8d1",
        fontsize=9,
        linespacing=1.6,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    make_figure(args.review, args.output)


if __name__ == "__main__":
    main()
