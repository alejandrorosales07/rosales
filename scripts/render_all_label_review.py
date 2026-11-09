"""Native tissue review figures; representative slices, never label smoothing."""

from pathlib import Path
import sys, json, textwrap
import numpy as np, nibabel as nib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap


def main():
    root = Path(sys.argv[1])
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    load = lambda p: np.asarray(nib.load(root / p).dataobj)
    t1 = load("source/T1.nii.gz")
    t2 = load("source/T2_on_T1.nii.gz")
    new = load("tissues_revised.nii.gz")
    flags = load("all_label_flags.nii.gz")
    old = (
        load("evidence/previous_tissues.nii.gz")
        if (root / "evidence/previous_tissues.nii.gz").is_file()
        else load("source/tissues.nii.gz")
    )
    schema = json.loads((root / "schema.json").read_text())
    review = json.loads((root / "all_label_review.json").read_text())
    colors = {r["id"]: r["rgba"] for r in schema["labels"]}
    limits = [float(np.percentile(v[v > 0], 99.5)) for v in [t1, t2]]
    coverage = []
    overview, axes = plt.subplots(4, 4, figsize=(15, 16), facecolor="#0c1119")

    def draw(ax, image, mask, limit, color, title):
        ax.imshow(image, cmap="gray", vmin=0, vmax=limit, interpolation="nearest")
        ax.imshow(
            np.ma.masked_where(~mask, np.ones(mask.shape)),
            cmap=ListedColormap([color]),
            vmin=0,
            vmax=1,
            alpha=0.4,
            interpolation="nearest",
        )
        ax.set_title(title, color="#e6edf4", fontsize=10)
        ax.axis("off")

    for tile, row in enumerate(review["labels"]):
        k = row["id"]
        mask = new == k
        priority = mask & ((flags & (4 | 8 | 16 | 1024 | 4096 | 8192)) > 0)
        selected = []
        fig, panels = plt.subplots(3, 3, figsize=(13, 13), facecolor="#0c1119")
        for col, axis in enumerate([2, 1, 0]):
            other = tuple(i for i in range(3) if i != axis)
            count = mask.sum(axis=other)
            weight = priority.sum(axis=other)
            index = int(weight.argmax()) if weight.any() else int(count.argmax())
            selected.append(dict(axis=axis, index=index))
            for line, (image, labels, title, limit) in enumerate(
                [
                    (t1, old, "Previous on T1", limits[0]),
                    (t1, new, "Revised on T1", limits[0]),
                    (t2, new, "Revised on aligned T2", limits[1]),
                ]
            ):
                draw(
                    panels[line, col],
                    image.take(index, axis).T[::-1],
                    (labels.take(index, axis) == k).T[::-1],
                    limit,
                    colors[k],
                    f"{title} · axis {axis}, slice {index}",
                )
        name = row["name"].replace("_", " ")
        fig.suptitle(
            f"{root.name} · {k}: {name}\n{row['volume_ml_inside_Uniform']:.3f} mL inside Uniform · review required · no smoothing",
            color="#e6edf4",
            fontsize=14,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        filename = f"label_{k:02d}_{row['name']}.png"
        fig.savefig(out / filename, dpi=110, facecolor=fig.get_facecolor())
        plt.close(fig)
        index = int(mask.sum(axis=(0, 1)).argmax())
        short_name = textwrap.fill(f"{k}: {name}", width=25)
        draw(
            axes.flat[tile],
            t1[:, :, index].T[::-1],
            mask[:, :, index].T[::-1],
            limits[0],
            colors[k],
            f"{short_name}\n{row['volume_ml_inside_Uniform']:.3f} mL",
        )
        coverage.append(
            dict(id=k, name=row["name"], file=filename, selected_native_slices=selected)
        )
    for ax in list(axes.flat)[14:]:
        ax.axis("off")
    overview.suptitle(
        f"{root.name} · all 14 confirmed tissue predictions\nRepresentative native slices; anatomical review remains required",
        color="#e6edf4",
        fontsize=16,
    )
    overview.tight_layout(rect=[0.02, 0.01, 0.98, 0.94], h_pad=2.5, w_pad=2.0)
    overview.savefig(
        out / "all_labels_overview.png",
        dpi=110,
        facecolor=overview.get_facecolor(),
        bbox_inches="tight",
        pad_inches=0.25,
    )
    plt.close(overview)
    (out / "render_coverage.json").write_text(
        json.dumps(
            dict(
                labels=coverage,
                representative_slices_only=True,
                full_native_voxel_data_in_case=True,
                label_smoothing=False,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
