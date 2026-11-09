"""Static, native-grid review montage. These overlays are predictions, not ground truth."""

from pathlib import Path
import argparse, json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib, numpy as np
from uniform_tissue_workbench.pipeline import verify_pipeline


def main():
    p = argparse.ArgumentParser()
    p.add_argument("case", type=Path)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    r = verify_pipeline(a.case)

    def data(k):
        return np.asarray(nib.load(a.case / r["artifacts"][k]).dataobj)

    t1 = data("T1")
    t2 = data("T2_on_T1")
    labels = data("tissues")
    u = data("Uniform")
    d = data("disagreement")
    schema = json.loads((a.case / r["artifacts"]["schema"]).read_text())
    colors = np.zeros((16, 4), float)
    for row in schema["labels"]:
        colors[row["id"]] = row["rgba"]
    colors[:, 3] = 0.55
    colors[0] = 0
    brain = np.isin(labels, [6, 7, 8, 9])
    brain_points = np.column_stack(np.nonzero(brain))
    head = np.column_stack(np.nonzero(u))
    if not len(brain_points):
        brain_points = head
    cuts = (
        [(2, int(np.percentile(head[:, 2], 20)), "Lower head")]
        + [
            (2, int(np.percentile(brain_points[:, 2], q)), "Brain " + str(q) + "%")
            for q in [20, 50, 80]
        ]
        + [
            (1, int(np.median(brain_points[:, 1])), "Coronal"),
            (0, int(np.median(brain_points[:, 0])), "Sagittal"),
        ]
    )
    flair = data("FLAIR_on_T1") if r["FLAIR_available"] else None
    wmh = data("WMH_on_T1") if r["FLAIR_available"] else None

    def sl(v, axis, index):
        return np.rot90(np.take(v, index, axis=axis))

    def window(v):
        x = v[v > 0]
        return tuple(np.percentile(x, [1, 99])) if len(x) else (0, 1)

    f, axes = plt.subplots(len(cuts), 4, figsize=(12, 18), facecolor="#171b22")
    w1 = window(t1)
    w2 = window(t2)
    wf = window(flair) if flair is not None else w1
    for i, (axis, index, title) in enumerate(cuts):
        for j in range(4):
            axes[i, j].axis("off")
        axes[i, 0].imshow(sl(t1, axis, index), cmap="gray", vmin=w1[0], vmax=w1[1])
        axes[i, 1].imshow(sl(t2, axis, index), cmap="gray", vmin=w2[0], vmax=w2[1])
        axes[i, 2].imshow(sl(t1, axis, index), cmap="gray", vmin=w1[0], vmax=w1[1])
        axes[i, 2].imshow(colors[sl(labels, axis, index).astype(int)])
        if flair is not None:
            axes[i, 3].imshow(
                sl(flair, axis, index), cmap="gray", vmin=wf[0], vmax=wf[1]
            )
            mask = sl(wmh, axis, index) > 0
            rgba = np.zeros((*mask.shape, 4))
            rgba[mask] = [1, 0.1, 0.2, 0.9]
            axes[i, 3].imshow(rgba)
        else:
            axes[i, 3].imshow(sl(t1, axis, index), cmap="gray", vmin=w1[0], vmax=w1[1])
            mask = sl(d, axis, index) > 0
            rgba = np.zeros((*mask.shape, 4))
            rgba[mask] = [1, 0.6, 0, 0.5]
            axes[i, 3].imshow(rgba)
        axes[i, 0].text(
            0.02,
            0.03,
            title,
            transform=axes[i, 0].transAxes,
            color="white",
            fontsize=9,
            bbox=dict(facecolor="black", alpha=0.5, edgecolor="none"),
        )
    for ax, title in zip(
        axes[0],
        [
            "Original T1",
            "Registered T2 derivative",
            "ForkNet+ predictions",
            "Registered FLAIR + LST candidates"
            if flair is not None
            else "Plane disagreement (no FLAIR)",
        ],
    ):
        ax.set_title(title, color="white", fontsize=10, pad=10)
    f.suptitle(
        r["case_name"] + " · Native T1 grid review", color="white", fontsize=16, y=0.99
    )
    f.text(
        0.5,
        0.012,
        "No independent anatomical reference. No added mask smoothing. White: WM · grey: GM · blue: CSF · gold: bone/fat · red: LST candidates.",
        ha="center",
        color="#ced7e3",
        fontsize=8,
    )
    f.subplots_adjust(
        left=0.01, right=0.99, bottom=0.03, top=0.965, wspace=0.015, hspace=0.025
    )
    a.output.parent.mkdir(parents=True, exist_ok=True)
    f.savefig(a.output, dpi=135, facecolor=f.get_facecolor())
    plt.close(f)


if __name__ == "__main__":
    main()
