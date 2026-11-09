"""Render exact native labels on a shared T1 slice; never edit MRI or masks."""

from pathlib import Path
import argparse, json
import nibabel as nib
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--current", type=Path, required=True)
    parser.add_argument("--ras-s", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    image = nib.load(args.current / "source/T1.nii.gz")
    before = nib.load(args.previous / "tissues_revised.nii.gz")
    after = nib.load(args.current / "tissues_revised.nii.gz")
    if not np.allclose(image.affine[2, :2], 0) or image.affine[2, 2] == 0:
        raise ValueError(
            "This renderer requires native K planes parallel to axial RAS; use Slicer for oblique scans"
        )
    for value in [before, after]:
        if value.shape != image.shape or not np.array_equal(value.affine, image.affine):
            raise ValueError("Exact shared native geometry required")
    k = int(round((args.ras_s - image.affine[2, 3]) / image.affine[2, 2]))
    if not 0 <= k < image.shape[2]:
        raise ValueError("Slice outside native volume")
    mri = np.asarray(image.dataobj)[:, :, k].T
    old = np.asarray(before.dataobj)[:, :, k].T
    new = np.asarray(after.dataobj)[:, :, k].T
    q = np.isin(old, [6, 8]) & (new == 0)
    previous = json.loads((args.previous / "anatomy.json").read_text())
    current = json.loads((args.current / "anatomy.json").read_text())
    position = float(image.affine[2, 3] + k * image.affine[2, 2])
    vmax = np.percentile(mri[mri > 0], 99.5)
    fig, axes = plt.subplots(1, 4, figsize=(16, 5.3), facecolor="#0c1119")
    titles = [
        "Original T1 MRI",
        previous["software_version"] + " cerebral white matter",
        current["software_version"] + " cerebral white matter",
        "Newly withheld WM predictions",
    ]
    for ax, title in zip(axes, titles):
        ax.imshow(
            mri, cmap="gray", origin="lower", vmin=0, vmax=vmax, interpolation="nearest"
        )
        ax.set_title(title, color="white", fontsize=12, pad=12)
        ax.axis("off")
    for ax, data in [(axes[1], old), (axes[2], new)]:
        ax.contour(
            data == 6, levels=[0.5], colors=["#32dcf1"], linewidths=0.65, origin="lower"
        )
    axes[3].imshow(
        np.ma.masked_where(~q, q),
        origin="lower",
        cmap=matplotlib.colors.ListedColormap(["#ff660d"]),
        vmin=0,
        vmax=1,
        interpolation="nearest",
    )
    for ax in axes:
        ax.set_xlim(mri.shape[1] - 0.5, -0.5)
    fig.suptitle(
        current["case_name"] + f" · same native slice · S = {position:.2f} mm",
        color="white",
        fontsize=16,
        y=0.98,
    )
    fig.text(
        0.02,
        0.07,
        "Cyan: cerebral white matter prediction    Orange: newly withheld WM identity inside the unchanged whole-head mask",
        color="#dce7f0",
        fontsize=11,
    )
    fig.text(
        0.02,
        0.025,
        f"{int(q.sum())} additional WM voxels marked unclassified on this slice. No smoothing. Anatomical review remains required.",
        color="#bacbda",
        fontsize=10,
    )
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.13, top=0.84, wspace=0.04)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(
        json.dumps(
            dict(
                native_k=k,
                RAS_S_mm=position,
                newly_withheld_WM_voxels=int(q.sum()),
                output=str(args.output),
            )
        )
    )


if __name__ == "__main__":
    main()
