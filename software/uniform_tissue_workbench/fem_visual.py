"""Native-grid diagnostic field figures; no surface or mask smoothing."""

from pathlib import Path
import numpy as np
import nibabel as nib


def preview(source, native, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    source, native, output = Path(source), Path(native), Path(output)
    paths = __import__("json").loads((source / "source.json").read_text())["volumes"]
    im = nib.load(source / paths["T1"])
    t1 = np.asarray(im.dataobj)
    labels = np.asarray(nib.load(source / paths["tissues"]).dataobj)
    e = np.asarray(nib.load(native / "E_magnitude_V_per_m.nii.gz").dataobj)
    valid = np.asarray(nib.load(native / "field_valid.nii.gz").dataobj) > 0
    report = __import__("json").loads((native / "field_summary.json").read_text())
    brain = np.isin(labels, report["brain_source_ids"])
    coordinates = np.argwhere(brain)
    center = (
        np.rint(coordinates.mean(axis=0)).astype(int)
        if len(coordinates)
        else np.array(im.shape) // 2
    )
    body = t1[labels > 0]
    lo, hi = np.percentile(body, [1, 99])
    finite = e[brain & valid]
    if not len(finite):
        finite = e[valid]
    maximum = float(np.percentile(finite, 99)) if len(finite) else 1.0
    maximum = max(maximum, 1e-12)
    axes_codes = nib.aff2axcodes(im.affine)
    fig, axs = plt.subplots(
        2, 3, figsize=(12, 8), facecolor="#101419", layout="constrained"
    )

    def plane(a, axis):
        return np.take(a, int(center[axis]), axis=axis).T

    for column, axis in enumerate([2, 1, 0]):
        remaining = [k for k in range(3) if k != axis]
        aspect = (
            nib.affines.voxel_sizes(im.affine)[remaining[1]]
            / nib.affines.voxel_sizes(im.affine)[remaining[0]]
        )
        for row in range(2):
            ax = axs[row, column]
            ax.imshow(
                plane(t1, axis),
                cmap="gray",
                origin="lower",
                vmin=lo,
                vmax=hi,
                aspect=aspect,
                interpolation="nearest",
            )
            ax.set_facecolor("black")
            ax.tick_params(colors="white", labelsize=8)
            ax.set_xlabel(
                "Voxel axis " + str(remaining[0]) + " → " + axes_codes[remaining[0]],
                color="white",
            )
            ax.set_ylabel(
                "Voxel axis " + str(remaining[1]) + " → " + axes_codes[remaining[1]],
                color="white",
            )
            if row == 0:
                overlay = plane(e, axis).copy()
                overlay[~plane(brain & valid, axis)] = np.nan
                artist = ax.imshow(
                    overlay,
                    cmap="inferno",
                    origin="lower",
                    vmin=0,
                    vmax=maximum,
                    alpha=0.8,
                    aspect=aspect,
                    interpolation="nearest",
                )
                ax.set_title(
                    "Brain |E| • slice " + str(int(center[axis])), color="white"
                )
            else:
                # Show locations where a source tissue voxel has no matching tet.
                missing = plane((labels > 0) & ~valid, axis)
                overlay = np.where(missing, 1.0, np.nan)
                ax.imshow(
                    overlay,
                    cmap=ListedColormap(["#ff4040"]),
                    origin="lower",
                    vmin=0,
                    vmax=1,
                    alpha=0.95,
                    aspect=aspect,
                    interpolation="nearest",
                )
                ax.set_title("Invalid source-tissue samples in red", color="white")
    bar = fig.colorbar(artist, ax=axs[0].tolist(), shrink=0.7, pad=0.02)
    bar.set_label("|E| (V/m); colour scale clipped at brain p99", color="white")
    bar.ax.tick_params(colors="white")
    fig.suptitle(
        "Exploratory FEM • original MRI and masks unchanged\nNumerical field estimates; anatomical accuracy and clinical use unvalidated",
        color="white",
        fontsize=13,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)
