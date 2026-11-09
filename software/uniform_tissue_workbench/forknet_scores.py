"""Recover three-plane named-class alternatives at specified native voxels.

Sparse interpolation avoids retaining a multi-gigabyte class-probability cube.
The upstream neural graph, inputs and sigmoid values are unchanged. Sigmoid
values are not calibrated probabilities. This is separate from raw inference.
"""

from pathlib import Path
import gc, json, time
import numpy as np
import nibabel as nib
from scipy import ndimage as ndi
from .core import validate_image, sha256, json_write
from .forknet import REGISTRY, SCHEMA, verify_weights, slice_view
from .anatomy import NAMED_IDS

from .performance import timed_phase


def sample_plane(prediction, model_coordinates, direction, slice_index):
    """Trilinear native samples accumulated one 2D inference slice at a time."""
    xyz = np.asarray(model_coordinates, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError("Finite Nx3 model coordinates required")
    axes = {"Axi": (2, 1, 0), "Cor": (1, 0, 2), "Sag": (0, 1, 2)}
    if direction not in axes:
        raise ValueError("Unknown inference plane")
    k, i, j = axes[direction]
    z = xyz[:, k]
    lo = np.floor(z).astype(np.int64)
    fraction = z - lo
    # Each native voxel receives its lower/upper slice contribution once.
    weight = np.where(
        lo == slice_index, 1 - fraction, np.where(lo + 1 == slice_index, fraction, 0)
    )
    selected = np.flatnonzero(
        (weight > 0) & (xyz.min(axis=1) >= 0) & (xyz.max(axis=1) <= 255)
    )
    if not len(selected):
        return selected, np.zeros(0, dtype=np.float32)
    sampled = ndi.map_coordinates(
        np.asarray(prediction, dtype=np.float32),
        [xyz[selected, i], xyz[selected, j]],
        order=1,
        mode="constant",
        cval=0,
        prefilter=False,
    )
    return selected, (sampled * weight[selected]).astype(np.float32)


def plane_sample_groups(coordinates, direction):
    coords = np.asarray(coordinates, dtype=float)
    if (
        coords.ndim != 2
        or coords.shape[1] != 3
        or not np.isfinite(coords).all()
        or np.any((coords < 0) | (coords > 255))
        or direction not in ["Axi", "Cor", "Sag"]
    ):
        raise ValueError(
            "Finite model-covered Nx3 coordinates and known plane required"
        )
    axis = {"Axi": 2, "Cor": 1, "Sag": 0}[direction]
    z = coords[:, axis]
    lower = np.floor(z).astype(int)
    fraction = z - lower
    upper = np.flatnonzero(fraction > 0)
    slices = np.r_[lower, lower[upper] + 1]
    rows = np.r_[np.arange(len(coords)), upper]
    order = np.argsort(slices, kind="stable")
    slices = slices[order]
    rows = rows[order]
    keys, starts = np.unique(slices, return_index=True)
    stops = np.r_[starts[1:], len(slices)]
    return {int(key): rows[first:last] for key, first, last in zip(keys, starts, stops)}


@timed_phase("neural_alternative_scores")
def collect(
    prepared,
    weights,
    original_t1,
    candidate_path,
    output,
    *,
    threads=4,
    device="cpu",
    progress=None,
):
    import torch
    from .forknet_graph import read_checkpoint, make_model

    if device not in ("cpu", "cuda") or not 1 <= threads <= 64:
        raise ValueError("Invalid inference settings")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    torch.set_num_threads(threads)
    prep = Path(prepared)
    output = Path(output)
    if output.exists():
        raise FileExistsError("Score output already exists; use a new path")
    native = nib.load(original_t1)
    validate_image(native)
    c = nib.load(candidate_path)
    v = validate_image(c, label=True)
    if (
        c.shape != native.shape
        or not np.array_equal(c.affine, native.affine)
        or not np.isin(v, [0, 1, 2, 3]).all()
    ):
        raise ValueError("Exact native candidate reasons 0/1/2/3 required")
    indices = np.flatnonzero(v)
    ijk = np.column_stack(np.unravel_index(indices, native.shape))
    im = nib.load(prep / "T1_model.nii.gz")
    other = nib.load(prep / "T2_model.nii.gz")
    x = validate_image(im).astype(np.float32)
    y = validate_image(other).astype(np.float32)
    if (
        x.shape != (256,) * 3
        or y.shape != x.shape
        or not np.array_equal(im.affine, other.affine)
    ):
        raise ValueError("Aligned 256-cube model inputs required")
    if min(x.min(), y.min()) < 0 or max(x.max(), y.max()) > 1:
        raise ValueError("Normalized model inputs required")
    transform = np.linalg.inv(im.affine) @ native.affine
    coords = nib.affines.apply_affine(transform, ijk)
    if len(coords) and np.any((coords < 0) | (coords > 255)):
        raise ValueError("A correction candidate lies outside model coverage")
    scores = np.zeros((len(indices), 3, len(NAMED_IDS)), dtype=np.float32)
    root = verify_weights(weights)
    hashes = {r["filename"]: r["sha256"] for r in REGISTRY["files"]}
    started = time.perf_counter()
    audit = []
    for plane, direction in enumerate(("Axi", "Cor", "Sag")):
        axis = {"Axi": 2, "Cor": 1, "Sag": 0}[direction]
        groups = plane_sample_groups(coords, direction)
        required = sorted(groups)
        for group in range(1, 5):
            if not len(required):
                continue
            name = f"FN4_{direction}_G{group}_50_4.wlnet"
            graph, arrays = read_checkpoint(root / name, hashes[name])
            model = make_model(graph, arrays).to(device).eval()
            audit.append(dict(filename=name, sha256=hashes[name], graph=model.audit))
            with torch.inference_mode():
                for step, index in enumerate(required):
                    inputs = {
                        k: torch.from_numpy(
                            np.ascontiguousarray(slice_view(a, direction, index))
                        )[None, None].to(device)
                        for k, a in [("Input1", x), ("Input2", y)]
                    }
                    predictions = model(inputs)
                    for channel, label in enumerate(
                        SCHEMA["model_output_mapping"][f"G{group}"], 1
                    ):
                        if label is None or label == 13:
                            continue
                        p = predictions[f"Output{channel}"][0, 0].cpu().numpy()
                        if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
                            raise ValueError("Invalid sigmoid output")
                        rows = groups[index]
                        selected, values = sample_plane(
                            p, coords[rows], direction, index
                        )
                        scores[
                            rows[selected],
                            plane,
                            int(np.flatnonzero(NAMED_IDS == label)[0]),
                        ] += values
                    if progress and step % 32 == 0:
                        progress(
                            dict(
                                stage="alternative_scores",
                                plane=direction,
                                group=group,
                                slice=int(index),
                                completed=step + 1,
                                total=len(required),
                            )
                        )
            del model, graph, arrays, predictions
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
    # Bounded interpolation can produce a final one-ULP overshoot only.
    if np.any((scores < -1e-6) | (scores > 1 + 1e-6)):
        raise ValueError("Invalid interpolated scores")
    scores = np.clip(scores, 0, 1)
    output.mkdir(parents=True)
    np.savez_compressed(
        output / "scores.npz",
        flat_indices=indices,
        per_plane_scores=scores,
        label_ids=NAMED_IDS,
        shape=np.array(native.shape),
        affine=native.affine,
    )
    sources = {
        str(Path(p).resolve()): sha256(p)
        for p in [
            original_t1,
            candidate_path,
            prep / "T1_model.nii.gz",
            prep / "T2_model.nii.gz",
        ]
    }
    report = dict(
        status="complete",
        score_type="Uncalibrated independent sigmoid",
        plane_order=["Axi", "Cor", "Sag"],
        label_ids=NAMED_IDS.tolist(),
        candidate_voxels=len(indices),
        interpolation="Trilinear on scores only; no label resampling or smoothing",
        MRI_sha256=sha256(original_t1),
        candidate_sha256=sha256(candidate_path),
        source_sha256=sources,
        preparation_sha256=sha256(prep / "preprocessing.json"),
        weights=audit,
        elapsed_seconds=time.perf_counter() - started,
        scores_sha256=sha256(output / "scores.npz"),
    )
    json_write(output / "scores.json", report)
    return report


def load_scores(directory, original_t1, candidate_path):
    root = Path(directory)
    report = json.loads((root / "scores.json").read_text())
    if (
        report.get("status") != "complete"
        or report.get("MRI_sha256") != sha256(original_t1)
        or report.get("candidate_sha256") != sha256(candidate_path)
    ):
        raise ValueError("Scores belong to different MRI/candidates")
    if report.get("scores_sha256") != sha256(root / "scores.npz"):
        raise ValueError("Changed score archive")
    with np.load(root / "scores.npz", allow_pickle=False) as z:
        im = nib.load(original_t1)
        if (
            not np.array_equal(z["shape"], im.shape)
            or not np.array_equal(z["affine"], im.affine)
            or not np.array_equal(z["label_ids"], NAMED_IDS)
        ):
            raise ValueError("Score geometry or label order mismatch")
        return z["flat_indices"].copy(), z["per_plane_scores"].copy()
