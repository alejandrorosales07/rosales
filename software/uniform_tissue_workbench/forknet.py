"""Pinned ForkNet+ inference, with per-voxel three-plane voting and native restoration."""

from pathlib import Path
import gc, json, time
import nibabel as nib
import numpy as np
from .core import sha256, json_write, save_native_labels
from .grid import save_native_scalar
from .processing import resample

PACKAGE = Path(__file__).resolve().parent
REGISTRY = json.loads((PACKAGE / "forknet_registry.json").read_text())
SCHEMA = json.loads((PACKAGE / "forknet15_labels.json").read_text())


def verify_weights(directory):
    root = Path(directory).resolve()
    for r in REGISTRY["files"]:
        p = root / r["filename"]
        if not p.is_file() or sha256(p) != r["sha256"]:
            raise ValueError("Missing or changed ForkNet+ weight: " + r["filename"])
    return root


def slice_view(volume, direction, index):
    if direction == "Axi":
        return volume[:, :, index].T
    if direction == "Cor":
        return volume[:, index, :]
    if direction == "Sag":
        return volume[index, :, :]
    raise ValueError("Unknown direction")


def vote(labels, confidence):
    """Majority includes background; three-way ties select highest plane confidence."""
    if labels.shape != confidence.shape or labels.shape[0] != 3:
        raise ValueError("Three aligned plane predictions required")
    a, b, c = labels
    # Tie rule is deterministic (Axi, Cor, Sag when confidences equal).
    best = np.argmax(confidence, axis=0)
    out = np.take_along_axis(labels, best[None], axis=0)[0].copy()
    out[(b == c)] = b[b == c]
    out[(a == b) | (a == c)] = a[(a == b) | (a == c)]
    return out


def infer(
    prepared,
    weights,
    original_t1,
    output,
    threads=4,
    device="cpu",
    threshold=0.3,
    include_unverified_lens=False,
    progress=None,
):
    import torch
    from .forknet_graph import read_checkpoint, make_model

    if (
        device not in ["cpu", "cuda"]
        or not 1 <= threads <= 64
        or not np.isfinite(threshold)
        or not 0 < threshold < 1
    ):
        raise ValueError("Invalid inference settings")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    torch.set_num_threads(threads)
    root = verify_weights(weights)
    prep = Path(prepared)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    im = nib.load(prep / "T1_model.nii.gz")
    other = nib.load(prep / "T2_model.nii.gz")
    x = np.asarray(im.dataobj, dtype=np.float32)
    y = np.asarray(other.dataobj, dtype=np.float32)
    if (
        x.shape != (256,) * 3
        or y.shape != x.shape
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or min(x.min(), y.min()) < 0
        or max(x.max(), y.max()) > 1
    ):
        raise ValueError("Two normalized 256-cube model inputs required")
    labels = np.zeros((3, *x.shape), dtype=np.uint8)
    confidence = np.zeros((3, *x.shape), dtype=np.float32)
    head = np.zeros(x.shape, dtype=np.float32)
    unassigned = np.zeros(x.shape, dtype=np.float32)
    hashes = {r["filename"]: r["sha256"] for r in REGISTRY["files"]}
    audits = []
    for plane, direction in enumerate(["Axi", "Cor", "Sag"]):
        for group in range(1, 5):
            filename = f"FN4_{direction}_G{group}_50_4.wlnet"
            graph, arrays = read_checkpoint(root / filename, hashes[filename])
            model = make_model(graph, arrays).to(device).eval()
            audits.append(
                dict(filename=filename, sha256=hashes[filename], graph=model.audit)
            )
            with torch.inference_mode():
                for index in range(256):
                    inputs = {
                        k: torch.from_numpy(
                            np.ascontiguousarray(slice_view(v, direction, index))
                        )[None, None].to(device)
                        for k, v in [("Input1", x), ("Input2", y)]
                    }
                    predictions = model(inputs)
                    best = slice_view(confidence[plane], direction, index)
                    selected = slice_view(labels[plane], direction, index)
                    for channel, label in enumerate(
                        SCHEMA["model_output_mapping"][f"G{group}"], 1
                    ):
                        p = predictions[f"Output{channel}"][0, 0].cpu().numpy()
                        if not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
                            raise ValueError("Invalid sigmoid output")
                        if label is None:
                            slice_view(head, direction, index)[:] += p / 3
                        elif label == 13:
                            slice_view(unassigned, direction, index)[:] += p / 3
                            if include_unverified_lens:
                                changed = p > best
                                selected[changed] = label
                                best[changed] = p[changed]
                        else:
                            changed = p > best
                            selected[changed] = label
                            best[changed] = p[changed]
                    if progress and index % 32 == 0:
                        progress(
                            dict(
                                stage="ForkNet+",
                                plane=direction,
                                group=group,
                                slice=index + 1,
                                slices=256,
                            )
                        )
            del model, graph, arrays, predictions
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
        labels[plane][confidence[plane] < threshold] = 0
    result = vote(labels, confidence)
    disagreement = (labels[0] != labels[1]) | (labels[0] != labels[2])
    maximum = confidence.max(0)
    native = nib.load(original_t1)

    def restore(v, order=0):
        return resample(v, im.affine, native.shape, native.affine, order=order)

    save_native_labels(restore(result), native, out / "tissues.nii.gz")
    save_native_labels(
        restore(disagreement.astype(np.uint8)),
        native,
        out / "plane_disagreement.nii.gz",
    )
    save_native_labels(
        restore((head >= 0.5).astype(np.uint8)), native, out / "ForkNet_head.nii.gz"
    )
    save_native_scalar(restore(maximum, 1), native, out / "maximum_sigmoid.nii.gz")
    save_native_scalar(
        restore(unassigned, 1), native, out / "unassigned_G4_output4.nii.gz"
    )
    save_native_labels(
        restore((unassigned >= threshold).astype(np.uint8)),
        native,
        out / "unassigned_G4_candidate.nii.gz",
    )
    json_write(out / "labels.json", SCHEMA)
    audit = dict(
        model_id="ForkNetPlus-8655f76",
        source_commit=REGISTRY["commit"],
        weights=audits,
        elapsed_seconds=time.perf_counter() - started,
        threshold=threshold,
        plane_order=["Axi", "Cor", "Sag"],
        vote="Per-voxel majority including background; three-way ties highest plane maximum sigmoid; equal confidence ties Axi then Cor then Sag",
        added_spatial_voting=False,
        added_mask_smoothing=False,
        whole_head_output_excluded_from_tissue_competition=True,
        unassigned_G4_output4_in_tissue_competition=bool(include_unverified_lens),
        unassigned_output_note="No name for G4 Output4 in author evaluate.nb; preserved separately; lens identity unverified",
        confirmed_named_tissue_channels=14,
        sigmoid_scores_calibrated=False,
        original_Wolfram_live_runtime_tested=False,
        reference_accuracy_measured=False,
        original_MRI_bytes_preserved=True,
        output_grid="Original T1",
        preprocessing_note="Our explicit native-space adapter; exact author preprocessing equivalence not established",
    )
    json_write(out / "inference.json", audit)
    return audit
