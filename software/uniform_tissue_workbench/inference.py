"""Strict GRACE inference with bounded windows and slab-wise uncertainty reduction."""

import gc, math, os, time
from pathlib import Path
import numpy as np
from .models import MODEL, verify_weights
from .grid import prepare_grid, restore_native, save_native_scalar
from .core import validate_image, save_native_labels, json_write, sha256


def runtime_info(device="auto", threads=4):
    import torch, monai

    if device not in ["auto", "cpu", "cuda"]:
        raise ValueError("Device must be auto, cpu or cuda")
    if type(threads) is not int or not 1 <= threads <= 64:
        raise ValueError("Threads must be an integer in1..64")
    if (
        torch.__version__.split("+")[0] != MODEL["torch"]
        or monai.__version__ != MODEL["monai"]
    ):
        raise RuntimeError(
            "Requires torch2.6.0 and MONAI1.5.0; install pinned inference requirements"
        )
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    selected = (
        ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    )
    return dict(
        torch=torch.__version__,
        monai=monai.__version__,
        device=selected,
        cuda_available=bool(torch.cuda.is_available()),
        threads=threads,
        platform=os.name,
    )


def load_model(weights, device="cpu"):
    import torch
    from monai.networks.nets import UNETR

    verify_weights(weights)
    model = UNETR(
        in_channels=1,
        out_channels=12,
        img_size=(64,) * 3,
        feature_size=16,
        hidden_size=768,
        mlp_dim=3072,
        num_heads=12,
        norm_name="instance",
        res_block=True,
        dropout_rate=0.0,
        proj_type="conv",
    )
    state = torch.load(weights, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not state:
        raise ValueError("Expected parameter dictionary")
    stripped = {}
    for key, value in state.items():
        name = key.removeprefix("module.")
        if name in stripped:
            raise ValueError("Duplicate checkpoint parameter")
        stripped[name] = value
    model.load_state_dict(stripped, strict=True)
    del state, stripped
    return model.eval().to(device)


def sliding_predict(data, model, device="cpu", overlap=0.8, progress=None):
    import torch
    from monai.inferers import sliding_window_inference

    if not math.isfinite(overlap) or not 0 <= overlap < 1:
        raise ValueError("Overlap must be finite in[0,1)")
    if data.ndim != 3 or not np.isfinite(data).all():
        raise ValueError("Finite 3D input required")
    count = [0]
    started = time.perf_counter()
    step = max(int(64 * (1 - overlap)), 1)
    total = math.prod(math.ceil(max(n - 64, 0) / step) + 1 for n in data.shape)

    def predictor(patches):
        output = model(patches)
        if (
            output.shape != (len(patches), 12, 64, 64, 64)
            or not torch.isfinite(output).all()
        ):
            raise RuntimeError("Invalid model logits")
        count[0] += len(patches)
        if progress and (count[0] == 1 or count[0] % 50 == 0):
            progress(
                dict(
                    stage="inference",
                    windows_completed=count[0],
                    total_windows=total,
                    elapsed_seconds=time.perf_counter() - started,
                )
            )
        return output

    tensor = torch.from_numpy(data[None, None]).to(device)
    with torch.inference_mode():
        logits = sliding_window_inference(
            tensor,
            (64,) * 3,
            sw_batch_size=1,
            predictor=predictor,
            overlap=overlap,
            mode="constant",
            padding_mode="constant",
            cval=0.0,
            sw_device=device,
            device="cpu",
            progress=False,
        )
    if (
        logits.shape != (1, 12, *data.shape)
        or not torch.isfinite(logits).all()
        or count[0] != total
    ):
        raise RuntimeError("Invalid stitched output or window count")
    return logits[0], dict(
        windows=count[0],
        overlap=overlap,
        patch_size=[64] * 3,
        batch_size=1,
        window_merge="Constant-weight mean logits before softmax",
        gaussian_weighting=False,
        postprocessing="none",
        elapsed_seconds=time.perf_counter() - started,
    )


def summarize_logits(logits, slab=16):
    import torch

    if logits.ndim != 4 or logits.shape[0] != 12 or not torch.isfinite(logits).all():
        raise ValueError("Twelve finite logit channels required")
    shape = tuple(logits.shape[1:])
    labels = np.empty(shape, np.uint8)
    confidence = np.empty(shape, np.float32)
    entropy = np.empty(shape, np.float32)
    with torch.inference_mode():
        for start in range(0, shape[-1], slab):
            stop = min(start + slab, shape[-1])
            p = torch.softmax(logits[..., start:stop], dim=0)
            c, l = p.max(0)
            e = -(p * torch.log(p.clamp_min(1e-30))).sum(0) / math.log(12)
            labels[..., start:stop] = l.numpy()
            confidence[..., start:stop] = c.numpy()
            entropy[..., start:stop] = e.numpy()
    return labels, confidence, entropy


def infer(
    image,
    weights,
    output,
    device="auto",
    threads=4,
    overlap=0.8,
    normalization="percentile",
    progress=None,
):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError("Inference output must be empty")
    verify_weights(weights)
    runtime = runtime_info(device, threads)
    validate_image(image)
    torch.set_num_threads(threads)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    if runtime["device"] == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
    if progress:
        progress(dict(stage="preparing_model_grid"))
    data, affine, geometry = prepare_grid(image, normalization)
    model = load_model(weights, runtime["device"])
    if progress:
        progress(
            dict(stage="checkpoint_loaded", strict=True, model_shape=list(data.shape))
        )
    logits, stitching = sliding_predict(
        data, model, device=runtime["device"], overlap=overlap, progress=progress
    )
    del model, data
    gc.collect()
    labels, confidence, entropy = summarize_logits(logits)
    del logits
    gc.collect()
    labels = restore_native(labels, affine, image)
    confidence = restore_native(confidence, affine, image)
    entropy = restore_native(entropy, affine, image)
    if not np.isin(labels, range(12)).all() or not np.any(labels > 0):
        raise RuntimeError("Invalid or empty predicted tissues")
    save_native_labels(labels, image, output / "tissues_predicted.nii.gz")
    save_native_scalar(confidence, image, output / "model_confidence.nii.gz")
    save_native_scalar(entropy, image, output / "model_entropy.nii.gz")
    if sha256(weights) != MODEL["sha256"]:
        raise ValueError("Model weights changed during inference")
    audit = dict(
        backend=MODEL,
        weights_sha256=MODEL["sha256"],
        checkpoint_loading="weights_only=True; all254 parameter entries matched strictly",
        runtime=runtime,
        geometry=geometry,
        stitching=stitching,
        label_ontology=MODEL["ontology"],
        labels_predicted=True,
        reference_labels_used=False,
        Uniform_used_as_model_input=False,
        label_smoothing=False,
        label_cleanup=False,
        label_clipping_to_Uniform=False,
        output_mapping="Nearest model voxel for label/confidence/entropy; exact native NIfTI geometry",
        uncertainty="Uncalibrated maximum softmax and normalized entropy; not accuracy",
        observed_ids=[int(x) for x in np.unique(labels)],
    )
    json_write(output / "inference.json", audit)
    return audit
