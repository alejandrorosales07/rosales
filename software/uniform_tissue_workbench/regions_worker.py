"""Run pinned FastSurfer inference in its isolated Python environment."""

from pathlib import Path
import argparse, importlib.metadata, json, os, random, sys


def deterministic_unpool2d(
    values, indices, kernel_size, stride=None, padding=0, output_size=None
):
    """Exact CPU unpool for non-overlapping max-pool indices, with checked uniqueness."""
    import torch
    from torch.nn import functional as functional
    from torch.nn.modules.utils import _pair

    if values.device.type != "cpu" or values.ndim != 4 or indices.shape != values.shape:
        raise ValueError("The region adapter requires batched CPU unpool inputs")
    kernel, pad = _pair(kernel_size), _pair(padding)
    step = _pair(stride) if stride is not None else kernel
    size = functional._unpool_output_size(values, kernel, step, pad, output_size)
    flat = indices.flatten(2)
    ordered = torch.sort(flat, dim=2).values
    if flat.numel() and (
        bool(torch.any(ordered[:, :, 1:] == ordered[:, :, :-1]))
        or int(flat.min()) < 0
        or int(flat.max()) >= size[0] * size[1]
    ):
        raise ValueError("Unpool indices must be unique and inside the output")
    out = values.new_zeros((values.shape[0], values.shape[1], size[0] * size[1]))
    out.scatter_(2, flat, values.flatten(2))
    return out.reshape(values.shape[0], values.shape[1], *size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    args = parser.parse_args()
    r = json.loads(args.request.read_text())
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = str(r["threads"])
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    import numpy as np
    import torch

    random.seed(1729)
    np.random.seed(1729)
    torch.manual_seed(1729)
    torch.set_num_threads(r["threads"])
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    # PyTorch's generic unpool rejects strict determinism even for unique indices.
    # The checked CPU scatter gives exactly the same values without write races.
    torch.nn.functional.max_unpool2d = deterministic_unpool2d
    source, output = Path(r["source"]), Path(r["output"])
    output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(source))
    from FastSurferCNN.run_prediction import main as predict
    from FastSurferCNN.utils.logging import setup_logging

    setup_logging(str(output / "FastSurfer.log"))
    kwargs = dict(
        orig_name=Path(r["T1"]),
        out_dir=output,
        sid="subject",
        pred_name=str(output / "regions_model.nii.gz"),
        conf_name=str(output / "T1_model.nii.gz"),
        brainmask_name=str(output / "brain_support_model.nii.gz"),
        aseg_name=str(output / "aseg_reduced_model.nii.gz"),
        log_name=str(output / "FastSurfer.log"),
        lut=source / "FastSurferCNN/config/FastSurfer_ColorLUT.tsv",
        vox_size=1.0,
        orientation="lia",
        image_size=256,
        device="cpu",
        viewagg_device="cpu",
        batch_size=1,
        threads=r["threads"],
        async_io=False,
    )
    for plane, short in (("axial", "ax"), ("coronal", "cor"), ("sagittal", "sag")):
        kwargs["ckpt_" + short] = Path(r["weights"][plane])
        kwargs["cfg_" + short] = source / (
            "FastSurferCNN/config/FastSurferVINN_" + plane + ".yaml"
        )
    result = predict(**kwargs)
    if result != 0:
        raise RuntimeError("FastSurfer failed: " + str(result))
    record = dict(
        status="complete",
        backend="FastSurferVINN",
        source_commit=r["source_commit"],
        versions={
            n: importlib.metadata.version(n)
            for n in [
                "torch",
                "torchvision",
                "numpy",
                "scipy",
                "nibabel",
                "scikit-image",
                "pandas",
            ]
        },
        threads=r["threads"],
        device="cpu",
        seed=1729,
        deterministic_algorithms=True,
        surface_reconstruction_run=False,
        downstream_mask_smoothing=False,
        CPU_unpool="Checked unique-index scatter; exact value-equivalence tested",
        upstream_postprocessing="Standard cortical hemisphere assignment and diagnostic brain support mask",
    )
    (output / "runtime.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
