"""Publish an optional GRACE result only after complete verification."""

from pathlib import Path
import os, tempfile


def run(mri, weights, output, *, case_name="Head", threads=4, progress=None):
    from .predict import predict_case
    from .research import check_output_location

    out = Path(output).resolve()
    source = Path(mri).resolve()
    check_output_location([source], out)
    options = dict(
        case_name=case_name, threads=threads, device="cpu", progress=progress
    )
    if out.exists():
        return predict_case(source, weights, out, resume=True, **options)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".grace-research-", dir=out.parent
    ) as folder:
        stage = Path(folder) / "result"
        report = predict_case(source, weights, stage, **options)
        if out.exists():
            raise FileExistsError("GRACE output appeared during processing")
        os.replace(stage, out)
    return report
