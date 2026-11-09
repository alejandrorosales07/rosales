"""Isolated, frozen binary generator. Reference tissue labels are never inputs."""

from pathlib import Path
import sys, json

sys.path.insert(0, str(Path(__file__).resolve().parent / "vendor/uniform0100"))
from unittest.mock import patch
from auto_uniform_nifti import generate_from_nifti

if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("MRI, new mask path and new QC path required")
    with patch(
        "scipy.ndimage.gaussian_filter",
        side_effect=RuntimeError("No Gaussian allowed in baseline Uniform generation"),
    ):
        result = generate_from_nifti(
            sys.argv[1],
            sys.argv[2],
            qc_path=sys.argv[3],
            progress=lambda stage: print(stage, flush=True),
        )
    print("No smoothing generation verified", result["output_sha256"])
