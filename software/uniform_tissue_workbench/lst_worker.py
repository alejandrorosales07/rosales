"""Isolate the unmodified upstream LST-AI CLI and bound its CPU threads."""

import argparse, os, re, runpy, sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--script", required=True)
    p.add_argument("--models", required=True)
    p.add_argument("--hdbet", required=True)
    p.add_argument("--threads", type=int, required=True)
    a, cli = p.parse_known_args()
    if not 1 <= a.threads <= 64:
        raise ValueError("Invalid thread count")
    for key in [
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS",
        "NUMEXPR_NUM_THREADS",
    ]:
        os.environ[key] = str(a.threads)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["LST_AI_DATA_DIR"] = a.models
    import random, numpy as np, torch, SimpleITK as sitk

    random.seed(1729)
    np.random.seed(1729)
    torch.manual_seed(1729)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(a.threads)
    import brainles_hd_bet.utils as hd

    hd.folder_with_parameter_files = Path(a.hdbet)
    # Greedy's default seed=0 deliberately generates a new registration jitter
    # sequence. Keep the upstream registration objective and set its supported
    # seed option so repeated measurements use the same initialization.
    import lst_ai.register as registration

    original_greedy = registration._greedy
    # NMI's multithreaded reductions remained nondeterministic even with fixed
    # jitter seed (measured ~0.1-mm transform differences). A single Greedy
    # thread retained the original objective/jitter and reproduced exactly.
    registration._greedy = lambda args: original_greedy(
        re.sub(r"(?<!\S)-threads\s+\d+(?=\s|$)", "-threads 1", args) + " -seed 1729"
    )
    sys.argv = [a.script, *cli]
    runpy.run_path(a.script, run_name="__main__")


if __name__ == "__main__":
    main()
