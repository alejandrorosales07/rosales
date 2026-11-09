"""Stress the unchanged slab entropy against an independent float64 reference.

Uses fresh processes, CPU thread counts 1/2/4 and the original failing seed.
Does not relax tolerances or change inference. Failure arrays are retained.
"""

from pathlib import Path
import argparse, concurrent.futures, json, os, subprocess, sys, time


def trial(index, repeats, destination):
    import numpy as np
    import torch
    from uniform_tissue_workbench.inference import summarize_logits

    torch.set_num_threads([1, 2, 4][index % 3])
    worst = dict(slab_vs_oracle=0.0, full_vs_oracle=0.0, slab_vs_full=0.0)
    failures = []
    for repeat in range(repeats):
        torch.manual_seed(4)
        x = torch.randn(12, 5, 6, 37)
        labels, confidence, entropy = summarize_logits(x)
        p = torch.softmax(x, 0)
        full = (-(p * p.clamp_min(1e-30).log()).sum(0) / np.log(12)).numpy()
        values = x.numpy().astype(np.float64)
        probabilities = np.exp(values - values.max(0, keepdims=True))
        probabilities /= probabilities.sum(0, keepdims=True)
        oracle = -(probabilities * np.log(probabilities)).sum(0) / np.log(12)
        errors = dict(
            slab_vs_oracle=float(np.max(np.abs(entropy - oracle))),
            full_vs_oracle=float(np.max(np.abs(full - oracle))),
            slab_vs_full=float(np.max(np.abs(entropy - full))),
        )
        worst = {key: max(worst[key], value) for key, value in errors.items()}
        if max(errors.values()) > 3e-7 or not np.array_equal(
            labels, probabilities.argmax(0)
        ):
            failures.append(dict(repeat=repeat, errors=errors))
            np.savez(
                Path(destination) / f"failure_{index:03}_{repeat:03}.npz",
                logits=x.numpy(),
                entropy=entropy,
                full=full,
                oracle=oracle,
            )
    return dict(
        process=index,
        trials=repeats,
        threads=torch.get_num_threads(),
        worst=worst,
        failures=failures,
        torch=torch.__version__,
        CPU=torch.backends.cpu.get_cpu_capability(),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--processes", type=int, default=60)
    p.add_argument("--trials", type=int, default=30)
    p.add_argument("--child", type=int)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    if a.child is not None:
        result = trial(a.child, a.trials, a.output)
        (a.output / f"process_{a.child:03}.json").write_text(
            json.dumps(result, indent=2) + "\n"
        )
        return
    started = time.monotonic()

    def run(index):
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--output",
                str(a.output),
                "--trials",
                str(a.trials),
                "--child",
                str(index),
            ],
            check=True,
            env=os.environ | {"OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2"},
        )
        return json.loads((a.output / f"process_{index:03}.json").read_text())

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        records = list(pool.map(run, range(a.processes)))
    result = dict(
        status="passed" if not any(r["failures"] for r in records) else "failed",
        processes=len(records),
        trials=sum(r["trials"] for r in records),
        seconds=time.monotonic() - started,
        worst={k: max(r["worst"][k] for r in records) for k in records[0]["worst"]},
        failures=[r for r in records if r["failures"]],
        production_algorithm_changed=False,
        tolerances_relaxed=False,
    )
    (a.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))
    if result["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
