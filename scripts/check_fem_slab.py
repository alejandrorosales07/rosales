"""Run the real GetDP benchmark, including current scaling and polarity reversal."""

import argparse
from pathlib import Path
import json
from uniform_tissue_workbench.fem_benchmark import run

parser = argparse.ArgumentParser()
parser.add_argument("--getdp", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
for divisions, current in [(1, 1.0), (2, 1.0), (3, 1.0), (2, 2.0), (2, -1.0)]:
    name = f"slab_n{divisions}_I{current:+g}"
    report = run(
        args.getdp, args.output / name, divisions=divisions, current_mA=current
    )
    print(
        json.dumps(
            dict(
                name=name,
                passed=report["passed"],
                voltage_error=report["relative_voltage_error"],
                field_error=report["relative_E_error"],
            )
        ),
        flush=True,
    )
