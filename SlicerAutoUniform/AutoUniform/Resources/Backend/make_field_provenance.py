"""Create explicit simulation receipts and compatible current-density pair metadata.

Hash actual MRI, montage, electrode-geometry and boundary-condition records.
Receipts describe the files the researcher selects; they do not verify a solver.
"""

from pathlib import Path
import argparse, hashlib, json

KEYS = [
    "MRI_sha256",
    "montage_sha256",
    "electrode_geometry_sha256",
    "boundary_conditions_sha256",
    "solver",
    "solver_version",
]


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def valid(key, value):
    if not isinstance(value, str) or not value.strip() or len(value) > 500:
        return False
    return (
        not key.endswith("_sha256")
        or len(value) == 64
        and all(c in "0123456789abcdef" for c in value)
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    one = sub.add_parser("receipt")
    for key in ["mri", "montage", "electrode-geometry", "boundary-conditions"]:
        one.add_argument("--" + key, type=Path, required=True)
    for key in ["solver", "solver-version"]:
        one.add_argument("--" + key, required=True)
    one.add_argument("--role", choices=["nonlesion", "lesion"], required=True)
    one.add_argument("--components", choices=["RAS", "magnitude"], required=True)
    pair = sub.add_parser("pair")
    pair.add_argument("--nonlesion", type=Path, required=True)
    pair.add_argument("--lesion", type=Path, required=True)
    pair.add_argument("--assumption", choices=["lesion_model_only"], required=True)
    pair.add_argument(
        "--current-components", choices=["magnitude", "RAS"], default="magnitude"
    )
    for command in [one, pair]:
        command.add_argument("--output", type=Path, required=True)
    a = p.parse_args(argv)
    if a.action == "receipt":
        if not valid("solver", a.solver) or not valid(
            "solver_version", a.solver_version
        ):
            p.error("Solver name and version are required")
        result = dict(
            format="auto-uniform-current-density-v1",
            electric_field_units="V/m",
            conductivity_units="S/m",
            components=a.components,
            simulation_role=a.role,
            MRI_sha256=digest(a.mri),
            montage_sha256=digest(a.montage),
            electrode_geometry_sha256=digest(a.electrode_geometry),
            boundary_conditions_sha256=digest(a.boundary_conditions),
            solver=a.solver,
            solver_version=a.solver_version,
            provenance_is_researcher_declared=True,
        )
    else:
        left = json.loads(a.nonlesion.read_text())
        right = json.loads(a.lesion.read_text())
        for value, role in [(left, "nonlesion"), (right, "lesion")]:
            if (
                value.get("format") != "auto-uniform-current-density-v1"
                or value.get("simulation_role") != role
                or value.get("electric_field_units") != "V/m"
                or value.get("conductivity_units") != "S/m"
            ):
                p.error(
                    "Select the corresponding nonlesion and lesion receipts with correct SI units"
                )
        for key in KEYS:
            if not valid(key, left.get(key)) or left.get(key) != right.get(key):
                p.error("Simulation receipts differ or are incomplete: " + key)
        result = dict(
            format="auto-uniform-field-pair-v1",
            quantity="current_density",
            units="A/m^2",
            vector_basis=a.current_components,
            comparison_assumption=a.assumption,
            nonlesion={k: left[k] for k in KEYS},
            lesion={k: right[k] for k in KEYS},
            source_receipt_sha256=dict(
                nonlesion=digest(a.nonlesion), lesion=digest(a.lesion)
            ),
            provenance_is_researcher_declared=True,
        )
    with a.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(str(a.output.resolve()))


if __name__ == "__main__":
    main()
