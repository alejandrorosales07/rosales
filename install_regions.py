"""Install the separate, pinned CPU environment for anatomical regions (Linux/WSL)."""

from pathlib import Path
import argparse, os, subprocess, sys, venv

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--environment", type=Path, default=Path.home() / ".venvs/auto_uniform_regions"
    )
    parser.add_argument(
        "--cache",
        type=Path,
        default=Path.home() / ".cache/auto-uniform/models/pipeline/regions",
    )
    parser.add_argument("--skip-models", action="store_true")
    parser.add_argument("--workbench-wheel", type=Path)
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 12):
        parser.error("Run this installer with Python 3.12")
    if os.name != "posix":
        parser.error(
            "Run the installer in Linux or WSL; Windows Slicer can launch the WSL environment"
        )
    package = (
        args.workbench_wheel.expanduser().resolve()
        if args.workbench_wheel
        else ROOT / "software"
    )
    if args.workbench_wheel and (not package.is_file() or package.suffix != ".whl"):
        parser.error("A local workbench wheel is required")
    target = args.environment.expanduser().absolute()
    python = target / "bin/python"
    if target.exists():
        if not (target / "pyvenv.cfg").is_file() or not python.is_file():
            parser.error("Existing environment is not a virtual environment")
    else:
        venv.EnvBuilder(with_pip=True).create(target)

    def run(*options):
        subprocess.run([str(python), *map(str, options)], check=True)

    run(
        "-m",
        "pip",
        "install",
        "--no-deps",
        "torch==2.14.0+cpu",
        "torchvision==0.29.0+cpu",
        "--index-url",
        "https://download.pytorch.org/whl/cpu",
    )
    run("-m", "pip", "install", "--no-deps", "-r", ROOT / "requirements_regions.lock")
    run("-m", "pip", "install", "--no-deps", package)
    run("-m", "pip", "check")
    if not args.skip_models:
        run(
            "-m",
            "uniform_tissue_workbench",
            "region-models",
            "fetch",
            "--cache",
            args.cache,
        )
    options = [
        "-m",
        "uniform_tissue_workbench",
        "region-models",
        "doctor",
        "--python",
        str(python),
    ]
    if not args.skip_models:
        options += ["--cache", str(args.cache)]
    if args.skip_models:
        run(
            "-c",
            "from uniform_tissue_workbench.regions_backend import doctor; import sys; print(doctor(sys.executable))",
        )
    else:
        run(*options)
    print("\nRegion Python:", python, "\nRegion model-cache folder:", args.cache)
    print(
        "Use that exact folder in the region launcher or the full launcher optional region-cache field."
    )
    print("To add regions to an existing result:")
    print(
        str(python)
        + " -m uniform_tissue_workbench regions --case PARTICIPANT_FOLDER --output NEW_REGION_FOLDER --cache "
        + str(args.cache)
    )


if __name__ == "__main__":
    main()
