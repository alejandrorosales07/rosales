"""Install the optional FEM adapter in a separate Linux/WSL Python 3.12 environment."""

from pathlib import Path
import argparse
import platform
import subprocess
import sys
import venv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--environment", type=Path, default=Path.home() / ".venvs/auto_uniform_fem_0170"
    )
    parser.add_argument(
        "--cache", type=Path, default=Path.home() / ".cache/auto-uniform/fem/0170"
    )
    parser.add_argument("--skip-tools", action="store_true")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 12):
        parser.error("Run this installer with Python 3.12")
    if platform.system() != "Linux" or platform.machine() not in ["x86_64", "amd64"]:
        parser.error("The pinned FEM executables require Linux x86_64 or x86_64 WSL")
    root = Path(__file__).resolve().parent
    environment = args.environment.expanduser().absolute()
    python = environment / "bin/python"
    if environment.exists():
        if not (environment / "pyvenv.cfg").is_file() or not python.is_file():
            parser.error("Existing path is not a Python virtual environment")
    else:
        venv.EnvBuilder(with_pip=True).create(environment)

    def run(*arguments):
        subprocess.run([str(python), *map(str, arguments)], check=True)

    run("-m", "pip", "install", root / "software")
    run("-m", "pip", "check")
    if not args.skip_tools:
        run(
            "-m",
            "uniform_tissue_workbench",
            "fem-tools",
            "fetch",
            "--cache",
            args.cache,
        )
    print("FEM Python:", python)
    print("Tool cache:", args.cache)
    print(
        "See FEM.md for preflight, analytical validation and explicit research simulation commands."
    )


if __name__ == "__main__":
    main()
