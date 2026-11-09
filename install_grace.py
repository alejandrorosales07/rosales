"""Install the optional T1-only GRACE research engine in a separate environment."""

from pathlib import Path
import argparse, subprocess, sys, venv


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--environment", type=Path, required=True)
    p.add_argument("--workbench-wheel", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--download-research-weights", action="store_true")
    a = p.parse_args()
    if sys.version_info[:2] != (3, 12) or sys.platform != "linux":
        p.error("Run with Linux/WSL Python 3.12")
    wheel = a.workbench_wheel.expanduser().resolve()
    if not wheel.is_file() or wheel.suffix != ".whl":
        p.error("Select the bundled workbench wheel")
    target = a.environment.expanduser().absolute()
    python = target / "bin/python"
    if target.exists():
        if not (target / "pyvenv.cfg").is_file() or not python.is_file():
            p.error("The existing target is not a Python virtual environment")
    else:
        venv.EnvBuilder(with_pip=True).create(target)
    subprocess.run(
        [
            str(python),
            "-m",
            "pip",
            "install",
            "torch==2.6.0",
            "--index-url",
            "https://download.pytorch.org/whl/cpu",
        ],
        check=True,
    )
    subprocess.run(
        [
            str(python),
            "-m",
            "pip",
            "install",
            str(wheel),
            "monai==1.5.0",
            "einops==0.8.1",
        ],
        check=True,
    )
    if a.download_research_weights:
        subprocess.run(
            [
                str(python),
                "-m",
                "uniform_tissue_workbench",
                "model",
                "fetch",
                "--cache",
                str(a.cache.expanduser()),
            ],
            check=True,
        )
    subprocess.run(
        [
            str(python),
            "-m",
            "uniform_tissue_workbench",
            "doctor",
            "--weights",
            str(a.cache.expanduser() / "GRACE_MONAI150.pth"),
        ],
        check=True,
    )
    print(
        "Optional GRACE tools ready. Model weights retain their separate research-use license."
    )


if __name__ == "__main__":
    main()
