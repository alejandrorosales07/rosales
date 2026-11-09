"""Install the pinned CPU research environment on Linux/WSL with separate model caches."""

from pathlib import Path
import argparse, hashlib, os, shlex, subprocess, sys, tarfile, tempfile, urllib.request, venv

ROOT = Path(__file__).resolve().parent
LST_URL = "https://codeload.github.com/CompImg/LST-AI/tar.gz/69e1ad0c57fd2b16e04cabae038a16749965e069"
LST_SHA256 = "621dd0a16fc9ac57350a50a59c0443dd0a0e4a4f8e201027ad6cf9d6c4893ee8"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--environment", type=Path, default=Path.home() / ".venvs/auto_uniform"
    )
    p.add_argument(
        "--cache",
        type=Path,
        default=Path.home() / ".cache/auto-uniform/models/pipeline",
    )
    p.add_argument("--skip-models", action="store_true")
    p.add_argument("--workbench-wheel", type=Path)
    a = p.parse_args()
    if sys.version_info[:2] != (3, 12):
        p.error("Run with Python 3.12, for example python3.12 install_pipeline.py")
    if os.name != "posix":
        p.error(
            "Run this installer in Linux or WSL. Windows Slicer can launch the resulting WSL environment."
        )
    package = (
        a.workbench_wheel.expanduser().resolve()
        if a.workbench_wheel
        else ROOT / "software"
    )
    if a.workbench_wheel and (not package.is_file() or package.suffix != ".whl"):
        p.error("A local workbench wheel is required")
    target = a.environment.expanduser().absolute()
    python = target / "bin/python"
    if target.exists():
        if not (target / "pyvenv.cfg").is_file() or not python.is_file():
            p.error("Existing environment path is not a Python virtual environment")
    else:
        venv.EnvBuilder(with_pip=True).create(target)

    def run(*args, env=None):
        subprocess.run([str(python), *map(str, args)], check=True, env=env)

    run(
        "-m",
        "pip",
        "install",
        "--no-deps",
        "torch==2.6.0+cpu",
        "torchvision==0.21.0+cpu",
        "--index-url",
        "https://download.pytorch.org/whl/cpu",
    )
    run("-m", "pip", "install", "-r", ROOT / "requirements_runtime.lock")
    run("-m", "pip", "install", "--no-deps", package)
    with tempfile.TemporaryDirectory(prefix="au-lst-install-") as folder:
        temporary = Path(folder)
        archive = temporary / "source.tar.gz"
        h = hashlib.sha256()
        total = 0
        with (
            urllib.request.urlopen(LST_URL, timeout=180) as source,
            archive.open("wb") as f,
        ):
            while chunk := source.read(1024 * 1024):
                total += len(chunk)
                if total > 5000000:
                    raise ValueError("Unexpected LST source archive size")
                h.update(chunk)
                f.write(chunk)
        if h.hexdigest() != LST_SHA256:
            raise ValueError("LST source archive checksum mismatch")
        with tarfile.open(archive) as tar:
            tar.extractall(temporary / "source", filter="data")
        source = next((temporary / "source").iterdir())
        env = os.environ.copy()
        env["LST_AI_SKIP_FASTSURFER"] = "1"
        run(
            "-m", "pip", "install", "--no-deps", "--no-build-isolation", source, env=env
        )
    run("-m", "pip", "check")
    run(
        "-c",
        'from uniform_tissue_workbench.lst_adapter import verify_runtime; print("Pinned LST runtime verified:", verify_runtime())',
    )
    if not a.skip_models:
        run(
            "-m",
            "uniform_tissue_workbench",
            "pipeline-models",
            "fetch",
            "--cache",
            a.cache,
        )
        run(
            "-m",
            "uniform_tissue_workbench",
            "pipeline-models",
            "doctor",
            "--cache",
            a.cache,
        )
    print("\nEnvironment:", python, "\nModel cache:", a.cache)
    print(
        "Example command:\n"
        + shlex.join(
            [
                str(python),
                "-m",
                "uniform_tissue_workbench",
                "pipeline",
                "--t1",
                "T1.nii.gz",
                "--t2",
                "T2.nii.gz",
                "--flair",
                "FLAIR.nii.gz",
                "--forknet-weights",
                str(a.cache / "forknet"),
                "--lst-models",
                str(a.cache / "lst"),
                "--hdbet-models",
                str(a.cache / "hd-bet"),
                "--output",
                "new_result",
            ]
        )
    )


if __name__ == "__main__":
    main()
