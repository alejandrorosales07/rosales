"""Checksum-pinned FastSurfer source and weights, separate from the LST runtime."""

from pathlib import Path
import json, os, re, shutil, subprocess, tarfile, tempfile
from .core import sha256, json_write
from .pipeline_models import fetch_file

PACKAGE = Path(__file__).resolve().parent
REGISTRY = json.loads((PACKAGE / "regions_backend.json").read_text())


def default_cache():
    return Path.home() / ".cache/auto-uniform/models/pipeline/regions"


def verify_cache(cache):
    cache = Path(cache).expanduser().resolve()
    source = cache / "source"
    weights = {}
    for relative, expected in REGISTRY["source_files_sha256"].items():
        path = source / relative
        if (
            not path.is_file()
            or not path.resolve().is_relative_to(source)
            or sha256(path) != expected
        ):
            raise ValueError("FastSurfer source missing or changed: " + relative)
    for row in REGISTRY["weights"]:
        path = cache / "weights" / row["filename"]
        if (
            not path.is_file()
            or path.stat().st_size != row["size"]
            or sha256(path) != row["sha256"]
        ):
            raise ValueError("FastSurfer weight missing or changed: " + row["filename"])
        plane = next(
            p for p in ("axial", "coronal", "sagittal") if p in row["filename"]
        )
        weights[plane] = path
    return source, weights


def fetch(cache, progress=None):
    cache = Path(cache).expanduser().absolute()
    if cache.exists():
        verify_cache(cache)
        return dict(status="verified_existing", cache=str(cache))
    cache.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".region-models-", dir=cache.parent
    ) as temporary:
        work = Path(temporary)
        archive = work / "source.tar.gz"
        fetch_file(
            archive,
            REGISTRY["source_url"],
            REGISTRY["source_sha256"],
            size=REGISTRY["source_size"],
        )
        with tarfile.open(archive) as tar:
            if sum(m.size for m in tar.getmembers()) > 150_000_000:
                raise ValueError("Unexpected source archive size")
            tar.extractall(work / "unpack", filter="data")
        children = list((work / "unpack").iterdir())
        if len(children) != 1:
            raise ValueError("Unexpected source layout")
        children[0].rename(work / "source")
        shutil.rmtree(work / "unpack")
        archive.unlink()
        for row in REGISTRY["weights"]:
            if progress:
                progress(dict(stage="region_models", file=row["filename"]))
            fetch_file(
                work / "weights" / row["filename"],
                row["url"],
                row["sha256"],
                size=row["size"],
            )
        verify_cache(work)
        json_write(work / "registry.json", REGISTRY)
        work.rename(cache)
    return dict(status="ready", cache=str(cache), release=REGISTRY["release"])


def doctor(python, cache=None):
    python = Path(python).expanduser().absolute()
    if not python.is_file():
        raise FileNotFoundError("Region inference Python executable required")
    code = "import importlib.metadata as m,json; import torch,torchvision,nibabel,scipy,skimage,pandas,torchio,h5py,yacs.config; print(json.dumps({n:m.version(n) for n in ['torch','torchvision','numpy','scipy','nibabel','scikit-image','pandas']}))"
    env = os.environ.copy()
    for key in ["PYTHONHOME", "PYTHONPATH"]:
        env.pop(key, None)
    env.update(PYTHONNOUSERSITE="1", OPENBLAS_NUM_THREADS="1")
    result = subprocess.run(
        [str(python), "-c", code], env=env, capture_output=True, text=True, timeout=90
    )
    if result.returncode:
        raise RuntimeError("Region environment is incomplete: " + result.stderr[-1800:])
    versions = json.loads(result.stdout.strip().splitlines()[-1])
    expected = {
        "torch": "2.14.0",
        "torchvision": "0.29.0",
        "numpy": "2.3.5",
        "scipy": "1.17.0",
        "nibabel": "5.4.0",
        "scikit-image": "0.25.2",
        "pandas": "2.3.3",
    }
    for name, value in expected.items():
        if versions[name].split("+")[0] != value:
            raise ValueError("Untested region runtime: " + name + "=" + versions[name])
    if cache is not None:
        verify_cache(cache)
    return dict(
        status="ready",
        versions=versions,
        python=str(python),
        backend_release=REGISTRY["release"],
    )


def infer(t1, output, python, cache, threads=4, progress=None):
    if type(threads) is not int or not 1 <= threads <= 16:
        raise ValueError("Use 1 to 16 region inference threads")
    source, weights = verify_cache(cache)
    runtime = doctor(python)
    output = Path(output).resolve()
    request = dict(
        T1=str(Path(t1).resolve()),
        output=str(output / "backend"),
        source=str(source),
        source_commit=REGISTRY["source_commit"],
        weights={k: str(v) for k, v in weights.items()},
        threads=threads,
    )
    json_write(output / "request.json", request)
    env = os.environ.copy()
    for key in ["PYTHONHOME", "PYTHONPATH"]:
        env.pop(key, None)
    env.update(PYTHONNOUSERSITE="1", PYTHONHASHSEED="1729", OPENBLAS_NUM_THREADS="1")
    command = [
        str(Path(python).expanduser().absolute()),
        "-u",
        str(PACKAGE / "regions_worker.py"),
        str(output / "request.json"),
    ]
    with (output / "inference.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        )
        plane = "starting"
        try:
            for line in process.stdout:
                log.write(line)
                log.flush()
                match = re.search(r"Run (axial|coronal|sagittal) prediction", line)
                if match:
                    plane = match.group(1)
                if progress and (
                    "prediction" in line.lower() or "Successfully saved" in line
                ):
                    progress(dict(stage="parcellation", detail=line.strip()[-350:]))
                batch = re.search(r"(\d+)/(\d+)", line)
                if progress and batch and ("batch/s" in line or "s/batch" in line):
                    done, total = map(int, batch.groups())
                    if done % 16 == 0 or done == total:
                        progress(
                            dict(
                                stage="parcellation",
                                plane=plane,
                                completed=done,
                                total=total,
                            )
                        )
            code = process.wait()
        except BaseException:
            process.terminate()
            process.wait(timeout=15)
            raise
    if code:
        raise RuntimeError(
            "Region inference failed; inspect " + str(output / "inference.log")
        )
    for name in ["regions_model.nii.gz", "brain_support_model.nii.gz", "runtime.json"]:
        if not (output / "backend" / name).is_file():
            raise ValueError("Missing region result: " + name)
    json_write(
        output / "backend_verification.json",
        dict(
            runtime=runtime,
            source_commit=REGISTRY["source_commit"],
            model_sha256={r["filename"]: r["sha256"] for r in REGISTRY["weights"]},
            original_T1_sha256=sha256(t1),
            inference_code_sha256=sha256(PACKAGE / "regions_worker.py"),
        ),
    )
    return output / "backend"
