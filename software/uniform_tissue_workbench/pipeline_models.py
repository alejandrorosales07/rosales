"""Verified downloads of separate upstream models; no model weights in this package."""

from pathlib import Path
import hashlib, json, os, tempfile, urllib.request, zipfile
from .core import sha256

PACKAGE = Path(__file__).resolve().parent


def fetch_file(path, url, digest, *, size=None, opener=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if sha256(path) != digest or (size is not None and path.stat().st_size != size):
            raise ValueError("Existing cached model is changed: " + str(path))
        return path
    opener = urllib.request.urlopen if opener is None else opener
    staged = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=".download-", delete=False
        ) as f:
            staged = Path(f.name)
            total = 0
            with opener(
                urllib.request.Request(
                    url, headers={"User-Agent": "AutoUniformResearch/0.15"}
                ),
                timeout=180,
            ) as source:
                while chunk := source.read(1024 * 1024):
                    total += len(chunk)
                    if total > (size if size is not None else 500000000):
                        raise ValueError("Model exceeds download budget")
                    f.write(chunk)
            f.flush()
            os.fsync(f.fileno())
        if sha256(staged) != digest or (size is not None and total != size):
            raise ValueError("Downloaded model checksum or size mismatch")
        os.link(staged, path)
        return path
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)


def fetch(cache, backend="all", progress=None):
    if backend not in ["forknet", "lst", "all"]:
        raise ValueError("Unknown backend")
    root = Path(cache).expanduser().absolute()
    result = {}
    if backend in ["forknet", "all"]:
        registry = json.loads((PACKAGE / "forknet_registry.json").read_text())
        for r in registry["files"]:
            if progress:
                progress(dict(stage="download_ForkNet", file=r["filename"]))
            fetch_file(
                root / "forknet" / r["filename"], r["url"], r["sha256"], size=r["bytes"]
            )
        result["forknet_weights"] = str(root / "forknet")
        result["ForkNet_reuse_note"] = (
            "Upstream repository has no explicit license file. Weights remain separate; confirm upstream reuse terms before redistribution or deployment."
        )
    if backend in ["lst", "all"]:
        registry = json.loads((PACKAGE / "lst_models_registry.json").read_text())
        target = root / "lst"
        target.mkdir(parents=True, exist_ok=True)
        for name, h in registry["files"].items():
            if (target / name).exists() and sha256(target / name) != h:
                raise ValueError("Existing LST model changed: " + name)
        if not all((target / name).is_file() for name in registry["files"]):
            archive = fetch_file(
                root / "lst_data.zip",
                registry["url"],
                registry["bundle_sha256"],
                size=175830136,
            )
            with (
                zipfile.ZipFile(archive) as z,
                tempfile.TemporaryDirectory(dir=root, prefix=".extract-") as folder,
            ):
                allowed = set(registry["files"])
                if {i.filename for i in z.infolist() if not i.is_dir()} != allowed:
                    raise ValueError("Unexpected LST archive members")
                for name, h in registry["files"].items():
                    member = z.getinfo(name)
                    if (
                        member.file_size > 200000000
                        or ((member.external_attr >> 16) & 0o170000) == 0o120000
                    ):
                        raise ValueError("Invalid LST archive member")
                    temp = Path(folder) / Path(name).name
                    with z.open(name) as source, temp.open("wb") as f:
                        while b := source.read(1024 * 1024):
                            f.write(b)
                    if sha256(temp) != h:
                        raise ValueError("LST member checksum mismatch")
                    dest = target / name
                    dest.parent.mkdir(exist_ok=True)
                    if not dest.exists():
                        os.link(temp, dest)
        for r in json.loads((PACKAGE / "hd_bet_registry.json").read_text()):
            if progress:
                progress(dict(stage="download_HD_BET", file=r["filename"]))
            fetch_file(
                root / "hd-bet" / r["filename"], r["url"], r["sha256"], size=r["size"]
            )
        result.update(lst_models=str(target), hdbet_models=str(root / "hd-bet"))
    return result


def doctor(weights=None, lst_models=None, hdbet=None):
    import importlib.util, importlib.metadata

    dependencies = ["numpy", "scipy", "nibabel", "torch", "h5py", "SimpleITK"]
    missing = [k for k in dependencies if importlib.util.find_spec(k) is None]
    result = dict(
        status="missing_dependencies" if missing else "ready",
        missing=missing,
        versions={
            k: importlib.metadata.version(k) for k in dependencies if k not in missing
        },
    )
    if weights:
        from .forknet import verify_weights

        result["ForkNet_weights"] = str(verify_weights(weights))
    if lst_models or hdbet:
        if not lst_models or not hdbet:
            raise ValueError("Both LST and HD-BET cache paths required")
        from .lst_adapter import verify_runtime, verify_models

        result["LST_runtime"] = str(verify_runtime())
        verify_models(lst_models, hdbet)
        result["LST_models_verified"] = True
    return result
