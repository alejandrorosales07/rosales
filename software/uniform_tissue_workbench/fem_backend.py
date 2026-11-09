"""Separately downloaded, pinned ROAST CGAL and official GetDP executables."""

from pathlib import Path
import json, platform, shutil, subprocess, tarfile, tempfile
from .core import sha256, json_write
from .pipeline_models import fetch_file

REGISTRY = json.loads(Path(__file__).with_name("fem_backend.json").read_text())


def default_cache():
    return Path.home() / ".cache/auto-uniform/fem/0170"


def verify(cache):
    if platform.system() != "Linux" or platform.machine() not in ["x86_64", "amd64"]:
        raise ValueError("Pinned FEM binaries require Linux x86_64 or x86_64 WSL")
    root = Path(cache).expanduser().resolve()
    paths = {}
    for name, key in [("cgalmesh", "cgalmesh"), ("getdp", "getdp_binary")]:
        p = root / name
        r = REGISTRY[key]
        if (
            not p.is_file()
            or not p.resolve().is_relative_to(root)
            or p.stat().st_size != r["size"]
            or sha256(p) != r["sha256"]
        ):
            raise ValueError("Missing or changed FEM executable: " + name)
        paths[name] = p
    return paths


def doctor(cache=None):
    paths = verify(cache or default_cache())
    r = subprocess.run(
        [str(paths["getdp"]), "-version"], capture_output=True, text=True, timeout=15
    )
    if r.returncode or (r.stdout + r.stderr).strip() != "3.5.0":
        raise RuntimeError("Pinned GetDP cannot run on this host")
    r = subprocess.run(
        [str(paths["cgalmesh"])], capture_output=True, text=True, timeout=15
    )
    if r.returncode not in [0, 1] or "cgal" not in (r.stdout + r.stderr).lower():
        raise RuntimeError("Pinned CGAL cannot run on this host")
    return dict(
        status="ready",
        GetDP="3.5.0",
        CGAL="ROAST pinned cgalmesh",
        platform="Linux x86_64",
        binaries={k: dict(path=str(v), sha256=sha256(v)) for k, v in paths.items()},
        official_ROAST_MATLAB_entrypoint_used=False,
    )


def fetch(cache=None):
    root = Path(cache or default_cache()).expanduser().absolute()
    if root.exists():
        verify(root)
        return doctor(root)
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".fem-download-", dir=root.parent
    ) as temporary:
        work = Path(temporary)
        for name, key in [("cgalmesh", "cgalmesh"), ("getdp.tgz", "getdp.tgz")]:
            r = REGISTRY[key]
            fetch_file(work / name, r["url"], r["sha256"], size=r["size"])
        with tarfile.open(work / "getdp.tgz") as z:
            if sum(r.size for r in z.getmembers()) > 150_000_000:
                raise ValueError("Unexpected GetDP archive size")
            z.extractall(work / "unpacked", filter="data")
        found = list((work / "unpacked").glob("*/bin/getdp"))
        if len(found) != 1:
            raise ValueError("Unexpected GetDP archive layout")
        shutil.copyfile(found[0], work / "getdp")
        shutil.copyfile(
            next((work / "unpacked").glob("*/share/doc/getdp/LICENSE.txt")),
            work / "GetDP_LICENSE.txt",
        )
        for name in ["cgalmesh", "getdp"]:
            (work / name).chmod(0o755)
        shutil.rmtree(work / "unpacked")
        (work / "getdp.tgz").unlink()
        verify(work)
        json_write(work / "registry.json", REGISTRY)
        work.rename(root)
    return doctor(root)
