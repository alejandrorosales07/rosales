"""Pinned external GRACE model; verified atomic downloads, no bundled weights."""

from pathlib import Path
import hashlib, os, tempfile, urllib.request

MODEL = dict(
    id="grace-monai150-v1.0.1",
    name="GRACE",
    source="https://github.com/lab-smile/GRACE",
    release="https://github.com/lab-smile/GRACE/releases/tag/v1.0.1",
    url="https://github.com/lab-smile/GRACE/releases/download/v1.0.1/GRACE_MONAI150.pth",
    filename="GRACE_MONAI150.pth",
    sha256="700448630c2562d41f9acc692184db1dce3851151be9b58cee7db5cc182af59d",
    bytes=484140343,
    foreground_classes=11,
    classes_including_background=12,
    patch_size=[64] * 3,
    model_spacing_mm=[1.0] * 3,
    torch="2.6.0",
    monai="1.5.0",
    ontology="grace-11-v1",
    weight_license="Non-commercial academic/internal research and evaluation only; no redistribution or production/clinical deployment",
    license_url="https://github.com/lab-smile/GRACE/blob/main/MODEL_LICENSE",
    training_population="Older adult T1-weighted head MRI; new populations require evaluation",
)


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_weights(path, model=None):
    m = MODEL if model is None else model
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(
            "Model weights missing; run uniform-tissues model fetch --cache DIRECTORY or supply --weights FILE."
        )
    if p.stat().st_size != m["bytes"] or digest(p) != m["sha256"]:
        raise ValueError("Model weights do not match pinned size and SHA-256")
    return p.resolve()


def fetch_weights(cache, model=None, opener=None):
    m = MODEL if model is None else model
    opener = urllib.request.urlopen if opener is None else opener
    cache = Path(cache).expanduser().absolute()
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / m["filename"]
    if target.exists():
        return verify_weights(target, m)
    staged = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=cache, prefix=".model-", delete=False
        ) as f:
            staged = Path(f.name)
            total = 0
            request = urllib.request.Request(
                m["url"], headers={"User-Agent": "AutoUniformResearch/0.13"}
            )
            with opener(request, timeout=60) as response:
                while chunk := response.read(4 * 1024 * 1024):
                    total += len(chunk)
                    if total > m["bytes"]:
                        raise ValueError("Model download exceeds pinned size")
                    f.write(chunk)
            f.flush()
            os.fsync(f.fileno())
        verify_weights(staged, m)
        os.link(staged, target)
        return verify_weights(target, m)
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)


def default_cache():
    return Path.home() / ".cache" / "auto-uniform" / "models"
