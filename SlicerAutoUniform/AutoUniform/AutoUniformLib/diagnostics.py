"""Local per-session logs, including native crash tracebacks when available."""

from datetime import datetime, timezone
from pathlib import Path
import faulthandler, os, sys, tempfile, uuid

from ._version import __version__ as DESKTOP_VERSION

_handle = None
_path = None


def enable():
    global _handle, _path
    if _handle is not None:
        return str(_path)
    base = (
        os.environ.get("LOCALAPPDATA")
        or os.environ.get("XDG_STATE_HOME")
        or str(Path.home() / ".local/state")
    )
    for root in [
        Path(base) / "AutoUniform" / "logs",
        Path(tempfile.gettempdir()) / "AutoUniform" / "logs",
    ]:
        handle = None
        try:
            root.mkdir(parents=True, exist_ok=True)
            name = (
                "AutoUniform-"
                + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
                + "-"
                + str(os.getpid())
                + "-"
                + uuid.uuid4().hex[:6]
                + ".log"
            )
            path = root / name
            handle = path.open("a", encoding="utf-8", buffering=1)
            faulthandler.enable(file=handle, all_threads=True)
            _path = path
            _handle = handle
            record(
                "Session started",
                "Desktop " + DESKTOP_VERSION + "; Python " + sys.version.split()[0],
            )
            return str(path)
        except (OSError, RuntimeError, ValueError):
            if handle is not None:
                handle.close()
    return ""


def record(event, details=""):
    if _handle is None:
        return
    try:
        stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        _handle.write(stamp + " " + str(event) + "\n")
        if details:
            _handle.write(str(details)[-32000:] + "\n")
        _handle.flush()
    except (OSError, ValueError):
        pass


def log_path():
    return str(_path) if _path is not None else ""
