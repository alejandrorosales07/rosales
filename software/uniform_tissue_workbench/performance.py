"""Diagnostic phase timings, independent of scientific results and settings."""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from pathlib import Path
import json
import os
import tempfile
import time
from .spatial_cache import cache_statistics

_recorder = ContextVar("performance_recorder", default=None)


class RunTimings:
    def __init__(self, directory, *, threads, device, progress=None):
        self.path = Path(directory) / "performance.json"
        self.threads, self.device, self.progress = threads, device, progress
        self.armed = False
        self.records, self.stack = [], []
        self.status = "running"

    def __enter__(self):
        self.start = time.perf_counter()
        self.token = _recorder.set(self)
        return self

    def write(self):
        if not self.armed:
            return
        record = dict(
            format="auto-uniform-performance-v1",
            status=self.status,
            elapsed_seconds=time.perf_counter() - self.start,
            threads=self.threads,
            device=self.device,
            phases=self.records,
            geometry_cache=cache_statistics(),
            timing_metadata_only=True,
            model_settings_changed=False,
            mask_smoothing=False,
        )
        temporary = None
        try:
            fd, temporary = tempfile.mkstemp(
                prefix=".performance-", dir=self.path.parent
            )
            with os.fdopen(fd, "w") as stream:
                json.dump(record, stream, indent=2, allow_nan=False)
                stream.write("\n")
            os.replace(temporary, self.path)
        except OSError:
            # Optional diagnostics must not mask a successful analysis or its error.
            pass
        finally:
            if temporary is not None:
                try:
                    Path(temporary).unlink(missing_ok=True)
                except OSError:
                    pass

    def __exit__(self, kind, value, traceback):
        self.status = "failed" if kind is not None else "complete"
        try:
            self.write()
        finally:
            _recorder.reset(self.token)


@contextmanager
def phase(name):
    recorder = _recorder.get()
    if recorder is None:
        yield
        return
    row = dict(
        id=len(recorder.records),
        name=name,
        parent_id=recorder.stack[-1] if recorder.stack else None,
        status="running",
    )
    recorder.records.append(row)
    recorder.stack.append(row["id"])
    started = time.perf_counter()
    try:
        yield
    except BaseException:
        row["status"] = "failed"
        raise
    else:
        row["status"] = "complete"
    finally:
        row["elapsed_seconds"] = time.perf_counter() - started
        recorder.stack.pop()
        recorder.write()


def timed_phase(name):
    def decorate(function):
        @wraps(function)
        def wrapped(*args, **kwargs):
            with phase(name):
                return function(*args, **kwargs)

        return wrapped

    return decorate
