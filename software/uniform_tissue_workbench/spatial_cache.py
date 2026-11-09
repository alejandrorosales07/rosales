"""Bounded, operation-local memoization of exact geometry calculations.

No files or validity checks are cached. Keys include every input byte and
calculation parameter; callers receive private arrays. No process-wide cache.
"""

from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
import hashlib
import json
import numpy as np

DEFAULT_BUDGET = 128 * 1024 * 1024
_workspace = ContextVar("geometry_workspace", default=None)
_DISABLED = object()


class Workspace:
    def __init__(self, budget_bytes):
        if type(budget_bytes) is not int or budget_bytes < 0:
            raise ValueError("Nonnegative integer cache budget required")
        self.budget = budget_bytes
        self.entries = OrderedDict()
        self.bytes = 0
        self.stats = dict(hits=0, misses=0, evictions=0, peak_bytes=0)

    def get(self, name, arrays, parameters, compute):
        digest = hashlib.sha256(
            json.dumps(
                [name, parameters],
                sort_keys=True,
                allow_nan=False,
                separators=(",", ":"),
            ).encode()
        )
        for value in arrays:
            array = np.ascontiguousarray(value)
            if array.dtype.hasobject:
                raise ValueError("Numeric geometry arrays required")
            digest.update(json.dumps([array.dtype.str, array.shape]).encode())
            digest.update(memoryview(array).cast("B"))
        key = digest.digest()
        if key in self.entries:
            self.stats["hits"] += 1
            value = self.entries.pop(key)
            self.entries[key] = value
            return value.copy(order="K")
        self.stats["misses"] += 1
        value = compute()
        if value.nbytes <= self.budget:
            while self.entries and self.bytes + value.nbytes > self.budget:
                _, old = self.entries.popitem(last=False)
                self.bytes -= old.nbytes
                self.stats["evictions"] += 1
            cached = value.copy(order="K")
            cached.flags.writeable = False
            self.entries[key] = cached
            self.bytes += cached.nbytes
            self.stats["peak_bytes"] = max(self.stats["peak_bytes"], self.bytes)
        return value


@contextmanager
def geometry_cache(*, enabled=True, budget_bytes=DEFAULT_BUDGET, statistics=None):
    current = _workspace.get()
    owner = enabled and current is None
    workspace = Workspace(budget_bytes) if owner else current
    if not enabled:
        workspace = _DISABLED
    token = _workspace.set(workspace)
    try:
        yield workspace
    finally:
        _workspace.reset(token)
        if statistics is not None and isinstance(workspace, Workspace):
            statistics.update(workspace.stats)
        if owner:
            workspace.entries.clear()
            workspace.bytes = 0


def scoped_geometry(function):
    @wraps(function)
    def wrapped(*args, **kwargs):
        with geometry_cache():
            return function(*args, **kwargs)

    return wrapped


def cache_statistics():
    current = _workspace.get()
    return dict(current.stats) if isinstance(current, Workspace) else {}


def cached_array(name, arrays, parameters, compute):
    current = _workspace.get()
    return (
        current.get(name, arrays, parameters, compute)
        if isinstance(current, Workspace)
        else compute()
    )


def distance_threshold(mask, spacing, margin, comparison="gt"):
    from scipy.ndimage import distance_transform_edt

    if comparison not in ("gt", "lt"):
        raise ValueError("Expected gt or lt distance comparison")
    spacing = tuple(float(v) for v in spacing)
    margin = float(margin)

    def calculate():
        distance = distance_transform_edt(mask, sampling=spacing)
        return distance > margin if comparison == "gt" else distance < margin

    return cached_array(
        "distance_threshold", [mask], [spacing, margin, comparison], calculate
    )
