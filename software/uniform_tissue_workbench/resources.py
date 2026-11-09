"""Read-only resource observations; never change WSL limits or inference settings."""

import os
from pathlib import Path
import re
import shutil

GIB = 1024**3


def memory_snapshot():
    total = available = None
    try:
        fields = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, value = line.split(":", 1)
            fields[key] = int(value.split()[0]) * 1024
        total, available = fields.get("MemTotal"), fields.get("MemAvailable")
    except (OSError, ValueError, IndexError):
        try:
            total = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
            available = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        except (AttributeError, OSError, ValueError):
            pass
    limit = used = None
    try:
        text = Path("/sys/fs/cgroup/memory.max").read_text().strip()
        if text != "max":
            limit = int(text)
            used = int(Path("/sys/fs/cgroup/memory.current").read_text().strip())
            available = (
                min(available, max(0, limit - used))
                if available is not None
                else max(0, limit - used)
            )
    except (OSError, ValueError):
        pass
    return dict(
        total_bytes=total,
        available_bytes=available,
        cgroup_limit_bytes=limit,
        cgroup_used_bytes=used,
    )


def resource_snapshot(directory):
    target = Path(directory).expanduser().absolute()
    existing = target
    while not existing.exists() and existing != existing.parent:
        existing = existing.parent
    if not existing.is_dir():
        raise ValueError("The output location must be a directory")
    disk = shutil.disk_usage(existing)
    memory = memory_snapshot()
    mounted = bool(re.match(r"^/mnt/[A-Za-z](?:/|$)", str(target)))
    warnings = []
    if disk.free < 10 * GIB:
        warnings.append(
            "Less than 10 GiB is free on the output filesystem; analysis can require substantial intermediate storage."
        )
    if memory["available_bytes"] is not None and memory["available_bytes"] < 8 * GIB:
        warnings.append(
            "Less than 8 GiB is currently available to the processing environment; neural inference may run out of memory."
        )
    if mounted:
        warnings.append(
            "The output is on a Windows-mounted drive. Linux-native storage can improve WSL I/O performance; this release does not move your project automatically."
        )
    return dict(
        format="auto-uniform-resources-v1",
        memory=memory,
        output_disk=dict(total_bytes=disk.total, free_bytes=disk.free),
        Windows_mounted_output=mounted,
        warnings=warnings,
        thresholds_are_advisory=True,
        peak_requirements_measured=False,
        WSL_limits_changed=False,
    )
