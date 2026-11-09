"""Advisory resource observations and copied-diagnostic privacy defaults."""

import json
from pathlib import Path
from types import SimpleNamespace

from uniform_tissue_workbench import resources as r
from uniform_tissue_workbench.desktop_experience import (
    readable_failure,
    shareable_diagnostics,
)


def test_memory_observations_respect_an_existing_cgroup_limit(monkeypatch):
    files = {
        "/proc/meminfo": "MemTotal: 32768000 kB\nMemAvailable: 16384000 kB\n",
        "/sys/fs/cgroup/memory.max": str(4 * r.GIB),
        "/sys/fs/cgroup/memory.current": str(3 * r.GIB),
    }
    monkeypatch.setattr(
        Path, "read_text", lambda path, **kwargs: files[path.as_posix()]
    )
    report = r.memory_snapshot()
    assert report["available_bytes"] == r.GIB
    assert report["cgroup_limit_bytes"] == 4 * r.GIB


def test_unknown_cgroup_limit_does_not_replace_linux_memory_observation(monkeypatch):
    files = {
        "/proc/meminfo": "MemTotal: 32768000 kB\nMemAvailable: 16384000 kB\n",
        "/sys/fs/cgroup/memory.max": "max",
    }
    monkeypatch.setattr(
        Path, "read_text", lambda path, **kwargs: files[path.as_posix()]
    )
    assert r.memory_snapshot()["available_bytes"] == 16384000 * 1024


def test_low_resources_are_explicit_advice_without_changing_limits(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        r.shutil,
        "disk_usage",
        lambda path: SimpleNamespace(total=100 * r.GIB, free=2 * r.GIB),
    )
    monkeypatch.setattr(
        r,
        "memory_snapshot",
        lambda: dict(total_bytes=8 * r.GIB, available_bytes=2 * r.GIB),
    )
    target = tmp_path / "uncreated" / "result"
    report = r.resource_snapshot(target)
    assert len(report["warnings"]) == 2 and not target.exists()
    assert (
        report["thresholds_are_advisory"]
        and report["peak_requirements_measured"] is False
    )
    assert report["WSL_limits_changed"] is False


def test_large_available_resources_do_not_create_arbitrary_guarantees(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        r.shutil,
        "disk_usage",
        lambda path: SimpleNamespace(total=100 * r.GIB, free=80 * r.GIB),
    )
    monkeypatch.setattr(
        r,
        "memory_snapshot",
        lambda: dict(total_bytes=32 * r.GIB, available_bytes=16 * r.GIB),
    )
    report = r.resource_snapshot(tmp_path)
    assert report["warnings"] == [] and report["peak_requirements_measured"] is False


def test_copied_diagnostics_omit_configuration_paths_and_known_participants():
    config = dict(
        wsl=True,
        python="/home/alejandro/.venvs/tools/bin/python",
        cache=r"C:\Users\alero\Models",
        backend_version="0.24.5",
    )
    log = 'John Smith failed at C:\\Users\\alero\\MRI data\\John Smith_T1.nii.gz\n{"case_name":"ON00400","stage":"review"}\nfile /home/alejandro/MRI data/input.nii.gz failed\n'
    result = shareable_diagnostics(
        config,
        log,
        application="Auto Uniform",
        slicer_version="5.12.4",
        platform="nt",
        sensitive_values=["John Smith"],
    )
    text = json.dumps(result)
    assert all(
        s not in text
        for s in ["John Smith", "ON00400", "alejandro", "alero", "input.nii.gz"]
    )
    assert result["setup"]["configured"]["python"] is True
    assert result["configuration_paths_omitted"] and result["review_before_sharing"]


def test_unknown_absolute_and_network_paths_are_redacted_from_copied_logs():
    result = shareable_diagnostics(
        {},
        "file /mnt/c/Users/Someone/scan.nii.gz\nfile \\\\server\\private participant\\scan.nii.gz",
        application="Auto Uniform",
        slicer_version="5.12.4",
        platform="nt",
    )
    assert all(
        s not in result["log"] for s in ["Someone", "private participant", "server"]
    )


def test_memory_termination_is_identified_without_claiming_a_proven_cause():
    assert (
        readable_failure("MemoryError allocating array")[0]
        == "The processing environment ran out of memory"
    )
    title, action = readable_failure("Processing failed. exit_code=137")
    assert (
        title == "The processing worker was terminated"
        and "cannot establish the cause" in action
    )


def test_redacted_file_paths_preserve_following_error_context():
    cases = [
        (
            "Cannot read /home/Alice/MRI data/input.nii.gz because the grid differs",
            "because the grid differs",
        ),
        (
            r"Cannot read C:\Users\Alice\MRI data\input.nii.gz: permission denied",
            ": permission denied",
        ),
        (
            'File "/home/Alice/private/worker.py", line 42: RuntimeError: bad grid',
            "line 42: RuntimeError: bad grid",
        ),
        (
            r'File "C:\Users\Alice\private\worker.py": RuntimeError: bad grid',
            "RuntimeError: bad grid",
        ),
    ]
    for log, suffix in cases:
        report = shareable_diagnostics(
            {}, log, application="Auto Uniform", slicer_version="5.12.4", platform="nt"
        )
        assert suffix in report["log"]
        assert "Alice" not in report["log"] and "private" not in report["log"]


def test_diagnostic_redaction_does_not_erase_units_or_public_download_hosts():
    log = "Current density / Jbrain uses A/m². Download failed: https://download.slicer.org/bitstream/public"
    report = shareable_diagnostics(
        {}, log, application="Auto Uniform", slicer_version="5.12.4", platform="nt"
    )
    assert report["log"] == log


def test_runtime_mismatch_has_specific_actionable_update_guidance():
    from uniform_tissue_workbench.desktop_experience import readable_failure

    title, action = readable_failure(
        "Processing failed exit_code=78\nAUTO_UNIFORM_RUNTIME_MISMATCH_V1 {}"
    )
    assert title == "Processing tools do not match this app"
    assert "Setup" in action and "Existing model downloads" in action
