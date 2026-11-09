"""Real crash/concurrency and terminal-record regressions; no MRI models."""

import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

from uniform_tissue_workbench import desktop_workflow as w


def child(code, *args):
    return subprocess.Popen(
        [sys.executable, "-u", "-c", code, *map(str, args)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def test_real_abrupt_writer_exit_releases_lock_without_deleting_file(tmp_path):
    code = (
        "import os,sys\n"
        "from uniform_tissue_workbench.desktop_workflow import ProjectStore\n"
        "with ProjectStore(sys.argv[1])._lock():os._exit(73)"
    )
    process = child(code, tmp_path)
    assert process.wait(timeout=15) == 73
    lock = tmp_path / ".AutoUniform.write.lock"
    owner = json.loads(lock.read_text())
    assert owner["pid"] == process.pid and owner["acquired_utc"]
    with w.ProjectStore(tmp_path)._lock():
        pass
    # Windows byte-range locks can prohibit reads through another file handle.
    assert json.loads(lock.read_text())["pid"] == os.getpid()
    # A persistent inode also allows creation after a first-write crash.
    assert w.ProjectStore(tmp_path).create("Recovered")["name"] == "Recovered"


def test_legacy_empty_lock_file_does_not_block_new_writer(tmp_path):
    (tmp_path / ".AutoUniform.write.lock").touch()
    assert w.ProjectStore(tmp_path).create("Legacy")["name"] == "Legacy"


def test_actual_competing_writer_is_never_treated_as_stale(tmp_path):
    code = (
        "import sys,time\n"
        "from uniform_tissue_workbench.desktop_workflow import ProjectStore\n"
        "with ProjectStore(sys.argv[1])._lock():\n"
        " print('locked',flush=True)\n"
        " time.sleep(30)\n"
    )
    process = child(code, tmp_path)
    try:
        assert process.stdout.readline().strip() == "locked"
        with pytest.raises(RuntimeError, match="Another application"):
            with w.ProjectStore(tmp_path)._lock():
                pytest.fail("A live writer was bypassed")
    finally:
        process.kill()
        process.wait(timeout=15)
    with w.ProjectStore(tmp_path)._lock():
        pass


def test_project_updates_are_serialized_between_processes(tmp_path):
    project = w.ProjectStore(tmp_path)
    project.create("Concurrent")
    code = (
        "import sys,time\n"
        "from uniform_tissue_workbench.desktop_workflow import ProjectStore,atomic_json\n"
        "store=ProjectStore(sys.argv[1])\n"
        "for _ in range(8):\n"
        " with store._lock():\n"
        "  r=store.read();n=r.get('counter',0);time.sleep(.01)\n"
        "  r['counter']=n+1;atomic_json(store.path,r)\n"
    )
    processes = [child(code, tmp_path) for _ in range(3)]
    try:
        for process in processes:
            _, error = process.communicate(timeout=30)
            assert process.returncode == 0, error
        assert project.read()["counter"] == 24
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=15)


@pytest.mark.parametrize(
    "trailer", ["warning after cleanup", '{"stage":"cleanup"}', "\u00fc warning\r\n"]
)
def test_marked_result_survives_trailing_warning_or_progress(trailer):
    value = {"status": "verified", "nested": {"a": 1}}
    assert (
        w.worker_result("ordinary log\n" + w.result_line(value) + "\n" + trailer)
        == value
    )


@pytest.mark.parametrize(
    "text",
    [
        '{"status":"verified"}\n{"stage":"cleanup"}\n',
        '{"stage":"cleanup"}\n',
        w.RESULT_PREFIX + '{"format":',
        w.RESULT_PREFIX + '{"format":"wrong","result":{}}',
        w.result_line({}) + "\n" + w.result_line({}),
        "ordinary log " + w.result_line({}),
    ],
)
def test_missing_malformed_or_ambiguous_terminal_records_are_refused(text):
    with pytest.raises(ValueError):
        w.worker_result(text)


def test_bootstrap_probe_runs_without_an_installed_workbench():
    process = subprocess.run(
        [sys.executable, "-I", "-c", w.python_probe_code()],
        capture_output=True,
        text=True,
        check=True,
    )
    record = w.worker_result(process.stdout + "\nshutdown warning\n")
    assert record["home"] == str(Path.home())
    assert record["version"] == list(sys.version_info[:2])


def test_desktop_flag_is_added_once_without_changing_literal_arguments():
    args = [
        "-m",
        "uniform_tissue_workbench",
        "desktop-inspect",
        "--case",
        "literal $(x) `name`",
    ]
    actual = w.desktop_arguments(args)
    assert actual == args[:2] + ["--worker-result"] + args[2:]
    assert w.desktop_arguments(actual) == actual
    assert w.desktop_arguments(["-c", "print('hello')"]) == ["-c", "print('hello')"]


def test_real_cli_private_result_and_public_json_contract():
    command = [sys.executable, "-m", "uniform_tissue_workbench"]
    private = subprocess.run(
        command + ["--worker-result", "model", "info"],
        capture_output=True,
        text=True,
        check=True,
    )
    public = subprocess.run(
        command + ["model", "info"], capture_output=True, text=True, check=True
    )
    assert w.worker_result(private.stdout + '\n{"stage":"cleanup"}') == json.loads(
        public.stdout
    )


def test_lock_descriptor_closes_even_when_explicit_unlock_fails(tmp_path, monkeypatch):
    original = w._kernel_lock
    acquired_descriptors = []

    def failing_unlock(fd, acquire):
        if acquire:
            acquired_descriptors.append(fd)
            return original(fd, True)
        raise OSError("simulated explicit unlock failure")

    monkeypatch.setattr(w, "_kernel_lock", failing_unlock)
    with pytest.raises(OSError, match="explicit unlock failure"):
        with w.ProjectStore(tmp_path)._lock():
            pass
    with pytest.raises(OSError):
        os.fstat(acquired_descriptors[0])
    monkeypatch.setattr(w, "_kernel_lock", original)
    with w.ProjectStore(tmp_path)._lock():
        pass
