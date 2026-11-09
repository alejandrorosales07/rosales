"""Execute the actual desktop launch method through its real private wrapper."""

import ast
import codecs
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import uuid

from uniform_tissue_workbench import desktop_workflow as w
from uniform_tissue_workbench import desktop_experience as x

ROOT = Path(__file__).resolve().parents[2]


def actual_launch_method(name):
    """Load the shipped method without replacing its command-construction code."""
    source = ROOT / "SlicerAutoUniform/AutoUniform/AutoUniform.py"
    module = ast.parse(source.read_text())
    cls = next(
        n
        for n in module.body
        if isinstance(n, ast.ClassDef) and n.name == "AutoUniformWidget"
    )
    node = next(
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name
    )
    tree = ast.Module(body=[node], type_ignores=[])
    namespace = dict(
        w=w,
        x=x,
        Path=Path,
        uuid=uuid,
        codecs=codecs,
        ROOT=source.parent,
        qt=SimpleNamespace(QProcess=SimpleNamespace(NotRunning=0)),
        d=SimpleNamespace(record=lambda *args: None),
    )
    exec(compile(tree, str(source), "exec"), namespace)
    return namespace[name]


class RealProcess:
    def state(self):
        return 0

    def setProgram(self, program):
        self.program = program

    def setArguments(self, arguments):
        self.arguments = arguments

    def start(self):
        self.child = subprocess.Popen(
            [self.program, *self.arguments],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )


class LaunchHost:
    invocation = actual_launch_method("invocation")
    verify_bundle = actual_launch_method("verify_bundle")
    _worker = actual_launch_method("_worker")

    def __init__(self, root):
        self.temp = SimpleNamespace(name=str(root))
        self.process = RealProcess()
        self.cancel_pending = False
        self.progress = SimpleNamespace(setRange=lambda *args: None)
        self.status = SimpleNamespace(text="", setStyleSheet=lambda *args: None)
        self.elapsed = SimpleNamespace(text="")

    def config(self):
        return dict(wsl=False, distribution="")

    def mapped(self, path):
        return str(path)

    def _busy(self, value):
        self.busy = value


def test_actual_widget_worker_reaches_real_cli_with_inner_result_marker(tmp_path):
    host = LaunchHost(tmp_path)
    host._worker(
        sys.executable,
        ["-m", "uniform_tissue_workbench", "model", "info"],
        "Regression probe",
        lambda text: None,
    )
    stdout, stderr = host.process.child.communicate(timeout=30)
    assert host.process.child.returncode == 0, stderr
    separator = host.process.arguments.index("--")
    assert host.process.arguments[separator + 1 : separator + 5] == [
        sys.executable,
        "-m",
        "uniform_tissue_workbench",
        "--worker-result",
    ]
    assert "--worker-result" not in host.process.arguments[:separator]
    assert w.worker_result(stdout + '\nwarning after exit\n{"stage":"cleanup"}')
    assert w.read_json(host.job["control"])["status"] == "finished"


def test_actual_widget_bootstrap_probe_does_not_require_workbench_cli_flag(tmp_path):
    host = LaunchHost(tmp_path)
    host._worker(
        sys.executable, ["-c", w.python_probe_code()], "Bootstrap", lambda text: None
    )
    stdout, stderr = host.process.child.communicate(timeout=30)
    assert host.process.child.returncode == 0, stderr
    assert "--worker-result" not in host.process.arguments
    assert w.worker_result(stdout)["version"] == list(sys.version_info[:2])


def test_actual_wrapper_preserves_failure_instead_of_faking_terminal_success(tmp_path):
    host = LaunchHost(tmp_path)
    host._worker(
        sys.executable,
        ["-c", "raise SystemExit(17)"],
        "Failure probe",
        lambda text: None,
    )
    stdout, _ = host.process.child.communicate(timeout=30)
    assert host.process.child.returncode == 17
    assert not stdout.strip()
    assert w.read_json(host.job["control"])["status"] == "finished"


def test_old_runtime_is_rejected_before_its_cli_executes(tmp_path, monkeypatch):
    old = tmp_path / "old_runtime"
    package = old / "uniform_tissue_workbench"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("__version__ = '0.24.2'\n")
    sentinel = tmp_path / "old_cli_was_called"
    (package / "__main__.py").write_text(
        "from pathlib import Path\nPath(" + repr(str(sentinel)) + ").touch()\n"
    )
    monkeypatch.setenv("PYTHONPATH", str(old))
    host = LaunchHost(tmp_path)
    host._worker(
        sys.executable,
        ["-m", "uniform_tissue_workbench", "model", "info"],
        "Old runtime",
        lambda text: None,
    )
    out, err = host.process.child.communicate(timeout=30)
    assert host.process.child.returncode == 78
    assert "AUTO_UNIFORM_RUNTIME_MISMATCH_V1" in err
    assert x.APP_VERSION in err and "0.24.2" in err
    assert not sentinel.exists() and not out.strip()
    assert w.read_json(host.job["control"])["status"] == "finished"


def test_missing_runtime_has_update_guidance_without_argparse_failure(
    tmp_path, monkeypatch
):
    import venv

    runtime = tmp_path / "bare_runtime"
    venv.EnvBuilder(with_pip=False).create(runtime)
    python = runtime / (
        "Scripts/python.exe" if sys.platform == "win32" else "bin/python"
    )
    monkeypatch.delenv("PYTHONPATH", raising=False)
    host = LaunchHost(tmp_path)
    host._worker(
        str(python),
        ["-m", "uniform_tissue_workbench", "model", "info"],
        "Missing runtime",
        lambda text: None,
    )
    out, err = host.process.child.communicate(timeout=30)
    assert host.process.child.returncode == 78
    assert "AUTO_UNIFORM_RUNTIME_MISMATCH_V1" in err
    assert "Open Setup" in err and "unrecognized arguments" not in err
    assert not out.strip()


def test_current_workbench_version_guard_is_inside_private_wrapper(tmp_path):
    host = LaunchHost(tmp_path)
    host._worker(
        sys.executable,
        ["-m", "uniform_tissue_workbench", "model", "info"],
        "Matching runtime",
        lambda text: None,
    )
    out, err = host.process.child.communicate(timeout=30)
    assert host.process.child.returncode == 0, err
    separator = host.process.arguments.index("--")
    guard = host.process.arguments.index("--workbench-version")
    assert guard < separator and host.process.arguments[guard + 1] == x.APP_VERSION
    assert w.worker_result(out)
