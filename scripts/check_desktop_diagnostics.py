"""Check persistent diagnostics and duplicate-install startup protection."""

from pathlib import Path
import argparse, json, os, subprocess, sys, tempfile, types

ROOT = Path(__file__).resolve().parents[1]
import ast

VERSION = ast.literal_eval(
    ast.parse((ROOT / "software/uniform_tissue_workbench/_version.py").read_text())
    .body[-1]
    .value
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    diagnostics = ROOT / "SlicerAutoUniform/AutoUniform/AutoUniformLib/diagnostics.py"
    loader = "import sys;from pathlib import Path;sys.path.insert(0,str(Path(sys.argv[1]).parents[1]));from AutoUniformLib import diagnostics as d; "
    with tempfile.TemporaryDirectory(prefix="AutoUniform-diagnostics-") as temp:
        temp = Path(temp)
        env = os.environ.copy()
        env["LOCALAPPDATA"] = str(temp / "local")
        normal = (
            loader
            + 'p=d.enable(); assert p and d.enable()==p; d.record("test event","details"); print(p,flush=True)'
        )
        run = subprocess.run(
            [sys.executable, "-c", normal, str(diagnostics)],
            env=env,
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert run.returncode == 0, run.stderr
        log = Path(run.stdout.strip())
        assert (
            "test event" in log.read_text() and "Desktop " + VERSION in log.read_text()
        )
        crash = (
            loader
            + 'import resource,ctypes; resource.setrlimit(resource.RLIMIT_CORE,(0,0)); print(d.enable(),flush=True); d.record("before controlled fault"); ctypes.string_at(0)'
        )
        run = subprocess.run(
            [sys.executable, "-c", crash, str(diagnostics)],
            env=env,
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert run.returncode == -11, run.stderr
        text = Path(run.stdout.strip()).read_text()
        assert (
            "Fatal Python error: Segmentation fault" in text
            and "before controlled fault" in text
        )
        (a.output.parent / "controlled_native_crash.log").write_text(text)
        blocked = temp / "not-a-directory"
        blocked.write_text("fixture")
        env["LOCALAPPDATA"] = str(blocked)
        run = subprocess.run(
            [sys.executable, "-c", normal, str(diagnostics)],
            env=env,
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert run.returncode == 0, run.stderr
        assert "AutoUniform/logs" in run.stdout.replace("\\", "/")
    sys.path.insert(0, str(ROOT / "SlicerAutoUniform/AutoUniform"))
    startup = ROOT / "SlicerAutoUniform/Start_Auto_Uniform.py"
    expected = ROOT / "SlicerAutoUniform/AutoUniform/AutoUniform.py"
    for installed in [expected, ROOT / "old-install/AutoUniform.py", None]:
        errors = []
        selected = []
        titles = []
        util = types.SimpleNamespace(
            modulePath=lambda unused: str(installed),
            errorDisplay=errors.append,
            selectModule=selected.append,
            mainWindow=lambda: types.SimpleNamespace(setWindowTitle=titles.append),
        )
        qt = types.SimpleNamespace(
            QTimer=types.SimpleNamespace(singleShot=lambda unused, callback: callback())
        )
        slicer = types.SimpleNamespace(
            util=util,
            modules=types.SimpleNamespace(
                **({"autouniform": object()} if installed else {})
            ),
        )
        previous = {k: sys.modules.get(k) for k in ["qt", "slicer"]}
        try:
            sys.modules.update(qt=qt, slicer=slicer)
            exec(
                compile(startup.read_text(), str(startup), "exec"),
                {"__file__": str(startup)},
            )
        finally:
            for key, value in previous.items():
                if value is None:
                    sys.modules.pop(key, None)
                else:
                    sys.modules[key] = value
        if installed == expected:
            assert (
                selected == ["AutoUniform"]
                and titles == ["Rosales " + VERSION + " · 3D Slicer"]
                and not errors
            )
        else:
            assert not selected and errors
    result = dict(
        status="passed",
        session_log_created=True,
        enable_idempotent=True,
        controlled_native_crash_trace_persisted=True,
        unwritable_primary_directory_fallback=True,
        old_installation_blocked_before_module_selection=True,
        current_installation_selected=True,
        missing_module_reported=True,
        native_Windows_Slicer_executed=False,
    )
    a.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
