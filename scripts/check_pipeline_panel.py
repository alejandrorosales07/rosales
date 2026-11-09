"""Exercise real Qt worker progress, private process-tree cancellation and result checks."""

from pathlib import Path
import importlib.util, json, os, time, traceback
import qt, slicer

ROOT = Path(os.environ["UNIFORM_PANEL_PROJECT"])


def until(test, seconds=30):
    end = time.monotonic() + seconds
    while not test():
        if time.monotonic() > end:
            raise AssertionError("Qt worker timed out")
        slicer.app.processEvents()
        time.sleep(0.01)
    slicer.app.processEvents()


def main():
    spec = importlib.util.spec_from_file_location(
        "_new_pipeline_panel", ROOT / "scripts/Slicer_Pipeline_Panel.py"
    )
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    fixture = Path(os.environ["UNIFORM_PANEL_FIXTURE"])
    python = Path(os.environ["UNIFORM_PANEL_PYTHON"])
    window = qt.QMainWindow()
    panel = m.PipelinePanel(window)
    panel.wsl.checked = False
    panel.fields["python"].text = str(python)
    panel.fields["t1"].text = str(fixture / "T1.nii.gz")
    panel.fields["t2"].text = str(fixture / "T2.nii.gz")
    panel.fields["cache"].text = str(fixture / "cache with spaces")
    panel.fields["output"].text = str(fixture / "new output with spaces")
    panel.name.text = "Case ; $literal"
    program, args, out = panel.command()
    assert (
        program == str(python.absolute())
        and args[args.index("--case-name") + 1] == "Case ; $literal"
    )
    assert args[args.index("--t1") + 1] == str(fixture / "T1.nii.gz")
    assert not panel.process.processEnvironment().value(
        "PYTHONHOME"
    ) and not panel.process.processEnvironment().value("PYTHONPATH")
    assert "Slicer-5.12" not in panel.process.processEnvironment().value(
        "LD_LIBRARY_PATH"
    )
    panel.result_root = fixture
    panel.process.setProgram(program)
    panel.process.setArguments(
        [
            "-u",
            "-c",
            'import json,sys;print(json.dumps({"stage":"ForkNet+","plane":"Cor","group":2,"slice":129,"slices":256}));print("worker stderr",file=sys.stderr)',
        ]
    )
    panel.process.start()
    until(lambda: panel.process.state() == qt.QProcess.NotRunning)
    until(lambda: panel.open_button.enabled)
    assert panel.progress.value == 100 and "worker stderr" in panel.log.toPlainText()
    if (fixture / "regional/regions.json").exists():
        assert m.verify(fixture)["regional_quality"]["flags"]
        assert "Region / tissue disagreement" in panel.status.text
    control = panel.job["control"]
    token = panel.job["token"]
    child_file = fixture / "test_child_pid.txt"
    child_file.unlink(missing_ok=True)
    script = """import sys,subprocess,time
from pathlib import Path
from uniform_tissue_workbench.job import start
def work():
 child=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)'])
 Path(sys.argv[3]).write_text(str(child.pid))
 time.sleep(60)
start(sys.argv[1],sys.argv[2],work)
"""
    panel.progress.setRange(0, 0)
    panel.process.setArguments(
        ["-u", "-c", script, str(control), token, str(child_file)]
    )
    panel.process.start()
    until(lambda: child_file.exists() and control.exists())
    child = int(child_file.read_text())
    panel.cancel()
    until(lambda: panel.process.state() == qt.QProcess.NotRunning)

    def child_stopped():
        # In this engineering host, procfs may expose outer-namespace PIDs.
        process = qt.QProcess()
        process.setProcessEnvironment(panel.process.processEnvironment())
        process.start(
            program,
            [
                "-c",
                'import sys;from uniform_tissue_workbench.job import proc_info;\ntry: print(proc_info(int(sys.argv[1]))["state"])\nexcept (ProcessLookupError,FileNotFoundError):print("gone")',
                str(child),
            ],
        )
        process.waitForFinished(5000)
        state = process.readAllStandardOutput().data().decode().strip()
        return state in ["gone", "Z"]

    until(child_stopped)
    assert "Stopped" in panel.status.text
    assert panel.progress.maximum == 100
    # A delayed force-cancel for the old token must not affect this new process.
    panel.cancelled = False
    panel.result_root = fixture
    panel.process.setArguments(["-u", "-c", "import time;time.sleep(6)"])
    panel.process.start()
    until(lambda: panel.process.state() == qt.QProcess.NotRunning, 15)
    assert panel.process.exitCode() == 0 and panel.open_button.enabled
    panel.wsl.checked = True
    panel.fields["python"].text = "/home/test/pipeline/bin/python"
    panel.linux_path = lambda s: s
    p, args, out = panel.command()
    assert p == "wsl.exe" and args[:4] == [
        "--distribution",
        panel.distribution.text,
        "--exec",
        "/home/test/pipeline/bin/python",
    ]
    region = m.PipelinePanel(window, mode="regions")
    region.wsl.checked = False
    for key, value in [
        ("python", str(python)),
        ("case", str(fixture)),
        ("regions_python", str(python)),
        ("cache", str(fixture / "exact region cache ; $literal")),
        ("output", str(fixture / "new regions ; $literal")),
    ]:
        region.fields[key].text = value
    p, args, out = region.command()
    assert args[args.index("--case") + 1] == str(fixture)
    assert args[args.index("--cache") + 1] == str(
        fixture / "exact region cache ; $literal"
    )
    assert args[args.index("--python") + 1] == str(python)
    assert "--t1" not in args and "--t2" not in args
    region.wsl.checked = True
    region.fields["python"].text = "/home/test/workbench/bin/python"
    region.fields["regions_python"].text = "/home/test/regions/bin/python"
    region.linux_path = lambda value: value
    p, args, out = region.command()
    assert p == "wsl.exe" and "/home/test/regions/bin/python" in args
    window.close()
    r = dict(
        Slicer_version=slicer.app.applicationVersion,
        Qt_panel_instantiates=True,
        external_environment_isolated=True,
        argument_list_preserves_spaces_and_shell_metacharacters=True,
        real_worker_progress_and_stderr_tested=True,
        completed_result_hashes_verified_before_open=True,
        real_parent_and_child_process_cancellation=True,
        delayed_cancel_does_not_kill_new_process=True,
        WSL_argument_construction_checked=True,
        WSL_execution_tested=False,
        Windows_execution_tested=False,
        actual_model_inference_in_panel_test=False,
    )
    r.update(
        existing_participant_region_mode_instantiates=True,
        region_cache_folder_preserved_exactly=True,
        region_argument_construction_checked=True,
        progress_returns_to_bounded_range_after_cancellation=True,
        nested_region_quality_reaches_launcher_status=(
            fixture / "regional/regions.json"
        ).exists(),
    )
    (ROOT / "records/pipeline_panel_verification.json").write_text(
        json.dumps(r, indent=2) + "\n"
    )
    print("PIPELINE_PANEL_VERIFIED", json.dumps(r), flush=True)


try:
    main()
    slicer.app.exit(0)
except Exception:
    traceback.print_exc()
    slicer.app.exit(1)
