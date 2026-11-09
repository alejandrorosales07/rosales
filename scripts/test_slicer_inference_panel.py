from pathlib import Path
import importlib.util, json, os, time, traceback
import qt, slicer

ROOT = Path(os.environ["UNIFORM_PANEL_PROJECT"])


def until(done, seconds=20):
    deadline = time.monotonic() + seconds
    while not done():
        if time.monotonic() > deadline:
            raise AssertionError("Qt process timed out")
        slicer.app.processEvents()
        time.sleep(0.01)
    slicer.app.processEvents()


def main():
    path = ROOT / "scripts/Slicer_Inference_Panel.py"
    spec = importlib.util.spec_from_file_location("_panel_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    window = qt.QMainWindow()
    panel = module.InferencePanel(window)
    fixture = Path(os.environ["UNIFORM_PANEL_FIXTURE"])
    python = Path(os.environ["UNIFORM_PANEL_PYTHON"])
    data = fixture.parent / "MRI $literal; with spaces.nii.gz"
    data.write_bytes(b"engineering path fixture")
    weights = fixture.parent / "weights with spaces.pth"
    weights.write_bytes(b"path fixture")
    panel.fields["python"].text = str(python)
    panel.fields["mri"].text = str(data)
    panel.fields["weights"].text = str(weights)
    panel.fields["output"].text = str(fixture.parent / "new result with spaces")
    panel.name.text = "Case ; literal"
    program, args, out = panel.command()
    assert not panel.process.processEnvironment().value("PYTHONHOME")
    assert not panel.process.processEnvironment().value("PYTHONPATH")
    assert "Slicer-5.12" not in panel.process.processEnvironment().value(
        "LD_LIBRARY_PATH"
    )
    assert program == str(python.absolute())
    assert args[args.index("--mri") + 1] == str(data.resolve())
    assert args[args.index("--case-name") + 1] == "Case ; literal"
    panel.result_root = fixture
    panel.process.setProgram(program)
    panel.process.setArguments(
        [
            "-u",
            "-c",
            'import json;print(json.dumps({"stage":"inference","windows_completed":3,"total_windows":4}));print("worker stderr",file=__import__("sys").stderr)',
        ]
    )
    panel.process.start()
    until(lambda: panel.process.state() == qt.QProcess.NotRunning)
    until(lambda: panel.open_button.enabled)
    assert panel.progress.value == 100
    assert (
        "3 / 4" in panel.log.toPlainText()
        or '"windows_completed": 3' in panel.log.toPlainText()
    )
    assert "worker stderr" in panel.log.toPlainText()
    panel.process.setArguments(["-u", "-c", "import time;time.sleep(20)"])
    panel.process.start()
    until(lambda: panel.process.state() == qt.QProcess.Running)
    panel.cancel()
    until(lambda: panel.process.state() == qt.QProcess.NotRunning)
    assert "Cancelled" in panel.status.text
    panel.cancelled = False
    panel.result_root = fixture
    panel.process.setArguments(["-u", "-c", "import time;time.sleep(6)"])
    panel.process.start()
    until(lambda: panel.process.state() == qt.QProcess.Running)
    until(lambda: panel.process.state() == qt.QProcess.NotRunning, 10)
    assert panel.process.exitCode() == 0, "An old cancel timer killed a new process"
    assert panel.progress.value == 100 and panel.open_button.enabled
    window.close()
    record = dict(
        Slicer_version=slicer.app.applicationVersion,
        Qt_panel_instantiates=True,
        external_environment_isolated_from_Slicer=True,
        argument_list_preserves_spaces_and_metacharacters=True,
        real_QProcess_stdout_stderr_progress=True,
        complete_result_verified_before_open=True,
        cancel_process_tested=True,
        cancel_timer_cannot_kill_new_run=True,
        actual_model_inference_test=False,
        platform="Linux offscreen; Windows GUI untested",
    )
    (ROOT / "records/inference_panel_verification.json").write_text(
        json.dumps(record, indent=2) + "\n"
    )
    print("PANEL_VERIFIED", json.dumps(record), flush=True)


try:
    main()
    slicer.app.exit(0)
except Exception:
    traceback.print_exc()
    slicer.app.exit(1)
