"""Run inside Slicer: actual Qt widgets, native data and private workers.

This is a headless widget/data test. It does not establish interactive Windows
behavior, OpenGL view rendering or fresh neural-inference accuracy.
"""

from pathlib import Path
import json, os, sys, time, traceback, shutil
import numpy as np
import slicer, qt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "SlicerAutoUniform/AutoUniform"))
from AutoUniformLib import workflow as w


def wait_for(predicate, seconds=25):
    start = time.monotonic()
    while not predicate():
        if time.monotonic() - start > seconds:
            raise RuntimeError("Timed out waiting for desktop worker")
        slicer.app.processEvents()
        time.sleep(0.01)


def main():
    output = Path(os.environ["AU_DESKTOP_TEST_OUTPUT"])
    output.parent.mkdir(parents=True, exist_ok=True)
    widget = None
    try:
        import AutoUniform

        fixture = Path(os.environ["AU_DESKTOP_TEST_CASE"]).resolve()
        descriptor = w.read_json(os.environ["AU_DESKTOP_TEST_DESCRIPTOR"])
        before = {
            p.relative_to(fixture): w.digest(p)
            for p in fixture.rglob("*")
            if p.is_file()
        }
        widget = AutoUniform.AutoUniformWidget()
        assert widget.tabs.count == 4
        widget.mode.setCurrentIndex(0)
        widget.load_descriptor(
            fixture,
            descriptor,
            cache_directory=Path(os.environ["AU_DESKTOP_TEST_DESCRIPTOR"]).parent,
        )
        assert widget.volumes.rowCount == 14 and "T1" in widget.viewer.volumes
        for i in range(widget.modality.count):
            widget.modality.setCurrentIndex(i)
            for j in range(widget.version.count):
                widget.version.setCurrentIndex(j)
                for k in range(widget.tissue.count):
                    widget.tissue.setCurrentIndex(k)
        for key, check in widget.overlay_checks.items():
            if key != "surface" and check.enabled:
                check.checked = True
                widget._display()
                check.checked = False
                widget._display()
        widget.version.setCurrentIndex(0)
        widget.modality.setCurrentIndex(0)
        widget.tissue.setCurrentIndex(widget.tissue_ids.index(2))
        widget.overlay_checks["surface"].checked = True
        widget._display()
        widget.overlay_checks["surface"].checked = False
        widget._display()
        for asset in descriptor["assets"]:
            if asset["key"] in widget.viewer.segmentations:
                widget.viewer._check_segmentation(asset["key"], asset["image"])
        for i in range(min(5, widget.queue.count)):
            widget.queue.setCurrentIndex(i)
            widget._jump_queue(i)
        python = os.environ["AU_DESKTOP_TEST_PYTHON"]
        events = []
        value = (
            w.RESULT_PREFIX
            + json.dumps(
                dict(format=w.RESULT_FORMAT, result=dict(status="probe_ok", name="ü")),
                ensure_ascii=False,
            )
            + "\nWarning after result\n"
            + json.dumps(dict(stage="cleanup"))
            + "\n"
        )
        code = (
            "import os,time; value="
            + repr(value.encode())
            + "; i=value.index(bytes([195]))+1; os.write(1,value[:i]); time.sleep(.15); os.write(1,value[i:])"
        )
        widget._worker(
            python,
            ["-c", code],
            "Testing private worker",
            lambda text: events.append(AutoUniform.last_result(text)),
        )
        assert not widget.fields["t1"].enabled and not widget.mode.enabled
        wait_for(lambda: bool(events))
        assert events[0]["status"] == "probe_ok" and events[0]["name"] == "ü"
        assert widget.fields["t1"].enabled and widget.mode.enabled
        widget._worker(
            python,
            ["-c", 'import time; print("waiting",flush=True); time.sleep(60)'],
            "Testing cancellation",
            lambda text: events.append(dict(unexpected=True)),
        )
        wait_for(
            lambda: (
                widget.job["control"].is_file()
                and "pid" in w.read_json(widget.job["control"])
            )
        )
        widget.cancel()
        wait_for(
            lambda: (
                widget.process.state() == qt.QProcess.NotRunning
                and not widget.cancel_pending
            )
        )
        assert not any(e.get("unexpected") for e in events)
        code = "print(" + repr(w.result_line(dict(status="after_cancel_ok"))) + ")"
        widget._worker(
            python,
            ["-c", code],
            "Testing post-cancel recovery",
            lambda text: events.append(AutoUniform.last_result(text)),
        )
        wait_for(lambda: len(events) == 2)
        assert events[-1]["status"] == "after_cancel_ok"
        native_worker = False
        project_flow = False
        if os.environ.get("AU_DESKTOP_TEST_REVIEW_PYTHON"):
            widget.settings["python"].text = os.environ["AU_DESKTOP_TEST_REVIEW_PYTHON"]
            widget.backend_version = AutoUniform.x.APP_VERSION
            widget.inspect_result(
                fixture,
                Path(widget.temp.name) / "existing-result.json",
                require_refined=True,
            )
            wait_for(
                lambda: widget.process.state() == qt.QProcess.NotRunning, seconds=180
            )
            assert (Path(widget.temp.name) / "existing-result.json").is_file(), (
                str(widget.status.text) + "\n" + str(widget.log.plainText)
            )
            assert str(widget.status.text).startswith("Verified result loaded.")
            native_worker = True
            project = w.ProjectStore(Path(widget.temp.name) / "project")
            project.create("Fixture project")
            run = project.begin(
                dict(
                    name="Fixture",
                    t1=str(fixture / "source/T1.nii.gz"),
                    t2=str(fixture / "source/T2_on_T1.nii.gz"),
                )
            )
            target = w.relative_path(project.root, run["directory"])
            shutil.copytree(fixture, target)
            widget.project = project
            widget.run_record = project.update(run["id"], "verifying")
            token = widget.run_record["token"]
            control = w.relative_path(project.root, widget.run_record["control"])
            widget.inspect_result(
                target,
                w.relative_path(project.root, run["descriptor"]),
                require_refined=True,
                project_run=True,
            )
            assert widget.job["token"] == token and widget.job["control"] == control
            wait_for(
                lambda: widget.process.state() == qt.QProcess.NotRunning, seconds=180
            )
            assert (
                project.read()["runs"][0]["state"] == "complete" and control.is_file()
            )
            widget.notes.plainText = (
                "Software workflow tested; anatomical review still required."
            )
            widget.save_project_notes()
            assert project.read()["runs"][0]["notes"].startswith("Software workflow")
            widget.open_selected()
            wait_for(
                lambda: widget.process.state() == qt.QProcess.NotRunning, seconds=180
            )
            assert (
                str(widget.status.text).startswith("Verified result loaded.")
                and project.read()["runs"][0]["state"] == "complete"
            )
            failed = project.begin(
                dict(
                    name="Fixture",
                    t1=str(fixture / "source/T1.nii.gz"),
                    t2=str(fixture / "source/T2_on_T1.nii.gz"),
                )
            )
            project.update(
                failed["id"], "failed", message="Controlled test; no inference started"
            )
            widget.open_project(str(project.path))
            wait_for(
                lambda: widget.process.state() == qt.QProcess.NotRunning, seconds=180
            )
            assert widget.run_record["id"] == run["id"] and widget.fields[
                "project"
            ].text == str(project.root)
            project_flow = True
        assert all(w.digest(fixture / p) == expected for p, expected in before.items())
        result = dict(
            status="passed",
            Slicer_version=slicer.app.applicationVersion,
            Qt_version=qt.qVersion(),
            actual_Qt_module_widget_created=True,
            exact_native_MRI_and_categorical_arrays=True,
            tissue_rows=widget.volumes.rowCount,
            modalities=list(widget.modality_keys),
            label_versions=list(widget.version_keys),
            zero_smoothing_surface_conversion_preserved_binary_labels=True,
            private_worker_start_cancel_restart_passed=True,
            participant_source_files_unchanged=True,
            OpenGL_view_rendering_tested=False,
            Windows_interactive_tested=False,
            installed_review_worker_to_automatic_display_tested=native_worker,
            project_verification_controls_notes_and_reopening_tested=project_flow,
            fresh_neural_inference_executed=False,
            anatomical_accuracy_established=False,
        )
        w.atomic_json(output, result)
        print("AUTO_UNIFORM_DESKTOP_TEST", json.dumps(result), flush=True)
        owned = set(widget.viewer.nodes)
        widget.cleanup()
        assert not any(slicer.mrmlScene.GetNodeByID(key) for key in owned)
        slicer.app.exit(0)
    except BaseException as error:
        traceback.print_exc()
        w.atomic_json(
            output,
            dict(
                status="failed",
                error=type(error).__name__ + ": " + str(error),
                traceback=traceback.format_exc(),
            ),
        )
        if widget:
            try:
                widget.cleanup()
            except Exception:
                pass
        slicer.app.exit(1)


main()
