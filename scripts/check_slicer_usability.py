"""Exercise real Qt opening/setup flows using controlled data and WSL fixtures."""

from pathlib import Path
import json, os, sys, tempfile, time, traceback, zipfile
import qt, slicer
import faulthandler

_trace = open(Path(os.environ["AU_USABILITY_OUTPUT"]).with_suffix(".trace"), "w")
faulthandler.enable(file=_trace)
faulthandler.dump_traceback_later(45, repeat=True, file=_trace)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "SlicerAutoUniform/AutoUniform"))


def wait_for(predicate, seconds=90):
    start = time.monotonic()
    while not predicate():
        if time.monotonic() - start > seconds:
            raise RuntimeError("Timed out waiting for the usability flow")
        slicer.app.processEvents()
        time.sleep(0.01)


def main():
    output = Path(os.environ["AU_USABILITY_OUTPUT"])
    widget = None
    try:
        import AutoUniform
        from AutoUniformLib import workflow as w, experience as x

        fixture = Path(os.environ["AU_DESKTOP_TEST_CASE"])
        python = os.environ["AU_DESKTOP_TEST_PYTHON"]
        review_python = os.environ["AU_DESKTOP_TEST_REVIEW_PYTHON"]
        widget = AutoUniform.AutoUniformWidget()
        widget.mode.setCurrentIndex(0)
        widget.settings["base_python"].text = python
        wait_for(lambda: widget.probe.state() == qt.QProcess.NotRunning)
        widget.detect_computer()
        wait_for(lambda: widget.computer_ready)
        print("USABILITY computer check passed", flush=True)
        assert widget.advanced_setup.collapsed and widget.tabs.count == 4
        assert widget.status.parent() is not widget.setup_page
        widget.start_analysis()
        assert (
            widget.tabs.currentWidget() == widget.participant
            and "T1 scan" in widget.status.text
        )
        assert widget.process.state() == qt.QProcess.NotRunning
        widget.settings["python"].text = review_python
        widget.backend_version = x.APP_VERSION
        archive = Path(widget.temp.name) / "Participant ü.zip"
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
            for p in fixture.rglob("*"):
                if p.is_file():
                    z.write(p, "Outer/Participant/" + p.relative_to(fixture).as_posix())
        original = w.digest(archive)
        widget.settings["import_cache"].text = str(
            Path(widget.temp.name) / "Imported copies ü"
        )

        def loaded():
            return (
                str(widget.status.text).startswith("Verified result loaded.")
                and widget.process.state() == qt.QProcess.NotRunning
            )

        widget.open_location(archive)
        wait_for(loaded)
        print("USABILITY ZIP opened", flush=True)
        assert (
            widget.viewer is not None
            and widget.volumes.rowCount == 14
            and w.digest(archive) == original
        )
        assert widget.recent_items[0]["path"] == str(archive.resolve())
        widget.open_location(fixture / "source")
        wait_for(loaded)
        widget.open_location(fixture / "anatomy.json")
        wait_for(loaded)
        print("USABILITY file and child folder opened", flush=True)
        # A selected result survives one-time viewer preparation and opens itself.
        widget.backend_version = ""
        widget.open_location(archive)
        assert (
            widget.pending_action is not None
            and widget.tabs.currentWidget() == widget.setup_page
        )
        print("USABILITY pending result retained; starting viewer setup", flush=True)
        widget.setup_runtime(False)
        wait_for(loaded, seconds=180)
        print("USABILITY viewer preparation and pending result passed", flush=True)
        assert widget.pending_action is None and widget.backend_version == x.APP_VERSION
        widget.fields["t1"].text = str(fixture / "source/T1.nii.gz")
        assert (
            str(widget.fields["project"].text)
            and widget.fields["name"].text == "Participant"
        )
        # Exercise Windows UTF-16 discovery through real QProcess on Linux.
        fake = Path(widget.temp.name) / "wsl-fixture"
        state = Path(widget.temp.name) / "wsl-state"
        state.write_text("ready")
        fake.write_text(
            "#!"
            + python
            + "\nimport os,sys\nfrom pathlib import Path\nstate=Path("
            + repr(str(state))
            + ').read_text()\nif "--list" in sys.argv:\n if state=="missing": sys.stderr.write("There are no installed distributions");sys.exit(1)\n os.write(1,"Ubuntu-24.04\\n".encode("utf-16"));sys.exit(0)\nif state=="python_missing":sys.stderr.write("python3.12: not found");sys.exit(127)\ni=sys.argv.index("--exec")+1\nos.execv('
            + repr(python)
            + ",["
            + repr(python)
            + ",*sys.argv[i+1:]])\n"
        )
        fake.chmod(0o700)
        widget._wsl_program = lambda: str(fake)
        widget.mode.setCurrentIndex(1)
        widget.settings["distribution"].text = "Ubuntu"
        widget.detect_computer()
        wait_for(lambda: widget.computer_ready)
        print("USABILITY WSL discovery passed", flush=True)
        assert widget.settings["distribution"].text == "Ubuntu-24.04"
        state.write_text("python_missing")
        widget.detect_computer()
        wait_for(lambda: widget.probe.state() == qt.QProcess.NotRunning)
        assert (
            not widget.computer_ready
            and widget.setup_summary.text == "Python support needs preparation"
        )
        state.write_text("missing")
        widget.detect_computer()
        wait_for(lambda: widget.probe.state() == qt.QProcess.NotRunning)
        assert (
            not widget.computer_ready
            and widget.setup_summary.text == "Ubuntu support needs installation"
        )
        widget.mode.setCurrentIndex(0)
        widget.detect_computer()
        wait_for(lambda: widget.computer_ready)
        widget.tabs.setCurrentWidget(widget.home)
        widget.parent.resize(500, 900)
        widget.parent.show()
        slicer.app.processEvents()
        widget._fit_panel()
        slicer.app.processEvents()
        picture = os.environ.get("AU_USABILITY_PICTURE")
        if picture:
            for name, page in [
                ("start", widget.home),
                ("participant", widget.participant),
                ("results", widget.results),
                ("setup", widget.setup_page),
            ]:
                widget.tabs.setCurrentWidget(page)
                slicer.app.processEvents()
                widget._fit_panel()
                slicer.app.processEvents()
                target = (
                    Path(picture)
                    if name == "start"
                    else Path(picture).with_name("usability_" + name + ".png")
                )
                widget.parent.grab().save(str(target))
                assert widget.tabs.geometry.bottom() <= widget.parent.height
                assert page.widget().width <= page.viewport().width
        result = dict(
            status="passed",
            Slicer_version=slicer.app.applicationVersion,
            Qt_version=qt.qVersion(),
            actual_Qt_widgets=True,
            ZIP_to_verified_native_display=True,
            manifest_file_and_accidental_child_folder_opening=True,
            pending_open_survives_actual_viewer_setup=True,
            automatic_project_suggestion=True,
            UTF16_WSL_discovery_and_missing_prerequisite_QProcess_fixtures=True,
            original_archive_unchanged=True,
            advanced_paths_collapsed_by_default=True,
            progress_outside_scrolling_pages=True,
            Windows_native_execution_tested=False,
            OpenGL_rendering_tested=False,
            scientific_inference_executed=False,
        )
        output.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result), flush=True)
        widget.cleanup()
        slicer.app.exit(0)
    except BaseException as error:
        traceback.print_exc()
        output.write_text(
            json.dumps(
                dict(
                    status="failed", error=str(error), traceback=traceback.format_exc()
                ),
                indent=2,
            )
            + "\n"
        )
        if widget:
            try:
                widget.cleanup()
            except Exception:
                pass
        slicer.app.exit(1)


main()
