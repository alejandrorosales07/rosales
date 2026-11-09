"""Open a complete GRACE participant through the actual desktop and worker."""

from pathlib import Path
import json, os, sys, time, traceback
import slicer, qt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "SlicerAutoUniform/AutoUniform"))


def wait_for(predicate, seconds=180):
    started = time.monotonic()
    while not predicate():
        if time.monotonic() - started > seconds:
            raise RuntimeError("GRACE desktop opening timed out")
        slicer.app.processEvents()
        time.sleep(0.01)


output = Path(os.environ["AU_GRACE_DESKTOP_OUTPUT"])
widget = None
try:
    import AutoUniform
    from AutoUniformLib import workflow as w, experience as x

    root = Path(os.environ["AU_GRACE_TEST_CASE"])
    descriptor = Path(os.environ["AU_GRACE_TEST_DESCRIPTOR"])
    before = {str(p): w.digest(p) for p in root.rglob("*") if p.is_file()}
    widget = AutoUniform.AutoUniformWidget()
    widget.mode.setCurrentIndex(0)
    wait_for(lambda: widget.probe.state() == qt.QProcess.NotRunning)
    widget.settings["python"].text = os.environ["AU_DESKTOP_TEST_PYTHON"]
    widget.backend_version = x.APP_VERSION
    widget.load_descriptor(
        root, w.read_json(descriptor), cache_directory=descriptor.parent
    )
    assert (
        widget.volumes.rowCount == 11 and widget.descriptor["ontology"] == "grace-11-v1"
    )
    widget.viewer._check_segmentation(
        "tissues",
        next(a for a in widget.descriptor["assets"] if a["key"] == "tissues")["image"],
    )
    for k in [1, 3, 6, 9, 11]:
        widget.tissue.setCurrentIndex(widget.tissue_ids.index(k))
        widget._display()
    archive = (
        Path(os.environ["AU_GRACE_TEST_ARCHIVE"])
        if os.environ.get("AU_GRACE_TEST_ARCHIVE")
        else None
    )
    archive_before = w.digest(archive) if archive else None
    widget.settings["import_cache"].text = str(Path(widget.temp.name) / "imports")
    widget.open_location(archive if archive else root / "prediction.json")
    wait_for(
        lambda: (
            widget.process.state() == qt.QProcess.NotRunning
            and str(widget.status.text).startswith("Verified result loaded.")
        )
    )
    assert widget.volumes.rowCount == 11 and widget.viewer is not None
    widget.cleanup()
    widget = None
    assert {str(p): w.digest(p) for p in root.rglob("*") if p.is_file()} == before
    if archive:
        assert w.digest(archive) == archive_before
    output.write_text(
        json.dumps(
            dict(
                status="passed",
                Slicer_version=slicer.app.applicationVersion,
                Qt_version=qt.qVersion(),
                full_participant_GRACE_11_labels_loaded=True,
                exact_native_arrays_and_geometry=True,
                prediction_manifest_opened_through_Start=archive is None,
                GRACE_ZIP_opened_through_Start=archive is not None,
                repeated_viewer_replacement=True,
                original_GRACE_files_unchanged=True,
                OpenGL_rendering_tested=False,
                Windows_interactive_tested=False,
            ),
            indent=2,
        )
        + "\n"
    )
    slicer.app.exit(0)
except BaseException as error:
    traceback.print_exc()
    output.write_text(
        json.dumps(
            dict(status="failed", error=str(error), traceback=traceback.format_exc()),
            indent=2,
        )
        + "\n"
    )
    if widget:
        widget.cleanup()
    slicer.app.exit(1)
