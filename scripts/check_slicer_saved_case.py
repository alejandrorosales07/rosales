"""Open a real saved participant with actual workers and verify exact display.

No neural inference is executed. Original participant files must stay unchanged.
"""

from pathlib import Path
import json
import os
import sys
import time
import traceback
import qt
import slicer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "SlicerAutoUniform/AutoUniform"))


def wait_for(predicate, seconds=600):
    started = time.monotonic()
    while not predicate():
        if time.monotonic() - started > seconds:
            raise RuntimeError("Real saved-result verification timed out")
        slicer.app.processEvents()
        time.sleep(0.02)


def main():
    output = Path(os.environ["AU_DESKTOP_TEST_OUTPUT"])
    widget = None
    try:
        import AutoUniform
        from AutoUniformLib import workflow as w, experience as x

        root = Path(os.environ["AU_DESKTOP_TEST_CASE"])
        cache = Path(os.environ["AU_DESKTOP_TEST_DESCRIPTOR"])
        descriptor = w.read_json(cache)
        before = {str(p): w.digest(p) for p in root.rglob("*") if p.is_file()}
        widget = AutoUniform.AutoUniformWidget()
        widget.mode.setCurrentIndex(0)
        wait_for(lambda: widget.probe.state() == qt.QProcess.NotRunning)
        widget.settings["python"].text = os.environ["AU_DESKTOP_TEST_REVIEW_PYTHON"]
        widget.backend_version = x.APP_VERSION
        widget.load_descriptor(root, descriptor, cache_directory=cache.parent)
        assert widget.volumes.rowCount == len(descriptor["labels"])
        original = widget.viewer.reconstructed("tissues").copy()
        widget.viewer._check_segmentation(
            "tissues",
            next(a["image"] for a in descriptor["assets"] if a["key"] == "tissues"),
        )
        for identity in [r["id"] for r in descriptor["labels"]]:
            widget.tissue.setCurrentIndex(widget.tissue_ids.index(identity))
            widget._display()
        modalities = list(widget.modality_keys)
        for index in range(len(modalities)):
            widget.modality.setCurrentIndex(index)
            widget._display()
        if "FLAIR" in modalities:
            assert "WMH" in widget.viewer.segmentations
        widget.open_location(root)
        wait_for(lambda: widget.process.state() == qt.QProcess.NotRunning)
        assert str(widget.status.text).startswith("Verified result loaded."), (
            str(widget.status.text) + "\n" + str(widget.log.plainText)
        )
        assert (widget.viewer.reconstructed("tissues") == original).all()
        widget.cleanup()
        widget = None
        assert {str(p): w.digest(p) for p in root.rglob("*") if p.is_file()} == before
        output.write_text(
            json.dumps(
                dict(
                    status="passed",
                    Slicer_version=slicer.app.applicationVersion,
                    Qt_version=qt.qVersion(),
                    tissue_rows=len(descriptor["labels"]),
                    modalities=modalities,
                    all_label_display_selections_executed=True,
                    native_categorical_values_preserved=True,
                    real_viewer_only_private_worker_and_reopen=True,
                    FLAIR_LST_present="FLAIR" in modalities,
                    original_participant_files_unchanged=True,
                    fresh_neural_inference_executed=False,
                    anatomical_accuracy_established=False,
                    Windows_interactive_tested=False,
                    OpenGL_rendering_tested=False,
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
                dict(
                    status="failed", error=str(error), traceback=traceback.format_exc()
                ),
                indent=2,
            )
            + "\n"
        )
        if widget:
            widget.cleanup()
        slicer.app.exit(1)


main()
