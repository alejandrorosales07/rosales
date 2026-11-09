"""Native Slicer setup/layout and preview proof-cache regression.

Uses a supplied verified case; changes only unsaved MRML objects. No inference,
Windows execution, interactive approval or OpenGL rendering is claimed.
"""

from pathlib import Path
import json
import os
import sys
import time
import traceback
import qt
import slicer
from vtk.util.numpy_support import vtk_to_numpy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "SlicerAutoUniform/AutoUniform"))


def wait_for(predicate, seconds=90):
    started = time.monotonic()
    while not predicate():
        if time.monotonic() - started > seconds:
            raise RuntimeError("Timed out waiting for preview regression")
        slicer.app.processEvents()
        time.sleep(0.01)


def main():
    output = Path(os.environ["AU_PREVIEW_OUTPUT"])
    widget = None
    try:
        import AutoUniform
        from AutoUniformLib import workflow as w
        from AutoUniformLib import experience as x

        root = Path(os.environ["AU_DESKTOP_TEST_CASE"])
        descriptor_path = Path(os.environ["AU_DESKTOP_TEST_DESCRIPTOR"])
        descriptor = w.read_json(descriptor_path)
        before = {str(p): w.digest(p) for p in root.rglob("*") if p.is_file()}
        widget = AutoUniform.AutoUniformWidget()
        widget.mode.setCurrentIndex(0)
        wait_for(lambda: widget.probe.state() == qt.QProcess.NotRunning)
        widget.settings["base_python"].text = os.environ["AU_DESKTOP_TEST_PYTHON"]
        widget.detect_computer()
        wait_for(lambda: widget.computer_ready)
        assert widget.setup_manual.collapsed and widget.advanced_setup.collapsed
        assert "ready" in widget.setup_checklist.text
        # One primary setup action retains every manual option behind disclosure.
        for goal, title in enumerate(["viewing", "analysis", "GRACE"]):
            widget.setup_goal.setCurrentIndex(goal)
            assert title in widget.setup_action.text
        calls = []
        runtime = widget.setup_runtime
        grace = widget.setup_grace
        widget.setup_runtime = lambda full: calls.append(("runtime", full))
        widget.setup_grace = lambda: calls.append(("grace", True))
        for goal in range(3):
            widget.setup_goal.setCurrentIndex(goal)
            widget.setup_action.click()
        assert calls == [("runtime", False), ("runtime", True), ("grace", True)]
        widget.setup_runtime, widget.setup_grace = runtime, grace
        # Full preparation chains verification without another user action.
        checked = []
        original_check = widget.check_runtime
        widget.check_runtime = lambda: checked.append(True)
        widget.setup_full = True
        widget.setup_queue = []
        widget._next_setup()
        widget.check_runtime = original_check
        assert checked == [True]
        widget.settings["python"].text = os.environ["AU_DESKTOP_TEST_PYTHON"]
        assert x.APP_NAME == "Rosales"
        # Exercise the actual QProcess -> wrapper -> failure -> Setup path.
        current_version = x.APP_VERSION
        reached_callback = []
        x.APP_VERSION = "0.0.0-version-mismatch-probe"
        try:
            widget.full_setup_verified = True
            widget.tabs.setCurrentIndex(0)
            widget._worker(
                os.environ["AU_DESKTOP_TEST_PYTHON"],
                ["-m", "uniform_tissue_workbench", "model", "info"],
                "Runtime compatibility probe",
                lambda text: reached_callback.append(text),
            )
            wait_for(lambda: widget.process.state() == qt.QProcess.NotRunning)
            slicer.app.processEvents()
            assert widget.tabs.currentWidget() == widget.setup_page
            assert not widget.full_setup_verified and not reached_callback
            assert "Processing tools do not match this app" in widget.status.text
            assert widget.setup_action.enabled
        finally:
            x.APP_VERSION = current_version
        widget.backend_version = x.APP_VERSION
        widget.load_descriptor(root, descriptor, cache_directory=descriptor_path.parent)
        assert widget.smooth_surface.checked is False
        original = widget.viewer.reconstructed("tissues").copy()
        info = next(a["image"] for a in descriptor["assets"] if a["key"] == "tissues")
        viewer = widget.viewer
        reconstructed = viewer.reconstructed
        calls = []

        def counted(key):
            calls.append(key)
            return reconstructed(key)

        viewer.reconstructed = counted
        viewer._check_segmentation("tissues", info)
        calls.clear()
        for _ in range(3):
            viewer._check_segmentation("tissues", info)
        assert not calls, "Unchanged native labels were unnecessarily reconstructed"
        # Optional smoothing/decimation works on a display copy only.
        selected = descriptor["labels"][0]["id"]
        widget.tissue.setCurrentIndex(widget.tissue_ids.index(selected))
        widget.overlay_checks["surface"].checked = True
        widget._display()
        exact_key = viewer.surface_key
        widget.smooth_surface.checked = True
        widget._display()
        assert viewer.surface_key != exact_key and viewer.surface_key[-1] is True
        assert (
            viewer.surface.GetSegmentation().GetConversionParameter("Smoothing factor")
            == "0.5"
        )
        assert (viewer.reconstructed("tissues") == original).all()
        surface = viewer.surface
        widget.surface_opacity.value = 35
        widget._display()
        assert (
            viewer.surface is surface
            and viewer.surface.GetDisplayNode().GetOpacity() == 0.35
        )
        # Invalidate even if a lower-level VTK edit does not notify segmentation.
        sid = next(iter(viewer.ids["tissues"]))
        binary = (
            viewer.segmentations["tissues"]
            .GetSegmentation()
            .GetSegment(sid)
            .GetRepresentation("Binary labelmap")
        )
        values = vtk_to_numpy(binary.GetPointData().GetScalars())
        old = values[0].copy()
        values[0] = 0 if values[0] else 1
        binary.Modified()
        rejected = False
        try:
            viewer._surface("tissues", selected, True, smooth=True)
        except ValueError:
            rejected = True
        assert not viewer.surface.GetDisplayNode().GetVisibility()
        assert rejected, "A changed binary labelmap reused an old proof"
        values[0] = old
        binary.Modified()
        viewer._check_segmentation("tissues", info)
        # Native geometry changes cannot borrow a previous categorical proof.
        reference = viewer.volumes["T1"]
        origin = reference.GetOrigin()
        reference.SetOrigin(origin[0] + 1, origin[1], origin[2])
        rejected = False
        try:
            viewer._check_segmentation("tissues", info)
        except ValueError:
            rejected = True
        assert rejected
        reference.SetOrigin(*origin)
        viewer._check_segmentation("tissues", info)
        # Event-driven layout stays bounded through real parent/window changes.
        widget.parent.resize(540, 1100)
        widget.parent.show()
        slicer.app.processEvents()
        widget._fit_panel()
        for i in range(100):
            widget.parent.resize(500 + i % 80, 750 + i % 250)
            slicer.app.processEvents()
            assert widget.tabs.height >= 220
        assert widget.panel_fit.timer.interval == 0
        widget.cleanup()
        widget = None
        assert {str(p): w.digest(p) for p in root.rglob("*") if p.is_file()} == before
        result = dict(
            status="passed",
            Slicer_version=slicer.app.applicationVersion,
            Qt_version=qt.qVersion(),
            guided_setup_routes_all_three_goals=True,
            product_name="Rosales",
            incompatible_runtime_stops_before_CLI_and_routes_to_setup=True,
            manual_tools_retained=True,
            event_driven_layout_cycles=100,
            unchanged_categorical_proof_reused=True,
            low_level_binary_edit_invalidates_proof=True,
            reference_geometry_edit_rejected=True,
            optional_smoothed_surface_preserves_native_labels=True,
            default_surface_smoothing=False,
            opacity_preserves_surface_object=True,
            original_inputs_unchanged=True,
            Windows_interactive_tested=False,
            OpenGL_rendering_tested=False,
            neural_inference_executed=False,
        )
        output.write_text(json.dumps(result, indent=2) + "\n")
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
