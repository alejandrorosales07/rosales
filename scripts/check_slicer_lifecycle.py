"""Native Slicer regression for result switching and reopening completed output.

Run with the same AU_DESKTOP_TEST_* variables as check_slicer_desktop.py.
Uses saved mathematical or participant data; no neural inference is invoked.
The offscreen test does not exercise Windows or OpenGL rendering.
"""

from pathlib import Path
import json, os, sys, time, traceback, shutil
import slicer, qt, vtk

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "SlicerAutoUniform/AutoUniform"))
from AutoUniformLib import workflow as w
from AutoUniformLib.viewer import NativeViewer
from AutoUniformLib.scene_lifecycle import (
    OWNER_ATTRIBUTE,
    removal_order,
    referenced_elsewhere,
)


def wait_for(predicate, seconds=180):
    start = time.monotonic()
    while not predicate():
        if time.monotonic() - start > seconds:
            raise RuntimeError("Timed out waiting for lifecycle test")
        slicer.app.processEvents()
        time.sleep(0.01)


def main():
    output = Path(os.environ["AU_DESKTOP_TEST_OUTPUT"])
    widget = None
    views = []
    try:
        import AutoUniform

        # Native display managers observe real slice/3D scene changes, while
        # GPU rendering stays disabled on the offscreen test host.
        if os.environ.get("AU_LIFECYCLE_DISPLAY_MANAGERS") == "1":
            for name in ["Red", "Yellow", "Green"]:
                node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSliceNode", name)
                node.SetLayoutName(name)
                node.SetOrientationToAxial()
                view = slicer.qMRMLSliceWidget()
                view.sliceView().setRenderEnabled(False)
                view.setMRMLScene(slicer.mrmlScene)
                view.setMRMLSliceNode(node)
                views.append(view)
                assert view.sliceView().displayableManagerByClassName(
                    "vtkMRMLSegmentationsDisplayableManager2D"
                )
            node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLViewNode", "View")
            view = slicer.qMRMLThreeDWidget()
            view.threeDView().setRenderEnabled(False)
            view.setMRMLScene(slicer.mrmlScene)
            view.setMRMLViewNode(node)
            views.append(view)
            assert view.threeDView().displayableManagerByClassName(
                "vtkMRMLSegmentationsDisplayableManager3D"
            )
        root = Path(os.environ["AU_DESKTOP_TEST_CASE"]).resolve()
        descriptor_path = Path(os.environ["AU_DESKTOP_TEST_DESCRIPTOR"])
        descriptor = w.read_json(descriptor_path)
        before = {
            str(p.relative_to(root)): w.digest(p)
            for p in root.rglob("*")
            if p.is_file()
        }
        widget = AutoUniform.AutoUniformWidget()
        widget.mode.setCurrentIndex(0)
        python = os.environ["AU_DESKTOP_TEST_PYTHON"]
        widget.settings["python"].text = python
        widget.settings["base_python"].text = python
        widget.backend_version = AutoUniform.x.APP_VERSION
        wait_for(lambda: widget.probe.state() == qt.QProcess.NotRunning)
        violations = []
        events = []
        watched = set()

        @vtk.calldata_type(vtk.VTK_OBJECT)
        def removing(scene, event, node):
            if node.GetAttribute(OWNER_ATTRIBUTE) not in watched:
                return
            events.append(
                (node.GetClassName(), node.GetID(), bool(scene.IsBatchProcessing()))
            )
            if removal_order(node) and referenced_elsewhere(node):
                violations.append(node.GetID())

        tag = slicer.mrmlScene.AddObserver(
            slicer.mrmlScene.NodeAboutToBeRemovedEvent, removing
        )
        unrelated = slicer.mrmlScene.AddNewNodeByClass(
            "vtkMRMLScalarVolumeNode", "User_kept_scan"
        )
        unrelated.CreateDefaultDisplayNodes()
        unrelated_id = unrelated.GetID()
        original_load = NativeViewer.load
        previous = []

        def load_after_release(viewer):
            if previous:
                assert previous[0]._closed and not previous[0].nodes
                assert not any(
                    n.GetAttribute(OWNER_ATTRIBUTE) == previous[0].owner
                    for n in slicer.util.getNodesByClass("vtkMRMLNode")
                )
            return original_load(viewer)

        NativeViewer.load = load_after_release
        cycles = int(os.environ.get("AU_LIFECYCLE_CYCLES", "4"))
        for index in range(cycles):
            widget.load_descriptor(
                root, descriptor, cache_directory=descriptor_path.parent
            )
            viewer = widget.viewer
            watched.add(viewer.owner)
            assert viewer.volumes["T1"].GetScene() == slicer.mrmlScene
            assert slicer.mrmlScene.GetNodeByID(unrelated_id) == unrelated
            assert widget.results.enabled and not widget.modality.signalsBlocked()
            if index == 0:
                # Exercise repeated surface replacement with the same ownership path.
                for identity in [2, 6, 7, 2]:
                    viewer.display("T1", "tissues", identity, {"surface": True})
                viewer.display("T1", "tissues", None, {})
            previous[:] = [viewer]
            print("LIFECYCLE result switch", index + 1, "passed", flush=True)
        NativeViewer.load = original_load
        widget.viewer.close()
        widget.viewer.close()
        widget.viewer = None
        assert not violations and events and all(event[2] for event in events)
        slicer.mrmlScene.RemoveObserver(tag)
        # Shared auxiliary nodes are retained, with their display state intact.
        owner = NativeViewer(root, descriptor)
        volume = slicer.mrmlScene.AddNewNodeByClass(
            "vtkMRMLScalarVolumeNode", "Private_volume"
        )
        volume.CreateDefaultDisplayNodes()
        owner._own(volume)
        shared = volume.GetDisplayNode()
        unrelated.SetAndObserveDisplayNodeID(shared.GetID())
        visibility = shared.GetVisibility()
        shared_id = shared.GetID()
        owner.close()
        assert (
            slicer.mrmlScene.GetNodeByID(shared_id) == shared
            and shared.GetVisibility() == visibility
        )
        assert (
            unrelated.GetDisplayNode() == shared
            and shared.GetAttribute(OWNER_ATTRIBUTE) is None
        )
        # An old viewer must not delete another node that reuses its former ID.
        slicer.mrmlScene.Clear(0)
        owner = NativeViewer(root, descriptor)
        old = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLScalarVolumeNode", "Old")
        owner._own(old)
        old_id = old.GetID()
        slicer.mrmlScene.Clear(0)
        replacement = slicer.mrmlScene.AddNewNodeByClass(
            "vtkMRMLScalarVolumeNode", "Replacement"
        )
        assert replacement.GetID() == old_id
        owner.close()
        assert slicer.mrmlScene.GetNodeByID(old_id) == replacement
        recovery = False
        completion_before_display = False
        active_worker_preserved = False
        if os.environ.get("AU_LIFECYCLE_PROJECT_TESTS") == "1":
            project = w.ProjectStore(Path(widget.temp.name) / "Recovery project ü")
            project.create("Recovery test")
            options = dict(
                name="Fixture",
                t1=str(root / "source/T1.nii.gz"),
                t2=str(root / "source/T2_on_T1.nii.gz"),
                regions=True,
            )
            first = project.begin(options)
            target = w.relative_path(project.root, first["directory"])
            shutil.copytree(root, target)
            interrupted = project.update(first["id"], "verifying")
            old_token = interrupted["token"]
            old_control = w.relative_path(project.root, interrupted["control"])
            w.atomic_json(
                old_control,
                dict(status="finished", token=old_token, pid=999999, identity="old"),
            )
            widget.open_project(str(project.path))
            wait_for(
                lambda: (
                    project.read()["runs"][0]["state"] == "complete"
                    and widget.process.state() == qt.QProcess.NotRunning
                )
            )
            result = project.read()["runs"][0]
            assert (
                str(widget.status.text).startswith("Verified result loaded.")
                and result["attempts"] == 1
            )
            assert (
                result["token"] != old_token
                and result["control"] != interrupted["control"]
            )
            assert result["worker_history"][-1]["token"] == old_token
            assert w.read_json(old_control)["token"] == old_token
            recovery = True
            # File verification is committed even when the GUI loader raises.
            second = project.begin(options)
            second_root = w.relative_path(project.root, second["directory"])
            shutil.copytree(root, second_root)
            widget.run_record = project.update(second["id"], "verifying")
            widget.project = project
            actual_load = widget.load_descriptor

            def display_fails(*args, **kwargs):
                raise RuntimeError(
                    "Controlled display failure after successful verification"
                )

            widget.load_descriptor = display_fails
            widget.inspect_result(
                second_root,
                w.relative_path(project.root, second["descriptor"]),
                require_refined=True,
                project_run=True,
            )
            wait_for(lambda: widget.process.state() == qt.QProcess.NotRunning)
            assert project.read()["runs"][1]["state"] == "complete"
            widget.load_descriptor = actual_load
            widget.open_project(str(project.path))
            wait_for(
                lambda: (
                    str(widget.status.text).startswith("Verified result loaded.")
                    and widget.process.state() == qt.QProcess.NotRunning
                )
            )
            assert widget.run_record["id"] == second["id"]
            completion_before_display = True
            # A real sleeping process stands in for another active verifier.
            third = project.begin(options)
            third = project.update(third["id"], "verifying")
            control = w.relative_path(project.root, third["control"])
            import subprocess

            bundle, _ = widget.verify_bundle()
            env = dict(slicer.util.startupEnvironment())
            env.pop("PYTHONHOME", None)
            env.pop("PYTHONPATH", None)
            sleeper = subprocess.Popen(
                [
                    python,
                    str(bundle / "desktop_bootstrap.py"),
                    "start-external",
                    "--control",
                    str(control),
                    "--token",
                    third["token"],
                    "--",
                    python,
                    "-c",
                    "import time;time.sleep(60)",
                ],
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            try:
                wait_for(lambda: control.is_file() and "pid" in w.read_json(control))
                widget.open_project(str(project.path))
                wait_for(
                    lambda: (
                        widget.process.state() == qt.QProcess.NotRunning
                        and "another worker" in str(widget.status.text)
                    )
                )
                active = project.read()["runs"][2]
                assert (
                    active["state"] == "verifying"
                    and active["token"] == third["token"]
                    and sleeper.poll() is None
                )
                active_worker_preserved = True
            finally:
                subprocess.run(
                    [
                        python,
                        str(bundle / "desktop_bootstrap.py"),
                        "cancel",
                        "--control",
                        str(control),
                        "--token",
                        third["token"],
                        "--force",
                    ],
                    env=env,
                    check=True,
                    capture_output=True,
                )
                sleeper.wait(timeout=10)
        assert all(
            w.digest(root / name) == expected for name, expected in before.items()
        )
        result = dict(
            status="passed",
            Slicer_version=slicer.app.applicationVersion,
            Qt_version=qt.qVersion(),
            native_result_replacements=cycles,
            old_result_released_before_new_load=True,
            batched_parent_before_auxiliary_removal=True,
            repeated_surface_replacement=True,
            idempotent_cleanup=True,
            shared_display_node_and_visibility_preserved=True,
            stale_owned_ID_reuse_preserved=True,
            unrelated_user_scan_preserved=True,
            stopped_verification_reopened_without_inference=recovery,
            completed_files_survive_controlled_display_failure=completion_before_display,
            active_other_worker_not_cancelled=active_worker_preserved,
            source_file_hashes_unchanged=True,
            neural_inference_executed=False,
            native_slice_and_3D_display_managers=bool(views),
            Windows_native_execution_tested=False,
            OpenGL_rendering_tested=False,
            anatomical_accuracy_established=False,
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        w.atomic_json(output, result)
        print("AUTO_UNIFORM_LIFECYCLE_TEST", json.dumps(result), flush=True)
        widget.cleanup()
        for view in views:
            view.setMRMLScene(None)
        slicer.app.exit(0)
    except BaseException as error:
        traceback.print_exc()
        output.parent.mkdir(parents=True, exist_ok=True)
        w.atomic_json(
            output,
            dict(status="failed", error=str(error), traceback=traceback.format_exc()),
        )
        if widget:
            try:
                widget.cleanup()
            except Exception:
                pass
        for view in views:
            view.setMRMLScene(None)
        slicer.app.exit(1)


main()
