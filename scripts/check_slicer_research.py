"""Native Qt/MRML research flows with controlled data and installed workers."""

from pathlib import Path
import json, os, sys, time, traceback
import slicer, qt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "SlicerAutoUniform/AutoUniform"))


def wait_for(predicate, seconds=90):
    start = time.monotonic()
    while not predicate():
        if time.monotonic() - start > seconds:
            raise RuntimeError("Timed out waiting for optional research worker")
        slicer.app.processEvents()
        time.sleep(0.01)


def main():
    output = Path(os.environ["AU_RESEARCH_TEST_OUTPUT"])
    widget = None
    try:
        import AutoUniform
        from AutoUniformLib import workflow as w

        root = Path(os.environ["AU_DESKTOP_TEST_CASE"])
        descriptor_path = Path(os.environ["AU_DESKTOP_TEST_DESCRIPTOR"])
        descriptor = w.read_json(descriptor_path)
        fixture_before = {str(p): w.digest(p) for p in root.rglob("*") if p.is_file()}
        widget = AutoUniform.AutoUniformWidget()
        widget.mode.setCurrentIndex(0)
        wait_for(lambda: widget.probe.state() == qt.QProcess.NotRunning)
        widget.settings["python"].text = os.environ["AU_DESKTOP_TEST_PYTHON"]
        widget.load_descriptor(root, descriptor, cache_directory=descriptor_path.parent)
        assert widget.tabs.count == 4 and widget.research_box.collapsed
        original = widget.viewer.reconstructed("tissues").copy()
        for alpha in [0, 35, 100, 20]:
            widget.tissue_opacity.value = alpha
            widget._display()
            assert (
                widget.viewer.segmentations["tissues"]
                .GetDisplayNode()
                .GetOpacity2DFill()
                == alpha / 100.0
            )
        widget.tissue.setCurrentIndex(widget.tissue_ids.index(6))
        widget.overlay_checks["surface"].checked = True
        widget.surface_opacity.value = 55
        widget._display()
        assert widget.viewer.surface.GetDisplayNode().GetOpacity() == 0.55
        widget.overlay_checks["surface"].checked = False
        assert (widget.viewer.reconstructed("tissues") == original).all()
        work = Path(widget.temp.name) / "research"
        work.mkdir()
        widget._research_output = lambda operation, inputs, settings: work / operation
        widget.research_qc_button.click()
        wait_for(lambda: widget.process.state() == qt.QProcess.NotRunning)
        assert getattr(widget, "research_record", {}).get("status") == "complete", (
            widget.status.text
        )
        assert widget.research_open.enabled and widget.research_show.enabled
        first = w.digest(work / "qc/research.json")
        widget.research_qc_button.click()
        wait_for(lambda: widget.process.state() == qt.QProcess.NotRunning)
        assert w.digest(work / "qc/research.json") == first
        for i in range(3):
            widget.show_research_map()
            widget._display()
        assert "research" in widget.viewer.segmentations
        assert (widget.viewer.reconstructed("tissues") == original).all()
        paths, schema = widget._research_paths()
        widget._run_research(
            "compare",
            dict(MRI=paths["MRI"], a=paths["labels"], b=paths["labels"]),
            dict(schema_a=schema, schema_b=schema),
        )
        wait_for(lambda: widget.process.state() == qt.QProcess.NotRunning)
        result = w.read_json(work / "compare/results.json")
        assert all(r["dice"] in [1, None] for r in result["rows"])
        widget.show_research_map()
        assert "research" in widget.viewer.segmentations
        fields = Path(os.environ["AU_RESEARCH_FIELD_FIXTURE"])
        widget._run_research(
            "current_density",
            dict(
                MRI=paths["MRI"],
                labels=paths["labels"],
                electric_field=fields / "E.nii.gz",
                conductivity=fields / "sigma.nii.gz",
                metadata=fields / "density.json",
            ),
            dict(schema=schema),
        )
        wait_for(lambda: widget.process.state() == qt.QProcess.NotRunning)
        density = w.read_json(work / "current_density/results.json")
        assert all(r["median_J_A_per_m2"] in [1, None] for r in density["rows"])
        widget.show_research_map()
        args = dict(
            MRI=paths["MRI"],
            labels=paths["labels"],
            nonlesion=work / "current_density/Jbrain_magnitude_A_per_m2.nii.gz",
            lesion=fields / "J_lesion.nii.gz",
            metadata=fields / "pair.json",
            exclude=fields / "exclude.nii.gz",
        )
        if "regions" in paths:
            args["regions"] = paths["regions"]
        widget._run_research("fields", args, dict(schema=schema))
        wait_for(lambda: widget.process.state() == qt.QProcess.NotRunning)
        paired = w.read_json(work / "fields/results.json")
        assert all(r["PDJ_percent"] in [100, None] for r in paired["rows"])
        widget.show_research_map()
        assert (widget.viewer.reconstructed("tissues") == original).all()
        # T1-only data must not silently produce a FLAIR-derived lesion model.
        widget.research_lesions()
        assert (
            widget.process.state() == qt.QProcess.NotRunning
            and "FLAIR" in widget.status.text
        )
        # Opening a distinct GRACE schema exercises the same guarded viewer lifecycle.
        grace_root = Path(os.environ["AU_GRACE_TEST_CASE"])
        grace_descriptor = Path(os.environ["AU_GRACE_TEST_DESCRIPTOR"])
        widget.load_descriptor(
            grace_root,
            w.read_json(grace_descriptor),
            cache_directory=grace_descriptor.parent,
        )
        assert widget.volumes.rowCount == 11 and widget.tissue_ids == [
            None,
            *range(1, 12),
        ]
        assert (
            widget.descriptor["labels"][0]["name"] == "White_matter"
            and widget.descriptor["labels"][8]["name"] == "Skin"
        )
        widget.research_qc_button.click()
        wait_for(lambda: widget.process.state() == qt.QProcess.NotRunning)
        # The deterministic directory in this test already belongs to another input; refusal is correct.
        assert (
            "changed" in widget.status.text.lower()
            or "differ" in widget.status.text.lower()
        )
        widget._research_output = lambda operation, inputs, settings: (
            work / ("grace_" + operation)
        )
        widget.research_qc_button.click()
        wait_for(lambda: widget.process.state() == qt.QProcess.NotRunning)
        assert len(w.read_json(work / "grace_qc/results.json")["rows"]) == 11
        widget.show_research_map()
        assert widget.viewer.segmentations["research"]
        widget.load_descriptor(root, descriptor, cache_directory=descriptor_path.parent)
        assert (
            widget.volumes.rowCount == 14
            and (widget.viewer.reconstructed("tissues") == original).all()
        )
        # Setup constructs a separate GRACE environment without replacing processing paths.
        processing = widget.settings["python"].text
        region = widget.settings["regions_python"].text
        calls = []
        original_worker = widget._worker

        def worker(python, args, title, callback, **unused):
            calls.append((python, args, title))
            if args[0] == "-c":
                callback(
                    w.result_line(
                        dict(
                            home="/test-home",
                            version=[3, 12],
                            platform="linux",
                            venv=True,
                        )
                    )
                )

        widget.computer_ready = True
        widget._worker = worker
        widget.setup_grace()
        widget._worker = original_worker
        assert (
            len(calls) == 2
            and "install_grace.py" in calls[1][1][0]
            and "--download-research-weights" in calls[1][1]
        )
        assert (
            widget.settings["python"].text == processing
            and widget.settings["regions_python"].text == region
        )
        widget.cleanup()
        widget = None
        assert {
            str(p): w.digest(p) for p in root.rglob("*") if p.is_file()
        } == fixture_before
        result = dict(
            status="passed",
            Slicer_version=slicer.app.applicationVersion,
            Qt_version=qt.qVersion(),
            four_tab_workflow_retained=True,
            QC_private_worker_and_verified_resume=True,
            method_comparison_worker=True,
            Jbrain_derivation_and_PDJ_private_workers=True,
            repeated_research_overlay_replacement=True,
            opacity_preserves_binary_masks=True,
            GRACE_11_and_ForkNet_14_identities_distinct=True,
            T1_only_lesion_analysis_refused=True,
            separate_GRACE_setup_arguments_checked=True,
            original_inputs_unchanged=True,
            neural_inference_in_this_UI_test=False,
            Windows_interactive_tested=False,
            OpenGL_rendering_tested=False,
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
