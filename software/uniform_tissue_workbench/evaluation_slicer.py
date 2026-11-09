"""Load this development comparison in 3D Slicer, with a per-tissue selector.

Use Slicer's File > Add Data for the .mrb, or run this script with --python-script.
From Python console: import runpy; runpy.run_path('/path/Review_Evaluation_in_Slicer.py',run_name='__main__')
"""

from pathlib import Path
import hashlib, importlib.util, json, os, traceback
import numpy as np
import slicer, qt, vtk


def digest(a):
    return hashlib.sha256(
        np.ascontiguousarray(a, dtype=np.float64).tobytes()
    ).hexdigest()


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def load_evaluation(directory):
    root = Path(directory).resolve()
    report = json.loads((root / "evaluation.json").read_text())
    for rel, h in report["sha256"].items():
        p = root / rel
        if not p.resolve().is_relative_to(root) or sha(p) != h:
            raise RuntimeError("Evaluation artifact changed: " + rel)
    if report["status"] != "complete":
        raise RuntimeError("Incomplete comparison")
    viewer = module(root / "viewer_helpers.py", "_evaluation_viewer")
    schema = json.loads((root / "grace11_labels.json").read_text())["labels"]
    inputs = report["Slicer_inputs"]
    mri = slicer.util.loadVolume(str(root / inputs["MRI"]))
    mri.SetName(report["case_name"] + "_T1_original_values")
    values = slicer.util.arrayFromVolume(mri)
    signal = values[values > 0]
    low, high = np.percentile(signal, [1, 99]) if signal.size else (0, 1)
    mri.GetDisplayNode().AutoWindowLevelOff()
    mri.GetDisplayNode().SetWindowLevel(
        max(float(high - low), 1), float((high + low) / 2)
    )
    prediction, pvalues = viewer.import_segmentation(
        root / inputs["prediction"], "Prediction_11_tissues", schema, mri
    )
    ref_schema = [
        r
        for r in schema
        if any(
            t["prediction_id"] == r["id"] and t["reference_ids"]
            for t in report["tissues"]
        )
    ] + [
        dict(
            id=65535,
            name="Unknown_unmapped_reference_tissue",
            rgba=[0.4, 0.4, 0.4, 1.0],
        )
    ]
    reference, rvalues = viewer.import_segmentation(
        root / inputs["reference_correspondences"],
        "Candidate_reference_correspondences",
        ref_schema,
        mri,
    )
    original = slicer.util.loadLabelVolume(str(root / inputs["reference_original"]))
    original.SetName("Original_reference_15_IDs_READ_ONLY")
    original.GetDisplayNode().SetVisibility(False)
    errors = {}
    error_values = {}
    for row in report["tissues"]:
        if not row.get("error_map"):
            continue
        error_schema = [
            dict(id=1, name="Agreement_TP", rgba=[0.3, 0.9, 0.4, 1.0]),
            dict(id=2, name="Prediction_only_FP", rgba=[1.0, 0.15, 0.15, 1.0]),
            dict(id=3, name="Reference_only_FN", rgba=[0.2, 0.5, 1.0, 1.0]),
        ]
        node, array = viewer.import_segmentation(
            root / inputs["errors"][str(row["prediction_id"])],
            row["name"] + "_comparison",
            error_schema,
            mri,
        )
        node.GetDisplayNode().SetOpacity2DFill(0.65)
        node.GetDisplayNode().SetVisibility(False)
        errors[row["prediction_id"]] = node
        error_values[str(row["prediction_id"])] = array
    prediction.GetDisplayNode().SetOpacity2DFill(0.3)
    prediction.GetDisplayNode().SetOpacity2DOutline(0.8)
    reference.GetDisplayNode().SetOpacity2DFill(0)
    reference.GetDisplayNode().SetOpacity2DOutline(0.9)
    unknown = reference.GetSegmentation().GetSegmentIdBySegmentName(
        "Unknown_unmapped_reference_tissue"
    )
    if unknown:
        reference.GetDisplayNode().SetSegmentVisibility(unknown, False)
    prediction.SetAttribute(
        "Uniform.DataRole",
        "Frozen GRACE prediction; no reference labels used by inference",
    )
    reference.SetAttribute(
        "Uniform.DataRole",
        "Candidate correspondences only; 65535 is unknown, not background",
    )
    viewer.configure_views(mri)
    slicer.util.setSliceViewerLayers(background=mri, foreground=None, label=None)
    note = slicer.mrmlScene.AddNewNodeByClass(
        "vtkMRMLTextNode", "Data_terms_and_comparison_scope"
    )
    note.SetText(
        "IXI025 development reference comparison; no eleven-class anatomical validation. Eleven GRACE predicted tissues; five broad-name correspondences, four scope cautions, fat and general muscle unscored. No smoothing. Unknown reference 65535 is not background. Source MRI: IXI Dataset https://brain-development.org/ixi-dataset/ . Reference: ITIS Foundation https://github.com/ITISFoundation/IXI025 . MRI, reference and derived example data: CC BY-SA3.0 https://creativecommons.org/licenses/by-sa/3.0/ . GRACE: https://github.com/lab-smile/GRACE . No model weights included. Separate restricted model terms apply."
    )
    return dict(
        root=root,
        report=report,
        viewer=viewer,
        mri=mri,
        prediction=prediction,
        reference=reference,
        errors=errors,
        arrays=dict(
            MRI=values,
            prediction=pvalues,
            reference_correspondences=rvalues,
            reference_original=slicer.util.arrayFromVolume(original),
            errors=error_values,
        ),
        unknown_segment_id=unknown,
    )


def controls(state, testing_parent=None):
    parent = testing_parent if testing_parent is not None else slicer.util.mainWindow()
    if parent is None:
        return None
    dock = qt.QDockWidget("Tissue reference comparison", parent)
    widget = qt.QWidget()
    layout = qt.QVBoxLayout(widget)
    dock.setWidget(widget)
    title = qt.QLabel(
        state["report"]["case_name"]
        + " development comparison\n11 predicted tissues; 9 candidate comparisons"
    )
    title.wordWrap = True
    layout.addWidget(title)
    tissues = qt.QComboBox()
    tissues.addItems([r["name"].replace("_", " ") for r in state["report"]["tissues"]])
    layout.addWidget(tissues)
    mode = qt.QComboBox()
    mode.addItems(
        [
            "Difference: red prediction / blue reference",
            "Prediction",
            "Candidate reference",
            "Prediction + reference contours",
        ]
    )
    layout.addWidget(mode)
    text = qt.QLabel()
    text.wordWrap = True
    layout.addWidget(text)
    note = qt.QLabel(
        "Five broad-name matches; four scope cautions. Fat and muscle have no suitable reference. No smoothing. Differences are not confirmed anatomical mistakes."
    )
    note.wordWrap = True
    layout.addWidget(note)
    layout.addStretch(1)

    def apply(*unused):
        row = state["report"]["tissues"][tissues.currentIndex]
        key = row["prediction_id"]
        view = mode.currentIndex
        state["prediction"].GetDisplayNode().SetVisibility(
            view in [1, 3] or not row["reference_ids"]
        )
        state["reference"].GetDisplayNode().SetVisibility(
            bool(row["reference_ids"]) and view in [2, 3]
        )
        for r in state["report"]["tissues"]:
            for name in ["prediction", "reference"]:
                sid = state[name].GetSegmentation().GetSegmentIdBySegmentName(r["name"])
                if sid:
                    state[name].GetDisplayNode().SetSegmentVisibility(
                        sid, r["prediction_id"] == key
                    )
        for k, node in state["errors"].items():
            node.GetDisplayNode().SetVisibility(k == key and view == 0)
            sid = node.GetSegmentation().GetSegmentIdBySegmentName("Agreement_TP")
            if sid:
                node.GetDisplayNode().SetSegmentVisibility(sid, False)
        if state["unknown_segment_id"]:
            state["reference"].GetDisplayNode().SetSegmentVisibility(
                state["unknown_segment_id"], False
            )
        m = row.get("metrics")
        summary = (
            "No compatible reference; showing prediction."
            if m is None
            else "Dice "
            + str(round(m["dice"], 4) if m["dice"] is not None else "undefined")
            + " | HD95 "
            + str(round(m["HD95_mm"], 3) if m["HD95_mm"] is not None else "undefined")
            + " mm"
        )
        text.text = (
            row["status"].replace("_", " ") + ": " + summary + "\n" + row["reason"]
        )
        center = row.get("reference_center_RAS_mm") or row.get(
            "prediction_center_RAS_mm"
        )
        if center:
            state["viewer"].jump_slices(center)

    tissues.connect("currentIndexChanged(int)", apply)
    mode.connect("currentIndexChanged(int)", apply)
    tissues.setCurrentIndex(3)
    apply()
    parent.addDockWidget(qt.Qt.RightDockWidgetArea, dock)
    dock.show()
    result = dict(dock=dock, tissues=tissues, mode=mode, apply=apply, text=text)
    state["controls"] = result
    return result


def verify_native(state):
    expect = json.loads((state["root"] / "native_expectations.json").read_text())
    geometry = module(state["root"] / "scene_geometry.py", "_evaluation_geometry")
    shape = tuple(slicer.util.arrayFromVolume(state["mri"]).shape[::-1])
    target, audit = geometry.choose_scene_affine(
        expect["affine"],
        expect["forms"],
        expect["shape"],
        state["viewer"].matrix(state["mri"]),
        shape,
    )
    transform = np.asarray(audit["scene_IJK_to_source_IJK"])
    axes = [int(np.flatnonzero(abs(transform[i, :3]) > 0.5)[0]) for i in range(3)]

    def to_source(a):
        a = np.transpose(np.transpose(a, (2, 1, 0)), axes)
        for i, j in enumerate(axes):
            if transform[i, j] < 0:
                a = np.flip(a, axis=i)
        return a

    actual = {}
    for key, a in state["arrays"].items():
        if key == "errors":
            continue
        h = digest(to_source(a))
        assert h == expect["hashes"][key], key
        actual[key] = h
    actual["errors"] = {}
    for key, a in state["arrays"]["errors"].items():
        h = digest(to_source(a))
        assert h == expect["hashes"]["errors"][key], key
        actual["errors"][key] = h
    window = qt.QMainWindow()
    c = controls(state, window)
    for i, row in enumerate(state["report"]["tissues"]):
        c["tissues"].setCurrentIndex(i)
        for mode in range(4):
            c["mode"].setCurrentIndex(mode)
            c["apply"]()
            if not row["reference_ids"]:
                assert not state["reference"].GetDisplayNode().GetVisibility()
            if state["unknown_segment_id"]:
                assert (
                    not state["reference"]
                    .GetDisplayNode()
                    .GetSegmentVisibility(state["unknown_segment_id"])
                )
    c["tissues"].setCurrentIndex(3)
    c["mode"].setCurrentIndex(0)
    window.close()
    import itertools

    corner = np.array(list(itertools.product(*[(0, n - 1) for n in shape])), float)
    points = np.c_[corner, np.ones(8)]
    delta = float(
        np.linalg.norm(
            (points @ state["viewer"].matrix(state["mri"]).T)[:, :3]
            - (points @ target.T)[:, :3],
            axis=1,
        ).max()
    )
    assert delta < 0.01, delta
    for node in [state["prediction"], state["reference"], *state["errors"].values()]:
        assert (
            float(node.GetSegmentation().GetConversionParameter("Smoothing factor"))
            == 0.0
        )
    return dict(
        Slicer_version=slicer.app.applicationVersion,
        all_native_arrays_match_independent_NIfTI=True,
        array_hashes=actual,
        scene_IJK_to_file_IJK=transform.tolist(),
        maximum_corner_displacement_mm=delta,
        all_11_tissue_and_4_mode_choices_tested=True,
        unknown_reference_hidden=True,
        smoothing=False,
        platform="Linux Qt offscreen; Windows GUI not tested",
    )


def state_from_scene(directory):
    root = Path(directory).resolve()
    report = json.loads((root / "evaluation.json").read_text())
    record = json.loads((root / "slicer_evaluation_verification.json").read_text())
    for rel, h in report["sha256"].items():
        p = root / rel
        if not p.resolve().is_relative_to(root) or sha(p) != h:
            raise RuntimeError("Evaluation artifact changed: " + rel)
    path = root / record["scene"]
    if sha(path) != record["scene_sha256"]:
        raise RuntimeError("Saved scene changed")
    if not slicer.util.loadScene(str(path)):
        raise RuntimeError("Cannot reopen evaluation scene")
    mri = slicer.util.getNode(report["case_name"] + "_T1_original_values")
    shape = slicer.util.arrayFromVolume(mri).shape
    prediction = slicer.util.getNode("Prediction_11_tissues")
    reference = slicer.util.getNode("Candidate_reference_correspondences")

    def reconstruct(node):
        out = np.zeros(shape, np.uint16)
        for j in range(node.GetSegmentation().GetNumberOfSegments()):
            sid = node.GetSegmentation().GetNthSegmentID(j)
            segment = node.GetSegmentation().GetSegment(sid)
            tag = vtk.mutable("")
            if not segment.GetTag("Uniform.OriginalLabelValue", tag):
                raise RuntimeError("Segment lost original label ID")
            label = int(str(tag))
            mask = slicer.util.arrayFromSegmentBinaryLabelmap(node, sid, mri).astype(
                bool
            )
            if np.any(out[mask]):
                raise RuntimeError("Scene introduced overlapping class labels")
            out[mask] = label
        return out

    errors = {
        r["prediction_id"]: slicer.util.getNode(r["name"] + "_comparison")
        for r in report["tissues"]
        if r.get("error_map")
    }
    original = slicer.util.getNode("Original_reference_15_IDs_READ_ONLY")
    viewer = module(root / "viewer_helpers.py", "_evaluation_reopen_viewer")
    return dict(
        root=root,
        report=report,
        viewer=viewer,
        mri=mri,
        prediction=prediction,
        reference=reference,
        errors=errors,
        arrays=dict(
            MRI=slicer.util.arrayFromVolume(mri),
            prediction=reconstruct(prediction),
            reference_correspondences=reconstruct(reference),
            reference_original=slicer.util.arrayFromVolume(original),
            errors={str(k): reconstruct(node) for k, node in errors.items()},
        ),
        unknown_segment_id=reference.GetSegmentation().GetSegmentIdBySegmentName(
            "Unknown_unmapped_reference_tissue"
        ),
    )


def main():
    root = Path(
        os.environ.get("UNIFORM_EVALUATION_CASE", str(Path(__file__).resolve().parent))
    )
    if os.environ.get("UNIFORM_EVALUATION_REOPEN") == "1":
        state = state_from_scene(root)
        record = verify_native(state)
        record["saved_scene_roundtrip_verified"] = True
        (root / "slicer_evaluation_reopen.json").write_text(
            json.dumps(record, indent=2) + "\n"
        )
        slicer.app.exit(0)
        return
    state = load_evaluation(root)
    if os.environ.get("UNIFORM_EVALUATION_BATCH") == "1":
        record = verify_native(state)
        scene = root / (state["report"]["case_name"] + "_11_Tissue_Comparison_0140.mrb")
        if scene.exists():
            raise FileExistsError(scene)
        if not slicer.util.saveScene(str(scene)):
            raise RuntimeError("Slicer scene save failed")
        record.update(
            scene=scene.name,
            scene_sha256=sha(scene),
            viewer_source_sha256=sha(root / "Review_Evaluation_in_Slicer.py"),
        )
        (root / "slicer_evaluation_verification.json").write_text(
            json.dumps(record, indent=2) + "\n"
        )
        print("EVALUATION_SCENE_VERIFIED", json.dumps(record), flush=True)
        slicer.app.exit(0)
    else:
        controls(state)
        if not hasattr(slicer, "uniformEvaluations"):
            slicer.uniformEvaluations = []
        slicer.uniformEvaluations.append(state)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        if os.environ.get("UNIFORM_EVALUATION_BATCH") == "1":
            slicer.app.exit(1)
        else:
            raise
