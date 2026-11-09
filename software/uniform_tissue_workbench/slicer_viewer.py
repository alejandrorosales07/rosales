"""Open a tissue review case in3D Slicer. Run with --python-script."""

from pathlib import Path
import hashlib, json, os, tempfile, re
import numpy as np
import slicer, vtk


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def matrix(node):
    out = vtk.vtkMatrix4x4()
    node.GetIJKToRASMatrix(out)
    return np.array([[out.GetElement(i, j) for j in range(4)] for i in range(4)])


def import_segmentation(path, name, schema, volume):
    label = slicer.util.loadLabelVolume(str(path))
    expected = slicer.util.arrayFromVolume(label).copy()
    colors = slicer.mrmlScene.AddNewNodeByClass(
        "vtkMRMLColorTableNode", name + "_colors"
    )
    colors.SetTypeToUser()
    colors.SetNumberOfColors(max(r["id"] for r in schema) + 1)
    colors.SetColor(0, "Background", 0, 0, 0, 0)
    for row in schema:
        colors.SetColor(row["id"], row["name"], *row.get("display_rgba", row["rgba"]))
    label.GetDisplayNode().SetAndObserveColorNodeID(colors.GetID())
    node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode", name)
    node.CreateDefaultDisplayNodes()
    node.SetReferenceImageGeometryParameterFromVolumeNode(volume)
    node.GetSegmentation().SetConversionParameter("Smoothing factor", "0.0")
    node.GetSegmentation().SetConversionParameter("Decimation factor", "0.0")
    if not slicer.modules.segmentations.logic().ImportLabelmapToSegmentationNode(
        label, node
    ):
        raise RuntimeError("Segmentation import failed")
    for row in schema:
        if not np.any(expected == row["id"]):
            continue
        sid = node.GetSegmentation().GetSegmentIdBySegmentName(row["name"])
        if not sid:
            raise RuntimeError("Imported tissue name mapping failed")
        node.GetSegmentation().GetSegment(sid).SetTag(
            "Uniform.OriginalLabelValue", str(row["id"])
        )
        values = slicer.util.arrayFromSegmentBinaryLabelmap(node, sid, volume)
        if not np.array_equal(values, expected == row["id"]):
            raise RuntimeError("Imported tissue values changed")
    slicer.mrmlScene.RemoveNode(label)
    return node, expected


def configure_views(volume):
    selection = slicer.app.applicationLogic().GetSelectionNode()
    selection.SetReferenceActiveVolumeID(volume.GetID())
    slicer.app.applicationLogic().PropagateVolumeSelection()
    manager = slicer.app.layoutManager()
    if manager:
        manager.setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutFourUpView)
        slicer.util.setSliceViewerLayers(background=volume)
        slicer.util.resetThreeDViews()
        slicer.util.fitSliceViews()
        return
    description = '<layout type="vertical"><item><layout type="horizontal"><item><view class="vtkMRMLSliceNode" singletontag="Red"><property name="orientation" action="default">Axial</property></view></item><item><view class="vtkMRMLViewNode" singletontag="1"/></item></layout></item><item><layout type="horizontal"><item><view class="vtkMRMLSliceNode" singletontag="Green"><property name="orientation" action="default">Coronal</property></view></item><item><view class="vtkMRMLSliceNode" singletontag="Yellow"><property name="orientation" action="default">Sagittal</property></view></item></layout></item></layout>'
    layout = slicer.mrmlScene.GetSingletonNode("vtkMRMLLayoutNode", "vtkMRMLLayoutNode")
    if layout is None:
        layout = slicer.mrmlScene.CreateNodeByClass("vtkMRMLLayoutNode")
        layout.SetSingletonTag("vtkMRMLLayoutNode")
        layout = slicer.mrmlScene.AddNode(layout)
    layout.AddLayoutDescription(3, description)
    layout.SetViewArrangement(3)
    bounds = [0.0] * 6
    volume.GetRASBounds(bounds)
    center = [(bounds[2 * i] + bounds[2 * i + 1]) / 2 for i in range(3)]
    field = max(bounds[2 * i + 1] - bounds[2 * i] for i in range(3)) * 1.06
    for name, orientation in [
        ("Red", "Axial"),
        ("Green", "Coronal"),
        ("Yellow", "Sagittal"),
    ]:
        node = slicer.mrmlScene.CreateNodeByClass("vtkMRMLSliceNode")
        node.SetSingletonTag(name)
        node.SetLayoutName(name)
        node = slicer.mrmlScene.AddNode(node)
        node.SetOrientation(orientation)
        node.SetDimensions(512, 512, 1)
        node.SetFieldOfView(field, field, 1.0)
        for i in range(3):
            node.GetSliceToRAS().SetElement(i, 3, center[i])
        node.UpdateMatrices()
        composite = slicer.mrmlScene.CreateNodeByClass("vtkMRMLSliceCompositeNode")
        composite.SetSingletonTag(name)
        composite.SetLayoutName(name)
        composite = slicer.mrmlScene.AddNode(composite)
        composite.SetBackgroundVolumeID(volume.GetID())
    view = slicer.mrmlScene.CreateNodeByClass("vtkMRMLViewNode")
    view.SetSingletonTag("1")
    view = slicer.mrmlScene.AddNode(view)
    camera = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLCameraNode", "Review_camera")
    camera.SetLayoutName(view.GetLayoutName())
    camera.GetCamera().SetFocalPoint(*center)
    camera.GetCamera().SetPosition(center[0], center[1] + 450, center[2])
    camera.GetCamera().SetViewUp(0, 0, 1)
    camera.GetCamera().ParallelProjectionOn()
    camera.GetCamera().SetParallelScale(field * 0.5)


def jump_slices(point):
    for node in slicer.util.getNodesByClass("vtkMRMLSliceNode"):
        node.JumpSliceByCentering(*point)


def add_controls(tissues, uniform, issues, case, testing_parent=None):
    if slicer.app.commandOptions().noMainWindow and testing_parent is None:
        return
    import qt

    window = testing_parent if testing_parent is not None else slicer.util.mainWindow()
    dock = qt.QDockWidget("Uniform Tissue Workbench", window)
    widget = qt.QWidget()
    layout = qt.QVBoxLayout(widget)
    dock.setWidget(widget)
    layout.addWidget(
        qt.QLabel(
            case["case_name"]
            + " | "
            + str(len(case["schema"]["labels"]))
            + (
                " predicted tissues (GRACE)"
                if case.get("label_role") == "prediction"
                else " imported reference tissues"
            )
        )
    )
    groups = case["schema"].get("groups", {})
    group_names = list(groups)
    preset = qt.QComboBox()
    preset.addItems(
        ["All tissues (" + str(len(case["schema"]["labels"])) + ")"]
        + group_names
        + ["Uniform only"]
    )
    layout.addWidget(preset)
    quality = case["quality"]
    summary = qt.QLabel(
        "Tissue-labelled voxels outside Uniform: "
        + format(quality["labelled_outside_uniform_voxels"], ",")
        + "\nUniform voxels without tissue labels: "
        + format(quality["unlabelled_inside_uniform_voxels"], ",")
    )
    summary.wordWrap = True
    layout.addWidget(summary)
    rows = case.get("tissue_coverage", [])
    table = qt.QTableWidget(len(rows), 4)
    table.setHorizontalHeaderLabels(["Tissue", "mL", "Covered", "Outside"])
    table.setSelectionBehavior(qt.QAbstractItemView.SelectRows)
    table.setEditTriggers(qt.QAbstractItemView.NoEditTriggers)
    for i, row in enumerate(rows):
        values = [
            row["name"].replace("_", " "),
            format(row["volume_ml"], ".2f"),
            format(100 * row["uniform_coverage_fraction"], ".2f") + "%"
            if row["uniform_coverage_fraction"] is not None
            else "Absent",
            format(row["voxels_outside_uniform"], ","),
        ]
        for j, value in enumerate(values):
            table.setItem(i, j, qt.QTableWidgetItem(value))
    table.resizeColumnsToContents()
    table.setMinimumHeight(260)
    table.setToolTip(
        "Coverage by binary Uniform; double-click a row to isolate a tissue."
    )
    layout.addWidget(table)

    def isolate(row, column):
        if not 0 <= row < len(rows):
            return
        selected = rows[row]
        editor = slicer.mrmlScene.GetSingletonNode(
            "SegmentEditor", "vtkMRMLSegmentEditorNode"
        )
        selected_id = tissues.GetSegmentation().GetSegmentIdBySegmentName(
            selected["name"]
        )
        if editor and selected_id:
            editor.SetAndObserveSegmentationNode(tissues)
            editor.SetSelectedSegmentID(selected_id)
        for item in case["schema"]["labels"]:
            sid = tissues.GetSegmentation().GetSegmentIdBySegmentName(item["name"])
            if sid:
                tissues.GetDisplayNode().SetSegmentVisibility(
                    sid, item["id"] == selected["id"]
                )
        if selected.get("center_RAS_mm"):
            jump_slices(selected["center_RAS_mm"])

    table.connect("cellDoubleClicked(int,int)", isolate)

    def apply(index):
        allowed = (
            {r["id"] for r in case["schema"]["labels"]}
            if index == 0
            else set(groups[group_names[index - 1]])
            if index <= len(group_names)
            else set()
        )
        for row in case["schema"]["labels"]:
            sid = tissues.GetSegmentation().GetSegmentIdBySegmentName(row["name"])
            if sid:
                tissues.GetDisplayNode().SetSegmentVisibility(sid, row["id"] in allowed)

    preset.connect("currentIndexChanged(int)", apply)
    preset.connect("activated(int)", apply)
    outline = qt.QCheckBox("Show Uniform outline")
    outline.checked = True
    layout.addWidget(outline)
    outline.connect(
        "toggled(bool)", lambda state: uniform.GetDisplayNode().SetVisibility(state)
    )
    difference = qt.QCheckBox("Show disagreements and low-confidence findings")
    layout.addWidget(difference)

    def set_findings(state):
        if state:
            issues.CreateClosedSurfaceRepresentation()
        issues.GetDisplayNode().SetVisibility(state)

    difference.connect("toggled(bool)", set_findings)
    findings = case.get("review_findings", [])
    position = [-1]
    label = qt.QLabel("Choose Next finding to inspect a disagreement")
    label.wordWrap = True
    layout.addWidget(label)
    button = qt.QPushButton("Next finding")
    layout.addWidget(button)

    def next_finding():
        if not findings:
            label.text = "No disagreements recorded"
            return
        position[0] = (position[0] + 1) % len(findings)
        finding = findings[position[0]]
        jump_slices(finding["center_RAS_mm"])
        issues.GetDisplayNode().SetVisibility(True)
        difference.checked = True
        label.text = (
            str(position[0] + 1)
            + "/"
            + str(len(findings))
            + " "
            + finding["kind"]
            + " | "
            + str(finding["voxels"])
            + " voxels"
        )

    button.connect("clicked()", next_finding)
    note = qt.QLabel(
        (
            "GRACE predictions; anatomical review pending. Purple marks uncalibrated low confidence. Non-commercial research only."
            if case.get("label_role") == "prediction"
            else "Imported reference labels are preserved."
        )
        + " Independent Uniform. No smoothing."
    )
    note.wordWrap = True
    layout.addWidget(note)
    layout.addStretch(1)
    window.addDockWidget(qt.Qt.RightDockWidgetArea, dock)
    if testing_parent is None:
        dock.show()
    if not hasattr(slicer, "uniformTissueWorkbenches"):
        slicer.uniformTissueWorkbenches = []
    slicer.uniformTissueWorkbenches.append(
        dict(
            dock=dock,
            preset=preset,
            outline=outline,
            difference=difference,
            table=table,
            next_button=button,
            finding_label=label,
            set_findings=set_findings,
            apply=apply,
            next_finding=next_finding,
            isolate=isolate,
        )
    )


def load_case(directory):
    root = Path(directory)
    case = json.loads((root / "case.json").read_text())
    if case.get("status") != "complete":
        raise ValueError("Case is incomplete")
    for relative, digest in case["sha256"].items():
        path = root / relative
        if not path.resolve().is_relative_to(root.resolve()) or sha(path) != digest:
            raise ValueError("Case artifact changed: " + relative)
    prefix = case["case_name"]
    volume = slicer.util.loadVolume(
        str(root / case["artifacts"].get("MRI_display", case["artifacts"]["MRI"]))
    )
    volume.SetName(prefix + "_T1_original")
    raw = slicer.util.arrayFromVolume(volume).copy()
    geometry = matrix(volume)
    signal = raw[raw > 0]
    low, high = np.percentile(signal, [1, 99]) if len(signal) else (0, 1)
    volume.GetDisplayNode().AutoWindowLevelOff()
    volume.GetDisplayNode().SetWindowLevel(
        max(float(high - low), 1), float((low + high) / 2)
    )
    for index, relative in enumerate(case.get("auxiliary_MRI", []), 1):
        extra = slicer.util.loadVolume(str(root / relative))
        extra.SetName(prefix + "_auxiliary_" + str(index))
        for description in case.get("auxiliary_geometry", []):
            if description["file"] == relative:
                import importlib.util

                helper_path = Path(__file__).resolve().parent / "scene_geometry.py"
                spec = importlib.util.spec_from_file_location(
                    "_uniform_scene_geometry", helper_path
                )
                helper = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(helper)
                target, audit = helper.choose_scene_affine(
                    description["active_affine"],
                    description["source_forms"],
                    description["source_shape"],
                    matrix(extra),
                    tuple(slicer.util.arrayFromVolume(extra).shape[::-1]),
                )
                transform = vtk.vtkMatrix4x4()
                for i in range(4):
                    for j in range(4):
                        transform.SetElement(i, j, float(target[i, j]))
                extra.SetIJKToRASMatrix(transform)
                extra.SetAttribute("Uniform.GeometryPolicy", description["policy"])
                extra.SetAttribute(
                    "Uniform.SourceIndexTransform",
                    json.dumps(audit["scene_IJK_to_source_IJK"]),
                )
                extra.SetAttribute("Uniform.SceneGeometryAudit", json.dumps(audit))
    tissues, reference = import_segmentation(
        root / case["artifacts"]["reference_labels"],
        prefix
        + (
            "_Predicted_Tissues"
            if case.get("label_role") == "prediction"
            else "_Reference_Tissues"
        ),
        case["schema"]["labels"],
        volume,
    )
    tissues.SetAttribute(
        "Uniform.DataRole",
        "Automatic GRACE predictions; review pending"
        if case.get("label_role") == "prediction"
        else "Imported reference labels",
    )
    tissues.SetAttribute(
        "Uniform.ModelProvenance", json.dumps(case.get("label_provenance", {}))
    )
    tissues.SetAttribute(
        "Uniform.Source",
        case["schema"].get("reference_source", "Imported label source"),
    )
    uniform, u = import_segmentation(
        root / case["artifacts"]["Uniform"],
        prefix + "_Generated_Uniform",
        [dict(id=1, name="Whole_head_foreground", rgba=[0.02, 0.85, 0.87, 1.0])],
        volume,
    )
    display = uniform.GetDisplayNode()
    display.SetOpacity2DFill(0.0)
    display.SetOpacity2DOutline(1.0)
    display.SetOpacity3D(0.12)
    display = tissues.GetDisplayNode()
    display.SetOpacity2DFill(0.28)
    display.SetOpacity2DOutline(0.8)
    display.SetOpacity3D(1.0)
    issues = slicer.mrmlScene.AddNewNodeByClass(
        "vtkMRMLSegmentationNode", prefix + "_Review_findings"
    )
    issues.CreateDefaultDisplayNodes()
    issues.SetReferenceImageGeometryParameterFromVolumeNode(volume)
    issues.GetSegmentation().SetConversionParameter("Smoothing factor", "0.0")
    for name, color, key in [
        (
            "Labelled_tissue_outside_Uniform",
            [1.0, 0.1, 0.2],
            "labelled_outside_uniform",
        ),
        ("Uniform_without_tissue_label", [1.0, 0.6, 0.05], "unlabelled_inside_uniform"),
    ]:
        label = slicer.util.loadLabelVolume(str(root / case["artifacts"][key]))
        values = slicer.util.arrayFromVolume(label).copy()
        slicer.mrmlScene.RemoveNode(label)
        sid = issues.GetSegmentation().AddEmptySegment(name, name, color)
        slicer.util.updateSegmentBinaryLabelmapFromArray(values, issues, sid, volume)
    if "low_confidence" in case["artifacts"]:
        node = slicer.util.loadLabelVolume(
            str(root / case["artifacts"]["low_confidence"])
        )
        values = slicer.util.arrayFromVolume(node).copy()
        slicer.mrmlScene.RemoveNode(node)
        sid = issues.GetSegmentation().AddEmptySegment(
            "Low_model_confidence", "Low_model_confidence", [0.8, 0.2, 1.0]
        )
        slicer.util.updateSegmentBinaryLabelmapFromArray(values, issues, sid, volume)
    for key in ["model_confidence", "model_entropy"]:
        if key in case["artifacts"]:
            node = slicer.util.loadVolume(str(root / case["artifacts"][key]))
            node.SetName(prefix + "_" + key)
            node.SetAttribute(
                "Uniform.DataRole", "Uncalibrated model uncertainty; not accuracy"
            )
    issues.GetDisplayNode().SetOpacity2DFill(0.6)
    issues.GetDisplayNode().SetVisibility(False)
    tissues.CreateClosedSurfaceRepresentation()
    uniform.CreateClosedSurfaceRepresentation()
    editor = slicer.mrmlScene.GetSingletonNode(
        "SegmentEditor", "vtkMRMLSegmentEditorNode"
    )
    if editor is None:
        editor = slicer.mrmlScene.CreateNodeByClass("vtkMRMLSegmentEditorNode")
        editor.SetSingletonTag("SegmentEditor")
        editor = slicer.mrmlScene.AddNode(editor)
    editor.SetAndObserveSegmentationNode(tissues)
    editor.SetAndObserveSourceVolumeNode(volume)
    editor.SetSelectedSegmentID(tissues.GetSegmentation().GetNthSegmentID(0))
    configure_views(volume)
    add_controls(tissues, uniform, issues, case)
    return root, case, volume, tissues, uniform, issues, raw, geometry, reference, u


def batch_save(directory):
    if slicer.mrmlScene.GetNumberOfNodesByClass(
        "vtkMRMLScalarVolumeNode"
    ) or slicer.mrmlScene.GetNumberOfNodesByClass("vtkMRMLSegmentationNode"):
        raise RuntimeError("Batch build requires a fresh scene")
    root, case, volume, tissues, uniform, issues, raw, geometry, reference, u = (
        load_case(directory)
    )
    import qt

    test_window = qt.QMainWindow()
    add_controls(tissues, uniform, issues, case, testing_parent=test_window)
    controls = slicer.uniformTissueWorkbenches[-1]
    if controls["table"].rowCount != len(case["schema"]["labels"]):
        raise RuntimeError("Coverage table is incomplete")
    group_names = list(case["schema"].get("groups", {}))
    if "Skull" in group_names:
        controls["preset"].setCurrentIndex(group_names.index("Skull") + 1)
        for row in case["schema"]["labels"]:
            sid = tissues.GetSegmentation().GetSegmentIdBySegmentName(row["name"])
            if sid and bool(tissues.GetDisplayNode().GetSegmentVisibility(sid)) != (
                row["id"] in case["schema"]["groups"]["Skull"]
            ):
                raise RuntimeError("Tissue preset failed")
    controls["outline"].setChecked(False)
    if uniform.GetDisplayNode().GetVisibility():
        raise RuntimeError("Uniform outline toggle failed")
    controls["outline"].setChecked(True)
    controls["difference"].setChecked(True)
    if not issues.GetDisplayNode().GetVisibility():
        raise RuntimeError("Finding toggle failed")
    controls["next_button"].click()
    if case.get("review_findings"):
        target = case["review_findings"][0]["center_RAS_mm"]
        for node in slicer.util.getNodesByClass("vtkMRMLSliceNode"):
            point = [node.GetSliceToRAS().GetElement(i, 3) for i in range(3)]
            if not np.allclose(point, target, atol=1e-5, rtol=0):
                raise RuntimeError("Finding navigation did not move every slice")
        if "1/" not in controls["finding_label"].text:
            raise RuntimeError("Finding navigation label not updated")
    controls["difference"].setChecked(False)
    controls["preset"].setCurrentIndex(0)
    controls["isolate"](0, 0)
    controls["preset"].setCurrentIndex(len(group_names) + 1)
    controls["preset"].setCurrentIndex(0)
    bounds = [0.0] * 6
    volume.GetRASBounds(bounds)
    center = [(bounds[2 * i] + bounds[2 * i + 1]) / 2 for i in range(3)]
    for node in slicer.util.getNodesByClass("vtkMRMLSliceNode"):
        node.JumpSliceByCentering(*center)
    test_window.close()
    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", case["case_name"])[:80] or "Head"
    scene = root / (
        safe_name
        + "_Uniform_and_"
        + str(len(case["schema"]["labels"]))
        + "_Tissues_0130.mrb"
    )
    seg = root / "volumes/Tissues.seg.nrrd"
    if scene.exists() or seg.exists():
        raise FileExistsError("Choose new scene/segmentation outputs")
    names = [volume.GetName(), tissues.GetName(), uniform.GetName()]
    rows = case["schema"]["labels"]
    uncertainty_before = {
        key: slicer.util.arrayFromVolume(
            slicer.util.getNode(case["case_name"] + "_" + key)
        ).copy()
        for key in ["model_confidence", "model_entropy"]
        if key in case["artifacts"]
    }
    issue_before = {}
    for i in range(issues.GetSegmentation().GetNumberOfSegments()):
        sid = issues.GetSegmentation().GetNthSegmentID(i)
        issue_before[issues.GetSegmentation().GetSegment(sid).GetName()] = (
            slicer.util.arrayFromSegmentBinaryLabelmap(issues, sid, volume).copy()
        )
    with tempfile.TemporaryDirectory(prefix=".slicer-stage-", dir=root) as folder:
        folder = Path(folder)
        stage_scene = folder / scene.name
        stage_seg = folder / seg.name
        if not slicer.util.saveNode(
            tissues, str(stage_seg)
        ) or not slicer.util.saveScene(str(stage_scene)):
            raise RuntimeError("Slicer save failed")
        slicer.mrmlScene.Clear(0)
        if not slicer.util.loadScene(str(stage_scene)):
            raise RuntimeError("Slicer scene reopen failed")
        volume = slicer.util.getNode(names[0])
        tissues = slicer.util.getNode(names[1])
        uniform = slicer.util.getNode(names[2])
        if not np.array_equal(slicer.util.arrayFromVolume(volume), raw):
            raise RuntimeError("MRI values changed on scene roundtrip")
        error = float(abs(matrix(volume) - geometry).max())
        if error > 1e-7:
            raise RuntimeError("MRI grid changed on scene roundtrip")
        for row in rows:
            sid = tissues.GetSegmentation().GetSegmentIdBySegmentName(row["name"])
            if not np.any(reference == row["id"]):
                if sid:
                    raise RuntimeError("Absent tissue introduced")
                continue
            if not sid or not np.array_equal(
                slicer.util.arrayFromSegmentBinaryLabelmap(tissues, sid, volume),
                reference == row["id"],
            ):
                raise RuntimeError("Tissue labels changed on roundtrip")
        sid = uniform.GetSegmentation().GetNthSegmentID(0)
        if not np.array_equal(
            slicer.util.arrayFromSegmentBinaryLabelmap(uniform, sid, volume), u
        ):
            raise RuntimeError("Uniform changed on roundtrip")
        for key, expected in uncertainty_before.items():
            if not np.array_equal(
                slicer.util.arrayFromVolume(
                    slicer.util.getNode(case["case_name"] + "_" + key)
                ),
                expected,
            ):
                raise RuntimeError("Uncertainty map changed")
        issues = slicer.util.getNode(case["case_name"] + "_Review_findings")
        for name, expected in issue_before.items():
            sid = issues.GetSegmentation().GetSegmentIdBySegmentName(name)
            if not sid or not np.array_equal(
                slicer.util.arrayFromSegmentBinaryLabelmap(issues, sid, volume),
                expected,
            ):
                raise RuntimeError("Finding mask changed")
        if (
            float(tissues.GetSegmentation().GetConversionParameter("Smoothing factor"))
            != 0
            or float(
                uniform.GetSegmentation().GetConversionParameter("Smoothing factor")
            )
            != 0
        ):
            raise RuntimeError("Unexpected surface smoothing")
        os.link(stage_scene, scene)
        os.link(stage_seg, seg)
    verification = dict(
        Slicer_version=slicer.app.applicationVersion,
        platform="Linux headless; Windows GUI not tested",
        MRI_values_exact=True,
        tissue_label_values_exact=True,
        label_role=case.get("label_role", "reference"),
        expected_schema_classes=len(rows),
        uncertainty_maps_roundtrip_exact=True,
        review_masks_roundtrip_exact=True,
        Uniform_values_exact=True,
        maximum_MRI_matrix_roundtrip_difference=error,
        reference_segment_count=tissues.GetSegmentation().GetNumberOfSegments(),
        surface_smoothing_factor=0.0,
        Qt_controls_tested=True,
        tissue_presets_tested=True,
        coverage_table_tested=True,
        finding_navigation_tested=True,
        scene_sha256=sha(scene),
    )
    verify = root / "slicer_verification.json"
    verify.write_text(json.dumps(verification, indent=2) + "\n")
    for path in [scene, seg, verify]:
        case["sha256"][path.relative_to(root).as_posix()] = sha(path)
    case["artifacts"].update(
        Slicer_scene=scene.relative_to(root).as_posix(),
        Slicer_reference_segmentation=seg.relative_to(root).as_posix(),
    )
    stage = root / "case.json.stage"
    stage.write_text(json.dumps(case, indent=2) + "\n")
    os.replace(stage, root / "case.json")
    print("SLICER_VERIFIED", json.dumps(verification), flush=True)


if __name__ == "__main__":
    import traceback

    directory = Path(
        os.environ.get("UNIFORM_TISSUE_CASE", str(Path(__file__).resolve().parent))
    )
    if os.environ.get("UNIFORM_TISSUE_BATCH_BUILD") == "1":
        try:
            batch_save(directory)
            slicer.app.exit(0)
        except Exception:
            traceback.print_exc()
            slicer.app.exit(1)
    else:
        load_case(directory)
