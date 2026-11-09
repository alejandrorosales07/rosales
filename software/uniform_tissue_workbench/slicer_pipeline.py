"""Portable whole-head, tissue, FLAIR and LST review; runs inside 3D Slicer."""

from pathlib import Path
import hashlib, importlib.util, json, os, re, traceback
import numpy as np
import slicer, qt, vtk


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def array_hash(a):
    return hashlib.sha256(
        np.ascontiguousarray(a, dtype=np.float64).tobytes()
    ).hexdigest()


def scene_filename(label):
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", label).strip("._") or "Head"
    return name + "_Tissues_FLAIR_LST_0150.mrb"


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def checked(root):
    r = json.loads((root / "review.json").read_text())
    if r.get("status") != "complete":
        raise ValueError("Incomplete pipeline review")
    for name, h in r["sha256"].items():
        p = root / name
        if not p.resolve().is_relative_to(root) or sha(p) != h:
            raise ValueError("Changed review file: " + name)
    return r


def load_review(directory):
    root = Path(directory).resolve()
    r = checked(root)
    helper = module(root / "viewer_helpers.py", "_au_pipeline_viewer")
    volumes = {}
    arrays = {}
    segments = {}
    for key in ["T1", "T2", "T2_on_T1", "confidence"] + (
        ["FLAIR", "FLAIR_on_T1"] if r["FLAIR_available"] else []
    ):
        v = slicer.util.loadVolume(str(root / r["volumes"][key]))
        v.SetName(r["case_name"] + "_" + key)
        v.SetAttribute("AU.Role", key)
        volumes[key] = v
        arrays[key] = slicer.util.arrayFromVolume(v).copy()
        signal = arrays[key][arrays[key] > 0]
        if signal.size:
            low, high = np.percentile(signal, [1, 99])
            v.GetDisplayNode().AutoWindowLevelOff()
            v.GetDisplayNode().SetWindowLevel(
                max(float(high - low), 1), float((low + high) / 2)
            )
    schema = r["schema"]["labels"]
    specs = [
        ("tissues", schema, "T1"),
        (
            "Uniform",
            [dict(id=1, name="Whole_head_foreground", rgba=[0, 0.85, 0.9, 1])],
            "T1",
        ),
        (
            "disagreement",
            [dict(id=1, name="Three_plane_disagreement", rgba=[1, 0.7, 0, 1])],
            "T1",
        ),
        (
            "unassigned_candidate",
            [dict(id=1, name="Unassigned_G4_Output4", rgba=[0.9, 0.1, 1, 1])],
            "T1",
        ),
    ]
    if r["FLAIR_available"]:
        specs += [
            (
                "WMH_on_T1",
                [dict(id=1, name="LST_lesion_candidate", rgba=[1, 0.1, 0.2, 1])],
                "T1",
            ),
            (
                "WMH_native_FLAIR",
                [dict(id=1, name="LST_native_FLAIR_candidate", rgba=[1, 0.1, 0.2, 1])],
                "FLAIR",
            ),
        ]
    for key, labels, reference in specs:
        node, a = helper.import_segmentation(
            root / r["volumes"][key],
            r["case_name"] + "_" + key,
            labels,
            volumes[reference],
        )
        node.SetAttribute("AU.Role", key)
        node.SetAttribute("AU.ReferenceRole", reference)
        if key == "tissues":
            node.SetAttribute(
                "AU.Model", "ForkNet+; automatic research predictions; review required"
            )
        node.GetDisplayNode().SetOpacity2DFill(0.25 if key == "tissues" else 0.6)
        node.GetDisplayNode().SetOpacity2DOutline(0.8)
        node.GetDisplayNode().SetVisibility(key in ["tissues", "Uniform", "WMH_on_T1"])
        if key == "Uniform":
            node.GetDisplayNode().SetOpacity2DFill(0.0)
            node.GetDisplayNode().SetOpacity3D(0.1)
        node.GetDisplayNode().SetVisibility3D(False)
        segments[key] = node
        arrays[key] = a
    helper.configure_views(volumes["T1"])
    text = slicer.mrmlScene.AddNewNodeByClass(
        "vtkMRMLTextNode", "Auto_Uniform_pipeline_scope"
    )
    text.SetText(
        "Uniform identifies whole-head foreground, including internal air. ForkNet+ provides 14 named tissue outputs; unnamed G4 Output4 stays separate (lens identity unverified). Three-plane per-voxel voting, no added mask smoothing. LST-AI estimates FLAIR-hyperintense lesion candidates using an MS-trained ensemble; vascular WMH accuracy not established. Native FLAIR lesion volume and T1-mapped tissue overlap are separate measurements. Original MRI values preserved. "
        + r["source"]
    )
    table = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLTableNode", "Tissue_volumes_mL")
    for name in ["Tissue", "Volume_mL", "Voxels", "Outside_Uniform_mL"]:
        col = vtk.vtkStringArray()
        col.SetName(name)
        table.AddColumn(col)
    for row in r["tissues"]["tissues"]:
        i = table.AddEmptyRow()
        for j, value in enumerate(
            [
                row["tissue"],
                format(row["volume_ml"], ".6f"),
                str(row["voxels"]),
                format(row["volume_outside_Uniform_ml"], ".6f"),
            ]
        ):
            table.SetCellText(i, j, value)
    if r["FLAIR_available"]:
        wmh = slicer.mrmlScene.AddNewNodeByClass(
            "vtkMRMLTextNode", "LST_native_FLAIR_measurement"
        )
        wmh.SetText(json.dumps(r["WMH"], indent=2))
    return dict(
        root=root,
        report=r,
        helper=helper,
        volumes=volumes,
        segments=segments,
        arrays=arrays,
    )


def controls(state, parent=None):
    parent = parent if parent is not None else slicer.util.mainWindow()
    if parent is None:
        return None
    r = state["report"]
    dock = qt.QDockWidget("Rosales: tissues and FLAIR", parent)
    widget = qt.QWidget()
    layout = qt.QVBoxLayout(widget)
    dock.setWidget(widget)
    note = qt.QLabel(
        r["case_name"] + "\nAutomatic predictions; anatomical review pending."
    )
    note.wordWrap = True
    layout.addWidget(note)
    flags = r.get("quality", {}).get("flags", [])
    if flags:
        issue = qt.QLabel(
            "Review flags: " + ", ".join(f["code"].replace("_", " ") for f in flags)
        )
        issue.wordWrap = True
        issue.setStyleSheet("color: #ed9b60;")
        layout.addWidget(issue)
    modality = qt.QComboBox()
    keys = ["T1", "T2_on_T1"] + (
        ["FLAIR_on_T1", "FLAIR"] if r["FLAIR_available"] else []
    )
    modality.addItems(
        ["Original T1", "Registered T2 (bias-corrected derivative)"]
        + (
            ["Registered FLAIR", "Original FLAIR + native LST mask"]
            if r["FLAIR_available"]
            else []
        )
    )
    layout.addWidget(modality)
    selector = qt.QComboBox()
    groups = r["schema"].get("groups", {})
    presets = ["All tissues", *groups, "No tissues"]
    selector.addItems(presets)
    layout.addWidget(selector)
    table = qt.QTableWidget(len(r["tissues"]["tissues"]), 3)
    table.setHorizontalHeaderLabels(["Tissue", "mL", "Voxels"])
    table.setEditTriggers(qt.QAbstractItemView.NoEditTriggers)
    table.setSelectionBehavior(qt.QAbstractItemView.SelectRows)
    for i, row in enumerate(r["tissues"]["tissues"]):
        unknown = row["id"] == 13 and row["voxels"] == 0
        for j, v in enumerate(
            [
                "Extra output (unassigned)"
                if unknown
                else row["tissue"].replace("_", " "),
                "Not assigned" if unknown else format(row["volume_ml"], ".3f"),
                "—" if unknown else format(row["voxels"], ","),
            ]
        ):
            table.setItem(i, j, qt.QTableWidgetItem(v))
    table.resizeColumnsToContents()
    table.setMinimumHeight(270)
    layout.addWidget(table)
    checks = {}
    for key, label, initial in [
        ("Uniform", "Whole-head outline", True),
        ("lesion", "LST lesion candidates", True),
        ("disagreement", "Plane disagreement", False),
        (
            "unassigned_candidate",
            "Unassigned model output (identity unverified)",
            False,
        ),
    ]:
        c = qt.QCheckBox(label)
        c.checked = initial
        c.enabled = key != "lesion" or r["FLAIR_available"]
        checks[key] = c
        layout.addWidget(c)
    surface = qt.QCheckBox("Show selected tissues in 3D")
    layout.addWidget(surface)
    summary = r["tissues"]["summary"]
    text = (
        "Labelled tissues: "
        + format(summary["labelled_tissue_volume_ml"], ".2f")
        + " mL\nWhole-head Uniform: "
        + format(summary["Uniform_volume_ml"], ".2f")
        + " mL"
    )
    if r["FLAIR_available"]:
        w = r["WMH"]
        text += (
            "\nLST candidates (native FLAIR): "
            + format(w["total_lesion_volume_ml"], ".3f")
            + " mL\nWithin predicted WM (mapped T1): "
            + format(w["tissue_overlap"]["lesion_volume_within_predicted_WM_ml"], ".3f")
            + " mL"
        )
    else:
        text += "\nNo FLAIR supplied; WMH was not measured."
    volume_text = qt.QLabel(text)
    volume_text.wordWrap = True
    layout.addWidget(volume_text)
    note = qt.QLabel(
        "14 named channels. The extra G4 output is unassigned and shown separately. No added mask smoothing. LST candidates require review; model trained for MS lesions."
    )
    note.wordWrap = True
    layout.addWidget(note)

    def apply(*unused):
        native = keys[modality.currentIndex] == "FLAIR"
        slicer.util.setSliceViewerLayers(
            background=state["volumes"][keys[modality.currentIndex]],
            foreground=None,
            label=None,
        )
        allowed = (
            {row["id"] for row in r["schema"]["labels"]}
            if selector.currentIndex == 0
            else set(groups[presets[selector.currentIndex]])
            if selector.currentIndex < len(presets) - 1
            else set()
        )
        t = state["segments"]["tissues"]
        t.GetDisplayNode().SetVisibility(not native)
        for row in r["schema"]["labels"]:
            sid = t.GetSegmentation().GetSegmentIdBySegmentName(row["name"])
            if sid:
                t.GetDisplayNode().SetSegmentVisibility(sid, row["id"] in allowed)
        for key in ["Uniform", "disagreement", "unassigned_candidate"]:
            state["segments"][key].GetDisplayNode().SetVisibility(
                checks[key].checked and not native
            )
        if r["FLAIR_available"]:
            state["segments"]["WMH_on_T1"].GetDisplayNode().SetVisibility(
                checks["lesion"].checked and not native
            )
            state["segments"]["WMH_native_FLAIR"].GetDisplayNode().SetVisibility(
                checks["lesion"].checked and native
            )
        for key in ["tissues", "Uniform"] + (
            ["WMH_on_T1", "WMH_native_FLAIR"] if r["FLAIR_available"] else []
        ):
            node = state["segments"][key]
            if surface.checked and node.GetDisplayNode().GetVisibility():
                node.CreateClosedSurfaceRepresentation()
            node.GetDisplayNode().SetVisibility3D(
                surface.checked and node.GetDisplayNode().GetVisibility()
            )

    def isolate(row, column):
        selected = r["tissues"]["tissues"][row]
        modality.setCurrentIndex(0)
        selector.setCurrentIndex(0)
        apply()
        t = state["segments"]["tissues"]
        for item in r["schema"]["labels"]:
            sid = t.GetSegmentation().GetSegmentIdBySegmentName(item["name"])
            if sid:
                t.GetDisplayNode().SetSegmentVisibility(
                    sid, item["id"] == selected["id"]
                )
        if selected["center_RAS_mm"]:
            state["helper"].jump_slices(selected["center_RAS_mm"])

    table.connect("cellDoubleClicked(int,int)", isolate)
    modality.connect("currentIndexChanged(int)", apply)
    selector.connect("currentIndexChanged(int)", apply)
    for c in checks.values():
        c.connect("toggled(bool)", apply)
    surface.connect("toggled(bool)", apply)
    layout.addStretch(1)
    parent.addDockWidget(qt.Qt.RightDockWidgetArea, dock)
    dock.show()
    apply()
    state["controls"] = dict(
        dock=dock,
        modality=modality,
        selector=selector,
        table=table,
        checks=checks,
        surface=surface,
        apply=apply,
        isolate=isolate,
        volume_text=volume_text,
    )
    return state["controls"]


def reconstructed(node, reference):
    shape = slicer.util.arrayFromVolume(reference).shape
    out = np.zeros(shape, np.uint16)
    for j in range(node.GetSegmentation().GetNumberOfSegments()):
        sid = node.GetSegmentation().GetNthSegmentID(j)
        segment = node.GetSegmentation().GetSegment(sid)
        tag = vtk.mutable("")
        if not segment.GetTag("Uniform.OriginalLabelValue", tag):
            raise RuntimeError("Segment lost source ID")
        value = int(str(tag))
        mask = slicer.util.arrayFromSegmentBinaryLabelmap(node, sid, reference).astype(
            bool
        )
        if np.any(out[mask]):
            raise RuntimeError("Unexpected overlapping segments")
        out[mask] = value
    return out


def verify_native(state):
    geometry = module(state["root"] / "scene_geometry.py", "_au_pipeline_geometry")
    expected = json.loads((state["root"] / "native_expectations.json").read_text())
    actual = {}
    for key, a in state["arrays"].items():
        reference = (
            "FLAIR"
            if key == "WMH_native_FLAIR"
            else "T1"
            if key in state["segments"]
            else key
        )
        node = state["volumes"][reference]
        source = expected[key]
        reader = state["helper"].matrix(node)
        target, audit = geometry.choose_scene_affine(
            source["affine"],
            {"source": source["affine"]},
            source["shape"],
            reader,
            tuple(a.shape[::-1]),
        )
        transform = np.asarray(audit["scene_IJK_to_source_IJK"])
        axes = [int(np.flatnonzero(abs(transform[i, :3]) > 0.5)[0]) for i in range(3)]
        values = np.transpose(np.transpose(a, (2, 1, 0)), axes)
        for i, j in enumerate(axes):
            if transform[i, j] < 0:
                values = np.flip(values, axis=i)
        h = array_hash(values)
        if h != source["hash"]:
            raise RuntimeError("Native array mismatch: " + key)
        actual[key] = dict(
            hash=h,
            scene_IJK_to_source_IJK=transform.tolist(),
            maximum_corner_displacement_mm=audit["maximum_reader_form_corner_error_mm"],
        )
    for key, node in state["segments"].items():
        if (
            float(node.GetSegmentation().GetConversionParameter("Smoothing factor"))
            != 0
        ):
            raise RuntimeError("Unexpected surface smoothing")
        ref = state["volumes"]["FLAIR" if key == "WMH_native_FLAIR" else "T1"]
        if not np.array_equal(reconstructed(node, ref), state["arrays"][key]):
            raise RuntimeError("Segmentation changed source mask: " + key)
    window = qt.QMainWindow()
    c = controls(state, window)
    for i in range(c["modality"].count):
        c["modality"].setCurrentIndex(i)
        for j in range(c["selector"].count):
            c["selector"].setCurrentIndex(j)
            c["apply"]()
    for row in range(c["table"].rowCount):
        c["isolate"](row, 0)
    for check in c["checks"].values():
        check.checked = True
        c["apply"]()
        check.checked = False
        c["apply"]()
    # Exercise conversion without changing any binary voxel mask.
    c["surface"].checked = True
    c["apply"]()
    c["surface"].checked = False
    c["apply"]()
    for key, node in state["segments"].items():
        reference = state["volumes"]["FLAIR" if key == "WMH_native_FLAIR" else "T1"]
        if not np.array_equal(reconstructed(node, reference), state["arrays"][key]):
            raise RuntimeError("3D conversion changed a binary mask")
    c["checks"]["Uniform"].checked = True
    c["checks"]["lesion"].checked = True
    c["modality"].setCurrentIndex(0)
    c["selector"].setCurrentIndex(0)
    c["apply"]()
    window.close()
    return dict(
        Slicer_version=slicer.app.applicationVersion,
        all_native_arrays_match_independent_NIfTI=True,
        arrays=actual,
        all_segmentation_voxels_verified=True,
        all_tissue_rows_and_modality_presets_tested=True,
        original_MRI_values_preserved=True,
        added_mask_smoothing=False,
        platform="Linux Qt offscreen; Windows interactive runtime untested",
    )


def from_scene(root):
    r = checked(root)
    saved = json.loads((root / "scene_verification.json").read_text())
    path = root / saved["scene"]
    if sha(path) != saved["scene_sha256"]:
        raise ValueError("Saved scene changed")
    if not slicer.util.loadScene(str(path)):
        raise RuntimeError("Scene reopen failed")
    volumes = {
        n.GetAttribute("AU.Role"): n
        for n in slicer.util.getNodesByClass("vtkMRMLScalarVolumeNode")
        if n.GetAttribute("AU.Role")
    }
    segments = {
        n.GetAttribute("AU.Role"): n
        for n in slicer.util.getNodesByClass("vtkMRMLSegmentationNode")
        if n.GetAttribute("AU.Role")
    }
    arrays = {k: slicer.util.arrayFromVolume(v).copy() for k, v in volumes.items()}
    arrays.update(
        {
            k: reconstructed(n, volumes[n.GetAttribute("AU.ReferenceRole")])
            for k, n in segments.items()
        }
    )
    return dict(
        root=root,
        report=r,
        helper=module(root / "viewer_helpers.py", "_au_pipeline_reopen"),
        volumes=volumes,
        segments=segments,
        arrays=arrays,
    )


def main():
    root = Path(
        os.environ.get("UNIFORM_PIPELINE_REVIEW", str(Path(__file__).resolve().parent))
    ).resolve()
    reopen = os.environ.get("UNIFORM_PIPELINE_REOPEN") == "1"
    batch = os.environ.get("UNIFORM_PIPELINE_BATCH") == "1"
    state = from_scene(root) if reopen else load_review(root)
    if batch:
        record = verify_native(state)
        if reopen:
            record["saved_scene_roundtrip_verified"] = True
            (root / "scene_reopen_verification.json").write_text(
                json.dumps(record, indent=2) + "\n"
            )
        else:
            name = scene_filename(state["report"]["case_name"])
            path = root / name
            if path.exists():
                raise FileExistsError(path)
            if not slicer.util.saveScene(str(path)):
                raise RuntimeError("Scene save failed")
            record.update(scene=name, scene_sha256=sha(path))
            (root / "scene_verification.json").write_text(
                json.dumps(record, indent=2) + "\n"
            )
        print("PIPELINE_REVIEW_VERIFIED", json.dumps(record), flush=True)
        slicer.app.exit(0)
    else:
        controls(state)
        if not hasattr(slicer, "autoUniformPipelineReviews"):
            slicer.autoUniformPipelineReviews = []
        slicer.autoUniformPipelineReviews.append(state)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        if os.environ.get("UNIFORM_PIPELINE_BATCH") == "1":
            slicer.app.exit(1)
        else:
            raise
