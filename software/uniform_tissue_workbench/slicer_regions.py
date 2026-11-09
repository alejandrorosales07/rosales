"""Portable anatomical-region review. Run with Slicer's Python, no ML runtime needed."""

from pathlib import Path
import hashlib, importlib.util, json, os, traceback
import numpy as np
import slicer, qt, vtk


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def native_tables(state, create=True):
    region = state["report"]["regions"]
    rows = region["volumes"]["regions"]
    by_id = {r["id"]: r for r in rows}
    definitions = {
        "regions": (
            ["ID", "Region", "Hemisphere", "Voxels", "T1_volume_mL"],
            [
                [
                    str(r["id"]),
                    pretty(r["name"]),
                    r["hemisphere"],
                    str(r["voxels"]),
                    format(r["volume_ml"], ".6f"),
                ]
                for r in rows
            ],
        ),
        "bilateral": (
            ["Structure", "Left_mL", "Right_mL", "Difference_percent"],
            [
                [
                    pretty(by_id[r["left_id"]]["name"]).removeprefix("Left "),
                    format(r["left_volume_ml"], ".6f"),
                    format(r["right_volume_ml"], ".6f"),
                    format(r["asymmetry_percent"], ".6f")
                    if r["asymmetry_percent"] is not None
                    else "Not measured",
                ]
                for r in region["volumes"]["bilateral"]
            ],
        ),
    }
    if state["report"]["FLAIR_available"]:
        definitions["WMH_by_region"] = (
            ["ID", "Region", "Native_FLAIR_voxels", "Native_FLAIR_mL"],
            [
                [
                    str(r["id"]),
                    pretty(r["name"]),
                    str(r["voxels"]),
                    format(r["volume_ml"], ".6f"),
                ]
                for r in region["WMH_locations"]["regions"]
            ],
        )
        definitions["WMH_clusters"] = (
            [
                "Cluster",
                "Native_FLAIR_voxels",
                "Native_FLAIR_mL",
                "Nearest_ventricle_mm",
            ],
            [
                [
                    str(r["cluster_id"]),
                    str(r["voxels"]),
                    format(r["volume_ml"], ".6f"),
                    format(r["minimum_ventricle_distance_mm"], ".6f")
                    if r["minimum_ventricle_distance_mm"] is not None
                    else "Unavailable",
                ]
                for r in region["WMH_locations"]["clusters"]
            ],
        )
    if create:
        tables = {}
        for role, (columns, values) in definitions.items():
            node = slicer.mrmlScene.AddNewNodeByClass(
                "vtkMRMLTableNode",
                state["report"]["case_name"] + "_" + role + "_measurements",
            )
            node.SetAttribute("AU.RegionTableRole", role)
            for j, name in enumerate(columns):
                column = vtk.vtkStringArray()
                column.SetName(name)
                for row in values:
                    column.InsertNextValue(row[j])
                node.AddColumn(column)
            tables[role] = node
        state["tables"] = tables
        note = slicer.mrmlScene.AddNewNodeByClass(
            "vtkMRMLTextNode", state["report"]["case_name"] + "_Region_quality_review"
        )
        note.SetText(
            json.dumps(
                dict(
                    region_quality=region["quality"],
                    original_tissue_quality=state["report"].get("quality"),
                    anatomical_accuracy_established=False,
                    original_masks_changed=False,
                ),
                indent=2,
            )
        )
    return definitions


def schema_for(state, key):
    schema = state["report"]["regions"]["schema"]["labels"]
    if key in ["regions", "regions_native_FLAIR", "WM_nearest_cortex"]:
        return schema
    if key == "region_support":
        return [dict(id=1, name="Region_model_brain_support", rgba=[0.3, 0.8, 0.9, 1])]
    if key == "region_disagreement":
        return [
            dict(id=1, name="Brain_tissue_outside_region_support", rgba=[1, 0.45, 0, 1])
        ]
    if key == "WMH_distance_bands_native_FLAIR":
        distance = state["report"]["regions"]["WMH_locations"][
            "lateral_ventricle_distance"
        ]["threshold_mm"]
        return [
            dict(
                id=1,
                name="Within_" + str(distance) + "_mm_of_lateral_ventricle_voxel",
                rgba=[1, 0.25, 0.3, 1],
            ),
            dict(
                id=2,
                name="Beyond_" + str(distance) + "_mm_of_lateral_ventricle_voxel",
                rgba=[1, 0.75, 0.1, 1],
            ),
            dict(
                id=3, name="Ventricle_distance_unavailable", rgba=[0.65, 0.65, 0.65, 1]
            ),
        ]
    raise ValueError("Unknown region overlay")


def load_review(directory):
    root = Path(directory).resolve()
    base = module(root / "Open_in_Slicer.py", "_au_regions_base")
    state = base.load_review(root)
    state["base"] = base
    if not state["report"].get("regions"):
        raise ValueError("This review has no anatomical regions")
    keys = ["regions", "region_support", "WM_nearest_cortex", "region_disagreement"]
    if state["report"]["FLAIR_available"]:
        keys += ["regions_native_FLAIR", "WMH_distance_bands_native_FLAIR"]
    for key in keys:
        reference = (
            "FLAIR"
            if key in ["regions_native_FLAIR", "WMH_distance_bands_native_FLAIR"]
            else "T1"
        )
        node, values = state["helper"].import_segmentation(
            root / state["report"]["volumes"][key],
            state["report"]["case_name"] + "_" + key,
            schema_for(state, key),
            state["volumes"][reference],
        )
        node.SetAttribute("AU.Role", key)
        node.SetAttribute("AU.ReferenceRole", reference)
        node.GetDisplayNode().SetVisibility(False)
        node.GetDisplayNode().SetOpacity2DFill(0.18)
        node.GetDisplayNode().SetOpacity2DOutline(0.9)
        node.GetDisplayNode().SetOpacity3D(1.0)
        node.GetDisplayNode().SetVisibility3D(True)
        state["segments"][key] = node
        state["arrays"][key] = values
    # Standard Segment Editor Show 3D remains usable, without console repairs.
    for node in state["segments"].values():
        node.GetDisplayNode().SetVisibility3D(True)
    native_tables(state)
    identity = sha(root / "review.json")
    for collection in ["volumes", "segments", "tables"]:
        for node in state[collection].values():
            node.SetAttribute("AU.RegionalReviewSHA256", identity)
    return state


def loaded_review(root, *, arrays=True):
    """Attach to an already loaded matching MRB without loading duplicate maps."""
    root = Path(root).resolve()
    identity = sha(root / "review.json")
    base = module(root / "Open_in_Slicer.py", "_au_regions_attached")
    report = base.checked(root)
    collections = {}
    for key, kind, attribute in [
        ("volumes", "vtkMRMLScalarVolumeNode", "AU.Role"),
        ("segments", "vtkMRMLSegmentationNode", "AU.Role"),
        ("tables", "vtkMRMLTableNode", "AU.RegionTableRole"),
    ]:
        nodes = {}
        for node in slicer.util.getNodesByClass(kind):
            if node.GetAttribute("AU.RegionalReviewSHA256") != identity:
                continue
            role = node.GetAttribute(attribute)
            if not role or role in nodes:
                raise ValueError(
                    "Multiple copies of this participant are loaded; save edits and close the duplicate review before reopening"
                )
            nodes[role] = node
        collections[key] = nodes
    if not any(collections.values()):
        return None
    volumes = {"T1", "T2", "T2_on_T1", "confidence"}
    segments = {
        "tissues",
        "Uniform",
        "disagreement",
        "unassigned_candidate",
        "regions",
        "region_support",
        "WM_nearest_cortex",
        "region_disagreement",
    }
    tables = {"regions", "bilateral"}
    if report["FLAIR_available"]:
        volumes |= {"FLAIR", "FLAIR_on_T1"}
        segments |= {
            "WMH_on_T1",
            "WMH_native_FLAIR",
            "regions_native_FLAIR",
            "WMH_distance_bands_native_FLAIR",
        }
        tables |= {"WMH_by_region", "WMH_clusters"}
    if any(
        set(collections[key]) != expected
        for key, expected in [
            ("volumes", volumes),
            ("segments", segments),
            ("tables", tables),
        ]
    ):
        raise ValueError(
            "The loaded participant is incomplete; save edits and close it before reopening the full review"
        )
    state = dict(
        root=root,
        base=base,
        report=report,
        helper=module(root / "viewer_helpers.py", "_au_region_attached_helper"),
        **collections,
    )
    if arrays:
        state["arrays"] = {
            k: slicer.util.arrayFromVolume(v) for k, v in state["volumes"].items()
        }
        state["arrays"].update(
            {
                k: base.reconstructed(
                    n, state["volumes"][n.GetAttribute("AU.ReferenceRole")]
                )
                for k, n in state["segments"].items()
            }
        )
    return state


def pretty(name):
    cortical = {
        "caudalanteriorcingulate": "Caudal anterior cingulate",
        "caudalmiddlefrontal": "Caudal middle frontal",
        "entorhinal": "Entorhinal cortex",
        "fusiform": "Fusiform gyrus",
        "inferiorparietal": "Inferior parietal",
        "inferiortemporal": "Inferior temporal",
        "isthmuscingulate": "Isthmus cingulate",
        "lateraloccipital": "Lateral occipital",
        "lateralorbitofrontal": "Lateral orbitofrontal",
        "medialorbitofrontal": "Medial orbitofrontal",
        "middletemporal": "Middle temporal",
        "parahippocampal": "Parahippocampal",
        "paracentral": "Paracentral",
        "parsopercularis": "Pars opercularis",
        "parsorbitalis": "Pars orbitalis",
        "parstriangularis": "Pars triangularis",
        "pericalcarine": "Pericalcarine",
        "postcentral": "Postcentral gyrus",
        "posteriorcingulate": "Posterior cingulate",
        "precentral": "Precentral gyrus",
        "precuneus": "Precuneus",
        "rostralanteriorcingulate": "Rostral anterior cingulate",
        "rostralmiddlefrontal": "Rostral middle frontal",
        "superiorfrontal": "Superior frontal gyrus",
        "superiorparietal": "Superior parietal",
        "superiortemporal": "Superior temporal",
        "supramarginal": "Supramarginal",
        "transversetemporal": "Transverse temporal",
        "insula": "Insula",
        "cuneus": "Cuneus",
        "lingual": "Lingual gyrus",
    }
    if name.startswith(("ctx-lh-", "ctx-rh-")):
        return ("Left " if name.startswith("ctx-lh-") else "Right ") + cortical.get(
            name[7:], name[7:]
        )
    if name == "WM-hypointensities":
        return "T1 white-matter hypointensities"
    return name.replace("-", " ").replace("VentralDC", "ventral diencephalon")


def controls(state, parent=None):
    parent = parent if parent is not None else slicer.util.mainWindow()
    if parent is None:
        return None
    report = state["report"]
    regional = report["regions"]
    rows = regional["volumes"]["regions"]
    by_id = {r["id"]: r for r in rows}
    dock = qt.QDockWidget("Rosales: anatomical regions", parent)
    container = qt.QWidget()
    layout = qt.QVBoxLayout(container)
    scroll = qt.QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setWidget(container)
    dock.setWidget(scroll)
    title = qt.QLabel(report["case_name"] + " | Anatomical region review")
    title.setStyleSheet("font-weight: bold; font-size: 15px;")
    layout.addWidget(title)
    note = qt.QLabel(
        "Automatic labels. Tissue and anatomical-region predictions are separate layers."
    )
    note.wordWrap = True
    layout.addWidget(note)
    if regional["quality"]["flags"] or report.get("quality", {}).get("flags"):
        warning = qt.QLabel("Review needed. Open the Quality tab for flagged areas.")
        warning.wordWrap = True
        warning.setStyleSheet("color: #edb86c; font-weight: bold;")
        layout.addWidget(warning)
    modality = qt.QComboBox()
    backgrounds = ["T1", "T2_on_T1"] + (
        ["FLAIR_on_T1", "FLAIR"] if report["FLAIR_available"] else []
    )
    modality.addItems(
        ["Original T1", "Registered T2"]
        + (["Registered FLAIR", "Original FLAIR"] if report["FLAIR_available"] else [])
    )
    layout.addWidget(modality)
    layer = qt.QComboBox()
    layer.addItems(
        [
            "Anatomical regions",
            "Original tissue predictions",
            "WM nearest-cortex territories",
            "Tissue / region disagreement",
            "Original plane disagreement",
            "Unassigned model output (identity unverified)",
            "No label layer",
        ]
    )
    layout.addWidget(layer)
    row = qt.QHBoxLayout()
    isolate = qt.QCheckBox("Isolate selected region")
    isolate.checked = True
    fill = qt.QCheckBox("Fill labels")
    fill.checked = True
    row.addWidget(isolate)
    row.addWidget(fill)
    layout.addLayout(row)
    lesion = qt.QCheckBox("Show LST lesion candidates")
    lesion.checked = report["FLAIR_available"]
    lesion.enabled = report["FLAIR_available"]
    layout.addWidget(lesion)
    whole_head = qt.QCheckBox("Whole-head outline")
    whole_head.checked = False
    layout.addWidget(whole_head)
    tabs = qt.QTabWidget()
    layout.addWidget(tabs)
    regions_page = qt.QWidget()
    region_layout = qt.QVBoxLayout(regions_page)
    search = qt.QLineEdit()
    search.setPlaceholderText("Find a region, e.g. hippocampus or superior frontal")
    region_layout.addWidget(search)
    table = qt.QTableWidget(len(rows), 4)
    table.setHorizontalHeaderLabels(["Region", "Side", "T1 mL", "Lesion mL (FLAIR)"])
    table.setEditTriggers(qt.QAbstractItemView.NoEditTriggers)
    table.setSelectionBehavior(qt.QAbstractItemView.SelectRows)
    overlaps = {
        r["id"]: r["volume_ml"] for r in regional["WMH_locations"].get("regions") or []
    }
    for i, value in enumerate(rows):
        item = qt.QTableWidgetItem(pretty(value["name"]))
        item.setData(qt.Qt.UserRole, value["id"])
        table.setItem(i, 0, item)
        table.setItem(i, 1, qt.QTableWidgetItem(value["hemisphere"]))
        volume = qt.QTableWidgetItem()
        volume.setData(qt.Qt.DisplayRole, round(value["volume_ml"], 4))
        table.setItem(i, 2, volume)
        amount = qt.QTableWidgetItem()
        if report["FLAIR_available"]:
            amount.setData(qt.Qt.DisplayRole, round(overlaps.get(value["id"], 0.0), 4))
        else:
            amount.setText("Not measured")
        table.setItem(i, 3, amount)
    table.setSortingEnabled(True)
    table.resizeColumnsToContents()
    table.setMinimumHeight(285)
    region_layout.addWidget(table)
    show_all = qt.QPushButton("Show all regions")
    region_layout.addWidget(show_all)
    tabs.addTab(regions_page, "Regions")
    bilateral_page = qt.QWidget()
    bilateral_layout = qt.QVBoxLayout(bilateral_page)
    pairs = regional["volumes"]["bilateral"]
    bilateral = qt.QTableWidget(len(pairs), 4)
    bilateral.setHorizontalHeaderLabels(
        ["Structure", "Left mL", "Right mL", "Difference %"]
    )
    bilateral.setEditTriggers(qt.QAbstractItemView.NoEditTriggers)
    for i, value in enumerate(pairs):
        item = qt.QTableWidgetItem(
            pretty(by_id[value["left_id"]]["name"]).removeprefix("Left ")
        )
        item.setData(qt.Qt.UserRole, value["left_id"])
        bilateral.setItem(i, 0, item)
        for j, number in enumerate(
            [
                value["left_volume_ml"],
                value["right_volume_ml"],
                value["asymmetry_percent"],
            ],
            1,
        ):
            item = qt.QTableWidgetItem()
            if number is None:
                item.setText("Not measured")
            else:
                item.setData(qt.Qt.DisplayRole, round(number, 4))
            bilateral.setItem(i, j, item)
    bilateral.setSortingEnabled(True)
    bilateral.resizeColumnsToContents()
    bilateral_layout.addWidget(bilateral)
    definition = qt.QLabel(
        "Select a left or right volume to centre that structure. Difference = 100 × (left − right) / mean(left, right). Descriptive comparison; no diagnostic cutoff."
    )
    definition.wordWrap = True
    bilateral_layout.addWidget(definition)
    tabs.addTab(bilateral_page, "Left / right")
    wmh = regional["WMH_locations"]
    clusters = wmh.get("clusters", [])
    wmh_page = qt.QWidget()
    wmh_layout = qt.QVBoxLayout(wmh_page)
    status = qt.QLabel(
        "Native FLAIR lesion candidates: "
        + format(wmh["native_lesion_volume_ml"], ".3f")
        + " mL"
        if report["FLAIR_available"]
        else "No FLAIR supplied. WMH was not measured."
    )
    status.wordWrap = True
    wmh_layout.addWidget(status)
    if report["FLAIR_available"]:
        unassigned = next((r["volume_ml"] for r in wmh["regions"] if r["id"] == 0), 0.0)
        status = qt.QLabel(
            "Unassigned to labelled anatomy: "
            + format(unassigned, ".4f")
            + " mL. These voxels remain in the candidate total."
        )
        status.wordWrap = True
        wmh_layout.addWidget(status)
    distance = wmh.get("lateral_ventricle_distance")
    if distance and distance["status"] == "measured":
        status = qt.QLabel(
            "Within "
            + format(distance["threshold_mm"], "g")
            + " mm of lateral-ventricle voxel centres: "
            + format(distance["within_band_volume_ml"], ".3f")
            + " mL. Beyond: "
            + format(distance["beyond_band_volume_ml"], ".3f")
            + " mL. Geometric distance bands."
        )
        status.wordWrap = True
        wmh_layout.addWidget(status)
    cluster_table = qt.QTableWidget(len(clusters), 3)
    cluster_table.setHorizontalHeaderLabels(
        ["Cluster", "FLAIR mL", "Nearest ventricle mm"]
    )
    cluster_table.setEditTriggers(qt.QAbstractItemView.NoEditTriggers)
    for i, value in enumerate(clusters):
        for j, text in enumerate(
            [
                str(value["cluster_id"]),
                format(value["volume_ml"], ".4f"),
                format(value["minimum_ventricle_distance_mm"], ".2f")
                if value["minimum_ventricle_distance_mm"] is not None
                else "Unavailable",
            ]
        ):
            cluster_table.setItem(i, j, qt.QTableWidgetItem(text))
    cluster_table.resizeColumnsToContents()
    wmh_layout.addWidget(cluster_table)
    status = qt.QLabel(
        "Select a cluster to centre the MRI. Cluster counts are connected components, not a clinical lesion count."
    )
    status.wordWrap = True
    wmh_layout.addWidget(status)
    tabs.addTab(wmh_page, "Lesion locations")
    quality_page = qt.QWidget()
    quality_layout = qt.QVBoxLayout(quality_page)
    quality = regional["quality"]
    text = (
        "Brain-tissue labels outside region-model support: "
        + format(quality["brain_tissue_voxels_outside_support"], ",")
        + " voxels.\nBeyond the "
        + format(quality["support_margin_mm"], "g")
        + " mm review margin: "
        + format(quality["brain_tissue_voxels_beyond_margin"], ",")
        + " voxels.\n\n"
    )
    text += (
        "\n".join(flag["code"].replace("_", " ") for flag in quality["flags"])
        or "No simple disagreement flags."
    )
    if report.get("quality", {}).get("flags"):
        text += "\n\nOther tissue review flags:\n" + "\n".join(
            flag["code"].replace("_", " ") for flag in report["quality"]["flags"]
        )
    text += "\n\nThe region model is an independent prediction, not ground truth. Original tissue and lesion masks were preserved."
    issue = qt.QLabel(text)
    issue.wordWrap = True
    quality_layout.addWidget(issue)
    review_issue = qt.QPushButton("Show tissue / region disagreement")
    quality_layout.addWidget(review_issue)
    quality_layout.addStretch(1)
    tabs.addTab(quality_page, "Quality")
    selected = qt.QLabel("Select a region to centre all MRI slices.")
    selected.wordWrap = True
    layout.addWidget(selected)
    ui = dict(
        dock=dock,
        modality=modality,
        layer=layer,
        isolate=isolate,
        fill=fill,
        lesion=lesion,
        whole_head=whole_head,
        table=table,
        bilateral=bilateral,
        clusters=cluster_table,
        tabs=tabs,
        search=search,
        selected_id=None,
        changing=False,
    )

    def apply(*unused):
        if ui["changing"]:
            return
        ui["changing"] = True
        try:
            native = backgrounds[modality.currentIndex] == "FLAIR"
            if native and layer.currentIndex in [1, 2, 3, 4, 5]:
                modality.setCurrentIndex(0)
                native = False
            slicer.util.setSliceViewerLayers(
                background=state["volumes"][backgrounds[modality.currentIndex]],
                foreground=None,
                label=None,
            )
            for node in slicer.util.getNodesByClass("vtkMRMLSegmentationNode"):
                if node.GetAttribute("AU.Role"):
                    node.GetDisplayNode().SetVisibility(False)
            key = [
                "regions_native_FLAIR" if native else "regions",
                "tissues",
                "WM_nearest_cortex",
                "region_disagreement",
                "disagreement",
                "unassigned_candidate",
                None,
            ][layer.currentIndex]
            if key:
                node = state["segments"][key]
                display = node.GetDisplayNode()
                display.SetVisibility(True)
                display.SetVisibility3D(True)
                display.SetOpacity2DFill(0.18 if fill.checked else 0.0)
                if key in ["regions", "regions_native_FLAIR", "WM_nearest_cortex"]:
                    for definition in regional["schema"]["labels"]:
                        sid = node.GetSegmentation().GetSegmentIdBySegmentName(
                            definition["name"]
                        )
                        if sid:
                            display.SetSegmentVisibility(
                                sid,
                                not isolate.checked
                                or ui["selected_id"] is None
                                or definition["id"] == ui["selected_id"],
                            )
            if report["FLAIR_available"]:
                state["segments"][
                    "WMH_native_FLAIR" if native else "WMH_on_T1"
                ].GetDisplayNode().SetVisibility(lesion.checked)
            whole_head.enabled = not native
            state["segments"]["Uniform"].GetDisplayNode().SetVisibility(
                whole_head.checked and not native
            )
        finally:
            ui["changing"] = False

    def select_region(row, column=0):
        identifier = int(table.item(row, 0).data(qt.Qt.UserRole))
        value = by_id[identifier]
        ui["selected_id"] = identifier
        layer.setCurrentIndex(0)
        apply()
        point = value["review_point_RAS_mm"]
        if point:
            if backgrounds[modality.currentIndex] == "FLAIR":
                matrix = np.asarray(wmh["region_mapping"]["source_RAS_to_target_RAS"])
                point = (matrix @ np.r_[point, 1])[:3].tolist()
            state["helper"].jump_slices(point)
        selected.text = (
            pretty(value["name"])
            + " | "
            + format(value["volume_ml"], ".4f")
            + " mL"
            + ("" if point else " | Not present in this prediction")
        )

    def select_cluster(row, column=0):
        value = clusters[row]
        native = backgrounds[modality.currentIndex] == "FLAIR"
        lesion.checked = True
        apply()
        state["helper"].jump_slices(
            value["review_point_FLAIR_RAS_mm" if native else "review_point_T1_RAS_mm"]
        )
        selected.text = (
            "Cluster "
            + str(value["cluster_id"])
            + " | "
            + format(value["volume_ml"], ".4f")
            + " mL on original FLAIR"
        )

    def select_bilateral(row, column=0):
        left_id = int(bilateral.item(row, 0).data(qt.Qt.UserRole))
        pair = next(p for p in pairs if p["left_id"] == left_id)
        identifier = pair["right_id"] if column == 2 else left_id
        for i in range(table.rowCount):
            if int(table.item(i, 0).data(qt.Qt.UserRole)) == identifier:
                search.clear()
                table.selectRow(i)
                select_region(i, 0)
                break

    def filter_regions(value):
        for i in range(table.rowCount):
            table.setRowHidden(
                i, str(value).casefold() not in table.item(i, 0).text().casefold()
            )

    def all_regions():
        ui["selected_id"] = None
        layer.setCurrentIndex(0)
        apply()

    def show_issue():
        modality.setCurrentIndex(0)
        layer.setCurrentIndex(3)
        apply()
        if quality.get("review_point_RAS_mm"):
            state["helper"].jump_slices(quality["review_point_RAS_mm"])

    for combo in [modality, layer]:
        combo.connect("currentIndexChanged(int)", apply)
    for check in [isolate, fill, lesion, whole_head]:
        check.connect("toggled(bool)", apply)
    table.connect("cellClicked(int,int)", select_region)
    cluster_table.connect("cellClicked(int,int)", select_cluster)
    bilateral.connect("cellClicked(int,int)", select_bilateral)
    search.connect("textChanged(QString)", filter_regions)
    show_all.connect("clicked()", all_regions)
    review_issue.connect("clicked()", show_issue)
    ui.update(
        apply=apply,
        select_region=select_region,
        select_cluster=select_cluster,
        select_bilateral=select_bilateral,
        show_all=all_regions,
        filter_regions=filter_regions,
    )
    parent.addDockWidget(qt.Qt.RightDockWidgetArea, dock)
    dock.show()
    apply()
    state["region_controls"] = ui
    return ui


def verify_arrays(state):
    root = state["root"]
    expected = json.loads((root / "native_expectations.json").read_text())
    geometry = module(root / "scene_geometry.py", "_au_region_geometry")
    actual = {}
    for key, a in state["arrays"].items():
        if key in state["volumes"]:
            a = slicer.util.arrayFromVolume(state["volumes"][key])
        reference = (
            state["segments"][key].GetAttribute("AU.ReferenceRole")
            if key in state["segments"]
            else key
        )
        node = state["volumes"][reference]
        source = expected[key]
        reader = state["helper"].matrix(node)
        _, audit = geometry.choose_scene_affine(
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
        if state["base"].array_hash(values) != source["hash"]:
            raise RuntimeError("Native region review array mismatch: " + key)
        actual[key] = dict(
            hash=source["hash"],
            maximum_corner_displacement_mm=audit["maximum_reader_form_corner_error_mm"],
        )
    for key, node in state["segments"].items():
        reference = state["volumes"][node.GetAttribute("AU.ReferenceRole")]
        if not np.array_equal(
            state["base"].reconstructed(node, reference), state["arrays"][key]
        ):
            raise RuntimeError("Imported region labels changed: " + key)
        if (
            float(node.GetSegmentation().GetConversionParameter("Smoothing factor"))
            != 0
        ):
            raise RuntimeError("Unexpected surface smoothing")
    for role, (columns, values) in native_tables(state, False).items():
        node = state["tables"][role]
        if node.GetNumberOfRows() != len(values) or node.GetNumberOfColumns() != len(
            columns
        ):
            raise RuntimeError("Native region measurement table dimensions changed")
        for i, row in enumerate(values):
            for j, value in enumerate(row):
                if node.GetCellText(i, j) != value:
                    raise RuntimeError("Native region measurement table values changed")
    return actual


def verify_native(state):
    actual = verify_arrays(state)
    attached = loaded_review(state["root"], arrays=False)
    if attached is None or any(
        attached["segments"][key] != node for key, node in state["segments"].items()
    ):
        raise RuntimeError("Matching scene reuse changed participant identity")
    if sum(a.nbytes for a in state["arrays"].values()) < 100_000_000:
        before = slicer.mrmlScene.GetNumberOfNodes()
        verify_arrays(loaded_review(state["root"]))
        if slicer.mrmlScene.GetNumberOfNodes() != before:
            raise RuntimeError("Scene attachment loaded duplicate nodes")
        data = slicer.util.arrayFromVolume(state["volumes"]["T1"])
        saved = data.flat[0].copy()
        try:
            data.flat[0] = saved + 1
            try:
                verify_arrays(state)
            except RuntimeError:
                pass
            else:
                raise AssertionError(
                    "An edited MRI was accepted with stale region measurements"
                )
        finally:
            data.flat[0] = saved
        node = state["segments"]["Uniform"]
        identifier = node.GetSegmentation().GetNthSegmentID(0)
        original = slicer.util.arrayFromSegmentBinaryLabelmap(
            node, identifier, state["volumes"]["T1"]
        ).copy()
        changed = original.copy()
        changed.flat[0] = 1 - int(changed.flat[0])
        try:
            slicer.util.updateSegmentBinaryLabelmapFromArray(
                changed, node, identifier, state["volumes"]["T1"]
            )
            try:
                verify_arrays(state)
            except RuntimeError:
                pass
            else:
                raise AssertionError(
                    "An edited mask was accepted with stale region measurements"
                )
        finally:
            slicer.util.updateSegmentBinaryLabelmapFromArray(
                original, node, identifier, state["volumes"]["T1"]
            )
        verify_arrays(state)
    window = qt.QMainWindow()
    ui = controls(state, window)
    for i in range(ui["table"].rowCount):
        ui["select_region"](i, 0)
    for i in range(ui["bilateral"].rowCount):
        for column in [1, 2]:
            ui["select_bilateral"](i, column)
    for i in range(ui["clusters"].rowCount):
        ui["select_cluster"](i, 0)
    for i in range(ui["modality"].count):
        ui["modality"].setCurrentIndex(i)
        for j in range(ui["layer"].count):
            ui["layer"].setCurrentIndex(j)
            ui["apply"]()
    for check in [ui["isolate"], ui["fill"], ui["lesion"], ui["whole_head"]]:
        check.checked = False
        ui["apply"]()
        check.checked = True
        ui["apply"]()
    if state["report"]["FLAIR_available"]:
        ui["layer"].setCurrentIndex(0)
        ui["modality"].setCurrentIndex(ui["modality"].count - 1)
        ui["apply"]()
        if state["segments"]["Uniform"].GetDisplayNode().GetVisibility():
            raise RuntimeError("T1 head outline shown over unregistered native FLAIR")
        if (
            not state["segments"]["regions_native_FLAIR"]
            .GetDisplayNode()
            .GetVisibility()
        ):
            raise RuntimeError("Native FLAIR region layer not selected")
    ui["whole_head"].checked = False
    ui["filter_regions"]("hippocampus")
    ui["filter_regions"]("")
    ui["modality"].setCurrentIndex(0)
    ui["show_all"]()
    for key, node in state["segments"].items():
        if not np.array_equal(
            state["base"].reconstructed(
                node, state["volumes"][node.GetAttribute("AU.ReferenceRole")]
            ),
            state["arrays"][key],
        ):
            raise RuntimeError("Viewer controls changed region labels")
    window.close()
    return dict(
        Slicer_version=slicer.app.applicationVersion,
        all_native_arrays_verified=True,
        arrays=actual,
        all_region_rows_tested=True,
        all_lesion_cluster_rows_tested=True,
        all_bilateral_rows_linked_and_tested=True,
        modality_and_overlay_switching_tested=True,
        all_display_checkboxes_tested=True,
        native_FLAIR_uses_its_own_region_geometry=True,
        source_MRI_and_masks_preserved=True,
        native_region_bilateral_and_lesion_tables_verified=True,
        matching_loaded_participant_reused_without_duplicate_nodes=True,
        edited_MRI_and_mask_detection_tested=sum(
            a.nbytes for a in state["arrays"].values()
        )
        < 100_000_000,
        downstream_mask_smoothing=False,
        FEM_mesh_or_ROAST_run=False,
    )


def from_scene(root):
    base = module(root / "Open_in_Slicer.py", "_au_regions_reopen")
    report = base.checked(root)
    saved = json.loads((root / "regional_scene_verification.json").read_text())
    path = root / saved["scene"]
    if sha(path) != saved["scene_sha256"]:
        raise ValueError("Saved region scene changed")
    if not slicer.util.loadScene(str(path)):
        raise RuntimeError("Region scene reopen failed")
    state = loaded_review(root)
    if state is None:
        raise RuntimeError("Saved scene is missing its participant identity")
    return state


def main():
    root = Path(
        os.environ.get("UNIFORM_REGIONAL_REVIEW", str(Path(__file__).resolve().parent))
    ).resolve()
    batch = os.environ.get("UNIFORM_REGIONAL_BATCH") == "1"
    reopen = os.environ.get("UNIFORM_REGIONAL_REOPEN") == "1"
    if not batch:
        for cached in getattr(slicer, "autoUniformRegionalReviews", []):
            try:
                if (
                    cached["root"] != root
                    or cached["volumes"]["T1"].GetScene() != slicer.mrmlScene
                ):
                    continue
                if cached["volumes"]["T1"].GetAttribute(
                    "AU.RegionalReviewSHA256"
                ) != sha(root / "review.json"):
                    continue
                cached["base"].checked(root)
                verify_arrays(cached)
                cached["region_controls"]["apply"]()
                try:
                    cached["region_controls"]["dock"].show()
                except RuntimeError:
                    controls(cached)
                return
            except ReferenceError:
                continue
        state = loaded_review(root)
        if state is not None:
            verify_arrays(state)
        else:
            state = load_review(root)
    else:
        state = from_scene(root) if reopen else load_review(root)
    if batch:
        record = verify_native(state)
        if reopen:
            record["saved_scene_roundtrip_verified"] = True
            (root / "regional_scene_reopen_verification.json").write_text(
                json.dumps(record, indent=2) + "\n"
            )
        else:
            name = (
                state["base"]
                .scene_filename(state["report"]["case_name"])
                .replace("_Tissues_FLAIR_LST_0150", "_Regions_0160")
            )
            path = root / name
            if path.exists():
                raise FileExistsError(path)
            if not slicer.util.saveScene(str(path)):
                raise RuntimeError("Region scene save failed")
            record.update(scene=name, scene_sha256=sha(path))
            (root / "regional_scene_verification.json").write_text(
                json.dumps(record, indent=2) + "\n"
            )
        print("REGIONAL_REVIEW_VERIFIED", json.dumps(record), flush=True)
        slicer.app.exit(0)
    else:
        controls(state)
        if not hasattr(slicer, "autoUniformRegionalReviews"):
            slicer.autoUniformRegionalReviews = []
        slicer.autoUniformRegionalReviews.append(state)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        if os.environ.get("UNIFORM_REGIONAL_BATCH") == "1":
            slicer.app.exit(1)
        else:
            raise
