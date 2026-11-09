"""Load verified native data without executing Python from participant folders."""

from pathlib import Path
import hashlib, re, uuid
import numpy as np
import slicer, vtk
from . import workflow as w
from .geometry import choose_scene_affine
from .scene_lifecycle import OWNER_ATTRIBUTE, release_nodes
from . import diagnostics as d


def matrix(node):
    value = vtk.vtkMatrix4x4()
    node.GetIJKToRASMatrix(value)
    return np.array([[value.GetElement(i, j) for j in range(4)] for i in range(4)])


def source_values(values, mapping):
    transform = np.asarray(mapping)
    axes = [int(np.flatnonzero(abs(transform[i, :3]) > 0.5)[0]) for i in range(3)]
    out = np.transpose(np.transpose(values, (2, 1, 0)), axes)
    for i, j in enumerate(axes):
        if transform[i, j] < 0:
            out = np.flip(out, axis=i)
    return out


def array_hash(values):
    return hashlib.sha256(
        np.ascontiguousarray(values, dtype="<f8").tobytes()
    ).hexdigest()


class NativeViewer:
    def __init__(self, root, descriptor, *, cache_directory=None, on_dirty=None):
        self.root = Path(root).resolve()
        self.descriptor = descriptor
        self.volumes = {}
        self.segmentations = {}
        self.nodes = []
        self.maps = {}
        self.ids = {}
        self.observers = []
        self.cache_directory = cache_directory
        self.dirty = False
        self.updating = False
        self.on_dirty = on_dirty
        self.surface = None
        self.surface_key = None
        self.verified_segmentations = {}
        self.reference_geometry = None
        self.owner = uuid.uuid4().hex
        self._owned = {}
        self._closing = False
        self._closed = False

    def _remember(self, node):
        identifier = node.GetID()
        if not identifier:
            raise RuntimeError("Viewer node is not in the scene")
        previous = node.GetAttribute(OWNER_ATTRIBUTE)
        if previous and previous != self.owner:
            raise ValueError("Viewer cannot take ownership of another result node")
        node.SetAttribute(OWNER_ATTRIBUTE, self.owner)
        self._owned[identifier] = node
        if identifier not in self.nodes:
            self.nodes.append(identifier)

    def _own(self, node):
        if node is None:
            raise RuntimeError("Slicer did not load a required data node")
        node.SetAttribute("AUDesktop.Manifest", self.descriptor["manifest_sha256"])
        self._remember(node)
        for method in ["GetDisplayNode", "GetStorageNode"]:
            extra = getattr(node, method, lambda: None)()
            if extra is not None:
                self._remember(extra)
        return node

    def _align(self, node, info):
        values = slicer.util.arrayFromVolume(node)
        target, audit = choose_scene_affine(
            info["affine_RAS"],
            info["source_forms"] or {"source": info["affine_RAS"]},
            info["shape"],
            matrix(node),
            tuple(values.shape[::-1]),
        )
        selected = vtk.vtkMatrix4x4()
        for i in range(4):
            for j in range(4):
                selected.SetElement(i, j, float(target[i, j]))
        node.SetIJKToRASMatrix(selected)
        if (
            array_hash(source_values(values, audit["scene_IJK_to_source_IJK"]))
            != info["data_sha256"]
        ):
            raise ValueError(
                "Loaded MRI or label values differ from the verified native data"
            )
        return audit["scene_IJK_to_source_IJK"]

    def _colors(self, key, rows):
        node = self._own(
            slicer.mrmlScene.AddNewNodeByClass(
                "vtkMRMLColorTableNode", "AutoUniform_" + key + "_colors"
            )
        )
        node.SetTypeToUser()
        node.SetNumberOfColors(max(r["id"] for r in rows) + 1)
        node.SetColor(0, "Unclassified", 0, 0, 0, 0)
        for row in rows:
            node.SetColor(row["id"], row["name"], *row.get("rgba", [0.6, 0.7, 0.9, 1]))
        return node

    def _segmentation(self, asset, path):
        key = asset["key"]
        reference = self.volumes["T1"]
        if asset["kind"] == "segmentation":
            node = self._own(slicer.util.loadSegmentation(str(path)))
            mapping = {}
            for index in range(node.GetSegmentation().GetNumberOfSegments()):
                sid = node.GetSegmentation().GetNthSegmentID(index)
                match = re.fullmatch(r"Tissue_(\d+)", sid)
                if not match:
                    raise ValueError(
                        "Native segmentation lost its declared sparse source ID"
                    )
                mapping[sid] = int(match.group(1))
        else:
            source = self._own(slicer.util.loadLabelVolume(str(path)))
            self._align(source, asset["image"])
            colors = self._colors(key, asset["labels"])
            source.GetDisplayNode().SetAndObserveColorNodeID(colors.GetID())
            node = slicer.mrmlScene.AddNewNodeByClass(
                "vtkMRMLSegmentationNode", "AutoUniform_" + key
            )
            node.CreateDefaultDisplayNodes()
            self._own(node)
            node.SetReferenceImageGeometryParameterFromVolumeNode(reference)
            if not slicer.modules.segmentations.logic().ImportLabelmapToSegmentationNode(
                source, node
            ):
                raise RuntimeError("Native labelmap could not be imported")
            mapping = {}
            for row in asset["labels"]:
                sid = node.GetSegmentation().GetSegmentIdBySegmentName(row["name"])
                if sid:
                    mapping[sid] = row["id"]
            source.GetDisplayNode().SetVisibility(False)
        node.SetName(self.descriptor["case_name"] + "_" + key)
        node.SetAttribute("AUDesktop.Role", key)
        node.GetSegmentation().SetConversionParameter("Smoothing factor", "0.0")
        node.GetSegmentation().SetConversionParameter("Joint smoothing", "0.0")
        node.GetSegmentation().SetConversionParameter("Decimation factor", "0.0")
        node.CreateDefaultDisplayNodes()
        self._own(node)
        display = node.GetDisplayNode()
        display.SetVisibility(False)
        display.SetVisibility3D(False)
        display.SetOpacity2DFill(
            0
            if key == "Uniform"
            else 0.2
            if key in ["tissues", "previous", "original"]
            else 0.45
        )
        display.SetOpacity2DOutline(0.9)
        self.segmentations[key] = node
        self.ids[key] = mapping
        self._check_segmentation(key, asset["image"])
        return node

    def reconstructed(self, key):
        node = self.segmentations[key]
        reference = self.volumes["T1"]
        out = np.zeros(slicer.util.arrayFromVolume(reference).shape, dtype=np.uint16)
        for sid, value in self.ids[key].items():
            mask = slicer.util.arrayFromSegmentBinaryLabelmap(
                node, sid, reference
            ).astype(bool)
            if np.any(out[mask]):
                raise ValueError("Unexpected overlapping categorical tissue labels")
            out[mask] = value
        return source_values(out, self.maps["T1"])

    def _segmentation_token(self, key):
        node = self.segmentations[key]
        reference = self.volumes["T1"]
        if node.GetParentTransformNode() or reference.GetParentTransformNode():
            raise ValueError(
                "Reload the saved result before displaying transformed native labels"
            )
        geometry = tuple(matrix(reference).ravel())
        if self.reference_geometry is not None and geometry != self.reference_geometry:
            raise ValueError("Reload the saved result after changing the MRI geometry")
        segmentation = node.GetSegmentation()
        segments = []
        for sid in self.ids[key]:
            segment = segmentation.GetSegment(sid)
            if segment is None:
                raise ValueError("A verified tissue segment was removed")
            binary = segment.GetRepresentation("Binary labelmap")
            if binary is None:
                raise ValueError("A verified binary tissue representation is missing")
            segments.append((sid, segment.GetMTime(), binary.GetMTime()))
        return (
            node.GetMTime(),
            segmentation.GetMTime(),
            reference.GetImageData().GetMTime(),
            geometry,
            tuple(segments),
        )

    def _check_segmentation(self, key, info):
        token = self._segmentation_token(key)
        proof = (token, info["data_sha256"])
        if self.verified_segmentations.get(key) == proof:
            return
        if array_hash(self.reconstructed(key)) != info["data_sha256"]:
            raise ValueError(
                "Loaded segmentation differs from its exact native categorical values: "
                + key
            )
        self.verified_segmentations[key] = (
            self._segmentation_token(key),
            info["data_sha256"],
        )

    def load(self):
        if self._closed or self.nodes:
            raise RuntimeError("Create a new viewer to load another result")
        with slicer.util.RenderBlocker():
            return self._load()

    def _load(self):
        w.validate_descriptor(
            self.root,
            self.descriptor,
            check_hashes=True,
            cache_directory=self.cache_directory,
        )
        manifest = w.relative_path(
            self.root, self.descriptor["manifest_path"], must_exist=True
        )
        if w.digest(manifest) != self.descriptor["manifest_sha256"]:
            raise ValueError("The verified result manifest changed before display")
        try:
            for asset in self.descriptor["assets"]:
                if asset["kind"] not in ["volume", "segmentation", "labelmap"]:
                    continue
                path = w.relative_path(self.root, asset["path"], must_exist=True)
                key = asset["key"]
                if asset.get("viewer_path"):
                    path = w.relative_path(
                        self.cache_directory, asset["viewer_path"], must_exist=True
                    )
                if asset["kind"] == "volume" or key == "regions":
                    node = self._own(
                        (
                            slicer.util.loadLabelVolume
                            if key == "regions"
                            else slicer.util.loadVolume
                        )(str(path))
                    )
                    node.SetName(self.descriptor["case_name"] + "_" + key)
                    node.SetAttribute("AUDesktop.Role", key)
                    self.maps[key] = self._align(node, asset["image"])
                    self.volumes[key] = node
                    if key == "T1":
                        self.reference_geometry = tuple(matrix(node).ravel())
                    if key == "regions":
                        node.GetDisplayNode().SetAndObserveColorNodeID(
                            self._colors(key, asset["labels"]).GetID()
                        )
                    else:
                        data = slicer.util.arrayFromVolume(node)
                        positive = data[data > 0]
                        if len(positive):
                            low, high = np.percentile(positive, [1, 99])
                            node.GetDisplayNode().AutoWindowLevelOff()
                            node.GetDisplayNode().SetWindowLevel(
                                max(float(high - low), 1), float((low + high) / 2)
                            )
                else:
                    self._segmentation(asset, path)
            for node in slicer.util.getNodesByClass("vtkMRMLSegmentationNode"):
                if (
                    node.GetAttribute("AUDesktop.Role")
                    and node.GetID() not in self.nodes
                ):
                    node.GetDisplayNode().SetVisibility(False)
            manager = slicer.app.layoutManager()
            if manager:
                manager.setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutFourUpView)
            slicer.util.setSliceViewerLayers(
                background=self.volumes["T1"], foreground=None, label=None
            )
            if manager:
                slicer.util.resetSliceViews()
                slicer.util.resetThreeDViews()
            for key in ["tissues", "previous", "original"]:
                if key in self.segmentations:
                    segmentation = self.segmentations[key].GetSegmentation()
                    tag = segmentation.AddObserver(
                        vtk.vtkCommand.ModifiedEvent, self._modified
                    )
                    self.observers.append((segmentation, tag))
            self.display("T1", "tissues", None, {"WMH": True})
            return self
        except BaseException:
            self.close()
            raise

    def _modified(self, *unused):
        if not self.updating:
            self.dirty = True
            self.verified_segmentations.clear()
            if self.surface:
                self.surface.GetDisplayNode().SetVisibility(False)
                self.surface_key = None
            if self.on_dirty:
                self.on_dirty()

    def display(
        self,
        modality,
        version,
        tissue_id,
        checks,
        *,
        opacity=0.2,
        surface_opacity=1.0,
        smooth_surface=False,
    ):
        if self._closed or self._closing:
            raise RuntimeError("The result viewer is closed")
        if modality not in self.volumes or version not in self.segmentations:
            raise ValueError("Selected MRI or label version is unavailable")
        if not 0 <= opacity <= 1 or not 0 <= surface_opacity <= 1:
            raise ValueError("Opacity must be in 0..1")
        self.updating = True
        try:
            show_regions = bool(checks.get("regions") and "regions" in self.volumes)
            slicer.util.setSliceViewerLayers(
                background=self.volumes[modality],
                foreground=None,
                label=self.volumes.get("regions") if show_regions else None,
                labelOpacity=0.25,
            )
            for key, node in self.segmentations.items():
                visible = (
                    key == version and not show_regions
                    if key in ["tissues", "previous", "original"]
                    else bool(checks.get(key, False))
                )
                display = node.GetDisplayNode()
                display.SetVisibility(visible)
                display.SetVisibility3D(False)
                if key in ["tissues", "previous", "original"]:
                    display.SetOpacity2DFill(float(opacity))
                    for sid, value in self.ids[key].items():
                        display.SetSegmentVisibility(
                            sid, tissue_id is None or value == tissue_id
                        )
            self._surface(
                version,
                tissue_id,
                bool(checks.get("surface")) and not show_regions,
                smooth=bool(smooth_surface),
            )
            if self.surface:
                self.surface.GetDisplayNode().SetOpacity(float(surface_opacity))
        finally:
            self.updating = False

    def _surface(self, version, tissue_id, visible, *, smooth=False):
        key = (version, tissue_id, smooth)
        if not visible:
            if self.surface:
                self.surface.GetDisplayNode().SetVisibility(False)
            return
        try:
            if self.dirty:
                raise ValueError(
                    "Reload the saved result before creating a verified 3D view of edited labels"
                )
            asset = next(a for a in self.descriptor["assets"] if a["key"] == version)
            self._check_segmentation(version, asset["image"])
        except ValueError:
            if self.surface:
                self.surface.GetDisplayNode().SetVisibility(False)
                self.surface_key = None
            raise
        regenerated = self.surface_key != key
        if regenerated:
            if self.surface:
                identifiers = [self.surface.GetID()]
                for getter in ["GetDisplayNode", "GetStorageNode"]:
                    extra = getattr(self.surface, getter)()
                    if extra is not None:
                        identifiers.append(extra.GetID())
                release_nodes(self.owner, self._owned, identifiers)
                self.nodes = [
                    identifier
                    for identifier in self.nodes
                    if identifier not in identifiers
                ]
                self.surface = None
                self.surface_key = None
            node = slicer.mrmlScene.AddNewNodeByClass(
                "vtkMRMLSegmentationNode", "AutoUniform_selected_surface"
            )
            node.CreateDefaultDisplayNodes()
            self._own(node)
            node.SetReferenceImageGeometryParameterFromVolumeNode(self.volumes["T1"])
            node.GetSegmentation().SetConversionParameter(
                "Smoothing factor", "0.5" if smooth else "0.0"
            )
            node.GetSegmentation().SetConversionParameter("Joint smoothing", "0.0")
            node.GetSegmentation().SetConversionParameter(
                "Decimation factor", "0.5" if smooth else "0.0"
            )
            source = self.segmentations[version].GetSegmentation()
            for sid, value in self.ids[version].items():
                if tissue_id is None or tissue_id == value:
                    if not node.GetSegmentation().CopySegmentFromSegmentation(
                        source, sid
                    ):
                        raise RuntimeError(
                            "Could not create the selected display surface"
                        )
            node.CreateClosedSurfaceRepresentation()
            self.surface = node
            self.surface_key = key
            asset = next(a for a in self.descriptor["assets"] if a["key"] == version)
            self._check_segmentation(version, asset["image"])
        self.surface.GetDisplayNode().SetVisibility(True)
        self.surface.GetDisplayNode().SetVisibility2D(False)
        self.surface.GetDisplayNode().SetVisibility3D(True)
        if regenerated and slicer.app.layoutManager():
            slicer.util.resetThreeDViews()

    def replace_research_overlay(self, asset, path):
        if self._closed or self._closing:
            raise RuntimeError("The result viewer is closed")
        if w.digest(path) != asset.get("sha256"):
            raise ValueError("Research overlay changed before loading")
        slicer.app.pauseRender()
        slicer.mrmlScene.StartState(slicer.mrmlScene.BatchProcessState)
        try:
            old = self.segmentations.pop("research", None)
            self.ids.pop("research", None)
            if old:
                identifiers = [old.GetID()]
                for getter in ["GetDisplayNode", "GetStorageNode"]:
                    extra = getattr(old, getter)()
                    if extra is not None:
                        identifiers.append(extra.GetID())
                release_nodes(self.owner, self._owned, identifiers)
                self.nodes = [v for v in self.nodes if v not in identifiers]
            return self._segmentation(asset, path)
        finally:
            slicer.mrmlScene.EndState(slicer.mrmlScene.BatchProcessState)
            slicer.app.resumeRender()

    def jump(self, point):
        for node in slicer.util.getNodesByClass("vtkMRMLSliceNode"):
            node.JumpSliceByCentering(*map(float, point))

    def close(self):
        if self._closed or self._closing:
            return
        self._closing = True
        self.updating = True
        try:
            d.record("Viewer cleanup started", "Owned nodes: " + str(len(self.nodes)))
            for node, tag in self.observers:
                node.RemoveObserver(tag)
            self.observers = []
            release_nodes(self.owner, self._owned, self.nodes)
            self.nodes = []
            self._owned.clear()
            self.volumes.clear()
            self.segmentations.clear()
            self.maps.clear()
            self.ids.clear()
            self.surface = None
            self.surface_key = None
            self.verified_segmentations.clear()
            self.reference_geometry = None
            self.on_dirty = None
            self._closed = True
            d.record("Viewer cleanup completed")
        finally:
            self._closing = False
