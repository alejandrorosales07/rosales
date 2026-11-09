"""Release private MRML data with rendering paused and parent nodes removed first."""

from contextlib import contextmanager
import slicer
from . import diagnostics as d

OWNER_ATTRIBUTE = "AUDesktop.ViewerOwner"


@contextmanager
def scene_update():
    # Slicer counts nested render pauses. Always balance both scopes on errors.
    with slicer.util.RenderBlocker():
        scene = slicer.mrmlScene
        scene.StartState(scene.BatchProcessState)
        try:
            yield
        finally:
            scene.EndState(scene.BatchProcessState)


def detach_layers(identifiers):
    """Detach this viewer only; preserve layers belonging to other scene users."""
    for node in slicer.util.getNodesByClass("vtkMRMLSliceCompositeNode"):
        for role in ["BackgroundVolume", "ForegroundVolume", "LabelVolume"]:
            if getattr(node, "Get" + role + "ID")() in identifiers:
                getattr(node, "Set" + role + "ID")(None)
    for node in slicer.util.getNodesByClass("vtkMRMLSelectionNode"):
        for role in ["ActiveVolume", "SecondaryVolume", "ActiveLabelVolume"]:
            if getattr(node, "Get" + role + "ID")() in identifiers:
                getattr(node, "Set" + role + "ID")(None)


def removal_order(node):
    # Display managers observe displayable parents. Removing the parent's
    # display/storage first can leave native pipelines pointing into teardown.
    if node.IsA("vtkMRMLDisplayNode"):
        return 1
    if node.IsA("vtkMRMLStorageNode"):
        return 2
    if node.IsA("vtkMRMLColorNode"):
        return 3
    return 0


def referenced_elsewhere(node):
    for other in slicer.util.getNodesByClass("vtkMRMLNode"):
        if other == node:
            continue
        referenced = slicer.mrmlScene.GetReferencedNodes(other, False)
        if referenced and any(
            referenced.GetItemAsObject(i) == node
            for i in range(referenced.GetNumberOfItems())
        ):
            return True
    return False


def release_nodes(owner, owned, identifiers):
    """Remove live, still-owned nodes; skip stale IDs and shared auxiliaries."""
    scene = slicer.mrmlScene
    nodes = []
    for identifier in dict.fromkeys(identifiers):
        expected = owned.get(identifier)
        node = scene.GetNodeByID(identifier)
        if (
            node is not None
            and node == expected
            and node.GetAttribute(OWNER_ATTRIBUTE) == owner
        ):
            nodes.append(node)
    with scene_update():
        detach_layers({node.GetID() for node in nodes})
        for node in sorted(nodes, key=removal_order):
            identifier = node.GetID()
            if removal_order(node) and referenced_elsewhere(node):
                # A user may have shared a display or color table since load.
                node.SetAttribute(OWNER_ATTRIBUTE, None)
                d.record(
                    "Viewer retained shared auxiliary",
                    node.GetClassName() + " " + identifier,
                )
            else:
                d.record("Viewer removing node", node.GetClassName() + " " + identifier)
                scene.RemoveNode(node)
            owned.pop(identifier, None)
