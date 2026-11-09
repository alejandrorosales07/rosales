"""Reopen a real result and compare native arrays to independently read NIfTI hashes."""

from pathlib import Path
import hashlib, importlib.util, itertools, json, os, traceback
import numpy as np
import qt, slicer, vtk

ROOT = Path(os.environ["UNIFORM_TISSUE_CASE"])
EXPECT = Path(os.environ["UNIFORM_NATIVE_EXPECTATIONS"])


def matrix(node):
    m = vtk.vtkMatrix4x4()
    node.GetIJKToRASMatrix(m)
    return np.array([[m.GetElement(i, j) for j in range(4)] for i in range(4)])


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest(array):
    return hashlib.sha256(
        np.ascontiguousarray(array, dtype=np.float64).tobytes()
    ).hexdigest()


def main():
    case = json.loads((ROOT / "case.json").read_text())
    expect = json.loads(EXPECT.read_text())
    assert slicer.util.loadScene(str(ROOT / case["artifacts"]["Slicer_scene"]))
    prefix = case["case_name"]
    volume = slicer.util.getNode(prefix + "_T1_original")
    tissue = slicer.util.getNode(prefix + "_Predicted_Tissues")
    uniform = slicer.util.getNode(prefix + "_Generated_Uniform")
    issues = slicer.util.getNode(prefix + "_Review_findings")
    spec = importlib.util.spec_from_file_location(
        "_geometry_audit", ROOT / "scene_geometry.py"
    )
    geometry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(geometry)
    scene_shape = tuple(slicer.util.arrayFromVolume(volume).shape[::-1])
    target, audit = geometry.choose_scene_affine(
        expect["affine"], expect["forms"], expect["shape"], matrix(volume), scene_shape
    )
    transform = np.asarray(audit["scene_IJK_to_source_IJK"])
    axes = [int(np.flatnonzero(abs(transform[i, :3]) > 0.5)[0]) for i in range(3)]

    def to_file(scene_kji):
        a = np.transpose(np.transpose(scene_kji, (2, 1, 0)), axes)
        for i, j in enumerate(axes):
            if transform[i, j] < 0:
                a = np.flip(a, axis=i)
        return a

    hashes = {}

    def check(key, values):
        a = to_file(values)
        assert list(a.shape) == expect["shape"], key
        h = digest(a)
        assert h == expect["arrays"][key], key + " array differs"
        hashes[key] = h

    check("MRI", slicer.util.arrayFromVolume(volume))
    labels = np.zeros(tuple(reversed(scene_shape)), np.uint16)
    for row in case["schema"]["labels"]:
        sid = tissue.GetSegmentation().GetSegmentIdBySegmentName(row["name"])
        if not sid:
            continue
        a = slicer.util.arrayFromSegmentBinaryLabelmap(tissue, sid, volume).astype(bool)
        assert not np.any(labels[a]), "Tissue overlap introduced"
        labels[a] = row["id"]
    check("tissue_labels", labels)
    sid = uniform.GetSegmentation().GetNthSegmentID(0)
    check("Uniform", slicer.util.arrayFromSegmentBinaryLabelmap(uniform, sid, volume))
    for key in ["model_confidence", "model_entropy"]:
        node = slicer.util.getNode(prefix + "_" + key)
        check(key, slicer.util.arrayFromVolume(node))
        assert float(abs(matrix(node) - matrix(volume)).max()) < 1e-7
    for key, name in [
        ("low_confidence", "Low_model_confidence"),
        ("labelled_outside_uniform", "Labelled_tissue_outside_Uniform"),
        ("unlabelled_inside_uniform", "Uniform_without_tissue_label"),
    ]:
        sid = issues.GetSegmentation().GetSegmentIdBySegmentName(name)
        assert sid
        check(key, slicer.util.arrayFromSegmentBinaryLabelmap(issues, sid, volume))
    corner = np.array(
        list(itertools.product(*[(0, n - 1) for n in scene_shape])), float
    )
    a = np.c_[corner, np.ones(8)]
    error = float(
        np.linalg.norm(
            (a @ matrix(volume).T)[:, :3] - (a @ target.T)[:, :3], axis=1
        ).max()
    )
    assert error < 0.01, error
    spec = importlib.util.spec_from_file_location(
        "_real_review", ROOT / "Open_in_Slicer.py"
    )
    viewer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(viewer)
    window = qt.QMainWindow()
    viewer.add_controls(tissue, uniform, issues, case, testing_parent=window)
    c = slicer.uniformTissueWorkbenches[-1]
    assert c["table"].rowCount == len(case["schema"]["labels"])
    groups = list(case["schema"]["groups"])
    c["preset"].setCurrentIndex(groups.index("Skull") + 1)
    for row in case["schema"]["labels"]:
        sid = tissue.GetSegmentation().GetSegmentIdBySegmentName(row["name"])
        if sid:
            assert bool(tissue.GetDisplayNode().GetSegmentVisibility(sid)) == (
                row["id"] in case["schema"]["groups"]["Skull"]
            )
    c["isolate"](0, 0)
    editor = slicer.mrmlScene.GetSingletonNode(
        "SegmentEditor", "vtkMRMLSegmentEditorNode"
    )
    assert (
        editor.GetSelectedSegmentID()
        == tissue.GetSegmentation().GetSegmentIdBySegmentName(
            case["tissue_coverage"][0]["name"]
        )
    )
    c["outline"].setChecked(False)
    assert not uniform.GetDisplayNode().GetVisibility()
    c["outline"].setChecked(True)
    c["difference"].setChecked(True)
    assert issues.GetSegmentation().ContainsRepresentation("Closed surface")
    if case["review_findings"]:
        c["next_button"].click()
        point = case["review_findings"][0]["center_RAS_mm"]
        for node in slicer.util.getNodesByClass("vtkMRMLSliceNode"):
            np.testing.assert_allclose(
                [node.GetSliceToRAS().GetElement(k, 3) for k in range(3)],
                point,
                atol=1e-5,
                rtol=0,
            )
    assert (
        float(tissue.GetSegmentation().GetConversionParameter("Smoothing factor"))
        == 0.0
    )
    window.close()
    record = dict(
        Slicer_version=slicer.app.applicationVersion,
        case_name=prefix,
        arrays_match_independent_NIfTI_read=True,
        array_hashes=hashes,
        source_shape=expect["shape"],
        scene_IJK_to_file_IJK=transform.tolist(),
        maximum_native_corner_difference_mm=error,
        Qt_controls_tested=True,
        all_schema_ids_preserved=True,
        surface_smoothing_factor=0.0,
        platform="Linux Qt offscreen; Windows GUI untested",
        viewer_source_sha256=sha(ROOT / "Open_in_Slicer.py"),
    )
    p = ROOT / "native_software_verification.json"
    p.write_text(json.dumps(record, indent=2) + "\n")
    case["sha256"][p.name] = sha(p)
    staged = ROOT / "case.json.stage"
    staged.write_text(json.dumps(case, indent=2) + "\n")
    os.replace(staged, ROOT / "case.json")
    print("NATIVE_SOFTWARE_VERIFIED", json.dumps(record), flush=True)


try:
    main()
    slicer.app.exit(0)
except Exception:
    traceback.print_exc()
    slicer.app.exit(1)
