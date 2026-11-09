import json, shutil
from pathlib import Path
import pytest
from anatomy_case_factory import make_case
from uniform_tissue_workbench import desktop_workflow as w
from uniform_tissue_workbench.desktop_api import inspect, job_status, check_runtime


def inputs(tmp_path):
    a = tmp_path / "MRI one.nii.gz"
    b = tmp_path / "T2 ü.nii"
    a.write_bytes(b"fixture")
    b.write_bytes(b"fixture")
    return dict(
        name="Participant ü",
        t1=str(a),
        t2=str(b),
        flair="",
        regions=True,
        threads=4,
        device="cpu",
    )


@pytest.mark.parametrize("value", ["", "\n", "a\rb", "a\0b", None, 1])
def test_worker_arguments_are_single_line(value):
    with pytest.raises(ValueError):
        w.argument(value)


@pytest.mark.parametrize(
    "name",
    ["../outside", "/outside", "C:/outside", "a\\b", "a/../b", "a//b", "./x", "a/."],
)
def test_project_paths_reject_escape_and_windows_drives(tmp_path, name):
    with pytest.raises(ValueError):
        w.relative_path(tmp_path, name)


def test_project_paths_reject_symlink_escape(tmp_path):
    root = tmp_path / "root"
    out = tmp_path / "out"
    root.mkdir()
    out.mkdir()
    try:
        (root / "link").symlink_to(out, target_is_directory=True)
    except OSError:
        pytest.skip("Symlinks unavailable")
    with pytest.raises(ValueError):
        w.relative_path(root, "link/file")


@pytest.mark.parametrize(
    "update",
    [
        dict(threads=True),
        dict(threads=0),
        dict(threads=17),
        dict(regions=1),
        dict(device="auto"),
        dict(flair=None),
    ],
)
def test_analysis_settings_reject_ambiguous_values(tmp_path, update):
    with pytest.raises(ValueError):
        w.validate_options({**inputs(tmp_path), **update})


def test_pipeline_request_includes_refinement_and_preserves_literal_arguments(tmp_path):
    options = inputs(tmp_path)
    options.update(
        t1="/data/A $(literal) `name`.nii.gz", flair="/data/FLAIR one.nii.gz"
    )
    args = w.pipeline_arguments(
        options,
        dict(cache="/models/cache", regions_python="/env/region python"),
        "/results/new run",
        resume=True,
    )
    assert args[args.index("--t1") + 1] == options["t1"]
    assert "--refine-anatomy" in args and "--resume" in args and "--flair" in args
    assert args[args.index("--regions-python") + 1] == "/env/region python"
    assert "--regions-python" not in w.pipeline_arguments(
        {**options, "regions": False}, dict(cache="/models"), "/results/raw"
    )
    assert w.job_arguments(args, "/jobs/private.json", "a" * 32)[-len(args) :] == args
    with pytest.raises(ValueError):
        w.job_arguments(args, "/jobs/private.json", "invalid")


def test_project_keeps_run_history_and_requires_explicit_interruption(tmp_path):
    store = w.ProjectStore(tmp_path / "project")
    store.create("Example")
    first = store.begin(inputs(tmp_path))
    with pytest.raises(ValueError):
        store.begin(inputs(tmp_path))
    with pytest.raises(ValueError):
        store.resume(first["id"])
    store.update(first["id"], "cancelled")
    resumed = store.resume(first["id"])
    assert (
        resumed["directory"] == first["directory"]
        and resumed["token"] != first["token"]
        and resumed["attempts"] == 2
    )
    store.update(first["id"], "failed")
    second = store.begin(inputs(tmp_path))
    assert second["directory"] != first["directory"] and len(store.read()["runs"]) == 2
    store.notes(first["id"], "Review left temporal boundary")
    assert store.read()["runs"][0]["notes"].startswith("Review")


def test_project_does_not_overwrite_existing_scans(tmp_path):
    p = tmp_path / "scans"
    p.mkdir()
    (p / "keep").write_text("original")
    with pytest.raises(ValueError):
        w.ProjectStore(p).create("Bad target")
    assert (p / "keep").read_text() == "original"


def test_verification_worker_remains_recoverable_after_desktop_exit(tmp_path):
    store = w.ProjectStore(tmp_path / "project")
    store.create("Example")
    run = store.begin(inputs(tmp_path))
    verify = store.update(run["id"], "verifying")
    assert verify["token"] != run["token"] and verify["control"] != run["control"]
    assert verify["worker_history"] == [
        dict(token=run["token"], control=run["control"])
    ]
    assert store.read()["runs"][0]["control"] == verify["control"]
    store.update(run["id"], "interrupted")
    again = store.resume(run["id"])
    assert (
        again["worker_history"][-1]["control"] == verify["control"]
        and again["token"] != verify["token"]
    )


def test_project_rejects_duplicate_and_escaping_run_records(tmp_path):
    store = w.ProjectStore(tmp_path / "project")
    store.create("Example")
    run = store.begin(inputs(tmp_path))
    record = store.read()
    record["runs"].append(dict(run))
    w.atomic_json(store.path, record)
    with pytest.raises(ValueError):
        store.read()
    record["runs"] = record["runs"][:1]
    record["runs"][0]["directory"] = "../outside"
    w.atomic_json(store.path, record)
    with pytest.raises(ValueError):
        store.read()


def desktop_record(root):
    (root / "data").mkdir(parents=True, exist_ok=True)
    for name in ["T1", "tissues"]:
        (root / "data" / (name + ".dat")).write_text(name)
    (root / "manifest.json").write_text("{}")
    return dict(
        format=w.PROTOCOL,
        status="verified",
        result_kind="anatomy",
        refinement_verified=True,
        manifest_path="manifest.json",
        manifest_sha256=w.digest(root / "manifest.json"),
        anatomical_accuracy_established=False,
        mask_smoothing=False,
        labels=[dict(id=k) for k in w.NAMED_IDS],
        assets=[
            dict(
                key=n,
                path="data/" + n + ".dat",
                kind="volume" if n == "T1" else "labelmap",
                sha256=w.digest(root / "data" / (n + ".dat")),
            )
            for n in ["T1", "tissues"]
        ],
    )


def test_completion_requires_exact_verified_descriptor_and_is_immutable(tmp_path):
    store = w.ProjectStore(tmp_path / "project")
    store.create("Example")
    run = store.begin(inputs(tmp_path))
    root = w.relative_path(store.root, run["directory"])
    root.mkdir(parents=True)
    descriptor = desktop_record(root)
    path = w.relative_path(store.root, run["descriptor"])
    w.atomic_json(path, descriptor)
    with pytest.raises(ValueError):
        store.update(run["id"], "complete", descriptor_sha256="0" * 64)
    store.update(run["id"], "verifying")
    store.update(run["id"], "complete", descriptor_sha256=w.digest(path))
    with pytest.raises(ValueError):
        store.update(run["id"], "running")
    with pytest.raises(ValueError):
        store.resume(run["id"])
    assert w.validate_descriptor(root, descriptor, check_hashes=True)
    (root / "data/T1.dat").write_text("changed")
    with pytest.raises(ValueError, match="changed"):
        w.validate_descriptor(root, descriptor, check_hashes=True)


@pytest.mark.parametrize(
    "bad", ["schema", "escape", "duplicate", "hash", "claim", "refinement"]
)
def test_descriptor_does_not_weaken_native_contract(tmp_path, bad):
    d = desktop_record(tmp_path)
    if bad == "schema":
        d["labels"].append(dict(id=13))
    if bad == "escape":
        d["assets"][0]["path"] = "../outside"
    if bad == "duplicate":
        d["assets"].append(d["assets"][0])
    if bad == "hash":
        d["assets"][0]["sha256"] = "wrong"
    if bad == "claim":
        d["anatomical_accuracy_established"] = True
    if bad == "refinement":
        d["refinement_verified"] = False
    with pytest.raises(ValueError):
        w.validate_descriptor(tmp_path, d)


def test_requested_refinement_never_falls_back_to_an_earlier_stage(tmp_path):
    (tmp_path / "pipeline.json").write_text("{}")
    assert w.select_result(tmp_path)[1] == "pipeline"
    with pytest.raises(ValueError, match="missing"):
        w.select_result(tmp_path, require_refined=True)
    child = tmp_path / "anatomy_review"
    child.mkdir()
    with pytest.raises(ValueError, match="incomplete"):
        w.select_result(tmp_path)
    (child / "anatomy.json").write_text("{}")
    assert w.select_result(tmp_path, require_refined=True) == (child, "anatomy")


def test_progress_and_final_result_handle_chunking_unicode_and_multiline_JSON():
    p = w.JsonLines(limit=100)
    data = "first ü\nsecond\n".encode()
    split = data.index(b"\xc3") + 1
    assert p.feed(data[:split]) == [] and p.feed(data[split:]) == ["first ü", "second"]
    assert (
        p.feed(b"x" * 1000) == []
        and len(p.buffer) == 100
        and p.feed(b"", final=True) == ["x" * 100]
    )
    assert w.progress_event("[]") is None and w.progress_event("not JSON") is None
    assert (
        w.progress_event('{"stage":"ForkNet+","plane":"Axi","group":1,"slice":0}')[
            "value"
        ]
        == 30
    )
    assert (
        w.progress_event('{"stage":"ForkNet+","plane":"bad","group":999,"slice":-1}')[
            "value"
        ]
        is None
    )
    assert (
        w.worker_result(
            'log\n{"stage":"old"}\n'
            + w.result_line(dict(status="verified", nested=dict(a=1)))
        )["status"]
        == "verified"
    )
    with pytest.raises(ValueError):
        w.worker_result('{"incomplete":')


@pytest.fixture(scope="module")
def review(tmp_path_factory):
    return make_case(tmp_path_factory.mktemp("desktop-fixture"), make_html=True)


def test_desktop_inspection_preserves_native_data_and_returns_data_only(
    review, tmp_path
):
    before = {
        p.relative_to(review): w.digest(p) for p in review.rglob("*") if p.is_file()
    }
    out = tmp_path / "desktop.json"
    r = inspect(review, out, require_refined=True)
    d = w.read_json(out)
    assert (
        r["status"] == "verified"
        and d["refinement_verified"] is True
        and len(d["labels"]) == 14
    )
    assert d["native_LST_candidate_volume_ml"] is None
    assert {a["key"] for a in d["assets"]} >= {
        "T1",
        "tissues",
        "original",
        "Uniform",
        "regions",
        "queue",
    }
    assert (
        w.validate_descriptor(review, d, check_hashes=True, cache_directory=out.parent)
        and d["notes_edit_voxels"] is False
    )
    from uniform_tissue_workbench.viewer_format import verify_native_nrrd
    import nibabel as nib
    import numpy as np

    copies = [a for a in d["assets"] if "viewer_path" in a]
    assert {"T2", "Uniform", "regions"}.issubset({a["key"] for a in copies})
    for asset in copies:
        image = nib.load(review / asset["path"])
        verify_native_nrrd(
            out.parent / asset["viewer_path"], np.asarray(image.dataobj), image.affine
        )
    with pytest.raises(ValueError, match="cache directory"):
        w.validate_descriptor(review, d, check_hashes=True)
    (out.parent / copies[0]["viewer_path"]).write_bytes(b"altered")
    with pytest.raises(ValueError, match="copy changed"):
        w.validate_descriptor(review, d, check_hashes=True, cache_directory=out.parent)
    assert all(w.digest(review / p) == h for p, h in before.items())


def test_desktop_inspection_cannot_pollute_frozen_results(review):
    with pytest.raises(ValueError, match="outside"):
        inspect(review, review / "desktop.json")
    assert not (review / "desktop.json").exists()


def test_altered_native_export_is_refused_before_display(review, tmp_path):
    root = tmp_path / "bad"
    shutil.copytree(review, root)
    (root / "tissue_volumes.json").write_text("{}")
    with pytest.raises(ValueError):
        inspect(root, tmp_path / "desktop.json")
    assert not (tmp_path / "desktop.json").exists()


def test_private_job_status_checks_exact_process_identity(tmp_path, monkeypatch):
    import uniform_tissue_workbench.job as job

    path = tmp_path / "job.json"
    assert job_status(path, "a" * 32)["running"] is False
    w.atomic_json(
        path, dict(token="a" * 32, status="running", pid=123, identity="before")
    )
    monkeypatch.setattr(job, "process_identity", lambda pid: "before")
    assert job_status(path, "a" * 32)["running"] is True
    monkeypatch.setattr(job, "process_identity", lambda pid: "reused")
    assert job_status(path, "a" * 32)["running"] is False
    with pytest.raises(ValueError):
        job_status(path, "b" * 32)


def test_desktop_runtime_requires_pinned_processing_versions(tmp_path, monkeypatch):
    import uniform_tissue_workbench.pipeline_models as models

    versions = {
        "numpy": "2.3.5",
        "scipy": "1.17.0",
        "nibabel": "5.4.0",
        "torch": "2.6.0+cpu",
        "h5py": "3.15.1",
        "SimpleITK": "2.5.3",
    }
    monkeypatch.setattr(
        models, "doctor", lambda *args: dict(status="ready", versions=versions)
    )
    assert check_runtime(tmp_path)["status"] == "ready"
    versions["torch"] = "2.14.0"
    with pytest.raises(ValueError, match="pinned"):
        check_runtime(tmp_path)
