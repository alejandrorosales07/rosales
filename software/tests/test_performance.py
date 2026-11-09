import json
import pytest
from uniform_tissue_workbench.performance import RunTimings, phase


def test_no_early_writes_and_nested_phases(tmp_path):
    out = tmp_path / "case"
    with RunTimings(out, threads=4, device="cpu") as timings:
        with phase("check"):
            pass
        assert not out.exists()
        out.mkdir()
        timings.armed = True
        with phase("export"):
            with phase("verify"):
                pass
    report = json.loads((out / "performance.json").read_text())
    assert report["status"] == "complete"
    assert report["threads"] == 4 and not report["model_settings_changed"]
    assert report["phases"][2]["parent_id"] == 1
    assert all(
        r["elapsed_seconds"] >= 0 and r["status"] == "complete"
        for r in report["phases"]
    )


def test_failures_recorded_without_masking(tmp_path):
    with pytest.raises(RuntimeError, match="original"):
        with RunTimings(tmp_path, threads=4, device="cpu") as timings:
            timings.armed = True
            with phase("inference"):
                raise RuntimeError("original")
    report = json.loads((tmp_path / "performance.json").read_text())
    assert report["status"] == report["phases"][0]["status"] == "failed"
    with phase("outside"):
        pass
    assert json.loads((tmp_path / "performance.json").read_text()) == report


def test_optional_write_error_preserves_success_and_original_error(
    tmp_path, monkeypatch
):
    import uniform_tissue_workbench.performance as module

    def denied(*args, **kwargs):
        raise OSError("readonly")

    monkeypatch.setattr(module.tempfile, "mkstemp", denied)
    with RunTimings(tmp_path, threads=4, device="cpu") as timings:
        timings.armed = True
        with phase("success"):
            pass
    with pytest.raises(ValueError, match="original"):
        with RunTimings(tmp_path, threads=4, device="cpu") as timings:
            timings.armed = True
            raise ValueError("original")


def test_default_pipeline_preserves_calls_options_and_result(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from uniform_tissue_workbench.pipeline_workflow import execute
    from uniform_tissue_workbench import (
        pipeline,
        scene_pipeline,
        regional,
        regions_backend,
        anatomy_workflow,
    )

    calls = []
    a = SimpleNamespace(
        t1=tmp_path / "T1.nii.gz",
        t2=tmp_path / "T2.nii.gz",
        forknet_weights=tmp_path / "weights",
        output=tmp_path / "output",
        flair=tmp_path / "FLAIR.nii.gz",
        lst_models=tmp_path / "LST",
        hdbet_models=tmp_path / "HD",
        case_name="Case",
        threads=4,
        device="cpu",
        tissue_threshold=0.3,
        lesion_threshold=0.5,
        include_unverified_lens=False,
        resume=True,
        regions_python=tmp_path / "regions/bin/python",
        regions_cache=tmp_path / "regions_cache",
        refine_anatomy=True,
    )
    monkeypatch.setattr(
        regions_backend, "doctor", lambda *args: calls.append(("doctor", args))
    )

    def core(*args, **kwargs):
        calls.append(("core", args, kwargs))
        a.output.mkdir()
        (a.output / "quality.json").write_text(
            json.dumps(dict(heuristic_status="review", flags=[dict(code="flag")]))
        )
        return dict(
            status="complete",
            case_name="Case",
            named_tissue_channels=14,
            FLAIR_available=True,
            artifacts=dict(quality="quality.json"),
        )

    monkeypatch.setattr(pipeline, "run", core)
    monkeypatch.setattr(
        scene_pipeline, "prepare_review", lambda *args: calls.append(("review", args))
    )

    def regions(*args, **kwargs):
        calls.append(("regions", args, kwargs))
        return dict(region_label_count=95, quality=dict(flags=[]))

    monkeypatch.setattr(regional, "run", regions)

    def refine(*args, **kwargs):
        calls.append(("refine", args, kwargs))
        return dict(changed_voxels=7)

    monkeypatch.setattr(anatomy_workflow, "run", refine)
    result = execute(a)
    assert [v[0] for v in calls] == ["doctor", "core", "review", "regions", "refine"]
    options = {k: v for k, v in calls[1][2].items() if k != "progress"}
    assert options == dict(
        flair=a.flair,
        lst_models=a.lst_models,
        hdbet=a.hdbet_models,
        case_name="Case",
        threads=4,
        device="cpu",
        tissue_threshold=0.3,
        lesion_threshold=0.5,
        include_unverified_lens=False,
        resume=True,
    )
    assert calls[-1][2]["threads"] == 4 and calls[-1][2]["device"] == "cpu"
    assert result == dict(
        status="complete",
        case_name="Case",
        named_tissue_channels=14,
        FLAIR_available=True,
        output=str(a.output),
        quality_status="review",
        review_flags=["flag"],
        anatomical_review="pending",
        region_label_count=95,
        regional_review=str(a.output / "regional/review"),
        region_review_flags=[],
        anatomy_review=str(a.output / "anatomy_review"),
        anatomy_changed_voxels=7,
    )
    assert (
        json.loads((a.output / "performance.json").read_text())["status"] == "complete"
    )


def test_invalid_pipeline_options_do_not_overwrite_saved_timings(tmp_path):
    from types import SimpleNamespace
    from uniform_tissue_workbench.pipeline_workflow import execute

    path = tmp_path / "performance.json"
    path.write_text("keep old run")
    with pytest.raises(ValueError, match="requires"):
        execute(
            SimpleNamespace(
                output=tmp_path,
                threads=4,
                device="cpu",
                refine_anatomy=True,
                regions_python=None,
            )
        )
    assert path.read_text() == "keep old run"
