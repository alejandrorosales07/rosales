import json
from pathlib import Path
import pytest
from grace_case_factory import make_grace_case
from uniform_tissue_workbench.desktop_api import inspect
from uniform_tissue_workbench.desktop_workflow import validate_descriptor, select_result
from uniform_tissue_workbench.desktop_experience import result_roots


def test_grace_viewing_keeps_distinct_ontology_and_native_sources(tmp_path):
    from uniform_tissue_workbench.core import sha256

    root = make_grace_case(tmp_path / "fixture")
    before = {p: sha256(p) for p in root.rglob("*") if p.is_file()}
    output = tmp_path / "view/descriptor.json"
    inspect(root, output)
    descriptor = json.loads(output.read_text())
    assert (
        descriptor["result_kind"] == "grace" and descriptor["ontology"] == "grace-11-v1"
    )
    assert (
        len(descriptor["tissues"]) == 11
        and descriptor["labels"][0]["name"] == "White_matter"
    )
    assert (
        descriptor["labels"][8]["name"] == "Skin"
        and not descriptor["refinement_verified"]
    )
    assert (
        not descriptor["FLAIR_available"]
        and descriptor["native_LST_candidate_volume_ml"] is None
    )
    assert all(a.get("viewer_path") for a in descriptor["assets"])
    assert validate_descriptor(
        root, descriptor, check_hashes=True, cache_directory=output.parent
    )
    assert {p: sha256(p) for p in root.rglob("*") if p.is_file()} == before
    assert select_result(root)[1] == "grace"
    assert result_roots(root / "prediction.json") == [root]
    with pytest.raises(ValueError, match="refinement"):
        select_result(root, require_refined=True)


@pytest.mark.parametrize("mutation", ["ontology", "kind", "names", "IDs"])
def test_grace_contract_cannot_be_relabelled_as_forknet(tmp_path, mutation):
    root = make_grace_case(tmp_path / "fixture")
    output = tmp_path / "view.json"
    inspect(root, output)
    d = json.loads(output.read_text())
    if mutation == "ontology":
        d["ontology"] = "forknet"
    if mutation == "kind":
        d["result_kind"] = "anatomy"
    if mutation == "names":
        d["labels"][0]["name"] = "Skin"
    if mutation == "IDs":
        d["labels"][-1]["id"] = 13
    with pytest.raises(ValueError):
        validate_descriptor(root, d, cache_directory=output.parent)


def test_grace_progress_is_visible_without_claiming_verification_complete():
    from uniform_tissue_workbench.desktop_workflow import progress_event

    event = progress_event(
        json.dumps(dict(stage="inference", windows_completed=500, total_windows=1000))
    )
    assert event["value"] == 50 and "500 of 1,000" in event["text"]
    assert (
        progress_event(
            json.dumps(
                dict(stage="inference", windows_completed=1000, total_windows=1000)
            )
        )["value"]
        == 90
    )
    assert progress_event(json.dumps(dict(stage="building_review")))["value"] == 95


def test_grace_progress_refuses_unbounded_or_malformed_window_counts():
    from uniform_tissue_workbench.desktop_workflow import progress_event

    for done, total in [("1", 3), (5, 2), (1, 0), (True, 4), (1, 20000001)]:
        assert (
            progress_event(
                json.dumps(
                    dict(stage="inference", windows_completed=done, total_windows=total)
                )
            )["value"]
            is None
        )
