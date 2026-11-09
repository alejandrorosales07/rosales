from pathlib import Path
import json, stat, zipfile
import pytest
from uniform_tissue_workbench import desktop_experience as x


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "utf-16-le"])
def test_windows_distribution_output_handles_bom_unicode_and_nuls(encoding):
    names = x.wsl_distributions(
        "Ubuntu-24.04\r\nDebian\r\nUbuntu-é\r\n".encode(encoding)
    )
    assert names == ["Ubuntu-24.04", "Debian", "Ubuntu-é"]
    assert x.choose_distribution(names, "Debian") == "Debian"
    assert x.choose_distribution(names, "missing") == "Ubuntu-24.04"


def test_default_wsl_and_literal_distribution_arguments():
    assert x.wsl_distributions("Ubuntu-24.04\nDebian") == ["Ubuntu-24.04", "Debian"]
    assert x.wsl_arguments("", ["python3.12", "-c", "literal"]) == [
        "--exec",
        "python3.12",
        "-c",
        "literal",
    ]
    assert x.wsl_arguments("Ubuntu name", ["literal;$(x)"]) == [
        "--distribution",
        "Ubuntu name",
        "--exec",
        "literal;$(x)",
    ]
    with pytest.raises(ValueError):
        x.wsl_arguments("bad\nname", [])
    assert x.choose_distribution([]) == ""


def test_setup_reuses_configured_interpreter_environment_without_nesting():
    assert (
        x.environment_directory("/home/user/.venvs/review/bin/python", "/fallback")
        == "/home/user/.venvs/review"
    )
    assert (
        x.environment_directory("/home/user/My tools/bin/python3.12", "/fallback")
        == "/home/user/My tools"
    )
    assert x.environment_directory("", "/fallback") == "/fallback"
    with pytest.raises(ValueError, match="bin/python"):
        x.environment_directory("python3.12", "/fallback")


def result(path):
    path.mkdir(parents=True, exist_ok=True)
    (path / "anatomy.json").write_text("{}")
    (path / "mask.dat").write_bytes(b"original")
    return path


def test_double_extraction_and_accidentally_selected_child_resolve_same_case(tmp_path):
    case = result(tmp_path / "Participant" / "Participant")
    (case / "source").mkdir()
    assert x.result_roots(tmp_path) == [case]
    assert x.result_roots(case / "source") == [case]
    assert x.result_roots(case / "anatomy.json") == [case]


def test_ambiguous_participants_are_returned_for_explicit_choice(tmp_path):
    a = result(tmp_path / "A")
    b = result(tmp_path / "B")
    assert x.result_roots(tmp_path) == [a, b]
    with pytest.raises(ValueError, match="too many"):
        x.result_roots(tmp_path, limit=1)


def test_outer_folder_does_not_follow_unrelated_link(tmp_path):
    case = result(tmp_path / "outside")
    parent = tmp_path / "container"
    parent.mkdir()
    (parent / "link").symlink_to(case, target_is_directory=True)
    with pytest.raises(ValueError, match="No completed"):
        x.result_roots(parent)


def archive(path, entries):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in entries.items():
            z.writestr(name, data)


def test_zip_import_preserves_original_and_reuses_verified_copy(tmp_path):
    path = tmp_path / "participant.zip"
    archive(
        path, {"Participant/anatomy.json": "{}", "Participant/mask.dat": "original"}
    )
    before = path.read_bytes()
    cache = tmp_path / "cache"
    report = x.import_result_zip(path, cache)
    assert report["status"] == "imported" and path.read_bytes() == before
    root = cache / report["roots"][0]
    assert (root / "mask.dat").read_text() == "original"
    assert x.import_result_zip(path, cache) == report
    (root / "mask.dat").write_text("edited")
    with pytest.raises(ValueError, match="changed"):
        x.import_result_zip(path, cache)
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    "name",
    [
        "../outside",
        "/absolute",
        "C:/outside",
        "a\\outside",
        "a/../outside",
        "a//outside",
        "a/./outside",
        "a:stream",
        "CON.txt",
        "a./file",
        "a /file",
    ],
)
def test_zip_import_rejects_escaping_or_ambiguous_paths(tmp_path, name):
    path = tmp_path / "bad.zip"
    archive(path, {name: "bad", "anatomy.json": "{}"})
    with pytest.raises(ValueError, match="unsafe"):
        x.import_result_zip(path, tmp_path / "cache")
    assert not (tmp_path / "outside").exists()


def test_zip_import_refuses_links_duplicates_and_excess_size(tmp_path):
    path = tmp_path / "links.zip"
    with zipfile.ZipFile(path, "w") as z:
        info = zipfile.ZipInfo("link")
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        z.writestr(info, "../outside")
    with pytest.raises(ValueError, match="Linked"):
        x.import_result_zip(path, tmp_path / "cache")
    archive(path, {"A/anatomy.json": "{}", "a/anatomy.json": "{}"})
    with pytest.raises(ValueError, match="conflicting"):
        x.import_result_zip(path, tmp_path / "cache")
    archive(path, {"anatomy.json": "{}"})
    with pytest.raises(ValueError, match="too large"):
        x.import_result_zip(path, tmp_path / "cache", max_bytes=1)


def test_zip_without_result_is_not_published_as_participant(tmp_path):
    path = tmp_path / "software.zip"
    archive(path, {"AutoUniform.py": "not executed"})
    with pytest.raises(ValueError, match="No completed"):
        x.import_result_zip(path, tmp_path / "cache")
    assert not any(p.name[0] != "." for p in (tmp_path / "cache").iterdir())


@pytest.mark.parametrize(
    "name,expected",
    [
        ("sub-ON00400_ses-01_T1w.nii.gz", "ON00400"),
        ("Example_T1.nii", "Example"),
        ("T1.nii.gz", "Participant"),
    ],
)
def test_scan_names_become_readable_participant_names(name, expected):
    assert x.participant_name(name) == expected


def test_suggested_project_never_reuses_existing_folder_or_windows_reserved_name(
    tmp_path,
):
    existing = tmp_path / "Participant"
    existing.mkdir()
    assert x.project_folder(tmp_path, "Participant") == tmp_path / "Participant_2"
    assert x.project_folder(tmp_path, "CON").name == "Participant_CON"
    assert x.project_folder(tmp_path, "../../name").parent == tmp_path


@pytest.mark.parametrize(
    "detail,title",
    [
        ("WSL_E_DISTRO_NOT_FOUND", "Ubuntu was not found"),
        ("python3.12: not found", "Python support needs preparation"),
        ("VirtualMachinePlatform reboot required", "Ubuntu support needs attention"),
        ("ConnectionError timed out", "The download or connection was interrupted"),
        ("checksum differs from saved MRI", "The saved result could not be verified"),
        ("Select an existing NIfTI image: t2", "T2 scan is missing or unavailable"),
        (
            "No completed participant result was found",
            "A completed result was not found",
        ),
        (
            "Processing dependencies are missing: torch",
            "The analysis tools need preparation",
        ),
    ],
)
def test_known_failures_offer_a_specific_next_action(detail, title):
    actual, next_step = x.readable_failure(detail)
    assert actual == title and next_step
