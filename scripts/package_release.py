"""Package a tested release; CRC and SHA-256 verify every archived member."""

from pathlib import Path
import hashlib, json, zipfile, os, tempfile, xml.etree.ElementTree as ET
import package_desktop

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def eligible(path):
    return path.is_file() and not any(
        (v.startswith(".") and v != ".github")
        or v in ["__pycache__", "build"]
        or v.endswith(".egg-info")
        for v in path.relative_to(ROOT).parts
    )


def archive(target, paths, extra=None):
    hashes = {}
    fd, temporary = tempfile.mkstemp(
        prefix="." + target.name + "-", suffix=".part", dir=target.parent
    )
    os.close(fd)
    staged = Path(temporary)
    try:
        with zipfile.ZipFile(staged, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            if extra:
                data = (json.dumps(extra, indent=2) + "\n").encode()
                z.writestr("DEVELOPMENT_STATUS.json", data)
                hashes["DEVELOPMENT_STATUS.json"] = hashlib.sha256(data).hexdigest()
            for path in paths:
                name = ROOT.name + "/" + path.relative_to(ROOT).as_posix()
                hashes[name] = sha(path)
                z.write(path, name)
        with zipfile.ZipFile(staged) as z:
            assert z.testzip() is None
            for name, value in hashes.items():
                with z.open(name) as f:
                    assert hashlib.file_digest(f, "sha256").hexdigest() == value, name
        with staged.open("rb") as f:
            os.fsync(f.fileno())
        os.replace(staged, target)
    finally:
        staged.unlink(missing_ok=True)
    return dict(
        file=str(target.resolve()),
        bytes=target.stat().st_size,
        sha256=sha(target),
        members=len(hashes),
        all_member_hashes_verified=True,
    )


def verify_native_record(record, version, fingerprint):
    if not (
        record.get("status") == "passed"
        and record.get("exit_code") == 0
        and record.get("software_version") == version
        and record.get("desktop_payload_sha256") == fingerprint
        and record.get("Slicer_version") == "5.12.4"
    ):
        raise ValueError("Missing, failed or stale native Slicer evidence")


def main():
    status = json.loads((ROOT / "WORK_STATUS.json").read_text())
    version = status["software_version"]
    assert version == package_desktop.VERSION
    suffix = version.replace(".", "")
    assert status["status"] == "implemented_and_tested_with_platform_limits"
    assert status["desktop_version"] == version
    records = ROOT / ("records/release_" + suffix)
    for kind in ["source", "installed"]:
        suites = list(
            ET.parse(records / (kind + "_tests.xml")).getroot().iter("testsuite")
        )
        count = sum(
            int(s.attrib["tests"]) - int(s.attrib.get("skipped", 0)) for s in suites
        )
        assert all(
            int(s.attrib.get("failures", 0)) == int(s.attrib.get("errors", 0)) == 0
            for s in suites
        )
        assert count == status[kind + "_tests_passed"] and count > 500
        assert (
            sum(int(s.attrib.get("skipped", 0)) for s in suites)
            == status["tests_skipped"]
            == 0
        )
    # A candidate is allowed, but old isolated unit checks cannot substitute
    # for this release's assembled native application boundary.
    assert status.get("release_scope") == "release_candidate"
    assert status.get("publication_approved") is False
    required = [
        "startup",
        "diagnostics",
        "distribution",
        "backend_preservation",
        "output_equality",
        "portable_no_models",
        "formatting",
        "slicer_synthetic",
        "lifecycle_synthetic",
        "slicer_preview",
        "usability",
        "slicer_research",
        "saved_ON00400",
        "saved_ON01016",
        "slicer_GRACE_real",
        "view_only_runtime",
    ]
    native = {
        "slicer_synthetic",
        "lifecycle_synthetic",
        "slicer_preview",
        "usability",
        "slicer_research",
        "saved_ON00400",
        "saved_ON01016",
        "slicer_GRACE_real",
    }
    from run_slicer_validation import payload_hash

    fingerprint = payload_hash()
    for name in required:
        record = json.loads((records / (name + ".json")).read_text())
        assert record["status"] == "passed", name
        if name in native:
            verify_native_record(record, version, fingerprint)
    installed = json.loads((records / "installed_runtime.json").read_text())
    assert installed["exit_code"] == 0 and installed["software_version"] == version
    assert installed["all_loaded_workbench_modules_from_installed_wheel"] is True
    assert installed["source_resources_match_installed"] is True
    assert installed["tests"]["passed"] == status["installed_tests_passed"]
    assert all(installed["tests"][name] == 0 for name in ["failed", "error", "skipped"])
    for resource in installed["resources"]:
        assert (
            sha(ROOT / "software/uniform_tissue_workbench" / resource["path"])
            == resource["sha256"]
        ), resource["path"]
    readiness = json.loads((ROOT / "RELEASE_READINESS.json").read_text())
    assert readiness["stage"] == "acceptance_test_candidate"
    assert readiness["publication_approved"] is False
    desktop = package_desktop.archive()
    (records / "extension_archive.json").write_text(
        json.dumps(desktop, indent=2) + "\n"
    )
    wheel = ROOT / (
        "software/dist/auto_uniform_tissue_workbench-" + version + "-py3-none-any.whl"
    )
    release = dict(
        software_version=version,
        desktop_version=version,
        stage="acceptance_test_candidate",
        publication_approved=False,
        native_desktop_payload_sha256=fingerprint,
        wheel_sha256=sha(wheel),
        desktop_archive_sha256=desktop["sha256"],
        mask_smoothing=False,
        original_participant_exports_unchanged=True,
        default_numerical_pipeline_changed=False,
        Windows_interactive_tested=False,
        OpenGL_rendering_tested=False,
    )
    (ROOT / "RELEASE.json").write_text(json.dumps(release, indent=2) + "\n")
    files = sorted(
        p for p in ROOT.rglob("*") if eligible(p) and p.name != "CONTENTS.sha256"
    )
    (ROOT / "CONTENTS.sha256").write_text(
        "".join(sha(p) + "  " + p.relative_to(ROOT).as_posix() + "\n" for p in files)
    )
    files = sorted([*files, ROOT / "CONTENTS.sha256"])
    full = archive(ROOT.parent / ("Rosales_Source_" + suffix + ".zip"), files)
    development = archive(
        ROOT.parent / ("Rosales_Development_" + suffix + ".zip"),
        [
            p
            for p in files
            if "dist" not in p.relative_to(ROOT).parts
            and (
                "records" not in p.relative_to(ROOT).parts or p.is_relative_to(records)
            )
        ],
        extra=status,
    )
    result = dict(desktop=desktop, software=full, checkpoint=development)
    audit = ROOT.parent / ("audit" + suffix)
    audit.mkdir(exist_ok=True)
    (audit / "release_archives.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
