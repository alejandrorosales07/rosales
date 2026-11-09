"""Distribution boundary tests. Windows launcher execution needs Windows."""

from pathlib import Path, PureWindowsPath
import hashlib, json, os, subprocess, sys, tempfile, zipfile

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    module = ROOT / "SlicerAutoUniform/AutoUniform"
    backend = module / "Resources/Backend"
    record = json.loads((backend / "bundle.json").read_text())
    wheel = backend / record["wheel"]
    assert [p.name for p in (ROOT / "software/dist").glob("*.whl")] == [record["wheel"]]
    assert all(sha(backend / name) == value for name, value in record["files"].items())
    for name, copy in [
        ("desktop_workflow.py", "workflow.py"),
        ("desktop_experience.py", "experience.py"),
        ("scene_geometry.py", "geometry.py"),
        ("_version.py", "_version.py"),
    ]:
        assert (ROOT / "software/uniform_tissue_workbench" / name).read_bytes() == (
            module / "AutoUniformLib" / copy
        ).read_bytes()
    with zipfile.ZipFile(wheel) as z:
        assert z.testzip() is None
        for path in (ROOT / "software/uniform_tissue_workbench").rglob("*"):
            if (
                path.is_file()
                and "__pycache__" not in path.parts
                and path.suffix in [".py", ".json", ".txt"]
            ):
                assert (
                    z.read(
                        "uniform_tissue_workbench/"
                        + path.relative_to(
                            ROOT / "software/uniform_tissue_workbench"
                        ).as_posix()
                    )
                    == path.read_bytes()
                ), str(path)
    with tempfile.TemporaryDirectory(prefix="Auto Uniform test ü ") as folder:
        folder = Path(folder)
        for script in [
            "install_review.py",
            "install_pipeline.py",
            "install_regions.py",
            "install_grace.py",
        ]:
            target = folder / script.removesuffix(".py")
            p = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / script),
                    "--environment",
                    str(target),
                    "--workbench-wheel",
                    str(folder / "missing.whl"),
                    *(
                        ["--cache", str(folder / "models")]
                        if script == "install_grace.py"
                        else []
                    ),
                ],
                capture_output=True,
                text=True,
            )
            assert p.returncode != 0 and not target.exists(), script
        fake = folder / "Slicer mock"
        fake.write_text(
            "#!"
            + sys.executable
            + '\nimport json,os,sys\nfrom pathlib import Path\nPath(os.environ["AU_CAPTURE"]).write_text(json.dumps(sys.argv[1:]))\n'
        )
        fake.chmod(0o700)
        captured = folder / "arguments.json"
        env = os.environ.copy()
        env["AU_CAPTURE"] = str(captured)
        literal = "spaces ü $(literal) `name`"
        subprocess.run(
            [
                "bash",
                str(ROOT / "SlicerAutoUniform/launch_rosales.sh"),
                str(fake),
                "--no-splash",
                literal,
            ],
            check=True,
            env=env,
        )
        assert json.loads(captured.read_text()) == [
            "--additional-module-paths",
            str(module),
            "--python-script",
            str(ROOT / "SlicerAutoUniform/Start_Auto_Uniform.py"),
            "--no-splash",
            literal,
        ]
    launcher = (ROOT / "SlicerAutoUniform/Launch_Auto_Uniform.ps1").read_text()
    pattern = "slicer.org\\3D Slicer*\\Slicer.exe"
    assert pattern in launcher
    assert PureWindowsPath(
        "C:/Users/alero/AppData/Local/slicer.org/3D Slicer 5.12.4/Slicer.exe"
    ).match(pattern)
    assert (module / "Resources/Windows/InstallUbuntu.ps1").is_file() and (
        module / "Resources/Windows/PreparePython.sh"
    ).is_file()
    for name in [
        "README.md",
        "USER_ACCEPTANCE.md",
        "PUBLICATION.md",
        "THIRD_PARTY_REVIEW.md",
        "DEPENDENCY_LICENSE_INVENTORY.json",
        "RELEASE_READINESS.json",
        "CODE_OWNERSHIP.md",
        "QUICK_START.md",
        "TESTING.md",
        "RESEARCH.md",
        "CHANGELOG.md",
        "SOURCE_PACKAGE.md",
        "CLI_GUIDE.md",
        "FEM.md",
        "PREVIOUS_0140_README.md",
        "MODELS_AND_DATA.md",
        "LICENSE",
        "GRACE_MODEL_LICENSE.txt",
        "regions_backend.json",
        "VALIDATION.json",
    ]:
        assert (ROOT / name).read_bytes() == (
            ROOT / "SlicerAutoUniform" / name
        ).read_bytes()
    return dict(
        status="passed",
        wheel_matches_source=True,
        bundle_resource_checksums=True,
        shared_geometry_and_workflow_identical=True,
        shared_desktop_experience_identical=True,
        canonical_version_copied=True,
        referenced_desktop_guides_bundled=True,
        observed_Windows_installation_pattern_fixture=True,
        Windows_setup_helpers_bundled=True,
        installers_refuse_missing_wheel_without_creating_environment=True,
        Linux_launcher_preserves_literal_arguments=True,
        Windows_launcher_executed=False,
    )


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
