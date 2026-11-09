"""Build a self-contained scripted Slicer extension payload from this release."""

from pathlib import Path
import ast, hashlib, json, shutil, zipfile, os, tempfile

ROOT = Path(__file__).resolve().parents[1]
VERSION = ast.literal_eval(
    ast.parse((ROOT / "software/uniform_tissue_workbench/_version.py").read_text())
    .body[-1]
    .value
)
SUFFIX = VERSION.replace(".", "")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def release_wheel(directory=None):
    directory = Path(directory) if directory is not None else ROOT / "software/dist"
    expected = "auto_uniform_tissue_workbench-" + VERSION + "-py3-none-any.whl"
    wheels = sorted(directory.glob("*.whl"))
    if [path.name for path in wheels] != [expected]:
        raise ValueError(
            "Build exactly the matching "
            + VERSION
            + " wheel in a clean software/dist directory; do not mix release versions"
        )
    return wheels[0]


def prepare():
    wheel = release_wheel()
    module = ROOT / "SlicerAutoUniform/AutoUniform"
    lib = module / "AutoUniformLib"
    backend = module / "Resources/Backend"
    backend.mkdir(parents=True, exist_ok=True)
    package = ROOT / "software/uniform_tissue_workbench"
    for source, name in [
        ("desktop_workflow.py", "workflow.py"),
        ("desktop_experience.py", "experience.py"),
        ("scene_geometry.py", "geometry.py"),
        ("_version.py", "_version.py"),
    ]:
        shutil.copyfile(package / source, lib / name)
    shutil.copyfile(package / "desktop_workflow.py", backend / "desktop_workflow.py")
    for name in [
        "install_pipeline.py",
        "install_regions.py",
        "install_review.py",
        "install_grace.py",
        "make_field_provenance.py",
        "requirements_runtime.lock",
        "requirements_regions.lock",
        "MODELS_AND_DATA.md",
    ]:
        shutil.copyfile(ROOT / name, backend / name)
    shutil.copyfile(ROOT / "software/LICENSE", backend / "LICENSE")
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
        "MAINTENANCE_REVIEW.md",
        "CLI_GUIDE.md",
        "FEM.md",
        "FEM_SOURCES.md",
        "ANATOMY.md",
        "REFERENCE_VALIDATION.md",
        "REGIONS.md",
        "PROCESSING.md",
        "PREVIOUS_0140_README.md",
        "MODELS_AND_DATA.md",
        "LICENSE",
        "GRACE_MODEL_LICENSE.txt",
        "FASTSURFER_LICENSE.txt",
        "regions_backend.json",
        "VALIDATION.json",
    ]:
        shutil.copyfile(ROOT / name, ROOT / "SlicerAutoUniform" / name)
    shutil.copytree(
        ROOT / "release_kit", ROOT / "SlicerAutoUniform/release_kit", dirs_exist_ok=True
    )
    for previous in backend.glob("*.whl"):
        previous.unlink()
    shutil.copyfile(wheel, backend / wheel.name)
    files = {
        p.relative_to(backend).as_posix(): sha(p)
        for p in backend.rglob("*")
        if p.is_file()
        and p.name != "bundle.json"
        and not any(
            v.startswith(".") or v == "__pycache__"
            for v in p.relative_to(backend).parts
        )
    }
    record = dict(
        format="auto-uniform-desktop-bundle-v1",
        software_version=VERSION,
        wheel=wheel.name,
        files=files,
    )
    (backend / "bundle.json").write_text(json.dumps(record, indent=2) + "\n")
    assert (lib / "workflow.py").read_bytes() == (
        package / "desktop_workflow.py"
    ).read_bytes()
    assert (lib / "experience.py").read_bytes() == (
        package / "desktop_experience.py"
    ).read_bytes()
    assert (lib / "geometry.py").read_bytes() == (
        package / "scene_geometry.py"
    ).read_bytes()
    return record


def archive():
    prepare()
    root = ROOT / "SlicerAutoUniform"
    target = ROOT.parent / ("Rosales_Desktop_" + SUFFIX + ".zip")
    hashes = {}
    fd, temporary = tempfile.mkstemp(
        prefix="." + target.name + "-", suffix=".part", dir=target.parent
    )
    os.close(fd)
    staged = Path(temporary)
    with zipfile.ZipFile(staged, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for path in sorted(root.rglob("*")):
            if not path.is_file() or any(
                v.startswith(".") or v == "__pycache__"
                for v in path.relative_to(root).parts
            ):
                continue
            name = "Rosales_Desktop/" + path.relative_to(root).as_posix()
            hashes[name] = sha(path)
            z.write(path, name)
    with zipfile.ZipFile(staged) as z:
        assert z.testzip() is None
        for name, expected in hashes.items():
            with z.open(name) as f:
                assert hashlib.file_digest(f, "sha256").hexdigest() == expected
    with staged.open("rb") as f:
        os.fsync(f.fileno())
    os.replace(staged, target)
    return dict(
        file=str(target),
        bytes=target.stat().st_size,
        sha256=sha(target),
        members=len(hashes),
        all_member_hashes_verified=True,
    )


if __name__ == "__main__":
    print(json.dumps(archive(), indent=2))
