"""Small, dependency-free desktop conveniences; no segmentation decisions.

Result imports remain data-only, immutable copies. Folder detection is bounded
and ambiguous choices are returned to the user instead of silently guessed.
"""

from pathlib import Path, PurePosixPath, PureWindowsPath
import hashlib, json, os, re, shutil, stat, tempfile, zipfile
from .desktop_workflow import atomic_json, digest, read_json, relative_path
from ._version import __version__ as APP_VERSION

APP_NAME = "Rosales"

MANIFESTS = (
    "anatomy.json",
    "pipeline.json",
    "regions.json",
    "review.json",
    "prediction.json",
)


def decode_process_text(data):
    if isinstance(data, str):
        return data.replace("\x00", "").strip()
    data = bytes(data)
    encoding = (
        "utf-16"
        if data.startswith((b"\xff\xfe", b"\xfe\xff"))
        else "utf-16-le"
        if b"\x00" in data
        else "utf-8-sig"
    )
    return data.decode(encoding, errors="replace").replace("\x00", "").strip()


def wsl_distributions(data):
    names = []
    for line in decode_process_text(data).splitlines():
        name = line.strip().lstrip("*").strip()
        if name and name not in names and not any(ord(c) < 32 for c in name):
            names.append(name)
    return names


def choose_distribution(names, previous=""):
    for candidate in [previous, "Ubuntu-24.04", "Ubuntu", *names]:
        if candidate and candidate in names:
            return candidate
    return ""


def wsl_arguments(distribution, command):
    if not isinstance(distribution, str) or any(ord(c) < 32 for c in distribution):
        raise ValueError("Choose an installed Ubuntu environment")
    return (
        ["--distribution", distribution.strip()] if distribution.strip() else []
    ) + ["--exec", *command]


def environment_directory(configured_python, fallback):
    """Use a configured virtual-environment interpreter without nesting bin/python."""
    value = str(configured_python).strip()
    if not value:
        return str(fallback)
    path = PurePosixPath(value)
    if (
        path.is_absolute()
        and path.parent.name == "bin"
        and re.fullmatch(r"python(?:3(?:\.12)?)?", path.name)
    ):
        return str(path.parent.parent)
    raise ValueError(
        "In Advanced setup, Processing Python and Region Python must point to the bin/python file inside their Linux environment. Clear an unused field to use the automatic location."
    )


def result_roots(value, *, max_depth=2, limit=2000):
    path = Path(value).expanduser().resolve()
    if path.is_file():
        if path.name not in MANIFESTS:
            raise ValueError(
                "Choose a participant ZIP, a result folder, or its anatomy.json / pipeline.json / regions.json / review.json file"
            )
        path = path.parent
    if not path.is_dir():
        raise ValueError("The selected result is no longer available at that location")
    if path.name in ["source", "evidence", "all_slice_contact_sheets"] and any(
        (path.parent / n).is_file() for n in MANIFESTS
    ):
        path = path.parent
    queue = [(path, 0)]
    found = []
    visited = 0
    while queue:
        folder, depth = queue.pop(0)
        visited += 1
        if visited > limit:
            raise ValueError(
                "This folder contains too many items. Choose the participant folder or ZIP directly"
            )
        if any((folder / name).is_file() for name in MANIFESTS):
            found.append(folder)
            continue
        if depth < max_depth:
            for child in sorted(folder.iterdir()):
                if (
                    child.is_dir()
                    and not child.is_symlink()
                    and not child.name.startswith(".")
                ):
                    queue.append((child, depth + 1))
    if not found:
        raise ValueError(
            "No completed participant result was found. Choose the downloaded participant ZIP or its extracted folder"
        )
    return found


def _zip_name(info):
    name = info.filename.rstrip("/")
    if (
        not name
        or "\\" in name
        or PurePosixPath(name).is_absolute()
        or PureWindowsPath(name).drive
    ):
        raise ValueError("The archive contains an unsafe path")
    reserved = {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *("COM" + str(i) for i in range(1, 10)),
        *("LPT" + str(i) for i in range(1, 10)),
    }
    if any(
        part in ["", ".", ".."]
        or part.endswith((" ", "."))
        or part.split(".")[0].upper() in reserved
        or any(c in '<>:"|?*' or ord(c) < 32 for c in part)
        for part in name.split("/")
    ):
        raise ValueError("The archive contains an unsafe path")
    if stat.S_ISLNK(info.external_attr >> 16):
        raise ValueError("Linked files cannot be imported from an archive")
    if info.flag_bits & 1:
        raise ValueError(
            "Encrypted archives are not supported. Extract the participant first"
        )
    return name


def import_result_zip(archive, cache, *, max_bytes=20 * 1024**3, max_files=100000):
    archive = Path(archive).expanduser().resolve()
    cache = Path(cache).expanduser().resolve()
    if not archive.is_file() or archive.suffix.lower() != ".zip":
        raise ValueError("Choose a downloaded participant ZIP")
    checksum = digest(archive)
    target = cache / checksum
    marker = target / "import.json"
    cache.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if not marker.is_file():
            raise ValueError(
                "A previous import is incomplete. Choose a different import-cache folder in Advanced settings"
            )
        saved = read_json(marker)
        if saved.get("archive_sha256") != checksum:
            raise ValueError("The imported archive identity changed")
        for name, expected in saved["files"].items():
            if (
                digest(relative_path(target / "files", name, must_exist=True))
                != expected
            ):
                raise ValueError(
                    "An imported file changed. Use the original participant ZIP with a new import-cache folder"
                )
    else:
        staging = Path(tempfile.mkdtemp(prefix=".import-", dir=cache))
        try:
            files = {}
            names = set()
            case_names = set()
            with zipfile.ZipFile(archive) as zipped:
                entries = zipped.infolist()
                if (
                    len(entries) > max_files
                    or sum(i.file_size for i in entries) > max_bytes
                ):
                    raise ValueError(
                        "The archive is too large for a participant import"
                    )
                for info in entries:
                    name = _zip_name(info)
                    normalized = name.casefold()
                    if name in names or normalized in case_names:
                        raise ValueError(
                            "The archive contains duplicate or conflicting paths"
                        )
                    names.add(name)
                    case_names.add(normalized)
                    path = relative_path(staging / "files", name)
                    if info.is_dir():
                        path.mkdir(parents=True, exist_ok=True)
                        continue
                    path.parent.mkdir(parents=True, exist_ok=True)
                    total = 0
                    hashed = hashlib.sha256()
                    with zipped.open(info) as source, path.open("xb") as destination:
                        while block := source.read(1024 * 1024):
                            total += len(block)
                            if total > info.file_size or total > max_bytes:
                                raise ValueError("Unexpected archive member size")
                            hashed.update(block)
                            destination.write(block)
                    if total != info.file_size:
                        raise ValueError("The participant ZIP is incomplete")
                    files[name] = hashed.hexdigest()
            # Require a recognizable data export before publishing the copy.
            result_roots(staging / "files")
            atomic_json(
                staging / "import.json",
                dict(
                    format="auto-uniform-import-v1",
                    archive_sha256=checksum,
                    files=files,
                ),
            )
            os.rename(staging, target)
        finally:
            if staging.exists():
                shutil.rmtree(staging)
    roots = result_roots(target / "files")
    return dict(
        status="imported",
        archive_sha256=checksum,
        roots=[p.relative_to(cache).as_posix() for p in roots],
        original_archive_modified=False,
    )


def participant_name(path):
    name = Path(path).name
    match = re.search(r"(?:^|_)sub-([A-Za-z0-9]+)", name)
    if match:
        return match.group(1)
    name = re.sub(r"\.nii(?:\.gz)?$", "", name, flags=re.I)
    name = re.sub(r"[_ -]?(T1w?|MPRAGE)$", "", name, flags=re.I)
    return name.strip("_ -") or "Participant"


def project_folder(parent, name):
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._")[:70] or "Participant"
    if slug.split(".")[0].upper() in {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *("COM" + str(i) for i in range(1, 10)),
        *("LPT" + str(i) for i in range(1, 10)),
    }:
        slug = "Participant_" + slug
    parent = Path(parent).expanduser()
    target = parent / slug
    suffix = 2
    while target.exists():
        target = parent / (slug + "_" + str(suffix))
        suffix += 1
    return target


def readable_failure(text, operation=""):
    if "auto_uniform_runtime_mismatch_v1" in str(text).lower():
        return (
            "Processing tools do not match this app",
            "Open Setup, select the task you were using and run its preparation action, then retry. Existing model downloads can be reused.",
        )
    lower = text.lower()
    if "select an existing nifti image:" in lower:
        key = (
            lower.split("select an existing nifti image:", 1)[1]
            .splitlines()[0]
            .strip()
            .upper()
        )
        return (
            key + " scan is missing or unavailable",
            "In Participant, choose that scan as a .nii or .nii.gz file, then try again.",
        )
    if (
        "no completed participant result was found" in lower
        or "the selected result is no longer available" in lower
    ):
        return (
            "A completed result was not found",
            "Choose the participant ZIP or its extracted result folder from Start.",
        )
    if any(
        s in lower
        for s in [
            "wsl_e_distro_not_found",
            "distribution with the supplied name",
            "there are no installed distributions",
        ]
    ):
        return (
            "Ubuntu was not found",
            "Open Setup and click Check computer to detect the installed environment.",
        )
    if any(
        s in lower
        for s in [
            "virtualmachineplatform",
            "wsl_optional_component_required",
            "0x80370102",
            "restart required",
            "reboot required",
        ]
    ):
        return (
            "Ubuntu support needs attention",
            "Open Setup for the installation or restart instructions. Your MRI files are unchanged.",
        )
    if "python3.12" in lower and any(
        s in lower for s in ["not found", "no such file", "cannot find"]
    ):
        return (
            "Python support needs preparation",
            "In Setup, use Prepare Python, then Check computer again.",
        )
    if any(
        s in lower
        for s in [
            "connectionerror",
            "temporary failure in name resolution",
            "timed out",
            "network is unreachable",
        ]
    ):
        return (
            "The download or connection was interrupted",
            "Check the internet connection, then retry the same setup. Downloaded files can be reused.",
        )
    if any(
        s in lower
        for s in [
            "checksum",
            "changed before display",
            "review asset changed",
            "differs from",
            "could not be verified",
        ]
    ):
        return (
            "The saved result could not be verified",
            "Keep the participant files together and open the original export again. Details are in the log.",
        )
    if "requires supplied flair" in lower or "a source flair scan is required" in lower:
        return (
            "FLAIR-derived lesion data are unavailable",
            "Open a participant processed with FLAIR and its aligned LST candidate mask.",
        )
    if "exact native mri geometry required" in lower:
        return (
            "Comparison images use different voxel grids",
            "Align and verify the masks on the same native T1 grid before comparison.",
        )
    if "inputs, settings or research implementation changed" in lower:
        return (
            "The optional report belongs to different inputs",
            "Run the tool into a new research output folder.",
        )
    if "no module named monai" in lower or "optional grace requires" in lower:
        return (
            "Optional GRACE needs preparation",
            "Open Setup and choose Prepare optional GRACE.",
        )
    if "no module named uniform_tissue_workbench" in lower:
        return (
            "The viewing tools need installation",
            "Open Setup and click Prepare viewer.",
        )
    if (
        "processing dependencies are missing" in lower
        or "does not match the pinned version" in lower
    ):
        return (
            "The analysis tools need preparation",
            "Open Setup and click Prepare full analysis, then Check full analysis.",
        )
    if any(s in lower for s in ["no space left", "disk full"]):
        return (
            "There is not enough free disk space",
            "Free space on the selected drive, then retry. Keep your source scans.",
        )
    if any(
        s in lower
        for s in [
            "memoryerror",
            "out of memory",
            "cannot allocate memory",
            "std::bad_alloc",
        ]
    ):
        return (
            "The processing environment ran out of memory",
            "Check the resource report and Ubuntu memory limits. Close other heavy applications, then recover the stopped run before resuming.",
        )
    if any(s in lower for s in ["exit_code=137", "exit_code=247", "exit_code=-9"]):
        return (
            "The processing worker was terminated",
            "Memory pressure is one possible cause. Check the resource report and Ubuntu OOM logs before recovering the run; an exit code alone cannot establish the cause.",
        )
    return (
        "This step could not finish",
        "Open Details below or use Copy diagnostics. The log contains the specific error.",
    )


def shareable_diagnostics(
    config, log, *, application, slicer_version, platform, sensitive_values=()
):
    """Omit configuration paths; redact known names and paths from copied logs.

    Local crash logs remain complete. This reduces accidental disclosure, but is
    not an anonymization guarantee: the user should still inspect copied text.
    """
    text = str(log)[-16000:]
    secrets = []
    for value in [
        *sensitive_values,
        *[
            v
            for k, v in config.items()
            if k not in ["backend_version", "grace_backend_version", "wsl"]
        ],
    ]:
        if not isinstance(value, str) or not value:
            continue
        secrets.append(value)
        for path in [PureWindowsPath(value), PurePosixPath(value)]:
            name = path.name
            if name.lower().endswith((".nii", ".nii.gz")):
                secrets.extend([name, re.sub(r"\.nii(?:\.gz)?$", "", name, flags=re.I)])
    for value in sorted(set(secrets), key=len, reverse=True):
        if len(value) >= 3:
            text = re.sub(re.escape(value), "[redacted]", text, flags=re.I)
    # Quoted paths and file extensions provide reliable end delimiters. Keep
    # the error following a path instead of discarding the rest of the line.
    prefix = r"(?<![\w:/])(?:[A-Za-z]:[\\/]|\\\\|/(?![\s/]))"
    text = re.sub(
        r"""(?P<quote>["'])(?:[A-Za-z]:[\\/]|\\\\|/(?![\s/]))[^\r\n"']*(?P=quote)""",
        lambda match: match["quote"] + "[path]" + match["quote"],
        text,
    )
    extension = r"\.(?:nii(?:\.gz)?|nrrd|json|py|whl|log|zip|csv|npz|msh|exe|dll|so(?:\.[0-9]+)*)"
    text = re.sub(
        prefix + r'[^\r\n"<>]*?' + extension + r"(?=$|[\s,;:)\]])",
        "[path]",
        text,
        flags=re.I | re.M,
    )
    ending = r"(?=\s+(?:failed\b|error\b|returned\b|not found\b|does not\b|could not\b|permission\b|cannot\b|is\b|was\b|because\b|while\b|timed out\b|no such\b))"
    text = re.sub(prefix + r'[^\r\n"<>]*?' + ending, "[path]", text, flags=re.I)
    # Ambiguous unquoted directories still use a conservative privacy fallback.
    text = re.sub(prefix + r'[^\r\n"<>]*', "[path]", text)
    text = re.sub(
        r'(?i)("(?:case_name|participant(?:_name|_id)?)"\s*:\s*")[^"]*',
        r"\1[redacted]",
        text,
    )
    return dict(
        application=application,
        Slicer=slicer_version,
        platform=platform,
        setup=dict(
            wsl=bool(config.get("wsl")),
            backend_version=config.get("backend_version", ""),
            grace_backend_version=config.get("grace_backend_version", ""),
            configured={
                k: bool(v)
                for k, v in config.items()
                if k not in ["wsl", "backend_version", "grace_backend_version"]
            },
        ),
        log=text,
        configuration_paths_omitted=True,
        review_before_sharing=True,
    )
