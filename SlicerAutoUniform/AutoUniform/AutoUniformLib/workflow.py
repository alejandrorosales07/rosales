"""Dependency-free contracts shared by desktop widgets and numerical workers.

Project files contain data, never executable code or interpreter configuration.
"""

from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath, PureWindowsPath
import codecs, errno, hashlib, json, os, stat, tempfile, time, uuid

PROTOCOL = "auto-uniform-desktop-v1"
PROJECT_FORMAT = "auto-uniform-project-v1"
PROJECT_FILE = "AutoUniform.project.json"
STATES = {"running", "verifying", "complete", "failed", "cancelled", "interrupted"}
NAMED_IDS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15)
RESULT_PREFIX = "AUTO_UNIFORM_RESULT_V1 "
RESULT_FORMAT = "auto-uniform-worker-result-v1"


def _kernel_lock(fd, acquire):
    """Let the OS release the lock even if a writer terminates abruptly."""
    if os.name == "nt":
        import msvcrt

        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_NBLCK if acquire else msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB if acquire else fcntl.LOCK_UN)


def result_line(value):
    if not isinstance(value, dict):
        raise ValueError("A worker result must be an object")
    return RESULT_PREFIX + json.dumps(
        dict(format=RESULT_FORMAT, result=value), allow_nan=False, separators=(",", ":")
    )


def python_probe_code():
    """Bootstrap Python without requiring an already installed workbench."""
    return (
        "import importlib.util,json,pathlib,sys; value=dict(home=str(pathlib.Path.home()),version=list(sys.version_info[:2]),platform=sys.platform,venv=all(importlib.util.find_spec(k) is not None for k in ['venv','ensurepip'])); "
        + f"print({RESULT_PREFIX!r}+json.dumps(dict(format={RESULT_FORMAT!r},result=value)))"
    )


def desktop_arguments(args):
    """Request a terminal record only for desktop-owned workbench calls."""
    args = list(args)
    if args[:2] == ["-m", "uniform_tissue_workbench"] and "--worker-result" not in args:
        args.insert(2, "--worker-result")
    return args


def utc():
    return datetime.now(timezone.utc).isoformat()


def argument(value):
    if (
        not isinstance(value, str)
        or not value.strip()
        or any(ord(c) < 32 for c in value)
    ):
        raise ValueError("A nonempty single-line value is required")
    return value


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_json(path, limit=16 * 1024 * 1024):
    path = Path(path)
    if path.stat().st_size > limit:
        raise ValueError("Project or review record is too large")
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix="." + path.name + "-",
            delete=False,
        ) as f:
            pending = Path(f.name)
            json.dump(value, f, indent=2, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(pending, path)
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)


def relative_path(root, name, *, must_exist=False):
    if (
        not isinstance(name, str)
        or not name
        or "\\" in name
        or PurePosixPath(name).is_absolute()
        or PureWindowsPath(name).drive
        or any(v in ["", ".", ".."] for v in name.split("/"))
    ):
        raise ValueError("A safe project-relative path is required")
    root = Path(root).resolve()
    path = root / name
    if not path.resolve().is_relative_to(root):
        raise ValueError("Project path escapes its directory")
    if must_exist and not path.is_file():
        raise FileNotFoundError(path)
    return path


def validate_options(value, *, check_files=False):
    if not isinstance(value, dict):
        raise ValueError("Analysis options are required")
    result = {key: argument(value.get(key, "")) for key in ["name", "t1", "t2"]}
    if len(result["name"]) > 120:
        raise ValueError("Participant name is too long")
    flair = value.get("flair", "")
    if not isinstance(flair, str):
        raise ValueError("Optional FLAIR path must be text")
    if flair:
        argument(flair)
    result["flair"] = flair
    if type(value.get("regions", True)) is not bool:
        raise ValueError("Region selection must be boolean")
    result["regions"] = value.get("regions", True)
    threads = value.get("threads", 4)
    if type(threads) is not int or not 1 <= threads <= 16:
        raise ValueError("Use 1 to 16 processing threads")
    result["threads"] = threads
    device = value.get("device", "cpu")
    if device not in ["cpu", "cuda"]:
        raise ValueError("Unknown tissue inference device")
    result["device"] = device
    if check_files:
        for key in ["t1", "t2"] + (["flair"] if flair else []):
            path = Path(result[key]).expanduser().resolve()
            if not path.is_file() or not path.name.lower().endswith(
                (".nii", ".nii.gz")
            ):
                raise ValueError("Select an existing NIfTI image: " + key)
            result[key] = str(path)
    return result


def pipeline_arguments(options, runtime, output, *, resume=False):
    options = validate_options(options)
    cache = argument(runtime.get("cache", "")).rstrip("/")
    args = [
        "pipeline",
        "--t1",
        options["t1"],
        "--t2",
        options["t2"],
        "--forknet-weights",
        cache + "/forknet",
        "--output",
        argument(output),
        "--case-name",
        options["name"],
        "--threads",
        str(options["threads"]),
        "--device",
        options["device"],
    ]
    if options["flair"]:
        args += [
            "--flair",
            options["flair"],
            "--lst-models",
            cache + "/lst",
            "--hdbet-models",
            cache + "/hd-bet",
        ]
    if options["regions"]:
        args += [
            "--regions-python",
            argument(runtime.get("regions_python", "")),
            "--regions-cache",
            argument(runtime.get("regions_cache", "") or cache + "/regions"),
            "--refine-anatomy",
        ]
    if resume:
        args += ["--resume"]
    return args


def job_arguments(command, control, token):
    if (
        not isinstance(token, str)
        or len(token) != 32
        or any(c not in "0123456789abcdef" for c in token)
    ):
        raise ValueError("Invalid private job token")
    return [
        "-u",
        "-m",
        "uniform_tissue_workbench.job",
        "start",
        "--control",
        argument(control),
        "--token",
        token,
        *command,
    ]


def select_result(directory, *, require_refined=False):
    root = Path(directory).resolve()
    if (root / "anatomy.json").is_file():
        return root, "anatomy"
    child = root / "anatomy_review"
    if child.exists():
        if (
            not child.resolve().is_relative_to(root)
            or not (child / "anatomy.json").is_file()
        ):
            raise ValueError(
                "Anatomical refinement is incomplete or outside the result directory"
            )
        return child, "anatomy"
    if require_refined:
        raise ValueError(
            "The requested final anatomical refinement is missing; earlier results will not be substituted"
        )
    for filename, kind in [
        ("pipeline.json", "pipeline"),
        ("regions.json", "regions"),
        ("review.json", "review"),
        ("prediction.json", "grace"),
    ]:
        if (root / filename).is_file():
            return root, kind
    raise ValueError("Choose a completed Rosales result or participant review")


class ProjectStore:
    def __init__(self, directory):
        self.root = Path(directory).expanduser().resolve()
        self.path = self.root / PROJECT_FILE

    @contextmanager
    def _lock(self):
        path = self.root / ".AutoUniform.write.lock"
        started = time.monotonic()
        acquired = False
        fd = os.open(
            path,
            os.O_CREAT
            | os.O_RDWR
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_BINARY", 0),
            0o600,
        )
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise ValueError("Project lock must be a regular file")
            while not acquired:
                try:
                    _kernel_lock(fd, True)
                    acquired = True
                except OSError as error:
                    if error.errno not in [
                        errno.EACCES,
                        errno.EAGAIN,
                        errno.EBUSY,
                        errno.EDEADLK,
                    ]:
                        raise
                    if time.monotonic() - started > 2:
                        raise RuntimeError(
                            "Another application is updating this project; retry after it finishes"
                        ) from error
                    time.sleep(0.02)
            owner = (
                json.dumps(
                    dict(
                        format="auto-uniform-project-lock-v2",
                        pid=os.getpid(),
                        acquired_utc=utc(),
                    )
                )
                + "\n"
            ).encode()
            os.lseek(fd, 0, os.SEEK_SET)
            os.write(fd, owner)
            os.ftruncate(fd, len(owner))
            os.fsync(fd)
            yield
        finally:
            try:
                if acquired:
                    _kernel_lock(fd, False)
            finally:
                os.close(fd)
        # Keep the inode. Unlinking can let two contenders lock different files.

    def create(self, name):
        argument(name)
        if self.path.exists():
            return self.read()
        if self.root.exists() and any(
            p.name != ".AutoUniform.write.lock" for p in self.root.iterdir()
        ):
            raise ValueError(
                "Choose an empty new project folder or open an existing project"
            )
        self.root.mkdir(parents=True, exist_ok=True)
        with self._lock():
            if self.path.exists():
                return self.read()
            record = dict(
                format=PROJECT_FORMAT,
                project_id=uuid.uuid4().hex,
                name=name,
                created_utc=utc(),
                updated_utc=utc(),
                runs=[],
                active_run=None,
            )
            atomic_json(self.path, record)
        return record

    def read(self):
        record = read_json(self.path)
        if (
            not isinstance(record, dict)
            or record.get("format") != PROJECT_FORMAT
            or not isinstance(record.get("runs"), list)
            or len(record["runs"]) > 10000
        ):
            raise ValueError("Invalid Rosales project")
        argument(record.get("name", ""))
        seen = set()
        for run in record["runs"]:
            if not isinstance(run, dict):
                raise ValueError("Invalid project run")
            identifier = run.get("id")
            if (
                not isinstance(identifier, str)
                or len(identifier) != 32
                or any(v not in "0123456789abcdef" for v in identifier)
                or identifier in seen
                or run.get("state") not in STATES
            ):
                raise ValueError("Invalid or duplicate project run")
            seen.add(identifier)
            relative_path(self.root, run.get("directory", ""))
            validate_options(run.get("options"))
            relative_path(self.root, run.get("control", ""))
            if run.get("descriptor"):
                relative_path(self.root, run["descriptor"])
            if (
                not isinstance(run.get("worker_history", []), list)
                or len(run.get("worker_history", [])) > 10000
            ):
                raise ValueError("Invalid project worker history")
            for worker in run.get("worker_history", []):
                relative_path(self.root, worker["control"])
        if record.get("active_run") is not None and record["active_run"] not in seen:
            raise ValueError("Project active run does not exist")
        return record

    def begin(self, options):
        options = validate_options(options, check_files=True)
        with self._lock():
            record = self.read()
            if any(r["state"] in ["running", "verifying"] for r in record["runs"]):
                raise ValueError(
                    "A project run is still active; inspect it before starting another"
                )
            identifier = uuid.uuid4().hex
            folder = "runs/" + identifier
            token = uuid.uuid4().hex
            run = dict(
                id=identifier,
                directory=folder,
                state="running",
                options=options,
                created_utc=utc(),
                updated_utc=utc(),
                attempts=1,
                token=token,
                control="jobs/" + token + ".json",
                descriptor="reviews/" + identifier + ".json",
                notes="",
            )
            if relative_path(self.root, folder).exists():
                raise FileExistsError("New run directory already exists")
            record["runs"].append(run)
            record["active_run"] = identifier
            record["updated_utc"] = utc()
            atomic_json(self.path, record)
        return run

    def update(self, identifier, state, *, descriptor_sha256=None, message=None):
        if state not in STATES:
            raise ValueError("Invalid project run state")
        with self._lock():
            record = self.read()
            run = next((r for r in record["runs"] if r["id"] == identifier), None)
            if run is None:
                raise ValueError("Unknown project run")
            if run["state"] == "complete" and state != "complete":
                raise ValueError("A verified run is immutable; start a new run")
            if state == "verifying" and run["state"] != "verifying":
                run.setdefault("worker_history", []).append(
                    dict(token=run["token"], control=run["control"])
                )
                run["token"] = uuid.uuid4().hex
                run["control"] = "jobs/" + run["token"] + ".json"
            if state == "complete":
                path = relative_path(self.root, run["descriptor"], must_exist=True)
                if descriptor_sha256 != digest(path):
                    raise ValueError(
                        "A completed run requires its exact verified review descriptor"
                    )
                validate_descriptor(
                    relative_path(self.root, run["directory"]),
                    read_json(path),
                    check_hashes=True,
                    cache_directory=path.parent,
                )
                run["descriptor_sha256"] = descriptor_sha256
            if message is not None:
                run["message"] = str(message)[-4000:]
            run["state"] = state
            run["updated_utc"] = utc()
            record["updated_utc"] = utc()
            atomic_json(self.path, record)
        return run

    def resume(self, identifier):
        with self._lock():
            record = self.read()
            if any(r["state"] in ["running", "verifying"] for r in record["runs"]):
                raise ValueError("A project run is still active")
            run = next((r for r in record["runs"] if r["id"] == identifier), None)
            if run is None or run["state"] not in [
                "failed",
                "cancelled",
                "interrupted",
            ]:
                raise ValueError(
                    "Only an interrupted, failed or cancelled run can resume"
                )
            validate_options(run["options"], check_files=True)
            run.setdefault("worker_history", []).append(
                dict(token=run["token"], control=run["control"])
            )
            run.update(
                state="running",
                token=uuid.uuid4().hex,
                attempts=run["attempts"] + 1,
                updated_utc=utc(),
            )
            run["control"] = "jobs/" + run["token"] + ".json"
            record["active_run"] = identifier
            record["updated_utc"] = utc()
            atomic_json(self.path, record)
        return run

    def notes(self, identifier, text):
        if not isinstance(text, str) or len(text) > 50000:
            raise ValueError("Review notes must be bounded text")
        with self._lock():
            record = self.read()
            run = next((r for r in record["runs"] if r["id"] == identifier), None)
            if run is None:
                raise ValueError("Unknown project run")
            run["notes"] = text
            run["updated_utc"] = utc()
            record["updated_utc"] = utc()
            atomic_json(self.path, record)


def validate_descriptor(
    directory, descriptor, *, check_hashes=False, cache_directory=None
):
    if (
        not isinstance(descriptor, dict)
        or descriptor.get("format") != PROTOCOL
        or descriptor.get("status") != "verified"
    ):
        raise ValueError("A verified desktop review descriptor is required")
    if (
        descriptor.get("anatomical_accuracy_established") is not False
        or descriptor.get("mask_smoothing") is not False
    ):
        raise ValueError("Unsupported desktop review claim")
    expected = list(NAMED_IDS)
    if descriptor.get("result_kind") == "grace":
        names = (
            "White_matter",
            "Grey_matter",
            "Eyes",
            "Cerebrospinal_fluid",
            "Air",
            "Blood_vessels",
            "Bone_cancellous",
            "Bone_cortical",
            "Skin",
            "Fat",
            "Muscle",
        )
        if (
            descriptor.get("ontology") != "grace-11-v1"
            or descriptor.get("refinement_verified") is not False
            or [r.get("name") for r in descriptor.get("labels", [])] != list(names)
        ):
            raise ValueError(
                "The distinct GRACE11 ontology and prediction role are required"
            )
        expected = list(range(1, 12))
    if [r.get("id") for r in descriptor.get("labels", [])] != expected:
        raise ValueError("The complete confirmed tissue schema is required")
    manifest = relative_path(
        directory, descriptor.get("manifest_path", ""), must_exist=True
    )
    if check_hashes and digest(manifest) != descriptor.get("manifest_sha256"):
        raise ValueError("Review manifest changed before display")
    assets = descriptor.get("assets")
    seen = set()
    if not isinstance(assets, list) or len(assets) > 100:
        raise ValueError("Invalid desktop asset inventory")
    for asset in assets:
        key = asset.get("key")
        if not isinstance(key, str) or not key or key in seen:
            raise ValueError("Invalid or duplicate desktop asset role")
        seen.add(key)
        path = relative_path(directory, asset.get("path", ""), must_exist=True)
        sha = asset.get("sha256", "")
        if (
            not isinstance(sha, str)
            or len(sha) != 64
            or any(v not in "0123456789abcdef" for v in sha)
        ):
            raise ValueError("An exact asset checksum is required")
        if asset.get("kind") not in [
            "volume",
            "segmentation",
            "labelmap",
            "json",
            "csv",
        ]:
            raise ValueError("Unsupported desktop asset type")
        if check_hashes and digest(path) != sha:
            raise ValueError("Review asset changed: " + key)
        if "viewer_path" in asset or "viewer_sha256" in asset:
            if cache_directory is None:
                raise ValueError(
                    "The descriptor cache directory is required for viewing copies"
                )
            viewer = relative_path(
                cache_directory, asset.get("viewer_path", ""), must_exist=True
            )
            if viewer.resolve().is_relative_to(Path(directory).resolve()):
                raise ValueError(
                    "Viewing copies must remain outside frozen participant data"
                )
            if asset["kind"] not in ["volume", "labelmap"] or viewer.suffix != ".nrrd":
                raise ValueError("Unexpected viewing copy type")
            checksum = asset.get("viewer_sha256", "")
            if (
                not isinstance(checksum, str)
                or len(checksum) != 64
                or any(v not in "0123456789abcdef" for v in checksum)
            ):
                raise ValueError("An exact viewing copy checksum is required")
            if check_hashes and digest(viewer) != checksum:
                raise ValueError("Viewing copy changed: " + key)
    if not {"T1", "tissues"}.issubset(seen):
        raise ValueError("The native MRI and tissue result are required")
    if (
        descriptor.get("result_kind") == "anatomy"
        and descriptor.get("refinement_verified") is not True
    ):
        raise ValueError("Final refined labels were not verified")
    return True


class JsonLines:
    def __init__(self, limit=65536):
        self.decoder = codecs.getincrementaldecoder("utf-8")("replace")
        self.buffer = ""
        self.limit = limit

    def feed(self, data, *, final=False):
        self.buffer += self.decoder.decode(data, final=final)
        lines = []
        while "\n" in self.buffer:
            line, self.buffer = self.buffer.split("\n", 1)
            lines.append(line[-self.limit :])
        if len(self.buffer) > self.limit:
            self.buffer = self.buffer[-self.limit :]
        if final and self.buffer:
            lines.append(self.buffer)
            self.buffer = ""
        return lines


def progress_event(line):
    try:
        event = json.loads(line)
    except (ValueError, TypeError):
        return None
    if not isinstance(event, dict) or not isinstance(event.get("stage"), str):
        return None
    stage = event["stage"]
    value = None
    if stage == "inference":
        done, total = event.get("windows_completed"), event.get("total_windows")
        if (
            type(done) is int
            and type(total) is int
            and 0 <= done <= total
            and 0 < total <= 20000000
        ):
            return dict(
                stage=stage,
                text=f"GRACE inference: {done:,} of {total:,} windows",
                value=round(10 + 80 * done / total),
            )
    if stage == "ForkNet+":
        plane = event.get("plane")
        group = event.get("group")
        index = event.get("slice")
        if (
            plane in ["Axi", "Cor", "Sag"]
            and type(group) is int
            and 1 <= group <= 4
            and type(index) is int
            and 0 <= index <= 256
        ):
            value = round(
                30
                + 45
                * (
                    (["Axi", "Cor", "Sag"].index(plane) * 4 + (group - 1) + index / 256)
                    / 12
                )
            )
    else:
        value = {
            "LST-AI": 5,
            "Uniform": 15,
            "prepared": 25,
            "measurements": 78,
            "analysis": 85,
            "review": 90,
            "anatomical_candidates": 92,
            "preparing_model_grid": 5,
            "checkpoint_loaded": 10,
            "building_review": 95,
        }.get(stage)
    return dict(
        stage=stage,
        text=str(event.get("detail", stage)).replace("_", " ")[:500],
        value=value,
    )


def worker_result(text):
    records = [
        line[len(RESULT_PREFIX) :]
        for line in text.splitlines()
        if line.startswith(RESULT_PREFIX)
    ]
    if len(records) != 1:
        raise ValueError(
            "The worker did not return exactly one marked result record. Open Details and diagnostics; this job was not accepted as complete."
        )
    try:
        record = json.loads(records[0])
    except (TypeError, ValueError) as error:
        raise ValueError(
            "The worker returned an incomplete marked result record"
        ) from error
    if (
        not isinstance(record, dict)
        or record.get("format") != RESULT_FORMAT
        or not isinstance(record.get("result"), dict)
    ):
        raise ValueError("The worker returned an invalid marked result record")
    return record["result"]
