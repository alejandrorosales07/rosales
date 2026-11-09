"""Run inside Slicer; use separate Python or an installed WSL Python environment."""

from pathlib import Path
import datetime, hashlib, importlib.util, json, os, posixpath, uuid
import qt, slicer


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(root):
    root = Path(root).resolve()
    if (root / "regions.json").is_file():
        r = json.loads((root / "regions.json").read_text())
        if r.get("status") != "complete":
            raise ValueError("Region analysis incomplete")
        for name, h in r["sha256"].items():
            p = root / name
            if not p.resolve().is_relative_to(root) or not p.is_file() or sha(p) != h:
                raise ValueError("Changed region file: " + name)
        review = root / "review"
        m = json.loads((review / "review.json").read_text())
        for name, h in m["sha256"].items():
            p = review / name
            if not p.resolve().is_relative_to(review) or sha(p) != h:
                raise ValueError("Changed region review file: " + name)
        return r
    r = json.loads((root / "pipeline.json").read_text())
    if r.get("status") != "complete":
        raise ValueError("Pipeline incomplete")
    for name, h in r["sha256"].items():
        p = root / name
        if not p.resolve().is_relative_to(root) or not p.is_file() or sha(p) != h:
            raise ValueError("Changed pipeline file: " + name)
    review = root / "review"
    m = json.loads((review / "review.json").read_text())
    if m["pipeline_manifest_sha256"] != sha(root / "pipeline.json"):
        raise ValueError("Review refers to a different pipeline")
    for name, h in m["sha256"].items():
        p = review / name
        if not p.resolve().is_relative_to(review) or sha(p) != h:
            raise ValueError("Changed review file: " + name)
    if (root / "regional/regions.json").is_file():
        regional = verify(root / "regional")
        if regional["settings"]["source_manifest_sha256"] != sha(
            root / "pipeline.json"
        ):
            raise ValueError("Regions refer to a different pipeline")
        r["regional_quality"] = regional["quality"]
    return r


class PipelinePanel:
    def __init__(self, parent=None, mode="pipeline"):
        self.mode = mode
        window = parent if parent is not None else slicer.util.mainWindow()
        self.dock = qt.QDockWidget(
            "Auto Uniform: "
            + (
                "add anatomical regions"
                if mode == "regions"
                else "tissue, FLAIR and regions"
            ),
            window,
        )
        widget = qt.QWidget()
        layout = qt.QVBoxLayout(widget)
        scroll = qt.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(widget)
        self.dock.setWidget(scroll)
        note = qt.QLabel(
            "Add anatomical regions and regional measurements to an existing extracted participant review."
            if mode == "regions"
            else "Whole-head Uniform → tissues → optional FLAIR/LST → optional anatomical regions and reports."
        )
        note.wordWrap = True
        layout.addWidget(note)
        self.wsl = qt.QCheckBox(
            "Run Python through WSL (Windows + Linux LST environment)"
        )
        self.wsl.checked = os.name == "nt"
        layout.addWidget(self.wsl)
        row = qt.QHBoxLayout()
        row.addWidget(qt.QLabel("WSL distribution"))
        self.distribution = qt.QLineEdit("Ubuntu")
        row.addWidget(self.distribution)
        layout.addLayout(row)
        self.fields = {}
        fields = [("python", "Installed workbench Python executable")]
        fields += (
            [("case", "Existing extracted participant folder")]
            if mode == "regions"
            else [
                ("t1", "T1 MRI"),
                ("t2", "T2 MRI (same person)"),
                ("flair", "FLAIR MRI (optional; same person)"),
            ]
        )
        fields += [
            (
                "regions_python",
                "Region inference Python"
                + (
                    " (required)"
                    if mode == "regions"
                    else " (optional; enables anatomical regions)"
                ),
            )
        ]
        if mode == "pipeline":
            fields += [
                (
                    "regions_cache",
                    "Region model cache (optional; default: cache root/regions)",
                )
            ]
        fields += [
            (
                "cache",
                "Region model cache folder"
                if mode == "regions"
                else "Downloaded model cache root",
            ),
            ("output", "New result folder"),
        ]
        for key, title in fields:
            layout.addWidget(qt.QLabel(title))
            row = qt.QHBoxLayout()
            field = qt.QLineEdit()
            button = qt.QPushButton("Browse")
            row.addWidget(field)
            row.addWidget(button)
            layout.addLayout(row)
            self.fields[key] = field
            button.connect("clicked()", lambda key=key: self.browse(key))
        self.fields["python"].setPlaceholderText(
            "/path/to/venv/bin/python (WSL) or native python executable"
        )
        self.fields["regions_python"].setPlaceholderText(
            "/path/to/region-environment/bin/python"
        )
        row = qt.QHBoxLayout()
        self.name = qt.QLineEdit("Head")
        if mode == "pipeline":
            row.addWidget(qt.QLabel("Case name"))
            row.addWidget(self.name)
        row.addWidget(qt.QLabel("Threads"))
        self.threads = qt.QSpinBox()
        self.threads.setRange(1, 16)
        self.threads.value = 4
        row.addWidget(self.threads)
        layout.addLayout(row)
        self.status = qt.QLabel(
            "Choose an existing participant, the installed environments and region cache."
            if mode == "regions"
            else "Choose scans, the installed environment and model cache."
        )
        self.status.wordWrap = True
        layout.addWidget(self.status)
        self.progress = qt.QProgressBar()
        layout.addWidget(self.progress)
        row = qt.QHBoxLayout()
        self.run_button = qt.QPushButton(
            "Add anatomical regions" if mode == "regions" else "Run pipeline"
        )
        self.cancel_button = qt.QPushButton("Stop run")
        self.open_button = qt.QPushButton("Open verified result")
        for b in [self.run_button, self.cancel_button, self.open_button]:
            row.addWidget(b)
        layout.addLayout(row)
        self.cancel_button.enabled = False
        self.open_button.enabled = False
        if mode == "pipeline":
            existing = qt.QPushButton("Add regions to an existing participant")
            layout.addWidget(existing)
            existing.connect("clicked()", lambda: show_panel("regions"))
        self.log = qt.QPlainTextEdit()
        self.log.readOnly = True
        self.log.setMaximumBlockCount(1500)
        self.log.setMinimumHeight(130)
        layout.addWidget(self.log)
        self.process = qt.QProcess(widget)
        env = qt.QProcessEnvironment()
        for key, value in slicer.util.startupEnvironment().items():
            if key not in ["PYTHONHOME", "PYTHONPATH"]:
                env.insert(str(key), str(value))
        env.insert("PYTHONNOUSERSITE", "1")
        self.process.setProcessEnvironment(env)
        self.buffers = {"out": "", "err": ""}
        self.cancelled = False
        self.result_root = None
        self.job = None
        self.cancellers = []
        self.process.connect("readyReadStandardOutput()", lambda: self.read("out"))
        self.process.connect("readyReadStandardError()", lambda: self.read("err"))
        self.process.connect("finished(int,QProcess::ExitStatus)", self.finished)
        self.process.connect("errorOccurred(QProcess::ProcessError)", self.failed)
        self.run_button.connect("clicked()", self.start)
        self.cancel_button.connect("clicked()", self.cancel)
        self.open_button.connect("clicked()", self.open_result)
        window.addDockWidget(qt.Qt.RightDockWidgetArea, self.dock)
        if parent is None:
            self.dock.show()

    def browse(self, key):
        if key in ["cache", "regions_cache", "output", "case"]:
            value = qt.QFileDialog.getExistingDirectory(self.dock, "Choose " + key)
            if value:
                self.fields[key].text = (
                    str(
                        Path(value)
                        / (
                            "AutoUniform_"
                            + datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                        )
                    )
                    if key == "output"
                    else value
                )
        else:
            value = qt.QFileDialog.getOpenFileName(
                self.dock,
                "Choose " + key,
                "",
                "NIfTI (*.nii *.nii.gz)"
                if key in ["t1", "t2", "flair"]
                else "Executable (*)",
            )
            if value:
                self.fields[key].text = value

    def linux_path(self, value):
        if value.startswith("/"):
            return value
        q = qt.QProcess()
        q.setProcessEnvironment(self.process.processEnvironment())
        q.start(
            "wsl.exe",
            [
                "--distribution",
                self.distribution.text.strip(),
                "--exec",
                "wslpath",
                "-a",
                value,
            ],
        )
        if not q.waitForFinished(10000) or q.exitCode() != 0:
            raise ValueError(
                "WSL path conversion failed; check the distribution and path"
            )
        data = q.readAllStandardOutput().data()
        return data.decode("utf-8").strip()

    def command(self):
        raw = {k: v.text.strip() for k, v in self.fields.items()}
        required = (
            ["python", "case", "regions_python", "cache", "output"]
            if self.mode == "regions"
            else ["python", "t1", "t2", "cache", "output"]
        )
        if any(not raw[k] for k in required):
            raise ValueError(
                "Fill the required Python, input, model cache and output paths"
            )
        if self.mode == "regions" and not (
            (Path(raw["case"]) / "review.json").is_file()
            or (Path(raw["case"]) / "pipeline.json").is_file()
        ):
            raise ValueError(
                "Choose an extracted participant review or a completed pipeline folder"
            )
        for key in (
            []
            if self.mode == "regions"
            else ["t1", "t2"] + (["flair"] if raw["flair"] else [])
        ):
            if not Path(raw[key]).is_file():
                raise ValueError("Scan file missing: " + key)
        out = Path(raw["output"]).expanduser().absolute()
        if out.exists():
            raise ValueError("Choose a new output folder")
        name = self.name.text.strip()
        if not name or any(c in name for c in "\r\n\0"):
            raise ValueError("Single-line case name required")
        if self.wsl.checked:
            if not self.distribution.text.strip():
                raise ValueError("Choose a WSL distribution")
            convert = self.linux_path
            program = "wsl.exe"
            prefix = [
                "--distribution",
                self.distribution.text.strip(),
                "--exec",
                raw["python"],
            ]
        else:
            if not Path(raw["python"]).is_file():
                raise ValueError("Python executable missing")
            convert = lambda v: str(Path(v).expanduser().absolute())
            program = convert(raw["python"])
            prefix = []
        cache = convert(raw["cache"])
        token = uuid.uuid4().hex
        control = out.parent / (".auto_uniform_job_" + token + ".json")
        control_external = convert(str(control))
        region_cache = (
            posixpath.join(cache, "regions")
            if self.wsl.checked
            else str(Path(cache) / "regions")
        )
        if raw.get("regions_cache"):
            region_cache = convert(raw["regions_cache"])
        if self.mode == "regions":
            options = [
                "regions",
                "--case",
                convert(raw["case"]),
                "--python",
                convert(raw["regions_python"]),
                "--cache",
                cache,
                "--output",
                convert(str(out)),
                "--threads",
                str(self.threads.value),
            ]
        else:
            options = [
                "pipeline",
                "--t1",
                convert(raw["t1"]),
                "--t2",
                convert(raw["t2"]),
                "--forknet-weights",
                posixpath.join(cache, "forknet")
                if self.wsl.checked
                else str(Path(cache) / "forknet"),
                "--output",
                convert(str(out)),
                "--case-name",
                name,
                "--threads",
                str(self.threads.value),
                "--device",
                "cpu",
            ]
            if raw["flair"]:
                options += [
                    "--flair",
                    convert(raw["flair"]),
                    "--lst-models",
                    posixpath.join(cache, "lst")
                    if self.wsl.checked
                    else str(Path(cache) / "lst"),
                    "--hdbet-models",
                    posixpath.join(cache, "hd-bet")
                    if self.wsl.checked
                    else str(Path(cache) / "hd-bet"),
                ]
            if raw["regions_python"]:
                options += [
                    "--regions-python",
                    convert(raw["regions_python"]),
                    "--regions-cache",
                    region_cache,
                ]
        self.job = dict(
            program=program,
            prefix=prefix,
            control=control,
            external_control=control_external,
            token=token,
        )
        return (
            program,
            [
                *prefix,
                "-u",
                "-m",
                "uniform_tissue_workbench.job",
                "start",
                "--control",
                control_external,
                "--token",
                token,
                *options,
            ],
            out,
        )

    def start(self):
        if self.process.state() != qt.QProcess.NotRunning:
            return
        try:
            program, args, out = self.command()
        except (ValueError, OSError) as e:
            self.status.text = str(e)
            return
        self.result_root = out
        self.cancelled = False
        self.buffers = {"out": "", "err": ""}
        self.progress.setRange(0, 100)
        self.progress.value = 0
        self.log.clear()
        self.run_button.enabled = False
        self.cancel_button.enabled = True
        self.open_button.enabled = False
        self.status.text = (
            "Starting anatomical region analysis..."
            if self.mode == "regions"
            else "Starting pipeline..."
        )
        self.process.setProgram(program)
        self.process.setArguments(args)
        self.process.start()

    def read(self, channel):
        data = (
            self.process.readAllStandardOutput()
            if channel == "out"
            else self.process.readAllStandardError()
        ).data()
        self.buffers[channel] += (
            data.decode("utf-8", errors="replace")
            if isinstance(data, bytes)
            else str(data)
        )
        while "\n" in self.buffers[channel]:
            line, self.buffers[channel] = self.buffers[channel].split("\n", 1)
            self.log.appendPlainText(line)
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if not isinstance(r, dict):
                continue
            if r.get("stage") == "ForkNet+":
                plane = ["Axi", "Cor", "Sag"].index(r["plane"])
                fraction = (plane * 4 + (r["group"] - 1) + r["slice"] / 256) / 12
                self.progress.value = round(40 + 50 * fraction)
                self.status.text = (
                    r["plane"]
                    + " | group "
                    + str(r["group"])
                    + " | slice "
                    + str(r["slice"])
                    + "/256"
                )
            elif r.get("stage"):
                self.status.text = str(r["stage"]).replace("_", " ")
                if r["stage"] == "LST-AI":
                    self.progress.value = 5
                if r["stage"] == "Uniform":
                    self.progress.value = 25
                if r["stage"] == "prepared":
                    self.progress.value = 30
                if r["stage"] == "measurements":
                    self.progress.value = 95
                if r["stage"] == "parcellation":
                    self.progress.setRange(0, 0)
                    self.status.text = "Anatomical regions" + (
                        " | "
                        + r["plane"]
                        + " "
                        + str(r["completed"])
                        + "/"
                        + str(r["total"])
                        if r.get("plane")
                        else ""
                    )
                if r["stage"] in ["analysis", "review"]:
                    self.progress.setRange(0, 100)
                    self.progress.value = 98

    def finished(self, code, status):
        self.read("out")
        self.read("err")
        self.run_button.enabled = True
        self.cancel_button.enabled = False
        self.progress.setRange(0, 100)
        if self.cancelled:
            self.status.text = "Stopped. Completed stages remain available for an identical CLI --resume."
            return
        if code or status != qt.QProcess.NormalExit:
            self.status.text = "Pipeline failed. Inspect the log and status.json."
            return
        try:
            report = verify(self.result_root)
        except (ValueError, OSError) as e:
            self.status.text = "Verification failed: " + str(e)
            return
        self.progress.setRange(0, 100)
        self.progress.value = 100
        self.open_button.enabled = True
        self.status.text = "Complete. Open the verified result for anatomical review."
        if "quality" in report.get("artifacts", {}):
            quality = json.loads(
                (self.result_root / report["artifacts"]["quality"]).read_text()
            )
            if quality["flags"]:
                self.status.text = "Processing complete. Review flags: " + ", ".join(
                    f["code"].replace("_", " ") for f in quality["flags"]
                )
        if report.get("quality", {}).get("flags") or report.get(
            "regional_quality", {}
        ).get("flags"):
            self.status.text = (
                "Processing complete. Region / tissue disagreement requires review."
            )
        if self.job:
            self.job["control"].unlink(missing_ok=True)

    def failed(self, error):
        if error == qt.QProcess.FailedToStart:
            self.run_button.enabled = True
            self.cancel_button.enabled = False
            self.status.text = (
                "Python or WSL did not start. Check the environment path."
            )

    def stop_job(self, job, force=False):
        if not job["control"].exists():
            return
        q = qt.QProcess(self.dock)
        q.setProcessEnvironment(self.process.processEnvironment())
        args = [
            *job["prefix"],
            "-m",
            "uniform_tissue_workbench.job",
            "cancel",
            "--control",
            job["external_control"],
            "--token",
            job["token"],
        ]
        if force:
            args += ["--force"]
        self.cancellers.append(q)
        q.start(job["program"], args)

    def cancel(self):
        if self.process.state() == qt.QProcess.NotRunning:
            return
        self.cancelled = True
        self.cancel_button.enabled = False
        self.status.text = "Stopping pipeline and its workers..."
        job = self.job.copy()
        self.stop_job(job)
        # Token + process identity prevent a delayed cancellation affecting a new run.
        qt.QTimer.singleShot(5000, lambda: self.stop_job(job, True))

    def open_result(self):
        try:
            verify(self.result_root)
            root = (
                self.result_root / "regional"
                if (self.result_root / "regional/regions.json").is_file()
                else self.result_root
            )
            review = root / "review"
            path = review / (
                "Open_Regions_in_Slicer.py"
                if (root / "regions.json").is_file()
                else "Open_in_Slicer.py"
            )
            spec = importlib.util.spec_from_file_location("_au_pipeline_loaded", path)
            m = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(m)
            state = m.load_review(review)
            m.controls(state)
            if not hasattr(slicer, "autoUniformPipelineReviews"):
                slicer.autoUniformPipelineReviews = []
            slicer.autoUniformPipelineReviews.append(state)
            self.status.text = "Result loaded. Review predictions and registration."
        except (ValueError, OSError, RuntimeError) as e:
            self.status.text = str(e)


def show_panel(mode="pipeline"):
    panel = PipelinePanel(mode=mode)
    if not hasattr(slicer, "autoUniformPipelinePanels"):
        slicer.autoUniformPipelinePanels = []
    slicer.autoUniformPipelinePanels.append(panel)
    return panel


if __name__ == "__main__":
    show_panel()
