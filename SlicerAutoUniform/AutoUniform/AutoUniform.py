"""One participant workflow for 3D Slicer 5.12: analyze, verify, inspect."""

from pathlib import Path
import codecs, importlib.util, json, os, posixpath, tempfile, uuid
import qt, ctk, slicer
from slicer.ScriptedLoadableModule import (
    ScriptedLoadableModule,
    ScriptedLoadableModuleWidget,
)
from AutoUniformLib import workflow as w
from AutoUniformLib import experience as x
from AutoUniformLib import diagnostics as d
from AutoUniformLib.assistant import AssistantMixin
from AutoUniformLib.research_tools import ResearchMixin

ROOT = Path(__file__).resolve().parent
d.enable()


class AutoUniform(ScriptedLoadableModule):
    def __init__(self, parent):
        super().__init__(parent)
        self.parent.title = x.APP_NAME
        self.parent.categories = ["Segmentation"]
        self.parent.dependencies = []
        self.parent.contributors = ["Alejandro Rosales"]
        self.parent.helpText = "Select T1/T2 and optional FLAIR, run processing, and inspect a verified result. See the included desktop guide."
        self.parent.acknowledgementText = "Uses 3D Slicer, ForkNet+, LST-AI, HD-BET and FastSurfer. Original scans and masks remain preserved."
        self.parent.icon = qt.QIcon(str(ROOT / "Resources/Icons/AutoUniform.svg"))


def label(text):
    widget = qt.QLabel(text)
    widget.wordWrap = True
    widget.setTextFormat(qt.Qt.PlainText)
    return widget


def last_result(text):
    return w.worker_result(text)


class AutoUniformWidget(ResearchMixin, AssistantMixin, ScriptedLoadableModuleWidget):
    def setup(self):
        d.record("Module setup started")
        super().setup()
        self.temp = tempfile.TemporaryDirectory(prefix="AutoUniformDesktop-")
        self.project = None
        self.run_record = None
        self.review_root = None
        self.descriptor = None
        self.viewer = None
        self._closed = False
        self._closing = False
        self.operation = None
        self.completed_callback = None
        self.cancelled = False
        self.cancel_pending = False
        self.stdout = ""
        self.parsers = {}
        self.job = None
        self.cancellers = []
        self.setup_queue = []
        self.process = qt.QProcess(self.parent)
        env = qt.QProcessEnvironment()
        for key, value in slicer.util.startupEnvironment().items():
            if key not in ["PYTHONHOME", "PYTHONPATH"]:
                env.insert(str(key), str(value))
        env.insert("PYTHONNOUSERSITE", "1")
        env.insert("PIP_DISABLE_PIP_VERSION_CHECK", "1")
        self.process.setProcessEnvironment(env)
        self.process.connect("readyReadStandardOutput()", lambda: self._read("out"))
        self.process.connect("readyReadStandardError()", lambda: self._read("err"))
        self.process.connect("finished(int,QProcess::ExitStatus)", self._finished)
        self.process.connect(
            "errorOccurred(QProcess::ProcessError)", self._process_error
        )
        from AutoUniformLib.interface import build_interface

        build_interface(self)
        slicer.app.connect("aboutToQuit()", self._shutdown)
        self._load_settings()
        self._init_assistant()
        self._history()
        self._idle()
        d.record("Module setup completed")

    def _field(self, layout, title, key, *, directory=False, browse=True):
        layout.addWidget(qt.QLabel(title))
        row = qt.QHBoxLayout()
        field = qt.QLineEdit()
        row.addWidget(field)
        if browse:
            button = qt.QPushButton("Browse")
            row.addWidget(button)

            def choose():
                value = (
                    qt.QFileDialog.getExistingDirectory(self.parent, "Choose " + title)
                    if directory
                    else qt.QFileDialog.getOpenFileName(
                        self.parent, "Choose " + title, "", "NIfTI (*.nii *.nii.gz)"
                    )
                )
                if value:
                    if key == "project":
                        self.project_auto = False
                    field.text = str(value)

            button.connect("clicked()", choose)
        layout.addLayout(row)
        return field

    def config(self):
        return {
            **{k: str(v.text).strip() for k, v in self.settings.items()},
            "wsl": self.mode.currentIndex == 1,
            "backend_version": getattr(self, "backend_version", ""),
            "grace_backend_version": getattr(self, "grace_backend_version", ""),
        }

    def _save_settings(self):
        qt.QSettings().setValue(
            "AutoUniform/Desktop/runtime", json.dumps(self.config())
        )

    def _load_settings(self):
        try:
            r = json.loads(
                str(qt.QSettings().value("AutoUniform/Desktop/runtime", "{}"))
            )
        except ValueError:
            r = {}
        self.backend_version = r.get("backend_version", "")
        self.grace_backend_version = r.get("grace_backend_version", "")
        for key, field in self.settings.items():
            if isinstance(r.get(key), str):
                field.text = r[key]
        if type(r.get("wsl")) is bool:
            self.mode.setCurrentIndex(1 if r["wsl"] else 0)

    def mapped(self, path):
        value = str(path)
        if not self.config()["wsl"]:
            return str(Path(value).expanduser().absolute())
        if value.startswith("/"):
            return value
        p = qt.QProcess()
        p.setProcessEnvironment(self.process.processEnvironment())
        p.start(
            self._wsl_program(),
            x.wsl_arguments(self.config()["distribution"], ["wslpath", "-a", value]),
        )
        if not p.waitForFinished(30000) or p.exitCode() != 0:
            detail = x.decode_process_text(
                bytes(p.readAllStandardError().data())
                + bytes(p.readAllStandardOutput().data())
            )
            self.log.appendPlainText(detail)
            raise ValueError(
                "Ubuntu could not open this location. Use Check computer in Setup. "
                + detail
            )
        return bytes(p.readAllStandardOutput().data()).decode("utf-8").strip()

    def invocation(self, python, args):
        python = w.argument(python)
        args = w.desktop_arguments(args)
        return (
            (
                self._wsl_program(),
                x.wsl_arguments(self.config()["distribution"], [python, *args]),
            )
            if self.config()["wsl"]
            else (python, args)
        )

    def verify_bundle(self):
        root = ROOT / "Resources/Backend"
        record = w.read_json(root / "bundle.json")
        for name, expected in record["files"].items():
            if w.digest(w.relative_path(root, name, must_exist=True)) != expected:
                raise ValueError("Installed desktop payload changed: " + name)
        return root, record

    def _worker(self, python, args, operation, callback, *, control=None, token=None):
        if self.process.state() != qt.QProcess.NotRunning or self.cancel_pending:
            raise RuntimeError("A desktop task is already running")
        d.record("Task starting", operation)
        root, _ = self.verify_bundle()
        token = token or uuid.uuid4().hex
        control = Path(control) if control else Path(self.temp.name) / (token + ".json")
        bootstrap = self.mapped(root / "desktop_bootstrap.py")
        remote_control = self.mapped(control)
        # The private protocol belongs to the inner workbench command. Applying
        # it after start-external wrapping misses that command's -m prefix.
        args = w.desktop_arguments(args)
        version_guard = (
            ["--workbench-version", x.APP_VERSION]
            if args[:2] == ["-m", "uniform_tissue_workbench"]
            else []
        )
        program, arguments = self.invocation(
            python,
            [
                "-u",
                bootstrap,
                "start-external",
                "--control",
                remote_control,
                "--token",
                token,
                *version_guard,
                "--",
                python,
                *args,
            ],
        )
        self.job = dict(
            python=python,
            bootstrap=bootstrap,
            control=control,
            remote_control=remote_control,
            token=token,
            wsl=self.config()["wsl"],
            distribution=self.config()["distribution"],
        )
        self.operation = operation
        self.completed_callback = callback
        self.cancelled = False
        self.stdout = ""
        self.job_log = ""
        self.stdout_decoder = codecs.getincrementaldecoder("utf-8")("replace")
        self.parsers = {k: w.JsonLines() for k in ["out", "err"]}
        self.progress.setRange(0, 0)
        self.status.text = operation
        self._busy(True)
        self.status.setStyleSheet("")
        self.started_at = __import__("time").monotonic()
        self.elapsed.text = "Working…"
        self.process.setProgram(program)
        self.process.setArguments(arguments)
        self.process.start()

    def _read(self, channel, final=False):
        data = bytes(
            (
                self.process.readAllStandardOutput()
                if channel == "out"
                else self.process.readAllStandardError()
            ).data()
        )
        if channel == "out":
            self.stdout = (self.stdout + self.stdout_decoder.decode(data, final=final))[
                -4 * 1024 * 1024 :
            ]
        parser = self.parsers.get(channel)
        if parser:
            for line in parser.feed(data, final=final):
                self.log.appendPlainText(line)
                self.job_log = (self.job_log + "\n" + line)[-16000:]
                event = w.progress_event(line)
                if event:
                    self.status.text = {
                        "ForkNet+": "Segmenting head tissues",
                        "LST-AI": "Finding lesion candidates in FLAIR",
                        "Uniform": "Identifying the head",
                        "prepared": "Preparing MRI scans",
                        "measurements": "Measuring tissue volumes",
                        "analysis": "Checking results",
                        "review": "Preparing result views",
                        "anatomical_candidates": "Checking anatomical tissue consistency",
                    }.get(event["stage"], event["text"])
                    if event["value"] is not None:
                        self.progress.setRange(0, 100)
                        self.progress.value = event["value"]

    def _finished(self, code, status):
        self._read("out", True)
        self._read("err", True)
        callback = self.completed_callback
        self.completed_callback = None
        self.operation = None
        self.started_at = None
        self.elapsed.text = ""
        if self.cancelled:
            if (
                self.project
                and self.run_record
                and self.run_record["state"] != "complete"
            ):
                self.run_record = self.project.update(
                    self.run_record["id"],
                    "interrupted" if self._closing else "cancelled",
                    message="Desktop application closed"
                    if self._closing
                    else "Stopped in desktop application",
                )
            self.status.text = "Stopped. Saved stages are retained for resume."
            self._idle()
            return
        if code or status != qt.QProcess.NormalExit:
            self._error(
                f"Processing failed. Saved stages remain available. exit_code={code}\n"
                + self.job_log
            )
            return
        self._busy(False)
        try:
            if callback:
                callback(self.stdout)
        except Exception as error:
            self._error(str(error))

    def _process_error(self, error):
        if error == qt.QProcess.FailedToStart:
            self.completed_callback = None
            self._error(
                "The selected Python or WSL did not start. Open Setup and check the configuration."
            )

    def _error(self, message):
        d.record("Task error", message)
        title, action = x.readable_failure(message, self.operation or "")
        self.status.text = title + ". " + action
        self.log.appendPlainText(message)
        self.logs_box.collapsed = False
        if "AUTO_UNIFORM_RUNTIME_MISMATCH_V1" in message:
            self.tabs.setCurrentWidget(self.setup_page)
            self.full_setup_verified = False
            self.refresh_setup_checklist()
            self.setup_action.setFocus()
        self.progress.setRange(0, 100)
        self.progress.value = 0
        self.elapsed.text = ""
        if (
            self.project
            and self.run_record
            and self.run_record["state"] in ["running", "verifying"]
        ):
            try:
                self.run_record = self.project.update(
                    self.run_record["id"], "failed", message=message
                )
            except Exception:
                pass
        self._idle()

    def _busy(self, value):
        for widget in [
            self.analyze,
            self.resume,
            self.reopen,
            self.recover,
            self.open_project_button,
            self.open_result_button,
            self.open_folder_button,
            self.new_analysis,
            self.open_recent_button,
            self.install_review,
            self.install_full,
            self.check_setup,
            self.check_computer,
            self.setup_action,
            self.install_ubuntu,
            self.prepare_python,
            self.open_ubuntu,
            *self.research_buttons,
        ]:
            widget.enabled = not value
        for widget in [
            *self.fields.values(),
            *self.settings.values(),
            self.mode,
            self.setup_goal,
            self.regions,
            self.threads,
            self.device,
            self.history,
        ]:
            widget.enabled = not value
        self.stop.enabled = value

    def _idle(self):
        busy = (
            self.process.state() != qt.QProcess.NotRunning
            or self.probe.state() != qt.QProcess.NotRunning
            or self.cancel_pending
        )
        self._busy(busy)
        if not busy and self.progress.maximum == 0:
            self.progress.setRange(0, 100)
            self.progress.value = 0
        self._history()
        self.research_open.enabled = not busy and bool(
            getattr(self, "research_record", None)
        )
        self.research_show.enabled = (
            not busy
            and bool(getattr(self, "research_record", None))
            and self.viewer is not None
        )

    def _history(self):
        previous = (
            self.history_ids[self.history.currentIndex]
            if hasattr(self, "history_ids")
            and 0 <= self.history.currentIndex < len(self.history_ids)
            else None
        )
        self.history.blockSignals(True)
        self.history.clear()
        self.history_ids = []
        if self.project:
            for run in reversed(self.project.read()["runs"]):
                self.history.addItem(
                    run["created_utc"][:19].replace("T", " ") + " · " + run["state"]
                )
                self.history_ids.append(run["id"])
        if previous in self.history_ids:
            self.history.setCurrentIndex(self.history_ids.index(previous))
        self.history.blockSignals(False)
        self._history_actions()

    def _history_actions(self, *unused):
        available = (
            self.process.state() == qt.QProcess.NotRunning
            and self.probe.state() == qt.QProcess.NotRunning
            and not self.cancel_pending
        )
        run = (
            self._selected_run()
            if self.project and self.history_ids and self.history.currentIndex >= 0
            else None
        )
        self.resume.enabled = (
            available
            and run is not None
            and run["state"] in ["failed", "cancelled", "interrupted"]
        )
        self.reopen.enabled = (
            available and run is not None and run["state"] in ["complete", "verifying"]
        )
        self.recover.enabled = (
            available and run is not None and run["state"] in ["running", "verifying"]
        )
        self.save_notes.enabled = available and bool(
            self.project
            and self.run_record
            and self.run_record["state"] == "complete"
            and self.review_root
            == w.relative_path(self.project.root, self.run_record["directory"])
        )
        self.notes.enabled = self.save_notes.enabled
        self.refresh_setup_checklist()

    def setup_runtime(self, full):
        try:
            if not self.computer_ready:
                self.tabs.setCurrentWidget(self.setup_page)
                self.detect_computer(on_ready=lambda: self.setup_runtime(full))
                return
            bundle, metadata = self.verify_bundle()
            base = w.argument(self.config()["base_python"])
            remote = self.mapped(bundle)
            self.setup_full = full
            if full:
                self.full_setup_verified = False
            code = w.python_probe_code()

            def discovered(text):
                info = last_result(text)
                if info["version"] != [3, 12] or info["platform"] != "linux":
                    raise ValueError(
                        "Setup requires Linux/WSL with Python 3.12. Install or select that Python first."
                    )
                home = info["home"]
                runtime = x.environment_directory(
                    self.config()["python"],
                    posixpath.join(
                        home,
                        ".venvs",
                        "auto_uniform" if full else "auto_uniform_review",
                    ),
                )
                region = x.environment_directory(
                    self.config()["regions_python"],
                    posixpath.join(home, ".venvs", "auto_uniform_regions"),
                )
                cache = self.config()["cache"] or posixpath.join(
                    home, ".cache/auto-uniform/models/pipeline"
                )
                self.settings["python"].text = runtime + "/bin/python"
                self.settings["cache"].text = cache
                wheel = remote + "/" + metadata["wheel"]
                self.setup_queue = []
                if full:
                    region_cache = self.config()["regions_cache"] or cache + "/regions"
                    self.settings["regions_python"].text = region + "/bin/python"
                    self.settings["regions_cache"].text = region_cache
                    self.setup_queue = [
                        (
                            base,
                            [
                                remote + "/install_pipeline.py",
                                "--environment",
                                runtime,
                                "--cache",
                                cache,
                                "--workbench-wheel",
                                wheel,
                            ],
                            "Installing tissue and FLAIR tools",
                        ),
                        (
                            base,
                            [
                                remote + "/install_regions.py",
                                "--environment",
                                region,
                                "--cache",
                                region_cache,
                                "--workbench-wheel",
                                wheel,
                            ],
                            "Installing anatomical-region tools",
                        ),
                    ]
                else:
                    self.setup_queue = [
                        (
                            base,
                            [
                                remote + "/install_review.py",
                                "--environment",
                                runtime,
                                "--workbench-wheel",
                                wheel,
                            ],
                            "Installing review tools",
                        )
                    ]
                self._save_settings()
                self._next_setup()

            self._worker(base, ["-c", code], "Checking Python 3.12", discovered)
        except Exception as error:
            self._error(str(error))

    def _next_setup(self, *unused):
        if not self.setup_queue:
            self.backend_version = x.APP_VERSION
            self._save_settings()
            self.setup_status.text = (
                "Setup finished. Your existing settings and model cache are retained."
            )
            self.status.text = (
                "Analysis tools installed. Verifying the selected setup…"
                if self.setup_full
                else "Viewer ready. Open a saved result from Start."
            )
            self.home_readiness.text = (
                "Viewer ready"
                if not self.setup_full
                else "Viewer and full analysis tools installed"
            )
            self._idle()
            self.refresh_setup_checklist()
            if self.setup_full:
                self.check_runtime()
                return
            callback = self.pending_action
            self.pending_action = None
            if callback:
                qt.QTimer.singleShot(0, callback)
            return
        python, args, title = self.setup_queue.pop(0)
        self._worker(python, args, title, self._next_setup)

    def check_runtime(self):
        try:
            config = self.config()
            args = [
                "-m",
                "uniform_tissue_workbench",
                "desktop-check",
                "--cache",
                w.argument(config["cache"]),
            ]
            if self.regions.checked:
                args += [
                    "--regions-python",
                    w.argument(config["regions_python"]),
                    "--regions-cache",
                    w.argument(config["regions_cache"]),
                ]
            if str(self.fields["flair"].text).strip():
                args += ["--flair"]

            def checked(text):
                r = last_result(text)
                if r.get("format") != w.PROTOCOL or r.get("status") != "ready":
                    raise ValueError("Processing setup did not pass verification")
                self._resource_report(r)
                self._save_settings()
                self.setup_status.text = (
                    "Processing environments and requested models verified."
                )
                self.full_setup_verified = True
                self.refresh_setup_checklist()
                self.status.text = "Setup verified."
                self.progress.setRange(0, 100)
                self.progress.value = 100

            self._worker(
                w.argument(config["python"]), args, "Checking processing setup", checked
            )
        except Exception as error:
            self._error(str(error))

    def start_analysis(self, resume=False):
        try:
            if not resume:
                for key, title in [
                    ("t1", "T1 scan"),
                    ("t2", "T2 scan"),
                    ("name", "Participant name"),
                ]:
                    if not str(self.fields[key].text).strip():
                        self.tabs.setCurrentWidget(self.participant)
                        self.status.text = (
                            "Choose "
                            + title
                            + " in Participant before starting analysis."
                        )
                        self.fields[key].setFocus()
                        return
            if (
                not self.config()["python"]
                or not self.config()["cache"]
                or (self.regions.checked and not self.config()["regions_python"])
            ):
                self.tabs.setCurrentWidget(self.setup_page)
                self.setup_goal.setCurrentIndex(1)
                self.status.text = "Use Prepare and check analysis tools, then return to Analyze participant."
                return
            if resume:
                run = self._selected_run()
                if run["state"] not in ["failed", "cancelled", "interrupted"]:
                    raise ValueError(
                        "Select a stopped, failed or interrupted run to resume"
                    )
                options = w.validate_options(run["options"], check_files=True)
            else:
                options = w.validate_options(
                    dict(
                        name=str(self.fields["name"].text).strip(),
                        t1=str(self.fields["t1"].text).strip(),
                        t2=str(self.fields["t2"].text).strip(),
                        flair=str(self.fields["flair"].text).strip(),
                        regions=bool(self.regions.checked),
                        threads=int(self.threads.value),
                        device="cuda" if self.device.currentIndex else "cpu",
                    ),
                    check_files=True,
                )
                project = w.ProjectStore(
                    w.argument(str(self.fields["project"].text).strip())
                )
                project.create(options["name"])
                self.project = project
                self.run_record = None
                run = None
            config = self.config()
            args = [
                "-m",
                "uniform_tissue_workbench",
                "desktop-check",
                "--cache",
                w.argument(config["cache"]),
            ]
            if options["regions"]:
                args += [
                    "--regions-python",
                    w.argument(config["regions_python"]),
                    "--regions-cache",
                    w.argument(config["regions_cache"] or config["cache"] + "/regions"),
                ]
            if options["flair"]:
                args += ["--flair"]
            args += ["--output-directory", self.mapped(self.project.root)]

            def ready(text):
                r = last_result(text)
                if r.get("format") != w.PROTOCOL or r.get("status") != "ready":
                    raise ValueError("Processing setup did not pass verification")
                self._resource_report(r)
                self.run_record = (
                    self.project.resume(run["id"])
                    if resume
                    else self.project.begin(options)
                )
                remote = dict(options)
                for key in ["t1", "t2"] + (["flair"] if options["flair"] else []):
                    remote[key] = self.mapped(options[key])
                root = w.relative_path(self.project.root, self.run_record["directory"])
                control = w.relative_path(self.project.root, self.run_record["control"])
                command = w.pipeline_arguments(
                    remote, config, self.mapped(root), resume=resume
                )
                self._save_settings()
                self._worker(
                    config["python"],
                    ["-m", "uniform_tissue_workbench", *command],
                    "Analyzing participant",
                    lambda unused: self._inspect_run(root),
                    control=control,
                    token=self.run_record["token"],
                )

            self._worker(
                w.argument(config["python"]), args, "Checking inputs and models", ready
            )
        except Exception as error:
            self._error(str(error))

    def _resource_report(self, result):
        resources = result.get("resources", {})
        self.log.appendPlainText("Resource preflight: " + json.dumps(resources))
        for warning in resources.get("warnings", []):
            self.log.appendPlainText("Resource warning: " + warning)
        if resources.get("warnings"):
            self.logs_box.collapsed = False

    def _selected_run(self):
        if not self.project or not self.history_ids:
            raise ValueError("Open a project and select a saved run")
        identifier = self.history_ids[self.history.currentIndex]
        return next(r for r in self.project.read()["runs"] if r["id"] == identifier)

    def _inspect_run(self, root):
        self.run_record = self.project.update(self.run_record["id"], "verifying")
        output = w.relative_path(self.project.root, self.run_record["descriptor"])
        self.inspect_result(
            root,
            output,
            require_refined=self.run_record["options"]["regions"],
            project_run=True,
        )

    def inspect_result(self, root, output, *, require_refined=False, project_run=False):
        config = self.config()
        args = [
            "-m",
            "uniform_tissue_workbench",
            "desktop-inspect",
            "--case",
            self.mapped(root),
            "--output",
            self.mapped(output),
        ]
        if require_refined:
            args += ["--require-refined"]

        def verified(text):
            result = last_result(text)
            if (
                result.get("format") != w.PROTOCOL
                or result.get("status") != "verified"
                or w.digest(output) != result.get("descriptor_sha256")
            ):
                raise ValueError(
                    "The desktop verification record is incomplete or changed"
                )
            descriptor = w.read_json(output)
            w.validate_descriptor(
                root, descriptor, check_hashes=True, cache_directory=Path(output).parent
            )
            if project_run:
                self.run_record = self.project.update(
                    self.run_record["id"],
                    "complete",
                    descriptor_sha256=result["descriptor_sha256"],
                )
                self.notes.plainText = self.run_record.get("notes", "")
            else:
                self.remember_location(self.open_source or root, "result")
            # A renderer failure must never undo successful file verification.
            d.record(
                "Result files verified",
                "Project result committed before viewer loading"
                if project_run
                else "Saved result verified",
            )
            try:
                self.load_descriptor(
                    root, descriptor, cache_directory=Path(output).parent
                )
            except Exception as error:
                d.record("Verified result display failed", str(error))
                self.log.appendPlainText(str(error))
                self.logs_box.collapsed = False
                self.progress.setRange(0, 100)
                self.progress.value = 100
                self.status.text = (
                    "Result files are saved and verified. The viewer could not open them. "
                    + (
                        "Open project to try displaying this run again."
                        if project_run
                        else "Open this saved result again to retry display."
                    )
                )
                self._idle()
                return
            self.progress.setRange(0, 100)
            self.progress.value = 100
            self.status.text = (
                "Verified result loaded. Anatomical review remains required."
            )
            self._idle()

        private = {}
        if project_run and self.run_record["state"] == "verifying":
            private = dict(
                control=w.relative_path(self.project.root, self.run_record["control"]),
                token=self.run_record["token"],
            )
        self._worker(
            w.argument(config["python"]),
            args,
            "Verifying the final result",
            verified,
            **private,
        )

    def open_existing(self, folder=False):
        value = (
            qt.QFileDialog.getExistingDirectory(
                self.parent, "Choose a participant result folder"
            )
            if folder
            else qt.QFileDialog.getOpenFileName(
                self.parent,
                "Open a participant ZIP or result file",
                "",
                "Participant results (*.zip *.json);;All files (*)",
            )
        )
        if value:
            self.open_location(value)

    def open_project(self, value=None):
        value = value or qt.QFileDialog.getOpenFileName(
            self.parent,
            "Open a Rosales project",
            "",
            "Rosales project (AutoUniform.project.json);;JSON (*.json)",
        )
        if not value:
            return
        try:
            self.pending_action = None
            root = Path(value)
            root = root.parent if root.is_file() else root
            self.project_auto = False
            self.name_auto = False
            project = w.ProjectStore(root)
            record = project.read()
            self.project = project
            self.fields["project"].text = str(project.root)
            self.fields["name"].text = record["name"]
            self.run_record = None
            self._history()
            self.project_auto = False
            self.name_auto = False
            self.remember_location(root, "project")
            self.history_box.collapsed = False
            self.tabs.setCurrentWidget(self.participant)
            self.status.text = (
                "Project opened. Select a saved run below to open, resume or recover."
            )
            states = {run["id"]: run["state"] for run in record["runs"]}
            completed = [
                i
                for i, key in enumerate(self.history_ids)
                if states[key] in ["complete", "verifying"]
            ]
            if completed:
                self.history.setCurrentIndex(completed[0])
                self.open_selected()
        except Exception as error:
            self._error(str(error))

    def open_selected(self):
        try:
            run = self._selected_run()
            root = w.relative_path(self.project.root, run["directory"])
            if run["state"] == "verifying":
                self.require_viewer(lambda: self._reopen_verification(run))
                return
            self.run_record = run
            if run["state"] == "complete":
                self.require_viewer(
                    lambda: self.inspect_result(
                        root,
                        w.relative_path(self.project.root, run["descriptor"]),
                        require_refined=run["options"]["regions"],
                        project_run=True,
                    )
                )
            else:
                raise ValueError(
                    "This run is incomplete. Use Resume after its workers have stopped."
                )
        except Exception as error:
            self._error(str(error))

    def _reopen_verification(self, run):
        """Recheck saved output without inference or taking over a live worker."""
        project = self.project
        self.run_record = None
        control = w.relative_path(project.root, run["control"])
        args = [
            "-m",
            "uniform_tissue_workbench",
            "desktop-job-status",
            "--control",
            self.mapped(control),
            "--token",
            run["token"],
        ]

        def checked(text):
            result = last_result(text)
            if (
                result.get("format") != w.PROTOCOL
                or type(result.get("running")) is not bool
            ):
                raise ValueError("Could not verify the saved run worker identity")
            if result["running"]:
                self.status.text = "This result is still being verified by another worker. Wait for it to finish, then open the saved run again."
                self._idle()
                return
            current = next(r for r in project.read()["runs"] if r["id"] == run["id"])
            if current["state"] != "verifying" or current["token"] != run["token"]:
                raise ValueError(
                    "The saved run changed during recovery. Open the project again."
                )
            project.update(
                run["id"],
                "interrupted",
                message="Reopening completed analysis after its verification worker stopped",
            )
            self.run_record = project.update(run["id"], "verifying")
            root = w.relative_path(project.root, self.run_record["directory"])
            self.inspect_result(
                root,
                w.relative_path(project.root, self.run_record["descriptor"]),
                require_refined=self.run_record["options"]["regions"],
                project_run=True,
            )

        self._worker(
            w.argument(self.config()["python"]),
            args,
            "Checking the saved result before reopening",
            checked,
        )

    def recover_selected(self):
        try:
            run = self._selected_run()
            if run["state"] not in ["running", "verifying"]:
                raise ValueError(
                    "Select a run interrupted while processing or verifying"
                )
            project = self.project
            control = w.relative_path(project.root, run["control"])
            self.run_record = None

            def recovered(*unused):
                project.update(
                    run["id"],
                    "interrupted",
                    message="Private workers stopped before recovery",
                )
                self.status.text = (
                    "Run recovered. Its saved stages are available through Resume."
                )
                self._idle()

            if not control.exists():
                recovered()
                return
            bundle, _ = self.verify_bundle()
            python = w.argument(self.config()["python"])
            args = [
                self.mapped(bundle / "desktop_bootstrap.py"),
                "cancel",
                "--control",
                self.mapped(control),
                "--token",
                run["token"],
                "--force",
            ]
            self._worker(python, args, "Recovering the selected run", recovered)
        except Exception as error:
            self._error(str(error))

    def load_descriptor(self, root, descriptor, *, cache_directory=None):
        from AutoUniformLib.viewer import NativeViewer

        # Validate before releasing the old result. Pause rendering and UI
        # callbacks until the old scene is gone and the new scene is complete.
        w.validate_descriptor(
            root, descriptor, check_hashes=True, cache_directory=cache_directory
        )
        combos = [self.modality, self.version, self.tissue, self.queue]
        blocked = [combo.blockSignals(True) for combo in combos]
        self.results.enabled = False
        try:
            with slicer.util.RenderBlocker():
                if self.viewer:
                    self.viewer.close()
                self.viewer = None
                self.review_root = None
                self.descriptor = None
                viewer = NativeViewer(
                    root,
                    descriptor,
                    cache_directory=cache_directory,
                    on_dirty=self._dirty,
                )
                d.record("Viewer loading saved result")
                viewer.load()
                self.viewer = viewer
                self.review_root = Path(root)
                self.descriptor = descriptor
                self._populate_result(root, descriptor, viewer)
                self.tabs.setCurrentWidget(self.results)
                self._display()
                d.record("Viewer saved result loaded")
        finally:
            for combo, previous in zip(combos, blocked):
                combo.blockSignals(previous)
            self.results.enabled = self.viewer is not None

    def _populate_result(self, root, descriptor, viewer):
        self.research_record = None
        self.research_output = None
        self.research_map_names = []
        self.research_maps.clear()
        self.research_open.enabled = False
        self.research_show.enabled = False
        self.research_summary.text = (
            "Research reports are saved under Documents/Rosales/Research."
        )
        self.modality.clear()
        self.version.clear()
        self.tissue.clear()
        self.queue.clear()
        self.modality_keys = [k for k in ["T1", "T2", "FLAIR"] if k in viewer.volumes]
        self.modality.addItems(self.modality_keys)
        self.version_keys = [
            k for k in ["tissues", "previous", "original"] if k in viewer.segmentations
        ]
        self.version.addItems(
            [
                {"tissues": "Revised", "previous": "Previous", "original": "Original"}[
                    k
                ]
                for k in self.version_keys
            ]
        )
        self.tissue_ids = [None] + [r["id"] for r in descriptor["labels"]]
        self.tissue.addItems(
            ["All tissues"]
            + [r["name"].replace("_", " ") for r in descriptor["labels"]]
        )
        self.volumes.setRowCount(len(descriptor["tissues"]))
        for i, row in enumerate(descriptor["tissues"]):
            for j, value in enumerate(
                [
                    row["name"].replace("_", " "),
                    format(row["inside_head_volume_ml"], ".3f"),
                    format(row["inside_head_voxels"], ","),
                    format(row["outside_head_volume_ml"], ".3f"),
                ]
            ):
                self.volumes.setItem(i, j, qt.QTableWidgetItem(value))
        self.volumes.resizeColumnsToContents()
        burden = descriptor["native_LST_candidate_volume_ml"]
        self.burden.text = "LST candidates on native FLAIR: " + (
            format(burden, ".3f") + " mL"
            if burden is not None
            else "unavailable; no supplied FLAIR measurement"
        )
        self.result_heading.text = (
            descriptor["case_name"]
            + " · "
            + (
                "GRACE 11-tissue T1-only prediction"
                if descriptor["result_kind"] == "grace"
                else "refined tissue review"
                if descriptor["refinement_verified"]
                else "original predictions"
            )
            + " · no added mask smoothing"
        )
        self.queue_items = []
        asset = next((a for a in descriptor["assets"] if a["key"] == "queue"), None)
        if asset:
            queue = w.read_json(w.relative_path(root, asset["path"], must_exist=True))
            self.queue_items = queue["items"]
            for item in self.queue_items:
                self.queue.addItem(
                    str(item["review_order"])
                    + " · tissue "
                    + str(item["review_identity_id"])
                    + " · "
                    + str(item["voxels"])
                    + " voxels"
                )
        for key, check in self.overlay_checks.items():
            check.enabled = (
                key == "surface"
                or key in viewer.segmentations
                or key == "regions"
                and "regions" in viewer.volumes
            )

    def _display(self, *unused):
        if (
            not self.viewer
            or self.modality.currentIndex < 0
            or self.version.currentIndex < 0
            or self.tissue.currentIndex < 0
        ):
            return
        try:
            self.viewer.display(
                self.modality_keys[self.modality.currentIndex],
                self.version_keys[self.version.currentIndex],
                self.tissue_ids[self.tissue.currentIndex],
                {k: bool(v.checked) for k, v in self.overlay_checks.items()},
                opacity=self.tissue_opacity.value / 100.0,
                surface_opacity=self.surface_opacity.value / 100.0,
                smooth_surface=bool(self.smooth_surface.checked),
            )
        except Exception as error:
            self.status.text = str(error)

    def _isolate(self, row, column):
        if self.descriptor and 0 <= row < len(self.descriptor["tissues"]):
            self.tissue.setCurrentIndex(
                self.tissue_ids.index(self.descriptor["tissues"][row]["id"])
            )

    def move_queue(self, step):
        if self.queue_items:
            self.queue.setCurrentIndex(
                (self.queue.currentIndex + step) % len(self.queue_items)
            )

    def _jump_queue(self, index):
        if (
            self.viewer
            and hasattr(self, "queue_items")
            and 0 <= index < len(self.queue_items)
        ):
            self.viewer.jump(self.queue_items[index]["representative_RAS_mm"])

    def _dirty(self):
        self.status.text = "Segmentation changed in this session. Measurements describe the saved verified version. Original files are unchanged."

    def save_project_notes(self):
        try:
            if not self.project or not self.run_record:
                raise ValueError("Open a saved project run to attach review notes")
            self.project.notes(self.run_record["id"], str(self.notes.plainText))
            self.status.text = (
                "Project notes saved. Notes do not edit or certify tissue labels."
            )
        except Exception as error:
            self._error(str(error))

    def cancel(self):
        if (
            self.probe.state() != qt.QProcess.NotRunning
            and self.process.state() == qt.QProcess.NotRunning
        ):
            self.probe_callback = None
            self.probe_timeout.stop()
            self.probe.kill()
            self.status.text = "Computer check stopped."
            return
        if not self.job or self.process.state() == qt.QProcess.NotRunning:
            return
        self.cancelled = True
        self.cancel_pending = True
        self.stop.enabled = False
        self.status.text = "Stopping this task and its workers…"
        job = dict(self.job)

        def force_stop():
            q = qt.QProcess(self.parent)
            q.setProcessEnvironment(self.process.processEnvironment())
            args = [
                "-u",
                job["bootstrap"],
                "cancel",
                "--control",
                job["remote_control"],
                "--token",
                job["token"],
                "--force",
            ]
            program, arguments = (
                (
                    "wsl.exe",
                    x.wsl_arguments(job["distribution"], [job["python"], *args]),
                )
                if job["wsl"]
                else (job["python"], args)
            )
            self.cancellers.append(q)

            def stopped(code, status):
                self.cancel_pending = bool(code and job["control"].exists())
                if self.cancel_pending:
                    self.status.text = "Could not confirm that all workers stopped. Check the processing log before resume."
                self._idle()

            q.connect("finished(int,QProcess::ExitStatus)", stopped)
            q.start(program, arguments)

        if not job["control"].is_file():
            self.process.kill()
        qt.QTimer.singleShot(250, force_stop)

    def cleanup(self):
        if self._closed:
            return
        d.record("Module cleanup")
        self._shutdown()
        self._closed = True
        self.clock.stop()
        self.panel_fit.close()
        slicer.app.disconnect("aboutToQuit()", self._shutdown)
        if self.viewer:
            self.viewer.close()

    def _shutdown(self):
        if self._closed:
            return
        if hasattr(self, "probe"):
            self.probe_callback = None
            self.probe_timeout.stop()
            try:
                self.probe.kill()
            except (RuntimeError, ValueError):
                pass
        try:
            active = self.process.state() != qt.QProcess.NotRunning
        except (RuntimeError, ValueError):
            return
        if active and self.job:
            self._closing = True
            self.cancelled = True
            job = dict(self.job)
            if job["control"].exists():
                q = qt.QProcess()
                q.setProcessEnvironment(self.process.processEnvironment())
                args = [
                    job["bootstrap"],
                    "cancel",
                    "--control",
                    job["remote_control"],
                    "--token",
                    job["token"],
                    "--force",
                ]
                program, arguments = (
                    (
                        "wsl.exe",
                        x.wsl_arguments(job["distribution"], [job["python"], *args]),
                    )
                    if job["wsl"]
                    else (job["python"], args)
                )
                q.start(program, arguments)
                q.waitForFinished(10000)
            self.process.kill()
            self.process.waitForFinished(3000)
            if (
                self.project
                and self.run_record
                and self.run_record["state"] in ["running", "verifying"]
            ):
                try:
                    self.run_record = self.project.update(
                        self.run_record["id"],
                        "interrupted",
                        message="Desktop application closed",
                    )
                except Exception:
                    pass
