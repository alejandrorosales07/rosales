"""Guided setup and file opening. No processing parameters are changed here."""

from pathlib import Path
import json, os, shutil, subprocess, time, uuid
import qt, slicer
from . import workflow as w
from . import experience as x
from . import diagnostics as d


class PanelFitController(qt.QObject):
    """Coalesce real Qt layout events instead of resizing on the elapsed clock."""

    def __init__(self, owner):
        super().__init__(owner.tabs)
        self.owner = owner
        self.window = None
        self.closed = False
        self.timer = qt.QTimer(owner.tabs)
        self.timer.setSingleShot(True)
        self.timer.connect("timeout()", self.fit)
        owner.tabs.installEventFilter(self)
        self.schedule()

    def schedule(self):
        if not self.closed and not self.timer.isActive():
            self.timer.start(0)

    def eventFilter(self, watched, event):
        if event.type() in (
            qt.QEvent.Resize,
            qt.QEvent.Show,
            qt.QEvent.ParentChange,
            qt.QEvent.LayoutRequest,
        ):
            self.schedule()
        return False

    def fit(self):
        if self.closed:
            return
        window = self.owner.tabs.window()
        if window is not self.window:
            if self.window is not None:
                self.window.removeEventFilter(self)
            self.window = window
            window.installEventFilter(self)
        self.owner._fit_panel()

    def close(self):
        self.closed = True
        self.timer.stop()
        self.owner.tabs.removeEventFilter(self)
        if self.window is not None:
            self.window.removeEventFilter(self)
        self.window = None
        self.owner = None


class AssistantMixin:
    def _init_assistant(self):
        self.computer_ready = False
        self.pending_action = None
        self.probe_callback = None
        self.probe_result = ""
        self.probe_error = ""
        self.probe = qt.QProcess(self.parent)
        self.probe.setProcessEnvironment(self.process.processEnvironment())
        self.probe.connect("finished(int,QProcess::ExitStatus)", self._probe_finished)
        self.probe.connect("errorOccurred(QProcess::ProcessError)", self._probe_failed)
        self.probe_timeout = qt.QTimer(self.parent)
        self.probe_timeout.setSingleShot(True)
        self.probe_timeout.connect("timeout()", self._probe_timed_out)
        self.project_auto = True
        self.name_auto = True
        self.started_at = None
        self.open_source = None
        self.fields["t1"].connect("textChanged(QString)", self._scan_selected)
        self.fields["name"].connect(
            "textEdited(QString)", lambda unused: setattr(self, "name_auto", False)
        )
        self.fields["name"].connect("textChanged(QString)", self._suggest_project)
        self.fields["project"].connect(
            "textEdited(QString)", lambda unused: setattr(self, "project_auto", False)
        )
        for field in [
            self.mode,
            self.settings["distribution"],
            self.settings["base_python"],
        ]:
            signal = (
                "currentIndexChanged(int)"
                if field is self.mode
                else "textEdited(QString)"
            )
            field.connect(signal, self.setup_prerequisite_changed)
        if not str(self.settings["import_cache"].text).strip():
            base = qt.QStandardPaths.writableLocation(qt.QStandardPaths.CacheLocation)
            self.settings["import_cache"].text = str(
                Path(str(base or Path.home() / ".cache")) / "AutoUniform" / "Imported"
            )
        for field in self.settings.values():
            field.connect("textEdited(QString)", self.setup_tools_changed)
        self.regions.connect("toggled(bool)", self.setup_tools_changed)
        self.fields["flair"].connect("textChanged(QString)", self.setup_tools_changed)
        self._suggest_project()
        self._refresh_recent()
        self.clock = qt.QTimer(self.parent)
        self.clock.connect("timeout()", self._tick)
        self.clock.start(1000)
        self._setup_need = None
        self.panel_fit = PanelFitController(self)
        self.refresh_setup_checklist()
        qt.QTimer.singleShot(350, self.detect_computer)

    def _fit_panel(self):
        # During setup the module can be detached from Slicer's main window.
        # Qt 5 mapTo requires an ancestor; an unrelated window can segfault.
        window = self.tabs.window()
        top = self.tabs.mapTo(window, qt.QPoint(0, 0)).y()
        target = max(220, int(window.height) - top - 32)
        current = self.tabs.height() if callable(self.tabs.height) else self.tabs.height
        if current != target:
            self.tabs.setFixedHeight(target)

    def _tick(self):
        if self._closed:
            return
        if self.started_at and self.process.state() != qt.QProcess.NotRunning:
            seconds = int(time.monotonic() - self.started_at)
            self.elapsed.text = (
                "Working · "
                + str(seconds // 60)
                + "m "
                + str(seconds % 60)
                + "s · stage progress shown above"
            )

    def _scan_selected(self, *unused):
        path = str(self.fields["t1"].text).strip()
        if path and self.name_auto:
            self.fields["name"].text = x.participant_name(path)
        self._suggest_project()

    def _suggest_project(self, *unused):
        if getattr(self, "project_auto", False):
            parent = qt.QStandardPaths.writableLocation(
                qt.QStandardPaths.DocumentsLocation
            )
            self.fields["project"].text = str(
                x.project_folder(
                    Path(str(parent or Path.home())) / "Rosales" / "Projects",
                    str(self.fields["name"].text),
                )
            )

    def _refresh_recent(self):
        try:
            self.recent_items = json.loads(
                str(qt.QSettings().value("AutoUniform/Desktop/recent", "[]"))
            )
        except (ValueError, TypeError):
            self.recent_items = []
        self.recent_items = [
            r
            for r in self.recent_items
            if isinstance(r, dict)
            and isinstance(r.get("path"), str)
            and r.get("kind") in ["result", "project"]
        ][:15]
        self.recent.clear()
        for row in self.recent_items:
            self.recent.addItem(
                ("Project · " if row["kind"] == "project" else "Result · ")
                + Path(row["path"]).name
            )
        self.open_recent_button.enabled = bool(self.recent_items)

    def remember_location(self, path, kind):
        path = str(Path(path).resolve())
        self.recent_items = [dict(path=path, kind=kind)] + [
            r for r in self.recent_items if r["path"] != path
        ]
        qt.QSettings().setValue(
            "AutoUniform/Desktop/recent", json.dumps(self.recent_items[:15])
        )
        self._refresh_recent()

    def open_recent(self):
        if 0 <= self.recent.currentIndex < len(self.recent_items):
            row = self.recent_items[self.recent.currentIndex]
            if row["kind"] == "project":
                self.open_project(row["path"])
            else:
                self.open_location(row["path"])

    def show_participant(self):
        self.pending_action = None
        self.setup_goal.setCurrentIndex(1)
        self.tabs.setCurrentWidget(self.participant)
        self.status.text = (
            "Select T1 and T2, add optional FLAIR, then Analyze participant."
        )

    def reveal_result_folder(self):
        if self.review_root:
            qt.QDesktopServices.openUrl(qt.QUrl.fromLocalFile(str(self.review_root)))

    def copy_diagnostics_text(self):
        data = x.shareable_diagnostics(
            self.config(),
            str(self.log.plainText),
            application=x.APP_NAME + " " + d.DESKTOP_VERSION,
            slicer_version=slicer.app.applicationVersion,
            platform=os.name,
            sensitive_values=[str(field.text) for field in self.fields.values()]
            + [str((self.descriptor or {}).get("case_name", ""))],
        )
        qt.QApplication.clipboard().setText(json.dumps(data, indent=2))
        self.status.text = "Diagnostics copied with paths and known participant values redacted. Review the text before sharing."

    def open_diagnostic_logs(self):
        path = d.log_path()
        if path:
            qt.QDesktopServices.openUrl(qt.QUrl.fromLocalFile(str(Path(path).parent)))
        else:
            self.status.text = "A local log could not be created. Use Copy diagnostics or Slicer View → Error log."

    def _probe_command(self, program, args, callback):
        self.probe_callback = callback
        self.probe_result = ""
        self.probe_error = ""
        self._busy(True)
        self.probe.start(program, args)
        self.probe_timeout.start(30000)

    def _probe_finished(self, code, status):
        self.probe_timeout.stop()
        out = x.decode_process_text(bytes(self.probe.readAllStandardOutput().data()))
        err = x.decode_process_text(bytes(self.probe.readAllStandardError().data()))
        callback = self.probe_callback
        self.probe_callback = None
        if callback:
            callback(code if status == qt.QProcess.NormalExit else -1, out, err)
        if (
            self.process.state() == qt.QProcess.NotRunning
            and self.probe.state() == qt.QProcess.NotRunning
        ):
            self._idle()

    def _probe_failed(self, error):
        if error == qt.QProcess.FailedToStart:
            self.probe_timeout.stop()
            callback = self.probe_callback
            self.probe_callback = None
            if callback:
                callback(-1, "", str(self.probe.errorString()))
            self._idle()

    def _probe_timed_out(self):
        self.probe_callback = None
        self.probe.kill()
        self.computer_ready = False
        self._computer_message(
            "Ubuntu is taking too long to respond",
            "Open Ubuntu below to finish its first-time account setup, then click Check computer.",
            open_ubuntu=True,
        )
        self._idle()

    def _computer_message(
        self, title, detail, *, install=False, python=False, open_ubuntu=False
    ):
        self.setup_summary.text = title
        self.home_readiness.text = title
        self.setup_steps.text = detail
        self.install_ubuntu.visible = install and os.name == "nt"
        self.prepare_python.visible = python and self.config()["wsl"]
        self.open_ubuntu.visible = open_ubuntu and self.config()["wsl"]
        self._setup_need = "python" if python else "ubuntu" if install else None
        self.refresh_setup_checklist()

    def setup_tools_changed(self, *unused):
        self.full_setup_verified = False
        self.refresh_setup_checklist()

    def setup_prerequisite_changed(self, *unused):
        self.computer_ready = False
        self.full_setup_verified = False
        self._setup_need = None
        self.refresh_setup_checklist()

    def refresh_setup_checklist(self, *unused):
        goal = self.setup_goal.currentIndex
        config = self.config()
        viewer = bool(config["python"] and self.backend_version == x.APP_VERSION)
        grace = bool(
            config["grace_python"]
            and config["grace_cache"]
            and getattr(self, "grace_backend_version", "") == x.APP_VERSION
        )
        lines = [
            "Computer and Python 3.12: "
            + ("ready" if self.computer_ready else "needs check or preparation")
        ]
        if goal == 0:
            lines += [
                "Viewing tools: "
                + ("configured for this version" if viewer else "preparation needed"),
                "Model download: not required",
            ]
        elif goal == 1:
            lines += [
                "Analysis tools and models: "
                + (
                    "verified this session"
                    if getattr(self, "full_setup_verified", False)
                    else "will be prepared and checked"
                ),
                "Inputs: T1 + T2; FLAIR is optional",
            ]
        else:
            lines += [
                "GRACE tools: "
                + (
                    "prepared for this version"
                    if grace
                    else "separate preparation needed"
                ),
                "Input: T1; optional research weights have separate terms",
            ]
        self.setup_checklist.text = "\n".join(lines)
        need = getattr(self, "_setup_need", None)
        self.setup_action.text = (
            "Prepare Python in Ubuntu"
            if need == "python" and config["wsl"]
            else "Install Ubuntu support"
            if need == "ubuntu" and os.name == "nt"
            else "Check this computer"
            if not self.computer_ready
            else [
                "Prepare viewing tools",
                "Prepare and check analysis tools",
                "Prepare optional GRACE",
            ][goal]
        )

    def prepare_selected_setup(self):
        need = getattr(self, "_setup_need", None)
        if not self.computer_ready:
            if need == "ubuntu" and os.name == "nt":
                self.launch_ubuntu_install()
                self._setup_need = None
                self.refresh_setup_checklist()
                return
            if need == "python" and self.config()["wsl"]:
                self.launch_python_setup()
                self._setup_need = None
                self.refresh_setup_checklist()
                return
            self.detect_computer(on_ready=self.prepare_selected_setup)
            return
        if self.setup_goal.currentIndex == 2:
            self.setup_grace()
        else:
            self.setup_runtime(self.setup_goal.currentIndex == 1)

    def detect_computer(self, *unused, on_ready=None):
        if (
            self._closed
            or self.process.state() != qt.QProcess.NotRunning
            or self.probe.state() != qt.QProcess.NotRunning
            or self.cancel_pending
        ):
            return
        self.computer_ready = False
        self._computer_message(
            "Checking this computer…", "Detecting Ubuntu and Python automatically."
        )
        self.status.text = "Checking setup…"
        self.progress.setRange(0, 0)

        def python_check():
            code = w.python_probe_code()
            program, args = self.invocation(
                str(self.settings["base_python"].text).strip() or "python3.12",
                ["-c", code],
            )

            def checked(code, out, err):
                self.log.appendPlainText(out + "\n" + err)
                try:
                    info = w.worker_result(out)
                except ValueError:
                    info = {}
                if (
                    code
                    or info.get("version") != [3, 12]
                    or info.get("platform") != "linux"
                    or info.get("venv") is not True
                ):
                    detail = (
                        "Use Prepare Python for Ubuntu 24.04; it may ask for your Linux password. For another Ubuntu version, use Install Ubuntu support to add 24.04. Then click Check computer."
                        if self.config()["wsl"]
                        else "Install Linux Python 3.12 with its venv and ensurepip tools, or select an existing Python 3.12 command in Advanced setup. Then click Check computer."
                    )
                    self._computer_message(
                        "Python support needs preparation",
                        detail,
                        install=True,
                        python=True,
                        open_ubuntu=True,
                    )
                    self.status.text = (
                        "Setup needs Python 3.12 and its environment tools."
                    )
                    return
                self.computer_ready = True
                self.computer_info = info
                self._computer_message(
                    "This computer is ready for tool setup",
                    "Choose your goal below, then use the main preparation button.",
                )
                self.status.text = (
                    "Computer check passed. Choose the tools you need below."
                )
                if self.backend_version == x.APP_VERSION and self.config()["python"]:
                    self.home_readiness.text = "Viewing tools configured"
                    self.status.text = "Ready to open a saved result. Choose the analysis goal in Setup before processing new scans."
                if not str(self.settings["cache"].text).strip():
                    self.settings["cache"].text = (
                        info["home"] + "/.cache/auto-uniform/models/pipeline"
                    )
                self._save_settings()
                if on_ready:
                    on_ready()

            self._probe_command(program, args, checked)

        if self.config()["wsl"]:

            def listed(code, out, err):
                self.log.appendPlainText(out + "\n" + err)
                names = x.wsl_distributions(out) if code == 0 else []
                name = x.choose_distribution(names, self.config()["distribution"])
                if not name:
                    self._computer_message(
                        "Ubuntu support needs installation",
                        "Click Install Ubuntu support. Windows may ask for administrator approval and a restart. Then open Ubuntu to create your account and return to Check computer.",
                        install=True,
                    )
                    self.status.text = "One-time Ubuntu setup is needed."
                    return
                self.settings["distribution"].text = name
                python_check()

            self._probe_command(self._wsl_program(), ["--list", "--quiet"], listed)
        else:
            python_check()

    def _wsl_program(self):
        return "wsl.exe"

    def _launch_console(self, args):
        if os.name != "nt":
            raise ValueError(
                "This helper is for Windows. Choose your existing Linux Python 3.12 command in Advanced setup."
            )
        subprocess.Popen(
            args,
            env=dict(slicer.util.startupEnvironment()),
            creationflags=subprocess.CREATE_NEW_CONSOLE,
        )

    def launch_ubuntu_install(self):
        try:
            script = (
                Path(__file__).resolve().parents[1]
                / "Resources/Windows/InstallUbuntu.ps1"
            )
            self._launch_console(
                [
                    "powershell.exe",
                    "-NoProfile",
                    "-ExecutionPolicy",
                    "Bypass",
                    "-File",
                    str(script),
                ]
            )
            self.status.text = "Ubuntu installer opened. Complete it, restart if requested, then return to Check computer."
        except Exception as error:
            self._error(str(error))

    def launch_ubuntu(self):
        try:
            distribution = self.config()["distribution"] or "Ubuntu-24.04"
            self._launch_console([self._wsl_program(), "--distribution", distribution])
            self.status.text = "Ubuntu opened. Finish any account prompts, then return to Check computer."
        except Exception as error:
            self._error(str(error))

    def launch_python_setup(self):
        try:
            script = (
                Path(__file__).resolve().parents[1]
                / "Resources/Windows/PreparePython.sh"
            )
            self._launch_console(
                [
                    self._wsl_program(),
                    *x.wsl_arguments(
                        self.config()["distribution"], ["bash", self.mapped(script)]
                    ),
                ]
            )
            self.status.text = "Python setup opened in Ubuntu. Finish it, then return to Check computer."
        except Exception as error:
            self._error(str(error))

    def require_viewer(self, callback):
        if self.config()["python"] and self.backend_version == x.APP_VERSION:
            return callback()
        self.pending_action = callback
        self.tabs.setCurrentWidget(self.setup_page)
        self.setup_goal.setCurrentIndex(0)
        self.refresh_setup_checklist()
        self.status.text = "Your result is selected. Use Prepare viewing tools; it will open automatically after setup."
        self.setup_status.text = (
            "The selected result will open automatically when viewer setup finishes."
        )
        self.setup_action.setFocus()

    def open_location(self, value):
        try:
            value = Path(value).expanduser().resolve()
            self.open_source = value
            self.run_record = None

            def ready():
                if value.suffix.lower() == ".zip":
                    cache = Path(self.settings["import_cache"].text)

                    def imported(text):
                        result = w.worker_result(text)
                        if result.get("status") != "imported":
                            raise ValueError(
                                "The participant ZIP could not be imported"
                            )
                        roots = [
                            w.relative_path(cache, name) for name in result["roots"]
                        ]
                        self._choose_result(roots)

                    self._worker(
                        self.config()["python"],
                        [
                            "-m",
                            "uniform_tissue_workbench",
                            "desktop-import",
                            "--archive",
                            self.mapped(value),
                            "--cache",
                            self.mapped(cache),
                        ],
                        "Opening participant ZIP",
                        imported,
                    )
                else:
                    self._choose_result(x.result_roots(value))

            self.require_viewer(ready)
        except Exception as error:
            self._error(str(error))

    def _choose_result(self, roots):
        root = roots[0]
        if len(roots) > 1:
            choices = [str(p) for p in roots]
            answer = qt.QInputDialog.getItem(
                self.parent,
                "Choose participant",
                "Completed results",
                choices,
                0,
                False,
            )
            if isinstance(answer, tuple):
                answer = answer[0] if answer[1] else ""
            if not answer:
                return
            root = roots[choices.index(str(answer))]
        self.inspect_result(root, Path(self.temp.name) / (uuid.uuid4().hex + ".json"))
