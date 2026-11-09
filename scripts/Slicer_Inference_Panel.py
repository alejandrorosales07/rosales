"""Slicer launcher for the separate, installed Auto Uniform research environment.
Run this file in Slicer's Python console. No inference packages are installed into Slicer.
"""

from pathlib import Path
import datetime, hashlib, importlib.util, json, os
import qt, slicer


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_review(root):
    root = Path(root).resolve()
    case = json.loads((root / "case.json").read_text())
    if case.get("status") != "complete":
        raise ValueError("Review case is incomplete")
    for relative, digest in case["sha256"].items():
        p = root / relative
        if not p.resolve().is_relative_to(root) or not p.is_file() or sha(p) != digest:
            raise ValueError("Changed or missing case artifact: " + relative)
    if case.get("label_role") != "prediction":
        raise ValueError("Expected an automatic prediction case")
    return case


class InferencePanel:
    def __init__(self, parent=None):
        window = parent if parent is not None else slicer.util.mainWindow()
        self.dock = qt.QDockWidget("Auto Uniform: predict from T1", window)
        widget = qt.QWidget()
        layout = qt.QVBoxLayout(widget)
        self.dock.setWidget(widget)
        note = qt.QLabel(
            "GRACE predicts11 tissues. Research use only. Original MRI retained. No smoothing."
        )
        note.wordWrap = True
        layout.addWidget(note)
        self.fields = {}
        for key, title in [
            ("python", "Installed environment's Python executable"),
            ("mri", "T1 MRI (.nii or .nii.gz)"),
            ("weights", "GRACE_MONAI150.pth"),
            ("output", "New result directory"),
        ]:
            layout.addWidget(qt.QLabel(title))
            row = qt.QHBoxLayout()
            edit = qt.QLineEdit()
            button = qt.QPushButton("Browse")
            row.addWidget(edit)
            row.addWidget(button)
            layout.addLayout(row)
            self.fields[key] = edit
            button.connect("clicked()", lambda key=key: self.browse(key))
        self.fields["python"].setPlaceholderText(r"C:\path\to\.venv\Scripts\python.exe")
        self.fields["output"].setPlaceholderText(
            "Choose a parent directory; a new result name will be suggested"
        )
        row = qt.QHBoxLayout()
        row.addWidget(qt.QLabel("Case name"))
        self.name = qt.QLineEdit("Head")
        row.addWidget(self.name)
        row.addWidget(qt.QLabel("CPU threads"))
        self.threads = qt.QSpinBox()
        self.threads.setRange(1, 16)
        self.threads.setValue(4)
        row.addWidget(self.threads)
        layout.addLayout(row)
        self.progress = qt.QProgressBar()
        self.progress.setRange(0, 100)
        layout.addWidget(self.progress)
        self.status = qt.QLabel(
            "Choose the installed Python environment, MRI, weights and a new result directory."
        )
        self.status.wordWrap = True
        layout.addWidget(self.status)
        row = qt.QHBoxLayout()
        self.run_button = qt.QPushButton("Predict")
        self.cancel_button = qt.QPushButton("Cancel run")
        self.open_button = qt.QPushButton("Open completed result")
        for b in [self.run_button, self.cancel_button, self.open_button]:
            row.addWidget(b)
        layout.addLayout(row)
        self.cancel_button.enabled = False
        self.open_button.enabled = False
        self.log = qt.QPlainTextEdit()
        self.log.readOnly = True
        self.log.setMaximumBlockCount(1000)
        self.log.setMinimumHeight(140)
        layout.addWidget(self.log)
        self.process = qt.QProcess(widget)
        environment = qt.QProcessEnvironment()
        for key, value in slicer.util.startupEnvironment().items():
            if key not in ["PYTHONHOME", "PYTHONPATH"]:
                environment.insert(str(key), str(value))
        environment.insert("PYTHONNOUSERSITE", "1")
        self.process.setProcessEnvironment(environment)
        self.buffers = {"out": "", "err": ""}
        self.cancelled = False
        self.result_root = None
        self.process.connect("readyReadStandardOutput()", lambda: self.read("out"))
        self.process.connect("readyReadStandardError()", lambda: self.read("err"))
        self.process.connect("finished(int,QProcess::ExitStatus)", self.finished)
        self.process.connect(
            "errorOccurred(QProcess::ProcessError)", self.failed_to_start
        )
        self.run_button.connect("clicked()", self.start)
        self.cancel_button.connect("clicked()", self.cancel)
        self.open_button.connect("clicked()", self.open_result)
        window.addDockWidget(qt.Qt.RightDockWidgetArea, self.dock)
        if parent is None:
            self.dock.show()

    def browse(self, key):
        if key == "output":
            folder = qt.QFileDialog.getExistingDirectory(
                self.dock, "Choose parent for a new result"
            )
            if folder:
                self.fields[key].text = str(
                    Path(folder)
                    / (
                        "AutoUniform_"
                        + datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                    )
                )
            return
        filters = {
            "mri": "NIfTI (*.nii *.nii.gz)",
            "weights": "Model (*.pth)",
            "python": "Executable (*)",
        }
        value = qt.QFileDialog.getOpenFileName(
            self.dock, "Choose " + key, "", filters[key]
        )
        if value:
            self.fields[key].text = value

    def command(self):
        paths = {
            key: Path(edit.text.strip()).expanduser().absolute()
            for key, edit in self.fields.items()
        }
        for key, edit in self.fields.items():
            if not edit.text.strip():
                raise ValueError("Choose " + key)
        for key in ["python", "mri", "weights"]:
            if not paths[key].is_file():
                raise ValueError("File missing: " + key)
        if paths["output"].exists():
            raise ValueError("Output already exists; choose a new result directory")
        name = self.name.text.strip()
        if not name or any(c in name for c in "\r\n\x00"):
            raise ValueError("Enter a single-line case name")
        args = [
            "-u",
            "-m",
            "uniform_tissue_workbench",
            "predict",
            "--mri",
            str(paths["mri"]),
            "--weights",
            str(paths["weights"]),
            "--output",
            str(paths["output"]),
            "--case-name",
            name,
            "--device",
            "cpu",
            "--threads",
            str(self.threads.value),
        ]
        return str(paths["python"]), args, paths["output"]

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
        self.progress.value = 0
        self.log.clear()
        self.open_button.enabled = False
        self.run_button.enabled = False
        self.cancel_button.enabled = True
        self.status.text = "Starting research prediction..."
        # An argument list preserves paths containing spaces and shell metacharacters.
        self.process.setProgram(program)
        self.process.setArguments(args)
        self.process.start()

    def consume(self, channel, text):
        self.buffers[channel] += text
        while "\n" in self.buffers[channel]:
            line, self.buffers[channel] = self.buffers[channel].split("\n", 1)
            self.log.appendPlainText(line)
            try:
                state = json.loads(line)
            except (ValueError, TypeError):
                continue
            if not isinstance(state, dict):
                continue
            if state.get("stage") == "inference" and state.get("total_windows"):
                done = state["windows_completed"]
                total = state["total_windows"]
                self.progress.value = round(95 * done / total)
                self.status.text = (
                    "Predicting: " + str(done) + " / " + str(total) + " windows"
                )
            elif state.get("stage"):
                self.status.text = state["stage"].replace("_", " ").capitalize()

    def read(self, channel):
        data = (
            self.process.readAllStandardOutput()
            if channel == "out"
            else self.process.readAllStandardError()
        )
        raw = data.data()
        self.consume(
            channel,
            raw.decode("utf-8", errors="replace")
            if isinstance(raw, bytes)
            else str(raw),
        )

    def finished(self, code, status):
        self.read("out")
        self.read("err")
        self.run_button.enabled = True
        self.cancel_button.enabled = False
        if self.cancelled:
            self.status.text = (
                "Cancelled. Partial files remain; choose a new directory for a retry."
            )
            return
        if code != 0 or status != qt.QProcess.NormalExit:
            self.status.text = "Prediction failed. See the log and result status.json."
            return
        try:
            verify_review(self.result_root / "review_case")
        except (ValueError, OSError) as e:
            self.status.text = "Verification failed: " + str(e)
            return
        self.progress.value = 100
        self.open_button.enabled = True
        self.status.text = "Complete. Open the result and review the predicted anatomy."

    def failed_to_start(self, error):
        if error == qt.QProcess.FailedToStart:
            self.run_button.enabled = True
            self.cancel_button.enabled = False
            self.status.text = (
                "Python did not start. Check the installed environment's executable."
            )

    def cancel(self):
        if self.process.state() == qt.QProcess.NotRunning:
            return
        self.cancelled = True
        self.cancel_button.enabled = False
        self.status.text = "Stopping this run..."
        target_pid = int(self.process.processId())
        self.process.terminate()
        qt.QTimer.singleShot(
            5000,
            lambda: (
                self.process.kill()
                if self.process.state() != qt.QProcess.NotRunning
                and int(self.process.processId()) == target_pid
                else None
            ),
        )

    def open_result(self):
        try:
            root = self.result_root / "review_case"
            verify_review(root)
            path = root / "Open_in_Slicer.py"
            spec = importlib.util.spec_from_file_location(
                "_uniform_completed_review", path
            )
            viewer = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(viewer)
            viewer.load_case(root)
            self.status.text = "Result loaded. Predictions require anatomical review."
        except (ValueError, OSError, RuntimeError) as e:
            self.status.text = "Unable to load result: " + str(e)


def show_panel():
    panel = InferencePanel()
    if not hasattr(slicer, "autoUniformInferencePanels"):
        slicer.autoUniformInferencePanels = []
    slicer.autoUniformInferencePanels.append(panel)
    return panel


if __name__ == "__main__":
    show_panel()
