"""Compact Qt interface. Scientific processing stays in the existing workers."""

import os
import qt, ctk
from .experience import APP_NAME


def text(value):
    item = qt.QLabel(value)
    item.wordWrap = True
    item.setTextFormat(qt.Qt.PlainText)
    item.setMinimumWidth(0)
    item.setSizePolicy(qt.QSizePolicy.Ignored, qt.QSizePolicy.Preferred)
    return item


def section(layout, title, collapsed=False):
    box = ctk.ctkCollapsibleButton()
    box.text = title
    box.collapsed = collapsed
    body = qt.QVBoxLayout(box)
    layout.addWidget(box)
    return box, body


def page(owner, title):
    scroll = qt.QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setHorizontalScrollBarPolicy(qt.Qt.ScrollBarAlwaysOff)
    scroll.setFrameShape(qt.QFrame.NoFrame)
    body = qt.QWidget()
    layout = qt.QVBoxLayout(body)
    layout.setContentsMargins(8, 8, 8, 8)
    scroll.setWidget(body)
    owner.tabs.addTab(scroll, title)
    return scroll, layout


def pair(layout, first, second):
    row = qt.QHBoxLayout()
    row.addWidget(first)
    row.addWidget(second)
    layout.addLayout(row)


def build_interface(s):
    heading = text(APP_NAME)
    heading.setStyleSheet("font-size:18px;font-weight:600;")
    s.layout.addWidget(heading)
    s.status = text("Choose Open saved result or Analyze scans below.")
    s.layout.addWidget(s.status)
    row = qt.QHBoxLayout()
    s.progress = qt.QProgressBar()
    s.progress.setRange(0, 100)
    s.progress.value = 0
    s.stop = qt.QPushButton("Stop")
    s.stop.enabled = False
    row.addWidget(s.progress)
    row.addWidget(s.stop)
    s.layout.addLayout(row)
    s.elapsed = text("")
    s.layout.addWidget(s.elapsed)
    s.logs_box = ctk.ctkCollapsibleButton()
    s.logs_box.text = "Details and diagnostics"
    s.logs_box.collapsed = True
    log_layout = qt.QVBoxLayout(s.logs_box)
    s.log = qt.QPlainTextEdit()
    s.log.readOnly = True
    s.log.setMaximumBlockCount(2000)
    s.log.setFixedHeight(120)
    log_layout.addWidget(s.log)
    s.copy_diagnostics = qt.QPushButton("Copy diagnostics")
    s.open_diagnostic_logs_button = qt.QPushButton("Open diagnostic logs")
    pair(log_layout, s.copy_diagnostics, s.open_diagnostic_logs_button)
    s.layout.addWidget(s.logs_box)
    s.tabs = qt.QTabWidget()
    s.layout.addWidget(s.tabs)
    s.home, home = page(s, "Start")
    home.addWidget(text("What would you like to do?"))
    s.open_result_button = qt.QPushButton("Open saved result…")
    s.open_result_button.setMinimumHeight(40)
    s.new_analysis = qt.QPushButton("Analyze scans…")
    s.new_analysis.setMinimumHeight(40)
    home.addWidget(s.open_result_button)
    home.addWidget(
        text("Choose a participant ZIP or a result file. Extracted folders also work.")
    )
    s.open_folder_button = qt.QPushButton("Choose an extracted result folder…")
    home.addWidget(s.open_folder_button)
    home.addWidget(s.new_analysis)
    home.addWidget(
        text(
            "Select T1 and T2, add optional FLAIR, then run the existing analysis pipeline."
        )
    )
    s.open_project_button = qt.QPushButton("Open project…")
    home.addWidget(s.open_project_button)
    home.addWidget(text("Recent results and projects"))
    s.recent = qt.QComboBox()
    s.open_recent_button = qt.QPushButton("Open selected")
    pair(home, s.recent, s.open_recent_button)
    s.home_readiness = text("Setup will check your computer automatically.")
    home.addWidget(s.home_readiness)
    s.go_setup = qt.QPushButton("Setup and readiness")
    home.addWidget(s.go_setup)
    optional, optional_layout = section(home, "Optional T1-only research", True)
    s.start_grace_button = qt.QPushButton("T1-only GRACE…")
    optional_layout.addWidget(s.start_grace_button)
    optional_layout.addWidget(
        text("Separate 11-tissue research model. Prepare its tools in Setup first.")
    )
    home.addWidget(
        text(
            "Original MRI and masks are preserved. Predictions require anatomical review."
        )
    )
    home.addStretch(1)

    s.participant, s.input_layout = page(s, "Participant")
    s.fields = {}
    s.input_layout.addWidget(text("1. Choose scans"))
    for key, title, directory in [
        ("t1", "T1 scan", False),
        ("t2", "T2 scan", False),
        ("flair", "FLAIR scan · optional WMH analysis", False),
    ]:
        s.fields[key] = s._field(s.input_layout, title, key, directory=directory)
    s.input_layout.addWidget(text("2. Name and save"))
    s.fields["name"] = s._field(
        s.input_layout, "Participant name", "name", browse=False
    )
    s.fields["name"].text = "Participant"
    s.fields["project"] = s._field(
        s.input_layout,
        "Project folder · suggested automatically",
        "project",
        directory=True,
    )
    s.input_layout.addWidget(
        text(
            "Each analysis is saved as a separate run. Your scans stay at their original locations."
        )
    )
    s.regions = qt.QCheckBox("Include regions and final tissue refinement")
    s.regions.checked = True
    s.input_layout.addWidget(s.regions)
    s.analysis_options, options = section(
        s.input_layout, "Advanced processing options", True
    )
    row = qt.QHBoxLayout()
    row.addWidget(qt.QLabel("CPU threads"))
    s.threads = qt.QSpinBox()
    s.threads.setRange(1, 16)
    s.threads.value = 4
    row.addWidget(s.threads)
    options.addLayout(row)
    s.device = qt.QComboBox()
    s.device.addItems(["CPU", "CUDA for tissue inference"])
    options.addWidget(s.device)
    s.analyze = qt.QPushButton("Analyze participant")
    s.analyze.setMinimumHeight(38)
    s.input_layout.addWidget(s.analyze)
    s.history_box, history = section(s.input_layout, "Saved runs and recovery", True)
    s.history = qt.QComboBox()
    history.addWidget(s.history)
    s.resume = qt.QPushButton("Resume selected run")
    s.reopen = qt.QPushButton("Open selected run")
    pair(history, s.resume, s.reopen)
    s.recover = qt.QPushButton("Recover interrupted run")
    history.addWidget(s.recover)
    s.recover.setToolTip(
        "Stops only the selected recorded task’s private workers, then enables resume."
    )
    s.input_layout.addStretch(1)

    s.results, s.result_layout = page(s, "Results")
    s.result_heading = text("Open a saved result or analyze a participant.")
    s.result_layout.addWidget(s.result_heading)
    s.modality = qt.QComboBox()
    s.version = qt.QComboBox()
    s.tissue = qt.QComboBox()
    for title, combo in [
        ("MRI", s.modality),
        ("Label version", s.version),
        ("Tissue", s.tissue),
    ]:
        s.result_layout.addWidget(qt.QLabel(title))
        s.result_layout.addWidget(combo)
    s.result_layout.addWidget(
        text(
            "Scroll over an MRI view to change slices. Double-click a volume row to select its tissue."
        )
    )
    s.overlay_box, overlays = section(s.result_layout, "Overlays and 3D", False)
    s.overlay_checks = {}
    for key, title, initial in [
        ("Uniform", "Whole-head outline", False),
        ("WMH", "WMH / LST candidates", True),
        ("withheld", "Withheld tissue identities", False),
        ("changes", "Changes from original", False),
        ("regions", "Anatomical regions", False),
        ("surface", "Show selected tissues in 3D", False),
        ("research", "Optional research overlay", False),
    ]:
        box = qt.QCheckBox(title)
        box.checked = initial
        overlays.addWidget(box)
        s.overlay_checks[key] = box
        box.connect("toggled(bool)", s._display)
    for title, name, initial in [
        ("Tissue fill opacity", "tissue_opacity", 20),
        ("3D opacity", "surface_opacity", 100),
    ]:
        overlays.addWidget(qt.QLabel(title))
        slider = qt.QSlider(qt.Qt.Horizontal)
        slider.setRange(0, 100)
        slider.value = initial
        overlays.addWidget(slider)
        setattr(s, name, slider)
        slider.connect("valueChanged(int)", s._display)
    s.smooth_surface = qt.QCheckBox("Smooth 3D preview only")
    s.smooth_surface.checked = False
    overlays.addWidget(s.smooth_surface)
    s.smooth_surface.setToolTip(
        "Optional surface display smoothing. Saved masks, 2D labels and volume measurements stay exact."
    )
    s.smooth_surface.connect("toggled(bool)", s._display)
    s.research_box, research = section(s.result_layout, "Optional research tools", True)
    research.addWidget(
        text(
            "Run these only when needed. Each saves a separate verified report and diagnostic maps. Original masks remain available."
        )
    )
    s.research_qc_button = qt.QPushButton("Create QC report")
    s.research_compare_button = qt.QPushButton("Compare segmentation methods…")
    pair(research, s.research_qc_button, s.research_compare_button)
    s.research_lesions_button = qt.QPushButton("Create separate lesion model")
    s.research_fields_button = qt.QPushButton("Compare current-density maps…")
    pair(research, s.research_lesions_button, s.research_fields_button)
    s.research_current_button = qt.QPushButton("Compute current density / Jbrain…")
    research.addWidget(s.research_current_button)
    s.research_roast_button = qt.QPushButton("Export ROAST compatibility masks…")
    research.addWidget(s.research_roast_button)
    s.research_summary = text(
        "Research reports are saved under Documents/AutoUniform/Research."
    )
    research.addWidget(s.research_summary)
    s.research_open = qt.QPushButton("Open last research report")
    s.research_open.enabled = False
    research.addWidget(s.research_open)
    s.research_maps = qt.QComboBox()
    research.addWidget(s.research_maps)
    s.research_show = qt.QPushButton("Display selected diagnostic map")
    s.research_show.enabled = False
    research.addWidget(s.research_show)
    s.volumes = qt.QTableWidget(0, 4)
    s.volumes.setHorizontalHeaderLabels(
        ["Tissue", "Inside head mL", "Voxels", "Outside head mL"]
    )
    s.volumes.setEditTriggers(qt.QAbstractItemView.NoEditTriggers)
    s.volumes.setSelectionBehavior(qt.QAbstractItemView.SelectRows)
    s.volumes.setMinimumHeight(180)
    s.result_layout.addWidget(s.volumes)
    s.burden = text("")
    s.result_layout.addWidget(s.burden)
    s.review_box, review = section(s.result_layout, "Flagged regions and notes", True)
    s.queue = qt.QComboBox()
    review.addWidget(s.queue)
    s.previous_region = qt.QPushButton("Previous region")
    s.next_region = qt.QPushButton("Next region")
    pair(review, s.previous_region, s.next_region)
    s.notes = qt.QPlainTextEdit()
    s.notes.setPlaceholderText(
        "Notes for the opened project run. Notes do not edit or certify labels."
    )
    s.notes.setMaximumHeight(100)
    review.addWidget(s.notes)
    s.save_notes = qt.QPushButton("Save project notes")
    review.addWidget(s.save_notes)
    s.show_result_folder = qt.QPushButton("Open results folder")
    s.result_layout.addWidget(s.show_result_folder)
    s.result_layout.addStretch(1)

    s.setup_page, s.setup_layout = page(s, "Setup")
    s.setup_summary = text("Checking this computer…")
    s.setup_layout.addWidget(s.setup_summary)
    s.setup_layout.addWidget(
        text(
            "Choose what you need. One action prepares the required tools; existing models are reused."
        )
    )
    s.setup_goal = qt.QComboBox()
    s.setup_goal.addItems(
        [
            "Open saved results",
            "Analyze T1 + T2 scans",
            "T1-only GRACE · optional research",
        ]
    )
    s.setup_layout.addWidget(s.setup_goal)
    s.setup_steps = text("")
    s.setup_layout.addWidget(s.setup_steps)
    s.setup_checklist = text("")
    s.setup_layout.addWidget(s.setup_checklist)
    s.setup_action = qt.QPushButton("Check this computer")
    s.setup_action.setMinimumHeight(40)
    s.setup_layout.addWidget(s.setup_action)
    s.check_computer = qt.QPushButton("Check computer again")
    s.setup_layout.addWidget(s.check_computer)
    s.setup_manual, manual = section(s.setup_layout, "Individual setup tools", True)
    s.install_ubuntu = qt.QPushButton("Install Ubuntu support")
    s.prepare_python = qt.QPushButton("Prepare Python")
    pair(manual, s.install_ubuntu, s.prepare_python)
    s.open_ubuntu = qt.QPushButton("Open Ubuntu to finish account setup")
    manual.addWidget(s.open_ubuntu)
    s.install_ubuntu.visible = False
    s.prepare_python.visible = False
    s.open_ubuntu.visible = False
    s.install_review = qt.QPushButton("Prepare viewer")
    manual.addWidget(s.install_review)
    s.install_full = qt.QPushButton("Prepare full analysis")
    manual.addWidget(s.install_full)
    s.prepare_grace_button = qt.QPushButton("Prepare optional GRACE")
    manual.addWidget(s.prepare_grace_button)
    s.check_setup = qt.QPushButton("Check full analysis")
    manual.addWidget(s.check_setup)
    manual.addWidget(
        text(
            "Optional GRACE downloads separately licensed research weights. See MODELS_AND_DATA.md."
        )
    )
    s.setup_status = text("")
    s.setup_layout.addWidget(s.setup_status)
    s.advanced_setup, advanced = section(
        s.setup_layout, "Advanced setup · paths and environment", True
    )
    s.mode = qt.QComboBox()
    s.mode.addItems(["Linux processing", "Windows + WSL"])
    s.mode.setCurrentIndex(1 if os.name == "nt" else 0)
    advanced.addWidget(s.mode)
    s.settings = {}
    for key, title, default in [
        ("distribution", "Ubuntu environment · detected automatically", ""),
        ("base_python", "Python 3.12 command", "python3.12"),
        ("python", "Processing Python", ""),
        ("regions_python", "Region Python", ""),
        ("cache", "Model cache", ""),
        ("regions_cache", "Region model cache", ""),
        ("import_cache", "Imported result copies", ""),
        ("grace_python", "Optional GRACE Python", ""),
        ("grace_cache", "Optional GRACE model cache", ""),
    ]:
        s.settings[key] = s._field(advanced, title, key, browse=False)
        s.settings[key].text = default
    s.setup_layout.addWidget(
        text(
            "Downloads install into your user environments. MRI processing stays on this computer. Windows may request a restart when installing Ubuntu support."
        )
    )
    s.setup_layout.addStretch(1)
    s.layout.addStretch(1)

    for combo in [
        s.recent,
        s.history,
        s.modality,
        s.version,
        s.tissue,
        s.queue,
        s.mode,
        s.setup_goal,
    ]:
        combo.setSizeAdjustPolicy(qt.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        combo.setMinimumContentsLength(12)

    s.analyze.connect("clicked()", lambda: s.start_analysis(False))
    s.resume.connect("clicked()", lambda: s.start_analysis(True))
    s.reopen.connect("clicked()", s.open_selected)
    s.recover.connect("clicked()", s.recover_selected)
    s.history.connect("currentIndexChanged(int)", s._history_actions)
    s.open_project_button.connect("clicked()", s.open_project)
    s.open_result_button.connect("clicked()", s.open_existing)
    s.open_folder_button.connect("clicked()", lambda: s.open_existing(folder=True))
    s.stop.connect("clicked()", s.cancel)
    s.install_review.connect("clicked()", lambda: s.setup_runtime(False))
    s.install_full.connect("clicked()", lambda: s.setup_runtime(True))
    s.check_setup.connect("clicked()", s.check_runtime)
    s.setup_action.connect("clicked()", s.prepare_selected_setup)
    s.setup_goal.connect("currentIndexChanged(int)", s.refresh_setup_checklist)
    s.check_computer.connect("clicked()", s.detect_computer)
    s.install_ubuntu.connect("clicked()", s.launch_ubuntu_install)
    s.prepare_python.connect("clicked()", s.launch_python_setup)
    s.open_ubuntu.connect("clicked()", s.launch_ubuntu)
    s.new_analysis.connect("clicked()", s.show_participant)
    s.go_setup.connect("clicked()", lambda: s.tabs.setCurrentWidget(s.setup_page))
    s.open_recent_button.connect("clicked()", s.open_recent)
    s.copy_diagnostics.connect("clicked()", s.copy_diagnostics_text)
    s.show_result_folder.connect("clicked()", s.reveal_result_folder)
    s.open_diagnostic_logs_button.connect("clicked()", s.open_diagnostic_logs)
    s.save_notes.connect("clicked()", s.save_project_notes)
    s.previous_region.connect("clicked()", lambda: s.move_queue(-1))
    s.next_region.connect("clicked()", lambda: s.move_queue(1))
    s.queue.connect("currentIndexChanged(int)", s._jump_queue)
    for combo in [s.modality, s.version, s.tissue]:
        combo.connect("currentIndexChanged(int)", s._display)
    s.volumes.connect("cellDoubleClicked(int,int)", s._isolate)

    s.research_buttons = [
        s.start_grace_button,
        s.prepare_grace_button,
        s.research_qc_button,
        s.research_compare_button,
        s.research_lesions_button,
        s.research_fields_button,
        s.research_roast_button,
        s.research_current_button,
        s.research_open,
        s.research_show,
    ]
    s.start_grace_button.connect("clicked()", s.start_grace)
    s.prepare_grace_button.connect("clicked()", s.setup_grace)
    s.research_qc_button.connect("clicked()", s.research_qc)
    s.research_compare_button.connect("clicked()", s.research_compare)
    s.research_lesions_button.connect("clicked()", s.research_lesions)
    s.research_fields_button.connect("clicked()", s.research_field_pair)
    s.research_open.connect("clicked()", s.open_research_report)
    s.research_show.connect("clicked()", s.show_research_map)
    s.research_roast_button.connect("clicked()", s.research_roast_export)
    s.research_current_button.connect("clicked()", s.research_current_density)
