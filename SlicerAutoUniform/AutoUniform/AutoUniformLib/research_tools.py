"""Guided optional tools, using the same isolated private-worker lifecycle."""

from pathlib import Path
import hashlib, json, posixpath, re
import qt, slicer
from . import workflow as w, experience as x


class ResearchMixin:
    def _research_paths(self):
        if not self.viewer or not self.descriptor:
            raise ValueError("Open a saved tissue result first")
        if self.viewer.dirty:
            raise ValueError(
                "Reload the saved result before comparing labels edited in this session"
            )
        base = w.relative_path(
            self.review_root, self.descriptor["manifest_path"], must_exist=True
        ).parent
        manifest = w.relative_path(
            self.review_root, self.descriptor["manifest_path"], must_exist=True
        )
        if w.digest(manifest) != self.descriptor["manifest_sha256"]:
            raise ValueError(
                "Saved result checksum changed; reopen the original result"
            )
        if self.descriptor["result_kind"] == "grace":
            case = base / "review_case"
            prediction = w.read_json(manifest)
            if (
                w.digest(case / "case.json")
                != prediction["sha256"]["review_case/case.json"]
            ):
                raise ValueError("GRACE review checksum changed")
            record = w.read_json(case / "case.json")
            paths = {}
            for key, role in [
                ("MRI", "MRI"),
                ("labels", "tissue_labels"),
                ("uniform", "Uniform"),
            ]:
                relative = record["artifacts"][role]
                path = w.relative_path(case, relative, must_exist=True)
                if w.digest(path) != record["sha256"][relative]:
                    raise ValueError("GRACE source checksum changed: " + key)
                paths[key] = path
            return paths, "grace11"
        if self.descriptor["result_kind"] != "anatomy":
            raise ValueError(
                "Open a final refined tissue result to use guided research tools"
            )
        key = self.version_keys[self.version.currentIndex]
        name = {
            "tissues": "tissues_revised.nii.gz",
            "original": "source/tissues.nii.gz",
            "previous": "evidence/previous_tissues.nii.gz",
        }[key]
        paths = dict(
            MRI=base / "source/T1.nii.gz",
            labels=base / name,
            uniform=base / "source/Uniform.nii.gz",
        )
        for key, name in [
            ("FLAIR", "FLAIR"),
            ("lesion", "WMH_on_T1"),
            ("regions", "regions"),
        ]:
            p = base / "source" / (name + ".nii.gz")
            if p.is_file():
                paths[key] = p
        record = w.read_json(manifest)
        expected = {
            "MRI": record["source_sha256"]["T1"],
            "uniform": record["source_sha256"]["Uniform"],
        }
        label_relative = paths["labels"].relative_to(base).as_posix()
        expected["labels"] = (
            record["source_sha256"]["tissues"]
            if label_relative == "source/tissues.nii.gz"
            else record["sha256"][label_relative]
        )
        for role, source in [
            ("FLAIR", "FLAIR"),
            ("lesion", "WMH_on_T1"),
            ("regions", "regions"),
        ]:
            if role in paths:
                expected[role] = record["source_sha256"][source]
        if any(w.digest(path) != expected[role] for role, path in paths.items()):
            raise ValueError(
                "Research source checksum changed; reopen the original saved result"
            )
        return paths, "forknet14"

    def _research_output(self, operation, inputs, settings):
        name = self.descriptor["case_name"] if self.descriptor else "T1_only"
        name = re.sub("[^A-Za-z0-9_.-]+", "_", name)[:60] or "Participant"
        identity = hashlib.sha256(
            json.dumps(
                [
                    operation,
                    {k: w.digest(v) for k, v in inputs.items()},
                    settings,
                    x.APP_VERSION,
                ],
                sort_keys=True,
            ).encode()
        ).hexdigest()[:16]
        parent = (
            Path(
                str(
                    qt.QStandardPaths.writableLocation(
                        qt.QStandardPaths.DocumentsLocation
                    )
                )
            )
            / "Rosales/Research"
        )
        return parent / (name + "_" + operation + "_" + identity)

    def _run_research(self, operation, inputs, settings):
        output = self._research_output(operation, inputs, settings)
        args = [
            "-m",
            "uniform_tissue_workbench",
            "research",
            operation.replace("_", "-"),
            "--output",
            self.mapped(output),
            "--resume",
        ]
        for key, path in inputs.items():
            args += [
                "--mri"
                if key == "MRI"
                else "--flair"
                if key == "FLAIR"
                else "--" + key.replace("_", "-"),
                self.mapped(path),
            ]
        for key, value in settings.items():
            args += ["--" + key.replace("_", "-"), str(value)]

        def complete(text):
            manifest = w.worker_result(text)
            if (
                manifest.get("format") != "auto-uniform-research-v1"
                or manifest.get("status") != "complete"
            ):
                raise ValueError("Research result was not completed and verified")
            self.research_output = output
            self.research_record = manifest
            self.research_maps.clear()
            self.research_map_names = list(manifest["overlays"])
            self.research_maps.addItems(
                [n.replace("_", " ") for n in self.research_map_names]
            )
            rows = w.read_json(output / "results.json")["rows"]
            self.research_summary.text = (
                str(len(rows))
                + " report rows saved. Open the report or display a diagnostic map below."
            )
            self.research_open.enabled = True
            self.research_show.enabled = bool(self.research_map_names)
            self.status.text = "Optional research results saved and verified."
            self.research_box.collapsed = False
            self._idle()

        self._worker(
            w.argument(self.config()["python"]),
            args,
            "Running optional " + operation.replace("_", " "),
            complete,
        )

    def research_qc(self):
        try:
            paths, schema = self._research_paths()
            self._run_research(
                "qc",
                {
                    k: paths[k]
                    for k in ["MRI", "labels", "uniform", "regions"]
                    if k in paths
                },
                dict(schema=schema),
            )
        except Exception as error:
            self._error(str(error))

    def research_compare(self):
        try:
            paths, schema = self._research_paths()
            choices = [
                "Same tissue definitions",
                "GRACE 11 tissues",
                "ForkNet 14 confirmed tissues",
                "Binary lesion masks",
            ]
            selected = qt.QInputDialog.getItem(
                self.parent,
                "Compare methods",
                "Definition of the comparison file",
                choices,
                0,
                False,
            )
            if not selected:
                return
            inputs = dict(MRI=paths["MRI"], a=paths["labels"])
            target = {
                "Same tissue definitions": schema,
                "GRACE 11 tissues": "grace11",
                "ForkNet 14 confirmed tissues": "forknet14",
                "Binary lesion masks": "binary",
            }[str(selected)]
            if target == "binary":
                a = qt.QFileDialog.getOpenFileName(
                    self.parent,
                    "Choose binary lesion mask A",
                    "",
                    "NIfTI (*.nii *.nii.gz)",
                )
                if not a:
                    return
                inputs["a"] = Path(str(a))
                schema = "binary"
            b = qt.QFileDialog.getOpenFileName(
                self.parent,
                "Choose comparison mask B on the same T1 grid",
                "",
                "NIfTI (*.nii *.nii.gz)",
            )
            if not b:
                return
            inputs["b"] = Path(str(b))
            self._run_research(
                "compare", inputs, dict(schema_a=schema, schema_b=target)
            )
        except Exception as error:
            self._error(str(error))

    def research_lesions(self):
        try:
            paths, schema = self._research_paths()
            if "FLAIR" not in paths or "lesion" not in paths:
                raise ValueError(
                    "This tool requires supplied FLAIR and its aligned LST candidate mask"
                )
            self._run_research(
                "lesions",
                {k: paths[k] for k in ["MRI", "labels", "uniform", "FLAIR", "lesion"]},
                dict(schema=schema, assumption="separate_candidate"),
            )
        except Exception as error:
            self._error(str(error))

    def research_field_pair(self):
        try:
            paths, schema = self._research_paths()
            files = {}
            for key, title, pattern in [
                (
                    "nonlesion",
                    "Non-lesion current-density map",
                    "NIfTI (*.nii *.nii.gz)",
                ),
                (
                    "lesion",
                    "Lesion-model current-density map",
                    "NIfTI (*.nii *.nii.gz)",
                ),
                ("metadata", "Paired simulation provenance", "JSON (*.json)"),
                (
                    "exclude",
                    "Lesion mask to exclude from both simulation ROIs",
                    "NIfTI (*.nii *.nii.gz)",
                ),
            ]:
                value = qt.QFileDialog.getOpenFileName(self.parent, title, "", pattern)
                if not value:
                    return
                files[key] = Path(str(value))
            files.update(MRI=paths["MRI"], labels=paths["labels"])
            if "regions" in paths:
                files["regions"] = paths["regions"]
            self._run_research("fields", files, dict(schema=schema))
        except Exception as error:
            self._error(str(error))

    def research_current_density(self):
        try:
            paths, schema = self._research_paths()
            inputs = {k: paths[k] for k in ["MRI", "labels"]}
            for key, title, pattern in [
                (
                    "electric_field",
                    "Electric-field magnitude or RAS vector map",
                    "NIfTI (*.nii *.nii.gz)",
                ),
                (
                    "conductivity",
                    "Isotropic conductivity map in S/m",
                    "NIfTI (*.nii *.nii.gz)",
                ),
                ("metadata", "Current-density source provenance", "JSON (*.json)"),
            ]:
                value = qt.QFileDialog.getOpenFileName(self.parent, title, "", pattern)
                if not value:
                    return
                inputs[key] = Path(str(value))
            self._run_research("current_density", inputs, dict(schema=schema))
        except Exception as error:
            self._error(str(error))

    def research_roast_export(self):
        try:
            paths, schema = self._research_paths()
            value = qt.QFileDialog.getOpenFileName(
                self.parent,
                "Choose explicit ROAST tissue mapping assumptions",
                "",
                "JSON (*.json)",
            )
            if not value:
                return
            inputs = {k: paths[k] for k in ["MRI", "labels", "uniform"]}
            inputs["mapping"] = Path(str(value))
            self._run_research("roast_export", inputs, dict(schema=schema))
        except Exception as error:
            self._error(str(error))

    def open_research_report(self):
        if getattr(self, "research_output", None):
            qt.QDesktopServices.openUrl(
                qt.QUrl.fromLocalFile(str(self.research_output / "REPORT.html"))
            )

    def show_research_map(self):
        try:
            if not self.viewer or not getattr(self, "research_record", None):
                raise ValueError("Create or open a research report first")
            paths, _ = self._research_paths()
            if w.digest(paths["MRI"]) != self.research_record["input_sha256"]["MRI"]:
                raise ValueError(
                    "This diagnostic belongs to a different MRI; run the research tool for the current participant"
                )
            source = self.research_record["input_sha256"].get("labels")
            if source is not None and source != w.digest(paths["labels"]):
                raise ValueError(
                    "This diagnostic belongs to a different label version; select that version or rerun the tool"
                )
            key = self.research_map_names[self.research_maps.currentIndex]
            asset = self.research_record["overlays"][key]
            path = w.relative_path(self.research_output, asset["path"], must_exist=True)
            if w.digest(path) != asset["sha256"]:
                raise ValueError(
                    "Research diagnostic map changed; run the research tool again"
                )
            self.viewer.replace_research_overlay(asset, path)
            self.overlay_checks["research"].enabled = True
            self.overlay_checks["research"].checked = True
            self._display()
        except Exception as error:
            self._error(str(error))

    def setup_grace(self):
        try:
            if not self.computer_ready:
                self.tabs.setCurrentWidget(self.setup_page)
                self.detect_computer(on_ready=self.setup_grace)
                return
            bundle, metadata = self.verify_bundle()
            base = w.argument(self.config()["base_python"])
            remote = self.mapped(bundle)
            code = w.python_probe_code()

            def discovered(text):
                info = w.worker_result(text)
                if info["version"] != [3, 12] or info["platform"] != "linux":
                    raise ValueError("Optional GRACE requires Linux/WSL Python 3.12")
                home = info["home"]
                runtime = x.environment_directory(
                    self.config()["grace_python"],
                    posixpath.join(home, ".venvs/auto_uniform_grace"),
                )
                cache = self.config()["grace_cache"] or posixpath.join(
                    home, ".cache/auto-uniform/models/grace"
                )
                self.grace_backend_version = ""
                self.settings["grace_python"].text = runtime + "/bin/python"
                self.settings["grace_cache"].text = cache
                self._save_settings()
                args = [
                    remote + "/install_grace.py",
                    "--environment",
                    runtime,
                    "--workbench-wheel",
                    remote + "/" + metadata["wheel"],
                    "--cache",
                    cache,
                    "--download-research-weights",
                ]

                def done(*unused):
                    self.grace_backend_version = x.APP_VERSION
                    self._save_settings()
                    self.setup_status.text = (
                        "Optional GRACE is ready. Use T1-only GRACE from Start."
                    )
                    self.refresh_setup_checklist()
                    self._idle()

                self._worker(
                    base, args, "Preparing optional GRACE research tools", done
                )

            self._worker(
                base, ["-c", code], "Checking optional GRACE environment", discovered
            )
        except Exception as error:
            self._error(str(error))

    def start_grace(self):
        try:
            if (
                not self.config()["grace_python"]
                or not self.config()["grace_cache"]
                or getattr(self, "grace_backend_version", "") != x.APP_VERSION
            ):
                self.tabs.setCurrentWidget(self.setup_page)
                self.setup_goal.setCurrentIndex(2)
                self.status.text = "Use Prepare optional GRACE, then return to Start."
                return
            value = qt.QFileDialog.getOpenFileName(
                self.parent,
                "Choose T1 for optional GRACE",
                "",
                "NIfTI (*.nii *.nii.gz)",
            )
            if not value:
                return
            mri = Path(str(value))
            output = self._research_output("grace", {"MRI": mri}, {"engine": "grace11"})
            python = w.argument(self.config()["grace_python"])
            weights = self.config()["grace_cache"].rstrip("/") + "/GRACE_MONAI150.pth"
            args = [
                "-m",
                "uniform_tissue_workbench",
                "grace-research",
                "--mri",
                self.mapped(mri),
                "--output",
                self.mapped(output),
                "--weights",
                weights,
                "--case-name",
                mri.name.split(".")[0],
                "--threads",
                str(self.threads.value),
            ]

            def complete(text):
                if w.worker_result(text).get("status") != "complete":
                    raise ValueError("GRACE did not complete")
                self.project = self.run_record = None
                self.open_source = output
                descriptor = (
                    Path(self.temp.name)
                    / ("grace-" + __import__("uuid").uuid4().hex)
                    / "descriptor.json"
                )
                # GRACE has the same verified viewing API in its isolated environment.
                previous = self.settings["python"].text
                self.settings["python"].text = python
                try:
                    self.inspect_result(output, descriptor)
                finally:
                    self.settings["python"].text = previous

            self._worker(python, args, "Running optional T1-only GRACE", complete)
        except Exception as error:
            self._error(str(error))
