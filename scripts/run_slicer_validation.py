"""Run actual Linux Slicer checks against one consistent desktop payload.

Use --only to select jobs. Requires Slicer 5.12.4, Linux Python 3.12 and supplied
verified fixtures. Headless checks do not exercise Windows or OpenGL rendering.
"""

from pathlib import Path
import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def payload_hash():
    module = ROOT / "SlicerAutoUniform/AutoUniform"
    files = {
        p.relative_to(module).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(module.rglob("*"))
        if p.is_file() and p.suffix in {".py", ".whl"} and "__pycache__" not in p.parts
    }
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["slicer", "case", "descriptor", "python", "review-python", "output"]:
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ["grace-case", "grace-descriptor", "fields", "grace-archive"]:
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--only", nargs="+")
    args = parser.parse_args()
    if sys.platform != "linux":
        parser.error(
            "This runner validates Linux Slicer; use USER_ACCEPTANCE.md for Windows + WSL."
        )
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(
        AU_DESKTOP_TEST_CASE=str(args.case.resolve()),
        AU_DESKTOP_TEST_DESCRIPTOR=str(args.descriptor.resolve()),
        AU_DESKTOP_TEST_PYTHON=str(args.python.expanduser().absolute()),
        AU_DESKTOP_TEST_REVIEW_PYTHON=str(args.review_python.expanduser().absolute()),
        QT_QPA_PLATFORM="offscreen",
        QT_QPA_OFFSCREEN_NO_GLX="1",
    )
    if args.grace_case:
        env["AU_GRACE_TEST_CASE"] = str(args.grace_case.resolve())
        env["AU_GRACE_TEST_DESCRIPTOR"] = str(args.grace_descriptor.resolve())
    if args.fields:
        env["AU_RESEARCH_FIELD_FIXTURE"] = str(args.fields.resolve())
    if args.grace_archive:
        env["AU_GRACE_TEST_ARCHIVE"] = str(args.grace_archive.resolve())
    jobs = {
        "slicer_synthetic": ("check_slicer_desktop.py", "AU_DESKTOP_TEST_OUTPUT"),
        "saved_case": ("check_slicer_saved_case.py", "AU_DESKTOP_TEST_OUTPUT"),
        "lifecycle_synthetic": ("check_slicer_lifecycle.py", "AU_DESKTOP_TEST_OUTPUT"),
        "slicer_preview": ("check_slicer_preview.py", "AU_PREVIEW_OUTPUT"),
        "usability": ("check_slicer_usability.py", "AU_USABILITY_OUTPUT"),
    }
    if args.grace_case and args.fields:
        jobs["slicer_research"] = (
            "check_slicer_research.py",
            "AU_RESEARCH_TEST_OUTPUT",
        )
    if args.grace_case:
        jobs["slicer_GRACE"] = ("check_slicer_grace.py", "AU_GRACE_DESKTOP_OUTPUT")
    selected = args.only or list(jobs)
    if any(name not in jobs for name in selected):
        parser.error("Unknown job or missing its fixture arguments")
    fingerprint = payload_hash()
    version = json.loads(
        (
            ROOT / "SlicerAutoUniform/AutoUniform/Resources/Backend/bundle.json"
        ).read_text()
    )["software_version"]
    results = {}
    for name in selected:
        script, variable = jobs[name]
        result_path = output / (name + ".json")
        result_path.unlink(missing_ok=True)
        job_env = env | {
            variable: str(result_path),
            "XDG_CONFIG_HOME": str(output / ("qt_" + name)),
            "AU_LIFECYCLE_DISPLAY_MANAGERS": "1",
            "AU_LIFECYCLE_CYCLES": "4",
            "AU_USABILITY_PICTURE": str(output / "usability_start.png"),
        }
        started = time.monotonic()
        with (output / (name + ".log")).open("w") as log:
            process = subprocess.Popen(
                [
                    str(args.slicer.resolve()),
                    "--no-main-window",
                    "--no-splash",
                    "--ignore-slicerrc",
                    "--disable-cli-modules",
                    "--python-script",
                    str(ROOT / "scripts" / script),
                ],
                env=job_env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                code = process.wait(timeout=1200)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                code = -9
        record = (
            json.loads(result_path.read_text())
            if result_path.exists()
            else dict(status="failed", error="Slicer did not produce a test record")
        )
        if code != 0 or payload_hash() != fingerprint:
            record["status"] = "failed"
        record.update(
            exit_code=code,
            software_version=version,
            desktop_payload_sha256=fingerprint,
            seconds=time.monotonic() - started,
            host_platform=sys.platform,
        )
        result_path.write_text(json.dumps(record, indent=2) + "\n")
        results[name] = record["status"]
        print(
            json.dumps(
                dict(
                    job=name,
                    status=record["status"],
                    seconds=round(record["seconds"], 2),
                )
            ),
            flush=True,
        )
        if record["status"] != "passed":
            raise SystemExit(1)
    (output / "native_run.json").write_text(
        json.dumps(
            dict(
                status="passed",
                software_version=version,
                jobs=results,
                desktop_payload_sha256=fingerprint,
                Windows_native_tested=False,
                OpenGL_rendering_tested=False,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
