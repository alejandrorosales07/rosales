"""Run source tests against the already installed package, never a source import.

Invoke with the new environment's Python after installing its wheel and test
dependencies. Pass --source SOFTWARE_DIR --output RECORD.json.
"""

from pathlib import Path
import argparse, hashlib, importlib, json, sys, time
import pytest
import uniform_tissue_workbench as package


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    source = a.source.resolve()
    installed = Path(package.__file__).resolve().parent
    if installed.is_relative_to(source):
        raise RuntimeError("An installed wheel is required; source import detected")
    expected = source / "uniform_tissue_workbench"
    resources = []
    for path in expected.rglob("*"):
        if (
            not path.is_file()
            or "__pycache__" in path.parts
            or path.name.startswith(".")
        ):
            continue
        relative = path.relative_to(expected)
        target = installed / relative
        if not target.is_file() or path.read_bytes() != target.read_bytes():
            raise RuntimeError(
                "Installed resource differs from source: " + str(relative)
            )
        resources.append(
            dict(
                path=relative.as_posix(),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
        )
    results = {}

    class Recorder:
        def pytest_terminal_summary(self, terminalreporter, exitstatus, config):
            results.update(
                {
                    key: len(terminalreporter.stats.get(key, []))
                    for key in ["passed", "failed", "skipped", "error", "warnings"]
                }
            )

    start = time.perf_counter()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    code = pytest.main(
        [
            str(source / "tests"),
            "-q",
            "--junitxml=" + str(a.output.with_name("installed_tests.xml")),
        ],
        plugins=[Recorder()],
    )
    imports = {
        name: str(Path(module.__file__).resolve())
        for name, module in sys.modules.items()
        if name.startswith("uniform_tissue_workbench")
        and getattr(module, "__file__", None)
    }
    if any(not Path(path).is_relative_to(installed) for path in imports.values()):
        raise RuntimeError(
            "Tests imported a workbench module outside the installed wheel"
        )
    report = dict(
        software_version=package.__version__,
        installed_package=str(installed),
        source_package=str(expected),
        python=sys.version,
        pytest=pytest.__version__,
        exit_code=int(code),
        tests=results,
        seconds=time.perf_counter() - start,
        all_loaded_workbench_modules_from_installed_wheel=True,
        loaded_workbench_modules=len(imports),
        source_resources_match_installed=True,
        resource_count=len(resources),
        resources=resources,
    )
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2) + "\n")
    if code:
        raise SystemExit(code)


if __name__ == "__main__":
    main()
