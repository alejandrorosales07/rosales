"""Native Qt 5 startup regression. Test-only dependency: PyQt5 with Qt 5.15.2.

Runs the actual _fit_panel method extracted from the production source, with
a separate main window and a detached module container, then reparents it.
Use --reproduce-old-crash on Linux to also demonstrate the previous segfault.
This does not run Slicer, OpenGL rendering, or scientific inference.
"""

from pathlib import Path
import argparse, ast, json, os, subprocess, sys, tempfile

ROOT = Path(__file__).resolve().parents[1]
RUNNER = """import resource,faulthandler,types,sys
resource.setrlimit(resource.RLIMIT_CORE,(0,0));faulthandler.enable()
from PyQt5 import QtWidgets,QtCore
app=QtWidgets.QApplication([])
class Window(QtWidgets.QMainWindow):
 @property
 def height(self):return super().height()
class Container(QtWidgets.QWidget):
 @property
 def height(self):return super().height()
main=Window();main.resize(1100,900)
owner=types.SimpleNamespace();owner.parent=Container();owner.parent.resize(500,900);owner.tabs=QtWidgets.QTabWidget(owner.parent)
qt=types.SimpleNamespace(QPoint=QtCore.QPoint)
slicer=types.SimpleNamespace(util=types.SimpleNamespace(mainWindow=lambda:main))
exec(open(sys.argv[1]).read())
_fit_panel(owner)
for i in range(500):
 owner.parent.setParent(main if i%2 else None)
 owner.parent.resize(500,700+i%250)
 _fit_panel(owner);app.processEvents()
assert 220<=owner.tabs.height()<=owner.tabs.window().height
print('500 detached/attached layout cycles completed; Qt '+QtCore.qVersion(),flush=True)
"""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--reproduce-old-crash", action="store_true")
    a = p.parse_args()
    module = ROOT / "SlicerAutoUniform/AutoUniform/AutoUniformLib/assistant.py"
    tree = ast.parse(module.read_text())
    cls = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "AssistantMixin"
    )
    method = next(
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_fit_panel"
    )
    source = ast.unparse(method) + "\n"
    a.output.parent.mkdir(parents=True, exist_ok=True)
    result = {}
    with tempfile.TemporaryDirectory(prefix="AutoUniform-startup-") as temp:
        temp = Path(temp)
        runner = temp / "runner.py"
        runner.write_text(RUNNER)
        safe = temp / "safe.py"
        safe.write_text(source)
        env = os.environ.copy()
        env["QT_QPA_PLATFORM"] = "offscreen"
        fixed = subprocess.run(
            [sys.executable, str(runner), str(safe)],
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        (a.output.parent / "startup_fixed.log").write_text(fixed.stdout + fixed.stderr)
        assert fixed.returncode == 0, fixed.stdout + fixed.stderr
        assert "Qt 5.15.2" in fixed.stdout
        result.update(
            status="passed",
            actual_Qt_version="5.15.2",
            production_layout_method_executed=True,
            detached_module_with_separate_main_window_passed=True,
            attachment_resize_cycles=500,
        )
        if a.reproduce_old_crash:
            old = source.replace(
                "window = self.tabs.window()",
                "window = slicer.util.mainWindow() or self.parent",
            )
            assert old != source
            unsafe = temp / "unsafe.py"
            unsafe.write_text(old)
            before = subprocess.run(
                [sys.executable, str(runner), str(unsafe)],
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            (a.output.parent / "startup_before_fix.log").write_text(
                before.stdout + before.stderr
            )
            assert before.returncode == -11 and "_fit_panel" in before.stderr, (
                before.returncode,
                before.stderr,
            )
            result.update(
                previous_code_reproduced_SIGSEGV=True,
                previous_exit_code=before.returncode,
            )
    result.update(
        native_Windows_Slicer_executed=False,
        OpenGL_rendering_tested=False,
        scientific_inference_executed=False,
    )
    a.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
