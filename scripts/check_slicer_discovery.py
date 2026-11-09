"""Test the actual scripted-module factory through --additional-module-paths."""

from pathlib import Path
import json, os, traceback
import slicer

try:
    module = slicer.modules.autouniform
    assert module.title == "Auto Uniform"
    widget = slicer.util.getModuleWidget("AutoUniform")
    assert widget is not None
    instance = widget
    assert instance.tabs.count == 4
    result = dict(
        status="passed",
        Slicer_version=slicer.app.applicationVersion,
        scripted_module_factory_loaded=True,
        widget_representation_created=True,
        OpenGL_rendering_tested=False,
    )
    Path(os.environ["AU_DISCOVERY_OUTPUT"]).write_text(
        json.dumps(result, indent=2) + "\n"
    )
    instance.cleanup()
    slicer.app.exit(0)
except BaseException as error:
    traceback.print_exc()
    Path(os.environ["AU_DISCOVERY_OUTPUT"]).write_text(
        json.dumps(
            dict(status="failed", error=str(error), traceback=traceback.format_exc()),
            indent=2,
        )
        + "\n"
    )
    slicer.app.exit(1)
