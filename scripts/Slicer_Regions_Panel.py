"""Run inside 3D Slicer to add anatomical regions to an existing participant."""

from pathlib import Path
import importlib.util

path = Path(__file__).with_name("Slicer_Pipeline_Panel.py")
spec = importlib.util.spec_from_file_location("_au_region_launcher", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
module.show_panel("regions")
