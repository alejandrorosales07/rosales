# Code ownership and generated boundaries

| Source of truth | Generated / consumers |
|---|---|
| software/uniform_tissue_workbench/_version.py | Wheel metadata, desktop version, titles, archive names. |
| desktop_workflow.py, desktop_experience.py, scene_geometry.py | AutoUniformLib/workflow.py, experience.py, geometry.py and the bootstrap workflow copy; package_desktop.py copies/checks them. |
| software/uniform_tissue_workbench scientific modules | The wheel and its installed runtime; Slicer delegates processing through the private worker protocol. |
| SlicerAutoUniform/AutoUniform/AutoUniform.py | GUI process/project controller; actual launch-method tests cover the inner command and wrapper. |
| AutoUniformLib/interface.py, assistant.py, viewer.py, research_tools.py | UI construction, guided setup/layout, exact native display and optional research actions. |
| Root installers/requirements/model notices | Backend resource copies in the desktop bundle. |
| Tests/scripts/current records | Reproducible evidence; older records keep their original release labels. |

The frozen vendor/uniform0100 code is excluded from mechanical formatting and remains byte-identical. New source changes belong in canonical files. Generated copies must match source before release; tests must exercise the assembled wrapper/runtime boundary as well as isolated helpers.
