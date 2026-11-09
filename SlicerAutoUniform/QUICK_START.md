# Start Rosales 0.25.1

## Install or update on Windows

1. Close all older Rosales / Slicer windows. Extract **Rosales_Desktop_0251.zip** completely into a new permanent folder; keep its files together.
2. Open **SlicerAutoUniform** and double-click **Launch_Rosales.cmd**. If prompted, select the installed **Slicer.exe**, usually under your user folder at **AppData/Local/slicer.org/3D Slicer 5.12.4**. The launcher remembers it.
3. Rosales opens in Slicer. Its four tabs are **Start**, **Participant**, **Results** and **Setup**. The status and Stop control stay above the tabs.

If local policy prevents the launcher, open Slicer → Edit → Application Settings → Modules → Additional module paths, add this package's **SlicerAutoUniform/AutoUniform** folder, restart and select Segmentation → Rosales. Remove older AutoUniform module paths when updating. Do not move AutoUniform.py alone.

**0.24.5 is superseded because its wrapped workers could not return accepted results.** Update the app and its viewing tools together. Keep the old release if you must finish an incomplete processing run created with older code signatures. Open completed results in this candidate; start a new run for fresh processing. Do not run older and current writers against the same project simultaneously.

## Open an existing participant

1. On Start, select **Open saved result…** and choose the participant ZIP. Do not select a software ZIP. Existing examples include ON00400_Anatomy_0220.zip, ON01016_Anatomy_0220.zip and ON01016_GRACE11_0244.zip.
2. If Setup opens, leave its goal at **Open saved results**. Use the large button to prepare the computer/tools as described below. Your selected result is retained and opens automatically when viewing setup finishes.
3. Wait for verification. Results opens with MRI, named tissues and measurements. No inference runs just to open an existing result.

For an extracted result, use **Choose an extracted result folder…**. The outer folder is accepted when recognizable. Open saved result also accepts anatomy.json, pipeline.json, regions.json, review.json and GRACE prediction.json. An accidental source/evidence/contact-sheet child folder is corrected when its parent is recognizable. Multiple detected participants produce a selection dialog. ZIP imports go into a checked cache; the original ZIP remains unchanged.

## Prepare this computer

Setup checks the computer automatically. Choose one goal:

| Setup goal | Main action after the computer check |
|---|---|
| Open saved results | **Prepare viewing tools**; no neural weights needed. |
| Analyze T1 + T2 scans | **Prepare and check analysis tools**; downloads missing processing tools/models, then verifies them. |
| T1-only GRACE · optional research | **Prepare optional GRACE**; separate 11-tissue research environment and model terms. |

The checklist shows the current prerequisites. Use **Check computer again** after an external installation or restart. Missing prerequisites change the main button:

- **Install Ubuntu support** opens the Windows installer. Complete its prompts and restart Windows if requested. Open Ubuntu from the Start menu once to create your Linux account, then relaunch Rosales and check again.
- **Prepare Python in Ubuntu** opens the Python preparation terminal. Finish it, including your Linux password if requested, then check again.
- If Ubuntu is waiting for its first account, expand **Individual setup tools** and use **Open Ubuntu to finish account setup**, or open Ubuntu from Windows Start.

The installer supports Ubuntu 24.04 and Linux Python 3.12 with venv/ensurepip. Existing compatible Ubuntu is detected. **Individual setup tools** retains each original preparation/check command. **Advanced setup** retains environment mode, Ubuntu distribution, interpreter and cache paths. Processing Python and Region Python are the Linux environments' **bin/python** executables, not Slicer's Python. Slicer's embedded environment is not modified.

Internet is needed for missing packages/models. Existing configured environments and verified caches are reused. Processing stays on this computer. Resource warnings are advisory; the app does not change WSL memory limits or move projects automatically.

## Run a new standard analysis

1. In Setup, choose **Analyze T1 + T2 scans**, then **Prepare and check analysis tools**. Wait for **Setup verified**.
2. On Start, choose **Analyze scans…**. In Participant, select the participant's **T1** and **T2** NIfTI scans. Add **FLAIR** for WMH/LST analysis.
3. Review the suggested name and project folder. Both are editable. Keep a separate project/run for each participant.
4. Leave **Include regions and final tissue refinement** selected for the standard workflow. CPU threads (default 4) and optional CUDA remain under Advanced processing options.
5. Select **Analyze participant**. Follow the stage/progress above the tabs. Models and inputs are checked before processing; completed stages are saved with receipts.
6. The verified final result opens automatically. An error is reported if final refinement fails; an earlier mask is not silently substituted.

The standard tissue model requires T1 and T2. Without FLAIR, WMH is unavailable. T1-only research segmentation is under **Start → Optional T1-only research → T1-only GRACE…**, after preparing its separate tools. GRACE's 11 labels retain their own ontology. The standard model exposes 14 confirmed identities (IDs 1–12, 14 and 15); ID 13 is withheld. Zero inside the head remains unclassified.

## Inspect results

Select MRI, Label version and Tissue. Scroll over a slice to inspect adjacent slices; double-click a volume row to isolate its tissue. Overlays and 3D contains the head outline, LST candidates, withheld labels, changes, regions and 3D controls. Tissue-fill/3D-opacity sliders affect display only.

**Smooth 3D preview only** is optional and off by default. It smooths/decimates a separate surface copy; saved masks, 2D categorical labels and measurements remain exact. Select a single tissue for a smaller preview. A surface is not anatomical validation. Manual Slicer edits are session changes; reload the saved result to restore a verified view. Session edits are not silently exported as validated results.

The volume table shows inside/outside-head mL and voxel counts. WMH burden uses native FLAIR when available. Flagged regions and notes supports review navigation and project notes. Notes do not certify labels. Open results folder reveals the saved output.

Optional research tools in Results save separate QC, method-comparison, lesion-candidate and electrical-analysis reports. RESEARCH.md explains their inputs and units; FEM.md documents the optional solver. They are not added to ordinary participant processing.

## Return after a crash or interruption

Choose **Start → Open project…** and select **AutoUniform.project.json** in the project folder (normally Documents/Rosales/Projects unless changed). The latest completed run, or one left at final verification, opens after its prior worker is confirmed stopped. Opening a run at final verification does not rerun inference.

For another run, expand **Participant → Saved runs and recovery**. Use **Open selected run** for completed/verifying output. For interrupted processing, use **Recover interrupted run**, wait for its private workers to stop, then **Resume selected run** in the matching software version. Keep the run/control files. **Stop** cancels the current private task; wait for cancellation before resuming.

If a step fails, read the visible status and Details and diagnostics. **Copy diagnostics** redacts paths/known names and keeps error context; review the copied text before sharing. Local logs remain complete and can contain paths/names. Nothing is sent automatically.

## Linux and technical use

Run **bash Rosales_Desktop/launch_rosales.sh /absolute/path/to/Slicer**. Select an existing Linux Python 3.12 command in Advanced setup if needed. See SOURCE_PACKAGE.md and CLI_GUIDE.md for source, tests and batch processing. USER_ACCEPTANCE.md provides the complete Windows acceptance test. Native Windows/WSL and interactive OpenGL remain to be tested by the user for this candidate.
