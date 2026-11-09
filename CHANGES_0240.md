# Auto Uniform 0.24.0

This release changes the user workflow and supporting opening/setup code. Scientific segmentation and review policies are unchanged.

## Usability

- Start page for saved results, new scans, projects and recent locations.
- Direct participant ZIP import into verified cached copies; manifest-file opening; recognition of double-extracted folders and accidentally selected source/evidence/contact-sheet folders.
- Explicit participant selection when several completed results are found.
- Automatic Ubuntu detection, UTF-16 Windows output handling and guided Ubuntu 24.04/Python preparation.
- Selected results remain queued through Prepare viewer and open afterward.
- Existing configured environments and independent region-model caches are reused correctly.
- Editable participant names and unique project-folder suggestions from T1 filenames.
- Four focused tabs, internal page scrolling, visible status/progress/elapsed time/Stop, collapsed advanced settings and copyable diagnostics.
- Specific messages for missing prerequisites/inputs, interrupted downloads, integrity failures and missing tools.
- Launcher recognizes the observed slicer.org/3D Slicer 5.12.4 installation folder.
- Project-file selection and automatic opening of the latest completed run.

## Preserved behavior

All modalities, inference options, region/refinement behavior, tissue identities, thresholds, saved products, quantities, overlays, review navigation, histories/recovery/resume/notes and unsmoothed display surfaces remain available. No new participant inference was started. Participant exports are unchanged.

Against 0.23, 90 existing package files are byte identical. Only __init__.py (version) and cli.py (additional desktop-import command) changed among existing package files. The new desktop_experience.py supplies data-only conveniences. The native viewer implementation is byte identical.

## Verification

497 source tests and 497 installed-wheel tests pass with zero skips/failures. All 93 package source/resources match the installation; 51 loaded workbench modules came from that wheel. Actual Slicer 5.12.4 tests cover the synthetic fixture, both unchanged participants, private workers, saved-project controls, direct ZIP opening and viewer-setup handoff. Controlled QProcess fixtures cover Windows-style WSL responses.

Native Windows/WSL/UAC execution and OpenGL rendering remain untested here. These checks do not establish anatomical accuracy; see TESTING.md.
