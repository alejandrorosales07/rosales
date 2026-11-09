# Rosales GitHub upload package

Prepared 9 November 2026 for the existing private repository:
https://github.com/alejandrorosales07/rosales

This package contains Rosales 0.25.1 application source, tests, the Slicer extension, its code-only backend wheel, installers, build scripts, notices and release records. It excludes local environments, build directories, model weights and participant MRI. `UPLOAD_MANIFEST.json` lists the exact files and SHA-256 hashes, excluding the manifest itself.

The intended GitHub change is one commit importing this package at the repository root and replacing the starter README. Repository visibility stays private. The included workflow runs on push: portable checks on Windows and Ubuntu, the installed Linux backend suite and headless native Slicer checks with generated phantoms. No GitHub release, public download, website access change, invitation or message is included.

## Changes prepared

- Added `libxcb-cursor0` to the native Slicer CI prerequisites.
- Kept the Windows and Ubuntu matrix jobs independent and retained their JUnit evidence as separate artifacts.
- Verified pinned action commits against the official GitHub repositories.
- Added Git ignore and line-ending rules for development.
- Recorded import provenance and the user's reported successful processing, 3D viewing and reopening separately from automated results.
- Updated readiness documentation without changing application source, segmentation settings or numerical defaults.

## Checks completed locally

- Clean Python 3.12 portable suite: **30 passed, 3 deselected**.
- Rebuilt wheel and clean installed backend suite: **592 passed, 3 skipped, 0 failed/errors**. The three skipped FEM cases require separately verified GetDP/CGAL binaries.
- Verified 102 installed package resources against the source and confirmed all loaded application modules came from the installed wheel.
- Rebuilt the desktop archive and verified every archived member hash.
- Parsed the workflow YAML and checked its platform matrix, action pins and Slicer prerequisite change.

Evidence is under `records/repository_setup_20261109/`. Earlier candidate evidence remains historical. The rebuilt wheel contains identical application resources but its archive hash can differ; this package is repository preparation, not a new signed-off software release. The historical `RELEASE.json` describes the imported candidate and is not a checksum receipt for this new upload package.

## Pending

The source upload was blocked by automatic approval review, which could not establish authorization for the exact source/release payload. No repository update or hosted CI run has been made. After upload, inspect actual job results for the exact new commit; the local passes above are not hosted Windows or native Slicer passes.

The remaining acceptance evidence and third-party model/integration terms in `PUBLICATION.md` remain open. The existing Rosales website is owner-private and public software downloads remain disabled. No author or researcher has been contacted.
