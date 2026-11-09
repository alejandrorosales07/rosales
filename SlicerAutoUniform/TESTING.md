# Rosales 0.25.1 validation

This is an acceptance-test candidate. The complete records and test suite are in the full source download, Rosales_Source_0251.zip. Its final evidence is in `records/release_0251/`; earlier records retain their original versions and do not substitute for current native checks.

## Repository setup on 9 November 2026

**Hosted CI is now complete:** Windows and Ubuntu each passed 30 portable checks, the installed Linux backend passed 592 tests with three optional FEM skips, and all six native Linux Slicer integration jobs passed. See [HOSTED_VALIDATION.md](https://github.com/alejandrorosales07/rosales/blob/main/HOSTED_VALIDATION.md) and `records/repository_setup_20261109/hosted_ci_success.json` for the exact commit and retained artifact hashes. The initial Windows checkout and missing Linux library failures were fixed without changing application source. The historical candidate counts and execution limits below describe the earlier archive; the new hosted results supersede their statements that hosted CI and Windows locking had not run.

The private source repository is [alejandrorosales07/rosales](https://github.com/alejandrorosales07/rosales). New repository checks are recorded separately in `records/repository_setup_20261109/` and in GitHub Actions. Counts below describe the imported candidate's recorded runs, not a fresh execution in this checkout. The portable model-free suite was rerun here with Python 3.12: **30 passed, 3 deselected**. Those three CLI/version cases require the backend dependencies and remain in the complete backend suite.

The user reported successful fresh processing, interactive 3D viewing/rotation and reopening on the Windows laptop. The recovered messages did not supply hardware versions or instrumented results. This report is preserved separately from observed automated results and does not close the full acceptance procedure.

## Software boundaries

The current source suite and installed wheel each pass **595 tests**, with zero failures/errors/skips and three existing SimpleITK/SWIG deprecation warnings. The optional three native FEM tests use separately hash-verified tools. Installed-resource checks verify package bytes and module origins. A clean viewing environment has no Torch, MONAI, h5py or SimpleITK, and performs verification/display rather than neural inference.

The production desktop launch chain is executed through its real process-control wrapper. Tests cover marked result records, trailing progress/warnings, failures, missing runtimes and a genuine fake older package whose CLI must never execute. A matching runtime reaches the CLI. Bootstrap probes remain independent of the newer CLI flag. Four assembly regressions also verify that missing, obsolete-only and mixed-version wheels are refused before the desktop payload is touched, while a single matching wheel is selected. Native Slicer exercises the failure-to-Setup route and confirms the Rosales product name.

A separate minimal Python environment exercises locks, diagnostics, resource checks and the model-free wrapper cases. The same cases are included in the hosted Windows/Ubuntu workflow, but hosted jobs have not been executed by this work. A CI definition is not a passing Windows run.

## Native application checks

Actual Slicer 5.12.4 / Qt 5.15.2 runs with the headless offscreen platform. Checks include scene lifecycle and repeated switching, setup goals and automatic verification, event-driven layout, correct categorical labels, ZIP import, optional GRACE's separate schema, QC/comparison/current-density/PDJ tools and proof-cache invalidation. Display smoothing remains off by default and uses a separate surface copy. Native masks and measurements are not smoothed.

The final packager requires current-payload evidence for the synthetic checks and saved ON00400 T1/T2/FLAIR/LST, ON01016 T1/T2 and ON01016 GRACE11 opening checks. Each native record carries the exact desktop Python/wheel fingerprint, software version, Slicer version and exit status. Missing/stale/failed evidence is rejected. These saved-result checks do not execute fresh neural inference or establish anatomical accuracy. Refer to the final records, not an intermediate console message, for completion.

This host needed separate system-library restoration after workspace maintenance. An initial restored patch also placed a wrapper variable in the wrong function; the launch-chain tests rejected it and it was corrected before the final source/installed/native checks. Neither transient state is distributed as a completed candidate.

## Unchanged scientific behavior

**66 backend/scientific Python syntax trees** outside three version/desktop-maintenance modules match the saved 0.25.0 release exactly. Three additional modules differ only in explicitly checked display-title literals for the Rosales name; their remaining syntax trees match. The **30 frozen vendor/non-code resources** remain byte-identical. A fresh mathematical before/after export comparison verifies **43 scientific artifacts**: categorical arrays, image headers/geometry/values, NRRDs, sparse arrays, CSVs and measurement reports. Version/provenance metadata may differ. Models, preprocessing, thresholds, refinement, precision, default thread settings and source masks are unchanged.

The earlier 0.25.0 entropy slab/full-reduction discrepancy (~5.8e-6) remains unexplained. An independent float64 reference was added without loosening the existing tolerance or changing the production calculation. The reproducible stress script ran **60 fresh processes / 1,800 trials**, using 1/2/4 CPU threads and the original seed. Maximum slab-vs-oracle error was ~1.85e-7, slab-vs-full ~1.19e-7, with zero failures. This is additional evidence, not a claimed root-cause fix. `scripts/check_entropy_reference.py` retains replay arrays if a future failure occurs.

## Limits and release decisions

Native Windows/WSL setup, Windows locking, interactive OpenGL rendering, user acceptance, hosted CI and a fresh full neural run have not been independently executed here. The reported laptop processing/3D/reopening results are described above. The app does not enable Intel GPU acceleration, alter WSL limits or automatically stage data on the Linux filesystem. No new laptop speedup is claimed.

No expert anatomical reference evaluation is established. Plausible contours, integration checks and exact export preservation do not establish correctness of predicted tissue identities. Third-party rights questions remain open; see THIRD_PARTY_REVIEW.md and PUBLICATION.md. No author message or researcher invitation was sent. The website remains owner-private with software downloads disabled.

SOURCE_PACKAGE.md gives reproduction/build/test commands. USER_ACCEPTANCE.md and `release_kit/ACCEPTANCE_RECORD_TEMPLATE.json` describe the next laptop acceptance test. Internal AutoUniform identifiers are retained for existing projects and environments; the visible product is Rosales.
