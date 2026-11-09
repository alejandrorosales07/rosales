# Rosales changelog

## 0.25.1 · release candidate

- Refuse missing or mixed-version wheel inventories before changing the desktop bundle; the source archive now carries only the matching wheel.

- Rename the visible product to Rosales, with named launchers and archives. Preserve legacy project/module identifiers, settings and caches.
- Check the processing package version inside the real wrapper before sending newer CLI flags. Missing/old packages stop with actionable guidance and return to Setup.
- Cover old, missing and matching runtimes through the actual production launch chain and native Slicer.
- Add an independent float64 entropy reference and reproducible fresh-process stress tool without changing production inference or relaxing tolerance. The previous transient failure remains unexplained.
- Audit exact third-party/dependency metadata and prepare offline acceptance templates and unsent rights/invitation drafts.
- Prepare an owner-private website. Public downloads and messages remain disabled.

# Changes

## 0.25.0 · acceptance-test candidate

- Fixed the release-blocking 0.24.5 inner worker marker placement. Added actual GUI launch → private wrapper → real CLI regression coverage and reran native Slicer checks.
- Guided setup by goal, checklist and a primary preparation action; retained individual tools and advanced settings. Full preparation chains verification.
- Event-driven panel fitting replaces the resize poll and fixed 660 px cap, retaining safe ancestor mapping and shutdown cleanup.
- Added optional display-only surface smoothing/decimation (default off), with exact labels/measurements preserved and edit-aware verification caching.
- Improved diagnostic redaction context and lock descriptor cleanup. Formatted owned Python with AST-equivalence proof; frozen vendor and scientific semantics are preserved.
- Added current acceptance/publication instructions and stronger packaging gates. No public deployment or upstream rights approval is implied.

**0.24.5 is superseded/withdrawn for desktop use:** its isolated marker tests passed, but wrapped jobs did not receive the flag and real operations failed. Do not treat its unexecuted native checks as passing evidence.

## 0.24.5 — maintenance and reproducibility

- Project saves use operating-system locks. A terminated writer no longer leaves a permanent lock; live competing writers are still excluded. Existing empty lock files are accepted after all older Slicer sessions have been closed. Concurrent writers using a mixture of pre-0.24.5 and current lock protocols are not supported. The lock inode remains present to avoid a competing-writer race.
- Desktop workers use one explicitly marked terminal record. Trailing warnings and JSON progress are ignored; missing, malformed and duplicate terminal records are rejected. The public CLI continues to print ordinary JSON.
- Package metadata, the generated desktop version module, window title, diagnostics and packaging use one canonical version source. Existing configured environments are retained; new environments have stable names without an old release number.
- Setup/start preflight reports available processing memory and output-disk space. Low-resource warnings are advisory; an exit code alone does not prove an OOM kill. WSL limits are not modified.
- Copied diagnostics omit configuration paths and redact known participant values and absolute paths. Local troubleshooting logs remain complete. Review copied text before sharing.
- Desktop downloads include the guides, registries and license files referenced by their documentation. The source package includes test sources, recorded results and a ready-to-import GitHub Actions workflow; hosted CI is not claimed to have run.
- Maintenance components are formatted for readability. Scientific model, preprocessing, refinement, thresholds, CPU defaults and zero-smoothing behavior remain unchanged.

Automatic Linux-native staging, a new setup-controller/layout redesign, cohort GUI controls and display smoothing are not part of this maintenance release. Native Windows/WSL and GPU-rendered Slicer behavior still require testing on those systems. ForkNet+ reuse rights remain unresolved by the application's MIT license.

## Update from 0.24.2, 0.24.3 or 0.24.4

Close Slicer, extract SlicerAutoUniform_0245.zip into a new folder and run SlicerAutoUniform/Launch_Auto_Uniform.cmd. Choose Setup → Prepare viewer once to update the existing processing package. Existing configured environments and model caches are retained. Prepare optional GRACE again only if you use that separate environment; its cached weights are reused.

Open a completed project/result from Start. A saved result left at final verification can be opened without rerunning inference. Finish or resume processing with its matching older release before opening/saving that project in 0.24.5. The new persistent lock file is not compatible with the older save implementation. Changed code signatures must not be bypassed.

## 0.24.4

Optional GRACE11 integration, separate QC/comparison/lesion-model reports, current-density/PDJ tools, diagnostic overlays and display opacity controls. Full real GRACE inference and native Slicer lifecycle checks were executed for that release; see records/release_0244 in the full source package.

## 0.24.3

Bounded exact geometry reuse and slice-inventory views reduced measured verification/refinement overhead. All 50 compared scientific artifacts matched; this was not a benchmark of complete Windows laptop inference.

## 0.24.2

Qt 5.15.2 panel and native scene-lifecycle crash fixes, saved verification recovery and preservation of completed results before display. Older change records remain in the full source package.
