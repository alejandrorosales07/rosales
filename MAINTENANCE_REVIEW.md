# Review response · 0.25.1 candidate

| Review finding | Change and evidence |
|---|---|
| 0.24.5's flag was added outside the process wrapper | Reproduced with the real wrapper/CLI. `_worker` now marks the inner workbench command before wrapping. Regression tests execute the actual GUI launch method, wrapper and installed CLI. Native Slicer is rerun for this candidate. |
| Native script still emitted plain JSON | Its probe/cancel/restart workers now emit the same marked envelope, including split Unicode and trailing warning/progress cases. |
| Crash leaves a permanent lock | Kernel-lock crash/concurrency coverage is retained; descriptor close now runs even if explicit unlock errors. Linux crash/concurrent-writer tests execute; native Windows locking remains unexecuted here. |
| Result parsing confuses logs/progress with success | Exactly one marked terminal envelope is required. Missing, duplicate, malformed or truncated records fail; ordinary CLI JSON remains unchanged. The failure message points to diagnostics without promising a viewer update will fix it. |
| Many setup buttons | Setup has a goal selector, prerequisite checklist and one preparation action. Full setup chains its verification. Each original tool remains in collapsed Individual setup tools; advanced paths remain available. |
| Timer and 660 px cap | A coalesced Qt event controller sizes the panel on layout/resize/reparent events. It retains safe ancestor coordinates and cleans up its filters. Native Qt and Slicer layout/lifecycle regressions run. The elapsed timer only updates elapsed time. |
| Heavy 3D preview / repeated full label checks | Default exact surface stays unchanged. Optional smoothed/decimated display copies preserve source masks. A content proof is cached only while MRML/binary/reference tokens are unchanged; low-level binary and geometry edits invalidate/refuse it. Native tests execute these cases. |
| Diagnostic redaction removes useful error text | Quoted paths, known file extensions and error suffixes are handled before conservative fallback. Tests preserve error context, public URLs and units. Redaction remains best effort; local logs can contain identifying paths. |
| Dense source and duplicate copies | All owned Python is formatted with AST equivalence proof; frozen vendor files remain byte-identical. Shared desktop files remain generated from canonical backend files and checked against wheel/source/bundle. This is not a claim of a complete scientific/controller rewrite. |
| Test/source reproducibility | Full source includes tests, build scripts, machine-readable current records and CI. The small desktop ZIP is explicitly a runtime package. Current native records carry a desktop payload fingerprint so older tests cannot stand in for this candidate. |
| WSL filesystem/RAM risk | Existing read-only disk/RAM/cgroup advice and OOM guidance remain. No unvalidated automatic project migration or WSL memory edits were introduced. Actual laptop speed and Windows setup remain acceptance items. |
| Rights and missing documents | Model terms/registries, all referenced current guides and licenses are bundled. ForkNet permission remains unresolved. PUBLICATION.md includes a draft request; nothing was sent to its authors. |

TESTING.md and VALIDATION.json separate current execution from historical evidence. Models, thresholds, precision, inference order and saved mask semantics are unchanged. 0.24.5 is superseded because its untested wrapper layer broke real jobs.
