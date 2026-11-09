# Rosales 0.25.1 · release candidate

The private source repository is initialized and its Windows/Ubuntu portable, installed backend and native Linux Slicer jobs have passed. See the [hosted validation record](https://github.com/alejandrorosales07/rosales/blob/main/HOSTED_VALIDATION.md) for the exact checked commit, counts and limits. Public downloads remain disabled pending the remaining release items.

Rosales brings MRI processing, verified results and anatomical review into one 3D Slicer workspace. This build is prepared for user acceptance testing. Publication is not yet signed off; see PUBLICATION.md.

Start with **QUICK_START.md**. On Windows, extract Rosales_Desktop_0251.zip completely, open its Rosales_Desktop folder and run **Launch_Rosales.cmd**. Setup now asks for your goal and provides one preparation button. Existing processing environments and model caches can be reused.

## What the software does

| Workflow | Inputs and result |
|---|---|
| Standard tissue analysis | T1 + T2 → whole-head mask, tissue prediction, optional regions and final refinement. The confirmed sparse ontology contains 14 tissue identities; channel 13 is withheld. |
| Optional WMH analysis | Add FLAIR → registered LST candidates, native-FLAIR burden and tissue/lesion measurements. Without FLAIR, WMH burden is unavailable. |
| Optional T1-only GRACE | Separate 11-tissue research model, environment, provenance and model terms. Its identities are not interchangeable with the standard ontology. |
| Review and recovery | Open participant ZIPs, extracted folders, manifests or projects; compare saved label versions, inspect every slice, navigate flags, record notes and recover interrupted work. |
| Measurements | Tissue voxel counts and volumes inside/outside the head; WMH volumes and available regional summaries. |
| QC and comparisons | Separate diagnostic reports/maps, aligned method comparisons, Dice and disagreement. These do not establish accuracy without a valid reference. |
| Electrical research tools | ROAST compatibility exports, optional multi-material FEM, current density/Jbrain and paired-field PDJ with source/units checks. Compatibility export is not a complete 15-tissue MATLAB ROAST run. |
| Cohorts and reproducibility | CLI processing with separate participant outputs, pinned model identities, integrity receipts, tests, build scripts and CI definitions. |

Predictions need anatomical review. This is research software; expert ground truth, clinical validation and perfect segmentation are not established. Input MRI and saved masks are preserved. Session display controls do not edit the saved results.

## Changes in this candidate

The 0.24.5 private-worker integration regression is fixed: the result flag reaches the inner command before process wrapping. Tests now execute the actual GUI launch method, real wrapper, shipped CLI and native Slicer. Setup is guided, panel sizing follows real layout events, and copied diagnostics preserve useful error text after redacted paths. An optional smoothed/decimated 3D preview works on a display copy; it is off by default. Cached categorical proofs invalidate after binary-label or MRI-geometry changes.

Models, preprocessing, inference precision, refinement, thresholds and default CPU settings are unchanged. Owned Python was formatted with syntax-tree equivalence checks. Historical speed measurements remain historical; no new laptop speedup or Intel GPU acceleration is claimed. Windows-mounted projects stay in place.

## Test and publish

USER_ACCEPTANCE.md is the complete Windows test procedure. TESTING.md distinguishes checks run for this candidate from older evidence. SOURCE_PACKAGE.md gives build/test commands; CLI_GUIDE.md covers cohorts. MAINTENANCE_REVIEW.md answers both reviews. PUBLICATION.md lists the remaining release decisions and third-party rights question.

The small desktop ZIP contains the runtime and guides. Rosales_Source_0251.zip contains the full source, tests, build scripts, CI and release records. No model weights or participant MRI are bundled.


The final product name is **Rosales**. Internal `AutoUniform` names and existing project files remain compatible. See THIRD_PARTY_REVIEW.md and `release_kit/` for release decisions and unsent drafts. Let an active older-version run finish before changing installations.
