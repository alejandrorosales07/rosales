# Native every-label review — 0.22.0


## Verification contract added in 0.22

The segmentation policy below is retained from 0.21. Original scans, head foreground, raw tissues and lesion masks remain separate from derived corrections. Every newly exported child is verified before its folder is published.

The verifier requires a complete inventory of scientific outputs and explicit identities for every native source image used. It checks original/parent and base-stage provenance, the recorded counts and protected-voxel data. It independently regenerates tissue-volume JSON, inside/outside-Uniform quantities, every-label slice/volume CSVs, full native slice inventories, transition counts, class/component inventories, pre/post quality summaries and spatial-review CSVs. JSON scalar types remain significant. Correct byte hashes alone do not establish that a derived number agrees with the voxels.

Stage declarations must agree with the actual files and inventory. Every-label artifacts cannot silently become a legacy base review by removing or falsifying a metadata flag. Linked review artifacts require their exact declared format; v0.22 every-label exports require linked review support. Queue and lesion report scalar types remain significant even when the optional HTML viewer is omitted.

A bounded reader decodes the workbench's attached 3-D NRRD format. Original, previous, revised and diagnostic Slicer segmentations must agree with the scientific arrays and exact native RAS geometry. Segment names, IDs, inclusive extents, review status and zero-smoothing/decimation parameters are checked. Native NIfTI-2 MRI viewer copies must preserve actual scientific intensities. Bounds are computed without allocating coordinates for every occupied voxel.

The offline HTML arrays are decoded with bounded decompression and compared against all categorical maps and the stated display-only MRI windows. Its tissue schema, counts, flags, queue and LST reports must match the verified files. New exports also require the release's expected viewer template. Legacy 0.21 viewer payloads remain readable while their earlier template is retained. Browser canvas/DOM functionality is tested separately; no browser layout or Slicer GUI session was run.

Reference comparisons apply the same typed metric and CSV consistency checks. Declarations that anatomical accuracy was measured, labels were smoothed, or expert review was completed cannot be manufactured by changing replay metadata. The supplied participants still have no expert voxel reference.

These are consistency checks on supplied data and deterministic derivations. They are not cryptographic authentication of an external source or a certificate of anatomical correctness. A changed input with newly fabricated evidence is not made trustworthy by internally matching hashes. Independent acquisition, annotation and validation remain necessary.

## Data and identity

The workflow creates a separate reversible child review. MRI, Uniform, raw tissues, region support, independent regions and lesion masks are copied byte for byte. Final labels retain the exact native grid, coded qform/sform and sparse source IDs. Uniform represents whole-head foreground, including internal spaces. Zero inside Uniform is unclassified; it is not automatically filled, assumed air, or removed from the head.

All 14 confirmed named classes are audited throughout the native field of view. Unnamed candidate output 13 remains excluded. No lens or internal-air identity is invented. The original ON00400 MRI is already defaced. Missing measurements cannot be recovered by making a visually complete head surface.

## Global score competition

Base candidate rules use independent brain support and compartments: brain labels more than 5 mm outside support, incompatible/zero labels in a compartment more than 2 mm inside its boundary, and strict cerebral/cerebellar same-kind mix-ups. The inferior guard is 3 mm above the lowest atlas brainstem RAS-S position. Existing native-T1 lesion candidates are protected.

A base named replacement must agree with its allowed anatomical alternative, have global all-14 mean sigmoid at least .60, global runner-up margin at least .10, and win globally in at least two planes at score .50 or higher. Earlier code compared only allowed alternatives; this could promote a label while a disallowed class had stronger evidence. This release requires global competition before applying the anatomical gate. Thresholds are operational and uncalibrated. Legacy saved exports retain their original replay policy.

Full-head inference samples all foreground voxels in axial, coronal and sagittal predictions. The compact cache stores float32 means for every class, global plane winners, and selected-mean-winner scores from all three planes. Every acceptance-policy input was compared bit for bit with raw full scores. The cache retains exact prepared MRI cubes, preparation/source hashes and all 12 pinned model hashes. It is sufficient to replay policy, not to recover every individual per-plane nonwinning class score.

The added named refinement requires global mean >=.90, runner-up margin >=.20, all three global winners agreeing and selected-class score >=.80 in every plane. Both T1 and aligned T2 must have positive measurements; lesions are protected and anatomical gates still apply. Originally brain-labelled voxels need >3 mm exterior support distance before an extracranial replacement. Strict cores use >2 mm distance. New assignments from zero also require the inferior guard and at least one MRI measurement at or above its head median. The added stage does not reassign source/current dura or vessel labels through neural self-agreement, and does not introduce those two identities from another class.

## Explicit withholding and preservation

Unsupported nonzero base exterior/core candidates without an accepted named identity become unclassified. Separate WM-family components (6/8) are withheld only when they have zero brain-support overlap and every voxel remains in Uniform, above the inferior guard and outside protected lesions. Any support/protection preserves the whole 26-connected component. A broad WM/support mismatch refuses this step.

Separate GM-family components (7/9) additionally need every voxel at least 2 mm outside support. The same whole-component protection and broad-overlap refusal apply. Extracranial identities 1–5/12/14 more than 2 mm inside the combined region-derived brain envelope can be withheld, subject to the guard and lesion protection. Using the combined envelope prevents internal atlas parcel boundaries from hiding an intracranial fat/skin prediction.

A narrow exterior exclusion applies only to predictions more than 2 mm outside Uniform, outside independent support, with both T1 and aligned T2 nonpositive and no protected lesion. All other outside-Uniform predictions remain available and flagged for review. Uniform itself is unchanged. No mask smoothing, erosion/dilation, contour rounding, blanket hole filling, size threshold or keep-only-largest cleanup is applied. Component withholding concerns tissue identity, not deletion of head foreground.

| Change code | Meaning | Display |
|---|---|---|
| 1 / 2 / 3 | Base exterior / core / compartment named refinement | Green |
| 4 | Unsupported base incompatible identity withheld | Orange |
| 5 | Unsupported separate WM identity withheld | Orange |
| 6 | Strong globally supported named refinement | Green |
| 7 | Unsupported separate GM identity withheld | Orange |
| 8 | Narrow unobserved exterior exclusion | Red |
| 9 | Deep combined-brain-envelope identity withheld | Orange |

Do not classify all codes >=4 as unknown: code 6 is named and code 8 is exterior. `unclassified_head.nii.gz` contains newly withheld identities only; all unknown foreground is counted separately. Sparse decision records distinguish evidence available from evidence actually used. Anatomical withholding never fabricates a replacement or calibrated confidence.

## Audit, review and quantities

`all_label_flags.nii.gz` is an exact uint16 bitmask: outside Uniform, unknown foreground, far exterior brain, strict core/compartment conflicts, original disagreement/low scores, within-class intensity tails, acquisition edges, small components, strong neural alternatives, nonpositive MRI, ventricle conflicts and combined-envelope conflicts. Intensity tails and small components are diagnostic signals, not verified errors or deletion rules. Every class has counts, volumes, intensity profiles, component summaries and full neural coverage counts. The CSV includes every label on every orthogonal slice, including empty slices.

The spatial queue assigns each eligible voxel to one review region, based on identity, tier and 26-connectivity. Core/envelope/ventricle conflicts lead, followed by newly withheld identities and exterior/strong-alternative candidates. The representative is an actual region voxel nearest its physical centroid. Region size orders review within a tier; it does not trigger changes. A C-contiguous working layout avoids repeated full-volume copies for NIfTI arrays stored in Fortran order. Queue maps, JSON and CSV are bound to exact source/label/flag/schema hashes.

`review.html` contains all native labels and optional aligned FLAIR, before/after views, per-tissue filtering, queue/lesion navigation and version-bound notes. MRI-only 8-bit display quantization does not alter scientific images. Notes are not anatomical edits. Unsupported/stale note files are refused. Browser layout was not tested; Node functional canvas/DOM checks cover the controls and exact overlay pixels.

`all_label_volumes_and_review.csv` and the HTML report volumes inside Uniform. Legacy `tissue_volumes.json` reports all stored named label voxels and separately counts those inside and outside Uniform. `volume_ml` there covers the full label map; use `voxels_inside_Uniform * native_voxel_volume_ml` for head-contained values. Unknown foreground and newly withheld volume are explicit. Do not sum both as separate disjoint categories: newly withheld foreground is a subset of unknown foreground.

`WMH_final_tissue_review.json` remeasures frozen LST candidates on their original FLAIR grid and reports overlap with the current tissue labels on T1. It protects original source masks and every tissue label at mapped lesion voxels. Nearest-neighbor grid mapping can change voxel counts. Missing FLAIR gives null/unavailable burden; an observed empty binary mask gives measured zero. Clusters and tissue overlap do not confirm a diagnosis or establish a clinical normal range. No new LST inference or FLAIR normalization was performed in this update.

## Verification and limits

`anatomy-verify` hashes source/output files, replays both stages from frozen scores, reconstructs exact flags, decisions, unknown/pending maps, review queue and lesion measurements, and checks geometry. New child exports publish atomically after both stages verify. Original/previous/revised masks remain distinct. Separate reference scoring is documented in `REFERENCE_VALIDATION.md`.

Computational coverage and deterministic replay do not establish voxelwise anatomical correctness. These examples have no expert ground truth. Brain/region predictors may share errors, and their scores are not calibrated probabilities. Skin/neck transitions, bone subtype imbalance, thin dura/vessels, partial-volume boundaries, defacing and missing anatomy remain concerns. Outputs stay `review_required`. Fresh multithreaded preprocessing bitwise reproducibility and clinical performance remain unestablished. Historical FEM solutions are excluded from corrected participant packages and require new reviewed modelling.
