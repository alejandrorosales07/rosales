# Anatomical regions and regional lesion measurements

## Model and layers

FastSurferVINN 2.6.0 predicts DKT cortical and subcortical labels from the original whole-head T1. The source release, inference code and three official model files are pinned by SHA-256. It runs in a separate CPU environment using PyTorch 2.14.0. The existing tissue/FLAIR environment retains its PyTorch 2.6.0 stack.

The model conforms a working T1 image to a 1 mm grid. The original T1 file is never overwritten or resampled. The 95-class region map and diagnostic brain support are restored to the exact original T1 grid by nearest-neighbour label mapping, with zero exterior padding. Source T1 and tissue/Uniform grids must match exactly. Native FLAIR and its lesion mask must also match exactly.

The standard FastSurfer decoder includes cortical hemisphere assignment. Its diagnostic brain-support mask includes upstream morphological processing. These operations do not smooth the existing tissue, Uniform or LST masks. This workbench adds no mask smoothing, uses no surface reconstruction, and computes no cortical thickness or FEM mesh.

Tissue classes and anatomical structures are separate layers: a hippocampus is a region, while grey matter is a tissue class. Their label numbers must not be merged into one competing classification. FastSurfer label 77 is T1 white-matter hypointensity, not a replacement for FLAIR/LST lesion detection.

## Measurements

| File | Meaning |
|---|---|
| `region_volumes.csv` / `.json` | Counts for all 95 declared region IDs, including absent classes |
| `bilateral_volumes.csv` | 45 matched left/right pairs, volumes and descriptive differences |
| `WMH_by_region.csv` | Original FLAIR candidate voxels assigned to mapped region IDs; unassigned voxels retained |
| `WMH_by_nearest_cortex.csv` | Candidate overlap with geometric WM-to-cortex territories; unassigned voxels retained |
| `WMH_clusters.csv` | Candidate cluster volumes, distances, and review points in both original FLAIR and T1 RAS |
| `WMH_locations.json` | Native candidate totals, region distribution, physical ventricular distances and 26-connected clusters |
| `region_quality.json` | Independent model disagreements and review flags, without reclassification |
| `mapping.json` | Physical mapping matrices and declared transform direction |

Region volume is assigned voxels × the absolute determinant of the native T1 voxel-to-RAS matrix. It is a discrete volume estimate, not a partial-volume-corrected estimate. The denominator of “percent of parcellated volume” contains only non-background anatomical labels. It is not intracranial volume. No age-based normal ranges, diagnostic thresholds or atrophy diagnoses are supplied.

Left/right difference is `100 × (left − right) / mean(left, right)`. It is missing when both sides have zero predicted volume. A review point is selected inside the predicted region, rather than using a centroid that may lie outside a thin or curved structure.

## Native FLAIR locations

The recorded registration maps **T1 RAS to original FLAIR RAS**. Anatomical labels are sampled onto the native FLAIR grid; the original LST mask stays unchanged. Per-region candidate counts, including region 0 for unassigned locations, must sum to every original native FLAIR candidate voxel. Region-grid and native-FLAIR volumes can differ after mapping; their measurement spaces are reported explicitly.

Lateral-ventricle distance is the physical distance from a native FLAIR candidate voxel centre, transformed into T1 RAS, to the nearest voxel centre labelled 4, 5, 43 or 44. The default distance band is 10 mm and can be changed with `--ventricle-distance-mm`. These are geometric bands applied to LST candidates, not clinical periventricular/deep WMH diagnoses. Missing ventricular labels produce unavailable distance results. Missing FLAIR produces “not requested”, not a measured zero. Connected components use 26-connectivity and no minimum size filter; their count is not a clinical lesion count.

WM nearest-cortex territories extend each same-hemisphere cortical parcel only into FastSurfer-labelled cerebral white matter. Assignment uses physical Euclidean proximity. This is not tractography, fibre connectivity or a validated anatomical WM atlas. Original region labels are retained separately.

## Quality review

The brain-support comparison flags original cerebral/cerebellar grey- or white-matter labels beyond a configurable 3 mm margin from the independent FastSurfer support. This can expose scalp leakage. Both methods can be wrong, so the disagreement is a review candidate, not ground truth. No original tissue or lesion voxel is deleted, clipped or reassigned. Existing tissue QC flags remain visible in the region viewer.

## Runtime and saved results

CPU inference fixes seed 1729 and the thread budget. Strict deterministic Torch operations are enabled. PyTorch’s generic max-unpool operation rejects strict determinism even for unique indices. The adapter uses a checked unique-index CPU scatter with exactly equivalent values; equivalence and duplicate-index rejection are tested. Any duplicate indices cause failure.

Every completed stage has file hashes. Interrupted stages remain incomplete. Identical `--resume` verifies prior output, including analysis and viewer code signatures. Source manifests and FLAIR registration files are checked again before completion. `--reuse-inference-from` accepts only a verified inference stage matching the T1 checksum, source commit, model checksums, worker checksum, runtime versions and thread count; it creates a new analysis output.

A portable review includes original MRI, original tissue and lesion maps, new region/quality maps, CSV/JSON reports, source attribution when supplied, and Slicer scripts. The source-data JSON is retained and hashed. The viewer works without neural-network packages. Reopening its script attaches to a matching loaded scene instead of importing duplicate maps; source-value checks reject edited maps with stale measurements. Other Rosales participant overlays are hidden when the active review changes. Standard Slicer scenes preserve maps, regional and bilateral tables, and FLAIR cluster/distribution tables; the Python review script adds the linked controls.

This is a research integration. Anatomical accuracy has not been established against independent expert annotations. See TESTING.md for the checks actually completed.
