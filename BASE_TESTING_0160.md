# Verification of 0.16.0

The installed wheel passed 120 automated tests with no failures or skipped tests. The 29 region tests also passed in the separate region environment; these are a subset of the full suite. All 64 application files/resources matched source and both installed environments byte for byte.

The base and region installers were exercised in fresh Linux Python 3.12 environments. Both passed pip dependency checks. The base installer was tested with --skip-models; its pinned LST runtime was checked. The region source/model downloader was separately exercised from an empty cache and all checksums verified. The final wheel was then installed and tested in both environments.

Two completed ON00400 regional CLI inference runs, including a clean installed environment, produced exactly identical arrays and affines for nine model/native maps on this CPU host with four threads. This checks repeatability, not anatomical accuracy. Final examples reuse the verified inference and rebuild analysis/viewer output from the current source.

| Case | Parcellated native T1 volume | Native FLAIR candidates | Unassigned candidate volume | Tissue/support review margin |
|---|---:|---:|---:|---:|
| ON00400 | 1128.072 mL | 1.522 mL | 0.632 mL | 19,979 original tissue voxels beyond 3 mm |
| ON01016 | 1185.746 mL | Not measured | Not measured | 4,030 original tissue voxels beyond 3 mm |

Parcellated volume is assigned label volume, not intracranial volume. The margin column reports disagreement with an independent model, not a ground-truth error count. ON01016 retains the original bone-class imbalance flag. ON00400 retains every one of its 1,522 original FLAIR candidate voxels, including 632 unassigned to anatomical regions. Of those original candidates, 59 are outside independently mapped diagnostic brain support; this needs registration/model/false-positive review, not automatic deletion.

Slicer 5.12.4 on Linux built and independently reopened both participant MRBs. Every loaded original/derived array and every segmentation voxel was compared with its native source. Maximum native corner displacement was below 1e-12 mm for both real cases (floating-point rounding scale). All 95 region rows, 45 paired left/right rows, lesion-cluster rows, display layers, modalities and checkboxes were exercised. Native region, bilateral, and applicable lesion tables survived save/reopen.

Engineering fixtures separately cover NIfTI-2 float64 data, anisotropic left-handed geometry, rigid FLAIR shifts, empty classes and absent FLAIR. Both fixtures test attachment to an already loaded participant without duplicate nodes, and rejection of edited MRI/masks with stale measurements. These are engineering fixtures, not anatomical benchmarks.

The Qt launcher exercised safe argument passing, external environment isolation, real process progress/stderr, parent/child cancellation, and protection against delayed cancellation hitting a new job. Existing-participant region mode and WSL argument construction were checked. Actual neural inference was run through the CLI; an entire neural pipeline was not run inside the panel. Combined pipeline verification, regional export, scene routing, and rejection of corrupted regional output were exercised with engineering fixtures.

Bugs corrected during this update include an implicit virtual-environment symlink resolution, an upstream strict-determinism unpool limitation, an empty diagnostic-output path, duplicate dependency metadata during installation, native FLAIR overlay geometry, NIfTI-2 label-header precision at half-voxel boundaries, stale viewer reuse signatures, duplicate scene loading, and combined commands omitting regional output.

Earlier tissue/LST conversion and repeatability evidence is retained in BASE_TESTING_0150.md and records/base_0150_validation_summary.json. Existing tissue and LST predictions were preserved; their earlier validation is not presented as a new inference run.

Remaining limits: no independent expert tissue/region/WMH ground truth; known base tissue errors; one unassigned base model output; experimental tissue intensity harmonisation; MS-trained LST candidates without established vascular-WMH accuracy; and no actual Windows/WSL execution test. This is a verified research integration, not anatomically perfect or clinically validated software. No FEM mesh, ROAST, surface reconstruction, cortical thickness or downstream mask smoothing was added.
