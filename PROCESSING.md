# Processing policies

Inputs are finite, real, single-file 3D NIfTI scans with millimeter units, explicit orthogonal geometry and consistent coded qform/sform. Originals are copied byte for byte and rechecked after processing. Sheared grids and conflicting frames are rejected.

Uniform is the frozen 0.1.0 whole-head foreground generator. Its filled envelope includes enclosed internal air. It is not a skull-stripped brain mask. Its worker guards against Gaussian filtering and retains the original T1 voxel grid and coded geometry.

Working T1/T2 copies receive N4 correction (50/50/30 iterations; shrink 2). Rigid T2-to-T1 Mattes mutual-information registration records a transform mapping fixed T1 RAS physical coordinates to moving T2 RAS coordinates. MRI interpolation is linear; mask interpolation is nearest neighbor. Temporary multiscale images aid registration; no mask smoothing is added.

The model receives two 256-cube RAS volumes at 1-mm spacing, centered on Uniform's physical bounds. Anatomy that cannot fit with a margin is rejected, never silently cropped or scaled. Positive in-head 0.5/99.5 percentile normalization is followed by a monotone intensity transfer using central-head percentile landmarks from the authors' demonstration MRI. No tissue labels or spatial filtering are used. ROI fractions, reference hashes and transfer landmarks are recorded.

This intensity policy is an experimental adapter based on one reference pair, not population calibration. A complete initial run without it severely underestimated white matter; preserved development records document the failure and sensitivity tests. The source MRI remains unchanged.

The 12 original WLNet files are read as HDF5. A bounded reader accepts typed metadata and supported tensor operations, preserving serialized port order and repeated connections. It evaluates no Wolfram expressions or pickled graph code. Named Python outputs were compared against 45 original cached Wolfram output panels; no live Wolfram runtime was used. One G4 output is unnamed.

Each plane selects maximum-sigmoid labels at threshold 0.3. Final labels use per-voxel three-plane majority including background. Three-way ties choose the greatest plane score, with Axi/Cor/Sag priority on equal scores. There is no added spatial neighborhood vote or mask smoothing. Whole-head G4 Output3 never competes with tissue. G4 Output4 is exported separately. `--include-unverified-lens` is an experimental override, disabled by default; its name does not verify the output's identity. Scores are uncalibrated.

Labels return to exact native T1 geometry with nearest-neighbor interpolation and constant-zero exterior padding. Predictions outside Uniform are retained and counted. Gaps are never forced into another tissue. Unlabelled internal voxels may be air or uncertain tissue.

LST-AI receives original T1 and FLAIR in a separate process. It performs its own registration and HD-BET brain extraction; Uniform is never substituted for a brain mask. Source, models and atlas are pinned and verified. A private ASCII working directory avoids upstream whitespace-sensitive Greedy commands. The official three-model ensemble runs with `--segment_only`, probability maps, threshold 0.5 and minimum size 0. CPU HD-BET uses all five models without test-time augmentation, following upstream CPU behavior.

Greedy registration uses one thread and seed 1729, while neural inference may use the requested threads. Fixed-seed multithreaded NMI varied in experiments; one thread preserved the objective and default jitter while reproducing transforms exactly. Python/NumPy/PyTorch seeds are fixed and PyTorch deterministic algorithms requested. Final full-LST repeatability is recorded separately; other platforms/devices are not covered by that evidence.

Native FLAIR binary maps retain upstream `LABEL 0.2vox` interpolation. Native probabilities use upstream linear interpolation. No additional smoothing or minimum lesion-size filtering is applied. Total native FLAIR lesion volume remains separate from nearest-neighbor T1-mapped overlap with predicted white matter. The raw lesion map is never silently clipped to white matter, and tissues are not reclassified as lesions.

Volumes equal voxel counts × `abs(det(native_affine[:3,:3])) / 1000` mL. Connected clusters use 26-connectivity and are not clinical lesion counts. Missing FLAIR is not measured. A zero raw ID-13 count means its unnamed channel was excluded, not that anatomical lenses are absent.

QC flags very small WM predictions, bone imbalance, tissue outside Uniform and large plane disagreement. These are broad implementation review rules, not validated biological ranges. Slicer compares all arrays against independent native hashes before/after scene saving, including 3D conversion. Exact file and voxel preservation establishes integrity, not anatomical correctness.
