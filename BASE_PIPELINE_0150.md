# Auto Uniform integrated pipeline 0.15.0

Research software for whole-head Uniform masks, ForkNet+ tissue predictions, optional FLAIR/LST-AI lesion candidates, native-grid volume reports, and 3D Slicer review.

Original MRI files are preserved byte for byte. Processing uses working copies. Masks receive no added smoothing. T1, T2 and optional FLAIR must belong to the same person. T2 is never substituted for FLAIR.

This implementation does not establish that every tissue voxel is correct. The released ForkNet+ code names 14 tissue outputs; one additional output is unnamed and excluded from tissue competition by default. The missing lens identity remains unverified. A second development case still raises a bone-class review flag. These limits are exposed in the reports and viewer.

Start with [QUICK_START.md](QUICK_START.md). The installer creates a separate CPU Python 3.12 environment on Linux/WSL and downloads verified models into a separate cache. On Windows, use WSL for processing and Windows Slicer for review. Linux CPU and Slicer 5.12.4 were tested; Windows/WSL execution has not been tested on this host.

The software archive includes source, tests, wheel, launcher, pinned dependencies, processing documentation and test records. Separate example archives contain native MRI/results, CSV/JSON measurements, provenance, a review script and a portable Slicer scene. No upstream model weights are redistributed.

```bash
python -m uniform_tissue_workbench pipeline-models fetch --cache MODEL_CACHE
python -m uniform_tissue_workbench pipeline-models doctor --cache MODEL_CACHE
python -m uniform_tissue_workbench pipeline --t1 T1.nii.gz --t2 T2.nii.gz --forknet-weights MODEL_CACHE/forknet --output NEW_RESULT
python -m uniform_tissue_workbench verify NEW_RESULT
python -m uniform_tissue_workbench export --case NEW_RESULT --output PORTABLE_REVIEW
python -m uniform_tissue_workbench scene PORTABLE_REVIEW --slicer /path/to/Slicer
```

Add `--flair FLAIR.nii.gz --lst-models MODEL_CACHE/lst --hdbet-models MODEL_CACHE/hd-bet` for LST-AI. Missing FLAIR means **not measured**, not zero lesion burden. LST-AI is the official Python LST successor; this integration does not run MATLAB LST-LPA/LGA. Its models were trained for MS lesions. Volumes are FLAIR-hyperintense lesion candidates, requiring review before interpretation as vascular WMH.

See [PROCESSING.md](PROCESSING.md), [LABEL_MAPPING.md](LABEL_MAPPING.md), [TESTING.md](TESTING.md) and `records/validation_summary.json`. The earlier GRACE T1-only commands remain a separate optional backend; new full-case testing concerns ForkNet+ and LST-AI.

Our source uses `software/LICENSE` (MIT, Alejandro Rosales). Weights have separate terms. ForkNet+'s public repository has no explicit license file; confirm reuse terms before redistribution or commercial use. [MODELS_AND_DATA.md](MODELS_AND_DATA.md) records sources and data attribution.
