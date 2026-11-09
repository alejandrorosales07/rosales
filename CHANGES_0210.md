# Changes in 0.21.0

- Audits all native voxels and all 14 confirmed labels, with every-label/every-slice inventories and exact uint16 review flags.
- Requires global class competition in the base policy; prevents an allowed alternative from winning only because stronger disallowed classes were removed.
- Adds conservative three-plane all-class refinement, separate GM withholding, a combined-brain-envelope conflict check and narrow absent-signal exterior exclusion. Protects original source masks, lesions, thin dura/vessels and inferior anatomy; no smoothing or size cleanup.
- Rebuilds full-head neural evidence for both participants and verifies all compact policy statistics bit for bit against raw float32 scores. Prepared MRI cubes are retained byte exactly.
- Samples only relevant plane rows and replaces repeated per-label flag scans with equivalent histogram counts. One ON00400 flag-counting stage measured 2.646 s versus 1.004 s (2.64x); this is a single stage benchmark, not end-to-end or anatomical performance.
- Adds native spatial review regions, actual-voxel focus points and explicit version-bound human notes; stale notes are rejected. Fixes repeated copies of Fortran-layout NIfTI arrays.
- Adds aligned FLAIR, protected LST candidate navigation and current tissue-overlap reports. Distinguishes native burden from mapped counts and missing data from measured zero.
- Adds explicit native reference provenance/domain handling, 14-class Dice and full-volume boundary distances, abstention-aware coverage, exact error maps and tamper/replay checks.
- Publishes new participant directories only after verified completion of both stages, cleans interrupted attempts and fixes supplied-cube reuse on a frozen-case upgrade.
- Retains previous/raw/revised Slicer masks and zero-smoothing metadata. Adds independent release checks and representative pages for every class on both participants.

The update remains a research workbench. It does not certify perfect tissue identities, clinical use, improved Dice without a reference, or superiority over other software. Historical solver tests remain engineering regression evidence; mesh/ROAST development is outside this update.
