# Anatomical consistency corrections

Whole-head predictions can assign brain tissue to scalp and extracranial classes to deep brain. Earlier code flagged these contradictions. The new opt-in stage proposes restricted replacements supported by independent anatomy and three-plane neural alternatives, retaining ambiguous labels for review. Cerebral/cerebellar corrections preserve white-versus-grey kind. Exact source IDs, voxel geometry, MRI, Uniform and lesion masks are retained. Every change is reversible and every native orthogonal slice is inventoried.

The final ON00400 export contains 6,878 accepted voxel changes and 7,241 abstentions across 13,631,488 voxels / 720 orthogonal slices. ON01016 contains 390 accepted changes and 6,744 abstentions across 12,845,056 voxels / 708 slices. These are policy outcomes, not measured accuracy against expert truth. Bone imbalance remains flagged on ON01016.

The update includes named original/revised Slicer segmentations, exact sparse decision evidence, changes and unresolved overlays, native tissue volumes, all-slice contact sheets, an offline before/after viewer, and a verifier that replays the frozen score policy. Source/score corruption, mismatched candidates and stale preparation are rejected. Smoothing and decimation remain zero. FEM must be recomputed for revised labels.
