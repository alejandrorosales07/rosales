# ForkNet+ channel mapping

These IDs are our schema, not the ITIS or GRACE ontology. Mappings follow the pinned `evaluate.nb`; named channels are also supported by the cached output comparison.

| ID | Label | Group/channel | Status |
|---:|---|---|---|
| 1 | Skin | G4/1 | Named |
| 2 | Fat | G1/1 | Named |
| 3 | Muscle | G2/1 | Named |
| 4 | Cortical bone | G3/1 | `bc`, explicit export filename |
| 5 | Cancellous bone | G2/2 | `bn`, explicit export filename |
| 6 | Cerebral WM | G1/2 | Named |
| 7 | Cerebral GM | G2/3 | Named |
| 8 | Cerebellar WM | G4/2 | Named |
| 9 | Cerebellar GM | G3/2 | Named |
| 10 | CSF | G3/3 | Named |
| 11 | Dura | G1/4 | Named |
| 12 | Vitreous humor | G2/4 | Named |
| 13 | Lens_candidate | G4/4 | **Unassigned; excluded by default** |
| 14 | Mucosa | G1/3 | Named |
| 15 | Blood vessels | G3/4 | Named |

G4 Output3 is the whole-head output, exported separately as `ForkNet_head.nii.gz`. The missing lens identity is inferred from the paper's list and remains unconfirmed by source code. The extra channel is preserved for investigation; no definitive lens volume is reported.

ID 0 means no selected tissue. Uniform includes internal air, but this schema has no internal-air class. A filled Uniform and tissue map need not have equal foreground volumes. GRACE11 and ITIS15 classes are not silently equated with these labels.

Bone names follow `output_results.nb`: `bn` is exported as `skull_cancellous_bone.mat`, and `bc` as `skull_cortical_bone.mat`. The earlier development adapter inferred the opposite meanings from abbreviated variables. That naming error was caught in the final full-notebook audit and corrected before packaging; probability execution was unaffected.


## Separate anatomical-region IDs in 0.16

These are FreeSurfer/DKT region IDs in a separate volume, not tissue-class IDs.

| Region | Left ID | Right ID |
|---|---|---|
| Cerebral white matter | 2 | 41 |
| Thalamus | 10 | 49 |
| Hippocampus | 17 | 53 |
| Superior frontal gyrus | 1028 | 2028 |
| Lateral ventricle | 4 | 43 |
| Inferior lateral ventricle | 5 | 44 |

The complete 95-region schema is `software/uniform_tissue_workbench/regions_labels.json`. Label 77 is T1 white-matter hypointensity and is not interpreted as a FLAIR WMH mask.
