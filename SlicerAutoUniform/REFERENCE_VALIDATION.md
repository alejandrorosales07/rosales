# Native reference comparison

Use a separate reference to measure agreement. A second algorithm is an algorithm comparison, not expert truth; declare its origin and whether it was independent of the prediction. No expert voxel reference was available for the supplied participants, and no real-case Dice improvement is claimed.

```bash
uniform-tissues reference-schema
uniform-tissues reference-evaluate --case ON00400_Anatomy_0210 \
  --reference expert_labels.nii.gz --annotation annotation.json \
  --output NEW_REFERENCE_COMPARISON
uniform-tissues reference-verify NEW_REFERENCE_COMPARISON
```

`reference_annotation_template.json` is deliberately incomplete and rejected until filled in. Set `MRI_sha256` to the exact original T1 file hash, describe provenance, choose `manual_expert`, `manual_nonexpert` or `algorithm_output`, and explicitly declare independence. Manual references require a positive `rater_count`; algorithm references require an `algorithm` description. Use the fixed canonical schema hash printed by `reference-schema`. An annotation record cannot make its own claims independently true; the report preserves declarations and explicitly says ground-truth quality is not software-verified.

Reference/prediction must use the exact native MRI shape and affine. There is no automatic resampling or tissue crosswalk. Allowed IDs are 0, 1–12, 14 and 15; unknown channel 13 is rejected. ID 65535 may mark unannotated reference voxels only outside the valid domain. Declare whether zero is valid reference zero or an unannotated placeholder.

For partial annotation, set `coverage` to `partial_annotation`, supply a nonempty binary native `--domain annotation_domain.nii.gz`, and set `zero_label_is_valid` explicitly. Only declared valid voxels are scored. Full-volume surface metrics are withheld for partial annotations, because domain boundaries would bias those distances. `full_volume` requires the whole field of view and valid zeros.

Each tissue receives TP, FP, FN, Dice, precision and recall. Full-volume references also receive symmetric boundary-voxel-centre distances in native RAS millimetres. HD95 is the larger directed 95th percentile; boundaries use 6-neighbor foreground voxels and treat field-of-view edges as background. Distances are not area-weighted mesh metrics. Both-empty tissue Dice is null, rather than an invented perfect result.

Unclassified predictions at reference tissue count as false negatives. The report exposes named-prediction coverage alongside conditional agreement, so abstaining on difficult anatomy cannot silently improve the reported conditional score. A complete 15x15 confusion table includes ID 0. Diagnostic error masks retain the native grid and distinguish exclusions, correct zero/tissue, wrong tissue, spurious named labels and missing/unclassified predictions. Reports preserve input bytes and can be replayed independently of inference.

The comparison writes to a new folder outside the frozen participant. It never updates either input. A held-out study, consistent annotation protocol, independent raters, adjudication and external scanner/participant coverage remain separate work; this tool does not claim those have been completed.

The 0.22 verifier also regenerates `tissue_agreement.csv`, requires every source role and scientific output in the inventory, and preserves the types of JSON metrics. An altered checksum, Boolean Dice value, stale table or omitted table entry does not pass replay. These checks do not authenticate the declared rater or establish the quality of an external reference.
