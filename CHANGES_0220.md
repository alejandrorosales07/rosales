# Changes in 0.22.0

- Requires complete scientific inventories and explicit identities for every native source image used by review.
- Binds stage and linked-review declarations to their artifacts; false, missing or incorrectly typed metadata cannot silently disable those verification stages. Linked queue/lesion JSON scalar types are also checked when HTML is absent.
- Regenerates JSON/CSV tissue volumes, every-label/every-slice counts, class inventories, transitions, quality reports and spatial priorities from native voxel data.
- Checks base-stage counts and original/parent provenance against frozen evidence; rejects unsupported accuracy/review claims.
- Decodes actual Slicer NRRD arrays and metadata, including names, IDs, extents, native geometry and zero smoothing/decimation. Native MRI viewer copies remain lossless.
- Verifies every offline-viewer array, MRI display window, linked report and new-release template. JSON metric/count types are preserved.
- Replays reference-comparison CSVs and requires their complete output inventories. Booleans cannot impersonate numeric metrics.
- Corrects frozen-case reuse with redundant weights/prepared arguments and refuses incompatible base-score overrides before publishing a case.
- Identifies the currently displayed segmentation version in voxel inspection, including immediate updates when the version changes.
- Computes segment extents without allocating coordinates for every occupied voxel; removes stale empty diagnostic overlays from new exports.

The v0.21 segmentation policy is retained. No new neural or LST inference, smoothing, blanket filling, size cleanup, mesh/ROAST development or publication work is added. Anatomical review remains required.
