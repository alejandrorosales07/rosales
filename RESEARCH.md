# Optional research tools

All tools preserve original MRI, Uniform, tissue and lesion files. They do not run as part of the default pipeline. A completed output contains research.json, snapshotted inputs, settings, SHA-256 identities, results.json, results.csv, REPORT.html and native maps. Reports can be verified by replaying their calculations. A matching completed run can be reused; changed inputs/settings require a different output. Failed analyses are not published as completed results.

## Use the Slicer interface

1. Open a final tissue result. The usual Results controls and volume table remain available.
2. Expand **Optional research tools**.
3. Choose **Create QC report** for a report on the selected saved label version. Atlas laterality is available when the saved case has regions.
4. Choose **Compare segmentation methods…**, identify the comparison schema and select an already aligned NIfTI mask. Choose binary lesion masks to compare LPA/LGA/UBO/BIANCA or other binary outputs you already generated. This release does not install or execute those external lesion tools.
5. Choose **Create separate lesion model** only for a case with source FLAIR and an aligned LST candidate mask. The GUI writes a separate simulation-candidate label 16, not a CSF replacement.
6. Use **Open last research report**, or select and display a diagnostic map. The overlay is checked against its MRI and saved-label identity. Selecting another participant does not carry its diagnostic overlay into the new result.

Topology, unusual components, cavities, asymmetry and atlas disagreements identify review locations. They are not proof that a structure is wrong, absent, or pathological. Small structures and cavities can be legitimate. The QC tool never smooths, fills or deletes labels.

## T1-only GRACE

Choose **Setup → Prepare optional GRACE** once, then **Start → T1-only GRACE…**. Select a T1 NIfTI. The CPU research profile uses the pinned GRACE model, MONAI 1.5.0, Torch 2.6.0, four threads by default and the existing 0.8 sliding-window overlap. The normal T1/T2 pipeline and its models are retained.

A complete GRACE result is published atomically and opens with its distinct 11-label schema. Repeat opening reuses verified output. An interrupted incomplete inference is restarted; it is not shown as complete. Existing GRACE prediction.json results can be opened from Start. Prepare viewer updates the main viewing package when needed.

The public weights are separately licensed for noncommercial academic/internal research and evaluation. They are downloaded into the selected GRACE cache, never redistributed in these packages. Upstream source: https://github.com/lab-smile/GRACE ; model terms: https://github.com/lab-smile/GRACE/blob/main/MODEL_LICENSE . GRACE's population and preprocessing limitations still require evaluation for a new study.

## Current density and Jbrain

The optional derivation uses isotropic Ohm's law, J = sigma E. Electric-field magnitudes must be in **V/m** and isotropic conductivity in **S/m**; current density is **A/m²**. Scalar E magnitudes and declared RAS vector components are supported, including standard NIfTI fifth-axis vectors. Tensor conductivity is not supported by this derivation.

Choose **Compute current density / Jbrain…** and supply aligned E, conductivity and a simulation receipt. The selected saved tissue model defines WM, GM and combined brain. Jbrain contains only those WM/GM voxels; invalid or outside-domain samples are NaN. A binary validity map is exported. Original masks are not changed.

Use the **same original tissue definitions** for nonlesion and lesion comparisons. Do not calculate PDJ from electric-field maps mislabeled as current density. External solver outputs must be aligned and reviewed on the same native T1 grid before use; no registration or resampling is guessed.

## Create simulation receipts

`make_field_provenance.py` is included in the source package and the desktop's AutoUniform/Resources/Backend folder. It hashes actual MRI, montage, electrode-geometry and boundary-condition records. The researcher must supply the records that describe each simulation. A receipt records declared provenance; it does not independently certify solver correctness.

For each simulation, run with its actual files, for example:

```bash
python make_field_provenance.py receipt --mri T1.nii.gz --montage montage.json --electrode-geometry electrodes.nii.gz --boundary-conditions boundary.json --solver GetDP --solver-version 3.5.0 --role nonlesion --components RAS --output nonlesion_receipt.json
```

Use role `lesion` for the second simulation. `components` describes the E input: `RAS` for vectors or `magnitude` for scalar E. Montage, electrode geometry, source MRI, boundary conditions and solver/version must match when attributing the comparison to the lesion model alone.

After deriving the current-density magnitudes, make the paired receipt:

```bash
python make_field_provenance.py pair --nonlesion nonlesion_receipt.json --lesion lesion_receipt.json --assumption lesion_model_only --output pair.json
```

The pair helper refuses conflicting receipts. Its default assumes scalar current-density magnitudes. Use `--current-components RAS` only for genuine RAS J vectors. No conductivity, model, registration, electrode placement or treatment setting is chosen by these helpers.

## PDJ

Choose **Compare current-density maps…**, select nonlesion and lesion J maps, the pair receipt and the lesion mask to exclude from both ROI domains. The GUI uses the selected tissue model for WM, GM and combined WM+GM. If compatible regions exist, it adds left, right and bilateral superior frontal ROIs (1028 and 2028).

The definition is:

`PDJ = 100 × (median(J_nonlesion) − median(J_lesion)) / median(J_lesion)`

Both medians use the **same ROI and the same paired-valid, nonexcluded voxels**. This is a ratio of medians, not a median of voxelwise percentages. Reports show original ROI size, excluded voxels, valid samples and coverage. A zero denominator or empty domain yields null and an explicit status. Missing SFG coverage is not a zero effect.

The CLI also accepts a researcher-defined integer ROI image and optional explicit validity masks:

```bash
python -m uniform_tissue_workbench research fields --mri T1.nii.gz --nonlesion J_nonlesion.nii.gz --lesion J_lesion.nii.gz --roi ROI.nii.gz --metadata pair.json --exclude lesions_on_T1.nii.gz --output paired_J
```

## Lesion assumptions

The default lesion-model export uses reserved label 16 for supplied candidates within Uniform and records their original-tissue overlaps. Candidates outside the head are counted and do not replace the original tissue there. Native-FLAIR volume remains a separate measurement; mapped T1 voxel counts are not a replacement for native burden.

For a specific simulation study, the CLI permits `--assumption csf_proxy --acknowledge-csf-proxy`. It writes a new model using the declared CSF identity (ForkNet 10 or GRACE 4) at the selected candidate voxels. This is an explicit conductivity-model assumption, not a general anatomical correction or confirmation of lesion pathology.

## ROAST and native FEM

**Export ROAST compatibility masks…** requires an explicit JSON mapping for every source class. The template format is `auto-uniform-roast-map-v1`, with `schema` (`forknet14` or `grace11`), `labels` (a dictionary from every source ID to one of 1=WM, 2=GM, 3=CSF, 4=bone, 5=skin, 6=air), and a nonempty `assumption_description`. Unknown foreground additionally requires an explicit `unknown_foreground_target` and `unknown_is_proxy: true`. It is never silently treated as air.

The result is an **experimental six-compartment compatibility export**. The original multimaterial labels remain intact. Stock ROAST also needs its registration, landmarks, electrode placement and meshing state. This export does not invoke MATLAB and is not a validated 14/15-tissue ROAST implementation. Official ROAST source: https://github.com/andypotatohy/roast . The existing separate CGAL/GetDP multi-material FEM commands remain available under FEM.md; their numerical benchmarks are distinct from validating a real participant or official ROAST integration.

## Verification and limits

Use `python -m uniform_tissue_workbench research verify RESULT_FOLDER` to verify hashes, source identity, native geometry, numerical reports, diagnostic maps and their Slicer representations. Inputs, outputs and reports are replayable. The existing reference-evaluation commands remain available when independent expert masks exist. Method agreement alone is not anatomical accuracy.

Additional clinical-outcome prediction or AI electric-field estimation requires appropriate training data, usable trained weights and independent evaluation. Those experimental prediction features are not implemented by this release.
