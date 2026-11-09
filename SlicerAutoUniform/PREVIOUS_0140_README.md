# Auto Uniform Tissue Workbench 0.14

T1-only GRACE 11-tissue inference plus explicit comparison against the IT’IS IXI025 15-class reference. The production prediction still has eleven tissues. The reference is never an input to inference. No smoothing or clipping to Uniform.

## Completed case

See `cases/IXI025/prediction.json` for the frozen 0.13 inference record and `evaluation/IXI025/REPORT.md` for agreement results once completed. The example is a development comparison: IXI025 has already been used in Uniform development. No eleven-class accuracy or anatomical perfection is claimed.

The source 15-class reference lacks a whole-head fat or muscle annotation. `Other_tissues` is not converted into fat and `Rectus_muscle` is not converted into whole-head muscle. Five classes share broad tissue names; four have explicit scope cautions; two remain unscored. The original reference labels are preserved in full.

## Findings from this run

The comparison completed without changing the prediction. It shows substantial reference disagreement: Dice is 0.6004 for skin, 0.6119 for cortical bone, 0.5782 for CSF, 0.2283 for cancellous bone and 0.2115 for eyes. The eye figure shows a filled-globe versus shell/lens convention issue, so its score needs definition review. See `records/IXI025_findings.md` for interpretation and limits. The pipeline is not anatomically validated. All 72 software checks and saved-scene native-array checks passed.

## Install

Use Python 3.12 in a separate environment. For evaluation only:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install ./software
```

For inference as well, install an appropriate official PyTorch 2.8.0 build and `./software[inference]`. CPU was tested; Windows GUI and CUDA were not. See `README_0130.md` for the inference launch panel and model setup. Model weights are downloaded separately, verified by hash, and subject to their non-commercial research/evaluation terms. They are not included.

## Reproduce

The two commands are separate. The prediction command has no reference argument.

```bash
uniform-tissues predict --mri data/IXI025/IXI025-Guys-0852-T1.nii.gz --weights /path/GRACE_MONAI150.pth --output new_prediction --case-name IXI025 --device cpu --threads 4 --overlap 0.8 --normalization percentile
uniform-tissues evaluate --mri data/IXI025/IXI025-Guys-0852-T1.nii.gz --prediction new_prediction/inference/tissues_predicted.nii.gz --reference data/IXI025/IXI025-Guys-0852-SEG.nii.gz --output new_evaluation --case-name IXI025
uniform-tissues verify new_evaluation
uniform-tissues scene new_evaluation --slicer /path/to/Slicer
```

For exact reproduction of this example, pass `--protocol records/evaluation_protocol.json` to `evaluate`. It checks MRI, reference, and crosswalk hashes. The inference run used unchanged 0.13 code; the 0.14 release adds evaluation and permits all-background evaluation masks to be measured as failure. It does not tune the model against the reference. `--no-preview` skips overview figures. Output must be a new directory.

The crosswalk is `software/uniform_tissue_workbench/ixi025_grace11_crosswalk.json`. Candidate arterial agreement uses the reference **Artery** label only: the GRACE paper defines blood as major arteries visible on T1. White matter includes different structures across these ontologies. Scope-mismatched measurements are diagnostic, not equivalent-class validation.

## Evaluation output

- `REPORT.md`, `evaluation.json`, `tissue_agreement.csv`: per-class Dice, precision, recall, TP/FP/FN and boundary distances, with correspondence status and caveats. No average across eleven classes.
- `confusion_original_ids.json`: all 12 predicted IDs versus all 16 original reference IDs over the complete MRI field of view.
- `errors/`: nine native-grid error-code volumes, 1 agreement, 2 prediction-only, 3 reference-only. These describe reference differences, not adjudicated anatomical errors.
- `slice_disagreement.csv`: counts for every slice along every source array axis; `review_priorities.json` lists quantitative review candidates.
- `volumes/reference_correspondences_DISPLAY_ONLY.nii.gz`: matched candidates mapped to GRACE IDs for display; **65535 means unmapped foreground** and is hidden by default. It is not background and is not the scoring input.
- `review/overview.png`: the five broad-name correspondences; `review/scope_comparisons.png`: four scope-mismatched comparisons. Native voxel orientation is reordered for display without resampling.
- `Review_Evaluation_in_Slicer.py`: standalone Slicer review with tissue and display-mode selectors. In Slicer's Python console use `import runpy; runpy.run_path(r"C:\path\Review_Evaluation_in_Slicer.py", run_name="__main__")`. The `.mrb` contains the data and saved display state; run the script in a fresh scene to restore the custom controls.

Scoring uses the complete native MRI field of view; there is no reference-derived crop, Uniform mask or suppression of unmapped voxels. Source geometry must already agree up to header rounding or exact axis permutations/reflections. No automatic registration or label interpolation is allowed. Original input files are copied byte-for-byte. A separate native physical-value MRI display copy preserves scaling precision. For NIfTI-2 inputs, additional lossless NRRD viewer copies avoid a Slicer reader limitation; native array values and double-precision physical coordinates are retained. Original NIfTI-2 files and coded forms remain unchanged. This compatibility path applies to evaluation scenes; the legacy prediction-only scene builder still uses Slicer’s native NIfTI reader.

Boundary distances use actual physical coordinates of foreground boundary voxel centers with 6-neighbor connectivity. Crop boundaries count as boundary. HD95 is the maximum of the two directed 95th percentiles; mean distance is the mean of two directed means. These are not continuous surface or area-weighted metrics. Empty-mask distances and undefined ratios are null; two absent structures are not assigned a perfect score.

## Limitations

Agreement cannot certify anatomy or resolve reference conventions. One previously used subject cannot establish generalization or superiority. The 5th/95th percentile normalization remains an adapter choice without separate GRACE preprocessing validation. The source reference is a template segmentation; its complete manual-adjudication history is not established here. Fat and muscle need suitable reference annotations before they can be evaluated. The pretrained checkpoint's individual training-subject membership has not been audited.

## Sources and licenses

Code is MIT; frozen baseline attribution is retained. MRI: IXI Dataset, https://brain-development.org/ixi-dataset/ . Reference: IT’IS Foundation, https://github.com/ITISFoundation/IXI025 . MRI/reference/derived example data: CC BY-SA 3.0, https://creativecommons.org/licenses/by-sa/3.0/ . GRACE: https://github.com/lab-smile/GRACE ; paper and class definitions: https://doi.org/10.1162/imag_a_00090 . Model weights have separate restrictive terms; no weights, inference dependencies, or Slicer binaries are bundled. This release concerns research software, not clinical use.
