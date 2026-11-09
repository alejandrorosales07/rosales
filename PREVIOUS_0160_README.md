# Auto Uniform 0.16.0

Whole-head foreground, tissue predictions, optional FLAIR/LST lesion candidates, and independent anatomical brain regions in one research workflow.

This update adds **95 anatomical labels**, left/right regional volumes, regional FLAIR lesion-candidate measurements, and a linked Slicer viewer. No FEM meshing or ROAST integration is included.

## Start here

For saved participant examples, extract the participant ZIP and open its `.mrb` in Slicer 5.12.4. Run `Open_Regions_in_Slicer.py` in Slicer for searchable region tables, linked slice navigation, left/right comparisons, lesion locations and quality review. No ML environment is needed to inspect a supplied example. See [QUICK_START.md](QUICK_START.md).

For processing, use `install_pipeline.py` for the existing tissue/FLAIR environment and `install_regions.py` for the separate region environment. Both installers target Python 3.12 on Linux/WSL. The new launcher is `scripts/Slicer_Regions_Panel.py`; the full pipeline launcher also has an optional region-environment field.

## What is added

* A checksum-pinned FastSurfer 2.6.0 adapter for DKT cortical and subcortical labels, using a separate CPU inference environment.
* Native T1 voxel-count regional volumes, 45 paired left/right comparisons, and representative points inside each predicted region.
* Native FLAIR lesion-candidate volumes by region, including unassigned voxels; all original lesion voxels remain accounted for.
* Explicit distance bands to lateral-ventricle voxel centres. These are geometric measurements, not clinical periventricular/deep WMH diagnoses.
* Cerebral WM territories assigned to the nearest same-hemisphere cortical parcel. These are geometric proxies, not tractography.
* Tissue-versus-region support disagreement overlays, including review candidates near the scalp. Existing tissue and lesion masks are preserved.
* Searchable region selection, MRI slice centring, original/registered MRI switches, linked bilateral reports, lesion-cluster navigation and CSV exports and a quality tab.

The 95 region IDs form a separate label layer. They do not replace or add to the base tissue-class count. T1 white-matter hypointensity label 77 is not treated as a FLAIR WMH measurement.

## Boundaries of this release

The existing ForkNet+ adapter has 14 named tissue channels and a separate unassigned output. Its tissue predictions still contain anatomical errors, including the scalp leakage found during review. The new independent brain-region model helps flag disagreements; it is not ground truth and does not silently correct tissue classes. Volumes describe model-assigned voxels.

Original MRI bytes and original tissue/lesion arrays are retained. Working model images may be conformed to 1 mm, and region labels are mapped back with nearest-neighbour interpolation. No downstream mask smoothing is added. Standard upstream FastSurfer cortical hemisphere assignment and diagnostic brain-support postprocessing are documented in [REGIONS.md](REGIONS.md). Surface reconstruction, cortical thickness and clinical diagnosis are outside this update.

See [REGIONS.md](REGIONS.md) for definitions and outputs, [TESTING.md](TESTING.md) for actual verification, and [MODELS_AND_DATA.md](MODELS_AND_DATA.md) for attribution and pinned model sources. Windows/WSL execution and anatomical accuracy must not be inferred from Linux engineering tests.
