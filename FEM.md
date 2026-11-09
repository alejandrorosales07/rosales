# Multiregion research FEM

This is a Python adapter around separately downloaded, checksum-pinned ROAST CGAL and official GetDP binaries. It implements an isotropic, linear, quasistatic volume-conductor model. It is not an execution of official ROAST's MATLAB workflow. It does not establish anatomical correctness or clinical suitability.

## Install and check

Use Linux x86_64 with Python 3.12. Windows users need an x86_64 WSL environment for computation; Windows/WSL execution has not been verified in this release. Windows Slicer can inspect the exported NIfTI files.

```bash
python3.12 install_fem.py
FEM_PYTHON="$HOME/.venvs/auto_uniform_fem_0170/bin/python"
"$FEM_PYTHON" -m uniform_tissue_workbench fem-tools doctor
"$FEM_PYTHON" -m uniform_tissue_workbench fem-benchmark --output new_15_material_check
```

The installer creates a separate environment with NumPy, SciPy, NiBabel and Matplotlib. It does not install MATLAB, ForkNet+, FastSurfer or LST models. Tool downloads are approximately 14 MB; the extracted tools take approximately 40 MB. Their licenses remain in the separate cache. The source ZIP does not redistribute their executable binaries.

## Inspect a processed participant

Extract a supplied participant ZIP first. `--case` accepts a verified portable review, completed pipeline, or completed regional output. Original T1, tissue and Uniform NIfTI files must have exactly matching native grids and millimetre geometry. Changed or missing source artifacts are rejected.

```bash
"$FEM_PYTHON" -m uniform_tissue_workbench fem-preflight --case /path/to/ON00400_0160
```

The preflight lists present tissues, conductivity proxies, tissue predictions outside Uniform, unclassified head voxels, and brain membership. No data are repaired. Unresolved identities, unknown label IDs, noninteger labels and conflicting spatial geometry remain blocking errors even with `--exploratory`.

For an independently prepared reference, import original same-grid files directly:

```bash
"$FEM_PYTHON" -m uniform_tissue_workbench fem-import \
  --t1 T1.nii.gz --tissues verified_labels.nii.gz --uniform Uniform.nii.gz \
  --materials reviewed_materials.json --output new_frozen_input --case-name Reference_head
"$FEM_PYTHON" -m uniform_tissue_workbench fem-preflight \
  --case new_frozen_input --materials new_frozen_input/materials.json
```

Pass that same `--materials` file to `simulate`. This accepts an explicitly defined 15-class reference without requiring a new neural inference run. Import checks geometry, IDs and declared material definitions; it does not independently validate the anatomical labels or their asserted identities. The original files remain unchanged, with checksummed copies under `volumes/` and an import manifest in `fem_input.json`.

## Reproducible engineering example

Choose a new output directory outside the source case. This example uses a geometric lateral 1 mA source/return pair, not F3/F4 or a treatment montage.

```bash
"$FEM_PYTHON" -m uniform_tissue_workbench simulate \
  --case /path/to/ON00400_0160 --output /path/to/new_fem_result \
  --lateral-demo --exploratory --facet-mm 4 --cell-mm 6 --distance-mm 0.8
"$FEM_PYTHON" -m uniform_tissue_workbench verify /path/to/new_fem_result
```

`--exploratory` records acceptance of reported modelling assumptions; it does not relax numerical validation or permit an unidentified lens channel. A custom `--materials materials.json` can supply reviewed, explicitly sourced definitions. The packaged template is `software/uniform_tissue_workbench/fem_materials.json`. Names, source IDs, brain membership and S/m conductivities are explicit. Sparse source IDs map reversibly to dense solver tags; JSON field order has no physical meaning.

For manual placement use `--montage montage.json` instead of `--lateral-demo`. A montage declares `coordinate_system: RAS`, `length_unit: mm`, `current_unit: mA`, and 2–16 electrodes. Each electrode requires a unique name, `center_RAS_mm`, outward `normal_RAS`, positive `radius_mm`, `gel_thickness_mm`, `electrode_thickness_mm`, and nonzero `current_mA`. Centres must identify original declared skin/scalp voxels. Currents must sum to zero globally and in every disconnected conducting component. Positive current enters the model. Source boundary load is uniform over the exposed metal boundary. This does not model contact impedance or current-density heterogeneity in real hardware.

The engine pads a working copy to add separate gel and electrode materials outside the original head envelope. Every original positive tissue label remains exactly preserved. Existing unclassified head voxels are excluded with natural zero normal current; they are not treated as measured anatomical air. Original tissue predictions outside Uniform remain retained and flagged. No voxel resampling or mask smoothing is performed.

## Meshing, solve and verification

`--facet-mm`, `--cell-mm` and `--distance-mm` control mesher facet size, cell radius/size and surface approximation bound in physical millimetres. They are not maximum tetrahedron volumes. Mesh coordinates are transformed through the native RAS affine and converted to metres before solving. The binary's voxel-centre convention was calibrated on an anisotropic box; no half-voxel shift is applied.

Small distances can produce millions of nodes for unsmoothed native labels. The default explicit budget is 350,000 nodes and 2,000,000 tetrahedra. Exceeding it stops with a diagnostic; it never silently reduces labels or modifies masks. Meshing and GetDP each have a 30-minute timeout. The 0.8 mm example above is an engineering starting point, not a demonstrated mesh-converged anatomical result. Thin-tissue volume errors and native coverage must be reviewed and mesh sensitivity established for any research use.

The default simulation uses facet/cell/surface bounds of 4/6/0.6 mm and iterative CG with algebraic multigrid, a 1e-11 relative tolerance and an iteration limit. `--linear-solver direct` selects reference PETSc/MUMPS instead. Both require independent residual and energy checks. The iterative solver permits transient residual growth in high-contrast metal/body models without relaxing the convergence target. Direct solvers may require several GB of RAM. No automatic substitution of electrode conductivity or mesh topology occurs to make a solver pass.

Potential uses piecewise-linear tetrahedron basis functions. E is the negative element gradient of potential, and J equals conductivity times E. No cross-tissue nodal averaging is used. A separately reconstructed weak residual checks the GetDP nodal solution. Integrated volume dissipation must match boundary power. Each disconnected component has its own voltage gauge; component currents must balance. These checks establish discrete numerical consistency, not FEM mesh convergence or biological validity.

## Outputs

| Location | Meaning |
|---|---|
| `source/` | Byte-identical T1 and original masks, plus optional same-grid region and WMH-candidate masks |
| `domain/domain.json` | Explicit source-ID-to-material mapping, pad geometry, assumptions and class counts |
| `domain/working_domain.nii.gz` | Padded working material labels; original input files are untouched |
| `mesh/mesh.npz`, `mesh/mesh_quality.json` | SI tetrahedral mesh, region tags and physical volumes |
| `solve/model.msh`, `solve/model.pro` | Reproducible Gmsh/GetDP problem |
| `solve/fields.npz` | Nodal potential and elementwise E/J in SI units; master numerical results |
| `solve/solver_verification.json` | Current loading, gauge information, independent residual and energy checks |
| `native/potential_V.nii.gz` | Native-grid gauge-dependent potential in volts |
| `native/E_RAS_V_per_m.nii.gz` | NIfTI vector intent, components R/A/S, V/m |
| `native/J_RAS_A_per_m2.nii.gz` | NIfTI vector intent, components R/A/S, A/m² |
| `native/E_magnitude_V_per_m.nii.gz` | Native scalar magnitude for overlay review |
| `native/J_magnitude_A_per_m2.nii.gz` | Native scalar magnitude for overlay review |
| `native/field_valid.nii.gz` | 1 only where the original voxel centre lies in a matching material tetrahedron |
| `native/fields_by_tissue.csv` | Original/mesh volumes, coverage and field measurements by explicit tissue class |
| `native/fields_by_ROI.csv` | Optional original anatomical-region and WMH-candidate overlap measurements |
| `preview/fields.png` | Native MRI overlays and explicit uncovered-sample map |
| `simulation.json` | Completed-run manifest, hashes, assumptions and checks |

Invalid and excluded voxels contain **NaN**, not measured zero. Native mapping searches for a containing tetrahedron of the original material and never extrapolates. Reported field statistics exclude invalid samples and include their coverage. Vector components are physical RAS axes irrespective of voxel axis order. Native image shape, affine and coded qform/sform are preserved. Original labels and lesion candidates are not changed, and no special lesion conductivity is inferred.

In Slicer, load `source/T1.nii.gz` as the background, then `native/E_magnitude_V_per_m.nii.gz` as a foreground scalar volume. Use `native/field_valid.nii.gz` to inspect coverage; use a finite display range from the CSV/summary. Existing tissue/region MRBs remain separate. This release does not provide electrode optimization, EEG-cap fitting, surface reconstruction or a treatment planning UI.

For a compact portable copy, run `uniform-tissues fem-export --case /path/to/simulation --output /path/to/new_review`. This retains source snapshots, native fields, assumptions, checks, the master tetrahedral fields and reproducibility metadata while omitting duplicate raw mesher and solver intermediates. `--native-only` additionally omits the master fields. Both modes generate their own `fem_review.json` checksums and are accepted by `verify`. The preview may be regenerated by the current display code; the original numerical fields and original full-run manifest remain unchanged.

## Resume and failures

Completed stages are committed atomically. `--resume` is allowed only with identical source hashes, materials, montage, tool hashes, code and settings. Stage hashes are verified before reuse. Incomplete stage folders retain failure diagnostics and are not mistaken for finished results. Source files are rehashed before completion. A finished simulation can be checked offline with `verify`; changed files invalidate it.
