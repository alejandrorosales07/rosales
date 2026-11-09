# FEM component and parameter provenance

The adapter's source and finite-element formulation are included in this package. It wraps separately obtained tools and does not copy or invoke the arbitrary-tissue fork's MATLAB application or the official ROAST entry point.

| Component | Fixed source |
|---|---|
| ROAST CGAL volume mesher | [andypotatohy/roast](https://github.com/andypotatohy/roast), commit `a85ca4c883ae6e70125af54421ebae9b3886bc3a`, `lib/iso2mesh/bin/cgalmesh.mexa64` |
| GetDP | [Official GetDP](https://getdp.info/), Linux 64-bit 3.5.0 `getdp-3.5.0-Linux64c.tgz` |
| Multi-tissue precedent and research parameters | [aa14av/roast-3.0](https://github.com/aa14av/roast-3.0), commit `cf41422dfc888b91320cef9c03e9685047d240fd`, `lib/ROAST/cond_11tis.mat` |
| Dura research conductivity | [Scientific article](https://pmc.ncbi.nlm.nih.gov/articles/PMC4122221/), model value 0.06 S/m; sensitivity/uncertainty remains required |
| PETSc convergence definitions | [PETSc 3.14 manual](https://web.cels.anl.gov/projects/petsc/vault/petsc-3.14.6/docs/manual.pdf), relative/absolute convergence tolerances and the separate residual-growth divergence guard |

SHA-256 hashes and sizes are recorded in `fem_backend.json`. Downloaded GetDP licensing is retained alongside the executable. GetDP is GPL licensed; ROAST/iso2mesh/CGAL components retain their upstream licenses. No solver binaries are redistributed in the software ZIP. Inspect upstream licensing before redistribution of downloaded components.

The public arbitrary-tissue fork was useful evidence that the underlying mesher and GetDP support more than six regions. Its legacy brain-field selection still assumes source IDs 1/2. Our source IDs 1/2 identify skin/fat, so this adapter uses explicit brain membership and source-to-solver mappings instead. It also avoids in-place CSF relabelling and automatic cap fitting dependent on SPM outputs.

## Bundled research material profile

| Source ID | Tissue | S/m | Basis |
|---:|---|---:|---|
| 1 | Skin | 0.465 | Public ROAST parameter |
| 2 | Fat | 0.25 | Public 11-tissue parameter set |
| 3 | Muscle | 0.16 | Public 11-tissue parameter set |
| 4 | Cortical bone | 0.00552 | Public 11-tissue parameter set |
| 5 | Cancellous bone | 0.0214 | Public 11-tissue parameter set |
| 6 | Cerebral white matter | 0.126 | Public ROAST parameter |
| 7 | Cerebral grey matter | 0.276 | Public ROAST parameter |
| 8 | Cerebellar white matter | 0.126 | Explicit cerebral-WM proxy |
| 9 | Cerebellar grey matter | 0.276 | Explicit cerebral-GM proxy |
| 10 | CSF | 1.65 | Public ROAST parameter |
| 11 | Dura | 0.06 | Literature model value; uncertain |
| 12 | Vitreous humour | 0.5 | Explicit whole-eye proxy |
| 13 | Unverified lens candidate | Undefined | Blocked if present |
| 14 | Mucosa | 0.16 | Explicit muscle proxy |
| 15 | Blood vessels | 0.67 | Public 11-tissue parameter set |

Gel uses 0.3 S/m and metal uses 5.9e7 S/m. These values define a research model; they are not measurements from this participant and do not establish suitability for a particular stimulation device, frequency or person. The mathematical 15-layer benchmark deliberately uses synthetic conductivities and does not validate this biological parameter table.
