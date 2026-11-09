# Sources and reuse

Our application and frozen Uniform source retain the MIT license in `LICENSE`, copyright Alejandro Rosales. The package redistributes no upstream model weights.

| Component | Pinned source | Handling |
|---|---|---|
| ForkNet+ | [erashed/ForkNetPlus](https://github.com/erashed/ForkNetPlus), commit `8655f76ed15999b26a5eb8975187417ed9091d7b` | 12 separate downloads, size/SHA-256 checked; no explicit upstream license file |
| LST-AI | [CompImg/LST-AI](https://github.com/CompImg/LST-AI), commit `69e1ad0c57fd2b16e04cabae038a16749965e069` | Official MIT source installed separately and checked by file hashes |
| LST models/atlas | Official `v2.0.0-data` release | Bundle and extracted-member SHA-256 checks |
| HD-BET | `brainles-hd-bet==0.0.11`; [Zenodo 2540695](https://zenodo.org/records/2540695) | Five separate models; upstream MD5 and pinned SHA-256 recorded |
| Optional GRACE | [lab-smile/GRACE](https://github.com/lab-smile/GRACE) | Separate optional backend; restricted separate weights; see `GRACE_MODEL_LICENSE.txt` |

ForkNet+ generated SHARM, described in [Rashed et al., 2025](https://doi.org/10.1016/j.bspc.2024.107481). Our Python conversion and scan-preparation adapter are separate implementation work. Author notebooks and demonstration MRI are not redistributed. A small derived unlabelled intensity-landmark profile records reference hashes and its construction procedure.

LST-AI is described by [Wiltgen et al., 2024](https://doi.org/10.1016/j.nicl.2024.103611). The integrated MS-trained model estimates lesion candidates; this package does not establish vascular WMH accuracy or implement MATLAB LST-LPA/LGA.

New real examples use [OpenNeuro ds005752](https://openneuro.org/datasets/ds005752), commit `f6c800b5f9fb5990683c86d278cb3e944c93f8b0`, CC0. ON00400 supplies session-01 MPRAGE T1, CUBE T2 and 3D CUBE FLAIR. ON01016 supplies session-01 FSPGR/SCIC T1 and CUBE T2; its FLAIR was not used. Example source records retain original filenames, URLs, sizes and SHA-256 values. Neither case has an independent tissue/WMH annotation in this work.

Earlier IXI025/ITIS/GRACE comparison records are historical and are not ground truth for these new cases. `PREVIOUS_0140_README.md` is historical context only. No publication materials are part of this update.


## 0.16 anatomical region module

FastSurfer 2.6.0 source commit `1dc024735371f65bc4b94a272cf596be6ddf4f21` is fetched separately and its runtime files are verified against the bundled registry. Official model record: https://doi.org/10.5281/zenodo.10390573 (Apache-2.0). The software archive includes attribution and the FastSurfer Apache license; it does not redistribute model weights. The module invokes inference only, without installing FreeSurfer surface-processing binaries.

| Official VINN model | SHA-256 |
|---|---|
| Coronal v2.0.0 | `73813957e83ec99d2c4e22f7854308916ec276d66ab7ed8ef8bf3998ba05e289` |
| Sagittal v2.0.0 | `edae6262d69526fea39a019f2dfd8df75eb705f8f025b9b97166e3e17b917414` |
| Axial v2.0.0 | `81ab25ccbfc432cc41fb6089d11ff2a45b5a88e659092096cb1e067269f806b8` |

See `regions_backend.json` for exact URLs, source archive hash and runtime file checksums. The 95-label schema is derived from the official network LUT and hemisphere labels in its FreeSurfer color table. The adapter adds no anatomical ground truth.

## Scope of permissions

The application MIT license covers our code only. It does not grant rights to separately downloaded third-party code, weights or data. ForkNet+ has no explicit license at the pinned upstream source in our registry; its reuse/redistribution permissions remain unresolved and must be established with its rights holders for the intended use before wider distribution. No author permission is implied by download availability, and no permission request has been sent by this release. GRACE weights have separate research-use restrictions and are not bundled.


THIRD_PARTY_REVIEW.md records current model/data distinctions and the adapter license inconsistency. DEPENDENCY_LICENSE_INVENTORY.json separately inventories pinned Python dependencies. No author request has been sent.
