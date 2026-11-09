# Verification of 0.15.0

The installed wheel passed 91 automated tests; 56 application files and data resources matched source byte for byte. The clean installer completed with no broken pip requirements.

All 45 original cached author output panels matched within 0.000006219 maximum absolute probability difference. This checks the Python graph conversion on those examples, not anatomical accuracy or a live Wolfram installation.

The final LST policy reproduced every binary/probability voxel and both registration transforms exactly across repeated CPU runs. A third run in the clean installed environment also reproduced both native arrays exactly. Fixed-seed multithreaded registration had failed this check; single-thread Greedy solved it without disabling the original jitter.

| Real case | Inputs | Native spacing | WM prediction | FLAIR lesion candidates | Review flags |
|---|---|---|---|---|---|
| ON00400 | T1/T2/3D FLAIR | 1.0000 × 1.0000 × 1.0000 mm | 412.310 mL | 1.522 mL | No simple flags |
| ON01016 | T1/T2 | 1.2000 × 1.0547 × 1.0547 mm | 350.594 mL | Not measured | bone_class_imbalance |

These volumes describe model predictions. A broad bone imbalance flag remains for ON01016. Absence of a simple flag does not establish correct anatomy. Both Uniform masks were independently checked as one 6-connected solid component with no enclosed 3D holes. All tissue volume counts were independently recomputed from the native label files.

Real Slicer 5.12.4 scene save/reopen checks verified all loaded original/derived arrays and every segmentation voxel, including 3D conversion. Geometry fixtures also covered NIfTI-2, float64 intensities, a negative-determinant frame, empty classes and missing FLAIR. The Qt launcher exercised real process progress, path metacharacters and parent/child cancellation. Its worker test did not run a neural model inside the panel; actual model inference was tested through the installed CLI.

Corrections found during development included the input-intensity failure, a float32 endpoint representation issue, the skull-name swap revealed by output_results.nb, LST registration nondeterminism, whitespace-sensitive upstream arguments, and process identity under nested PID namespaces. Historical failure records are retained as development evidence.

Limits: no independent tissue/WMH ground truth was available; one model output remains unnamed; the intensity profile uses one author example pair; vascular WMH accuracy is unestablished; Windows and WSL execution remain untested. The package is ready for research review, not an anatomically perfect or clinically validated system.
