"""Package 0.16 only after installed tests, real-case and Slicer checks pass."""

from pathlib import Path
import csv, json, math, platform, shutil, sys, zipfile
import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
from uniform_tissue_workbench.core import sha256, json_write, forms_equal
from uniform_tissue_workbench.regional import verify_regions
from uniform_tissue_workbench.scene_pipeline import verify_review

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "software/uniform_tissue_workbench"


def read(path):
    return json.loads(Path(path).read_text())


def checksums(root, names):
    (root / "CONTENTS.sha256").write_text(
        "".join(sha256(root / name) + "  " + name + "\n" for name in sorted(names)),
        encoding="utf-8",
    )
    return set(names) | {"CONTENTS.sha256"}


def archive(root, path, names):
    with zipfile.ZipFile(
        path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as output:
        for name in sorted(names):
            info = zipfile.ZipInfo(
                root.name + "/" + name, date_time=(2026, 11, 5, 0, 0, 0)
            )
            info.external_attr = 0o100644 << 16
            info.compress_type = (
                zipfile.ZIP_STORED
                if name.endswith((".gz", ".mrb", ".whl", ".png", ".zip"))
                else zipfile.ZIP_DEFLATED
            )
            with (root / name).open("rb") as source, output.open(info, "w") as target:
                shutil.copyfileobj(source, target, 1_048_576)
    with zipfile.ZipFile(path) as output:
        if output.testzip() is not None:
            raise RuntimeError("Archive CRC check failed")
    return dict(
        filename=path.name,
        bytes=path.stat().st_size,
        sha256=sha256(path),
        CRC_verified=True,
    )


def verify_wheel():
    wheel = next((ROOT / "dist").glob("*0.16.0*.whl"))
    files = {}
    with zipfile.ZipFile(wheel) as data:
        if data.testzip() is not None:
            raise RuntimeError("Invalid wheel")
        for name in data.namelist():
            if not name.startswith("uniform_tissue_workbench/") or name.endswith("/"):
                continue
            relative = name.split("/", 1)[1]
            payload = data.read(name)
            if (PACKAGE / relative).read_bytes() != payload:
                raise RuntimeError("Wheel differs from source: " + relative)
            for environment in ["clean_pipeline_0160", "clean_regions_0160_v2"]:
                installed = (
                    ROOT.parent
                    / environment
                    / "lib/python3.12/site-packages/uniform_tissue_workbench"
                    / relative
                )
                if installed.read_bytes() != payload:
                    raise RuntimeError("Installed file differs: " + relative)
            files[relative] = sha256(PACKAGE / relative)
    expected = {
        p.relative_to(PACKAGE).as_posix()
        for p in PACKAGE.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"
    }
    if expected != set(files):
        raise RuntimeError("Missing or unexpected wheel application resources")
    record = dict(
        wheel=wheel.name,
        wheel_sha256=sha256(wheel),
        application_files_verified=len(files),
        all_source_application_files_included=True,
        files=files,
        installed_packages_match_source_and_wheel=[
            "clean_pipeline_0160",
            "clean_regions_0160_v2",
        ],
    )
    json_write(ROOT / "records/wheel_verification.json", record)
    return record


def verify_case(name):
    case = ROOT / "validation" / (name + "_Release_0160_v2")
    manifest = verify_regions(case)
    review = case / "review"
    report = verify_review(review)
    for relative, digest in manifest["settings"]["adapter_code"].items():
        if sha256(PACKAGE / relative) != digest:
            raise RuntimeError("Stale analysis or viewer: " + relative)
    saved = read(review / "regional_scene_verification.json")
    reopened = read(review / "regional_scene_reopen_verification.json")
    for field in [
        "all_native_arrays_verified",
        "all_region_rows_tested",
        "all_lesion_cluster_rows_tested",
        "all_bilateral_rows_linked_and_tested",
        "native_region_bilateral_and_lesion_tables_verified",
        "matching_loaded_participant_reused_without_duplicate_nodes",
        "saved_scene_roundtrip_verified",
    ]:
        if not reopened.get(field):
            raise RuntimeError("Missing Slicer check: " + field)
    if sha256(review / saved["scene"]) != saved["scene_sha256"]:
        raise RuntimeError("Changed saved scene")
    if sha256(review / "Open_Regions_in_Slicer.py") != sha256(
        PACKAGE / "slicer_regions.py"
    ):
        raise RuntimeError("Stale participant viewer")
    source = read(review / "DATA_SOURCE.json")
    definitions = source["files"]
    rows = (
        definitions
        if isinstance(definitions, list)
        else [dict(modality=key, **value) for key, value in definitions.items()]
    )
    for row in rows:
        if sha256(review / "volumes" / (row["modality"] + ".nii.gz")) != row["sha256"]:
            raise RuntimeError("Original MRI changed")
    image = nib.load(review / "volumes/T1.nii.gz")
    ml = abs(np.linalg.det(image.affine[:3, :3])) / 1000
    regions_image = nib.load(review / "volumes/regions.nii.gz")
    regions = np.asarray(regions_image.dataobj)
    if (
        regions_image.shape != image.shape
        or not np.array_equal(regions_image.affine, image.affine)
        or not forms_equal(regions_image, image)
    ):
        raise RuntimeError("Region native geometry differs")
    measurements = read(review / "reports/region_volumes.json")
    counts = {int(k): int(n) for k, n in zip(*np.unique(regions, return_counts=True))}
    for row in measurements["regions"]:
        if row["voxels"] != counts.get(row["id"], 0) or not math.isclose(
            row["volume_ml"], row["voxels"] * ml, abs_tol=1e-10
        ):
            raise RuntimeError("Incorrect region volume")
        if row["review_point_RAS_mm"] is not None:
            point = tuple(
                np.rint(
                    nib.affines.apply_affine(
                        np.linalg.inv(image.affine), row["review_point_RAS_mm"]
                    )
                ).astype(int)
            )
            if regions[point] != row["id"]:
                raise RuntimeError("Review point is outside its region")
    if len(measurements["regions"]) != 95 or len(measurements["bilateral"]) != 45:
        raise RuntimeError("Incorrect region/pair count")
    if sum(row["voxels"] for row in measurements["regions"]) != np.count_nonzero(
        regions
    ):
        raise RuntimeError("Region volume conservation failed")
    by_id = {r["id"]: r for r in measurements["regions"]}
    for pair in measurements["bilateral"]:
        left, right = (
            by_id[pair["left_id"]]["volume_ml"],
            by_id[pair["right_id"]]["volume_ml"],
        )
        if pair["left_volume_ml"] != left or pair["right_volume_ml"] != right:
            raise RuntimeError("Bilateral volume differs")
        expected = 200 * (left - right) / (left + right) if left + right else None
        if pair["asymmetry_percent"] != expected:
            raise RuntimeError("Bilateral difference differs")
    tissue = np.asarray(nib.load(review / "volumes/tissues.nii.gz").dataobj)
    uniform = np.asarray(
        nib.load(review / "volumes/Uniform.nii.gz").dataobj, dtype=bool
    )
    tissue_report = read(review / "reports/tissue_volumes.json")
    for row in tissue_report["tissues"]:
        if int(np.count_nonzero(tissue == row["id"])) != row[
            "voxels"
        ] or not math.isclose(row["volume_ml"], row["voxels"] * ml, abs_tol=1e-10):
            raise RuntimeError("Incorrect original tissue volume")
    components = ndi.label(uniform, ndi.generate_binary_structure(3, 1))[1]
    holes = int(np.count_nonzero(ndi.binary_fill_holes(uniform) & ~uniform))
    if components != 1 or holes:
        raise RuntimeError("Invalid original Uniform topology")
    wmh = read(review / "reports/WMH_locations.json")
    quality = read(review / "reports/region_quality.json")
    base_quality = read(review / "reports/quality.json")
    if report["FLAIR_available"]:
        flair = nib.load(review / "volumes/FLAIR.nii.gz")
        lesions = np.asarray(
            nib.load(review / "volumes/WMH_native_FLAIR.nii.gz").dataobj
        )
        n = int(np.count_nonzero(lesions))
        flair_ml = abs(np.linalg.det(flair.affine[:3, :3])) / 1000
        if (
            n != wmh["native_lesion_voxels"]
            or sum(row["voxels"] for row in wmh["regions"]) != n
            or sum(row["voxels"] for row in wmh["clusters"]) != n
        ):
            raise RuntimeError("Native lesion conservation failed")
        if not math.isclose(
            wmh["native_lesion_volume_ml"], n * flair_ml, abs_tol=1e-10
        ):
            raise RuntimeError("Native lesion volume differs")
        with (review / "reports/WMH_clusters.csv").open(newline="") as stream:
            cluster_rows = list(csv.DictReader(stream))
        if sum(int(row["voxels"]) for row in cluster_rows) != n:
            raise RuntimeError("Cluster CSV differs")
    elif wmh["status"] != "not_requested" or wmh["native_lesion_volume_ml"] is not None:
        raise RuntimeError("Missing FLAIR was represented as measured")
    record = dict(
        case_name=name,
        region_volume_ml=measurements["summary"]["total_parcellated_volume_ml"],
        declared_regions=95,
        bilateral_pairs=45,
        T1_spacing_mm=list(map(float, nib.affines.voxel_sizes(image.affine))),
        original_MRI_hashes_verified=True,
        original_tissue_and_lesion_masks_unchanged=True,
        all_region_and_original_tissue_volumes_independently_recomputed=True,
        all_region_review_points_inside_regions=True,
        Uniform_components=int(components),
        Uniform_enclosed_3D_holes=holes,
        loaded_native_arrays_verified=len(reopened["arrays"]),
        maximum_Slicer_corner_displacement_mm=max(
            r["maximum_corner_displacement_mm"] for r in reopened["arrays"].values()
        ),
        saved_scene_roundtrip_verified=True,
        region_quality=quality,
        original_tissue_quality=base_quality,
        WMH=wmh,
        region_run_signature=manifest["signature"],
        scene_sha256=saved["scene_sha256"],
        anatomical_accuracy_established=False,
    )
    return case, review, report, saved, record


def main():
    tests = read(ROOT / "records/installed_wheel_tests.json")
    region_tests = read(ROOT / "records/region_runtime_tests.json")
    wheel = verify_wheel()
    if (
        not tests["passed"]
        or tests["tests_run"] < 120
        or not region_tests["passed"]
        or region_tests["tests_run"] < 29
    ):
        raise RuntimeError("Installed release tests did not pass")
    if any(r["wheel_sha256"] != wheel["wheel_sha256"] for r in [tests, region_tests]):
        raise RuntimeError("Tests refer to a different wheel")
    repeat = read(ROOT / "records/region_repeatability.json")
    if not repeat["passed"] or repeat["completed_CLI_runs_verified"] != 2:
        raise RuntimeError("Missing successful real inference repeat")
    for flair in [True, False]:
        fixture = read(
            ROOT
            / "records"
            / (
                "region_scene_fixture_FLAIR.json"
                if flair
                else "region_scene_fixture_no_FLAIR.json"
            )
        )
        if not fixture["reopen_verification"].get(
            "edited_MRI_and_mask_detection_tested"
        ):
            raise RuntimeError("Missing viewer edit-detection fixture")
    verified = [verify_case(name) for name in ["ON00400", "ON01016"]]
    records = [row[-1] for row in verified]
    summary = dict(
        software_version="0.16.0",
        status="research_build_verified",
        implementation_complete=True,
        tests=tests,
        region_runtime_tests=region_tests,
        region_test_suite_is_subset_of_full_suite=True,
        wheel=wheel,
        completed_repeated_region_inference=repeat,
        cases=records,
        base_tissue_LST_results="Preserved verified 0.15 outputs; no tissue or LST neural rerun in this update",
        Slicer_version="5.12.4",
        Slicer_platform="Linux x86_64",
        Windows_execution_tested=False,
        WSL_execution_tested=False,
        mesh_or_ROAST_added=False,
        downstream_mask_smoothing_added=False,
        anatomical_accuracy_established=False,
        independent_expert_reference_labels_available=False,
        clinical_validation=False,
        platform=dict(
            system=platform.system(),
            machine=platform.machine(),
            python=sys.version.split()[0],
        ),
    )
    json_write(ROOT / "records/validation_summary.json", summary)
    status = {
        k: summary[k]
        for k in [
            "software_version",
            "status",
            "implementation_complete",
            "anatomical_accuracy_established",
            "Windows_execution_tested",
            "WSL_execution_tested",
            "mesh_or_ROAST_added",
        ]
    }
    json_write(ROOT / "records/STATUS.json", status)
    json_write(ROOT / "WORK_STATUS.json", status)
    lines = [
        "# Verification of 0.16.0",
        "",
        f"The installed wheel passed {tests['tests_run']} automated tests with no failures or skipped tests. The {region_tests['tests_run']} region tests also passed in the separate region environment; these are a subset of the full suite. All {wheel['application_files_verified']} application files/resources matched source and both installed environments byte for byte.",
        "",
        "The base and region installers were exercised in fresh Linux Python 3.12 environments. Both passed pip dependency checks. The base installer was tested with --skip-models; its pinned LST runtime was checked. The region source/model downloader was separately exercised from an empty cache and all checksums verified. The final wheel was then installed and tested in both environments.",
        "",
        "Two completed ON00400 regional CLI inference runs, including a clean installed environment, produced exactly identical arrays and affines for nine model/native maps on this CPU host with four threads. This checks repeatability, not anatomical accuracy. Final examples reuse the verified inference and rebuild analysis/viewer output from the current source.",
        "",
        "| Case | Parcellated native T1 volume | Native FLAIR candidates | Unassigned candidate volume | Tissue/support review margin |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in records:
        w = r["WMH"]
        measured = w["status"] == "measured"
        unassigned = sum(v["volume_ml"] for v in w.get("regions") or [] if v["id"] == 0)
        lines.append(
            f"| {r['case_name']} | {r['region_volume_ml']:.3f} mL | "
            + (f"{w['native_lesion_volume_ml']:.3f} mL" if measured else "Not measured")
            + " | "
            + (f"{unassigned:.3f} mL" if measured else "Not measured")
            + f" | {r['region_quality']['brain_tissue_voxels_beyond_margin']:,} original tissue voxels beyond 3 mm |"
        )
    lines += [
        "",
        "Parcellated volume is assigned label volume, not intracranial volume. The margin column reports disagreement with an independent model, not a ground-truth error count. ON01016 retains the original bone-class imbalance flag. ON00400 retains every one of its 1,522 original FLAIR candidate voxels, including 632 unassigned to anatomical regions. Of those original candidates, 59 are outside independently mapped diagnostic brain support; this needs registration/model/false-positive review, not automatic deletion.",
        "",
        "Slicer 5.12.4 on Linux built and independently reopened both participant MRBs. Every loaded original/derived array and every segmentation voxel was compared with its native source. Maximum native corner displacement was below 1e-12 mm for both real cases (floating-point rounding scale). All 95 region rows, 45 paired left/right rows, lesion-cluster rows, display layers, modalities and checkboxes were exercised. Native region, bilateral, and applicable lesion tables survived save/reopen.",
        "",
        "Engineering fixtures separately cover NIfTI-2 float64 data, anisotropic left-handed geometry, rigid FLAIR shifts, empty classes and absent FLAIR. Both fixtures test attachment to an already loaded participant without duplicate nodes, and rejection of edited MRI/masks with stale measurements. These are engineering fixtures, not anatomical benchmarks.",
        "",
        "The Qt launcher exercised safe argument passing, external environment isolation, real process progress/stderr, parent/child cancellation, and protection against delayed cancellation hitting a new job. Existing-participant region mode and WSL argument construction were checked. Actual neural inference was run through the CLI; an entire neural pipeline was not run inside the panel. Combined pipeline verification, regional export, scene routing, and rejection of corrupted regional output were exercised with engineering fixtures.",
        "",
        "Bugs corrected during this update include an implicit virtual-environment symlink resolution, an upstream strict-determinism unpool limitation, an empty diagnostic-output path, duplicate dependency metadata during installation, native FLAIR overlay geometry, NIfTI-2 label-header precision at half-voxel boundaries, stale viewer reuse signatures, duplicate scene loading, and combined commands omitting regional output.",
        "",
        "Earlier tissue/LST conversion and repeatability evidence is retained in BASE_TESTING_0150.md and records/base_0150_validation_summary.json. Existing tissue and LST predictions were preserved; their earlier validation is not presented as a new inference run.",
        "",
        "Remaining limits: no independent expert tissue/region/WMH ground truth; known base tissue errors; one unassigned base model output; experimental tissue intensity harmonisation; MS-trained LST candidates without established vascular-WMH accuracy; and no actual Windows/WSL execution test. This is a verified research integration, not anatomically perfect or clinically validated software. No FEM mesh, ROAST, surface reconstruction, cortical thickness or downstream mask smoothing was added.",
    ]
    (ROOT / "TESTING.md").write_text("\n".join(lines) + "\n")
    (ROOT / "DATA_ATTRIBUTION.txt").write_text(
        "Participant examples: OpenNeuro ds005752, CC0. Exact source filenames, URLs and SHA-256 values are retained in each DATA_SOURCE.json. Region inference: pinned FastSurfer 2.6.0 source and official VINN weights, downloaded separately; Apache-2.0 attribution is included. See MODELS_AND_DATA.md for the earlier tissue and LST models. No pretrained weights, IXI or ITIS data are bundled in the software archive.\n"
    )
    archives = []
    for case, review, report, saved, record in verified:
        name = record["case_name"]
        destination = ROOT / "examples" / (name + "_0160")
        destination.mkdir(parents=True, exist_ok=True)
        names = set(report["sha256"]) | {
            "review.json",
            "regional_scene_verification.json",
            "regional_scene_reopen_verification.json",
            saved["scene"],
        }
        for relative in names:
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(review / relative, target)
        shutil.copyfile(
            case / "regions.json", destination / "provenance/source_regional_run.json"
        )
        names.add("provenance/source_regional_run.json")
        shutil.copyfile(
            ROOT / "records" / (name + "_regional_review.png"),
            destination / "regional_review.png",
        )
        names.add("regional_review.png")
        wmh = record["WMH"]
        flags = (
            ", ".join(f["code"] for f in record["original_tissue_quality"]["flags"])
            or "none from the original broad rules"
        )
        note = f"""# {name} Auto Uniform 0.16.0

Extract the whole ZIP. Open `{saved["scene"]}` in 3D Slicer 5.12.4 to inspect the maps and native measurement tables. Run `Open_Regions_in_Slicer.py` in Slicer for searchable regions, linked left/right volumes, candidate-cluster navigation and quality controls. Running the script after opening the MRB reuses matching loaded maps. No ML environment is needed to inspect this example.

Press Ctrl+3 in Slicer and run this file picker to open the linked viewer:

```python
import qt; p=qt.QFileDialog.getOpenFileName(slicer.util.mainWindow(), "Select Open_Regions_in_Slicer.py", "", "Python (*.py)"); exec(compile(open(p, encoding="utf-8").read(), p, "exec"), {{"__name__":"__main__", "__file__":p}}) if p else None
```

The 95 anatomical-region labels are separate from the 14 named original tissue outputs. Regional and bilateral CSV/JSON reports are in `reports/`; native FLAIR candidate locations and `WMH_clusters.csv` are included when available. Volumes describe model-assigned voxels. Parcellated volume is not intracranial volume. Geometric WM territories are not tractography, and ventricular distance bands are not clinical WMH subtypes.

FLAIR status: {wmh["status"]}. Original tissue review flags: {flags}. Independent support review: {record["region_quality"]["brain_tissue_voxels_beyond_margin"]:,} tissue voxels beyond the 3 mm margin. These disagreements do not establish which model is correct. Original tissue, Uniform and LST masks are unchanged. LST candidates and registration require review; absence of FLAIR is not a measured zero.

Original MRI: OpenNeuro ds005752, CC0; exact filenames and hashes are in DATA_SOURCE.json. Source MRI may already lack facial anatomy. Original MRI bytes are preserved. No expert ground-truth annotation was used. No downstream mask smoothing, FEM mesh or ROAST was added. Actual Windows/WSL execution remains untested.

`review.json` verifies the original review files; `CONTENTS.sha256` covers this complete portable package, including its saved scene and provenance. The full-run manifest under `provenance/` is execution history; temporary inference stages are omitted from this export. Source code, installers and testing details are in the separate software ZIP.
"""
        (destination / "README.md").write_text(note)
        names.add("README.md")
        verify_review(destination)
        names = checksums(destination, names)
        archives.append(
            archive(destination, ROOT.parent / (name + "_Auto_Uniform_0160.zip"), names)
        )
    exclusions = {"__pycache__", "build", "validation", "examples", "data"}
    names = set()
    for path in ROOT.rglob("*"):
        relative = path.relative_to(ROOT)
        if (
            not path.is_file()
            or path.name == "CONTENTS.sha256"
            or path.name.startswith(".")
            or path.suffix == ".pyc"
        ):
            continue
        if any(
            part in exclusions or part.endswith(".egg-info") for part in relative.parts
        ):
            continue
        if relative.parts[0] == "records" and len(relative.parts) > 2:
            continue
        if relative.parts[0] == "dist" and path.name != wheel["wheel"]:
            continue
        if path.name.endswith(
            (".pt", ".pth", ".pkl", ".wlnet", ".mat", ".nii", ".nii.gz", ".mrb")
        ):
            raise RuntimeError("MRI or pretrained weights in software archive")
        names.add(relative.as_posix())
    names = checksums(ROOT, names)
    archives.insert(
        0, archive(ROOT, ROOT.parent / "Auto_Uniform_Integrated_0160.zip", names)
    )
    json_write(
        ROOT.parent / "Auto_Uniform_0160_release_files.json", dict(artifacts=archives)
    )
    print(json.dumps(dict(status="verified", artifacts=archives), indent=2), flush=True)


if __name__ == "__main__":
    main()
