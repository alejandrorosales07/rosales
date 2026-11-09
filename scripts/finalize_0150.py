"""Build verified release archives from completed development runs; never includes weights."""

from pathlib import Path
import hashlib, importlib.metadata, json, platform, shutil, sys, zipfile
import nibabel as nib, numpy as np
from scipy import ndimage as ndi
from uniform_tissue_workbench.core import sha256, json_write
from uniform_tissue_workbench.pipeline import verify_pipeline
from uniform_tissue_workbench.scene_pipeline import verify_review

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "software/uniform_tissue_workbench"


def checksum_manifest(root, files):
    p = root / "CONTENTS.sha256"
    p.write_text(
        "".join(sha256(root / name) + "  " + name + "\n" for name in sorted(files)),
        encoding="utf-8",
    )
    return p


def zip_files(root, destination, names):
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for name in sorted(names):
            z.write(root / name, root.name + "/" + name)
    with zipfile.ZipFile(destination) as z:
        if z.testzip() is not None:
            raise RuntimeError("Archive CRC check failed")
    return dict(
        filename=destination.name,
        bytes=destination.stat().st_size,
        sha256=sha256(destination),
        CRC_verified=True,
    )


def main():
    tests = json.loads((ROOT / "records/installed_wheel_tests.json").read_text())
    assert tests["passed"] and tests["tests_run"] == 91
    wheel = json.loads((ROOT / "records/wheel_verification.json").read_text())
    assert wheel["wheel_sha256"] == tests["wheel_sha256"]
    repeat = json.loads((ROOT / "records/LST_repeatability.json").read_text())
    assert repeat["passed"]
    source_cases = []
    archives = []
    for name in ["ON00400", "ON01016"]:
        case = ROOT / "validation" / (name + "_Release")
        m = verify_pipeline(case)
        export = ROOT / "examples" / (name + "_0150")
        review = verify_review(export)
        for file, h in m["settings"]["adapter_code"].items():
            assert sha256(PACKAGE / file) == h, (name, file)
        assert (
            sha256(PACKAGE / "forknet15_labels.json") == m["settings"]["schema_sha256"]
        )
        scene = json.loads((export / "scene_verification.json").read_text())
        reopen = json.loads((export / "scene_reopen_verification.json").read_text())
        assert (
            reopen["saved_scene_roundtrip_verified"]
            and reopen["all_segmentation_voxels_verified"]
        )
        assert sha256(export / scene["scene"]) == scene["scene_sha256"]
        assert sha256(export / "Open_in_Slicer.py") == sha256(
            PACKAGE / "slicer_pipeline.py"
        )
        for key, h in m["source_sha256"].items():
            assert sha256(export / "volumes" / (key + ".nii.gz")) == h
        tissue = json.loads((case / "measurements/tissue_volumes.json").read_text())
        lesion = json.loads((case / "measurements/WMH_volumes.json").read_text())
        quality = json.loads((case / "measurements/quality.json").read_text())
        image = nib.load(case / m["artifacts"]["T1"])
        labels = np.asarray(nib.load(case / m["artifacts"]["tissues"]).dataobj)
        u = np.asarray(nib.load(case / m["artifacts"]["Uniform"]).dataobj, dtype=bool)
        ml = abs(np.linalg.det(image.affine[:3, :3])) / 1000
        for row in tissue["tissues"]:
            count = int(np.count_nonzero(labels == row["id"]))
            assert count == row["voxels"]
            assert abs(count * ml - row["volume_ml"]) < 1e-8
        components = ndi.label(u, ndi.generate_binary_structure(3, 1))[1]
        holes = int(np.count_nonzero(ndi.binary_fill_holes(u) & ~u))
        assert components == 1 and holes == 0
        record = dict(
            case_name=name,
            elapsed_seconds=m["elapsed_seconds"],
            input_shapes={
                k: list(nib.load(case / relative).shape)
                for k, relative in m["artifacts"].items()
                if k in ["T1", "T2", "FLAIR"]
            },
            T1_spacing_mm=list(map(float, nib.affines.voxel_sizes(image.affine))),
            voxel_volume_ml=float(ml),
            input_MRI_bytes_preserved=True,
            Uniform_components=int(components),
            Uniform_enclosed_3D_holes=holes,
            all_volume_counts_independently_recomputed=True,
            tissue_summary=tissue["summary"],
            white_matter_volume_ml=sum(
                row["volume_ml"] for row in tissue["tissues"] if row["id"] in [6, 8]
            ),
            tissue_rows=tissue["tissues"],
            WMH=lesion,
            quality=quality,
            core_code_and_schema_match_current_release=True,
            loaded_native_arrays_checked=len(reopen["arrays"]),
            saved_scene_roundtrip_verified=True,
            maximum_Slicer_corner_displacement_mm=max(
                v["maximum_corner_displacement_mm"] for v in reopen["arrays"].values()
            ),
            source_pipeline_signature=m["signature"],
            scene_sha256=scene["scene_sha256"],
            reference_accuracy_measured=False,
        )
        source_cases.append(record)
        source = ROOT / "data" / name / "SOURCE.json"
        shutil.copyfile(source, export / "DATA_SOURCE.json")
        shutil.copyfile(
            ROOT / "records" / (name + "_native_review.png"),
            export / "native_review.png",
        )
        note = f"""# {name} Auto Uniform 0.15.0 review

Open `{scene["scene"]}` through 3D Slicer's Add Data, or run `Open_in_Slicer.py` inside Slicer for the custom controls. No Python ML environment is needed to inspect this saved example.

Original MRI files, native maps, measurement CSV/JSON files, optional probability/head diagnostics, and provenance are included. `provenance/source_pipeline.json` records the full execution; this export omits its temporary model-input cubes. `review.json` and `CONTENTS.sha256` describe the files actually included here.

MRI source: OpenNeuro ds005752, CC0; see DATA_SOURCE.json for filenames and hashes. No independent tissue or WMH reference annotation was used. Model predictions require anatomical review. No added mask smoothing. Fourteen named tissue channels; the extra output remains unassigned. The raw zero label-13 count does not measure anatomical lenses.

FLAIR/LST status: {lesion["status"]}. QC status: {quality["heuristic_status"]}. Review flags: {", ".join(f["code"] for f in quality["flags"]) or "none from the broad automated rules"}. These rules do not establish anatomical accuracy.

LST-AI estimates MS-trained FLAIR-hyperintense lesion candidates. Native FLAIR burden and T1-mapped overlap with predicted white matter are separate measurements. Missing FLAIR means not measured.
"""
        (export / "README.md").write_text(note, encoding="utf-8")
        names = set(review["sha256"]) | {
            "review.json",
            "native_expectations.json",
            "scene_verification.json",
            "scene_reopen_verification.json",
            scene["scene"],
            "DATA_SOURCE.json",
            "native_review.png",
            "README.md",
        }
        checksum_manifest(export, names)
        names.add("CONTENTS.sha256")
        out = ROOT.parent / (name + "_Auto_Uniform_0150.zip")
        archives.append(zip_files(export, out, names))
    comparison = json.loads((ROOT / "records/author_comparison.json").read_text())
    summary = dict(
        software_version="0.15.0",
        date="2026-11-05",
        status="research_build_verified",
        implementation_complete=True,
        anatomical_accuracy_established=False,
        full_15_tissue_identity_verified=False,
        confirmed_named_tissue_channels=14,
        unassigned_output="G4 Output4; preserved separately, excluded by default",
        tests=tests,
        wheel=wheel,
        author_cached_output_panels=len(comparison["comparisons"]),
        author_maximum_absolute_probability_difference=comparison[
            "maximum_absolute_difference"
        ],
        LST_repeatability=repeat,
        cases=source_cases,
        Windows_execution_tested=False,
        WSL_execution_tested=False,
        platform=dict(
            system=platform.system(),
            machine=platform.machine(),
            python=sys.version.split()[0],
            memory_limit_GiB=8,
        ),
        versions={
            k: importlib.metadata.version(k)
            for k in [
                "numpy",
                "scipy",
                "nibabel",
                "torch",
                "SimpleITK",
                "h5py",
                "lst-ai",
                "picsl-greedy",
                "brainles-hd-bet",
            ]
        },
        no_added_mask_smoothing=True,
        reference_labels_available=False,
        clinical_validation=False,
    )
    json_write(ROOT / "records/validation_summary.json", summary)
    json_write(
        ROOT / "records/STATUS.json",
        dict(
            status="research_build_verified",
            complete=True,
            software_version="0.15.0",
            anatomical_accuracy_established=False,
            full_15_tissue_identity_verified=False,
            Windows_execution_tested=False,
        ),
    )
    lines = [
        "# Verification of 0.15.0",
        "",
        f"The installed wheel passed {tests['tests_run']} automated tests; {wheel['application_files_verified']} application files and data resources matched source byte for byte. The clean installer completed with no broken pip requirements.",
        "",
        f"All 45 original cached author output panels matched within {comparison['maximum_absolute_difference']:.9f} maximum absolute probability difference. This checks the Python graph conversion on those examples, not anatomical accuracy or a live Wolfram installation.",
        "",
        "The final LST policy reproduced every binary/probability voxel and both registration transforms exactly across repeated CPU runs. A third run in the clean installed environment also reproduced both native arrays exactly. Fixed-seed multithreaded registration had failed this check; single-thread Greedy solved it without disabling the original jitter.",
        "",
        "| Real case | Inputs | Native spacing | WM prediction | FLAIR lesion candidates | Review flags |",
        "|---|---|---|---|---|---|",
    ]
    for r in source_cases:
        lesion = r["WMH"]
        lines.append(
            "| "
            + r["case_name"]
            + " | "
            + ("T1/T2/3D FLAIR" if lesion["status"] == "measured" else "T1/T2")
            + " | "
            + " × ".join(f"{v:.4f}" for v in r["T1_spacing_mm"])
            + " mm | "
            + f"{r['white_matter_volume_ml']:.3f} mL"
            + " | "
            + (
                f"{lesion['total_lesion_volume_ml']:.3f} mL"
                if lesion["status"] == "measured"
                else "Not measured"
            )
            + " | "
            + (", ".join(f["code"] for f in r["quality"]["flags"]) or "No simple flags")
            + " |"
        )
    lines += [
        "",
        "These volumes describe model predictions. A broad bone imbalance flag remains for ON01016. Absence of a simple flag does not establish correct anatomy. Both Uniform masks were independently checked as one 6-connected solid component with no enclosed 3D holes. All tissue volume counts were independently recomputed from the native label files.",
        "",
        "Real Slicer 5.12.4 scene save/reopen checks verified all loaded original/derived arrays and every segmentation voxel, including 3D conversion. Geometry fixtures also covered NIfTI-2, float64 intensities, a negative-determinant frame, empty classes and missing FLAIR. The Qt launcher exercised real process progress, path metacharacters and parent/child cancellation. Its worker test did not run a neural model inside the panel; actual model inference was tested through the installed CLI.",
        "",
        "Corrections found during development included the input-intensity failure, a float32 endpoint representation issue, the skull-name swap revealed by output_results.nb, LST registration nondeterminism, whitespace-sensitive upstream arguments, and process identity under nested PID namespaces. Historical failure records are retained as development evidence.",
        "",
        "Limits: no independent tissue/WMH ground truth was available; one model output remains unnamed; the intensity profile uses one author example pair; vascular WMH accuracy is unestablished; Windows and WSL execution remain untested. The package is ready for research review, not an anatomically perfect or clinically validated system.",
    ]
    (ROOT / "TESTING.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (ROOT / "DATA_ATTRIBUTION.txt").write_text(
        "New 0.15 examples: OpenNeuro ds005752, CC0. Original source filenames and SHA-256 values are included in each example DATA_SOURCE.json. See MODELS_AND_DATA.md for model and earlier-data attribution. No weights or earlier IXI/ITIS data are bundled in the software archive.\n"
    )
    exclusions = {"data", "validation", "examples", "__pycache__", "build"}
    names = set()
    for p in ROOT.rglob("*"):
        rel = p.relative_to(ROOT)
        if (
            not p.is_file()
            or any(
                v in exclusions
                or v.startswith(".")
                or v.endswith(".egg-info")
                or v.startswith(("scene_fixture_", "export_fixture_"))
                for v in rel.parts[:-1]
            )
            or p.name.startswith(".")
            or p.suffix == ".pyc"
            or p.name == "CONTENTS.sha256"
        ):
            continue
        if p.suffix in [
            ".pt",
            ".pth",
            ".wlnet",
            ".mat",
            ".nii",
            ".mrb",
        ] or p.name.endswith(".nii.gz"):
            raise ValueError("Unexpected model or MRI in software archive")
        names.add(rel.as_posix())
    checksum_manifest(ROOT, names)
    names.add("CONTENTS.sha256")
    archives.insert(
        0, zip_files(ROOT, ROOT.parent / "Auto_Uniform_Integrated_0150.zip", names)
    )
    json_write(
        ROOT.parent / "Auto_Uniform_0150_release_files.json", dict(artifacts=archives)
    )
    print(json.dumps(dict(status="verified", artifacts=archives), indent=2), flush=True)


if __name__ == "__main__":
    main()
