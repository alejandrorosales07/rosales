"""Compact, independently checksummed field reviews without duplicate solver files."""

from pathlib import Path
import json
import shutil
import tempfile
from . import __version__
from .core import json_write, sha256
from .fem_workflow import verify as verify_simulation


def verify(directory):
    root = Path(directory).resolve()
    report = json.loads((root / "fem_review.json").read_text())
    if report.get("status") != "complete" or not report.get("numerical_checks_passed"):
        raise ValueError("FEM review incomplete")
    for name, expected in report["sha256"].items():
        path = root / name
        if (
            not path.resolve().is_relative_to(root)
            or not path.is_file()
            or sha256(path) != expected
        ):
            raise ValueError("Changed FEM review artifact: " + name)
    return report


def export(directory, output, *, native_only=False):
    source = Path(directory).resolve()
    original = verify_simulation(source)
    target = Path(output).expanduser().absolute()
    if target.exists():
        raise FileExistsError("Choose a new FEM review directory")
    if target.resolve().is_relative_to(source) or source.is_relative_to(
        target.resolve()
    ):
        raise ValueError("Choose a review folder outside the original simulation")
    target.parent.mkdir(parents=True, exist_ok=True)
    specific = {
        "run.json",
        "domain/domain.json",
        "domain/working_domain.nii.gz",
        "mesh/mesh_quality.json",
        "solve/model.pro",
        "solve/GetDP.log",
        "solve/solver_verification.json",
        "preview/fields.png",
    }
    if not native_only:
        specific.add("solve/fields.npz")
    selected = [
        name
        for name in original["sha256"]
        if not any(part.startswith(".") for part in Path(name).parts)
        and (
            name in specific
            or any(
                name.startswith(prefix)
                for prefix in ["source/", "native/", "adapter_source/", "provenance/"]
            )
        )
    ]
    with tempfile.TemporaryDirectory(
        prefix=".fem-review-", dir=target.parent
    ) as temporary:
        work = Path(temporary)
        for name in selected:
            path = work / name
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / name, path)
            if sha256(path) != original["sha256"][name]:
                raise ValueError("Simulation changed during compact export: " + name)
        (work / "provenance").mkdir(exist_ok=True)
        package = Path(__file__).resolve().parent
        shutil.copyfile(
            package / "AUTO_UNIFORM_LICENSE.txt",
            work / "provenance/AUTO_UNIFORM_LICENSE.txt",
        )
        shutil.copyfile(
            package / "vendor/uniform0100/LICENSE",
            work / "provenance/UNIFORM_COMPONENT_LICENSE.txt",
        )
        shutil.copyfile(
            source / "simulation.json",
            work / "provenance/full_simulation_manifest.json",
        )
        # Display updates are derived afresh; the original numerical run and its
        # source snapshot retain their original hashes and parameter history.
        regenerated = False
        if (work / "source/source.json").is_file() and (
            work / "native/field_summary.json"
        ).is_file():
            if (work / "preview/fields.png").is_file():
                shutil.copyfile(
                    work / "preview/fields.png",
                    work / "provenance/original_run_preview.png",
                )
            from .fem_visual import preview

            preview(work / "source", work / "native", work / "preview/fields.png")
            regenerated = True
        readme = """# Exploratory MRI field review

This result uses a geometric lateral engineering montage, not an EEG-cap fit or a treatment plan.
Original T1 and masks are byte-identical snapshots. The segmentation and conductivity assumptions remain unvalidated.

Load source/T1.nii.gz in Slicer, then native/E_magnitude_V_per_m.nii.gz as a foreground overlay.
Review native/field_valid.nii.gz and preview/fields.png. Invalid field samples are NaN and are excluded from measurements.
Native vector files use NIfTI vector intent with physical RAS components. Units are V, V/m and A/m^2.

Read native/field_summary.json, fields_by_tissue.csv, fields_by_ROI.csv, domain/domain.json and solve/solver_verification.json.
The reports retain mesh coverage, missing voxels, explicit conductivity proxies and unclassified-head assumptions.
Numerical consistency does not establish mesh convergence, anatomical accuracy or clinical validity.

provenance/full_simulation_manifest.json records the full computational run. Its original file list includes heavy solver
intermediates intentionally absent from this compact review. fem_review.json checks only files supplied here.
Use uniform-tissues verify /path/to/this/folder with Auto Uniform 0.17 or later.
"""
        if native_only:
            readme += "\nThis native-only review omits the master tetrahedral fields. It is not a complete solver-restart archive.\n"
        else:
            readme += "\nsolve/fields.npz retains the master nodal potential, tetrahedra, material tags, RAS/metre nodes and elementwise E/J.\n"
        (work / "README.md").write_text(readme, encoding="utf-8")
        report = dict(
            status="complete",
            software_version=__version__,
            case_name=original["case_name"],
            source_simulation_sha256=sha256(source / "simulation.json"),
            numerical_checks_passed=original["numerical_checks_passed"],
            native_only=bool(native_only),
            master_mesh_fields_included=not native_only,
            present_tissue_count=original["present_tissue_count"],
            source_MRI_values_preserved=True,
            source_labels_changed=False,
            clinical_validation=False,
            anatomical_accuracy_established=False,
            mesh_convergence_established=False,
            flags=original["flags"],
            native_field_coverage=original["native_fields"]["field_coverage_fraction"],
            numerical_fields_changed=False,
            preview_regenerated_from_unchanged_fields=regenerated,
            preview_renderer_sha256=sha256(Path(__file__).with_name("fem_visual.py"))
            if regenerated
            else None,
            exporter_sha256=sha256(Path(__file__)),
        )
        report["sha256"] = {
            p.relative_to(work).as_posix(): sha256(p)
            for p in sorted(work.rglob("*"))
            if p.is_file()
            and not any(part.startswith(".") for part in p.relative_to(work).parts)
        }
        json_write(work / "fem_review.json", report)
        verify(work)
        work.rename(target)
    return report
