"""Opt-in multiregion simulation, isolated from anatomical prediction outputs."""

from pathlib import Path
import json
import shutil
import time
import uuid
import numpy as np
import nibabel as nib
from . import __version__
from .core import sha256, json_write, validate_image
from .pipeline import digest
from .fem_backend import doctor, default_cache
from .fem_domain import load_case, lateral_demo, domain, check_montage
from .fem_materials import read_materials, inspect_labels
from .fem_mesh import generate_mesh
from .fem_solver import solve
from .fem_exports import export

PACKAGE = Path(__file__).resolve().parent


def preflight(directory, materials=None):
    case = load_case(directory)
    profile = read_materials(materials)
    audit = inspect_labels(
        case["labels"], case["image"], profile, case["uniform"], exploratory=True
    )
    audit.update(
        case_name=case["report"]["case_name"],
        strict_simulation_ready=not bool(audit["flags"]),
        declared_tissues=len(profile["materials"]),
        present_tissues=len(set(map(int, np.unique(case["labels"]))) - {0}),
    )
    return audit


def verify(directory):
    root = Path(directory).resolve()
    report = json.loads((root / "simulation.json").read_text())
    if report.get("status") != "complete":
        raise ValueError("Simulation incomplete")
    for name, expected in report["sha256"].items():
        path = root / name
        if (
            not path.resolve().is_relative_to(root)
            or not path.is_file()
            or sha256(path) != expected
        ):
            raise ValueError("Changed simulation artifact: " + name)
    if not report.get("numerical_checks_passed"):
        raise ValueError("Simulation has no passing independent numerical checks")
    return report


def _verify_stage(root, signature):
    record = json.loads((root / "stage.json").read_text())
    if record.get("status") != "complete" or record.get("signature") != signature:
        raise ValueError("Simulation stage signature changed")
    for name, expected in record["sha256"].items():
        path = root / name
        if (
            not path.resolve().is_relative_to(root)
            or not path.is_file()
            or sha256(path) != expected
        ):
            raise ValueError("Changed simulation stage artifact: " + name)
    return record


def _stage(root, name, signature, operation, progress):
    target = root / name
    if target.exists():
        record = _verify_stage(target, signature)
        if progress:
            progress(dict(stage=name, status="verified_existing"))
        return record
    work = root / (".pending-" + name + "-" + uuid.uuid4().hex)
    work.mkdir()
    json_write(
        work / "ownership.json",
        dict(pipeline="auto-uniform-fem-0170", stage=name, signature=signature),
    )
    if progress:
        progress(dict(stage=name, status="running"))
    start = time.perf_counter()
    try:
        operation(work)
        hashes = {
            p.relative_to(work).as_posix(): sha256(p)
            for p in sorted(work.rglob("*"))
            if p.is_file()
            and p.name != "stage.json"
            and not any(part.startswith(".") for part in p.relative_to(work).parts)
        }
        record = dict(
            status="complete",
            signature=signature,
            elapsed_seconds=time.perf_counter() - start,
            sha256=hashes,
        )
        json_write(work / "stage.json", record)
        _verify_stage(work, signature)
        work.rename(target)
        return record
    except BaseException as error:
        json_write(
            work / "failure.json",
            dict(status="failed", error_type=type(error).__name__, message=str(error)),
        )
        raise


def _source_case(root):
    record = json.loads((root / "source.json").read_text())
    paths = {k: root / v for k, v in record["volumes"].items()}
    image = nib.load(paths["T1"])
    validate_image(image)
    arrays = {}
    for key in ["tissues", "Uniform"]:
        im = nib.load(paths[key])
        arrays[key] = validate_image(im, label=True)
        if im.shape != image.shape or not np.array_equal(im.affine, image.affine):
            raise ValueError("Snapshot geometry changed")
    return dict(
        root=root,
        paths=paths,
        image=image,
        labels=arrays["tissues"],
        uniform=arrays["Uniform"],
        report=record,
    )


def run(
    directory,
    output,
    *,
    materials=None,
    montage=None,
    lateral=False,
    cache=None,
    exploratory=False,
    facet_mm=4.0,
    cell_mm=6.0,
    distance_mm=0.6,
    resume=False,
    progress=None,
    linear_solver="cg-gamg",
    max_nodes=350000,
    max_tets=2000000,
):
    case = load_case(directory)
    root = Path(output).expanduser().resolve()
    if root.is_relative_to(case["root"]) or case["root"].is_relative_to(root):
        raise ValueError("Choose a simulation folder outside the source case")
    if bool(montage is not None) == bool(lateral):
        raise ValueError("Choose one explicit montage JSON or --lateral-demo")
    profile = read_materials(materials)
    inspect_labels(
        case["labels"], case["image"], profile, case["uniform"], exploratory=exploratory
    )
    placement = (
        lateral_demo(case, profile)
        if lateral
        else check_montage(json.loads(Path(montage).read_text()))
    )
    if any(not np.isfinite(v) or v <= 0 for v in [facet_mm, cell_mm, distance_mm]):
        raise ValueError("Positive finite meshing criteria required")
    if linear_solver not in ["direct", "cg-gamg"]:
        raise ValueError("Choose direct or cg-gamg linear solver")
    if (
        type(max_nodes) is not int
        or type(max_tets) is not int
        or not 100 <= max_nodes <= 2000000
        or not 100 <= max_tets <= 10000000
    ):
        raise ValueError(
            "Explicit mesh budgets require 100..2000000 nodes and 100..10000000 tetrahedra"
        )
    tools = doctor(cache or default_cache())
    keys = ["T1", "tissues", "Uniform"] + [
        k for k in ["regions", "WMH_on_T1"] if k in case["paths"]
    ]
    inputs = {k: case["paths"][k] for k in keys}
    hashes = {k: sha256(p) for k, p in inputs.items()}
    code = {p.name: sha256(p) for p in sorted(PACKAGE.glob("fem_*.py"))}
    code.update(
        {p.name: sha256(p) for p in [PACKAGE / "core.py", PACKAGE / "fem_backend.json"]}
    )
    settings = dict(
        software_version=__version__,
        source_sha256=hashes,
        source_manifest_sha256=sha256(case["manifest"]),
        code=code,
        materials=profile,
        montage=placement,
        exploratory=bool(exploratory),
        facet_size_mm=facet_mm,
        cell_radius_mm=cell_mm,
        distance_bound_mm=distance_mm,
        mesher_seed=1729,
        linear_solver=linear_solver,
        max_nodes=max_nodes,
        max_tets=max_tets,
        tools={k: r["sha256"] for k, r in tools["binaries"].items()},
    )
    signature = digest(settings)
    started = time.perf_counter()
    if root.exists():
        if not resume:
            raise FileExistsError("Output exists; choose a new folder or --resume")
        old = json.loads((root / "run.json").read_text())
        if old.get("signature") != signature:
            raise ValueError("Resume inputs, code, or settings differ")
        if (root / "simulation.json").is_file():
            return verify(root)
    else:
        root.mkdir(parents=True)
        json_write(root / "run.json", dict(signature=signature, settings=settings))
    records = {}

    def report(value):
        json_write(root / "status.json", value)
        if progress:
            progress(value)

    def perform(name, operation):
        records[name] = _stage(
            root, name, digest(dict(run=signature, stage=name)), operation, report
        )

    def snapshot(out):
        volumes = {}
        for key, path in inputs.items():
            suffix = ".nii.gz" if path.name.lower().endswith(".nii.gz") else ".nii"
            target = out / (key + suffix)
            shutil.copyfile(path, target)
            if sha256(target) != hashes[key]:
                raise ValueError("Source changed during snapshot")
            volumes[key] = target.name
        shutil.copyfile(case["manifest"], out / "original_case_manifest.json")
        for name, path in case.get("provenance", {}).items():
            shutil.copyfile(path, out / name)
        json_write(
            out / "source.json",
            dict(
                case_name=case["report"]["case_name"],
                volumes=volumes,
                original_sha256=hashes,
                source_labels_changed=False,
            ),
        )

    try:
        perform("source", snapshot)
        native = _source_case(root / "source")
        perform(
            "domain",
            lambda p: domain(native, profile, placement, p, exploratory=exploratory),
        )
        audit = json.loads((root / "domain/domain.json").read_text())

        def mesh_operation(out):
            im = nib.load(root / "domain/working_domain.nii.gz")
            generate_mesh(
                np.asarray(im.dataobj),
                im.affine,
                tools["binaries"]["cgalmesh"]["path"],
                out,
                facet_mm=facet_mm,
                cell_mm=cell_mm,
                distance_mm=distance_mm,
                max_nodes=max_nodes,
                max_tets=max_tets,
            )

        perform("mesh", mesh_operation)
        with np.load(root / "mesh/mesh.npz") as mesh:
            nodes, tets, tags = [
                mesh[k] for k in ["nodes_m", "tetrahedra", "physical_tags"]
            ]
        perform(
            "solve",
            lambda p: solve(
                nodes,
                tets,
                tags,
                audit["material_definitions"],
                audit["electrodes"],
                tools["binaries"]["getdp"]["path"],
                p,
                linear_solver=linear_solver,
            ),
        )
        with np.load(root / "solve/fields.npz") as fields:
            voltage, e, j = [
                fields[k] for k in ["potential_V", "E_V_per_m", "J_A_per_m2"]
            ]
        perform(
            "native",
            lambda p: export(
                native,
                nodes,
                tets,
                tags,
                voltage,
                e,
                j,
                audit["material_definitions"],
                p,
            ),
        )
        from .fem_visual import preview

        perform(
            "preview",
            lambda p: preview(root / "source", root / "native", p / "fields.png"),
        )
        if any(sha256(path) != hashes[key] for key, path in inputs.items()):
            raise ValueError("Original source changed during simulation")
        solver = json.loads((root / "solve/solver_verification.json").read_text())
        sampling = json.loads((root / "native/field_summary.json").read_text())
        flags = list(audit["flags"])
        for row in sampling["tissues"]:
            if abs(row["mesh_volume_relative_error"]) > 0.1:
                flags.append(
                    dict(
                        code="mesh_tissue_volume_differs_over_10_percent",
                        source_id=row["source_id"],
                        name=row["name"],
                        relative_volume_error=row["mesh_volume_relative_error"],
                    )
                )
            if row["field_coverage_fraction"] < 0.9:
                flags.append(
                    dict(
                        code="native_tissue_coverage_below_90_percent",
                        source_id=row["source_id"],
                        name=row["name"],
                        fraction_covered=row["field_coverage_fraction"],
                    )
                )
        if sampling["field_coverage_fraction"] < 1:
            flags.append(
                dict(
                    code="native_voxels_outside_matching_mesh_material",
                    missing_voxels=sampling["tissue_voxels"]
                    - sampling["valid_field_voxels"],
                    fraction_covered=sampling["field_coverage_fraction"],
                )
            )
        if solver["connected_components"] > 1:
            flags.append(
                dict(
                    code="disconnected_material_components",
                    count=solver["connected_components"],
                    interpretation="Each component has a voltage gauge; no artificial conductive bridges added",
                )
            )
        result = dict(
            status="complete",
            software_version=__version__,
            case_name=case["report"]["case_name"],
            signature=signature,
            elapsed_seconds=time.perf_counter() - started,
            implementation="Python ROAST-components multiregion FEM adapter",
            official_ROAST_MATLAB_entrypoint_used=False,
            present_tissue_count=audit["present_tissue_count"],
            declared_tissue_count=audit["declared_tissue_count"],
            numerical_checks_passed=solver["numerical_checks_passed"],
            anatomical_accuracy_established=False,
            clinical_validation=False,
            source_labels_changed=False,
            source_MRI_values_preserved=True,
            added_source_mask_smoothing=False,
            exploratory=bool(exploratory),
            flags=flags,
            mesh_convergence_established=False,
            montage=placement,
            numerics=solver,
            native_fields=sampling,
            stage_signatures={k: v["signature"] for k, v in records.items()},
        )
        report(
            dict(
                status="complete",
                numerical_checks_passed=True,
                anatomical_review="pending",
            )
        )
        result["sha256"] = {
            p.relative_to(root).as_posix(): sha256(p)
            for p in sorted(root.rglob("*"))
            if p.is_file()
            and not any(part.startswith(".") for part in p.relative_to(root).parts)
            and p.name != "simulation.json"
        }
        json_write(root / "simulation.json", result)
        return verify(root)
    except BaseException as error:
        report(
            dict(status="failed", error_type=type(error).__name__, message=str(error))
        )
        raise
