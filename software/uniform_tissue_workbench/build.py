"""Build a verified review case from MRI and existing tissue segmentations."""

from pathlib import Path
import argparse, csv, importlib.util, json, os, shutil, subprocess, sys, time, traceback
import nibabel as nib
import numpy as np
from . import __version__
from .core import (
    sha256,
    json_write,
    validate_image,
    validate_schema,
    align_labels,
    save_native_labels,
    assess,
    review_findings,
    verify_case,
    forms_equal,
    corner_error,
    save_native_mri_values,
)

PACKAGE = Path(__file__).resolve().parent
RUNTIME = PACKAGE / "vendor/uniform0100"


def copy_source(source, directory, name):
    source = Path(source).resolve()
    suffix = ".nii.gz" if str(source).lower().endswith(".nii.gz") else ".nii"
    target = directory / (name + suffix)
    shutil.copyfile(source, target)
    if sha256(target) != sha256(source):
        raise ValueError("Input snapshot differs from source")
    return target


def build_case(
    mri_path,
    labels_path,
    output,
    *,
    uniform_path=None,
    schema_path=None,
    allow_label_resampling=False,
    case_name="Head",
    auxiliary_paths=(),
    resume=False,
    make_preview=True,
    auxiliary_geometry="consistent",
    label_role="reference",
    label_provenance=None,
):
    if label_role not in ["reference", "prediction"]:
        raise ValueError("Label role must be reference or prediction")
    if label_role == "prediction" and (
        not isinstance(label_provenance, dict) or not label_provenance.get("model_id")
    ):
        raise ValueError("Predicted labels require model provenance")
    label_provenance = {} if label_provenance is None else label_provenance
    if auxiliary_geometry not in ["consistent", "qform", "sform"]:
        raise ValueError("Unknown auxiliary geometry policy")
    sources = {
        "MRI": Path(mri_path).resolve(),
        "reference_labels": Path(labels_path).resolve(),
    }
    if uniform_path is not None:
        sources["provided_Uniform"] = Path(uniform_path).resolve()
    for i, p in enumerate(auxiliary_paths):
        sources["auxiliary_" + str(i + 1)] = Path(p).resolve()
    if (
        not isinstance(case_name, str)
        or not case_name.strip()
        or any(c in case_name for c in "\r\n\x00")
    ):
        raise ValueError("Nonempty single-line case name required")
    schema = json.loads(Path(schema_path or PACKAGE / "ixi025_labels.json").read_text())
    allowed = validate_schema(schema)
    hashes = {name: sha256(p) for name, p in sources.items()}
    out = Path(output).absolute()
    if out.exists():
        if not resume:
            raise FileExistsError(
                "Output already exists; choose a new directory or verify with --resume"
            )
        manifest = verify_case(out)
        if (
            manifest.get("case_name") != case_name
            or manifest.get("label_role", "reference") != label_role
            or manifest.get("label_provenance", {}) != label_provenance
            or manifest["source_sha256"] != hashes
            or manifest["schema"] != schema
            or manifest["label_resampling_requested"] != bool(allow_label_resampling)
            or manifest.get("auxiliary_geometry_policy", "consistent")
            != auxiliary_geometry
        ):
            raise ValueError("Resume inputs or settings differ from existing case")
        return manifest
    mri = nib.load(sources["MRI"])
    validate_image(mri)
    reference = nib.load(sources["reference_labels"])
    labels, alignment = align_labels(reference, mri, allowed, allow_label_resampling)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.mkdir(exist_ok=False)
    started = time.perf_counter()
    json_write(
        out / "status.json", dict(status="building", software_version=__version__)
    )
    try:
        for n in ["inputs", "volumes", "review"]:
            (out / n).mkdir()
        snapshots = {}
        for name, p in sources.items():
            snapshots[name] = copy_source(p, out / "inputs", name)
        auxiliary_geometry_records = []
        for name, path in snapshots.items():
            if name.startswith("auxiliary"):
                auxiliary = nib.load(path)
                selected = (
                    None if auxiliary_geometry == "consistent" else auxiliary_geometry
                )
                validate_image(auxiliary, selected_form=selected)
                active = (
                    auxiliary.affine
                    if selected is None
                    else getattr(auxiliary, "get_" + selected)()
                )
                q, qc = auxiliary.get_qform(coded=True)
                sf, sc = auxiliary.get_sform(coded=True)
                auxiliary_geometry_records.append(
                    dict(
                        file=path.relative_to(out).as_posix(),
                        policy=auxiliary_geometry,
                        active_affine=active.tolist(),
                        source_shape=list(auxiliary.shape),
                        source_forms={
                            name: value.tolist()
                            for name, value in [("qform", q), ("sform", sf)]
                            if value is not None
                        },
                        qform_sform_corner_difference_mm=corner_error(
                            q, sf, auxiliary.shape
                        )
                        if qc and sc
                        else None,
                        interpolation=False,
                        source_bytes_unchanged=True,
                    )
                )
        display_MRI = None
        display_MRI_policy = {}
        if (
            float(getattr(mri.dataobj, "slope", 1.0)) != 1.0
            or float(getattr(mri.dataobj, "inter", 0.0)) != 0.0
        ):
            display_MRI = out / "volumes/MRI_values_exact.nii.gz"
            display_MRI_policy = save_native_mri_values(mri, display_MRI)
        native = out / (
            "volumes/tissues_predicted.nii.gz"
            if label_role == "prediction"
            else "volumes/tissues15_reference.nii.gz"
        )
        save_native_labels(labels, mri, native)
        uniform = out / "volumes/Uniform_generated.nii.gz"
        generation = {}
        if uniform_path is None:
            freeze = json.loads((RUNTIME / "runtime_freeze.json").read_text())
            if not all(
                sha256(RUNTIME / n) == h for n, h in freeze["runtime_sha256"].items()
            ):
                raise ValueError("Frozen Uniform generator changed")
            worker = PACKAGE / "generate_uniform_worker.py"
            qc = out / "volumes/Uniform_generation.json"
            command = [
                sys.executable,
                str(worker),
                str(snapshots["MRI"]),
                str(uniform),
                str(qc),
            ]
            env = os.environ.copy()
            env.update(
                {
                    name: "2"
                    for name in [
                        "OMP_NUM_THREADS",
                        "OPENBLAS_NUM_THREADS",
                        "MKL_NUM_THREADS",
                        "NUMEXPR_NUM_THREADS",
                    ]
                }
            )
            with (out / "generation.log").open("w") as log:
                process = subprocess.run(
                    command, stdout=log, stderr=subprocess.STDOUT, env=env, timeout=600
                )
            if process.returncode:
                raise RuntimeError("Uniform generation failed; see generation.log")
            generation = json.loads(qc.read_text())
        else:
            values, uniform_alignment = align_labels(
                nib.load(snapshots["provided_Uniform"]), mri, {1}, False
            )
            save_native_labels(values, mri, uniform)
            generation = dict(
                origin="Externally supplied binary Uniform", alignment=uniform_alignment
            )
        check = nib.load(uniform)
        u = np.asanyarray(check.dataobj)
        if (
            not np.isin(u, [0, 1]).all()
            or not np.array_equal(check.affine, mri.affine)
            or not forms_equal(check, mri)
        ):
            raise ValueError(
                "Uniform must preserve exact native geometry and binary labels"
            )
        u = u.astype(bool)
        rows, stats, review_masks = assess(labels, u, mri.affine, schema)
        for name, mask in review_masks.items():
            save_native_labels(mask, mri, out / "volumes" / (name + ".nii.gz"))
        # The reference is used only after independent binary generation.
        spec = importlib.util.spec_from_file_location(
            "_uniform_binary_agreement", RUNTIME / "uniform_validation.py"
        )
        metric = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(metric)
        raw_ref = nib.Nifti1Image((labels > 0).astype(np.uint8), mri.affine)
        raw_ref.header.set_xyzt_units("mm")
        envelope = nib.load(out / "volumes/reference_envelope.nii.gz")
        stats["raw_labelled_region_agreement"] = metric.compare_binary_images(
            check, raw_ref
        )
        stats["filled_reference_envelope_agreement"] = metric.compare_binary_images(
            check, envelope
        )
        stats["comparison_role"] = (
            "Binary Uniform agreement with model predictions; not independent tissue accuracy"
            if label_role == "prediction"
            else "Agreement with imported labels; independent status must be established separately"
        )
        stats["label_role"] = label_role
        findings = review_findings(
            review_masks["labelled_outside_uniform"],
            mri.affine,
            "Labelled tissue outside Uniform",
        )
        findings += review_findings(
            review_masks["unlabelled_inside_uniform"],
            mri.affine,
            "Uniform region without a tissue label",
        )
        findings.sort(key=lambda r: r["voxels"], reverse=True)
        json_write(out / "label_schema.json", schema)
        json_write(out / "tissue_coverage.json", rows)
        json_write(out / "quality.json", stats)
        with (out / "tissue_coverage.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        color = [
            "# Auto Uniform Tissue Workbench display colors",
            "# Air display is cyan; original source colors remain in label_schema.json",
            "0 Background 0 0 0 0",
        ]
        for row in schema["labels"]:
            rgba = row.get("display_rgba", row["rgba"])
            color.append(
                str(row["id"])
                + " "
                + row["name"].replace(" ", "_")
                + " "
                + " ".join(str(round(v * 255)) for v in rgba[:3])
                + " 255"
            )
        (out / "tissues15.ctbl").write_text("\n".join(color) + "\n")
        shutil.copyfile(PACKAGE / "slicer_viewer.py", out / "Open_in_Slicer.py")
        shutil.copyfile(PACKAGE / "scene_geometry.py", out / "scene_geometry.py")
        if make_preview:
            from .visual import render_preview

            render_preview(
                mri,
                labels,
                u,
                schema,
                out / "review/overview.png",
                case_name=case_name,
                label_role=label_role,
            )
        actual = {name: sha256(p) for name, p in sources.items()}
        if actual != hashes:
            raise ValueError("Original inputs changed during the run")
        manifest = dict(
            schema_version=2,
            status="complete",
            label_role=label_role,
            label_provenance=label_provenance,
            software_version=__version__,
            case_name=case_name,
            source_sha256=hashes,
            schema=schema,
            label_alignment=alignment,
            label_resampling_requested=bool(allow_label_resampling),
            input_MRI_bytes_preserved=True,
            original_reference_bytes_preserved=(label_role == "reference"),
            original_tissue_label_bytes_preserved=True,
            reference_labels_clipped=False,
            algorithm_role=(
                "Automatic tissue prediction by "
                + str(label_provenance.get("model", "external model"))
                + "; independent binary Uniform"
                if label_role == "prediction"
                else "Binary Uniform generation plus reference label import/audit"
            ),
            generation=generation,
            quality=stats,
            review_findings=findings,
            artifacts=dict(
                MRI=snapshots["MRI"].relative_to(out).as_posix(),
                reference_source=snapshots["reference_labels"]
                .relative_to(out)
                .as_posix(),
                reference_labels=native.relative_to(out).as_posix(),
                tissue_labels=native.relative_to(out).as_posix(),
                Uniform="volumes/Uniform_generated.nii.gz",
                reference_envelope="volumes/reference_envelope.nii.gz",
                labelled_outside_uniform="volumes/labelled_outside_uniform.nii.gz",
                unlabelled_inside_uniform="volumes/unlabelled_inside_uniform.nii.gz",
            ),
            auxiliary_geometry_policy=auxiliary_geometry,
            auxiliary_geometry=auxiliary_geometry_records,
            auxiliary_MRI=[
                p.relative_to(out).as_posix()
                for n, p in snapshots.items()
                if n.startswith("auxiliary")
            ],
            tissue_coverage=rows,
            label_counts={str(r["id"]): r["voxels"] for r in rows},
            elapsed_seconds=time.perf_counter() - started,
            human_anatomical_review="pending",
            smoothing=dict(
                MRI=False,
                Uniform=False,
                reference_labels=False,
                display_surface_factor=0.0,
            ),
        )
        if display_MRI is not None:
            manifest["artifacts"]["MRI_display"] = display_MRI.relative_to(
                out
            ).as_posix()
            manifest["MRI_display_policy"] = display_MRI_policy
        manifest["sha256"] = {
            p.relative_to(out).as_posix(): sha256(p)
            for p in sorted(out.rglob("*"))
            if p.is_file() and p.name not in ["case.json", "status.json"]
        }
        json_write(out / "case.json", manifest)
        json_write(out / "status.json", dict(status="complete"))
        verify_case(out)
        return manifest
    except Exception as error:
        json_write(
            out / "status.json",
            dict(status="failed", error_type=type(error).__name__, message=str(error)),
        )
        raise


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True)
    b = sub.add_parser(
        "build",
        help="Import existing tissue labels, generate Uniform, and build a review case",
    )
    b.add_argument("--mri", required=True, type=Path)
    b.add_argument("--labels", required=True, type=Path)
    b.add_argument("--output", required=True, type=Path)
    b.add_argument("--uniform-mask", type=Path)
    b.add_argument("--schema", type=Path)
    b.add_argument("--auxiliary-mri", type=Path, action="append", default=[])
    b.add_argument(
        "--allow-label-resampling",
        action="store_true",
        help="Nearest-neighbor label mapping only; images must already share registered world coordinates",
    )
    b.add_argument(
        "--auxiliary-geometry",
        choices=["consistent", "qform", "sform"],
        default="consistent",
        help="Explicit spatial form for auxiliary display volumes; primary MRI remains strict",
    )
    b.add_argument("--case-name", default="Head")
    b.add_argument("--resume", action="store_true")
    b.add_argument("--no-preview", action="store_true")
    v = sub.add_parser("verify", help="Check saved case file integrity")
    v.add_argument("case", type=Path)
    args = p.parse_args(argv)
    try:
        if args.command == "verify":
            m = verify_case(args.case)
        else:
            m = build_case(
                args.mri,
                args.labels,
                args.output,
                uniform_path=args.uniform_mask,
                schema_path=args.schema,
                allow_label_resampling=args.allow_label_resampling,
                case_name=args.case_name,
                auxiliary_paths=args.auxiliary_mri,
                resume=args.resume,
                make_preview=not args.no_preview,
                auxiliary_geometry=args.auxiliary_geometry,
            )
    except (
        ValueError,
        OSError,
        RuntimeError,
        subprocess.TimeoutExpired,
        nib.filebasedimages.ImageFileError,
    ) as error:
        p.exit(2, "Uniform Tissue Workbench: " + str(error) + "\n")
    print(
        json.dumps(
            dict(
                status=m["status"],
                software_version=m["software_version"],
                case_name=m["case_name"],
                labelled_outside_uniform=m["quality"][
                    "labelled_outside_uniform_voxels"
                ],
                unlabelled_inside_uniform=m["quality"][
                    "unlabelled_inside_uniform_voxels"
                ],
                anatomical_review="pending",
            )
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
