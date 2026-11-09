"""Command line interface for model setup, prediction, import and verification."""

import argparse, importlib.util, json, subprocess, sys
from pathlib import Path
from . import __version__
from .models import MODEL, default_cache, fetch_weights, verify_weights


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "build":
        from .build import main as build_main

        return build_main(argv)

    def emit(value):
        from .desktop_workflow import result_line

        print(
            "\n" + result_line(value)
            if a.worker_result
            else json.dumps(value, indent=2),
            flush=True,
        )

    p = argparse.ArgumentParser(
        description="Automatic research tissue prediction and native-grid Slicer review"
    )
    p.add_argument("--version", action="version", version=__version__)
    p.add_argument("--worker-result", action="store_true", help=argparse.SUPPRESS)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("build", help="Import existing reference labels; use build --help")
    v = sub.add_parser("verify")
    v.add_argument("case", type=Path)
    s = sub.add_parser("scene")
    s.add_argument("case", type=Path)
    s.add_argument("--slicer", type=Path, required=True)
    d = sub.add_parser("doctor")
    d.add_argument("--weights", type=Path)
    m = sub.add_parser("model")
    ms = m.add_subparsers(dest="action", required=True)
    ms.add_parser("info")
    f = ms.add_parser("fetch")
    f.add_argument("--cache", type=Path, default=default_cache())
    b = sub.add_parser("predict", help="Predict11 head tissues from T1 only")
    for name in ["mri", "output"]:
        b.add_argument("--" + name, type=Path, required=True)
    b.add_argument("--weights", type=Path, default=default_cache() / MODEL["filename"])
    b.add_argument("--case-name", default="Head")
    b.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    b.add_argument("--threads", type=int, default=4)
    b.add_argument("--overlap", type=float, default=0.8)
    b.add_argument(
        "--normalization", choices=["percentile", "fixed255"], default="percentile"
    )
    b.add_argument("--uncertain-threshold", type=float, default=0.55)
    b.add_argument("--resume", action="store_true")
    b.add_argument("--no-preview", action="store_true")
    e = sub.add_parser(
        "evaluate",
        help="Compare frozen GRACE11 predictions with ITIS15 candidate reference classes",
    )
    for key in ["mri", "prediction", "reference", "output"]:
        e.add_argument("--" + key, type=Path, required=True)
    e.add_argument("--profile", type=Path)
    e.add_argument("--protocol", type=Path)
    e.add_argument("--case-name", default="Head")
    e.add_argument("--no-preview", action="store_true")
    pipeline = sub.add_parser(
        "pipeline",
        help="Whole-head Uniform, ForkNet+ tissues, optional FLAIR/LST, native volumes",
    )
    for key in ["t1", "t2", "forknet-weights", "output"]:
        pipeline.add_argument("--" + key, type=Path, required=True)
    for key in ["flair", "lst-models", "hdbet-models"]:
        pipeline.add_argument("--" + key, type=Path)
    pipeline.add_argument("--case-name", default="Head")
    pipeline.add_argument("--threads", type=int, default=4)
    pipeline.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    pipeline.add_argument("--tissue-threshold", type=float, default=0.3)
    pipeline.add_argument("--lesion-threshold", type=float, default=0.5)
    pipeline.add_argument(
        "--include-unverified-lens",
        action="store_true",
        help="Experimental: allow unnamed G4 output4 to compete as Lens_candidate; identity unverified",
    )
    pipeline.add_argument("--resume", action="store_true")
    pipeline.add_argument(
        "--regions-python",
        type=Path,
        help="Optional separate FastSurfer Python; adds anatomical region analysis",
    )
    pipeline.add_argument("--regions-cache", type=Path)
    pipeline.add_argument(
        "--refine-anatomy",
        action="store_true",
        help="After regions, create a separate reversible anatomical consistency review; requires --regions-python",
    )
    ar = sub.add_parser(
        "anatomy-refine",
        help="Audit every native slice and propose conservative corrections using independent brain regions and three-plane scores",
    )
    for key in ["case", "output"]:
        ar.add_argument("--" + key, type=Path, required=True)
    ar.add_argument(
        "--all-label-evidence",
        type=Path,
        help="Verified whole-head score statistics and prepared cubes",
    )
    ar.add_argument("--weights", type=Path)
    ar.add_argument("--prepared", type=Path)
    ar.add_argument("--scores", type=Path)
    ar.add_argument("--threads", type=int, default=4)
    ar.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ar.add_argument("--no-html", action="store_true")
    av = sub.add_parser(
        "anatomy-verify",
        help="Verify original bytes, native geometry and exact changed-voxel audit",
    )
    av.add_argument("case", type=Path)
    imp = sub.add_parser(
        "desktop-import",
        help="Import a participant ZIP as an immutable data-only viewing copy",
    )
    imp.add_argument("--archive", type=Path, required=True)
    imp.add_argument("--cache", type=Path, required=True)
    di = sub.add_parser(
        "desktop-inspect",
        help="Verify the final result and write a data-only desktop review descriptor",
    )
    di.add_argument("--case", type=Path, required=True)
    di.add_argument("--output", type=Path, required=True)
    di.add_argument("--require-refined", action="store_true")
    dc = sub.add_parser(
        "desktop-check",
        help="Check desktop processing environments and requested model caches",
    )
    dc.add_argument("--cache", type=Path, required=True)
    dc.add_argument("--regions-python", type=Path)
    dc.add_argument("--regions-cache", type=Path)
    dc.add_argument("--flair", action="store_true")
    dc.add_argument("--output-directory", type=Path)
    dj = sub.add_parser("desktop-job-status", help="Inspect a private desktop job")
    dj.add_argument("--control", type=Path, required=True)
    dj.add_argument("--token", required=True)
    sub.add_parser(
        "reference-schema",
        help="Print the exact confirmed tissue identity schema for reference annotation",
    )
    re = sub.add_parser(
        "reference-evaluate",
        help="Measure native 14-tissue agreement against an explicitly described external reference",
    )
    for key in ["case", "reference", "annotation", "output"]:
        re.add_argument("--" + key, type=Path, required=True)
    re.add_argument(
        "--domain",
        type=Path,
        help="Explicit valid-domain mask required for partial annotation",
    )
    rv = sub.add_parser(
        "reference-verify",
        help="Replay saved reference metrics and exact native diagnostic maps",
    )
    rv.add_argument("case", type=Path)
    lv = sub.add_parser(
        "anatomy-ledger-verify",
        help="Check that human review notes belong to this exact segmentation and spatial queue",
    )
    lv.add_argument("--case", type=Path, required=True)
    lv.add_argument("--ledger", type=Path, required=True)
    rg = sub.add_parser(
        "regions",
        help="Add 95 anatomical regions, bilateral volumes and native FLAIR lesion locations",
    )
    for key in ["case", "output"]:
        rg.add_argument("--" + key, type=Path, required=True)
    rg.add_argument(
        "--python",
        type=Path,
        default=Path(sys.executable),
        help="Pinned separate region inference environment",
    )
    rg.add_argument("--cache", type=Path)
    rg.add_argument("--threads", type=int, default=4)
    rg.add_argument("--ventricle-distance-mm", type=float, default=10.0)
    rg.add_argument("--support-margin-mm", type=float, default=3.0)
    rg.add_argument("--resume", action="store_true")
    rg.add_argument(
        "--reuse-inference-from",
        type=Path,
        help="Verified prior region output with matching T1, models and runtime; avoids repeating inference",
    )
    rm = sub.add_parser(
        "region-models", help="Fetch and verify pinned FastSurfer source and weights"
    )
    rm.add_argument("action", choices=["fetch", "doctor"])
    rm.add_argument("--cache", type=Path)
    rm.add_argument("--python", type=Path, default=Path(sys.executable))
    pm = sub.add_parser(
        "pipeline-models",
        help="Download and verify separate ForkNet+, LST and HD-BET weights",
    )
    pm.add_argument("action", choices=["fetch", "doctor"])
    pm.add_argument("--cache", type=Path, default=default_cache() / "pipeline")
    pm.add_argument("--backend", choices=["forknet", "lst", "all"], default="all")
    ex = sub.add_parser(
        "export",
        help="Export native results and a portable Slicer review without working model cubes",
    )
    ex.add_argument("--case", type=Path, required=True)
    ex.add_argument("--output", type=Path, required=True)
    ft = sub.add_parser(
        "fem-tools", help="Fetch or verify pinned Linux/WSL CGAL and GetDP binaries"
    )
    ft.add_argument("action", choices=["fetch", "doctor"])
    ft.add_argument("--cache", type=Path)
    fp = sub.add_parser(
        "fem-preflight",
        help="Inspect source tissue definitions and explicit modelling assumptions",
    )
    fp.add_argument("--case", type=Path, required=True)
    fp.add_argument("--materials", type=Path)
    fb = sub.add_parser(
        "fem-benchmark", help="Run the exact 15-material layered-conductor benchmark"
    )
    fb.add_argument("--output", type=Path, required=True)
    fb.add_argument("--cache", type=Path)
    sim = sub.add_parser(
        "simulate",
        help="Opt-in research multiregion FEM; original MRI and masks remain unchanged",
    )
    for key in ["case", "output"]:
        sim.add_argument("--" + key, type=Path, required=True)
    sim.add_argument("--materials", type=Path)
    sim.add_argument("--cache", type=Path)
    placement = sim.add_mutually_exclusive_group(required=True)
    placement.add_argument(
        "--montage",
        type=Path,
        help="JSON with explicit RAS/mm centres, normals, dimensions and mA currents",
    )
    placement.add_argument(
        "--lateral-demo",
        action="store_true",
        help="Geometric engineering example, not fitted F3/F4 or a treatment montage",
    )
    sim.add_argument(
        "--exploratory",
        action="store_true",
        help="Acknowledge recorded conductivity proxies and unclassified-head assumptions",
    )
    sim.add_argument("--facet-mm", type=float, default=4.0)
    sim.add_argument("--cell-mm", type=float, default=6.0)
    sim.add_argument("--distance-mm", type=float, default=0.6)
    sim.add_argument("--resume", action="store_true")
    sim.add_argument(
        "--linear-solver", choices=["direct", "cg-gamg"], default="cg-gamg"
    )
    sim.add_argument("--max-nodes", type=int, default=350000)
    sim.add_argument("--max-tets", type=int, default=2000000)
    fe = sub.add_parser(
        "fem-export",
        help="Export a compact checksummed FEM review without duplicate solver intermediates",
    )
    fe.add_argument("--case", type=Path, required=True)
    fe.add_argument("--output", type=Path, required=True)
    fe.add_argument(
        "--native-only",
        action="store_true",
        help="Omit master tetrahedral fields; native overlays and reports remain",
    )
    fi = sub.add_parser(
        "fem-import",
        help="Freeze original same-grid MRI, tissue and Uniform NIfTI files as verified FEM inputs",
    )
    for key in ["t1", "tissues", "uniform", "output"]:
        fi.add_argument("--" + key, type=Path, required=True)
    fi.add_argument("--materials", type=Path)
    fi.add_argument("--case-name", default="Imported_head")
    from .research_cli import configure

    configure(sub)
    a = p.parse_args(argv)
    try:
        if (
            a.command in ["verify", "export", "scene"]
            and (a.case / "regional/regions.json").is_file()
        ):
            from .pipeline import verify_pipeline
            from .regional import verify_regions
            from .core import sha256

            verify_pipeline(a.case)
            linked = verify_regions(a.case / "regional")
            if linked["settings"]["source_manifest_sha256"] != sha256(
                a.case / "pipeline.json"
            ):
                raise ValueError(
                    "Regional analysis refers to a different source pipeline"
                )
            a.case = a.case / "regional"
        if a.command == "grace-research":
            from .grace_research import run as grace_run

            r = grace_run(
                a.mri,
                a.weights,
                a.output,
                case_name=a.case_name,
                threads=a.threads,
                progress=lambda x: print(json.dumps(x), file=sys.stderr, flush=True),
            )
        elif a.command == "research":
            from .research_cli import execute

            r = execute(a)
        elif a.command == "desktop-import":
            from .desktop_experience import import_result_zip

            r = import_result_zip(a.archive, a.cache)
        elif a.command == "desktop-inspect":
            from .desktop_api import inspect

            r = inspect(a.case, a.output, require_refined=a.require_refined)
        elif a.command == "desktop-check":
            from .desktop_api import check_runtime

            r = check_runtime(
                a.cache,
                regions_python=a.regions_python,
                regions_cache=a.regions_cache,
                flair=a.flair,
                output_directory=a.output_directory,
            )
        elif a.command == "desktop-job-status":
            from .desktop_api import job_status

            r = job_status(a.control, a.token)
        elif a.command == "anatomy-refine":
            from .anatomy_workflow import run as refine

            m = refine(
                a.case,
                a.output,
                weights=a.weights,
                prepared=a.prepared,
                scores=a.scores,
                all_label_evidence=a.all_label_evidence,
                threads=a.threads,
                device=a.device,
                make_html=not a.no_html,
                progress=lambda x: print(json.dumps(x), file=sys.stderr, flush=True),
            )
            r = {
                k: m[k]
                for k in [
                    "status",
                    "case_name",
                    "changed_voxels",
                    "named_relabelled_voxels",
                    "quarantined_voxels",
                    "unsupported_WM_withheld_voxels",
                    "abstained_voxels",
                    "all_voxels_inspected",
                    "orthogonal_slices_inspected",
                ]
            }
            r["output"] = str(a.output)
        elif a.command == "anatomy-verify":
            from .anatomy_workflow import verify as verify_anatomy

            m = verify_anatomy(a.case)
            r = dict(
                status="verified",
                anatomical_review=m["status"],
                changed_voxels=m["changed_voxels"],
            )
        elif a.command == "reference-schema":
            from .reference_native import schema_identity, FORMAT

            rows, digest = schema_identity()
            r = dict(
                format=FORMAT,
                labels=rows,
                schema_sha256=digest,
                unverified_channel_13_excluded=True,
            )
        elif a.command == "reference-evaluate":
            from .reference_native import evaluate

            m = evaluate(a.case, a.reference, a.annotation, a.output, domain=a.domain)
            r = {
                k: m[k]
                for k in [
                    "status",
                    "case_name",
                    "scoring_domain",
                    "scored_voxels",
                    "tissue_micro_dice",
                    "named_prediction_coverage_of_reference_tissue",
                    "clinical_accuracy_established",
                ]
            }
            r["output"] = str(a.output)
        elif a.command == "reference-verify":
            from .reference_native import verify as verify_reference

            m = verify_reference(a.case)
            r = dict(
                status="verified",
                scored_voxels=m["scored_voxels"],
                clinical_accuracy_established=False,
            )
        elif a.command == "anatomy-ledger-verify":
            from .anatomy_workflow import verify as verify_anatomy
            from .spatial_review import validate_ledger

            verify_anatomy(a.case)
            info = json.loads((a.case / "review_support.json").read_text())
            queue = json.loads((a.case / "spatial_review_queue.json").read_text())
            r = validate_ledger(
                json.loads(a.ledger.read_text()),
                info["spatial_queue_sha256"],
                info["tissue_sha256"],
                [row["region_id"] for row in queue["items"]],
            )
        elif a.command == "fem-tools":
            from .fem_backend import fetch, doctor

            r = fetch(a.cache) if a.action == "fetch" else doctor(a.cache)
        elif a.command == "fem-preflight":
            from .fem_workflow import preflight

            r = preflight(a.case, a.materials)
        elif a.command == "fem-benchmark":
            from .fem_backend import doctor, default_cache as fem_default_cache
            from .fem_benchmark import run as benchmark

            tools = doctor(a.cache or fem_default_cache())
            if a.output.exists():
                raise FileExistsError("Choose a new benchmark folder")
            r = benchmark(tools["binaries"]["getdp"]["path"], a.output)
        elif a.command == "fem-import":
            from .fem_import import run as fem_import

            m = fem_import(
                a.t1,
                a.tissues,
                a.uniform,
                a.output,
                materials=a.materials,
                case_name=a.case_name,
            )
            r = dict(
                status=m["status"],
                case_name=m["case_name"],
                output=str(a.output),
                source_labels_changed=False,
                clinical_validation=False,
                preflight=m["preflight"],
            )
        elif a.command == "fem-export":
            from .fem_portable import export as fem_export

            r = fem_export(a.case, a.output, native_only=a.native_only)
        elif a.command == "simulate":
            from .fem_workflow import run as simulate

            m = simulate(
                a.case,
                a.output,
                materials=a.materials,
                montage=a.montage,
                lateral=a.lateral_demo,
                cache=a.cache,
                exploratory=a.exploratory,
                facet_mm=a.facet_mm,
                cell_mm=a.cell_mm,
                distance_mm=a.distance_mm,
                resume=a.resume,
                linear_solver=a.linear_solver,
                max_nodes=a.max_nodes,
                max_tets=a.max_tets,
                progress=lambda x: print(json.dumps(x), file=sys.stderr, flush=True),
            )
            r = dict(
                status=m["status"],
                case_name=m["case_name"],
                output=str(a.output),
                present_tissues=m["present_tissue_count"],
                numerical_checks_passed=m["numerical_checks_passed"],
                clinical_validation=False,
                exploratory=m["exploratory"],
                review_flags=m["flags"],
            )
        elif a.command == "pipeline":
            from .pipeline_workflow import execute

            r = execute(a)
        elif a.command == "regions":
            from .regional import run as add_regions

            m = add_regions(
                a.case,
                a.output,
                python=a.python,
                cache=a.cache,
                threads=a.threads,
                ventricle_distance_mm=a.ventricle_distance_mm,
                support_margin_mm=a.support_margin_mm,
                resume=a.resume,
                progress=lambda x: print(json.dumps(x), file=sys.stderr, flush=True),
                reuse_inference_from=a.reuse_inference_from,
            )
            r = dict(
                status=m["status"],
                case_name=m["case_name"],
                region_label_count=m["region_label_count"],
                output=str(a.output),
                review=str(a.output / "review"),
                review_flags=m["quality"]["flags"],
                anatomical_accuracy_established=False,
            )
        elif a.command == "region-models":
            from .regions_backend import (
                fetch,
                doctor,
                default_cache as region_default_cache,
            )

            cache = a.cache or region_default_cache()
            r = (
                fetch(
                    cache, lambda x: print(json.dumps(x), file=sys.stderr, flush=True)
                )
                if a.action == "fetch"
                else doctor(a.python, cache)
            )
        elif a.command == "export":
            if (a.case / "regions.json").is_file():
                from .regional import verify_regions
                import shutil

                verify_regions(a.case)
                if a.output.exists():
                    raise FileExistsError("Choose a new export directory")
                if a.output.resolve().is_relative_to((a.case / "review").resolve()):
                    raise ValueError(
                        "Choose an export folder outside the source review"
                    )
                shutil.copytree(a.case / "review", a.output)
                from .scene_pipeline import verify_review

                verify_review(a.output)
                r = dict(status="complete", review=str(a.output))
                emit(r)
                return 0
            from .export import export_review

            out = export_review(a.case, a.output)
            r = dict(status="complete", review=str(out))
        elif a.command == "pipeline-models":
            from .pipeline_models import fetch, doctor

            r = (
                fetch(
                    a.cache,
                    a.backend,
                    lambda x: print(json.dumps(x), file=sys.stderr, flush=True),
                )
                if a.action == "fetch"
                else doctor(
                    a.cache / "forknet" if a.backend in ["all", "forknet"] else None,
                    a.cache / "lst" if a.backend in ["all", "lst"] else None,
                    a.cache / "hd-bet" if a.backend in ["all", "lst"] else None,
                )
            )
            if a.action == "doctor" and r["status"] != "ready":
                emit(r)
                return 1
        elif a.command == "model":
            r = (
                MODEL
                if a.action == "info"
                else dict(
                    status="ready",
                    weights=str(fetch_weights(a.cache)),
                    license=MODEL["weight_license"],
                )
            )
        elif a.command == "doctor":
            missing = [
                n
                for n in ["torch", "monai", "einops"]
                if importlib.util.find_spec(n) is None
            ]
            r = dict(
                status="dependencies_missing" if missing else "ready",
                missing=missing,
                model=MODEL,
            )
            if not missing:
                from .inference import runtime_info

                r["runtime"] = runtime_info()
            if a.weights:
                r["verified_weights"] = str(verify_weights(a.weights))
            emit(r)
            return 1 if missing else 0
        elif a.command == "scene":
            from .scene import build_scene

            if (a.case / "regions.json").exists() or (
                (a.case / "review.json").exists()
                and json.loads((a.case / "review.json").read_text()).get("regions")
            ):
                from .regional import build_scene as build_region_scene

                emit(build_region_scene(a.case, a.slicer))
                return 0
            if (a.case / "pipeline.json").exists() or (a.case / "review.json").exists():
                from .scene_pipeline import build_scene as build_pipeline_scene

                result = build_pipeline_scene(a.case, a.slicer)
                emit(result)
                return 0
            elif (a.case / "evaluation.json").exists():
                from .evaluation import build_evaluation_scene

                m = build_evaluation_scene(a.case, a.slicer)
                scene = m.get("Slicer_review", {}).get("scene")
            else:
                m = build_scene(a.case, a.slicer)
                scene = m.get("Slicer_scene")
            r = dict(status="verified", case_name=m["case_name"], scene=scene)
        elif a.command == "evaluate":
            from .evaluation import evaluate_case

            m = evaluate_case(
                a.mri,
                a.prediction,
                a.reference,
                a.output,
                profile_path=a.profile,
                protocol_path=a.protocol,
                case_name=a.case_name,
                make_preview=not a.no_preview,
            )
            r = dict(
                status=m["status"],
                case_name=m["case_name"],
                comparison_type=m["comparison_type"],
                correspondences=m["crosswalk_status_counts"],
                complete_eleven_class_accuracy_available=False,
                output=str(a.output),
            )
        elif a.command == "verify":
            from .predict import verify_prediction
            from .core import verify_case
            from .evaluation import verify_evaluation

            if (a.case / "fem_input.json").exists():
                from .fem_import import verify as verify_fem_input

                m = verify_fem_input(a.case)
            elif (a.case / "fem_review.json").exists():
                from .fem_portable import verify as verify_fem_review

                m = verify_fem_review(a.case)
            elif (a.case / "simulation.json").exists():
                from .fem_workflow import verify as verify_simulation

                m = verify_simulation(a.case)
            elif (a.case / "regions.json").exists():
                from .regional import verify_regions

                m = verify_regions(a.case)
            elif (a.case / "review.json").exists():
                from .scene_pipeline import verify_review

                m = verify_review(a.case)
            elif (a.case / "pipeline.json").exists():
                from .pipeline import verify_pipeline

                m = verify_pipeline(a.case)
            else:
                m = (
                    verify_evaluation(a.case)
                    if (a.case / "evaluation.json").exists()
                    else (
                        verify_prediction(a.case)
                        if (a.case / "prediction.json").exists()
                        else verify_case(a.case)
                    )
                )
            r = dict(
                status="verified",
                case_name=m["case_name"],
                software_version=m["software_version"],
            )
        else:
            from .predict import predict_case

            m = predict_case(
                a.mri,
                a.weights,
                a.output,
                case_name=a.case_name,
                device=a.device,
                threads=a.threads,
                overlap=a.overlap,
                normalization=a.normalization,
                uncertain_threshold=a.uncertain_threshold,
                resume=a.resume,
                make_preview=not a.no_preview,
                progress=lambda x: print(json.dumps(x), file=sys.stderr, flush=True),
            )
            r = dict(
                status=m["status"],
                case_name=m["case_name"],
                predicted_tissues=11,
                elapsed_seconds=m["elapsed_seconds"],
                reference_accuracy_measured=False,
                review_case=str(a.output / "review_case"),
            )
    except (
        ValueError,
        OSError,
        RuntimeError,
        ImportError,
        subprocess.TimeoutExpired,
    ) as error:
        p.exit(2, "Uniform Tissue Workbench: " + str(error) + "\n")
    emit(r)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
