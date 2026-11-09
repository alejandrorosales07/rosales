"""Unchanged default workflow, with scoped exact reuse and diagnostic timings."""

import json, sys
from .spatial_cache import scoped_geometry
from .performance import RunTimings


@scoped_geometry
def execute(a):
    with RunTimings(a.output, threads=a.threads, device=a.device) as timings:
        from .pipeline import run

        if a.refine_anatomy and not a.regions_python:
            raise ValueError("--refine-anatomy requires --regions-python")
        if a.regions_python:
            if not 1 <= a.threads <= 16:
                raise ValueError(
                    "Use 1 to 16 threads when anatomical regions are enabled"
                )
            from .regions_backend import (
                doctor as region_doctor,
                default_cache as region_default_cache,
            )

            region_doctor(a.regions_python, a.regions_cache or region_default_cache())
        m = run(
            a.t1,
            a.t2,
            a.forknet_weights,
            a.output,
            flair=a.flair,
            lst_models=a.lst_models,
            hdbet=a.hdbet_models,
            case_name=a.case_name,
            threads=a.threads,
            device=a.device,
            tissue_threshold=a.tissue_threshold,
            lesion_threshold=a.lesion_threshold,
            include_unverified_lens=a.include_unverified_lens,
            resume=a.resume,
            progress=lambda x: print(json.dumps(x), file=sys.stderr, flush=True),
        )
        timings.armed = True
        timings.write()
        from .scene_pipeline import prepare_review

        prepare_review(a.output)
        regional_result = None
        if a.regions_python:
            from .regional import run as add_regions

            regional_result = add_regions(
                a.output,
                a.output / "regional",
                python=a.regions_python,
                cache=a.regions_cache,
                threads=a.threads,
                resume=a.resume,
                progress=lambda x: print(json.dumps(x), file=sys.stderr, flush=True),
            )
        quality = json.loads((a.output / m["artifacts"]["quality"]).read_text())
        r = dict(
            status=m["status"],
            case_name=m["case_name"],
            named_tissue_channels=m["named_tissue_channels"],
            FLAIR_available=m["FLAIR_available"],
            output=str(a.output),
            quality_status=quality["heuristic_status"],
            review_flags=[f["code"] for f in quality["flags"]],
            anatomical_review="pending",
        )
        if regional_result:
            r.update(
                region_label_count=regional_result["region_label_count"],
                regional_review=str(a.output / "regional/review"),
                region_review_flags=[
                    f["code"] for f in regional_result["quality"]["flags"]
                ],
            )
            if a.refine_anatomy:
                from .anatomy_workflow import run as refine, verify as verify_anatomy

                if (a.output / "anatomy_review/anatomy.json").is_file():
                    from .core import sha256

                    child = verify_anatomy(a.output / "anatomy_review")
                    if child["source_manifest_sha256"] != sha256(
                        a.output / "regional/review/review.json"
                    ):
                        raise ValueError(
                            "Existing refinement belongs to a different regional source"
                        )
                else:
                    child = refine(
                        a.output / "regional/review",
                        a.output / "anatomy_review",
                        weights=a.forknet_weights,
                        threads=a.threads,
                        device=a.device,
                        progress=lambda x: print(
                            json.dumps(x), file=sys.stderr, flush=True
                        ),
                    )
                r.update(
                    anatomy_review=str(a.output / "anatomy_review"),
                    anatomy_changed_voxels=child["changed_voxels"],
                )
        return r
