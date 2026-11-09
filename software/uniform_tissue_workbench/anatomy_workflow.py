"""Verified child-case export for reversible anatomical consistency refinement."""

from pathlib import Path
from dataclasses import asdict
import csv, json, shutil, sys
import numpy as np
import nibabel as nib
from scipy import ndimage as ndi
from . import __version__
from .core import validate_image, sha256, json_write, save_native_labels, forms_equal
from .anatomy import candidates, propose, Policy, NAMED_IDS, FLAG_DEFINITIONS
from .spatial_cache import scoped_geometry

from .performance import timed_phase

from .performance import timed_phase

from .performance import timed_phase


def source_case(directory):
    from .scene_pipeline import verify_review

    root = Path(directory).resolve()
    paths = {}
    frozen = (root / "anatomy.json").is_file()
    if frozen:
        parent = verify(root)
        report = json.loads((root / "evidence/original_review.json").read_text())
    else:
        report = verify_review(root)
    required = ["T1", "T2", "Uniform", "tissues", "regions", "region_support"]
    optional = [
        "T2_on_T1",
        "disagreement",
        "confidence",
        "FLAIR",
        "FLAIR_on_T1",
        "WMH_on_T1",
        "WMH_native_FLAIR",
    ]
    for key in required + optional:
        if frozen:
            if key not in parent["source_sha256"]:
                if key in required:
                    raise ValueError("Missing original source: " + key)
                continue
            paths[key] = root / "source" / (key + ".nii.gz")
            continue
        if key not in report["volumes"]:
            if key in required:
                raise ValueError("Missing native source: " + key)
            continue
        options = [root / "volumes" / (key + ext) for ext in [".nii", ".nii.gz"]]
        options = [
            p
            for p in options
            if p.is_file() and p.relative_to(root).as_posix() in report["sha256"]
        ]
        if len(options) != 1:
            raise ValueError("One checksummed native NIfTI required: " + key)
        paths[key] = options[0]
    base = nib.load(paths["T1"])
    validate_image(base)
    label_keys = {
        "Uniform",
        "tissues",
        "regions",
        "region_support",
        "disagreement",
        "WMH_on_T1",
        "WMH_native_FLAIR",
    }
    for key, path in paths.items():
        values = validate_image(nib.load(path), label=key in label_keys)
        if (
            key in {"disagreement", "WMH_on_T1", "WMH_native_FLAIR"}
            and not np.isin(values, [0, 1]).all()
        ):
            raise ValueError("Binary diagnostic/lesion mask required: " + key)
        if key == "confidence" and np.any((values < 0) | (values > 1)):
            raise ValueError("Sigmoid confidence outside [0,1]")
    for k in [
        "Uniform",
        "tissues",
        "regions",
        "region_support",
        "disagreement",
        "confidence",
        "WMH_on_T1",
        "T2_on_T1",
        "FLAIR_on_T1",
    ]:
        if k not in paths:
            continue
        im = nib.load(paths[k])
        validate_image(im, label=k not in ["T2_on_T1", "FLAIR_on_T1", "confidence"])
        if im.shape != base.shape or not np.array_equal(im.affine, base.affine):
            raise ValueError("Exact native T1 grid required: " + k)
    if "WMH_native_FLAIR" in paths:
        if "FLAIR" not in paths:
            raise ValueError("Native lesion mask requires its original FLAIR")
        f = nib.load(paths["FLAIR"])
        w = nib.load(paths["WMH_native_FLAIR"])
        if f.shape != w.shape or not np.array_equal(f.affine, w.affine):
            raise ValueError("Native FLAIR lesion grid mismatch")
    schema = json.loads((Path(__file__).with_name("forknet15_labels.json")).read_text())
    schema["labels"] = [r for r in schema["labels"] if r["id"] in NAMED_IDS]
    schema["groups"] = {
        k: [v for v in ids if v in NAMED_IDS] for k, ids in schema["groups"].items()
    }
    definitions = {r["id"]: r["name"] for r in report["schema"]["labels"]}
    if any(definitions.get(r["id"]) != r["name"] for r in schema["labels"]):
        raise ValueError("Source tissue schema is not the declared ForkNet schema")
    return root, report, paths, base, schema


def verify_prepared(directory, paths):
    root = Path(directory)
    j = json.loads((root / "inputs.json").read_text())
    if any(
        j["source_sha256"].get(k) != sha256(paths[k]) for k in ["T1", "T2", "Uniform"]
    ):
        raise ValueError("Prepared model inputs belong to different source images")
    if any(
        j["model_sha256"].get(k) != sha256(root / (k + ".nii.gz"))
        for k in ["T1_model", "T2_model"]
    ):
        raise ValueError("Prepared model cube changed")
    if j["preprocessing_sha256"] != sha256(root / "preprocessing.json"):
        raise ValueError("Preparation record changed")
    return j


def slice_inventory(old, new, flags, changed, affine, path):
    fields = [
        "axis",
        "slice",
        "plane_origin_RAS_S_mm",
        "changed_voxels",
        "flagged_voxels",
    ]
    fields += [
        f"{side}_label_{int(k)}" for side in ["old", "new"] for k in [0, *NAMED_IDS]
    ]
    with Path(path).open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for axis in range(3):
            for index in range(old.shape[axis]):
                selection = [slice(None)] * 3
                selection[axis] = index
                selection = tuple(selection)
                a = old[selection]
                b = new[selection]
                ijk = np.zeros(3)
                ijk[axis] = index
                row = dict(
                    axis=axis,
                    slice=index,
                    plane_origin_RAS_S_mm=float((affine @ np.r_[ijk, 1])[2]),
                    changed_voxels=int(np.count_nonzero(changed[selection])),
                    flagged_voxels=int(np.count_nonzero(flags[selection])),
                )
                for side, values in [("old", a), ("new", b)]:
                    counts = np.bincount(
                        values.ravel().astype(np.intp, copy=False), minlength=16
                    )
                    row.update(
                        {
                            f"{side}_label_{int(k)}": int(counts[k])
                            for k in [0, *NAMED_IDS]
                        }
                    )
                writer.writerow(row)


def class_inventory(old, new, flags, image, schema):
    ml = abs(float(np.linalg.det(image.affine[:3, :3]))) / 1000
    rows = []
    for definition in schema["labels"]:
        k = definition["id"]
        a = old == k
        b = new == k
        # Components are diagnostic only, including legitimate small structures.
        component, n = ndi.label(b)
        size = np.bincount(component.ravel())[1:]
        rows.append(
            dict(
                id=k,
                name=definition["name"],
                original_voxels=int(a.sum()),
                revised_voxels=int(b.sum()),
                original_volume_ml=float(a.sum() * ml),
                revised_volume_ml=float(b.sum() * ml),
                added_voxels=int((b & ~a).sum()),
                removed_voxels=int((a & ~b).sum()),
                components_6_connected=n,
                components_smaller_than_10_voxels=int((size < 10).sum()),
                remaining_brain_far_outside_support=int((b & ((flags & 1) > 0)).sum()),
                diagnostic_component_size_counts_do_not_trigger_cleanup=True,
            )
        )
    return rows


@scoped_geometry
@timed_phase("verifying_refinement_and_reports")
def verify(directory, *, _skip_review_support=False):
    root = Path(directory).resolve()
    report = json.loads((root / "anatomy.json").read_text())
    if report.get("status") != "review_required":
        raise ValueError("Incomplete anatomical refinement export")
    from .review_integrity import manifest_contract

    manifest_contract(root, report, skip_review_support=_skip_review_support)
    for relative, digest in report["sha256"].items():
        if _skip_review_support and relative in {
            "review.html",
            "spatial_review_queue.json",
            "spatial_review_queue.csv",
            "review_region_ids.npz",
            "WMH_final_tissue_review.json",
            "review_support.json",
        }:
            continue
        p = root / relative
        if (
            not p.resolve().is_relative_to(root)
            or not p.is_file()
            or sha256(p) != digest
        ):
            raise ValueError("Changed anatomical review artifact: " + relative)
    for key, digest in report["source_sha256"].items():
        source = root / "source" / (key + ".nii.gz")
        if (
            not source.resolve().is_relative_to(root / "source")
            or not source.is_file()
            or sha256(source) != digest
        ):
            raise ValueError("Original source bytes not preserved: " + key)
    base = nib.load(root / "source/T1.nii.gz")
    old = nib.load(root / "source/tissues.nii.gz")
    new = nib.load(root / "tissues_revised.nii.gz")
    for im in [old, new]:
        validate_image(im, label=True)
        if (
            im.shape != base.shape
            or not np.array_equal(im.affine, base.affine)
            or not forms_equal(im, base)
        ):
            raise ValueError("Native tissue geometry changed")
    staged = bool(report.get("all_label_stage"))
    if staged:
        new = nib.load(root / "evidence/base_tissues.nii.gz")
    a = np.asarray(old.dataobj)
    b = np.asarray(new.dataobj)
    change = np.asarray(
        nib.load(
            root / ("evidence/base_changes.nii.gz" if staged else "changes.nii.gz")
        ).dataobj
    )
    with np.load(root / "evidence/voxel_decisions.npz", allow_pickle=False) as d:
        selected = d["flat_indices"][
            d["changed"] if "changed" in d.files else d["accepted"]
        ]
        if not np.array_equal(selected, np.flatnonzero(a != b)) or not np.array_equal(
            selected, np.flatnonzero(change)
        ):
            raise ValueError("Voxel change audit mismatch")
        if not np.array_equal(a.ravel()[d["flat_indices"]], d["old_labels"]):
            raise ValueError("Source labels mismatch")
        decision_changed = d["changed"] if "changed" in d.files else d["accepted"]
        if not np.array_equal(
            b.ravel()[selected], d["proposed_labels"][decision_changed]
        ):
            raise ValueError("Revised labels mismatch")
    lesion = root / "source/WMH_on_T1.nii.gz"
    if lesion.is_file() and np.any(
        (a != b) & (np.asarray(nib.load(lesion).dataobj) > 0)
    ):
        raise ValueError("Protected lesion tissue changed")
    # Replay every decision from the frozen neural alternatives, rather than
    # treating a matching change log as proof that the policy was followed.
    from .forknet_scores import load_scores
    import tempfile

    load = lambda name: np.asarray(
        nib.load(root / "source" / (name + ".nii.gz")).dataobj
    )
    disagreement = (
        load("disagreement")
        if (root / "source/disagreement.nii.gz").is_file()
        else None
    )
    lesion_values = load("WMH_on_T1") if lesion.is_file() else None
    # Missing field identifies the explicitly preserved 0.18 abstention policy.
    parameters = dict(report["policy"])
    parameters.setdefault("quarantine_incompatible", False)
    parameters.setdefault("quarantine_unsupported_wm", False)
    parameters.setdefault("require_global_winner", False)
    policy = Policy(**parameters)
    context = candidates(
        a,
        load("Uniform"),
        load("regions"),
        load("region_support"),
        base.affine,
        disagreement=disagreement,
        lesion=lesion_values,
        policy=policy,
    )
    with tempfile.TemporaryDirectory(prefix="anatomy-replay-") as folder:
        candidate_path = Path(folder) / "candidates.nii.gz"
        save_native_labels(context["reason"], base, candidate_path)
        idx, scores = load_scores(
            root / "evidence", root / "source/T1.nii.gz", candidate_path
        )
    replay, replay_changes, replay_audit, replay_decisions = propose(
        a, context, idx, scores, policy=policy
    )
    if not np.array_equal(replay, b) or not np.array_equal(replay_changes, change):
        raise ValueError("Saved tissue labels fail frozen-score policy replay")
    for key in [
        "changed_voxels",
        "abstained_voxels",
        "named_relabelled_voxels",
        "quarantined_voxels",
        "uncertain_voxels",
        "unsupported_WM_withheld_voxels",
        "base_incompatible_withheld_voxels",
    ]:
        record = report["base_stage"] if staged else report
        if key in record and record[key] != replay_audit[key]:
            raise ValueError("Reported decision count fails policy replay: " + key)
    with np.load(root / "evidence/voxel_decisions.npz", allow_pickle=False) as saved:
        for key in saved.files:
            if key in replay_decisions and not np.array_equal(
                saved[key], replay_decisions[key]
            ):
                raise ValueError("Saved voxel decisions fail policy replay: " + key)
    qpath = root / (
        "evidence/base_unclassified.nii.gz" if staged else "unclassified_head.nii.gz"
    )
    if "quarantined_voxels" in report and not qpath.is_file():
        raise ValueError("Missing unclassified-head overlay")
    if qpath.is_file():
        qimage = nib.load(qpath)
        q = validate_image(qimage, label=True)
        if (
            qimage.shape != base.shape
            or not np.array_equal(qimage.affine, base.affine)
            or not forms_equal(qimage, base)
            or not np.isin(q, [0, 1]).all()
        ):
            raise ValueError("Invalid unclassified-head overlay geometry or labels")
        if not np.array_equal(q > 0, replay_changes >= 4):
            raise ValueError("Unclassified-head overlay differs from replay")
        if np.any((q > 0) & ((b != 0) | (load("Uniform") == 0))):
            raise ValueError(
                "Unclassified head must remain within original foreground with tissue code zero"
            )
    if staged:
        from .all_label_workflow import verify_extension

        verify_extension(
            root,
            report,
            replay,
            replay_changes,
            skip_review_support=_skip_review_support,
            base_audit=replay_audit,
        )
    return report


@timed_phase("base_refinement_export")
def _run_base(
    case,
    output,
    *,
    weights=None,
    prepared=None,
    scores=None,
    threads=4,
    device="cpu",
    progress=None,
    make_html=True,
):
    from .forknet_scores import collect, load_scores
    from .viewer_format import write_segmentation, write_native_nrrd
    from .region_metrics import tissue_region_quality

    root, source, paths, base, schema = source_case(case)
    out = Path(output).resolve()
    frozen = (root / "anatomy.json").is_file()
    if frozen and any(v is not None for v in [weights, prepared, scores]):
        raise ValueError(
            "A completed anatomical review reuses its verified frozen evidence; use its original portable input for fresh inference"
        )
    source_manifest = root / ("anatomy.json" if frozen else "review.json")
    if any(not p.name.endswith(".nii.gz") for p in paths.values()):
        raise ValueError(
            "Use the standard .nii.gz portable export for this refinement release"
        )
    if out.exists():
        raise FileExistsError("Choose a new refinement directory")
    if out.is_relative_to(root):
        raise ValueError("Choose a child export outside the frozen source case")
    if not 1 <= threads <= 64 or device not in ["cpu", "cuda"]:
        raise ValueError("Invalid inference settings")
    if not frozen and (prepared is None or scores is None) and weights is None:
        raise ValueError(
            "ForkNet weights required unless both verified prepared inputs and scores are supplied"
        )
    if prepared is not None:
        verify_prepared(prepared, paths)
    if weights is not None:
        from .forknet import verify_weights

        verify_weights(weights)
    original_hashes = {k: sha256(p) for k, p in paths.items()}
    policy = Policy()
    load = lambda k: np.asarray(nib.load(paths[k]).dataobj)
    t = load("tissues")
    u = load("Uniform")
    r = load("regions")
    support = load("region_support")
    dis = load("disagreement") if "disagreement" in paths else None
    lesion = load("WMH_on_T1") if "WMH_on_T1" in paths else None
    c = candidates(
        t, u, r, support, base.affine, disagreement=dis, lesion=lesion, policy=policy
    )
    out.mkdir(parents=True)
    work = out / "work"
    work.mkdir()
    save_native_labels(c["reason"], base, work / "candidates.nii.gz")
    if frozen:
        prepared = root / "evidence"
        scores = root / "evidence"
        identity = json.loads((prepared / "inputs.json").read_text())
        if any(
            identity["source_sha256"].get(k) != sha256(paths[k])
            for k in ["T1", "T2", "Uniform"]
        ):
            raise ValueError(
                "Frozen inference evidence belongs to different source images"
            )
    elif prepared is None:
        if weights is None:
            raise ValueError(
                "ForkNet weights required to prepare alternative-score inference"
            )
        from .processing import prepare

        prepared = work / "prepared"
        prepare(
            paths["T1"],
            paths["T2"],
            paths["Uniform"],
            prepared,
            threads=threads,
            progress=progress,
        )
    if not frozen:
        verify_prepared(prepared, paths)
    if scores is None:
        if weights is None:
            raise ValueError("ForkNet weights or a verified score cache required")
        scores = work / "scores"
        collect(
            prepared,
            weights,
            paths["T1"],
            work / "candidates.nii.gz",
            scores,
            threads=threads,
            device=device,
            progress=progress,
        )
    scores = Path(scores)
    score_report = json.loads((scores / "scores.json").read_text())
    if score_report["preparation_sha256"] != sha256(
        Path(prepared) / "preprocessing.json"
    ):
        raise ValueError("Scores used different preprocessing")
    idx, predictions = load_scores(scores, paths["T1"], work / "candidates.nii.gz")
    revised, changed, audit, decisions = propose(t, c, idx, predictions, policy=policy)
    after = candidates(
        revised,
        u,
        r,
        support,
        base.affine,
        disagreement=dis,
        lesion=lesion,
        policy=policy,
    )
    before_quality, _ = tissue_region_quality(t, r, support, u, base)
    after_quality, _ = tissue_region_quality(revised, r, support, u, base)
    for key, p in paths.items():
        dest = out / "source" / (key + ".nii.gz")
        dest.parent.mkdir(exist_ok=True)
        shutil.copyfile(p, dest)
    save_native_labels(revised, base, out / "tissues_revised.nii.gz")
    save_native_labels(changed, base, out / "changes.nii.gz")
    decision_indices = decisions["flat_indices"]
    quarantine = np.zeros(t.shape, dtype=np.uint8)
    quarantine.ravel()[decision_indices[decisions["quarantined"]]] = 1
    save_native_labels(quarantine, base, out / "unclassified_head.nii.gz")
    save_native_labels(after["flags"], base, out / "review_flags.nii.gz")
    unresolved = np.zeros(t.shape, dtype=np.uint8)
    unresolved.ravel()[decision_indices[~decisions["accepted"]]] = decisions["reason"][
        ~decisions["accepted"]
    ]
    save_native_labels(unresolved, base, out / "unresolved_candidates.nii.gz")
    write_segmentation(revised, base.affine, out / "Tissues_Revised.seg.nrrd", schema)
    write_segmentation(t, base.affine, out / "Tissues_Original.seg.nrrd", schema)
    diagnostic_schema = {
        "labels": [
            dict(id=1, name="Extracranial_brain_label", rgba=[0.1, 0.95, 0.4, 1.0]),
            dict(id=2, name="Impossible_brain_core_label", rgba=[1.0, 0.65, 0.1, 1.0]),
            dict(
                id=3, name="Cerebral_cerebellar_compartment", rgba=[0.2, 0.65, 1.0, 1.0]
            ),
            dict(
                id=4,
                name="Withheld_incompatible_prediction_unclassified_head",
                rgba=[1.0, 0.4, 0.05, 1.0],
            ),
            dict(
                id=5,
                name="Withheld_unsupported_white_matter_prediction",
                rgba=[1.0, 0.4, 0.05, 1.0],
            ),
        ]
    }
    if changed.any():
        write_segmentation(
            changed, base.affine, out / "Tissue_changes.seg.nrrd", diagnostic_schema
        )
    unresolved_schema = {
        "labels": diagnostic_schema["labels"][:3]
        + [
            dict(
                id=4,
                name="Unsupported_separate_white_matter",
                rgba=[1.0, 0.4, 0.05, 1.0],
            )
        ]
    }
    if unresolved.any():
        write_segmentation(
            unresolved,
            base.affine,
            out / "Unresolved_candidates.seg.nrrd",
            unresolved_schema,
        )
    if quarantine.any():
        write_segmentation(
            quarantine,
            base.affine,
            out / "Unclassified_head.seg.nrrd",
            {
                "labels": [
                    dict(
                        id=1,
                        name="Unclassified_head_after_incompatible_prediction",
                        rgba=[1.0, 0.4, 0.05, 1.0],
                    )
                ]
            },
        )
    viewer_mri = "source/T1.nii.gz"
    if isinstance(base, nib.Nifti2Image):
        write_native_nrrd(load("T1"), base.affine, out / "T1_viewer.nrrd")
        viewer_mri = "T1_viewer.nrrd"
    evidence = out / "evidence"
    evidence.mkdir()
    np.savez_compressed(evidence / "voxel_decisions.npz", **decisions)
    shutil.copyfile(scores / "scores.npz", evidence / "scores.npz")
    shutil.copyfile(scores / "scores.json", evidence / "scores.json")
    for name in ["preprocessing.json", "inputs.json"]:
        shutil.copyfile(Path(prepared) / name, evidence / name)
    shutil.copyfile(
        root / ("evidence/original_review.json" if frozen else "review.json"),
        evidence / "original_review.json",
    )
    if frozen:
        shutil.copyfile(source_manifest, evidence / "parent_anatomy.json")
        shutil.copyfile(
            root / "tissues_revised.nii.gz", evidence / "previous_tissues.nii.gz"
        )
        shutil.copyfile(
            root / "Tissues_Revised.seg.nrrd", out / "Tissues_Previous.seg.nrrd"
        )
    if (root / "DATA_SOURCE.json").is_file():
        shutil.copyfile(root / "DATA_SOURCE.json", out / "DATA_SOURCE.json")
    for name, j in [
        ("schema.json", schema),
        ("audit.json", audit),
        ("quality_before.json", before_quality),
        ("quality_after.json", after_quality),
    ]:
        json_write(out / name, j)
    from .quality import assess

    for suffix, values in [("before", t), ("after", revised)]:
        disagreement = dis if dis is not None else np.zeros(t.shape, dtype=np.uint8)
        json_write(
            out / ("all_tissue_quality_" + suffix + ".json"),
            assess(values, u.astype(bool), disagreement, schema),
        )
    inventory = class_inventory(t, revised, after["flags"], base, schema)
    json_write(out / "class_inventory.json", inventory)
    from .quantify import tissue_volumes

    volume_rows, volume_summary = tissue_volumes(revised, u.astype(bool), base, schema)
    volume_summary.update(
        quarantined_prediction_voxels=int(quarantine.sum()),
        quarantined_prediction_volume_ml=float(
            quarantine.sum() * abs(np.linalg.det(base.affine[:3, :3])) / 1000
        ),
        quarantined_foreground_is_background=False,
        biological_tissue_class_added=False,
    )
    json_write(
        out / "tissue_volumes.json", dict(tissues=volume_rows, summary=volume_summary)
    )
    slice_inventory(
        t, revised, after["flags"], changed, base.affine, out / "all_slices.csv"
    )
    transitions = []
    transition_counts = np.histogram2d(
        t[changed > 0],
        revised[changed > 0],
        bins=[np.arange(17) - 0.5, np.arange(17) - 0.5],
    )[0]
    for old, new in zip(*np.nonzero(transition_counts)):
        n = int(transition_counts[old, new])
        transitions.append(dict(old_label=int(old), new_label=int(new), voxels=n))
    json_write(out / "transitions.json", transitions)
    from .anatomy_review import write_slicer_script, write_html, write_contact_sheets

    write_slicer_script(out)
    sheet_report = write_contact_sheets(
        out, load("T1"), revised, changed, unresolved, schema
    )
    json_write(out / "contact_sheet_coverage.json", sheet_report)
    if make_html:
        write_html(
            out,
            base,
            load("T1"),
            load("T2_on_T1") if "T2_on_T1" in paths else None,
            t,
            revised,
            after["flags"],
            changed,
            schema,
            source["case_name"],
            uniform=u,
        )
    (out / "README.md").write_text(
        f"""# {source["case_name"]} — anatomical review {__version__}

Open `source/T1.nii.gz` and `Tissues_Revised.seg.nrrd` in 3D Slicer. The 14 named channels retain their source IDs and native geometry. No smoothing is applied.

{audit["named_relabelled_voxels"]:,} voxels received supported named labels. {audit["quarantined_voxels"]:,} incompatible predictions were withheld as unclassified head foreground (tissue value 0). {audit["abstained_voxels"]:,} other candidates stayed unchanged. Unclassified does not mean outside the head: Uniform is preserved byte-for-byte. No replacement tissue was guessed, and no new biological class was invented.

`Unclassified_head.seg.nrrd` and `unclassified_head.nii.gz` identify the withheld predictions separately. `Unresolved_candidates.seg.nrrd` includes those voxels plus retained ambiguous candidates. `Tissue_changes.seg.nrrd` records named relabelling with values 1–3, base conflict withholding with value 4 and unsupported white-matter withholding with value 5. This is a review state, not a complete tissue assignment.

The added rule withholds {audit["unsupported_WM_withheld_voxels"]:,} voxels in 26-connected white-matter-family regions with no overlap at all with independent brain support. Any support overlap, lesion intersection, inferior-guard voxel or voxel outside Uniform preserves the whole component. No size cutoff or largest-component cleanup is used. A broad WM/support mismatch refuses this step. These additional decisions have no invented replacement tissue or neural score; their evidence basis is recorded separately.

Every native voxel and all {sum(t.shape):,} orthogonal slices were checked computationally. Original MRI, Uniform, raw tissues, regions and lesion masks are preserved in `source`. Named brain labels, boundaries, brainstem/possible spinal cord and lesions outside the declared conflict predicates are not globally clipped, rounded or smoothed. All tissue quality flags, including bone-class imbalance where present, are retained in `all_tissue_quality_after.json`.

The Slicer loader `Open_Anatomy_Review_in_Slicer.py`, offline `review.html`, contact sheets, native volume reports, exact decisions and frozen neural scores support review. Upgrades reuse verified frozen evidence without rerunning neural inference. `Tissues_Original.seg.nrrd` is the raw original; `Tissues_Previous.seg.nrrd`, when present, is the previous corrected review.

Expert tissue ground truth is unavailable. Independent regions and neural predictions can both be wrong. Withholding an incompatible label exposes uncertainty; it does not prove the true tissue or perfect segmentation. `review_required` remains explicit. Original native FLAIR and lesion masks are unchanged. Old FEM fields are stale for these labels and are not included; remesh and solve only after anatomical review.
""",
        encoding="utf-8",
    )
    if any(sha256(p) != original_hashes[k] for k, p in paths.items()):
        raise ValueError("An original input was changed")
    # Work products are deliberately outside the portable inventory.
    shutil.rmtree(work)
    report = dict(
        status="review_required",
        software_version=__version__,
        case_name=source["case_name"],
        viewer_mri=viewer_mri,
        source_manifest_sha256=sha256(source_manifest),
        source_sha256=original_hashes,
        all_voxels_inspected=int(t.size),
        orthogonal_slices_inspected=sum(t.shape),
        changed_voxels=audit["changed_voxels"],
        abstained_voxels=audit["abstained_voxels"],
        named_relabelled_voxels=audit["named_relabelled_voxels"],
        quarantined_voxels=audit["quarantined_voxels"],
        unsupported_WM_withheld_voxels=audit["unsupported_WM_withheld_voxels"],
        base_incompatible_withheld_voxels=audit["base_incompatible_withheld_voxels"],
        uncertain_voxels=audit["uncertain_voxels"],
        inference_evidence_reused=bool(frozen),
        policy=asdict(policy),
        mask_smoothing=False,
        original_sources_changed=False,
        reference_accuracy_measured=False,
        FEM_recompute_required=bool(changed.any()),
    )
    report["sha256"] = {
        p.relative_to(out).as_posix(): sha256(p)
        for p in out.rglob("*")
        if p.is_file() and not any(x.startswith(".") for x in p.relative_to(out).parts)
    }
    json_write(out / "anatomy.json", report)
    verify(out)
    return report


@scoped_geometry
@timed_phase("final_tissue_refinement_and_review")
def run(
    case,
    output,
    *,
    weights=None,
    prepared=None,
    scores=None,
    all_label_evidence=None,
    threads=4,
    device="cpu",
    progress=None,
    make_html=True,
):
    import tempfile, os

    root = Path(case).resolve()
    out = Path(output).resolve()
    frozen = (root / "anatomy.json").is_file()
    if out.exists():
        raise FileExistsError("Choose a new refinement directory")
    if out.is_relative_to(root):
        raise ValueError("Choose a child export outside the frozen source case")
    if (
        type(threads) is not int
        or not 1 <= threads <= 64
        or device not in ["cpu", "cuda"]
    ):
        raise ValueError("Invalid inference settings")
    if frozen and scores is not None:
        raise ValueError(
            "A frozen case replays its saved base scores; external base-score overrides are not accepted"
        )
    if (
        all_label_evidence is None
        and (root / "evidence/all_labels/evidence.json").is_file()
    ):
        all_label_evidence = root / "evidence/all_labels"
    if frozen and all_label_evidence is not None:
        # A pipeline may still supply its standard weights/prepared arguments
        # while resuming a frozen case. Validate redundant inputs, then replay
        # the saved base evidence instead of passing incompatible overrides.
        if weights is not None:
            from .forknet import verify_weights

            verify_weights(weights)
        if prepared is not None:
            _, _, paths, _, _ = source_case(case)
            supplied = verify_prepared(prepared, paths)
            cached = json.loads(
                (Path(all_label_evidence) / "prepared/inputs.json").read_text()
            )
            if any(
                supplied.get(key) != cached.get(key)
                for key in ["model_sha256", "preprocessing_sha256"]
            ):
                raise ValueError(
                    "Supplied prepared inputs differ from the reused full-head evidence"
                )
        weights = prepared = None
    generated = None
    try:
        if all_label_evidence is None and weights is not None:
            from .forknet_scores import collect
            from .all_label_evidence import compact
            from .processing import prepare

            generated = tempfile.TemporaryDirectory(prefix="all-label-inference-")
            work = Path(generated.name)
            _, _, paths, _, _ = source_case(case)
            full_prepared = (
                Path(prepared) if prepared is not None else work / "prepared"
            )
            if prepared is None:
                prepare(
                    paths["T1"],
                    paths["T2"],
                    paths["Uniform"],
                    full_prepared,
                    threads=threads,
                    progress=progress,
                )
            else:
                verify_prepared(full_prepared, paths)
            collect(
                full_prepared,
                weights,
                paths["T1"],
                paths["Uniform"],
                work / "scores",
                threads=threads,
                device=device,
                progress=progress,
            )
            compact(work / "scores", full_prepared, paths, work / "evidence")
            all_label_evidence = work / "evidence"
            if frozen:
                weights = prepared = scores = None
            elif prepared is None:
                prepared = full_prepared
        # A failed second stage must not leave a partial directory that looks
        # like a completed case. Publish only the fully verified child review.
        out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            dir=out.parent, prefix=".anatomy-export-"
        ) as folder:
            staged = Path(folder) / "case"
            _run_base(
                case,
                staged,
                weights=weights,
                prepared=prepared,
                scores=scores,
                threads=threads,
                device=device,
                progress=progress,
                make_html=False,
            )
            from .all_label_workflow import extend

            report = extend(
                staged, all_label_evidence=all_label_evidence, make_html=make_html
            )
            if out.exists():
                raise FileExistsError("Refinement output appeared during processing")
            os.replace(staged, out)
        return report
    finally:
        if generated is not None:
            generated.cleanup()
