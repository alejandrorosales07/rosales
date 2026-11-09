"""Linked spatial priorities and current lesion measurements; no mask edits."""

from pathlib import Path
import json, csv, tempfile, os
import numpy as np
import nibabel as nib
from .core import sha256, json_write
from .spatial_review import build as build_queue
from .lesion_review import summarize as summarize_lesions

FORMAT = "native-review-support-v1"
QUEUE_CSV_FIELDS = [
    "review_order",
    "region_id",
    "review_identity_id",
    "priority_tier",
    "voxels",
    "volume_ml",
    "I",
    "J",
    "K",
    "R_mm",
    "A_mm",
    "S_mm",
    "newly_withheld_voxels",
    "protected_lesion_voxels",
    "human_review_status",
]


def queue_csv_rows(queue):
    for item in queue["items"]:
        row = {k: item[k] for k in QUEUE_CSV_FIELDS if k in item}
        row.update(dict(zip(["I", "J", "K"], item["representative_ijk"])))
        row.update(dict(zip(["R_mm", "A_mm", "S_mm"], item["representative_RAS_mm"])))
        yield row


def _bound(root):
    names = [
        "source/T1.nii.gz",
        "source/tissues.nii.gz",
        "source/Uniform.nii.gz",
        "tissues_revised.nii.gz",
        "changes.nii.gz",
        "all_label_flags.nii.gz",
        "schema.json",
    ]
    if (root / "source/WMH_on_T1.nii.gz").is_file():
        names.append("source/WMH_on_T1.nii.gz")
    return {name: sha256(root / name) for name in names}


def derive(root, image, labels, original, uniform, flags, changes, schema):
    root = Path(root)
    path = root / "source/WMH_on_T1.nii.gz"
    lesion = np.asarray(nib.load(path).dataobj) if path.is_file() else None
    queue, regions = build_queue(
        labels, original, flags, changes, image.affine, lesion=lesion
    )
    queue["bound_data_sha256"] = _bound(root)
    burden, lesion = summarize_lesions(
        root, labels, original, uniform, image, schema, changes
    )
    return queue, regions, burden, lesion


def write(root, image, labels, original, uniform, flags, changes, schema):
    root = Path(root)
    queue, regions, burden, lesion = derive(
        root, image, labels, original, uniform, flags, changes, schema
    )
    json_write(root / "spatial_review_queue.json", queue)
    json_write(root / "WMH_final_tissue_review.json", burden)
    with tempfile.TemporaryDirectory(dir=root, prefix=".review-regions-") as folder:
        staged = Path(folder) / "review_region_ids.npz"
        np.savez_compressed(
            staged, region_ids=regions, shape=np.array(image.shape), affine=image.affine
        )
        with staged.open("rb") as f:
            os.fsync(f.fileno())
        os.replace(staged, root / "review_region_ids.npz")
    with (root / "spatial_review_queue.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=QUEUE_CSV_FIELDS)
        writer.writeheader()
        writer.writerows(queue_csv_rows(queue))
    info = dict(
        format=FORMAT,
        spatial_queue_sha256=sha256(root / "spatial_review_queue.json"),
        tissue_sha256=sha256(root / "tissues_revised.nii.gz"),
        region_ids_sha256=sha256(root / "review_region_ids.npz"),
        WMH_review_sha256=sha256(root / "WMH_final_tissue_review.json"),
        review_regions=len(queue["items"]),
        priority_voxels=queue["priority_voxels"],
        labels_modified=False,
        lesion_masks_modified=False,
        diagnostic_accuracy_established=False,
        human_review_status="not_yet_performed",
        stale_human_notes_rejected=True,
    )
    json_write(root / "review_support.json", info)
    return queue, info, burden, lesion


def verify(root, image, labels, original, uniform, flags, changes, schema):
    root = Path(root)
    info = json.loads((root / "review_support.json").read_text())
    if info.get("format") != FORMAT or info.get("labels_modified") is not False:
        raise ValueError("Invalid review-support record")
    for key, value in [
        ("lesion_masks_modified", False),
        ("diagnostic_accuracy_established", False),
        ("human_review_status", "not_yet_performed"),
        ("stale_human_notes_rejected", True),
    ]:
        if type(info.get(key)) is not type(value) or info.get(key) != value:
            raise ValueError("Unsupported review-support claim: " + key)
    for key, name in [
        ("spatial_queue_sha256", "spatial_review_queue.json"),
        ("tissue_sha256", "tissues_revised.nii.gz"),
        ("region_ids_sha256", "review_region_ids.npz"),
        ("WMH_review_sha256", "WMH_final_tissue_review.json"),
    ]:
        if info[key] != sha256(root / name):
            raise ValueError("Stale review-support file: " + name)
    queue, regions, burden, _ = derive(
        root, image, labels, original, uniform, flags, changes, schema
    )
    from .review_integrity import _same_json, csv_equal

    if not _same_json(
        json.loads((root / "spatial_review_queue.json").read_text()), queue
    ) or not _same_json(
        json.loads((root / "WMH_final_tissue_review.json").read_text()), burden
    ):
        raise ValueError("Spatial/lesion review fails exact regeneration")
    with np.load(root / "review_region_ids.npz", allow_pickle=False) as data:
        if (
            data["region_ids"].dtype != np.uint32
            or not np.array_equal(data["region_ids"], regions)
            or not np.array_equal(data["shape"], image.shape)
            or not np.array_equal(data["affine"], image.affine)
        ):
            raise ValueError("Review coverage or geometry mismatch")
    if (
        type(info["priority_voxels"]) is not int
        or type(info["review_regions"]) is not int
        or info["priority_voxels"] != queue["priority_voxels"]
        or info["review_regions"] != len(queue["items"])
    ):
        raise ValueError("Review priority count mismatch")
    csv_equal(
        root / "spatial_review_queue.csv", QUEUE_CSV_FIELDS, queue_csv_rows(queue)
    )
    return True


def attach(directory, *, make_html=True, recover_derived=False):
    from .anatomy_workflow import verify as verify_case
    from .all_label_workflow import _load_sources
    from .anatomy_review import write_html
    from .all_labels import REVIEW_BITS

    # Recovery skips only replaceable review assets. Source hashes, native
    # masks, model evidence, policy decisions and all-label audits still replay.
    root = Path(directory).resolve()
    report = verify_case(root, _skip_review_support=recover_derived)
    image, original, u, r, s, t1, t2, _, _, _ = _load_sources(root)
    load = lambda name: np.asarray(nib.load(root / name).dataobj)
    labels = load("tissues_revised.nii.gz")
    flags = load("all_label_flags.nii.gz")
    changes = load("changes.nii.gz")
    schema = json.loads((root / "schema.json").read_text())
    before = {
        name: sha256(root / name)
        for name in [
            "tissues_revised.nii.gz",
            "changes.nii.gz",
            "all_label_flags.nii.gz",
        ]
    }
    queue, info, burden, lesion = write(
        root, image, labels, original, u, flags, changes, schema
    )
    if make_html:
        write_html(
            root,
            image,
            t1,
            t2,
            original,
            labels,
            flags,
            changes,
            schema,
            report["case_name"],
            uniform=u,
            audit_report=json.loads((root / "all_label_review.json").read_text()),
            flag_definitions=REVIEW_BITS,
            previous=load("evidence/previous_tissues.nii.gz")
            if (root / "evidence/previous_tissues.nii.gz").is_file()
            else None,
            review_queue=queue,
            review_support=info,
            lesion_review=burden,
            wmh=lesion,
            flair=load("source/FLAIR_on_T1.nii.gz")
            if (root / "source/FLAIR_on_T1.nii.gz").is_file()
            else None,
        )
    if any(sha256(root / name) != digest for name, digest in before.items()):
        raise RuntimeError("Review support altered scientific masks")
    report["review_support_version"] = FORMAT
    report["sha256"] = {
        p.relative_to(root).as_posix(): sha256(p)
        for p in root.rglob("*")
        if p.is_file()
        and p.name != "anatomy.json"
        and not any(v.startswith(".") for v in p.relative_to(root).parts)
    }
    json_write(root / "anatomy.json", report)
    verify_case(root)
    return info
