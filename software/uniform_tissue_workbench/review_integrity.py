"""Reconcile every-label scientific reports and native viewer files with voxels.

Checksums protect saved bytes. These checks additionally reject a stale or
incorrect derived report even when its checksum has been updated. They do not
establish anatomical truth or authenticate the origin of an external dataset.
"""

from pathlib import Path, PurePosixPath
import base64, binascii, csv, gzip, io, json, re, tempfile, zlib
import numpy as np
import nibabel as nib
from .core import forms_equal, validate_image
from .anatomy import NAMED_IDS, Policy, candidates
from .all_labels import WITHHELD_CODES, audit
from .viewer_format import verify_native_nrrd

FORMAT = "native-review-integrity-v1"
DERIVED_SUPPORT = {
    "review.html",
    "spatial_review_queue.json",
    "spatial_review_queue.csv",
    "review_region_ids.npz",
    "WMH_final_tissue_review.json",
    "review_support.json",
}


def manifest_contract(root, report, *, skip_review_support=False):
    root = Path(root)
    hashes = report.get("sha256")
    sources = report.get("source_sha256")
    if not isinstance(hashes, dict) or not hashes or not isinstance(sources, dict):
        raise ValueError("Nonempty review and source inventories required")
    for name, digest in hashes.items():
        if (
            not isinstance(name, str)
            or not name
            or "\\" in name
            or PurePosixPath(name).is_absolute()
            or any(v in [".", ".."] for v in name.split("/"))
            or not isinstance(digest, str)
            or not re.fullmatch("[0-9a-f]{64}", digest)
        ):
            raise ValueError("Invalid review artifact inventory")
    # A stale/missing/false stage marker must not turn an every-label export
    # into a legacy base review and thereby skip its scientific replay.
    stage_keys = {
        "all_label_stage",
        "all_label_policy",
        "base_stage",
        "all_confirmed_labels_audited",
        "review_integrity_format",
    }
    stage_files = {
        "all_label_flags.nii.gz",
        "all_label_refinement.json",
        "all_label_review.json",
        "evidence/base_anatomy.json",
    }
    staged = bool(
        stage_keys.intersection(report)
        or any(name in hashes or (root / name).is_file() for name in stage_files)
    )
    if staged and report.get("all_label_stage") is not True:
        raise ValueError(
            "Every-label export requires an explicit true stage declaration"
        )
    from .review_support import FORMAT as SUPPORT_FORMAT

    support_files = DERIVED_SUPPORT - {"review.html"}
    linked = "review_support_version" in report or any(
        name in hashes or (root / name).is_file() for name in support_files
    )
    if linked and report.get("review_support_version") != SUPPORT_FORMAT:
        raise ValueError("Linked artifacts require a valid review-support declaration")
    required_sources = {"T1", "T2", "tissues", "Uniform", "regions", "region_support"}
    if not required_sources.issubset(sources):
        raise ValueError("Missing required original source identity")
    if any(
        not re.fullmatch("[A-Za-z0-9_]+", name)
        or not isinstance(digest, str)
        or not re.fullmatch("[0-9a-f]{64}", digest)
        for name, digest in sources.items()
    ):
        raise ValueError("Invalid original source identity")
    present = {
        p.name.removesuffix(".nii.gz") for p in (root / "source").glob("*.nii.gz")
    }
    if present != set(sources):
        raise ValueError(
            "Every native source NIfTI must have an explicit source identity"
        )
    for name, expected in [
        ("mask_smoothing", False),
        ("original_sources_changed", False),
        ("reference_accuracy_measured", False),
    ]:
        if report.get(name) is not expected:
            raise ValueError("Unsupported anatomical review claim: " + name)
    required = {"source/" + key + ".nii.gz" for key in sources}
    required.update(
        [
            "tissues_revised.nii.gz",
            "changes.nii.gz",
            "unclassified_head.nii.gz",
            "unresolved_candidates.nii.gz",
            "review_flags.nii.gz",
            "schema.json",
            "Tissues_Original.seg.nrrd",
            "Tissues_Revised.seg.nrrd",
            "tissue_volumes.json",
            "all_slices.csv",
            "class_inventory.json",
            "transitions.json",
            "audit.json",
            "quality_before.json",
            "quality_after.json",
            "all_tissue_quality_before.json",
            "all_tissue_quality_after.json",
            "contact_sheet_coverage.json",
            "evidence/inputs.json",
            "evidence/preprocessing.json",
            "evidence/scores.json",
            "evidence/scores.npz",
            "evidence/voxel_decisions.npz",
            "evidence/original_review.json",
        ]
    )
    if report.get("viewer_mri") not in ["source/T1.nii.gz", "T1_viewer.nrrd"]:
        raise ValueError("Unknown native MRI viewer asset")
    required.add(report["viewer_mri"])
    if report.get("inference_evidence_reused"):
        required.update(
            [
                "evidence/parent_anatomy.json",
                "evidence/previous_tissues.nii.gz",
                "Tissues_Previous.seg.nrrd",
            ]
        )
    if report.get("changed_voxels", 0):
        required.add("Tissue_changes.seg.nrrd")
    if report.get("quarantined_voxels", 0):
        required.add("Unclassified_head.seg.nrrd")
    if report.get("uncertain_voxels", 0):
        required.add("Unresolved_candidates.seg.nrrd")
    if report.get("all_label_stage"):
        if report.get("no_expert_anatomical_accuracy_claim") is not True:
            raise ValueError(
                "An expert accuracy claim cannot be supplied by anatomical replay"
            )
        required.update(
            [
                "all_label_flags.nii.gz",
                "all_label_refinement.json",
                "all_label_review.json",
                "all_label_review_original.json",
                "all_label_slice_review.csv",
                "all_label_volumes_and_review.csv",
                "evidence/base_anatomy.json",
                "evidence/base_audit.json",
                "evidence/base_changes.nii.gz",
                "evidence/base_tissues.nii.gz",
                "evidence/base_unclassified.nii.gz",
                "evidence/post_changes.nii.gz",
                "evidence/post_voxel_decisions.npz",
            ]
        )
        if report.get("all_label_policy", {}).get("neural_enabled"):
            required.update(
                "evidence/all_labels/" + name
                for name in [
                    "evidence.json",
                    "statistics.npz",
                    "prepared/inputs.json",
                    "prepared/preprocessing.json",
                    "prepared/T1_model.nii.gz",
                    "prepared/T2_model.nii.gz",
                ]
            )
        version = report.get("software_version", "")
        parts = re.fullmatch(r"([0-9]+)\.([0-9]+)\.([0-9]+)", version)
        if parts is None:
            raise ValueError("Explicit semantic software version required")
        if tuple(map(int, parts.groups())) >= (0, 22, 0):
            if report.get("review_integrity_format") != FORMAT:
                raise ValueError(
                    "New every-label exports require native review integrity declarations"
                )
            if report.get("review_support_version") != SUPPORT_FORMAT:
                raise ValueError(
                    "New every-label exports require a linked review-support declaration"
                )
        if report.get("review_integrity_format") not in [None, FORMAT]:
            raise ValueError("Unknown native review integrity format")
        if (
            report.get("review_integrity_format") == FORMAT
            and type(report.get("html_review_available")) is not bool
        ):
            raise ValueError("Explicit offline-viewer availability required")
    if report.get("review_support_version"):
        required.update(DERIVED_SUPPORT - {"review.html"})
    if report.get("html_review_available") or (root / "review.html").exists():
        required.add("review.html")
    if skip_review_support:
        required -= DERIVED_SUPPORT
    missing = required - hashes.keys()
    if missing:
        raise ValueError(
            "Required review artifacts omitted from inventory: "
            + ", ".join(sorted(missing))
        )
    coverage_path = root / "contact_sheet_coverage.json"
    if coverage_path.is_file():
        coverage = json.loads(coverage_path.read_text())
        for name in coverage.get("files", []):
            if (
                not isinstance(name, str)
                or not re.fullmatch(r"axis_[012]_slices_[0-9]{3,}_[0-9]{3,}\.png", name)
                or "all_slice_contact_sheets/" + name not in hashes
            ):
                raise ValueError("Contact sheet omitted or invalid in review inventory")
    return True


def _same_json(actual, expected):
    # Normalize JSON keys/arrays while retaining scalar types. Python equality
    # would otherwise accept True as a voxel count of 1, or False as 0.
    normalized = json.loads(json.dumps(expected, allow_nan=False))
    return json.dumps(actual, sort_keys=True, allow_nan=False) == json.dumps(
        normalized, sort_keys=True, allow_nan=False
    )


def json_equal(root, name, expected):
    actual = json.loads((Path(root) / name).read_text())
    if not _same_json(actual, expected):
        raise ValueError("Scientific report fails voxel replay: " + name)


def csv_equal(path, fields, expected):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != list(fields):
            raise ValueError("Review table fields changed: " + Path(path).name)
        for row in expected:
            actual = next(reader, None)
            wanted = {
                key: "" if row.get(key) is None else str(row[key]) for key in fields
            }
            if actual != wanted:
                raise ValueError("Review table fails voxel replay: " + Path(path).name)
        if next(reader, None) is not None:
            raise ValueError("Additional review table rows: " + Path(path).name)


def _slice_rows(labels, flags, schema):
    for definition in schema["labels"]:
        k = definition["id"]
        mask = labels == k
        signals = mask & (flags > 0)
        for axis in range(3):
            axes = tuple(i for i in range(3) if i != axis)
            counts = mask.sum(axis=axes)
            flagged = signals.sum(axis=axes)
            for index in range(labels.shape[axis]):
                yield dict(
                    label_id=k,
                    name=definition["name"],
                    axis=axis,
                    slice=index,
                    label_voxels=int(counts[index]),
                    review_signal_voxels=int(flagged[index]),
                )


def _contact_coverage(root, shape):
    record = json.loads((root / "contact_sheet_coverage.json").read_text())
    expected = []
    for axis in range(3):
        for first in range(0, shape[axis], 64):
            expected.append(
                f"axis_{axis}_slices_{first:03d}_{min(first + 63, shape[axis] - 1):03d}.png"
            )
    if (
        record.get("files") != expected
        or record.get("slices") != sum(shape)
        or record.get("native_pixel_scale") is not True
    ):
        raise ValueError("Contact-sheet slice coverage is incomplete or stale")


def verify_html(
    root,
    report,
    image,
    raw,
    labels,
    uniform,
    t1,
    t2,
    changes,
    flags,
    schema,
    review,
    *,
    lesion=None,
):
    from .anatomy_review import _document_template
    from .all_labels import REVIEW_BITS

    text = (root / "review.html").read_text()
    opening = '<script type="application/json" id="data">'
    if text.count(opening) != 1:
        raise ValueError("Missing or duplicate offline-viewer payload")
    before, content = text.split(opening, 1)
    payload, after = content.split("</script>", 1)
    if report.get("review_integrity_format") == FORMAT:
        prefix, suffix = _document_template().split("__PAYLOAD__")
        if before + opening != prefix or "</script>" + after != suffix:
            raise ValueError(
                "Offline viewer code differs from its declared release template"
            )
    pack = json.loads(payload)
    arrays = pack.get("arrays", {})
    meta = pack.get("meta", {})
    expected_arrays = dict(
        T1=t1,
        T2=t2,
        original=raw,
        revised=labels,
        flags=flags,
        changes=changes,
        foreground=uniform,
    )
    previous = root / "evidence/previous_tissues.nii.gz"
    expected_arrays["previous"] = (
        np.asarray(nib.load(previous).dataobj) if previous.is_file() else raw
    )
    if lesion is not None:
        expected_arrays["WMH"] = lesion
    flair = root / "source/FLAIR_on_T1.nii.gz"
    if flair.is_file():
        expected_arrays["FLAIR"] = np.asarray(nib.load(flair).dataobj)
    if set(arrays) != set(expected_arrays):
        raise ValueError("Offline viewer array inventory is incomplete or stale")
    windows = {}
    for name, values in expected_arrays.items():
        if name in ["T1", "T2", "FLAIR"]:
            positive = np.asarray(values)[np.asarray(values) > 0]
            high = float(np.percentile(positive, 99.5)) if len(positive) else 1.0
            windows[name] = dict(low=0, high=high, display_only_8bit=True)
            expected = np.rint(
                np.clip(np.asarray(values) / max(high, 1e-10), 0, 1) * 255
            ).astype(np.uint8)
        else:
            expected = values
        dtype = np.dtype("<u2" if name == "flags" else "u1")
        size = int(expected.size) * dtype.itemsize
        try:
            compressed = base64.b64decode(arrays[name], validate=True)
            with gzip.GzipFile(fileobj=io.BytesIO(compressed), mode="rb") as stream:
                decoded = stream.read(size + 1)
        except (
            ValueError,
            TypeError,
            binascii.Error,
            OSError,
            EOFError,
            zlib.error,
        ) as error:
            raise ValueError("Invalid bounded offline-viewer array: " + name) from error
        if len(decoded) != size or not np.array_equal(
            np.frombuffer(decoded, dtype=dtype).reshape(image.shape), expected
        ):
            raise ValueError("Offline viewer differs from native data: " + name)
    linked = bool(report.get("review_support_version"))
    load = lambda name: json.loads((root / name).read_text()) if linked else None
    expected_meta = dict(
        shape=list(image.shape),
        affine=image.affine.tolist(),
        case_name=report["case_name"],
        labels=schema["labels"],
        windows=windows,
        all_orthogonal_slices=sum(image.shape),
        changed_voxels=int(np.count_nonzero(changes)),
        quarantined_voxels=int(np.count_nonzero(np.isin(changes, WITHHELD_CODES))),
        excluded_outside_head_voxels=int(np.count_nonzero(changes == 8)),
        array_dtypes={k: "u2" if k == "flags" else "u1" for k in expected_arrays},
        audit_report=review,
        flag_definitions=REVIEW_BITS,
        review_queue=load("spatial_review_queue.json"),
        review_support=load("review_support.json"),
        lesion_review=load("WMH_final_tissue_review.json"),
    )
    if not _same_json(meta, expected_meta):
        raise ValueError("Offline viewer metadata differs from verified native reports")
    return True


def verify_snapshot(
    root,
    report,
    image,
    raw,
    labels,
    uniform,
    regions,
    support,
    t1,
    t2,
    changes,
    flags,
    schema,
    review,
    stage_audit,
    base_audit,
    *,
    disagreement=None,
    confidence=None,
    lesion=None,
    prediction=None,
    skip_review_support=False,
):
    from .anatomy_workflow import class_inventory, slice_inventory
    from .all_label_workflow import (
        _counts,
        diagnostic_schemas,
        VOLUME_FIELDS,
        SLICE_FIELDS,
    )
    from .quality import assess
    from .region_metrics import tissue_region_quality
    from .quantify import tissue_volumes

    root = Path(root)
    counts = _counts(changes)
    quarantine = np.isin(changes, WITHHELD_CODES)
    if report["all_voxels_inspected"] != raw.size or report[
        "orthogonal_slices_inspected"
    ] != sum(raw.shape):
        raise ValueError("Native voxel or slice coverage count is stale")
    if report["FEM_recompute_required"] != bool(changes.any()):
        raise ValueError("Corrected-label field recomputation status is stale")
    if (
        report.get("all_label_stage_named_refinements")
        != stage_audit["named_refinements"]
    ):
        raise ValueError("All-label named-refinement count is stale")
    if report.get("base_stage_abstained_voxels") != base_audit["abstained_voxels"]:
        raise ValueError("Base abstention count is stale")
    baseline = json.loads((root / "evidence/base_anatomy.json").read_text())
    if not _same_json(
        {k: v for k, v in baseline.items() if k != "sha256"}, report.get("base_stage")
    ):
        raise ValueError("Base-stage provenance summary differs from its frozen record")
    for key in [
        "software_version",
        "case_name",
        "source_manifest_sha256",
        "source_sha256",
        "policy",
        "all_voxels_inspected",
        "orthogonal_slices_inspected",
        "mask_smoothing",
        "original_sources_changed",
        "reference_accuracy_measured",
    ]:
        if baseline.get(key) != report.get(key):
            raise ValueError("Base-stage source or review contract changed: " + key)
    for key in [
        "changed_voxels",
        "abstained_voxels",
        "named_relabelled_voxels",
        "quarantined_voxels",
        "unsupported_WM_withheld_voxels",
        "base_incompatible_withheld_voxels",
        "uncertain_voxels",
    ]:
        if baseline.get(key) != base_audit[key]:
            raise ValueError("Base-stage counts fail exact replay: " + key)
    from .core import sha256

    for old, new in [
        ("tissues_revised.nii.gz", "base_tissues.nii.gz"),
        ("changes.nii.gz", "base_changes.nii.gz"),
        ("unclassified_head.nii.gz", "base_unclassified.nii.gz"),
        ("audit.json", "base_audit.json"),
    ]:
        if baseline.get("sha256", {}).get(old) != sha256(root / "evidence" / new):
            raise ValueError("Frozen base-stage byte binding changed: " + new)
    rows, summary = tissue_volumes(labels, uniform.astype(bool), image, schema)
    summary.update(
        quarantined_prediction_voxels=counts["quarantined_voxels"],
        quarantined_prediction_volume_ml=float(
            quarantine.sum() * abs(np.linalg.det(image.affine[:3, :3])) / 1000
        ),
        quarantined_foreground_is_background=False,
        biological_tissue_class_added=False,
    )
    json_equal(root, "tissue_volumes.json", dict(tissues=rows, summary=summary))
    csv_equal(
        root / "all_label_volumes_and_review.csv", VOLUME_FIELDS, review["labels"]
    )
    csv_equal(
        root / "all_label_slice_review.csv",
        SLICE_FIELDS,
        _slice_rows(labels, flags, schema),
    )
    with tempfile.TemporaryDirectory(prefix="native-slice-check-") as folder:
        expected = Path(folder) / "slices.csv"
        slice_inventory(raw, labels, flags, changes, image.affine, expected)
        with expected.open(newline="") as stream:
            reader = csv.DictReader(stream)
            csv_equal(root / "all_slices.csv", reader.fieldnames, reader)
    context = candidates(
        labels,
        uniform,
        regions,
        support,
        image.affine,
        disagreement=disagreement,
        lesion=lesion,
        policy=Policy(**report["policy"]),
    )
    flag_image = nib.load(root / "review_flags.nii.gz")
    actual = validate_image(flag_image, label=True)
    if (
        not np.array_equal(actual, context["flags"])
        or not np.array_equal(flag_image.affine, image.affine)
        or not forms_equal(flag_image, image)
    ):
        raise ValueError("Base review flags fail native replay")
    json_equal(
        root,
        "class_inventory.json",
        class_inventory(raw, labels, context["flags"], image, schema),
    )
    for suffix, values in [("before", raw), ("after", labels)]:
        broad = assess(
            values,
            uniform,
            disagreement
            if disagreement is not None
            else np.zeros(values.shape, dtype=np.uint8),
            schema,
        )
        json_equal(root, "all_tissue_quality_" + suffix + ".json", broad)
        quality, _ = tissue_region_quality(values, regions, support, uniform, image)
        json_equal(root, "quality_" + suffix + ".json", quality)
    before, _ = audit(
        raw,
        uniform,
        regions,
        support,
        image.affine,
        t1,
        t2,
        schema,
        disagreement=disagreement,
        confidence=confidence,
        lesion=lesion,
        prediction=prediction,
    )
    json_equal(root, "all_label_review_original.json", before)
    transition = np.bincount(
        (raw[changes > 0].astype(int) * 16 + labels[changes > 0]).ravel(), minlength=256
    )
    json_equal(
        root,
        "transitions.json",
        [
            dict(
                old_label=int(k // 16), new_label=int(k % 16), voxels=int(transition[k])
            )
            for k in np.flatnonzero(transition)
        ],
    )
    json_equal(root, "evidence/base_audit.json", base_audit)
    json_equal(
        root,
        "audit.json",
        dict(
            base_stage=base_audit, all_label_stage=stage_audit, net_change_counts=counts
        ),
    )
    verify_native_nrrd(
        root / "Tissues_Original.seg.nrrd", raw, image.affine, schema=schema
    )
    verify_native_nrrd(
        root / "Tissues_Revised.seg.nrrd",
        labels,
        image.affine,
        schema=schema,
        match_colors=True,
    )
    if report.get("inference_evidence_reused"):
        previous = nib.load(root / "evidence/previous_tissues.nii.gz")
        values = validate_image(previous, label=True)
        if not np.array_equal(previous.affine, image.affine) or not forms_equal(
            previous, image
        ):
            raise ValueError("Previous native tissue geometry changed")
        verify_native_nrrd(
            root / "Tissues_Previous.seg.nrrd", values, image.affine, schema=schema
        )
    change_schema, unknown_schema, pending_schema = diagnostic_schemas()
    pending = np.asarray(nib.load(root / "unresolved_candidates.nii.gz").dataobj)
    for name, values, definition in [
        ("Tissue_changes", changes, change_schema),
        ("Unclassified_head", quarantine, unknown_schema),
        ("Unresolved_candidates", pending, pending_schema),
    ]:
        if values.any():
            verify_native_nrrd(
                root / (name + ".seg.nrrd"),
                values,
                image.affine,
                schema=definition,
                match_colors=True,
            )
        elif (root / (name + ".seg.nrrd")).is_file():
            raise ValueError("Stale nonempty diagnostic segmentation: " + name)
    if report["viewer_mri"] == "T1_viewer.nrrd":
        verify_native_nrrd(root / "T1_viewer.nrrd", t1, image.affine)
    _contact_coverage(root, image.shape)
    expected_parent = root / (
        "evidence/parent_anatomy.json"
        if report.get("inference_evidence_reused")
        else "evidence/original_review.json"
    )
    if sha256(expected_parent) != report["source_manifest_sha256"]:
        raise ValueError("Original review provenance binding changed")
    if not skip_review_support and (
        report.get("html_review_available") or (root / "review.html").is_file()
    ):
        verify_html(
            root,
            report,
            image,
            raw,
            labels,
            uniform,
            t1,
            t2,
            changes,
            flags,
            schema,
            review,
            lesion=lesion,
        )
    return dict(
        format=FORMAT,
        scientific_reports_replayed=True,
        native_segmentation_files_replayed=True,
        anatomical_accuracy_established=False,
    )
