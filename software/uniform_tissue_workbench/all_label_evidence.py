"""Unquantized sufficient statistics for exact whole-head policy replay."""

from pathlib import Path
import json, shutil, tempfile, os
import numpy as np
import nibabel as nib
from .anatomy import NAMED_IDS
from .core import sha256, json_write

FORMAT = "all-label-sufficient-statistics-v1"


def validate_statistics(arrays, uniform, affine):
    u = np.asarray(uniform)
    idx = arrays["flat_indices"]
    mean = arrays["mean_scores"]
    plane = arrays["plane_winner_ids"]
    selected = arrays["winning_class_plane_scores"]
    if (
        not np.isin(u, [0, 1]).all()
        or idx.ndim != 1
        or not np.issubdtype(idx.dtype, np.integer)
        or not np.array_equal(idx, np.flatnonzero(u))
    ):
        raise ValueError("Exact ordered full-head coverage required")
    if (
        not np.array_equal(arrays["shape"], u.shape)
        or not np.array_equal(arrays["affine"], affine)
        or not np.array_equal(arrays["label_ids"], NAMED_IDS)
    ):
        raise ValueError("Evidence geometry/schema mismatch")
    if (
        mean.shape != (len(idx), 14)
        or plane.shape != (len(idx), 3)
        or selected.shape != (len(idx), 3)
        or mean.dtype != np.float32
        or selected.dtype != np.float32
        or not np.isin(plane, NAMED_IDS).all()
    ):
        raise ValueError("Unquantized complete named-class statistics required")
    if any(
        not np.isfinite(v).all() or np.any((v < 0) | (v > 1)) for v in [mean, selected]
    ):
        raise ValueError("Invalid sigmoid statistics")
    winner = mean.argmax(axis=1)
    top = mean[np.arange(len(idx)), winner]
    if not np.allclose(selected.mean(axis=1), top, atol=1e-7, rtol=1e-7):
        raise ValueError("Selected-class plane means disagree")
    return dict(
        indices=idx,
        mean_scores=mean,
        winner=NAMED_IDS[winner],
        top=top,
        margin=top - np.partition(mean, -2, axis=1)[:, -2],
        votes=(plane == NAMED_IDS[winner, None]).sum(axis=1).astype(np.uint8),
        minimum_winning_plane_score=selected.min(axis=1),
    )


def compact(full_scores, prepared, paths, output):
    from .forknet_scores import load_scores
    from .anatomy_workflow import verify_prepared
    from .all_labels import prediction_summary

    root = Path(output)
    if root.exists():
        raise FileExistsError("Choose a new evidence directory")
    identity = verify_prepared(prepared, paths)
    idx, scores = load_scores(full_scores, paths["T1"], paths["Uniform"])
    image = nib.load(paths["T1"])
    u = np.asarray(nib.load(paths["Uniform"]).dataobj)
    mean = scores.mean(axis=1)
    winner = mean.argmax(axis=1)
    arrays = dict(
        flat_indices=idx,
        mean_scores=mean,
        plane_winner_ids=NAMED_IDS[scores.argmax(axis=2)],
        winning_class_plane_scores=np.take_along_axis(
            scores, np.broadcast_to(winner[:, None, None], (len(idx), 3, 1)), axis=2
        )[:, :, 0],
        shape=np.array(image.shape),
        affine=image.affine,
        label_ids=NAMED_IDS,
    )
    summary = validate_statistics(arrays, u, image.affine)
    original = prediction_summary(idx, scores, u)
    for key in summary:
        if not np.array_equal(summary[key], original[key]):
            raise ValueError("Compaction changed a policy input: " + key)
    root.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as folder:
        staged = Path(folder) / "statistics.npz"
        np.savez_compressed(staged, **arrays)
        pending = root / ".statistics.complete"
        shutil.copyfile(staged, pending)
        with pending.open("rb") as f:
            os.fsync(f.fileno())
        os.replace(pending, root / "statistics.npz")
    shutil.copytree(
        prepared,
        root / "prepared",
        ignore=lambda folder, names: [v for v in names if v.startswith(".")],
    )
    record = json.loads(Path(full_scores, "scores.json").read_text())
    json_write(
        root / "evidence.json",
        dict(
            format=FORMAT,
            status="complete",
            MRI_sha256=sha256(paths["T1"]),
            Uniform_sha256=sha256(paths["Uniform"]),
            statistics_sha256=sha256(root / "statistics.npz"),
            preparation_sha256=identity["preprocessing_sha256"],
            original_full_score_sha256=record["scores_sha256"],
            weights=record["weights"],
            head_voxels=len(idx),
            all_named_class_means_retained=True,
            all_class_per_plane_raw_scores_retained=False,
            selected_class_plane_scores_and_all_plane_winner_ids_retained=True,
            values_quantized=False,
            full_vs_compact_policy_inputs_bitwise_equal=True,
            model_scores_calibrated=False,
            anatomical_accuracy_measured=False,
        ),
    )
    return load(root, paths)


def load(directory, paths):
    from .anatomy_workflow import verify_prepared
    from .forknet import REGISTRY

    root = Path(directory)
    j = json.loads((root / "evidence.json").read_text())
    if j.get("format") != FORMAT or j.get("status") != "complete":
        raise ValueError("Incomplete whole-head evidence")
    if (
        j["MRI_sha256"] != sha256(paths["T1"])
        or j["Uniform_sha256"] != sha256(paths["Uniform"])
        or j["statistics_sha256"] != sha256(root / "statistics.npz")
    ):
        raise ValueError("Changed or mismatched whole-head evidence")
    identity = verify_prepared(root / "prepared", paths)
    if identity["preprocessing_sha256"] != j["preparation_sha256"]:
        raise ValueError("Changed model preparation")
    expected = {row["filename"]: row["sha256"] for row in REGISTRY["files"]}
    actual = {row["filename"]: row["sha256"] for row in j["weights"]}
    if actual != expected or len(j["weights"]) != len(expected):
        raise ValueError("Incomplete or different pinned model weights")
    image = nib.load(paths["T1"])
    u = np.asarray(nib.load(paths["Uniform"]).dataobj)
    with np.load(root / "statistics.npz", allow_pickle=False) as z:
        arrays = {key: z[key] for key in z.files}
    result = validate_statistics(arrays, u, image.affine)
    if len(result["indices"]) != j["head_voxels"]:
        raise ValueError("Reported full-head coverage mismatch")
    return result
