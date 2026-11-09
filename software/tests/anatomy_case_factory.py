"""Small frozen-evidence export for report/format integrity regressions.

Scores are mathematical fixtures, never model or anatomical accuracy evidence.
"""

from pathlib import Path
import numpy as np
import nibabel as nib
from uniform_tissue_workbench.anatomy import candidates, NAMED_IDS
from uniform_tissue_workbench.anatomy_workflow import run
from uniform_tissue_workbench.core import save_native_labels, sha256, json_write
from uniform_tissue_workbench.forknet import SCHEMA


def make_case(directory, *, make_html=False):
    directory = Path(directory)
    source = directory / "input"
    volumes = source / "volumes"
    volumes.mkdir(parents=True)
    shape = (32, 32, 32)
    labels = np.full(shape, 2, dtype=np.uint8)
    u = np.ones(shape, dtype=np.uint8)
    regions = np.zeros(shape, dtype=np.uint16)
    regions[10:22, 10:22, 12:26] = 2
    regions[10:20, 10:20, 5:10] = 8
    regions[14:17, 14:17, 2:6] = 16
    labels[regions == 2] = 6
    labels[regions == 8] = 9
    labels[regions == 16] = 6
    labels[2, 15, 20] = 6
    labels[15, 15, 18] = 2
    labels[2, 15, 1] = 6
    affine = np.array(
        [[-1.1, 0, 0, 35.125], [0, 0.9, 0, -43.25], [0, 0, 1.4, -60.5], [0, 0, 0, 1.0]]
    )
    mri = (100 + np.indices(shape).sum(0)).astype(np.float32)
    image = nib.Nifti2Image(mri, affine)
    image.header.set_xyzt_units("mm")
    image.set_qform(affine, 1)
    image.set_sform(affine, 1)
    for key in ["T1", "T2", "T2_on_T1"]:
        nib.save(image, volumes / (key + ".nii.gz"))
    support = (regions > 0).astype(np.uint8)
    for key, value in [
        ("tissues", labels),
        ("Uniform", u),
        ("regions", regions),
        ("region_support", support),
    ]:
        save_native_labels(value, image, volumes / (key + ".nii.gz"))
    paths = {p.name.removesuffix(".nii.gz"): p for p in volumes.iterdir()}
    json_write(
        source / "review.json",
        dict(
            status="complete",
            case_name="Synthetic_report_integrity",
            FLAIR_available=False,
            schema=SCHEMA,
            volumes={k: "volumes/" + p.name for k, p in paths.items()},
            sha256={"volumes/" + p.name: sha256(p) for k, p in paths.items()},
        ),
    )
    prepared = directory / "prepared"
    prepared.mkdir()
    for name in ["T1_model", "T2_model"]:
        nib.save(image, prepared / (name + ".nii.gz"))
    json_write(
        prepared / "preprocessing.json",
        dict(mathematical_fixture_not_model_accuracy=True),
    )
    json_write(
        prepared / "inputs.json",
        dict(
            source_sha256={k: sha256(paths[k]) for k in ["T1", "T2", "Uniform"]},
            model_sha256={
                k: sha256(prepared / (k + ".nii.gz")) for k in ["T1_model", "T2_model"]
            },
            preprocessing_sha256=sha256(prepared / "preprocessing.json"),
        ),
    )
    context = candidates(labels, u, regions, support, affine)
    indices = np.flatnonzero(context["reason"])
    scores = np.full((len(indices), 3, 14), 0.01, dtype=np.float32)
    for row, reason in enumerate(context["reason"].ravel()[indices]):
        scores[row, :, np.flatnonzero(NAMED_IDS == (2 if reason == 1 else 6))[0]] = 0.9
    if len(scores):
        scores[0] = 0.05
    candidate = directory / "reason.nii.gz"
    save_native_labels(context["reason"], image, candidate)
    cache = directory / "scores"
    cache.mkdir()
    np.savez_compressed(
        cache / "scores.npz",
        flat_indices=indices,
        per_plane_scores=scores,
        label_ids=NAMED_IDS,
        shape=np.array(shape),
        affine=affine,
    )
    json_write(
        cache / "scores.json",
        dict(
            status="complete",
            MRI_sha256=sha256(paths["T1"]),
            candidate_sha256=sha256(candidate),
            preparation_sha256=sha256(prepared / "preprocessing.json"),
            scores_sha256=sha256(cache / "scores.npz"),
        ),
    )
    output = directory / "review"
    run(source, output, prepared=prepared, scores=cache, make_html=make_html)
    return output
