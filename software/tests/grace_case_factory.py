"""Mathematical GRACE-schema contract fixture, not neural accuracy evidence."""

from pathlib import Path
import numpy as np, nibabel as nib
from uniform_tissue_workbench.models import MODEL
from uniform_tissue_workbench.build import build_case, PACKAGE
from uniform_tissue_workbench.core import save_native_labels, sha256, json_write


def make_grace_case(directory):
    directory = Path(directory)
    directory.mkdir(parents=True)
    grid = np.indices((16, 17, 18))
    values = (50 + grid.sum(axis=0)).astype(np.float32)
    image = nib.Nifti2Image(values, np.diag([-1.1, 0.9, 1.4, 1.0]))
    image.header.set_xyzt_units("mm")
    image.set_qform(image.affine, 1)
    image.set_sform(image.affine, 1)
    mri = directory / "MRI.nii.gz"
    nib.save(image, mri)
    labels = np.zeros(image.shape, np.uint8)
    labels[2:-2, 2:-2, 2:-2] = 1
    labels[5:10, 5:10, 5:10] = 2
    tissue = directory / "labels.nii.gz"
    save_native_labels(labels, image, tissue)
    uniform = directory / "Uniform.nii.gz"
    save_native_labels(np.ones(image.shape, np.uint8), image, uniform)
    root = directory / "GRACE_prediction"
    build_case(
        mri,
        tissue,
        root / "review_case",
        uniform_path=uniform,
        schema_path=PACKAGE / "grace11_labels.json",
        case_name="Mathematical_GRACE_contract",
        make_preview=False,
        label_role="prediction",
        label_provenance=dict(
            model="GRACE contract fixture",
            model_id=MODEL["id"],
            mathematical_fixture_not_neural_inference=True,
        ),
    )
    record = dict(
        status="complete",
        model=MODEL,
        case_name="Mathematical_GRACE_contract",
        software_version="test",
        mathematical_fixture_not_neural_inference=True,
        sha256={
            p.relative_to(root).as_posix(): sha256(p)
            for p in root.rglob("*")
            if p.is_file()
        },
    )
    json_write(root / "prediction.json", record)
    return root
