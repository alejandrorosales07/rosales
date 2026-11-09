"""Create small mathematical native-UI fixtures without model weights or MRI.

The output directory must be new. These phantoms test engineering contracts,
never anatomical accuracy or electrical-treatment predictions.
"""

from pathlib import Path
import argparse
import json
import sys
import nibabel as nib
import numpy as np
from uniform_tissue_workbench import desktop_api
from uniform_tissue_workbench.core import save_native_labels, sha256

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "software/tests"))
from anatomy_case_factory import make_case
from grace_case_factory import make_grace_case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output.expanduser().absolute()
    out.mkdir(parents=True, exist_ok=False)
    make_case(out / "synthetic", make_html=True)
    grace = make_grace_case(out / "grace_synthetic")
    locations = dict(
        case=out / "synthetic/review", grace_case=grace, fields=out / "fields"
    )
    for key, case in [("synthetic", locations["case"]), ("GRACE", grace)]:
        cache = out / "descriptors" / key
        cache.mkdir(parents=True)
        desktop_api.inspect(case, cache / "desktop.json")
    fields = locations["fields"]
    fields.mkdir()
    mri = locations["case"] / "source/T1.nii.gz"
    reference = nib.load(mri)
    for name, value in [("E", 5.0), ("sigma", 0.2), ("J_lesion", 0.5)]:
        image = nib.Nifti2Image(
            np.full(reference.shape, value, np.float64), reference.affine
        )
        image.header.set_xyzt_units("mm")
        image.set_qform(reference.affine, 1)
        image.set_sform(reference.affine, 1)
        nib.save(image, fields / (name + ".nii.gz"))
    save_native_labels(
        np.zeros(reference.shape, np.uint8), reference, fields / "exclude.nii.gz"
    )
    provenance = dict(
        MRI_sha256=sha256(mri),
        montage_sha256="b" * 64,
        electrode_geometry_sha256="c" * 64,
        boundary_conditions_sha256="d" * 64,
        solver="mathematical fixture only",
        solver_version="1",
    )
    density = dict(
        format="auto-uniform-current-density-v1",
        electric_field_units="V/m",
        conductivity_units="S/m",
        components="magnitude",
        **provenance,
    )
    pair = dict(
        format="auto-uniform-field-pair-v1",
        quantity="current_density",
        units="A/m^2",
        comparison_assumption="lesion_model_only",
        vector_basis="RAS",
        nonlesion=provenance,
        lesion=provenance,
    )
    for name, data in [("density", density), ("pair", pair)]:
        (fields / (name + ".json")).write_text(json.dumps(data, indent=2) + "\n")
    result = dict(
        status="created",
        mathematical_fixtures_not_neural_or_anatomical_evidence=True,
        locations={k: str(v) for k, v in locations.items()},
    )
    (out / "fixtures.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
