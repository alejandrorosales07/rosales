"""Explicit source IDs and SI conductivities, including unresolved identities."""

from pathlib import Path
import json, math, re
import numpy as np
from .core import validate_image


def read_materials(path=None):
    d = json.loads(
        Path(path or Path(__file__).with_name("fem_materials.json")).read_text()
    )
    if d.get("conductivity_unit") != "S/m":
        raise ValueError("Explicit S/m conductivity units required")
    rows = d.get("materials", [])
    seen = set()
    names = set()
    if not 1 <= len(rows) <= 190:
        raise ValueError("Declare 1 to 190 tissue materials")
    for r in rows:
        k = r.get("id")
        name = r.get("name")
        s = r.get("conductivity_S_per_m")
        if type(k) is not int or not 1 <= k <= 65535 or k in seen:
            raise ValueError("Unique positive source tissue IDs required")
        if (
            not isinstance(name, str)
            or not re.fullmatch("[A-Za-z][A-Za-z0-9_]*", name)
            or name in names
        ):
            raise ValueError("Unique ASCII material names required")
        if (
            type(r.get("brain")) is not bool
            or type(r.get("identity_confirmed")) is not bool
        ):
            raise ValueError(
                "Explicit brain membership and identity confirmation required"
            )
        if s is not None and (
            isinstance(s, bool)
            or not isinstance(s, (int, float))
            or not math.isfinite(s)
            or s <= 0
        ):
            raise ValueError("Finite positive scalar conductivity required")
        if (
            r.get("basis")
            not in ["literature", "assumed_proxy", "mathematical_fixture", "unverified"]
            or not isinstance(r.get("source"), str)
            or not r["source"].strip()
        ):
            raise ValueError("Conductivity basis and provenance required")
        seen.add(k)
        names.add(name)
    for k in ["gel", "electrode"]:
        s = d.get(k + "_conductivity_S_per_m")
        if (
            isinstance(s, bool)
            or not isinstance(s, (int, float))
            or not math.isfinite(s)
            or s <= 0
        ):
            raise ValueError("Positive " + k + " conductivity required")
    return dict(d, materials=sorted(rows, key=lambda r: r["id"]))


def inspect_labels(values, image, materials, uniform=None, *, exploratory=False):
    validate_image(image)
    a = np.asarray(values)
    if (
        a.shape != image.shape
        or not np.isfinite(a).all()
        or np.any(a != np.rint(a))
        or a.min() < 0
    ):
        raise ValueError("Integer labels on the declared MRI grid required")
    definitions = {r["id"]: r for r in materials["materials"]}
    ids, n = np.unique(a, return_counts=True)
    counts = {int(k): int(v) for k, v in zip(ids, n)}
    if not np.any(a):
        raise ValueError("Empty segmentation")
    if set(counts) - {0} - set(definitions):
        raise ValueError("Unknown source tissue IDs")
    flags = []
    for k in sorted(set(counts) - {0}):
        r = definitions[k]
        if (
            not r["identity_confirmed"]
            or r["conductivity_S_per_m"] is None
            or r["basis"] == "unverified"
        ):
            raise ValueError(
                "Unverified or missing material definition for source ID " + str(k)
            )
        if r["basis"] == "assumed_proxy":
            flags.append(
                dict(
                    code="conductivity_proxy", id=k, name=r["name"], source=r["source"]
                )
            )
    unassigned = outside = 0
    if uniform is not None:
        u = np.asarray(uniform)
        if u.shape != a.shape or not np.isin(u, [0, 1]).all() or not u.any():
            raise ValueError("Nonempty binary native Uniform required")
        unassigned = int(np.count_nonzero((u > 0) & (a == 0)))
        outside = int(np.count_nonzero((u == 0) & (a > 0)))
        if unassigned:
            flags.append(
                dict(
                    code="unclassified_head_voxels_excluded_from_FEM",
                    voxels=unassigned,
                    interpretation="Excluded insulating voids are a computational assumption, not an anatomical air classification",
                )
            )
        if outside:
            flags.append(
                dict(
                    code="tissue_predictions_outside_Uniform",
                    voxels=outside,
                    source_tissues_retained=True,
                )
            )
    else:
        flags.append(dict(code="head_envelope_not_supplied"))
    if flags and not exploratory:
        raise ValueError(
            "Research assumptions require --exploratory; inspect conductivity and unclassified-head flags"
        )
    ml = abs(np.linalg.det(image.affine[:3, :3])) / 1000
    return dict(
        status="exploratory" if flags else "inputs_checked",
        flags=flags,
        source_tissue_counts=counts,
        unclassified_head_voxels=unassigned,
        unclassified_head_volume_ml=unassigned * ml,
        tissue_voxels_outside_Uniform=outside,
        source_labels_changed=False,
        zero_label_policy="excluded domain with natural zero normal current",
        anatomical_accuracy_established=False,
        clinical_validation=False,
        brain_source_ids=[r["id"] for r in materials["materials"] if r["brain"]],
    )


def physical_materials(materials, present_ids):
    rows = []
    for r in materials["materials"]:
        if r["id"] in present_ids:
            rows.append(
                dict(r, physical_tag=len(rows) + 1, kind="tissue", source_id=r["id"])
            )
    return rows
