"""Physics, geometry, invalid-data and source-preservation regression checks."""

from pathlib import Path
import copy
import json
import os
import numpy as np
import nibabel as nib
import pytest
from uniform_tissue_workbench.core import forms_equal, json_write, sha256
from uniform_tissue_workbench.fem_materials import (
    read_materials,
    inspect_labels,
    physical_materials,
)
from uniform_tissue_workbench.fem_domain import check_montage, domain
from uniform_tissue_workbench.fem_mesh import (
    tetra_geometry,
    boundary_faces,
    components,
    orient_tets,
    write_inr,
)
from uniform_tissue_workbench.fem_solver import (
    prepare_boundaries,
    independent_check,
    write_problem,
)
from uniform_tissue_workbench.fem_exports import locate, save_field, export
from uniform_tissue_workbench.fem_benchmark import slab
from uniform_tissue_workbench.fem_workflow import _stage, verify


def image(values, affine=None):
    im = nib.Nifti1Image(values, np.eye(4) if affine is None else affine)
    im.header.set_xyzt_units("mm")
    im.set_qform(im.affine, 1)
    im.set_sform(im.affine, 1)
    return im


def material(source_id=1, name="Skin", brain=False, sigma=0.5):
    return dict(
        id=source_id,
        name=name,
        brain=brain,
        identity_confirmed=True,
        conductivity_S_per_m=sigma,
        basis="mathematical_fixture",
        source="Mathematical test fixture",
    )


def profile(rows=None):
    return dict(
        conductivity_unit="S/m",
        materials=rows or [material()],
        gel_conductivity_S_per_m=0.3,
        electrode_conductivity_S_per_m=100.0,
    )


def single_tet():
    return np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]), np.array(
        [[0, 1, 2, 3]]
    )


def test_noncontiguous_source_ids_have_reversible_dense_tags(tmp_path):
    p = tmp_path / "profile.json"
    json_write(p, profile([material(65000, "Brain", True), material(17, "Skin")]))
    definitions = physical_materials(read_materials(p), {17, 65000})
    assert [(r["source_id"], r["physical_tag"], r["brain"]) for r in definitions] == [
        (17, 1, False),
        (65000, 2, True),
    ]


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf"), True])
def test_bad_conductivity_rejected(value, tmp_path):
    p = tmp_path / "profile.json"
    data = profile()
    data["materials"][0]["conductivity_S_per_m"] = value
    p.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        read_materials(p)


def test_fractional_original_mri_is_valid():
    a = np.ones((4, 4, 4), np.uint8)
    result = inspect_labels(a, image(a.astype(np.float32) + 0.23), profile(), a)
    assert not result["flags"]


def test_unverified_lens_blocks_even_exploratory():
    p = read_materials()
    a = np.full((4, 4, 4), 13, np.uint8)
    with pytest.raises(ValueError, match="Unverified"):
        inspect_labels(a, image(a), p, a > 0, exploratory=True)


def test_proxy_and_unclassified_require_explicit_exploratory():
    a = np.ones((4, 4, 4), np.uint8)
    a[0] = 0
    p = profile()
    p["materials"][0]["basis"] = "assumed_proxy"
    with pytest.raises(ValueError, match="exploratory"):
        inspect_labels(a, image(a), p, np.ones_like(a))
    r = inspect_labels(a, image(a), p, np.ones_like(a), exploratory=True)
    assert r["unclassified_head_voxels"] == 16
    assert {f["code"] for f in r["flags"]} == {
        "conductivity_proxy",
        "unclassified_head_voxels_excluded_from_FEM",
    }


def test_unknown_labels_rejected():
    a = np.full((3, 3, 3), 2, np.uint8)
    with pytest.raises(ValueError, match="Unknown"):
        inspect_labels(a, image(a), profile())


def test_explicit_brain_membership_is_not_legacy_ids_one_two():
    rows = read_materials()["materials"]
    assert [r["id"] for r in rows if r["brain"]] == [6, 7, 8, 9]
    assert not any(r["brain"] for r in rows if r["id"] in [1, 2])


def montage():
    return dict(
        coordinate_system="RAS",
        length_unit="mm",
        current_unit="mA",
        electrodes=[
            dict(
                name="L",
                center_RAS_mm=[2, 10, 10],
                normal_RAS=[-1, 0, 0],
                radius_mm=4,
                gel_thickness_mm=2,
                electrode_thickness_mm=2,
                current_mA=1,
            ),
            dict(
                name="R",
                center_RAS_mm=[18, 10, 10],
                normal_RAS=[1, 0, 0],
                radius_mm=4,
                gel_thickness_mm=2,
                electrode_thickness_mm=2,
                current_mA=-1,
            ),
        ],
    )


@pytest.mark.parametrize(
    "mutation",
    [{"coordinate_system": "LPS"}, {"length_unit": "m"}, {"current_unit": "A"}],
)
def test_ambiguous_montage_units_rejected(mutation):
    m = montage()
    m.update(mutation)
    with pytest.raises(ValueError):
        check_montage(m)


def test_unbalanced_current_rejected():
    m = montage()
    m["electrodes"][1]["current_mA"] = -0.9
    with pytest.raises(ValueError, match="sum to zero"):
        check_montage(m)


def test_working_electrodes_never_overwrite_source(tmp_path):
    a = np.zeros((21, 21, 21), np.uint16)
    a[2:19, 2:19, 2:19] = 17
    before = a.copy()
    im = image(a.astype(np.float32) + 0.25)
    c = dict(image=im, labels=a, uniform=(a > 0).astype(np.uint8))
    p = profile([material(17)])
    v, aff, defs, pads, r = domain(c, p, montage(), tmp_path)
    np.testing.assert_array_equal(a, before)
    padding = np.array(r["padding_voxels"])
    s = tuple(slice(int(k), int(k) + n) for k, n in zip(padding, a.shape))
    assert np.all(v[s][a > 0] == 1)
    np.testing.assert_allclose(nib.affines.apply_affine(aff, padding), im.affine[:3, 3])
    assert r["native_label_changes_from_electrodes"] == 0
    assert len(defs) == 5 and {r["physical_tag"] for r in pads} == {4, 5}


def test_single_tet_geometry_and_orientation():
    n, t = single_tet()
    volume, gradient, _ = tetra_geometry(n, t)
    np.testing.assert_allclose(volume, [1 / 6])
    np.testing.assert_allclose(
        gradient[0], [[-1, -1, -1], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
    )
    inverted = t[:, [0, 2, 1, 3]]
    assert tetra_geometry(n, orient_tets(n, inverted))[2][0] > 0
    assert len(boundary_faces(t)[0]) == 4


def test_degenerate_and_nonmanifold_meshes_rejected():
    n, t = single_tet()
    with pytest.raises(ValueError, match="Repeated"):
        tetra_geometry(n, [[0, 0, 1, 2]])
    with pytest.raises(ValueError, match="Nonmanifold"):
        boundary_faces(np.tile(t, (3, 1)))


def test_disconnected_components_and_current_balance():
    n, t = single_tet()
    nodes = np.r_[n, n + 3]
    tets = np.r_[t, t + 4]
    labels, anchors = components(nodes, tets)
    assert len(anchors) == 2
    pads = [
        dict(name="L", physical_tag=1, current_mA=1),
        dict(name="R", physical_tag=2, current_mA=-1),
    ]
    with pytest.raises(ValueError, match="disconnected"):
        prepare_boundaries(nodes, tets, np.array([1, 2]), pads)


def test_containment_is_barycentric_and_never_extrapolates():
    n, t = single_tet()
    idx, w = locate([[0.1, 0.2, 0.3], [1, 1, 1], [0, 0, 0]], n, t)
    np.testing.assert_array_equal(idx, [0, -1, 0])
    np.testing.assert_allclose(w[0], [0.4, 0.1, 0.2, 0.3])
    assert np.isnan(w[1]).all()


def test_containment_handles_stretched_far_centroid_elements():
    # 24 nearer small tets must not prevent finding the containing long tet.
    n, t = single_tet()
    n = n * np.array([100, 1, 1])
    nodes = [n]
    tets = [t]
    for i in range(30):
        q = np.array(
            [
                [0.01, 2 + i * 0.01, 2],
                [0.02, 2 + i * 0.01, 2],
                [0.01, 2.005 + i * 0.01, 2],
                [0.01, 2 + i * 0.01, 2.005],
            ]
        )
        nodes.append(q)
        tets.append(t + 4 * (i + 1))
    idx, w = locate([[0.01, 0.01, 0.01]], np.concatenate(nodes), np.concatenate(tets))
    assert idx[0] == 0


def test_native_vector_nan_and_geometry_roundtrip(tmp_path):
    a = np.array([[-0.8, 0, 0, 10], [0, 1.2, 0, -5], [0, 0, 2, -7], [0, 0, 0, 1.0]])
    im = image(np.ones((3, 4, 5), np.float32), a)
    values = np.full(im.shape + (3,), np.nan, np.float32)
    values[1, 2, 3] = [2, 3, 4]
    target = tmp_path / "vector.nii.gz"
    save_field(values, im, target, description="RAS V/m", vector=True)
    out = nib.load(target)
    assert forms_equal(out, im) and out.shape == (3, 4, 5, 1, 3)
    assert out.header.get_intent()[0] == "vector"
    np.testing.assert_array_equal(np.asarray(out.dataobj)[1, 2, 3, 0], [2, 3, 4])
    assert np.isnan(np.asarray(out.dataobj)[0]).all()


def test_analytical_solution_satisfies_independent_assembly():
    n, t, tags = slab(1)
    sigma = np.array([0.05 + 0.02 * k for k in range(1, 16)])
    mats = [
        dict(physical_tag=k, conductivity_S_per_m=sigma[k - 1]) for k in range(1, 16)
    ]
    pads = [
        dict(
            name="A",
            physical_tag=1,
            current_mA=1,
            boundary_plane=dict(normal=[1, 0, 0], offset_m=0),
        ),
        dict(
            name="B",
            physical_tag=15,
            current_mA=-1,
            boundary_plane=dict(normal=[1, 0, 0], offset_m=0.045),
        ),
    ]
    _, anchors, force, _, _ = prepare_boundaries(n, t, tags, pads)
    layer = np.minimum(np.rint(n[:, 0] / 0.003).astype(int), 14)
    slopes = -2.5 / sigma
    v = np.r_[0, np.cumsum(0.003 * slopes)]
    potential = v[layer] + slopes[layer] * (n[:, 0] - layer * 0.003)
    e, j, r = independent_check(n, t, tags, mats, potential, force, anchors)
    np.testing.assert_allclose(e[:, 0], 2.5 / sigma[tags - 1], rtol=1e-12)
    np.testing.assert_allclose(j[:, 0], 2.5, rtol=1e-12)
    assert r["numerical_checks_passed"]
    with pytest.raises(RuntimeError, match="Independent"):
        independent_check(n, t, tags, mats, np.zeros_like(potential), force, anchors)


def test_getdp_support_includes_current_boundary_nodes(tmp_path):
    path = tmp_path / "model.pro"
    write_problem(
        path,
        [dict(physical_tag=17, conductivity_S_per_m=0.2)],
        [dict(source_boundary_tag=10000, inward_current_density_A_per_m2=1)],
    )
    text = path.read_text()
    assert (
        "Support AllDomain" in text and "AllDomain = Region[{Domain,Source0}]" in text
    )
    assert "sigma[Region[17]]" in text


def test_inr_is_x_fast_and_spacing_is_explicit(tmp_path):
    v = np.arange(27, dtype=np.uint8).reshape(3, 3, 3)
    p = tmp_path / "v.inr"
    write_inr(p, v, [1, 2, 3])
    data = p.read_bytes()
    assert len(data) == 256 + 27
    assert b"VX=1\nVY=2\nVZ=3\n" in data[:256]
    assert data[256:] == v.tobytes(order="F")


def test_stage_reuse_checks_hashes_and_failures_remain_diagnostic(tmp_path):
    def create(p):
        (p / "result").write_text("valid")

    first = _stage(tmp_path, "mesh", "same", create, None)
    assert _stage(tmp_path, "mesh", "same", lambda _: 1 / 0, None) == first
    (tmp_path / "mesh/result").write_text("changed")
    with pytest.raises(ValueError, match="Changed"):
        _stage(tmp_path, "mesh", "same", create, None)
    with pytest.raises(ZeroDivisionError):
        _stage(tmp_path, "bad", "same", lambda _: 1 / 0, None)
    assert list(tmp_path.glob(".pending-bad-*/failure.json"))


def test_simulation_verification_refuses_changed_outputs(tmp_path):
    (tmp_path / "field").write_text("data")
    json_write(
        tmp_path / "simulation.json",
        dict(
            status="complete",
            numerical_checks_passed=True,
            sha256={"field": sha256(tmp_path / "field")},
        ),
    )
    assert verify(tmp_path)["numerical_checks_passed"]
    (tmp_path / "field").write_text("corrupt")
    with pytest.raises(ValueError, match="Changed"):
        verify(tmp_path)


@pytest.mark.skipif(
    not os.environ.get("FEM_TEST_CACHE"),
    reason="Set FEM_TEST_CACHE to separately verified binaries",
)
def test_real_pinned_getdp_15_materials(tmp_path):
    from uniform_tissue_workbench.fem_backend import doctor
    from uniform_tissue_workbench.fem_benchmark import run

    backend = doctor(os.environ["FEM_TEST_CACHE"])
    r = run(backend["binaries"]["getdp"]["path"], tmp_path / "slab")
    assert r["passed"] and r["relative_E_error"] < 1e-8


def test_native_sampling_matches_15_layer_exact_fields(tmp_path):
    n, t, tags = slab(2)
    sigmas = np.array([0.05 + 0.02 * k for k in range(1, 16)])
    slopes = -2.5 / sigmas
    interfaces = np.r_[0, np.cumsum(0.003 * slopes)]
    layer = np.minimum(np.floor((n[:, 0] + 1e-12) / 0.003).astype(int), 14)
    v = interfaces[layer] + slopes[layer] * (n[:, 0] - layer * 0.003)
    volumes, gradient, _ = tetra_geometry(n, t)
    e = -np.einsum("mi,mij->mj", v[t], gradient)
    j = sigmas[tags - 1, None] * e
    labels = (
        np.broadcast_to((np.arange(45) // 3 + 1)[:, None, None], (45, 3, 3))
        .copy()
        .astype(np.uint8)
    )
    im = image(labels.astype(np.float32) + 0.37, np.diag([1.0, 10.0, 10.0, 1.0]))
    before = labels.copy()
    definitions = [
        dict(
            material(k, "Layer_" + str(k), brain=(k == 6), sigma=sigmas[k - 1]),
            physical_tag=k,
            source_id=k,
            kind="tissue",
        )
        for k in range(1, 16)
    ]
    report = export(
        dict(image=im, labels=labels, paths={}),
        n,
        t,
        tags,
        v,
        e,
        j,
        definitions,
        tmp_path,
    )
    assert report["field_coverage_fraction"] == 1
    assert report["brain_source_ids"] == [6]
    electric = np.asarray(nib.load(tmp_path / "E_RAS_V_per_m.nii.gz").dataobj)
    np.testing.assert_allclose(
        electric[:, 1, 1, 0, 0], 2.5 / sigmas[labels[:, 1, 1] - 1], rtol=1e-7
    )
    np.testing.assert_array_equal(labels, before)
    for r in report["tissues"]:
        assert r["field_coverage_fraction"] == 1


@pytest.mark.skipif(
    not os.environ.get("FEM_TEST_CACHE"),
    reason="Set FEM_TEST_CACHE to separately verified binaries",
)
def test_real_cgal_anisotropic_reflected_voxel_centres(tmp_path):
    from uniform_tissue_workbench.fem_backend import doctor
    from uniform_tissue_workbench.fem_mesh import generate_mesh

    backend = doctor(os.environ["FEM_TEST_CACHE"])
    v = np.zeros((24, 20, 18), np.uint8)
    v[3:20, 3:17, 3:15] = 1
    a = np.diag([-1.0, 1.5, 2.0, 1.0])
    a[:3, 3] = [30, -10, 50]
    n, t, k, r = generate_mesh(
        v,
        a,
        backend["binaries"]["cgalmesh"]["path"],
        tmp_path / "mesh",
        facet_mm=2,
        cell_mm=3,
        distance_mm=0.15,
    )
    np.testing.assert_allclose(n.min(0) * 1000, [10.5, -6.25, 55], atol=0.2)
    np.testing.assert_allclose(n.max(0) * 1000, [27.5, 14.75, 79], atol=0.2)
    assert abs(r["volume_m3_by_tag"]["1"] * 1e9 / (17 * 14 * 12 * 3) - 1) < 0.02
    assert tetra_geometry(n, t)[2].min() > 0


def test_compact_review_is_checksummed_and_preserves_master_choice(tmp_path):
    from uniform_tissue_workbench.fem_portable import (
        export as compact,
        verify as verify_compact,
    )

    source = tmp_path / "full"
    source.mkdir()
    (source / "native").mkdir()
    (source / "solve").mkdir()
    (source / "native/field.txt").write_text("native test fixture")
    (source / "native/.temporary").write_text("transient test fixture")
    (source / "solve/fields.npz").write_bytes(b"master test fixture")
    hashes = {
        p.relative_to(source).as_posix(): sha256(p)
        for p in source.rglob("*")
        if p.is_file()
    }
    m = dict(
        status="complete",
        software_version="0.17.0",
        case_name="Fixture",
        present_tissue_count=15,
        numerical_checks_passed=True,
        flags=[],
        native_fields={"field_coverage_fraction": 1},
        sha256=hashes,
    )
    json_write(source / "simulation.json", m)
    full = compact(source, tmp_path / "compact")
    assert (
        full["master_mesh_fields_included"]
        and (tmp_path / "compact/solve/fields.npz").exists()
    )
    assert not (tmp_path / "compact/native/.temporary").exists()
    assert (tmp_path / "compact/provenance/AUTO_UNIFORM_LICENSE.txt").is_file()
    assert (tmp_path / "compact/provenance/UNIFORM_COMPONENT_LICENSE.txt").is_file()
    native = compact(source, tmp_path / "native_only", native_only=True)
    assert (
        native["native_only"]
        and not (tmp_path / "native_only/solve/fields.npz").exists()
    )
    assert verify_compact(tmp_path / "native_only")["numerical_checks_passed"]
    (tmp_path / "native_only/native/field.txt").write_text("changed")
    with pytest.raises(ValueError, match="Changed"):
        verify_compact(tmp_path / "native_only")


def test_compact_review_rejects_escaping_paths(tmp_path):
    from uniform_tissue_workbench.fem_portable import verify as verify_compact

    (tmp_path / "outside").write_text("test")
    inside = tmp_path / "inside"
    inside.mkdir()
    json_write(
        inside / "fem_review.json",
        dict(
            status="complete",
            numerical_checks_passed=True,
            sha256={"../outside": sha256(tmp_path / "outside")},
        ),
    )
    with pytest.raises(ValueError, match="Changed"):
        verify_compact(inside)


def test_stale_solver_and_mesh_files_cannot_be_reused(tmp_path):
    from uniform_tissue_workbench.fem_solver import solve
    from uniform_tissue_workbench.fem_mesh import generate_mesh

    (tmp_path / "potential.txt").write_text("old solution")
    n, t = single_tet()
    with pytest.raises(FileExistsError, match="fresh solve"):
        solve(n, t, np.array([1]), [], [], "unused", tmp_path)
    (tmp_path / "domain.mesh").write_text("old mesh")
    with pytest.raises(FileExistsError, match="fresh mesh"):
        generate_mesh(np.ones((3, 3, 3), np.uint8), np.eye(4), "unused", tmp_path)


def test_source_volume_outside_verified_manifest_is_blocked(tmp_path):
    from uniform_tissue_workbench.fem_domain import load_case

    json_write(
        tmp_path / "review.json",
        dict(status="complete", volumes={"T1": "../outside.nii.gz"}, sha256={}),
    )
    with pytest.raises(ValueError, match="verified case manifest"):
        load_case(tmp_path)


def test_derived_field_display_calibration_is_not_copied_from_mri(tmp_path):
    im = image(np.ones((3, 3, 3), np.float32))
    im.header["cal_max"] = 2000
    values = np.ones(im.shape, np.float32)
    values[0, 0, 0] = -2
    save_field(values, im, tmp_path / "field.nii.gz", description="V/m")
    out = nib.load(tmp_path / "field.nii.gz")
    assert float(out.header["cal_min"]) == -2 and float(out.header["cal_max"]) == 1
    assert float(im.header["cal_max"]) == 2000


@pytest.mark.skipif(
    not os.environ.get("FEM_TEST_CACHE"),
    reason="Set FEM_TEST_CACHE to separately verified binaries",
)
def test_real_getdp_sparse_material_tags_ignore_dictionary_order(tmp_path):
    from uniform_tissue_workbench.fem_backend import doctor
    from uniform_tissue_workbench.fem_solver import solve

    backend = doctor(os.environ["FEM_TEST_CACHE"])
    n, t, logical = slab(1)
    sparse = logical * 13 + 7
    materials = [
        dict(physical_tag=k * 13 + 7, conductivity_S_per_m=0.05 + 0.02 * k)
        for k in range(15, 0, -1)
    ]
    pads = [
        dict(
            name="A",
            physical_tag=20,
            current_mA=1,
            boundary_plane=dict(normal=[1, 0, 0], offset_m=0),
        ),
        dict(
            name="B",
            physical_tag=202,
            current_mA=-1,
            boundary_plane=dict(normal=[1, 0, 0], offset_m=0.045),
        ),
    ]
    v, e, j, r = solve(
        n,
        t,
        sparse,
        materials,
        pads,
        backend["binaries"]["getdp"]["path"],
        tmp_path / "solve",
    )
    np.testing.assert_allclose(e[:, 0], 2.5 / (0.05 + 0.02 * logical), rtol=1e-8)
    np.testing.assert_allclose(j[:, 0], 2.5, rtol=1e-8)
    assert r["numerical_checks_passed"]


def test_changed_same_size_backend_is_rejected_before_execution(tmp_path, monkeypatch):
    import uniform_tissue_workbench.fem_backend as backend

    (tmp_path / "getdp").write_bytes(b"good")
    (tmp_path / "cgalmesh").write_bytes(b"evil")
    expected = sha256(tmp_path / "getdp")
    monkeypatch.setattr(
        backend,
        "REGISTRY",
        {
            "getdp_binary": {"size": 4, "sha256": expected},
            "cgalmesh": {"size": 4, "sha256": expected},
        },
    )
    with pytest.raises(ValueError, match="changed FEM executable"):
        backend.verify(tmp_path)


def test_backend_cannot_follow_an_executable_outside_cache(tmp_path):
    from uniform_tissue_workbench.fem_backend import verify as verify_backend

    outside = tmp_path / "outside"
    outside.write_bytes(b"test")
    root = tmp_path / "cache"
    root.mkdir()
    (root / "cgalmesh").symlink_to(outside)
    with pytest.raises(ValueError, match="changed FEM executable"):
        verify_backend(root)


def test_native_fifteen_material_import_is_immutable_and_verified(tmp_path):
    from uniform_tissue_workbench.fem_import import run as import_inputs
    from uniform_tissue_workbench.fem_workflow import preflight

    labels = (
        np.broadcast_to((np.arange(45) // 3 + 1)[:, None, None], (45, 3, 3))
        .copy()
        .astype(np.uint8)
    )
    for key, values in [
        ("T1", labels.astype(np.float32) + 0.25),
        ("tissues", labels),
        ("Uniform", np.ones_like(labels)),
    ]:
        nib.save(image(values), tmp_path / (key + ".nii.gz"))
    files = {key: tmp_path / (key + ".nii.gz") for key in ["T1", "tissues", "Uniform"]}
    before = {k: sha256(p) for k, p in files.items()}
    materials = tmp_path / "input_materials.json"
    json_write(
        materials,
        profile([material(k, "Layer_" + str(k), brain=(k == 6)) for k in range(1, 16)]),
    )
    import_inputs(
        files["T1"],
        files["tissues"],
        files["Uniform"],
        tmp_path / "imported",
        materials=materials,
    )
    r = preflight(tmp_path / "imported", tmp_path / "imported/materials.json")
    assert r["present_tissues"] == 15 and r["strict_simulation_ready"]
    assert {k: sha256(p) for k, p in files.items()} == before
    for key in files:
        assert sha256(tmp_path / "imported/volumes" / files[key].name) == before[key]
