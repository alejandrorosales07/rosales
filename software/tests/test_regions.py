from pathlib import Path
from types import SimpleNamespace
import contextlib, csv, io, json, os, shutil, sys, tempfile, unittest
from unittest.mock import patch
import nibabel as nib
import numpy as np
from uniform_tissue_workbench.region_metrics import (
    SCHEMA,
    checked_labels,
    checked_rigid,
    map_labels,
    region_volumes,
    wm_cortical_territories,
    tissue_region_quality,
    lesion_locations,
    write_region_reports,
)


def image(values, affine=None):
    affine = np.eye(4) if affine is None else affine
    result = nib.Nifti1Image(values, affine)
    result.header.set_xyzt_units("mm")
    result.set_qform(affine, 1)
    result.set_sform(affine, 1)
    return result


class RegionMeasurements(unittest.TestCase):
    def test_schema_has_95_unique_regions_and_standard_hemisphere_ids(self):
        self.assertEqual(len(SCHEMA["labels"]), 95)
        ids = {r["id"]: r for r in SCHEMA["labels"]}
        self.assertEqual(ids[1028]["name"], "ctx-lh-superiorfrontal")
        self.assertEqual(ids[2028]["hemisphere"], "right")
        self.assertEqual(ids[77]["kind"], "T1_hypointensity")

    def test_native_rotated_anisotropic_volumes_and_bilateral_difference(self):
        a = np.zeros((7, 8, 9), np.uint16)
        a[1:3, 1:3, 1:3] = 2
        a[4, 1:3, 1:3] = 41
        affine = np.array(
            [[0, -2, 0, 10], [1.5, 0, 0, -20], [0, 0, 3, 5], [0, 0, 0, 1.0]]
        )
        im = image(a, affine)
        r = region_volumes(a, im)
        rows = {v["id"]: v for v in r["regions"]}
        self.assertAlmostEqual(rows[2]["volume_ml"], 0.072)
        self.assertAlmostEqual(rows[41]["volume_ml"], 0.036)
        pair = next(v for v in r["bilateral"] if v["left_id"] == 2)
        self.assertAlmostEqual(pair["asymmetry_percent"], 200 / 3)
        point = nib.affines.apply_affine(
            np.linalg.inv(im.affine), rows[2]["review_point_RAS_mm"]
        )
        self.assertEqual(a[tuple(np.rint(point).astype(int))], 2)
        absent = rows[17]
        self.assertEqual(absent["volume_ml"], 0.0)
        self.assertIsNone(absent["review_point_RAS_mm"])
        self.assertFalse(r["summary"]["intracranial_volume_estimated"])

    def test_unknown_or_fractional_region_values_rejected(self):
        a = np.zeros((5, 5, 5), np.float32)
        im = image(a)
        for value in [0.5, 65535, np.nan]:
            a[1, 1, 1] = value
            with self.assertRaises(ValueError):
                checked_labels(a, im)

    def test_label_mapping_transform_direction_and_zero_exterior(self):
        a = np.zeros((7, 8, 9), np.uint16)
        a[2, 3, 4] = 17
        source = image(a)
        transform = np.eye(4)
        transform[0, 3] = 2
        target = image(np.zeros((12, 8, 9), np.uint8))
        mapped, audit = map_labels(a, source, target, transform)
        self.assertEqual(mapped[4, 3, 4], 17)
        self.assertEqual(np.count_nonzero(mapped), 1)
        self.assertEqual(mapped[0, 3, 4], 0)
        np.testing.assert_allclose(
            audit["target_IJK_to_source_IJK"], np.linalg.inv(transform)
        )

    def test_improper_or_nonrigid_transform_rejected(self):
        for rotation in [np.diag([-1, 1, 1]), np.diag([2, 1, 1])]:
            transform = np.eye(4)
            transform[:3, :3] = rotation
            with self.assertRaises(ValueError):
                checked_rigid(transform)

    def test_nearest_cortex_stays_in_original_same_hemisphere_WM(self):
        a = np.zeros((9, 7, 7), np.uint16)
        a[0, 3, 3] = 1002
        a[8, 3, 3] = 2002
        a[7, 3, 3] = 2
        a[1, 3, 3] = 41
        before = a.copy()
        out, audit = wm_cortical_territories(a, image(a))
        self.assertEqual(out[7, 3, 3], 1002)
        self.assertEqual(out[1, 3, 3], 2002)
        self.assertEqual(np.count_nonzero(out), 2)
        np.testing.assert_array_equal(a, before)
        self.assertFalse(audit["anatomical_tract_labels"])

    def test_missing_cortex_does_not_borrow_other_hemisphere(self):
        a = np.zeros((9, 7, 7), np.uint16)
        a[8, 3, 3] = 2002
        a[7, 3, 3] = 2
        out, audit = wm_cortical_territories(a, image(a))
        self.assertEqual(out[7, 3, 3], 0)
        self.assertIn("left", audit["missing_cortical_hemispheres"])

    def test_scalp_leakage_is_flagged_without_relabelling(self):
        shape = (10, 10, 10)
        regions = np.zeros(shape, np.uint16)
        regions[4, 4, 4] = 2
        support = np.zeros(shape, np.uint8)
        support[2:8, 2:8, 2:8] = 1
        tissues = np.zeros(shape, np.uint8)
        tissues[0, 0, 0] = 6
        tissues[4, 4, 4] = 6
        before = tissues.copy()
        report, mask = tissue_region_quality(
            tissues, regions, support, np.ones(shape, np.uint8), image(regions), 1.0
        )
        self.assertEqual(report["brain_tissue_voxels_beyond_margin"], 1)
        self.assertEqual(mask[0, 0, 0], 1)
        self.assertEqual(mask[4, 4, 4], 0)
        self.assertEqual(report["review_point_RAS_mm"], [0.0, 0.0, 0.0])
        self.assertFalse(report["tissue_voxels_relabelled"])
        np.testing.assert_array_equal(tissues, before)


class LesionLocationMeasurements(unittest.TestCase):
    def setUp(self):
        self.regions = np.zeros((8, 8, 8), np.uint16)
        self.regions[1, 2, 2] = 4
        self.regions[2, 2, 2] = 2
        self.regions[4, 2, 2] = 41
        self.t1 = image(self.regions)
        self.flair = image(np.zeros((12, 8, 8), np.float32))
        self.transform = np.eye(4)
        self.transform[0, 3] = 2

    def test_native_totals_and_unassigned_lesions_are_preserved(self):
        mask = np.zeros(self.flair.shape, np.uint8)
        mask[4, 2, 2] = mask[0, 0, 0] = 1
        before = mask.copy()
        r, mapped, bands = lesion_locations(
            mask,
            self.flair,
            self.regions,
            self.t1,
            self.transform,
            ventricle_distance_mm=2.0,
        )
        counts = {v["id"]: v["voxels"] for v in r["regions"]}
        self.assertEqual(counts, {0: 1, 2: 1})
        self.assertEqual(r["native_lesion_voxels"], 2)
        self.assertAlmostEqual(r["native_lesion_volume_ml"], 0.002)
        self.assertEqual(bands[4, 2, 2], 1)
        self.assertEqual(bands[0, 0, 0], 2)
        self.assertEqual(r["lateral_ventricle_distance"]["within_band_voxels"], 1)
        self.assertEqual(r["lateral_ventricle_distance"]["beyond_band_voxels"], 1)
        self.assertEqual(mapped[4, 2, 2], 2)
        np.testing.assert_array_equal(mask, before)
        self.assertFalse(r["lesions_clipped_to_WM"])

    def test_distance_is_physical_not_voxel_index_distance(self):
        a = np.zeros((8, 8, 8), np.uint16)
        a[2, 2, 2] = 4
        affine = np.diag([2.0, 3.0, 4.0, 1.0])
        t1 = image(a, affine)
        mask = np.zeros(a.shape, np.uint8)
        mask[3, 2, 2] = 1
        r, _, _ = lesion_locations(
            mask, t1, a, t1, np.eye(4), ventricle_distance_mm=1.9
        )
        self.assertEqual(r["lateral_ventricle_distance"]["minimum_mm"], 2.0)
        self.assertEqual(r["lateral_ventricle_distance"]["within_band_voxels"], 0)
        self.assertAlmostEqual(r["native_lesion_volume_ml"], 0.024)

    def test_NIfTI2_label_mapping_preserves_precision_at_half_voxel_boundary(self):
        a = np.zeros((7, 7, 7), np.uint16)
        a[0, 3, 3] = 2
        a[1, 3, 3] = 17
        a[3, 3, 3] = 4
        affine = np.eye(4)
        affine[0, 3] = 10.123456789
        t1 = nib.Nifti2Image(np.full(a.shape, 0.123456789), affine)
        t1.header.set_xyzt_units("mm")
        t1.set_qform(affine, 1)
        t1.set_sform(affine, 1)
        target = affine.copy()
        target[0, 3] += 0.50000001
        flair = nib.Nifti2Image(np.zeros(a.shape), target)
        flair.header.set_xyzt_units("mm")
        flair.set_qform(target, 1)
        flair.set_sform(target, 1)
        mask = np.zeros(a.shape, np.uint8)
        mask[0, 3, 3] = 1
        result, mapped, _ = lesion_locations(mask, flair, a, t1, np.eye(4))
        self.assertEqual(mapped[0, 3, 3], 17)
        self.assertEqual(result["regions"][0]["id"], 17)
        np.testing.assert_array_equal(
            result["region_mapping"]["target_IJK_to_source_IJK"],
            np.linalg.inv(affine) @ target,
        )

    def test_empty_lesion_mask_is_measured_zero_and_does_not_fail(self):
        r, _, bands = lesion_locations(
            np.zeros(self.flair.shape, np.uint8),
            self.flair,
            self.regions,
            self.t1,
            self.transform,
        )
        self.assertEqual(r["native_lesion_voxels"], 0)
        self.assertEqual(r["clusters"], [])
        self.assertEqual(r["status"], "measured")
        self.assertFalse(bands.any())

    def test_no_ventricles_is_unavailable_not_zero_distance(self):
        a = self.regions.copy()
        a[a == 4] = 0
        mask = np.zeros(self.flair.shape, np.uint8)
        mask[4, 2, 2] = 1
        r, _, bands = lesion_locations(mask, self.flair, a, self.t1, self.transform)
        self.assertEqual(
            r["lateral_ventricle_distance"]["status"], "ventricles_unavailable"
        )
        self.assertIsNone(r["lateral_ventricle_distance"]["within_band_volume_ml"])
        self.assertEqual(bands[4, 2, 2], 3)

    def test_bad_masks_and_distance_settings_fail(self):
        for mask in [np.ones(self.flair.shape) * 2, np.zeros((4, 4, 4))]:
            with self.assertRaises(ValueError):
                lesion_locations(
                    mask, self.flair, self.regions, self.t1, self.transform
                )
        with self.assertRaises(ValueError):
            lesion_locations(
                np.zeros(self.flair.shape),
                self.flair,
                self.regions,
                self.t1,
                self.transform,
                ventricle_distance_mm=0,
            )

    def test_many_small_clusters_conserve_voxels_and_export_both_review_spaces(self):
        from scipy import ndimage as ndi

        a = np.full((25, 25, 25), 2, np.uint16)
        a[0, 0, 0] = 4
        t1 = image(a)
        mask = np.zeros(a.shape, np.uint8)
        mask[2::3, 2::3, 2::3] = 1
        mask[2, 2, 3] = 1
        result, _, _ = lesion_locations(mask, t1, a, t1, np.eye(4))
        components, count = ndi.label(mask, ndi.generate_binary_structure(3, 3))
        self.assertEqual(len(result["clusters"]), count)
        self.assertEqual(sum(r["voxels"] for r in result["clusters"]), int(mask.sum()))
        for row in result["clusters"]:
            point = tuple(np.rint(row["review_point_T1_RAS_mm"]).astype(int))
            self.assertEqual(components[point], row["cluster_id"])
            self.assertEqual(
                row["voxels"], np.count_nonzero(components == row["cluster_id"])
            )
        with tempfile.TemporaryDirectory() as directory:
            write_region_reports(directory, region_volumes(a, t1), {}, result, {})
            with (Path(directory) / "WMH_clusters.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), count)
            self.assertEqual(sum(int(r["voxels"]) for r in rows), int(mask.sum()))
            np.testing.assert_array_equal(
                [float(rows[0][key]) for key in ["T1_R_mm", "T1_A_mm", "T1_S_mm"]],
                result["clusters"][0]["review_point_T1_RAS_mm"],
            )


class RuntimeAndCLI(unittest.TestCase):
    def combined_fixture(self, directory):
        import importlib.util
        from uniform_tissue_workbench.regional import run

        path = Path(__file__).resolve().parents[2] / "scripts/check_regional_scene.py"
        spec = importlib.util.spec_from_file_location(
            "_combined_pipeline_fixture", path
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        root, _ = module.make_fixture(Path(directory), False)

        def fake_inference(t1, out, *args):
            shutil.copytree(root / "backend", out / "backend")

        with (
            patch(
                "uniform_tissue_workbench.regions_backend.doctor",
                return_value=dict(versions={}),
            ),
            patch(
                "uniform_tissue_workbench.regions_backend.infer",
                side_effect=fake_inference,
            ),
        ):
            run(
                root,
                root / "regional",
                python=sys.executable,
                cache=root / "unused_cache",
            )
        return root

    def test_combined_pipeline_export_includes_verified_regional_results(self):
        from uniform_tissue_workbench.cli import main
        from uniform_tissue_workbench.scene_pipeline import verify_review

        with tempfile.TemporaryDirectory() as directory:
            root = self.combined_fixture(directory)
            target = root / "portable_combined"
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(
                    main(["export", "--case", str(root), "--output", str(target)]), 0
                )
            report = verify_review(target)
            self.assertEqual(len(report["regions"]["schema"]["labels"]), 95)
            self.assertIn("regions", report["volumes"])
            nested = root / "regional/review/reports/recursive_export"
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    main(["export", "--case", str(root), "--output", str(nested)])
            self.assertEqual(error.exception.code, 2)
            self.assertFalse(nested.exists())

    def test_combined_pipeline_verification_rejects_corrupted_regional_maps(self):
        from uniform_tissue_workbench.cli import main

        with tempfile.TemporaryDirectory() as directory:
            root = self.combined_fixture(directory)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(["verify", str(root)]), 0)
            (root / "regional/analysis/regions.nii.gz").write_bytes(
                b"corrupted regional output"
            )
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    main(["verify", str(root)])
            self.assertEqual(error.exception.code, 2)

    def test_combined_pipeline_scene_uses_region_scene_builder(self):
        from uniform_tissue_workbench.cli import main

        with tempfile.TemporaryDirectory() as directory:
            root = self.combined_fixture(directory)
            with (
                patch(
                    "uniform_tissue_workbench.regional.build_scene",
                    return_value=dict(status="verified"),
                ) as regional,
                patch("uniform_tissue_workbench.scene_pipeline.build_scene") as base,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(
                    main(["scene", str(root), "--slicer", "not_started"]), 0
                )
            self.assertEqual(regional.call_args.args[0], root / "regional")
            base.assert_not_called()

    def test_command_parser_advertises_region_commands(self):
        from uniform_tissue_workbench.cli import main

        with contextlib.redirect_stdout(io.StringIO()) as text:
            with self.assertRaises(SystemExit) as error:
                main(["--help"])
        self.assertEqual(error.exception.code, 0)
        self.assertIn("region-models", text.getvalue())

    def test_region_doctor_preserves_virtual_environment_symlink(self):
        from uniform_tissue_workbench.regions_backend import doctor

        versions = {
            "torch": "2.14.0+cpu",
            "torchvision": "0.29.0+cpu",
            "numpy": "2.3.5",
            "scipy": "1.17.0",
            "nibabel": "5.4.0",
            "scikit-image": "0.25.2",
            "pandas": "2.3.3",
        }
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "base-python"
            target.write_bytes(b"test")
            path = Path(directory) / "environment-python"
            path.symlink_to(target)
            with (
                patch.dict(
                    os.environ,
                    {
                        "PYTHONPATH": "unrelated-slicer-packages",
                        "PYTHONHOME": "unrelated-slicer-home",
                    },
                ),
                patch(
                    "uniform_tissue_workbench.regions_backend.subprocess.run",
                    return_value=SimpleNamespace(
                        returncode=0, stdout=json.dumps(versions), stderr=""
                    ),
                ) as run,
            ):
                result = doctor(path)
            self.assertEqual(run.call_args.args[0][0], str(path))
            self.assertEqual(result["python"], str(path))
            self.assertNotIn("PYTHONPATH", run.call_args.kwargs["env"])
            self.assertNotIn("PYTHONHOME", run.call_args.kwargs["env"])
            self.assertEqual(run.call_args.kwargs["env"]["PYTHONNOUSERSITE"], "1")

    def test_checked_unpool_is_exactly_equivalent_with_unique_pool_indices(self):
        import torch
        from uniform_tissue_workbench.regions_worker import deterministic_unpool2d

        torch.manual_seed(7)
        original = torch.are_deterministic_algorithms_enabled()
        try:
            for shape in [(1, 1, 8, 8), (2, 5, 9, 11), (1, 71, 20, 18)]:
                values = torch.randn(shape)
                pooled, indices = torch.nn.functional.max_pool2d(
                    values, 2, 2, return_indices=True
                )
                torch.use_deterministic_algorithms(False)
                reference = torch.nn.functional.max_unpool2d(
                    pooled, indices, 2, 2, output_size=values.shape
                )
                torch.use_deterministic_algorithms(True)
                actual = deterministic_unpool2d(
                    pooled, indices, 2, 2, output_size=values.shape
                )
                self.assertTrue(torch.equal(actual, reference))
            indices = torch.zeros((1, 1, 2, 2), dtype=torch.int64)
            with self.assertRaises(ValueError):
                deterministic_unpool2d(torch.ones((1, 1, 2, 2)), indices, 2, 2)
        finally:
            torch.use_deterministic_algorithms(original)

    def test_pipeline_regions_preflight_rejects_excess_threads_before_MRI_processing(
        self,
    ):
        from uniform_tissue_workbench.cli import main

        args = [
            "pipeline",
            "--t1",
            "not_read.nii",
            "--t2",
            "not_read_2.nii",
            "--forknet-weights",
            "not_read",
            "--output",
            "not_created",
            "--regions-python",
            "not_started",
            "--threads",
            "17",
        ]
        with (
            patch("uniform_tissue_workbench.pipeline.run") as run,
            contextlib.redirect_stderr(io.StringIO()),
        ):
            with self.assertRaises(SystemExit) as error:
                main(args)
        self.assertEqual(error.exception.code, 2)
        run.assert_not_called()

    def test_pipeline_checks_region_environment_before_expensive_tissue_run(self):
        from uniform_tissue_workbench.cli import main

        args = [
            "pipeline",
            "--t1",
            "not_read.nii",
            "--t2",
            "not_read_2.nii",
            "--forknet-weights",
            "not_read",
            "--output",
            "not_created",
            "--regions-python",
            "not_started",
        ]
        with (
            patch(
                "uniform_tissue_workbench.regions_backend.doctor",
                side_effect=ValueError("preflight fixture"),
            ),
            patch("uniform_tissue_workbench.pipeline.run") as run,
            contextlib.redirect_stderr(io.StringIO()),
        ):
            with self.assertRaises(SystemExit) as error:
                main(args)
        self.assertEqual(error.exception.code, 2)
        run.assert_not_called()


class InputAndReuseGuards(unittest.TestCase):
    def fixture(self, root):
        from uniform_tissue_workbench.forknet import SCHEMA as tissue_schema
        from uniform_tissue_workbench.core import sha256, json_write

        a = np.zeros((6, 7, 8), np.uint8)
        a[2, 3, 4] = 6
        for name, values in [
            ("T1", a.astype(np.float32)),
            ("tissues", a),
            ("Uniform", np.ones(a.shape, np.uint8)),
        ]:
            nib.save(image(values), root / (name + ".nii.gz"))
        json_write(root / "schema.json", tissue_schema)
        m = dict(
            status="complete",
            software_version="0.16.0",
            case_name="Engineering input",
            signature="fixture",
            stage_signatures={},
            FLAIR_available=False,
            artifacts={
                **{key: key + ".nii.gz" for key in ["T1", "tissues", "Uniform"]},
                "schema": "schema.json",
            },
            sha256={p.name: sha256(p) for p in root.iterdir() if p.is_file()},
        )
        json_write(root / "pipeline.json", m)
        return m

    def test_shifted_tissue_grid_is_rejected_even_with_an_updated_manifest(self):
        from uniform_tissue_workbench.regional import input_case
        from uniform_tissue_workbench.core import sha256, json_write

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            m = self.fixture(root)
            self.assertFalse(input_case(root)["FLAIR_available"])
            im = nib.load(root / "tissues.nii.gz")
            affine = im.affine.copy()
            affine[0, 3] = 2
            nib.save(image(np.asarray(im.dataobj), affine), root / "tissues.nii.gz")
            m["sha256"]["tissues.nii.gz"] = sha256(root / "tissues.nii.gz")
            json_write(root / "pipeline.json", m)
            with self.assertRaisesRegex(ValueError, "exact original T1 grid"):
                input_case(root)

    def test_unknown_tissue_schema_is_not_silently_interpreted_as_ForkNet(self):
        from uniform_tissue_workbench.regional import input_case
        from uniform_tissue_workbench.core import sha256, json_write

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            m = self.fixture(root)
            schema = json.loads((root / "schema.json").read_text())
            next(r for r in schema["labels"] if r["id"] == 6)["name"] = (
                "A different tissue schema"
            )
            json_write(root / "schema.json", schema)
            m["sha256"]["schema.json"] = sha256(root / "schema.json")
            json_write(root / "pipeline.json", m)
            with self.assertRaisesRegex(ValueError, "ForkNet"):
                input_case(root)

    def test_verified_reuse_checks_MRI_and_worker_and_preserves_original_stage(self):
        from uniform_tissue_workbench.regional import copy_verified_inference
        from uniform_tissue_workbench.pipeline import stage
        from uniform_tissue_workbench.regions_backend import REGISTRY, PACKAGE
        from uniform_tissue_workbench.core import sha256, json_write

        runtime = dict(versions=dict(torch="2.14.0+cpu"))
        t1_hash = "a" * 64
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "previous"
            source.mkdir()

            def make(out):
                json_write(
                    out / "backend_verification.json",
                    dict(
                        original_T1_sha256=t1_hash,
                        source_commit=REGISTRY["source_commit"],
                        model_sha256={
                            r["filename"]: r["sha256"] for r in REGISTRY["weights"]
                        },
                        runtime=runtime,
                        inference_code_sha256=sha256(PACKAGE / "regions_worker.py"),
                    ),
                )
                json_write(
                    out / "backend/runtime.json", dict(status="complete", threads=4)
                )
                (out / "backend/test.dat").write_bytes(b"unchanged")

            stage(source, "parcellation", "engineering_fixture", make, None)
            original = sha256(source / "parcellation/stage.json")
            with self.assertRaisesRegex(ValueError, "does not match"):
                copy_verified_inference(source, root / "bad", "b" * 64, runtime, 4)
            with self.assertRaisesRegex(ValueError, "does not match"):
                copy_verified_inference(source, root / "bad", t1_hash, runtime, 2)
            with self.assertRaisesRegex(ValueError, "outside"):
                copy_verified_inference(
                    source, source / "parcellation/nested", t1_hash, runtime, 4
                )
            copy_verified_inference(source, root / "good", t1_hash, runtime, 4)
            self.assertEqual(
                (root / "good/backend/test.dat").read_bytes(), b"unchanged"
            )
            self.assertEqual(sha256(source / "parcellation/stage.json"), original)
            self.assertTrue((root / "good/reuse_provenance.json").is_file())

    def test_portable_region_review_preserves_source_attribution_metadata(self):
        import importlib.util
        from uniform_tissue_workbench.regional import input_case, prepare_region_review

        path = Path(__file__).resolve().parents[2] / "scripts/check_regional_scene.py"
        spec = importlib.util.spec_from_file_location(
            "_engineering_region_fixture", path
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as directory:
            root, review = module.make_fixture(Path(directory), False)
            original = b'{"source":"Engineering metadata only","license":"Fixture"}\n'
            (root / "DATA_SOURCE.json").write_bytes(original)
            target = root / "attributed_review"
            target.mkdir()
            prepare_region_review(input_case(root), root / "analysis", target)
            self.assertEqual((target / "DATA_SOURCE.json").read_bytes(), original)
            report = json.loads((target / "review.json").read_text())
            self.assertIn("DATA_SOURCE.json", report["sha256"])

    def test_portable_NIfTI2_input_uses_verified_original_instead_of_viewer_NRRD(self):
        import importlib.util
        from uniform_tissue_workbench.regional import input_case
        from uniform_tissue_workbench.export import export_review

        path = Path(__file__).resolve().parents[2] / "scripts/check_regional_scene.py"
        spec = importlib.util.spec_from_file_location(
            "_native_region_input_fixture", path
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as directory:
            root, review = module.make_fixture(Path(directory), False)
            target = root / "portable_base"
            export_review(root, target)
            report = json.loads((target / "review.json").read_text())
            self.assertTrue(report["volumes"]["T1"].endswith(".nrrd"))
            # An unlisted extra native filename must not override verified inputs.
            nib.save(image(np.zeros((4, 4, 4), np.uint8)), target / "volumes/T1.nii")
            case = input_case(target)
            self.assertEqual(case["paths"]["T1"], target / "volumes/T1.nii.gz")
            self.assertIsInstance(nib.load(case["paths"]["T1"]), nib.Nifti2Image)

    def test_registration_change_during_inference_cannot_be_marked_complete(self):
        import importlib.util
        from uniform_tissue_workbench.regional import run
        from uniform_tissue_workbench.core import json_write

        path = Path(__file__).resolve().parents[2] / "scripts/check_regional_scene.py"
        spec = importlib.util.spec_from_file_location(
            "_registration_integrity_fixture", path
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as directory:
            root, _ = module.make_fixture(Path(directory), True)
            target = root / "regional_run"

            def fake_inference(t1, out, *args):
                shutil.copytree(root / "backend", out / "backend")
                matrix = np.eye(4)
                matrix[0, 3] = 1.0
                json_write(
                    root / "measurements/FLAIR_registration.json",
                    dict(fixed_RAS_to_moving_RAS=matrix.tolist()),
                )

            with (
                patch(
                    "uniform_tissue_workbench.regions_backend.doctor",
                    return_value=dict(versions={}),
                ),
                patch(
                    "uniform_tissue_workbench.regions_backend.infer",
                    side_effect=fake_inference,
                ),
            ):
                with self.assertRaisesRegex(
                    ValueError,
                    "registration changed during|Changed pipeline artifact:.*FLAIR_registration",
                ):
                    run(
                        root, target, python=sys.executable, cache=root / "unused_cache"
                    )
            self.assertFalse((target / "regions.json").exists())
            self.assertEqual(
                json.loads((target / "status.json").read_text())["status"], "failed"
            )


if __name__ == "__main__":
    unittest.main()
