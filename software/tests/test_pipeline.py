from pathlib import Path
import json, tempfile, unittest
import nibabel as nib
import numpy as np
from uniform_tissue_workbench.processing import (
    as_sitk,
    sitk_matrix,
    resample,
    model_grid,
    normalize_head,
)
from uniform_tissue_workbench.forknet import vote, slice_view, SCHEMA
from uniform_tissue_workbench.quantify import (
    tissue_volumes,
    lesion_volumes,
    lesion_tissue_overlap,
    write_reports,
)
from uniform_tissue_workbench.pipeline import stage, verify_stage


def image(values, affine=None):
    affine = np.eye(4) if affine is None else affine
    im = nib.Nifti1Image(values, affine)
    im.header.set_xyzt_units("mm")
    im.set_qform(affine, 1)
    im.set_sform(affine, 1)
    return im


class PhysicalSpace(unittest.TestCase):
    def test_RAS_LPS_conversion_preserves_physical_points(self):
        from scipy.spatial.transform import Rotation

        a = np.eye(4)
        a[:3, :3] = Rotation.from_rotvec([0.2, 0.1, -0.3]).as_matrix() @ np.diag(
            [0.8, 1.2, 1.7]
        )
        a[:3, 3] = [20, -30, 40]
        v = np.arange(210, dtype=np.float32).reshape(5, 6, 7)
        im = image(v, a)
        itk = as_sitk(im)
        for point in [(0, 0, 0), (4, 5, 6), (1, 3, 2)]:
            ras = nib.affines.apply_affine(im.affine, point)
            np.testing.assert_allclose(
                itk.TransformIndexToPhysicalPoint(point), ras * [-1, -1, 1], atol=1e-10
            )
            self.assertEqual(itk.GetPixel(*point), v[point])

    def test_fixed_to_moving_matrix_direction_and_resampling(self):
        import SimpleITK as sitk

        t = sitk.Euler3DTransform()
        t.SetTranslation((2, -3, 4))
        m = sitk_matrix(t)
        np.testing.assert_allclose(m[:3, 3], [-2, 3, 4])
        v = np.zeros((12, 12, 12), np.uint8)
        v[3, 7, 9] = 1
        got = resample(v, np.eye(4), v.shape, np.eye(4), m, 0)
        self.assertEqual(got[5, 4, 5], 1)
        self.assertEqual(got.sum(), 1)

    def test_no_extrapolated_border_labels(self):
        a = np.eye(4)
        a[0, 3] = -2
        got = resample(np.ones((4, 4, 4), np.uint8), np.eye(4), (8, 4, 4), a, order=0)
        self.assertFalse(got[:2].any())
        self.assertFalse(got[6:].any())
        self.assertTrue(got[2:6].all())

    def test_cube_encloses_oblique_Uniform_and_rejects_crop(self):
        a = np.array(
            [[0.8, -0.6, 0, 10], [0.6, 0.8, 0, -20], [0, 0, 1.4, -30], [0, 0, 0, 1.0]]
        )
        im = image(np.ones((6, 7, 8), np.float32), a)
        u = np.asarray(im.dataobj, dtype=bool)
        grid, audit = model_grid(im, u)
        coords = nib.affines.apply_affine(
            np.linalg.inv(grid) @ im.affine, np.column_stack(np.nonzero(u))
        )
        self.assertTrue((coords >= 2).all() and (coords <= 253).all())
        large = image(np.ones((260, 4, 4), np.uint8))
        with self.assertRaisesRegex(ValueError, "does not fit"):
            model_grid(large, np.ones(large.shape, bool))

    def test_head_normalization_does_not_change_input(self):
        v = np.arange(1000, dtype=np.float32).reshape(10, 10, 10)
        before = v.copy()
        u = v > 200
        out, audit = normalize_head(v, u)
        np.testing.assert_array_equal(v, before)
        self.assertFalse(out[~u].any())
        self.assertLessEqual(out.max(), 0.99)


class Voting(unittest.TestCase):
    def test_bone_names_follow_author_export_filenames(self):
        self.assertEqual(SCHEMA["model_output_mapping"]["G2"][1], 5)
        self.assertEqual(SCHEMA["model_output_mapping"]["G3"][0], 4)
        self.assertEqual(
            next(r["name"] for r in SCHEMA["labels"] if r["id"] == 5), "Bone_cancellous"
        )

    def test_majority_background_and_tie_priority(self):
        l = np.array([[1, 0, 1, 1], [1, 2, 2, 2], [2, 0, 3, 3]], np.uint8).reshape(
            3, 1, 1, 4
        )
        c = np.array(
            [[0.3, 0.2, 0.3, 0.8], [0.9, 0.9, 0.8, 0.8], [0.99, 0.2, 0.7, 0.8]],
            np.float32,
        ).reshape(l.shape)
        np.testing.assert_array_equal(vote(l, c).ravel(), [1, 0, 2, 1])

    def test_all_plane_writes_use_native_axis_contract(self):
        for d in ["Axi", "Cor", "Sag"]:
            v = np.zeros((6, 7, 8))
            view = slice_view(v, d, 2)
            view[:] = 1
            self.assertEqual(v.sum(), view.size)
        np.testing.assert_array_equal(
            slice_view(np.arange(336).reshape(6, 7, 8), "Axi", 3),
            np.arange(336).reshape(6, 7, 8)[:, :, 3].T,
        )


class Volumes(unittest.TestCase):
    def setUp(self):
        a = np.array([[0, -2, 0, 10], [1.5, 0, 0, -10], [0, 0, 3, 4], [0, 0, 0, 1.0]])
        self.im = image(np.zeros((5, 6, 7), np.uint8), a)
        self.u = np.ones(self.im.shape, bool)

    def test_exact_counts_and_separate_WMH_overlap(self):
        l = np.zeros(self.im.shape, np.uint8)
        l[1, 1, 1] = 6
        l[1, 1, 2] = 8
        l[2, 1, 1] = 7
        u = self.u.copy()
        u[2, 1, 1] = False
        rows, summary = tissue_volumes(l, u, self.im, SCHEMA)
        self.assertAlmostEqual(summary["labelled_tissue_volume_ml"], 0.027, places=8)
        self.assertEqual(summary["labelled_outside_Uniform_voxels"], 1)
        lesion = np.zeros_like(l)
        lesion[1, 1, 1] = 1
        lesion[2, 1, 1] = 1
        before = l.copy()
        r = lesion_tissue_overlap(lesion, l, u, self.im, SCHEMA)
        self.assertAlmostEqual(
            r["lesion_volume_within_predicted_WM_ml"], 0.009, places=8
        )
        self.assertEqual(r["percent_predicted_WM_labelled_lesion"], 50.0)
        self.assertEqual(r["lesion_voxels_outside_Uniform"], 1)
        np.testing.assert_array_equal(l, before)

    def test_26_connected_clusters_empty_and_one_voxel_preserved(self):
        a = np.zeros(self.im.shape, np.uint8)
        a[0, 0, 0] = a[1, 1, 1] = a[4, 5, 6] = 1
        r = lesion_volumes(a, self.im, "LST-AI", 0.5)
        self.assertEqual(r["connected_cluster_count"], 2)
        self.assertEqual([k["voxels"] for k in r["clusters"]], [2, 1])
        self.assertAlmostEqual(r["total_lesion_volume_ml"], 0.027, places=8)
        r = lesion_volumes(a * 0, self.im, "LST-AI", 0.5, np.zeros_like(a, float))
        self.assertEqual(r["total_lesion_volume_ml"], 0.0)
        self.assertEqual(r["clusters"], [])

    def test_missing_FLAIR_is_missing_not_zero(self):
        rows, summary = tissue_volumes(
            np.zeros(self.im.shape, np.uint8), self.u, self.im, SCHEMA
        )
        with tempfile.TemporaryDirectory() as d:
            write_reports(d, rows, summary)
            r = json.loads((Path(d) / "WMH_volumes.json").read_text())
            self.assertEqual(r["status"], "not_requested")
            self.assertIsNone(r["total_lesion_volume_ml"])

    def test_invalid_masks_probabilities_and_labels_rejected(self):
        with self.assertRaises(ValueError):
            lesion_volumes(np.ones(self.im.shape) * 2, self.im, "LST-AI", 0.5)
        with self.assertRaises(ValueError):
            lesion_volumes(
                np.zeros(self.im.shape),
                self.im,
                "LST-AI",
                0.5,
                np.ones(self.im.shape) * 1.1,
            )
        with self.assertRaises(ValueError):
            tissue_volumes(np.full(self.im.shape, 16), self.u, self.im, SCHEMA)


class AtomicStages(unittest.TestCase):
    def test_failure_is_not_complete_and_existing_result_checked(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)

            def failed(p):
                (p / "partial").write_text("partial")
                raise RuntimeError("interrupted")

            with self.assertRaises(RuntimeError):
                stage(root, "tissues", "test", failed, None)
            self.assertFalse((root / "tissues").exists())
            self.assertTrue(
                next(root.glob(".pending-*")).joinpath("failure.json").is_file()
            )
            stage(
                root,
                "tissues",
                "test",
                lambda p: (p / "array").write_bytes(b"correct"),
                None,
            )
            stage(
                root,
                "tissues",
                "test",
                lambda p: self.fail("reran completed stage"),
                None,
            )
            with self.assertRaises(ValueError):
                verify_stage(root / "tissues", "changed")
            (root / "tissues/array").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                verify_stage(root / "tissues", "test")

    def test_traversal_manifest_rejected(self):
        from uniform_tissue_workbench.core import json_write

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "stage").mkdir()
            (root / "outside").write_bytes(b"x")
            json_write(
                root / "stage/stage.json",
                dict(
                    status="complete", signature="x", sha256={"../outside": "ignored"}
                ),
            )
            with self.assertRaises(ValueError):
                verify_stage(root / "stage", "x")


class HarmonizationAndQuality(unittest.TestCase):
    def test_transfer_is_monotone_and_does_not_change_source_or_background(self):
        from uniform_tissue_workbench.harmonize import harmonize

        rng = np.random.default_rng(4)
        a = rng.uniform(0.01, 0.99, (32, 32, 32)).astype(np.float32)
        before = a.copy()
        u = np.ones(a.shape, bool)
        u[:2] = False
        for modality in ["T1", "T2"]:
            out, audit = harmonize(a, u, modality)
            np.testing.assert_array_equal(a, before)
            self.assertFalse(out[~u].any())
            self.assertFalse(audit["spatial_filtering"])
            self.assertFalse(audit["tissue_labels_used"])
            indexes = np.argsort(a[u])
            self.assertTrue((np.diff(out[u][indexes]) >= 0).all())

    def test_insufficient_or_constant_support_rejected(self):
        from uniform_tissue_workbench.harmonize import harmonize

        with self.assertRaises(ValueError):
            harmonize(
                np.ones((32, 32, 32), np.float32) * 0.5,
                np.ones((32, 32, 32), bool),
                "T1",
            )
        with self.assertRaises(ValueError):
            harmonize(
                np.arange(125).reshape(5, 5, 5) / 125, np.ones((5, 5, 5), bool), "T1"
            )

    def test_implausible_WM_is_flagged_without_relabelling(self):
        from uniform_tissue_workbench.quality import assess

        a = np.ones((10, 10, 10), np.uint8) * 7
        before = a.copy()
        r = assess(a, np.ones(a.shape, bool), np.zeros(a.shape, bool), SCHEMA)
        self.assertEqual(r["heuristic_status"], "flags_present")
        self.assertIn("very_small_WM_prediction", [f["code"] for f in r["flags"]])
        self.assertFalse(r["anatomical_accuracy_established"])
        np.testing.assert_array_equal(a, before)


class DownloadAndJobGuards(unittest.TestCase):
    def test_partial_model_download_not_exposed_and_existing_corruption_preserved(self):
        import io, hashlib
        from uniform_tissue_workbench.pipeline_models import fetch_file

        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "model"
            h = hashlib.sha256(b"good").hexdigest()
            with self.assertRaises(ValueError):
                fetch_file(
                    p,
                    "https://example.invalid/model",
                    h,
                    size=4,
                    opener=lambda *a, **k: io.BytesIO(b"bad!"),
                )
            self.assertFalse(p.exists())
            self.assertEqual(list(Path(d).iterdir()), [])
            fetch_file(
                p,
                "https://example.invalid/model",
                h,
                size=4,
                opener=lambda *a, **k: io.BytesIO(b"good"),
            )
            p.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                fetch_file(p, "https://example.invalid/model", h, size=4)
            self.assertEqual(p.read_bytes(), b"changed")

    def test_cancel_rejects_different_token_and_protected_group(self):
        from uniform_tissue_workbench.job import cancel
        from uniform_tissue_workbench.core import json_write

        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "job.json"
            json_write(
                p, dict(status="running", token="a", pid=1, pgid=1, identity="0")
            )
            with self.assertRaises(ValueError):
                cancel(p, "b")
            with self.assertRaises(ValueError):
                cancel(p, "a")


if __name__ == "__main__":
    unittest.main()
