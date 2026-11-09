import copy, json, tempfile, unittest
from pathlib import Path
import nibabel as nib
import numpy as np
from uniform_tissue_workbench.evaluation import (
    PROFILE,
    binary_agreement,
    confusion_counts,
    error_codes,
    evaluate_case,
    mapped_reference,
    validate_profile,
    verify_evaluation,
    attach_scene_evidence,
)
from uniform_tissue_workbench.core import sha256, forms_equal


class MetricTests(unittest.TestCase):
    def test_identical_and_input_not_modified(self):
        a = np.zeros((7, 8, 9), bool)
        a[1:6, 2:6, 2:7] = 1
        b = a.copy()
        m = binary_agreement(a, a, np.diag([0.8, 1.3, 2.0, 1]))
        self.assertEqual(
            (m["dice"], m["precision"], m["recall"], m["HD95_mm"]), (1.0, 1.0, 1.0, 0.0)
        )
        self.assertEqual(m["FP"], 0)
        np.testing.assert_array_equal(a, b)

    def test_single_voxel_displacement_uses_physical_coordinates(self):
        a = np.zeros((7, 7, 7), bool)
        a[3, 3, 3] = 1
        b = np.roll(a, 1, axis=1)
        m = binary_agreement(a, b, np.diag([0.7, 2.5, 1.1, 1]))
        self.assertEqual(m["dice"], 0)
        self.assertEqual(m["HD95_mm"], 2.5)
        self.assertEqual(m["mean_symmetric_surface_distance_mm"], 2.5)

    def test_rotated_anisotropic_geometry(self):
        a = np.zeros((5, 5, 5), bool)
        a[1, 1, 1] = 1
        b = a.copy()
        b[:] = 0
        b[2, 2, 1] = 1
        theta = 0.83
        c, s = np.cos(theta), np.sin(theta)
        r = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
        aff = np.eye(4)
        aff[:3, :3] = r @ np.diag([2.0, 3.0, 1.0])
        aff[:3, 3] = [20, -70, 11]
        self.assertAlmostEqual(
            binary_agreement(a, b, aff)["HD95_mm"], np.sqrt(13), places=12
        )

    def test_empty_structures_are_not_perfect_scores(self):
        a = np.zeros((5, 5, 5), bool)
        b = a.copy()
        b[2, 2, 2] = 1
        both = binary_agreement(a, a, np.eye(4))
        self.assertIsNone(both["dice"])
        self.assertEqual(both["status"], "both_empty")
        missing = binary_agreement(a, b, np.eye(4))
        self.assertEqual(missing["dice"], 0)
        self.assertIsNone(missing["precision"])
        self.assertEqual(missing["recall"], 0)
        self.assertIsNone(missing["HD95_mm"])
        self.assertEqual(missing["reference_surface_voxels"], 1)
        extra = binary_agreement(b, a, np.eye(4))
        self.assertEqual(extra["precision"], 0)
        self.assertIsNone(extra["recall"])
        self.assertIsNone(extra["HD95_mm"])

    def test_fov_crop_and_error_counts(self):
        a = np.zeros((5, 5, 5), bool)
        a[0, 2, 2] = 1
        a[3, 3, 3] = 1
        b = np.zeros_like(a)
        b[0, 2, 2] = 1
        b[2, 2, 2] = 1
        before = a.copy()
        m = binary_agreement(a, b, np.eye(4))
        codes = error_codes(a, b)
        self.assertTrue(m["prediction_touches_FOV_boundary"])
        self.assertEqual(
            np.bincount(codes.ravel(), minlength=4).tolist(), [122, 1, 1, 1]
        )
        np.testing.assert_array_equal(a, before)

    def test_hd95_uses_maximum_directed_percentile(self):
        p = np.zeros((25, 5, 5), bool)
        p[2, 2, 2] = 1
        r = np.zeros_like(p)
        r[2:22, 2, 2] = 1
        m = binary_agreement(p, r, np.eye(4))
        self.assertAlmostEqual(m["HD95_mm"], 18.05)
        self.assertAlmostEqual(m["mean_symmetric_surface_distance_mm"], 4.75)

    def test_bad_masks_and_geometry_rejected(self):
        a = np.zeros((5, 5, 5), bool)
        for bad in [np.zeros((5, 5, 5), np.uint8), np.zeros((5, 5), bool)]:
            with self.assertRaises(ValueError):
                binary_agreement(bad, a, np.eye(4))
        with self.assertRaises(ValueError):
            binary_agreement(a, a, np.zeros((4, 4)))


class CrosswalkTests(unittest.TestCase):
    def setUp(self):
        self.profile = json.loads(PROFILE.read_text())

    def test_all_11_explicit_and_2_unavailable(self):
        p = validate_profile(self.profile)
        self.assertEqual({r["prediction_id"] for r in p["rows"]}, set(range(1, 12)))
        self.assertEqual(
            [r["name"] for r in p["rows"] if r["status"] == "unavailable"],
            ["Fat", "Muscle"],
        )
        self.assertEqual(
            next(r for r in p["rows"] if r["prediction_id"] == 6)["reference_ids"], [14]
        )

    def test_unmapped_is_not_background_or_fat_or_muscle(self):
        ref = np.arange(16, dtype=np.uint16).reshape(2, 2, 4)
        out = mapped_reference(ref, self.profile)
        self.assertEqual(out[ref == 0].item(), 0)
        for k in [8, 9, 10, 11, 12, 13]:
            self.assertEqual(out[ref == k].item(), 65535)
        self.assertFalse(np.isin(out, [10, 11]).any())
        np.testing.assert_array_equal(ref, np.arange(16).reshape(2, 2, 4))

    def test_ambiguous_or_unknown_mapping_rejected(self):
        p = copy.deepcopy(self.profile)
        p["rows"][0]["reference_ids"] = [5]
        with self.assertRaises(ValueError):
            validate_profile(p)
        p = copy.deepcopy(self.profile)
        p["rows"][-1]["reference_ids"] = [10]
        with self.assertRaises(ValueError):
            validate_profile(p)
        p = copy.deepcopy(self.profile)
        p["rows"][0]["reference_ids"] = [99]
        with self.assertRaises(ValueError):
            validate_profile(p)
        with self.assertRaises(ValueError):
            mapped_reference(np.array([99]), self.profile)

    def test_confusion_retains_background_and_unmapped_ids(self):
        pred = np.array([0, 10, 1, 6, 11])
        ref = np.array([0, 8, 11, 13, 10])
        c = confusion_counts(pred, ref)
        self.assertEqual(c.sum(), 5)
        self.assertEqual(c[1, 11], 1)
        self.assertEqual(c[6, 13], 1)
        self.assertEqual(c[11, 10], 1)
        with self.assertRaises(ValueError):
            confusion_counts(np.array([12]), np.array([0]))


class IntegrationTests(unittest.TestCase):
    def make_inputs(self, root, empty_prediction=False):
        shape = (6, 7, 8)
        raw = np.arange(np.prod(shape), dtype=np.int16).reshape(shape)
        theta = 0.3
        c, s = np.cos(theta), np.sin(theta)
        aff = np.eye(4)
        aff[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.diag(
            [0.9, 1.2, 1.7]
        )
        aff[:3, 3] = [-10, 20, -30]
        p = np.zeros(shape, np.uint8)
        r = np.zeros(shape, np.uint16)
        r[2, 2, 2] = 5
        r[3, 3, 3] = 8
        r[1, 1, 1] = 10
        r[4, 4, 4] = 1
        if not empty_prediction:
            p[2, 2, 2] = 3
            p[3, 3, 3] = 3
            p[1, 1, 1] = 11
            p[4, 4, 4] = 9
        paths = []
        for name, values in [("MRI", raw), ("prediction", p), ("reference", r)]:
            i = nib.Nifti2Image(values, aff)
            i.header.set_xyzt_units("mm")
            i.set_qform(aff, 1)
            i.set_sform(aff, 1)
            if name == "MRI":
                i.header.set_slope_inter(1.2345, 0.625)
            path = root / (name + ".nii.gz")
            nib.save(i, path)
            paths.append(path)
        return paths

    def test_end_to_end_full_field_not_reference_masked(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            paths = self.make_inputs(root)
            before = [sha256(p) for p in paths]
            out = root / "result"
            report = evaluate_case(
                *paths, out, case_name="Synthetic", make_preview=False
            )
            eyes = next(r for r in report["tissues"] if r["prediction_id"] == 3)
            self.assertEqual(
                (eyes["metrics"]["TP"], eyes["metrics"]["FP"], eyes["metrics"]["FN"]),
                (1, 1, 0),
            )
            self.assertAlmostEqual(eyes["metrics"]["dice"], 2 / 3)
            self.assertIsNone(
                next(r for r in report["tissues"] if r["prediction_id"] == 11)[
                    "metrics"
                ]
            )
            self.assertEqual(before, [sha256(p) for p in paths])
            self.assertFalse(report["label_resampling"])
            source = nib.load(paths[0])
            display = nib.load(out / report["MRI_display"])
            np.testing.assert_array_equal(display.dataobj, source.dataobj)
            self.assertTrue(forms_equal(source, display))
            verify_evaluation(out)
            (out / "tissue_agreement.csv").write_text("tampered")
            with self.assertRaises(ValueError):
                verify_evaluation(out)
            with self.assertRaises(ValueError):
                attach_scene_evidence(out)

    def test_all_background_prediction_is_measured_as_failure(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            paths = self.make_inputs(root, empty_prediction=True)
            report = evaluate_case(*paths, root / "result", make_preview=False)
            eyes = next(r for r in report["tissues"] if r["prediction_id"] == 3)
            self.assertEqual(eyes["metrics"]["dice"], 0)
            self.assertEqual(eyes["metrics"]["status"], "prediction_empty")

    def test_existing_output_and_unknown_ids_refused(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            paths = self.make_inputs(root)
            with self.assertRaises(FileExistsError):
                evaluate_case(*paths, root, make_preview=False)
            image = nib.load(paths[1])
            values = np.asarray(image.dataobj).copy()
            values[0, 0, 0] = 12
            bad = nib.Nifti2Image(values, image.affine, image.header)
            nib.save(bad, paths[1])
            with self.assertRaisesRegex(ValueError, "Unknown labels"):
                evaluate_case(*paths, root / "result", make_preview=False)

    def test_shifted_grid_not_automatically_registered(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            paths = self.make_inputs(root)
            image = nib.load(paths[2])
            aff = image.affine.copy()
            aff[0, 3] += 2
            bad = nib.Nifti2Image(np.asarray(image.dataobj), aff, image.header)
            bad.set_qform(aff, 1)
            bad.set_sform(aff, 1)
            nib.save(bad, paths[2])
            with self.assertRaisesRegex(ValueError, "physical grids differ"):
                evaluate_case(*paths, root / "result", make_preview=False)


class ViewerFormatTests(unittest.TestCase):
    def test_big_endian_values_axis_order_and_double_precision_geometry(self):
        import gzip
        from uniform_tissue_workbench.viewer_format import write_native_nrrd

        with tempfile.TemporaryDirectory() as d:
            values = np.arange(60, dtype=">i2").reshape(3, 4, 5)
            aff = np.eye(4)
            aff[0, 0] = 0.9375000001234567
            aff[0, 3] = -104.1234567890123
            p = Path(d) / "native.nrrd"
            write_native_nrrd(values, aff, p)
            header, body = p.read_bytes().split(b"\n\n", 1)
            self.assertIn(b"space: right-anterior-superior", header)
            self.assertIn(b"sizes: 3 4 5", header)
            self.assertIn(format(aff[0, 0], ".17g").encode(), header)
            self.assertIn(format(aff[0, 3], ".17g").encode(), header)
            np.testing.assert_array_equal(
                np.frombuffer(gzip.decompress(body), dtype="<i2").reshape(
                    values.shape, order="F"
                ),
                values,
            )
            with self.assertRaises(FileExistsError):
                write_native_nrrd(values, aff, p)


if __name__ == "__main__":
    unittest.main()
