from pathlib import Path
import hashlib, itertools, json, sys, tempfile, unittest, subprocess, os
import numpy as np, nibabel as nib
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uniform_tissue_workbench.core import *
from uniform_tissue_workbench.build import build_case, PACKAGE


def im(values, affine=None, kind=nib.Nifti1Image):
    affine = np.diag([0.8, 1.1, 1.4, 1.0]) if affine is None else affine
    out = kind(np.asarray(values), affine)
    out.header.set_xyzt_units("mm")
    out.set_qform(affine, 1)
    out.set_sform(affine, 1)
    return out


def fixture():
    u = np.zeros((9, 10, 11), np.uint8)
    u[2:7, 2:8, 2:9] = 1
    labels = np.zeros_like(u)
    labels[u > 0] = (np.arange(int(u.sum())) % 15) + 1
    labels[1, 1, 1] = 14
    return u, labels


def schema():
    return json.loads((PACKAGE / "ixi025_labels.json").read_text())


class GeometryChecks(unittest.TestCase):
    def test_exact_mapping(self):
        u, a = fixture()
        result, audit = align_labels(im(a), im(u), set(range(1, 16)))
        self.assertTrue(np.array_equal(result, a))
        self.assertFalse(audit["interpolation"])

    def test_rounding_mapping(self):
        u, a = fixture()
        affine = np.diag([0.8, 1.1, 1.4, 1.0])
        affine[0, 3] = 1e-6
        result, audit = align_labels(im(a, affine), im(u), set(range(1, 16)))
        self.assertEqual(audit["method"], "same_voxel_grid_header_rounding")
        self.assertTrue(np.array_equal(a, result))

    def test_all48_permutations_reflections(self):
        u, a = fixture()
        mri = im(u)
        source = im(a)
        for perm in itertools.permutations(range(3)):
            for signs in itertools.product([-1, 1], repeat=3):
                orientation = np.column_stack([perm, signs])
                altered = source.as_reoriented(orientation)
                result, audit = align_labels(altered, mri, set(range(1, 16)))
                self.assertTrue(np.array_equal(result, a), (perm, signs))
                self.assertFalse(audit["interpolation"])

    def test_world_grid_shift_rejected(self):
        u, a = fixture()
        affine = np.diag([0.8, 1.1, 1.4, 1.0])
        affine[0, 3] = 0.8
        with self.assertRaisesRegex(ValueError, "physical grids differ"):
            align_labels(im(a, affine), im(u), set(range(1, 16)))

    def test_explicit_nearest_mapping(self):
        u, a = fixture()
        affine = np.diag([0.8, 1.1, 1.4, 1.0])
        affine[0, 3] = 0.8
        result, audit = align_labels(im(a, affine), im(u), set(range(1, 16)), True)
        expected = np.zeros_like(a)
        expected[1:] = a[:-1]
        self.assertTrue(np.array_equal(result, expected))
        self.assertTrue(audit["interpolation"])
        self.assertFalse(audit["MRI_resampled"])

    def test_unknown_label(self):
        u, a = fixture()
        a[1, 1, 1] = 16
        with self.assertRaisesRegex(ValueError, "Unknown labels"):
            align_labels(im(a), im(u), set(range(1, 16)))

    def test_empty_reference_rejected(self):
        u, a = fixture()
        with self.assertRaisesRegex(ValueError, "foreground"):
            align_labels(im(a * 0), im(u), set(range(1, 16)))

    def test_mapping_counts_preserved(self):
        u, a = fixture()
        result, audit = align_labels(im(a), im(u), set(range(1, 16)))
        self.assertEqual(
            audit["source_label_voxel_counts"], audit["mapped_label_voxel_counts"]
        )

    def test_fractional_label(self):
        u, a = fixture()
        a = a.astype(np.float32)
        a[1, 1, 1] = 1.25
        with self.assertRaises(ValueError):
            align_labels(im(a), im(u), set(range(1, 16)))

    def test_nonfinite_label(self):
        u, a = fixture()
        a = a.astype(np.float32)
        a[1, 1, 1] = np.nan
        with self.assertRaises(ValueError):
            align_labels(im(a), im(u), set(range(1, 16)))

    def test_units_and_missing_codes(self):
        u, a = fixture()
        bad = im(u)
        bad.header.set_xyzt_units("meter")
        with self.assertRaises(ValueError):
            validate_image(bad)
        bad = im(u)
        bad.set_qform(None, 0)
        bad.set_sform(None, 0)
        with self.assertRaises(ValueError):
            validate_image(bad)

    def test_qform_sform_disagreement(self):
        u, a = fixture()
        bad = im(u)
        affine = bad.affine.copy()
        affine[0, 3] += 2
        bad.set_sform(affine, 1)
        with self.assertRaisesRegex(ValueError, "disagree"):
            validate_image(bad)

    def test_explicit_auxiliary_form(self):
        u, a = fixture()
        bad = im(u)
        affine = bad.affine.copy()
        affine[0, 3] += 2
        bad.set_sform(affine, 1)
        original = np.asanyarray(bad.dataobj).copy()
        validate_image(bad, selected_form="sform")
        self.assertTrue(np.array_equal(original, np.asanyarray(bad.dataobj)))
        with self.assertRaises(ValueError):
            validate_image(bad)

    def test_shear_rejected(self):
        u, a = fixture()
        affine = np.eye(4)
        affine[0, 1] = 0.1
        with self.assertRaises(ValueError):
            validate_image(im(u, affine))

    def test_native1_and2_roundtrips_and_overwrite(self):
        u, a = fixture()
        for kind in [nib.Nifti1Image, nib.Nifti2Image]:
            with tempfile.TemporaryDirectory() as d:
                p = Path(d)
                nib.save(im(u, kind=kind), p / "mri.nii")
                mri = nib.load(p / "mri.nii")
                save_native_labels(a, mri, p / "labels.nii.gz")
                check = nib.load(p / "labels.nii.gz")
                self.assertIs(check.__class__, kind)
                self.assertTrue(np.array_equal(check.affine, mri.affine))
                self.assertTrue(forms_equal(check, mri))
                self.assertTrue(np.array_equal(np.asanyarray(check.dataobj), a))
                with self.assertRaises(FileExistsError):
                    save_native_labels(a, mri, p / "labels.nii.gz")


class LabelChecks(unittest.TestCase):
    def test_source15_schema(self):
        s = schema()
        self.assertEqual(validate_schema(s), set(range(1, 16)))
        self.assertEqual(s["labels"][3]["name"], "Air_internal")

    def test_schema_invalid(self):
        for mutate in [
            lambda s: s["labels"].append(s["labels"][0]),
            lambda s: s["labels"][0].update(id=True),
            lambda s: s["labels"][0].update(rgba=[np.nan, 0, 0, 1]),
            lambda s: s["labels"][0].update(name="bad" + chr(10) + "name"),
        ]:
            s = schema()
            mutate(s)
            with self.assertRaises(ValueError):
                validate_schema(s)

    def test_group_ids_must_be_declared(self):
        s = schema()
        s["groups"] = {"Brain": [900]}
        with self.assertRaises(ValueError):
            validate_schema(s)

    def test_internal_air_retained_and_reference_unclipped(self):
        u, a = fixture()
        old = a.copy()
        rows, stats, masks = assess(a, u.astype(bool), np.eye(4), schema())
        self.assertTrue(np.array_equal(a, old))
        self.assertEqual(stats["labelled_outside_uniform_voxels"], 1)
        self.assertTrue(masks["reference_envelope"][a == 4].all())
        self.assertFalse(stats["reference_labels_clipped_or_relabelled"])
        artery = next(r for r in rows if r["id"] == 14)
        self.assertEqual(artery["voxels_outside_uniform"], 1)
        self.assertLess(artery["uniform_coverage_fraction"], 1)

    def test_enclosed_zero_label_is_explicit(self):
        u, a = fixture()
        a[4, 4, 4] = 0
        rows, stats, masks = assess(a, u.astype(bool), np.eye(4), schema())
        self.assertTrue(masks["unlabelled_inside_uniform"][4, 4, 4])
        self.assertTrue(masks["reference_envelope"][4, 4, 4])
        self.assertEqual(stats["reference_enclosure_fill_voxels"], 1)

    def test_disconnected_uniform_rejected(self):
        u, a = fixture()
        u[0, 0, 0] = 1
        with self.assertRaises(ValueError):
            assess(a, u.astype(bool), np.eye(4), schema())

    def test_hollow_uniform_rejected(self):
        u, a = fixture()
        u[4, 4, 4] = 0
        with self.assertRaises(ValueError):
            assess(a, u.astype(bool), np.eye(4), schema())

    def test_physical_review_coordinates(self):
        a = np.zeros((8, 9, 10), bool)
        a[2:4, 3:5, 4:6] = 1
        aff = np.diag([2.0, 3.0, 4.0, 1.0])
        aff[:3, 3] = [5, 6, 7]
        rows = review_findings(a, aff, "test")
        self.assertEqual(rows[0]["voxels"], 8)
        self.assertTrue(np.allclose(rows[0]["center_RAS_mm"], [10, 16.5, 25]))


class CaseChecks(unittest.TestCase):
    def setup_files(self, d):
        p = Path(d)
        u, a = fixture()
        for name, values in [("mri", u * 100), ("labels", a), ("uniform", u)]:
            nib.save(im(values), p / (name + ".nii.gz"))
        return p

    def build(self, p, **kw):
        return build_case(
            p / "mri.nii.gz",
            p / "labels.nii.gz",
            p / "case",
            uniform_path=p / "uniform.nii.gz",
            make_preview=False,
            **kw,
        )

    def test_case_no_input_mutation_or_clipping(self):
        with tempfile.TemporaryDirectory() as d:
            p = self.setup_files(d)
            hashes = {
                n: sha256(p / (n + ".nii.gz")) for n in ["mri", "labels", "uniform"]
            }
            m = self.build(p)
            self.assertEqual(m["status"], "complete")
            self.assertFalse(m["reference_labels_clipped"])
            self.assertEqual(m["quality"]["labelled_outside_uniform_voxels"], 1)
            verify_case(p / "case")
            for n, h in hashes.items():
                self.assertEqual(sha256(p / (n + ".nii.gz")), h)
            self.assertEqual(
                np.asanyarray(
                    nib.load(p / "case/volumes/tissues15_reference.nii.gz").dataobj
                )[1, 1, 1],
                14,
            )

    def test_case_overwrite_and_verified_resume(self):
        with tempfile.TemporaryDirectory() as d:
            p = self.setup_files(d)
            a = self.build(p)
            with self.assertRaises(FileExistsError):
                self.build(p)
            b = self.build(p, resume=True)
            self.assertEqual(a["sha256"], b["sha256"])

    def test_tampered_artifact_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = self.setup_files(d)
            self.build(p)
            f = p / "case/quality.json"
            f.write_text(f.read_text() + " ")
            with self.assertRaisesRegex(ValueError, "changed"):
                verify_case(p / "case")

    def test_resume_changed_input_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = self.setup_files(d)
            self.build(p)
            u, a = fixture()
            a[1, 1, 1] = 13
            nib.save(im(a), p / "labels.nii.gz")
            with self.assertRaisesRegex(ValueError, "inputs or settings differ"):
                self.build(p, resume=True)

    def test_path_escape_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = self.setup_files(d)
            self.build(p)
            m = json.loads((p / "case/case.json").read_text())
            m["sha256"]["../labels.nii.gz"] = sha256(p / "labels.nii.gz")
            json_write(p / "case/case.json", m)
            with self.assertRaises(ValueError):
                verify_case(p / "case")

    def test_cli_bad_image_has_friendly_error(self):
        with tempfile.TemporaryDirectory() as d:
            p = self.setup_files(d)
            (p / "bad.nii").write_text("not a NIfTI")
            env = os.environ.copy()
            # A source checkout needs its parent on the path. An installed wheel
            # is already discoverable; prepending the entire site-packages can
            # shadow Python's stdlib with a dependency's argparse backport.
            if (PACKAGE.parent / "pyproject.toml").is_file():
                env["PYTHONPATH"] = (
                    str(PACKAGE.parent) + os.pathsep + env.get("PYTHONPATH", "")
                )
            else:
                env.pop("PYTHONPATH", None)
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "uniform_tissue_workbench",
                    "build",
                    "--mri",
                    str(p / "bad.nii"),
                    "--labels",
                    str(p / "labels.nii.gz"),
                    "--output",
                    str(p / "case"),
                ],
                env=env,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            self.assertEqual(result.returncode, 2)
            self.assertNotIn("Traceback", result.stdout)
            self.assertIn("Uniform Tissue Workbench:", result.stdout)

    def test_failed_case_status_retained(self):
        with tempfile.TemporaryDirectory() as d:
            p = self.setup_files(d)
            u, a = fixture()
            u[0, 0, 0] = 1
            nib.save(im(u), p / "uniform.nii.gz")
            with self.assertRaises(ValueError):
                self.build(p)
            self.assertEqual(
                json.loads((p / "case/status.json").read_text())["status"], "failed"
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
