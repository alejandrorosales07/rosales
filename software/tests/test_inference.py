from pathlib import Path
import hashlib, io, itertools, json, sys, tempfile, unittest
from unittest.mock import patch
import numpy as np, nibabel as nib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uniform_tissue_workbench.grid import (
    normalize,
    prepare_grid,
    restore_native,
    save_native_scalar,
)
from uniform_tissue_workbench.models import verify_weights, fetch_weights
from uniform_tissue_workbench.core import (
    forms_equal,
    sha256,
    save_native_labels,
    json_write,
)
from uniform_tissue_workbench.build import build_case, PACKAGE
from uniform_tissue_workbench.predict import predict_case, verify_prediction


def image(a, aff=None, kind=nib.Nifti1Image):
    aff = np.eye(4) if aff is None else aff
    x = kind(np.asarray(a), aff)
    x.header.set_xyzt_units("mm")
    x.set_qform(aff, 1)
    x.set_sform(aff, 1)
    return x


class ModelFiles(unittest.TestCase):
    def model(self):
        return dict(
            filename="weights.pth",
            bytes=5,
            sha256=hashlib.sha256(b"model").hexdigest(),
            url="https://example.invalid/weights",
        )

    def test_fetch_verified_and_cached(self):
        with tempfile.TemporaryDirectory() as d:
            p = fetch_weights(d, self.model(), lambda *a, **k: io.BytesIO(b"model"))
            self.assertEqual(p.read_bytes(), b"model")
            self.assertEqual(
                fetch_weights(
                    d, self.model(), lambda *a, **k: self.fail("unexpected download")
                ),
                p,
            )

    def test_invalid_hash_or_size_never_exposed(self):
        for data in [b"wrong", b"x", b"x" * 100]:
            with tempfile.TemporaryDirectory() as d:
                with self.assertRaises(ValueError):
                    fetch_weights(d, self.model(), lambda *a, **k: io.BytesIO(data))
                self.assertEqual(list(Path(d).iterdir()), [])

    def test_existing_corruption_not_overwritten(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "weights.pth"
            p.write_bytes(b"wrong")
            with self.assertRaises(ValueError):
                fetch_weights(d, self.model())
            self.assertEqual(p.read_bytes(), b"wrong")

    def test_interruption_removes_stage(self):
        class Bad(io.BytesIO):
            def read(self, *a):
                raise OSError("interrupted")

        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(OSError):
                fetch_weights(d, self.model(), lambda *a, **k: Bad())
            self.assertEqual(list(Path(d).iterdir()), [])


class NativeGeometry(unittest.TestCase):
    def test_all48_signed_permutations(self):
        base = image(np.arange(210, dtype=np.float32).reshape(5, 6, 7))
        for perm in itertools.permutations(range(3)):
            for signs in itertools.product([-1, 1], repeat=3):
                img = base.as_reoriented(np.column_stack([perm, signs]))
                raw = np.asarray(img.dataobj).copy()
                values, a, audit = prepare_grid(img, "fixed255")
                back = restore_native(np.rint(values * 255).astype(np.uint16), a, img)
                np.testing.assert_array_equal(back, raw)
                np.testing.assert_array_equal(raw, img.dataobj)
                self.assertEqual(audit["model_axis_codes"], ["R", "A", "S"])

    def test_oblique_anisotropic_physical_mapping(self):
        c, s = np.cos(0.27), np.sin(0.27)
        a = np.array(
            [
                [c * 1.1, -s * 0.8, 0, -8],
                [s * 1.1, c * 0.8, 0, 15],
                [0, 0, 1.4, -12],
                [0, 0, 0, 1.0],
            ]
        )
        img = image(np.arange(720, dtype=np.float32).reshape(8, 9, 10), a)
        data, aff, audit = prepare_grid(img, "fixed255")
        code = np.arange(data.size, dtype=np.int32).reshape(data.shape)
        t = np.linalg.inv(aff) @ img.affine
        points = nib.affines.apply_affine(t, np.indices(img.shape).reshape(3, -1).T)
        nearest = np.floor(points + 0.5).astype(int)
        for k, size in enumerate(data.shape):
            nearest[:, k] = np.clip(nearest[:, k], 0, size - 1)
        np.testing.assert_array_equal(
            restore_native(code, aff, img), code[tuple(nearest.T)].reshape(img.shape)
        )
        self.assertFalse(audit["original_MRI_resampled"])
        self.assertTrue(np.all(points >= -1e-5))
        self.assertTrue(np.all(points <= np.array(data.shape) - 1 + 1e-5))

    def test_budget_precedes_resampling(self):
        img = image(
            np.arange(125, dtype=np.float32).reshape(5, 5, 5),
            np.diag([1000.0, 1000.0, 1000.0, 1.0]),
        )
        with patch(
            "uniform_tissue_workbench.grid.resample_to_output",
            side_effect=AssertionError("allocated"),
        ):
            with self.assertRaisesRegex(ValueError, "voxel budget"):
                prepare_grid(img)

    def test_normalization_input_unchanged_and_constants_rejected(self):
        a = np.arange(1000, dtype=np.float32).reshape(10, 10, 10)
        old = a.copy()
        out, audit = normalize(a)
        np.testing.assert_array_equal(a, old)
        self.assertEqual(float(out.min()), 0.0)
        self.assertEqual(float(out.max()), 1.0)
        self.assertEqual(audit["percentiles"], [5, 95])
        with self.assertRaises(ValueError):
            normalize(a * 0)
        with self.assertRaises(ValueError):
            normalize(np.full(a.shape, np.nan))

    def test_fixed255_is_explicit(self):
        out, audit = normalize(
            np.array([-1, 0, 127.5, 255, 300], np.float32), "fixed255"
        )
        np.testing.assert_array_equal(out, [0, 0, 0.5, 1, 1])
        self.assertEqual(audit["policy"], "fixed255")

    def test_scalar_roundtrip_nifti1_and2(self):
        for kind in [nib.Nifti1Image, nib.Nifti2Image]:
            with tempfile.TemporaryDirectory() as d:
                a = np.linspace(0, 1, 210, dtype=np.float32).reshape(5, 6, 7)
                img = image(a, np.diag([0.8, 1.1, 1.4, 1.0]), kind)
                p = Path(d) / "map.nii.gz"
                save_native_scalar(a, img, p)
                got = nib.load(p)
                self.assertIs(type(got), kind)
                self.assertTrue(forms_equal(got, img))
                np.testing.assert_array_equal(got.dataobj, a)
                np.testing.assert_array_equal(got.affine, img.affine)
                with self.assertRaises(FileExistsError):
                    save_native_scalar(a, img, p)

    def test_oblique_coded_geometry_exact_both_nifti_types(self):
        from scipy.spatial.transform import Rotation

        rng = np.random.default_rng(1729)
        for kind in [nib.Nifti1Image, nib.Nifti2Image]:
            for trial in range(12):
                aff = np.eye(4)
                aff[:3, :3] = Rotation.from_rotvec(
                    rng.normal(size=3)
                ).as_matrix() @ np.diag([0.81, 1.17, 1.43])
                aff[:3, 3] = rng.normal(size=3) * 50
                with tempfile.TemporaryDirectory() as d:
                    d = Path(d)
                    img = image(
                        np.arange(210, dtype=np.float32).reshape(5, 6, 7), aff, kind
                    )
                    img.set_qform(aff, 2)
                    img.set_sform(aff, 4)
                    nib.save(img, d / "MRI.nii")
                    source = nib.load(d / "MRI.nii")
                    for name, save, values in [
                        (
                            "labels",
                            save_native_labels,
                            (np.asarray(source.dataobj) % 12).astype(np.uint8),
                        ),
                        (
                            "scalar",
                            save_native_scalar,
                            np.asarray(source.dataobj, dtype=np.float32) / 255,
                        ),
                    ]:
                        save(values, source, d / (name + ".nii.gz"))
                        got = nib.load(d / (name + ".nii.gz"))
                        self.assertIs(type(got), kind)
                        self.assertTrue(forms_equal(got, source))
                        np.testing.assert_array_equal(got.affine, source.affine)
                        np.testing.assert_array_equal(got.dataobj, values)
                        for field in [
                            "qform_code",
                            "sform_code",
                            "quatern_b",
                            "quatern_c",
                            "quatern_d",
                            "qoffset_x",
                            "qoffset_y",
                            "qoffset_z",
                            "srow_x",
                            "srow_y",
                            "srow_z",
                            "pixdim",
                        ]:
                            np.testing.assert_array_equal(
                                got.header[field], source.header[field]
                            )

    def test_scaled_source_display_preserves_physical_values(self):
        from uniform_tissue_workbench.core import save_native_mri_values

        for kind in [nib.Nifti1Image, nib.Nifti2Image]:
            with tempfile.TemporaryDirectory() as d:
                root = Path(d)
                values = np.arange(210, dtype=np.int16).reshape(5, 6, 7)
                img = image(values, np.diag([0.8, 1.1, 1.4, 1.0]), kind)
                img.header.set_slope_inter(3.116239309310913, 0.137)
                nib.save(img, root / "source.nii")
                source = nib.load(root / "source.nii")
                before = sha256(root / "source.nii")
                audit = save_native_mri_values(source, root / "display.nii.gz")
                display = nib.load(root / "display.nii.gz")
                np.testing.assert_array_equal(display.dataobj, source.dataobj)
                np.testing.assert_array_equal(display.affine, source.affine)
                self.assertTrue(forms_equal(display, source))
                self.assertEqual(display.get_data_dtype(), np.dtype("float64"))
                self.assertEqual(display.dataobj.slope, 1.0)
                self.assertFalse(audit["spatial_resampling"])
                self.assertEqual(sha256(root / "source.nii"), before)
                ones = np.ones(values.shape, np.uint8)
                nib.save(
                    image(ones, np.diag([0.8, 1.1, 1.4, 1.0]), kind),
                    root / "labels.nii",
                )
                nib.save(
                    image(ones, np.diag([0.8, 1.1, 1.4, 1.0]), kind),
                    root / "uniform.nii",
                )
                case = build_case(
                    root / "source.nii",
                    root / "labels.nii",
                    root / "review",
                    uniform_path=root / "uniform.nii",
                    make_preview=False,
                )
                self.assertIn("MRI_display", case["artifacts"])
                display = nib.load(root / "review" / case["artifacts"]["MRI_display"])
                np.testing.assert_array_equal(display.dataobj, source.dataobj)
                self.assertEqual(case["source_sha256"]["MRI"], before)


class TorchChecks(unittest.TestCase):
    def test_softmax_entropy_slabs_match_full_reduction(self):
        import torch
        from uniform_tissue_workbench.inference import summarize_logits

        torch.manual_seed(4)
        x = torch.randn(12, 5, 6, 37)
        l, c, e = summarize_logits(x)
        p = torch.softmax(x, dim=0)
        np.testing.assert_array_equal(l, p.argmax(0).numpy())
        np.testing.assert_allclose(c, p.amax(0).numpy(), atol=1e-7)
        np.testing.assert_allclose(
            e, (-(p * p.clamp_min(1e-30).log()).sum(0) / np.log(12)).numpy(), atol=3e-7
        )
        # Independent float64 oracle guards against a shared Torch error.
        values = x.numpy().astype(np.float64)
        probabilities = np.exp(values - values.max(axis=0, keepdims=True))
        probabilities /= probabilities.sum(axis=0, keepdims=True)
        oracle = -(probabilities * np.log(probabilities)).sum(axis=0) / np.log(12)
        np.testing.assert_array_equal(l, probabilities.argmax(axis=0))
        np.testing.assert_allclose(c, probabilities.max(axis=0), rtol=0, atol=1e-7)
        np.testing.assert_allclose(e, oracle, rtol=0, atol=3e-7)
        x[:] = 0
        l, c, e = summarize_logits(x)
        np.testing.assert_allclose(c, 1 / 12, atol=1e-7)
        np.testing.assert_allclose(e, 1, atol=1e-6)

    def test_stitching_has_no_constant_logit_seams(self):
        import torch
        from uniform_tissue_workbench.inference import sliding_predict, summarize_logits

        calls = []

        class Constant(torch.nn.Module):
            def forward(self, x):
                calls.append(tuple(x.shape))
                o = torch.zeros((len(x), 12, *x.shape[2:]))
                o[:, 3] = 2
                return o

        logits, audit = sliding_predict(
            np.zeros((65, 66, 67), np.float32), Constant(), overlap=0.5
        )
        l, c, e = summarize_logits(logits)
        self.assertTrue(np.all(l == 3))
        self.assertTrue(np.all(c == c.flat[0]))
        self.assertEqual(len(calls), 8)
        self.assertFalse(audit["gaussian_weighting"])

    def test_explicit_cuda_unavailable(self):
        from uniform_tissue_workbench.inference import runtime_info

        with patch("torch.cuda.is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "unavailable"):
                runtime_info("cuda")


class PipelineChecks(unittest.TestCase):
    def fixture(self, root):
        u = np.zeros((9, 10, 11), np.uint8)
        u[2:7, 2:8, 2:9] = 1
        l = np.zeros_like(u)
        l[u > 0] = (np.arange(int(u.sum())) % 11) + 1
        l[1, 1, 1] = 11
        for name, a in [
            ("MRI", np.arange(u.size, dtype=np.float32).reshape(u.shape)),
            ("uniform", u),
        ]:
            nib.save(image(a), root / (name + ".nii.gz"))
        w = root / "test-weights"
        w.write_bytes(b"fixture, not model")
        return root / "MRI.nii.gz", root / "uniform.nii.gz", w, u, l

    def fake_infer(self, labels):
        def run(img, weights, out, **kwargs):
            out = Path(out)
            out.mkdir()
            save_native_labels(labels, img, out / "tissues_predicted.nii.gz")
            c = np.full(labels.shape, 0.9, np.float32)
            c[3, 3, 3] = 0.25
            c[0, 0, 0] = 0.25
            save_native_scalar(c, img, out / "model_confidence.nii.gz")
            save_native_scalar(1 - c, img, out / "model_entropy.nii.gz")
            audit = {
                "uncertainty": "Synthetic engineering fixture, not actual inference"
            }
            json_write(out / "inference.json", audit)
            return audit

        return run

    def builder(self, uniform):
        def build(*a, **kw):
            return build_case(*a, uniform_path=uniform, **kw)

        return build

    def test_end_to_end_resume_no_clipping_uncertainty_and_integrity(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            mri, u, w, mask, l = self.fixture(root)
            old = sha256(mri)
            with (
                patch(
                    "uniform_tissue_workbench.predict.verify_weights", return_value=w
                ),
                patch(
                    "uniform_tissue_workbench.inference.infer",
                    side_effect=self.fake_infer(l),
                ),
                patch(
                    "uniform_tissue_workbench.predict.build_case",
                    side_effect=self.builder(u),
                ),
            ):
                m = predict_case(mri, w, root / "prediction", make_preview=False)
                self.assertFalse(m["reference_labels_used"])
                self.assertEqual(old, sha256(mri))
                case = json.loads(
                    (root / "prediction/review_case/case.json").read_text()
                )
                self.assertEqual(case["label_role"], "prediction")
                self.assertFalse(case["original_reference_bytes_preserved"])
                self.assertFalse(case["quality"]["reference_accuracy_measured"])
                np.testing.assert_array_equal(
                    nib.load(
                        root
                        / "prediction/review_case"
                        / case["artifacts"]["tissue_labels"]
                    ).dataobj,
                    l,
                )
                self.assertEqual(
                    int(
                        np.asarray(
                            nib.load(
                                root
                                / "prediction/review_case/volumes/low_confidence.nii.gz"
                            ).dataobj
                        ).sum()
                    ),
                    1,
                )
                self.assertEqual(
                    predict_case(
                        mri, w, root / "prediction", make_preview=False, resume=True
                    ),
                    m,
                )
                with self.assertRaisesRegex(ValueError, "Resume"):
                    predict_case(
                        mri,
                        w,
                        root / "prediction",
                        make_preview=False,
                        resume=True,
                        uncertain_threshold=0.7,
                    )
            (root / "prediction/inference/inference.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "changed"):
                verify_prediction(root / "prediction")

    def test_failure_records_status_without_mutation(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            mri, u, w, mask, l = self.fixture(root)
            old = sha256(mri)
            with (
                patch(
                    "uniform_tissue_workbench.predict.verify_weights", return_value=w
                ),
                patch(
                    "uniform_tissue_workbench.inference.infer",
                    side_effect=RuntimeError("fixture failure"),
                ),
            ):
                with self.assertRaises(RuntimeError):
                    predict_case(mri, w, root / "failed")
            self.assertEqual(old, sha256(mri))
            self.assertEqual(
                json.loads((root / "failed/status.json").read_text())["status"],
                "failed",
            )
            self.assertFalse((root / "failed/prediction.json").exists())

    def test_schema_and_provenance_guard(self):
        s = json.loads((PACKAGE / "grace11_labels.json").read_text())
        self.assertEqual([r["id"] for r in s["labels"]], list(range(1, 12)))
        self.assertEqual(s["labels"][4]["name"], "Air")
        with self.assertRaisesRegex(ValueError, "provenance"):
            build_case("missing", "missing", "missing", label_role="prediction")

    def test_scene_retry_retains_previously_verified_log(self):
        from uniform_tissue_workbench.scene import build_scene
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            mri, u, w, mask, l = self.fixture(root)
            with (
                patch(
                    "uniform_tissue_workbench.predict.verify_weights", return_value=w
                ),
                patch(
                    "uniform_tissue_workbench.inference.infer",
                    side_effect=self.fake_infer(l),
                ),
                patch(
                    "uniform_tissue_workbench.predict.build_case",
                    side_effect=self.builder(u),
                ),
            ):
                predict_case(mri, w, root / "prediction", make_preview=False)
            log = root / "prediction/slicer_scene_build.log"
            log.write_text("previous verified log")
            m = verify_prediction(root / "prediction")
            m["sha256"][log.name] = sha256(log)
            json_write(root / "prediction/prediction.json", m)
            with patch(
                "uniform_tissue_workbench.scene.subprocess.run",
                return_value=SimpleNamespace(returncode=1),
            ):
                with self.assertRaisesRegex(RuntimeError, "slicer_scene_build_1.log"):
                    build_scene(root / "prediction", sys.executable)
            self.assertEqual(log.read_text(), "previous verified log")
            self.assertTrue((root / "prediction/slicer_scene_build_1.log").exists())
            verify_prediction(root / "prediction")

    def test_scene_rehash_cannot_hide_corruption(self):
        from uniform_tissue_workbench.scene import update_prediction_after_scene

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            mri, u, w, mask, l = self.fixture(root)
            with (
                patch(
                    "uniform_tissue_workbench.predict.verify_weights", return_value=w
                ),
                patch(
                    "uniform_tissue_workbench.inference.infer",
                    side_effect=self.fake_infer(l),
                ),
                patch(
                    "uniform_tissue_workbench.predict.build_case",
                    side_effect=self.builder(u),
                ),
            ):
                predict_case(mri, w, root / "prediction", make_preview=False)
            (root / "prediction/inference/model_confidence.nii.gz").write_bytes(
                b"changed"
            )
            with self.assertRaisesRegex(ValueError, "changed"):
                update_prediction_after_scene(root / "prediction")


if __name__ == "__main__":
    unittest.main()
