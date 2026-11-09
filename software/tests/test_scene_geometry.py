from pathlib import Path
import itertools, sys, unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uniform_tissue_workbench.scene_geometry import choose_scene_affine


class SceneGeometryChecks(unittest.TestCase):
    def test_all48_lossless_reorderings_with_explicit_frame_choice(self):
        source_shape = (9, 10, 11)
        for perm in itertools.permutations(range(3)):
            for signs in itertools.product([-1, 1], repeat=3):
                mapping = np.zeros((4, 4), int)
                mapping[3, 3] = 1
                for scene_axis, source_axis in enumerate(perm):
                    mapping[source_axis, scene_axis] = signs[scene_axis]
                    mapping[source_axis, 3] = (
                        0 if signs[scene_axis] > 0 else source_shape[source_axis] - 1
                    )
                source = np.diag([0.8, 1.1, 1.4, 1.0])
                source[0, 0] *= np.linalg.det(mapping[:3, :3])
                selected = source.copy()
                selected[0, 3] = 0.003
                reader = source @ mapping
                result, audit = choose_scene_affine(
                    selected,
                    {"qform": source, "sform": selected},
                    source_shape,
                    reader,
                    tuple(source_shape[k] for k in perm),
                )
                self.assertTrue(np.allclose(result, selected @ mapping), (perm, signs))
                self.assertEqual(audit["scene_IJK_to_source_IJK"], mapping.tolist())
                self.assertEqual(audit["matched_reader_form"], "qform")
                self.assertFalse(audit["MRI_resampled"])

    def test_no_matrix_mutation(self):
        a = np.eye(4)
        before = a.copy()
        choose_scene_affine(a, {"sform": a}, (4, 5, 6), a, (4, 5, 6))
        self.assertTrue(np.array_equal(a, before))

    def test_unexplained_translation_rejected(self):
        a = np.eye(4)
        reader = a.copy()
        reader[0, 3] = 0.4
        with self.assertRaises(ValueError):
            choose_scene_affine(a, {"sform": a}, (4, 5, 6), reader, (4, 5, 6))

    def test_crop_rejected(self):
        a = np.eye(4)
        with self.assertRaises(ValueError):
            choose_scene_affine(a, {"sform": a}, (4, 5, 6), a, (4, 5, 5))

    def test_selected_frame_handedness_change_rejected(self):
        a = np.eye(4)
        selected = a.copy()
        selected[0, 0] = -1
        with self.assertRaises(ValueError):
            choose_scene_affine(selected, {"sform": a}, (4, 5, 6), a, (4, 5, 6))

    def test_bad_metadata(self):
        a = np.eye(4)
        for shape in [(1, 2), (True, 4, 5), (1, 0, 2)]:
            with self.assertRaises(ValueError):
                choose_scene_affine(a, {"sform": a}, shape, a, (4, 5, 6))
        with self.assertRaises(ValueError):
            choose_scene_affine(a, {}, (4, 5, 6), a, (4, 5, 6))


if __name__ == "__main__":
    unittest.main(verbosity=2)
