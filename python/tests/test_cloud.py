"""Tests for the SDK's procedural splat fixtures."""

import unittest

from lumen.cloud import GaussianCloud


class SyntheticCubeTests(unittest.TestCase):
    def test_single_sample_is_centered_and_neutral(self):
        for size in (1.0, 3.5):
            with self.subTest(size=size):
                cloud = GaussianCloud.synthetic_cube(points_per_axis=1, cube_size=size)
                self.assertEqual(len(cloud), 1)
                self.assertEqual(cloud.centroid(), (0.0, 0.0, 0.0))
                self.assertEqual(cloud.splats[0].sh_coeffs[:3], [0.0, 0.0, 0.0])
                self.assertTrue(all(value > 0 for value in cloud.splats[0].scale))

    def test_invalid_cube_dimensions(self):
        for count, size in ((0, 1), (-1, 1), (True, 1), (2.5, 1),
                            (3, 0), (3, -1), (3, float("nan")), (3, float("inf"))):
            with self.subTest(count=count, size=size):
                with self.assertRaises(ValueError):
                    GaussianCloud.synthetic_cube(count, size)

    def test_multi_sample_grid_still_reaches_both_edges(self):
        cloud = GaussianCloud.synthetic_cube(points_per_axis=2, cube_size=3.5)
        self.assertEqual(len(cloud), 8)
        self.assertEqual(cloud.bounding_box(), ((-1.75,) * 3, (1.75,) * 3))
        self.assertEqual(cloud.centroid(), (0.0, 0.0, 0.0))


class SyntheticSphereTests(unittest.TestCase):
    def test_invalid_fixture_dimensions(self):
        for count, radius in ((0, 1), (-1, 1), (True, 1), (2.5, 1),
                              (3, 0), (3, -1), (3, float("nan")), (3, float("inf"))):
            with self.subTest(count=count, radius=radius):
                with self.assertRaises(ValueError):
                    GaussianCloud.synthetic_sphere(count, radius)

    def test_valid_sphere_has_finite_positions_and_positive_scale(self):
        import math
        cloud = GaussianCloud.synthetic_sphere(8, 2.0)
        self.assertEqual(len(cloud), 8)
        for splat in cloud.splats:
            self.assertAlmostEqual(math.sqrt(sum(x*x for x in splat.position)), 2.0)
            self.assertTrue(all(x > 0 for x in splat.scale))


class PlyPrecisionTests(unittest.TestCase):
    def test_ascii_roundtrip_preserves_submicron_scale_and_float_values(self):
        import tempfile
        from pathlib import Path
        from lumen.cloud import Gaussian3D
        original = Gaussian3D(
            position=(1.23456789012345, -0.000000123, 123456789.12345679),
            scale=(1e-10, 2e-8, 3.141592653589793e-7),
            rotation=(0.12345678912345, 0.0, -0.98765432198765, 0.0),
            opacity=0.876543219876,
            sh_coeffs=[1e-8, -2e-9, 3.141592653589793] + [0.0] * 45)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "precise.ply"
            GaussianCloud([original]).save_ply(str(path))
            restored, = GaussianCloud.load_ply(str(path)).splats
        self.assertEqual(restored, original)
