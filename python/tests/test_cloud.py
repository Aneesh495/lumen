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
