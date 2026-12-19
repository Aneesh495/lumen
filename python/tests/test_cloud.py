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

    def test_multi_sample_grid_still_reaches_both_edges(self):
        cloud = GaussianCloud.synthetic_cube(points_per_axis=2, cube_size=3.5)
        self.assertEqual(len(cloud), 8)
        self.assertEqual(cloud.bounding_box(), ((-1.75,) * 3, (1.75,) * 3))
        self.assertEqual(cloud.centroid(), (0.0, 0.0, 0.0))
