import unittest

from lumen.camera import Camera, CameraTrajectory


class CameraTrajectoryTests(unittest.TestCase):
    def test_interpolation_preserves_projection_endpoints(self):
        a = Camera(position=(0, 0, 3), target=(0, 0, 0), up=(0, 1, 0),
                   fov_x_deg=50, fov_y_deg=40, near_plane=0.25, far_plane=80)
        b = Camera(position=(4, 2, 1), target=(1, 1, 0), up=(0, 0, 1),
                   fov_x_deg=90, fov_y_deg=60, near_plane=0.75, far_plane=160)

        for t, expected in [(-0.5, a), (0, a), (1, b), (1.5, b)]:
            with self.subTest(t=t):
                result = CameraTrajectory.interpolate(a, b, t)
                self.assertEqual(vars(result), vars(expected))
                self.assertEqual(result.view_matrix_4x4(), expected.view_matrix_4x4())

        middle = CameraTrajectory.interpolate(a, b, 0.5)
        self.assertEqual(middle.up, [0, 0.5, 0.5])
        self.assertEqual((middle.fov_x_deg, middle.fov_y_deg), (70, 50))
        self.assertEqual((middle.near_plane, middle.far_plane), (0.5, 120))


class CameraNormalizationTests(unittest.TestCase):
    def test_large_finite_direction_does_not_collapse_view_basis(self):
        scaled = Camera(position=(0, 0, 0), target=(1e200, 2e200, -2e200))
        reference = Camera(position=(0, 0, 0), target=(1, 2, -2))
        for actual, expected in zip(scaled.forward_vector(), reference.forward_vector()):
            self.assertAlmostEqual(actual, expected)
        for row, reference_row in zip(scaled.view_matrix_4x4(), reference.view_matrix_4x4()):
            for actual, expected in zip(row, reference_row):
                self.assertAlmostEqual(actual, expected)

    def test_scaling_the_up_vector_preserves_the_look_at_basis(self):
        scaled = Camera(up=(1e200, 2e200, 0))
        reference = Camera(up=(1, 2, 0))
        for row, reference_row in zip(scaled.view_matrix_4x4(), reference.view_matrix_4x4()):
            for actual, expected in zip(row, reference_row):
                self.assertAlmostEqual(actual, expected)
