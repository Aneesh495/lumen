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
