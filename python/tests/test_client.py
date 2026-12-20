"""
Unit and integration test suite for Lumen Python SDK.
"""

import os
import unittest
import tempfile
import math

from lumen import (
    Camera,
    CameraTrajectory,
    GaussianCloud,
    Gaussian3D,
    LumenEngine,
    RasterizerConfig,
    export_ppm,
    export_depth_visualization,
    ascii_render,
)


class TestLumenCamera(unittest.TestCase):
    def test_camera_forward(self):
        cam = Camera(position=(0.0, 0.0, 5.0), target=(0.0, 0.0, 0.0))
        f = cam.forward_vector()
        self.assertAlmostEqual(f[0], 0.0, places=5)
        self.assertAlmostEqual(f[1], 0.0, places=5)
        self.assertAlmostEqual(f[2], -1.0, places=5)

    def test_view_matrix_identity(self):
        cam = Camera(position=(0.0, 0.0, 0.0), target=(0.0, 0.0, -1.0))
        mat = cam.view_matrix_4x4()
        self.assertEqual(len(mat), 4)
        self.assertEqual(len(mat[0]), 4)
        self.assertAlmostEqual(mat[3][3], 1.0, places=5)

    def test_parallel_or_zero_up_keeps_view_basis_orthonormal(self):
        for target, up in (
            ((1.0, 0.0, 0.0), (1.0, 0.0, 0.0)),
            ((0.0, 1.0, 0.0), (0.0, -1.0, 0.0)),
            ((1.0, 2.0, 3.0), (0.0, 0.0, 0.0)),
        ):
            with self.subTest(target=target, up=up):
                rows = Camera(position=(0.0, 0.0, 0.0), target=target, up=up).view_matrix_4x4()
                assert len(rows) == 4
                for i in range(3):
                    for j in range(3):
                        dot = sum(a * b for a, b in zip(rows[i][:3], rows[j][:3]))
                        self.assertAlmostEqual(dot, 1.0 if i == j else 0.0)

    def test_orbit_trajectory(self):
        cams = CameraTrajectory.orbit(target=(0.0, 0.0, 0.0), radius=4.0, num_frames=12)
        self.assertEqual(len(cams), 12)
        for c in cams:
            dx = c.position[0]
            dz = c.position[2]
            dist_xz = math.sqrt(dx * dx + dz * dz)
            self.assertGreater(dist_xz, 0.5)

    def test_camera_interpolation(self):
        c1 = Camera(position=(0.0, 0.0, 2.0))
        c2 = Camera(position=(0.0, 0.0, 4.0))
        mid = CameraTrajectory.interpolate(c1, c2, 0.5)
        self.assertAlmostEqual(mid.position[2], 3.0, places=5)


class TestLumenCloud(unittest.TestCase):
    def test_ply_round_trip_preserves_optional_sh_coefficients(self):
        splat = Gaussian3D(sh_coeffs=[i / 100 for i in range(48)])
        cloud = GaussianCloud([splat, Gaussian3D()])
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "scene.ply")
            cloud.save_ply(path)
            restored = GaussianCloud.load_ply(path)
        self.assertEqual(restored.splats[0].sh_coeffs, splat.sh_coeffs)
        self.assertEqual(restored.splats[1].sh_coeffs, [0.0] * 48)

    def test_cube_generation(self):
        cube = GaussianCloud.synthetic_cube(points_per_axis=3, cube_size=2.0)
        self.assertEqual(len(cube), 27)
        bbox = cube.bounding_box()
        self.assertAlmostEqual(bbox[0][0], -1.0, places=5)
        self.assertAlmostEqual(bbox[1][0], 1.0, places=5)
        cen = cube.centroid()
        self.assertAlmostEqual(cen[0], 0.0, places=5)
        self.assertAlmostEqual(cen[1], 0.0, places=5)
        self.assertAlmostEqual(cen[2], 0.0, places=5)

    def test_sphere_generation(self):
        sphere = GaussianCloud.synthetic_sphere(point_count=50, radius=2.0)
        self.assertEqual(len(sphere), 50)

    def test_ply_vertex_fields_follow_header_order(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            ply_path = os.path.join(tmp_dir, "reordered.ply")
            with open(ply_path, "w", encoding="utf-8") as ply:
                ply.write(
                    "ply\nformat ascii 1.0\nelement vertex 1\n"
                    "property float z\nproperty float x\nproperty float y\n"
                    "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
                    "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
                    "property float opacity\n"
                    "property float f_dc_2\nproperty float f_dc_1\nproperty float f_dc_0\n"
                    "end_header\n3 1 2 .1 .2 .3 1 0 0 0 .75 .6 .5 .4\n"
                )
            splat, = GaussianCloud.load_ply(ply_path).splats
            self.assertEqual(splat.position, (1., 2., 3.))
            self.assertEqual(splat.scale, (.1, .2, .3))
            self.assertEqual(splat.rotation, (1., 0., 0., 0.))
            self.assertEqual(splat.opacity, .75)
            self.assertEqual(splat.sh_coeffs[:3], [.4, .5, .6])

    def test_ply_roundtrip(self):
        cloud = GaussianCloud.synthetic_cube(points_per_axis=2, cube_size=1.0)
        with tempfile.NamedTemporaryFile(suffix=".ply", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            cloud.save_ply(tmp_path)
            loaded = GaussianCloud.load_ply(tmp_path)
            self.assertEqual(len(loaded), len(cloud))
            self.assertAlmostEqual(loaded.splats[0].position[0], cloud.splats[0].position[0], places=4)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)


class TestLumenEngine(unittest.TestCase):
    def test_invalid_projection_parameters_fail_before_rendering(self):
        cloud = GaussianCloud.synthetic_cube(points_per_axis=1, cube_size=1.)
        for config_values, camera_values, error in (
            ({"gaussian_radius_sigma": 0.0}, {}, "gaussian_radius_sigma"),
            ({"gaussian_radius_sigma": math.nan}, {}, "gaussian_radius_sigma"),
            ({"early_termination_alpha": 0.0}, {}, "early_termination_alpha"),
            ({"early_termination_alpha": 1.1}, {}, "early_termination_alpha"),
            ({"near_plane": 5., "far_plane": 2.}, {}, "near_plane"),
            ({"far_plane": math.inf}, {}, "far_plane"),
            ({}, {"fov_y_deg": 0.0}, "fov_y_deg"),
            ({}, {"fov_y_deg": 180.0}, "fov_y_deg"),
            ({}, {"fov_y_deg": math.nan}, "fov_y_deg"),
        ):
            with self.subTest(config=config_values, camera=camera_values):
                cfg = RasterizerConfig(image_width=12, image_height=12, **config_values)
                with self.assertRaisesRegex(ValueError, error):
                    LumenEngine(cfg).render(cloud, Camera(**camera_values))

    def test_faint_overlapping_splats_accumulate_before_rgb_quantization(self):
        # Every splat contributes less than one RGB byte on its own, but the
        # center must not stay black when their contributions accumulate.
        cloud = GaussianCloud([Gaussian3D(opacity=0.005) for _ in range(100)])
        camera = Camera(position=(0.0, 0.0, 2.0))
        expected_alpha = 1 - 0.995**100
        expected_rgb = int(0.5 * expected_alpha * 255)

        for tile_size in (1, 3, 16):
            with self.subTest(tile_size=tile_size):
                cfg = RasterizerConfig(image_width=8, image_height=6, tile_size=tile_size)
                output = LumenEngine(cfg).render(cloud, camera)
                center = 3 * 8 + 4
                self.assertEqual(output.rgb_bytes[3 * center:3 * center + 3], bytes([expected_rgb]) * 3)
                self.assertAlmostEqual(output.alpha_values[center], expected_alpha)
                self.assertEqual(output.rgb_bytes[:3], b"\x00\x00\x00")

    def test_rasterize_scene(self):
        cfg = RasterizerConfig(
            image_width=80,
            image_height=60,
            tile_size=16,
            near_plane=0.1,
            far_plane=50.0,
        )
        engine = LumenEngine(cfg)
        cube = GaussianCloud.synthetic_cube(points_per_axis=3, cube_size=1.0)
        cam = Camera(position=(0.0, 0.0, 2.5), target=(0.0, 0.0, 0.0))

        res = engine.render(cube, cam)
        self.assertEqual(res.width, 80)
        self.assertEqual(res.height, 60)
        self.assertEqual(len(res.rgb_bytes), 80 * 60 * 3)
        self.assertEqual(len(res.depth_values), 80 * 60)
        self.assertEqual(len(res.alpha_values), 80 * 60)

        # Check stats
        self.assertEqual(res.stats["total_splats"], 27)
        self.assertGreater(res.stats["visible_splats"], 0)
        self.assertGreater(res.stats["touched_tiles"], 0)

        # Center pixel should have received alpha
        mid_idx = (60 // 2) * 80 + (80 // 2)
        self.assertGreater(res.alpha_values[mid_idx], 0.0)

        # Test ascii render
        ascii_art = ascii_render(res.width, res.height, res.alpha_values, 30, 15)
        self.assertIsInstance(ascii_art, str)
        self.assertGreater(len(ascii_art), 0)

    def test_image_export(self):
        cfg = RasterizerConfig(image_width=40, image_height=30)
        engine = LumenEngine(cfg)
        cube = GaussianCloud.synthetic_cube(points_per_axis=2, cube_size=0.8)
        cam = Camera(position=(0.0, 0.0, 2.0))
        res = engine.render(cube, cam)

        with tempfile.TemporaryDirectory() as tmp_dir:
            ppm_path = os.path.join(tmp_dir, "render.ppm")
            depth_path = os.path.join(tmp_dir, "depth.ppm")

            export_ppm(ppm_path, res.width, res.height, res.rgb_bytes)
            self.assertTrue(os.path.exists(ppm_path))
            self.assertGreater(os.path.getsize(ppm_path), 0)

            export_depth_visualization(depth_path, res.width, res.height, res.depth_values)
            self.assertTrue(os.path.exists(depth_path))
            self.assertGreater(os.path.getsize(depth_path), 0)


if __name__ == "__main__":
    unittest.main()
