"""Finite synthetic renderer-math receipt using actual native Lumen primitives."""

from src.math.vector import Vec3f
from src.math.matrix import Mat3x3f
from src.math.quaternion import Quatf
from src.math.covariance import Covariance3D
from src.math.projection import Covariance2D, compute_ewa_covariance
from src.math.cholesky import solve_eigenvalues_2x2
from src.raster.compositor import compute_gaussian_pixel_alpha
from std.math import sqrt


def sample_scale(index: Int) -> Float32:
    if index == 0:
        return Float32(1e-20)
    if index == 1:
        return Float32(1e-10)
    if index == 2:
        return Float32(1.0)
    if index == 3:
        return Float32(1e10)
    return Float32(1e20)


def main():
    for axis in range(3):
        for orientation_index in range(5):
            var amplitude = sample_scale(orientation_index)
            var q = Quatf(amplitude, 0.0, 0.0, 0.0)
            if axis == 0:
                q.x = amplitude
            elif axis == 1:
                q.y = amplitude
            else:
                q.z = amplitude
            var rotated = q.rotate_vec(Vec3f(1.0, 0.0, 0.0))
            var cov3 = Covariance3D.from_scale_and_rotation(Vec3f(2.0, 3.0, 4.0), q)
            var screen = compute_ewa_covariance(cov3, Vec3f(0.0, 0.0, 10.0), Mat3x3f(), 10.0, 10.0, 0.0)
            for covariance_index in range(5):
                var scale = sample_scale(covariance_index)
                var c = Covariance2D(2.0 * scale, scale, 2.0 * scale)
                var e = solve_eigenvalues_2x2(c)
                var inv = c.inverse()
                var radial = Covariance2D(scale, 0.0, scale).inverse()
                var alpha = compute_gaussian_pixel_alpha(sqrt(scale), 0.0, 0.0, 0.0, radial, 0.8)
                print("GEOM", axis, orientation_index, covariance_index,
                      rotated.x, rotated.y, rotated.z,
                      screen.c00, screen.c01, screen.c11,
                      e.lambda_max / scale, e.lambda_min / scale,
                      inv.c00 * scale, inv.c01 * scale, inv.c11 * scale,
                      alpha)
