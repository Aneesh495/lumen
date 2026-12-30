"""
Unit tests for front-to-back alpha blending, transmittance decay, and early ray termination.
"""

from src.raster.compositor import PixelAccumulator, compute_gaussian_pixel_alpha
from src.math.projection import Covariance2D
from src.math.vector import Vec3f
from std.testing import assert_true, assert_almost_equal

def test_single_splat_compositing() raises:
    var acc = PixelAccumulator()

    # Red splat with alpha = 0.6 at depth = 5.0
    var c_red = Vec3f(1.0, 0.0, 0.0)
    var terminated = acc.blend(c_red, Float32(0.6), Float32(5.0))

    assert_true(not terminated, "Pixel should not be saturated yet")
    assert_almost_equal(acc.color.x, Float32(0.6), atol=1e-5)
    assert_almost_equal(acc.color.y, Float32(0.0), atol=1e-5)
    assert_almost_equal(acc.color.z, Float32(0.0), atol=1e-5)
    assert_almost_equal(acc.transmittance, Float32(0.4), atol=1e-5)
    assert_almost_equal(acc.alpha, Float32(0.6), atol=1e-5)
    assert_almost_equal(acc.depth, Float32(3.0), atol=1e-5) # 5.0 * 0.6 = 3.0

def test_two_splat_order() raises:
    var acc = PixelAccumulator()

    # Front splat: Green (0, 1, 0), alpha = 0.5
    _ = acc.blend(Vec3f(0.0, 1.0, 0.0), Float32(0.5), Float32(2.0))

    # Back splat: Blue (0, 0, 1), alpha = 0.8
    _ = acc.blend(Vec3f(0.0, 0.0, 1.0), Float32(0.8), Float32(4.0))

    # Expected:
    # Green contribution: 0.5 * 1.0 = 0.5
    # Blue contribution: 0.8 * 0.5 (remaining T) = 0.4
    # Total T = 0.5 * (1 - 0.8) = 0.1
    assert_almost_equal(acc.color.y, Float32(0.5), atol=1e-5)
    assert_almost_equal(acc.color.z, Float32(0.4), atol=1e-5)
    assert_almost_equal(acc.transmittance, Float32(0.1), atol=1e-5)

def test_early_ray_termination() raises:
    var acc = PixelAccumulator()

    # Blend 10 opaque splats
    for _ in range(10):
        _ = acc.blend(Vec3f(1.0, 1.0, 1.0), Float32(0.9), Float32(1.0))

    # Transmittance drops as 0.1^10 = 10^-10 < 1e-4
    assert_true(acc.is_saturated(), "Ray must be early terminated due to opacity saturation")

def test_synthetic_gaussian_alpha_keeps_normalized_radius() raises:
    var small = Covariance2D(1e-10, 0.0, 1e-10).inverse()
    var ordinary = Covariance2D(1.0, 0.0, 1.0).inverse()
    var a = compute_gaussian_pixel_alpha(1e-5, 0.0, 0.0, 0.0, small, 0.8)
    var b = compute_gaussian_pixel_alpha(1.0, 0.0, 0.0, 0.0, ordinary, 0.8)
    assert_almost_equal(a, b, atol=1e-5)
    assert_almost_equal(a, Float32(0.48522453), atol=1e-5)
    assert_true(compute_gaussian_pixel_alpha(4e-5, 0.0, 0.0, 0.0, small, 0.8) == 0.0)



def test_conditional_depth_constant_across_opacity() raises:
    for d in range(1, 8):
        for i in range(1, 7):
            var depth = Float32(d) * 1.25
            var opacity = Float32(i) * 0.004
            var acc = PixelAccumulator()
            for j in range(5):
                _ = acc.blend(Vec3f(0.5), opacity * Float32(j + 1), depth)
            assert_almost_equal(acc.conditional_depth(), depth, atol=1e-6)
    var empty = PixelAccumulator()
    assert_true(empty.conditional_depth() == 0.0)

def main() raises:
    print("Testing uniform optical depth under low-opacity accumulation...")
    test_conditional_depth_constant_across_opacity()

    print("Testing Single Splat Compositing...")
    test_single_splat_compositing()
    print("Testing Two Splat Front-to-Back Ordering...")
    test_two_splat_order()
    print("Testing Early Ray Termination...")
    test_early_ray_termination()
    print("Testing synthetic Gaussian normalized radius...")
    test_synthetic_gaussian_alpha_keeps_normalized_radius()
    print("All compositor tests passed successfully!")
