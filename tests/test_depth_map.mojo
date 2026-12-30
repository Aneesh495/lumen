"""
Unit tests for depth buffer accumulation and surface normal extraction.
"""

from src.raster.depth_map import DepthMap, valid_depth_normal
from src.math.vector import Vec3f
from std.testing import assert_true, assert_almost_equal

def test_flat_surface_normals() raises:
    # 5x5 depth map with constant depth 10.0
    var depth = DepthMap(5, 5)
    for y in range(5):
        for x in range(5):
            depth.set_depth(x, y, 10.0)

    # Normal at center (2, 2) must be directly toward viewer: (0, 0, 1)
    var n = depth.extract_normal(2, 2)
    assert_almost_equal(n.x, Float32(0.0), atol=1e-5)
    assert_almost_equal(n.y, Float32(0.0), atol=1e-5)
    assert_almost_equal(n.z, Float32(1.0), atol=1e-5)

def test_slanted_surface_normals() raises:
    # Depth increases linearly with X: z = x
    var depth = DepthMap(5, 5)
    for y in range(5):
        for x in range(5):
            depth.set_depth(x, y, Float32(x))

    # dz/dx = (z[x+1] - z[x-1]) / 2 = (3 - 1) / 2 = 1.0
    # normal = (-1, 0, 1) / sqrt(2) approx (-0.7071, 0, 0.7071)
    var n = depth.extract_normal(2, 2)
    assert_almost_equal(n.x, Float32(-0.707106), atol=1e-4)
    assert_almost_equal(n.y, Float32(0.0), atol=1e-4)
    assert_almost_equal(n.z, Float32(0.707106), atol=1e-4)


def test_valid_depth_planes() raises:
    # 25 synthetic slopes, 35 samples each. Every edge must retain the same slope.
    for sx in range(-2, 3):
        for sy in range(-2, 3):
            var depth = DepthMap(7, 5)
            var expected = Vec3f(-Float32(sx), -Float32(sy), 1.0).normalized()
            for y in range(5):
                for x in range(7):
                    depth.set_depth(x, y, 30.0 + Float32(sx*x + sy*y))
            for y in range(5):
                for x in range(7):
                    var actual = valid_depth_normal(depth.buffer, 7, 5, x, y)
                    assert_almost_equal(actual.x, expected.x, atol=1e-6)
                    assert_almost_equal(actual.y, expected.y, atol=1e-6)
                    assert_almost_equal(actual.z, expected.z, atol=1e-6)
    var hole = DepthMap(3, 3)
    hole.set_depth(1, 1, 10.0)
    hole.set_depth(2, 1, 12.0)
    hole.set_depth(1, 0, 9.0)
    var n = valid_depth_normal(hole.buffer, 3, 3, 1, 1)
    var expected = Vec3f(-2.0, -1.0, 1.0).normalized()
    assert_almost_equal(n.x, expected.x, atol=1e-6)
    assert_almost_equal(n.y, expected.y, atol=1e-6)
    assert_almost_equal(n.z, expected.z, atol=1e-6)
    var absent = valid_depth_normal(hole.buffer, 3, 3, 0, 1)
    assert_true(absent.x == 0.0 and absent.y == 0.0 and absent.z == 0.0)
    var wide = DepthMap(2, 1)
    wide.set_depth(0, 0, 1.0)
    wide.set_depth(1, 0, 1e30)
    var stable = valid_depth_normal(wide.buffer, 2, 1, 0, 0)
    assert_almost_equal(stable.x, Float32(-1.0), atol=1e-6)
    assert_true(stable.z > 0.0)
    var strip = DepthMap(1, 5)
    for y in range(5):
        strip.set_depth(0, y, Float32(y+1))
    for y in range(5):
        var normal = valid_depth_normal(strip.buffer, 1, 5, 0, y)
        assert_almost_equal(normal.x, Float32(0.0), atol=1e-6)
        assert_almost_equal(normal.y, Float32(-0.70710678), atol=1e-6)
        assert_almost_equal(normal.z, Float32(0.70710678), atol=1e-6)


def main() raises:
    print("Testing valid optical depth planes, holes, and degenerate dimensions...")
    test_valid_depth_planes()

    print("Testing Flat Surface Normals...")
    test_flat_surface_normals()
    print("Testing Slanted Surface Normals...")
    test_slanted_surface_normals()
    print("All depth map tests passed successfully!")
