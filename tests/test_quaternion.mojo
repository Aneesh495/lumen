"""
Unit tests for quaternion algebra, SO(3) rotations, and SLERP interpolation.
"""

from src.math.quaternion import Quatf
from src.math.vector import Vec3f
from src.core.types import PI_F32, HALF_PI_F32
from std.testing import assert_true, assert_almost_equal

def test_quaternion_hamilton_product() raises:
    # i = (0, 1, 0, 0), j = (0, 0, 1, 0), k = (0, 0, 0, 1)
    # i * j = k
    var qi = Quatf(0.0, 1.0, 0.0, 0.0)
    var qj = Quatf(0.0, 0.0, 1.0, 0.0)
    var qk = qi.mul(qj)

    assert_almost_equal(qk.w, 0.0, atol=1e-5)
    assert_almost_equal(qk.x, 0.0, atol=1e-5)
    assert_almost_equal(qk.y, 0.0, atol=1e-5)
    assert_almost_equal(qk.z, 1.0, atol=1e-5)

def test_quaternion_vector_rotation() raises:
    # Rotate (1, 0, 0) by 90 degrees around Z axis -> (0, 1, 0)
    var q_rot_z = Quatf.from_axis_angle(Vec3f(0.0, 0.0, 1.0), HALF_PI_F32)
    var v_in = Vec3f(1.0, 0.0, 0.0)
    var v_out = q_rot_z.rotate_vec(v_in)

    assert_almost_equal(v_out.x, 0.0, atol=1e-5)
    assert_almost_equal(v_out.y, 1.0, atol=1e-5)
    assert_almost_equal(v_out.z, 0.0, atol=1e-5)

    # Verify equivalent rotation matrix
    var rot_mat = q_rot_z.to_rotation_matrix()
    var v_mat_out = rot_mat.mul_vec(v_in)
    assert_almost_equal(v_mat_out.x, 0.0, atol=1e-5)
    assert_almost_equal(v_mat_out.y, 1.0, atol=1e-5)
    assert_almost_equal(v_mat_out.z, 0.0, atol=1e-5)

    # Det(R) must equal 1 for proper rotation
    assert_almost_equal(rot_mat.determinant(), 1.0, atol=1e-5)

def test_quaternion_slerp() raises:
    var q_start = Quatf.identity()
    var q_end = Quatf.from_axis_angle(Vec3f(0.0, 1.0, 0.0), HALF_PI_F32) # 90 deg around Y

    var q_mid = q_start.slerp(q_end, 0.5) # 45 deg around Y
    var v_in = Vec3f(1.0, 0.0, 0.0)
    var v_mid = q_mid.rotate_vec(v_in)

    # cos(45 deg) = sqrt(2)/2 approx 0.7071
    # sin(-45 deg) = -0.7071 in right-handed convention
    assert_almost_equal(v_mid.x, 0.707106, atol=1e-4)
    assert_almost_equal(v_mid.y, 0.0, atol=1e-4)
    assert_almost_equal(v_mid.z, -0.707106, atol=1e-4)

def test_scaled_orientation_equivalence() raises:
    # (1,0,0,1)/sqrt(2) represents the exact quarter-turn around Z.
    # Both extreme representable coefficient scales must have the same
    # orientation, and multiplying by the algebraic inverse gives identity.
    var scale = Float32(1e-20)
    for _ in range(2):
        var q = Quatf(scale, 0.0, 0.0, scale)
        var normed = q.normalized()
        assert_almost_equal(normed.w, Float32(0.70710678), atol=1e-5)
        assert_almost_equal(normed.z, Float32(0.70710678), atol=1e-5)
        var rotated = q.rotate_vec(Vec3f(1.0, 0.0, 0.0))
        assert_almost_equal(rotated.x, Float32(0.0), atol=1e-5)
        assert_almost_equal(rotated.y, Float32(1.0), atol=1e-5)
        var matrix = q.to_rotation_matrix()
        assert_almost_equal(matrix.m00, Float32(0.0), atol=1e-5)
        assert_almost_equal(matrix.m10, Float32(1.0), atol=1e-5)
        var product = q.mul(q.inverse())
        assert_almost_equal(product.w, Float32(1.0), atol=1e-5)
        assert_almost_equal(product.z, Float32(0.0), atol=1e-5)
        scale = Float32(1e20)

    var zero = Quatf(0.0, 0.0, 0.0, 0.0)
    var fallback = zero.rotate_vec(Vec3f(1.0, 2.0, 3.0))
    assert_almost_equal(fallback.x, Float32(1.0), atol=1e-5)
    assert_almost_equal(fallback.y, Float32(2.0), atol=1e-5)
    assert_almost_equal(fallback.z, Float32(3.0), atol=1e-5)


def main() raises:
    print("Testing Quaternion Hamilton Product...")
    test_quaternion_hamilton_product()
    print("Testing Quaternion Vector Rotation...")
    test_quaternion_vector_rotation()
    print("Testing Quaternion SLERP...")
    test_quaternion_slerp()
    print("Testing scale-invariant synthetic orientation...")
    test_scaled_orientation_equivalence()
    print("All quaternion tests passed successfully!")
