"""Native stable unsigned-key sorting, independent of rendering inputs."""

from src.raster.radix_sort import radix_sort_64bit
from src.core.buffer import UInt64Buffer, IntBuffer
from std.collections import List
from std.testing import assert_true


def check_case(input_keys: List[UInt64]) raises:
    var n = len(input_keys)
    var keys = UInt64Buffer(n, 0)
    var values = IntBuffer(n, 0)
    var expected = List[Int](capacity=n)
    for i in range(n):
        keys.set(i, input_keys[i])
        values.set(i, i)
        expected.append(i)
    # Stable insertion sort on indices is a structurally independent oracle.
    for i in range(1, n):
        var j = i
        while j > 0 and input_keys[expected[j - 1]] > input_keys[expected[j]]:
            var old = expected[j - 1]
            expected[j - 1] = expected[j]
            expected[j] = old
            j -= 1
    radix_sort_64bit(keys, values)
    for i in range(n):
        assert_true(values.get(i) == expected[i], "stable payload permutation")
        assert_true(keys.get(i) == input_keys[expected[i]], "unsigned key order")


def main() raises:
    var max_key = UInt64(0xFFFFFFFFFFFFFFFF)
    var alphabet = List[UInt64]()
    alphabet.append(0)
    alphabet.append(UInt64(1) << 32)
    alphabet.append(UInt64(1) << 63)
    alphabet.append(max_key)
    var checked = 0
    var possibilities = 1
    for length in range(6):
        for code in range(possibilities):
            var digits = code
            var input_keys = List[UInt64](capacity=length)
            for _ in range(length):
                input_keys.append(alphabet[digits % 4])
                digits //= 4
            check_case(input_keys)
            checked += 1
        possibilities *= 4
    assert_true(checked == 1365, "complete bounded word enumeration")
    print("Native stable radix sort: 1365 unsigned-key/payload cases passed")
