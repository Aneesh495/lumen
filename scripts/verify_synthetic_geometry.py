"""Build and verify a finite source-bound native Lumen geometry package."""
import argparse
import hashlib
import io
import itertools
import math
import pathlib
import shutil
import subprocess
import tempfile
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
SOURCES = [
    "LICENSE",
    "docs/SYNTHETIC_GEOMETRY.md",
    "scripts/verify_synthetic_geometry.py",
    "src/core/__init__.mojo",
    "src/core/buffer.mojo",
    "src/core/config.mojo",
    "src/core/error.mojo",
    "src/core/types.mojo",
    "src/math/__init__.mojo",
    "src/math/cholesky.mojo",
    "src/math/covariance.mojo",
    "src/math/matrix.mojo",
    "src/math/projection.mojo",
    "src/math/quaternion.mojo",
    "src/math/spherical_harmonics.mojo",
    "src/math/vector.mojo",
    "src/raster/__init__.mojo",
    "src/raster/binning.mojo",
    "src/raster/compositor.mojo",
    "src/raster/culling.mojo",
    "src/raster/depth_map.mojo",
    "src/raster/pipeline.mojo",
    "src/raster/radix_sort.mojo",
    "src/raster/tile.mojo",
    "src/scene/__init__.mojo",
    "src/scene/camera.mojo",
    "src/scene/datasets.mojo",
    "src/scene/gaussian.mojo",
    "src/scene/gaussian_cloud.mojo",
    "src/scene/ply.mojo",
    "src/scene/trajectory.mojo",
    "tests/synthetic_geometry_receipt.mojo",
    "tests/test_cholesky.mojo",
    "tests/test_compositor.mojo",
    "tests/test_covariance.mojo",
    "tests/test_projection.mojo",
    "tests/test_quaternion.mojo"
]
TESTS = (
    "tests/test_cholesky.mojo", "tests/test_quaternion.mojo",
    "tests/test_projection.mojo", "tests/test_compositor.mojo",
    "tests/test_covariance.mojo",
)


def package():
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_STORED) as archive:
        for name in SOURCES:
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.external_attr = 0o100644 << 16
            archive.writestr(info, (ROOT / name).read_bytes())
    return out.getvalue()


def verify(output):
    # Independent closed-form quarter-turn matrices; no renderer code in oracle.
    rotations = ((1, 0, 0), (0, 0, -1), (0, 1, 0))
    screen = ((4, 0, 16), (16, 0, 9), (9, 0, 4))
    seen = set()
    for line in output.splitlines():
        fields = line.split()
        if len(fields) != 16 or fields[0] != "GEOM":
            raise ValueError("Malformed native geometry row")
        label = tuple(map(int, fields[1:4]))
        axis, orientation, covariance = label
        if axis not in range(3) or orientation not in range(5) or covariance not in range(5) or label in seen:
            raise ValueError("Unknown or duplicate case")
        seen.add(label)
        expected = (*rotations[axis], *screen[axis], 3, 1, 2/3, -1/3, 2/3, 0.8 * math.exp(-0.5))
        for actual, wanted in zip(map(float, fields[4:]), expected, strict=True):
            if not math.isclose(actual, wanted, rel_tol=2e-5, abs_tol=2e-5):
                raise ValueError(f"Geometry mismatch {label}: {actual} != {wanted}")
    if seen != set(itertools.product(range(3), range(5), range(5))):
        raise ValueError("Incomplete finite geometry receipt")
    return len(seen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=pathlib.Path, help="Write verified source ZIP to a new file")
    args = parser.parse_args()
    mojo = shutil.which("mojo")
    if mojo is None:
        raise RuntimeError("Mojo compiler not available")
    data = package()
    if package() != data:
        raise RuntimeError("Source archive differs across builds")
    with tempfile.TemporaryDirectory(prefix="lumen-geometry-") as directory:
        root = pathlib.Path(directory)
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            if z.namelist() != SOURCES:
                raise RuntimeError("Incomplete source manifest")
            z.extractall(root)
        for test in TESTS:
            subprocess.run([mojo, "-I", ".", test], cwd=root, check=True, timeout=120)
        binary = root / "geometry-preview"
        subprocess.run([mojo, "build", "-I", ".", "tests/synthetic_geometry_receipt.mojo", "-o", str(binary)],
                       cwd=root, check=True, timeout=120)
        output = subprocess.check_output([str(binary)], cwd=root, text=True, timeout=30)
        count = verify(output)
        lines = output.splitlines()
        for bad in (lines[:-1], lines + [lines[-1]],
                    [lines[0].rsplit(" ", 1)[0] + " 0.2", *lines[1:]]):
            try:
                verify("\n".join(bad))
            except ValueError:
                pass
            else:
                raise RuntimeError("Bad geometry receipt passed")
    if args.archive:
        with args.archive.open("xb") as out:
            out.write(data)
    print(f"Detached native Lumen geometry: {count} cases, {12 * count} scalar checks, "
          f"{len(TESTS)} native suites, 3 corrupt receipts rejected; {len(SOURCES)} source files "
          f"SHA256 {hashlib.sha256(data).hexdigest()}")


if __name__ == "__main__":
    main()
