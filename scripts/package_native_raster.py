"""Create a deterministic, relocatable native raster source kit."""
import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZipFile, ZipInfo, ZIP_STORED

from verify_synthetic_geometry import SOURCES as GEOMETRY_SOURCES

ROOT = Path(__file__).resolve().parents[1]
SOURCES = sorted(set(GEOMETRY_SOURCES + [
    "docs/NATIVE_RASTER_INSPECTION.md",
    "docs/RASTERIZATION_PIPELINE.md",
    "scripts/package_native_raster.py",
    "scripts/verify_native_raster.py",
    "tests/native_raster_receipt.mojo",
    "tests/test_depth_map.mojo",
    "tests/test_rasterizer.mojo",
]))
MANIFEST = "SOURCE-SHA256.txt"


def archive_bytes(root):
    data = {name: (root / name).read_bytes() for name in SOURCES}
    manifest = "".join(f"{sha256(payload).hexdigest()}  {name}\n" for name,payload in data.items()).encode()
    data[MANIFEST] = manifest
    out = BytesIO()
    with ZipFile(out, "w", compression=ZIP_STORED) as z:
        for name,payload in data.items():
            info = ZipInfo(name, date_time=(1980,1,1,0,0,0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            z.writestr(info,payload)
    return out.getvalue()


def extract_checked(data, target):
    with ZipFile(BytesIO(data)) as z:
        if z.namelist() != SOURCES + [MANIFEST]:
            raise ValueError("Unexpected source manifest")
        expected = z.read(MANIFEST).decode()
        actual = "".join(f"{sha256(z.read(name)).hexdigest()}  {name}\n" for name in SOURCES)
        if expected != actual:
            raise ValueError("Source manifest mismatch")
        z.extractall(target)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt",type=Path,required=True,help="Previously verified source-run JSON")
    parser.add_argument("--archive",type=Path,required=True)
    args=parser.parse_args()
    mojo=shutil.which("mojo")
    if not mojo:
        raise RuntimeError("Pinned native compiler unavailable")
    expected=args.receipt.read_bytes()
    payload=archive_bytes(ROOT)
    if payload != archive_bytes(ROOT):
        raise RuntimeError("Nondeterministic source archive")
    with tempfile.TemporaryDirectory(prefix="lumen-native-raster-kit-") as tmp:
        extracted=Path(tmp)/"relocated"
        extract_checked(payload,extracted)
        if payload != archive_bytes(extracted):
            raise RuntimeError("Relocated source differs")
        for test in ("tests/test_depth_map.mojo","tests/test_rasterizer.mojo"):
            subprocess.run([mojo,"-I",".",test],cwd=extracted,check=True,timeout=120)
        actual=Path(tmp)/"replayed.json"
        subprocess.run([sys.executable,str(extracted/"scripts/verify_native_raster.py"),"--output",str(actual)],cwd=extracted,check=True,timeout=180)
        if actual.read_bytes()!=expected:
            raise RuntimeError("Relocated native receipt differs")
    with args.archive.open("xb") as result:
        result.write(payload)
    print(f"Relocated native raster source kit: {len(SOURCES)} files, {len(payload)} bytes, SHA256 {sha256(payload).hexdigest()}, identical native JSON")


if __name__=="__main__":
    main()
