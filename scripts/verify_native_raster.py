"""Compile the actual Mojo rasterizer and independently verify finite synthetic pixels."""
import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
WIDTH, HEIGHT = 17, 13
LABELS = ("Empty white", "Red translucent", "Red + blue", "White background", "Reversed input")


def oracle(case, x, y):
    # On-axis isotropic splats have the same screen variance:
    # (focal * scale / depth)^2 + lowpass = 1 + 0.3.
    power = ((x - 8)**2 + (y - 6)**2) / 2.6
    g = math.exp(-power) if power <= 4.5 else 0.0
    a = 0.25 * g if case else 0.0
    b = 0.5 * g if case >= 2 else 0.0
    a = a if a >= 1/255 else 0.0
    b = b if b >= 1/255 else 0.0
    w1, w2 = a, (1-a)*b
    opacity = w1 + w2
    bg = 1-opacity if case in (0, 3) else 0.0
    depth = (5*w1 + 10*w2)/opacity if opacity else 0.0
    return (w1+bg, bg, w2+bg, opacity, depth)


def verify(text):
    rows, metrics = {}, {}
    for line in text.splitlines():
        data = line.split()
        if len(data) == 5 and data[0] == "SCENE":
            case, variant, visible, instances = map(int, data[1:])
            key = (case, variant)
            if case not in range(5) or variant not in range(2) or key in metrics:
                raise ValueError("Invalid scene label")
            expected = 0 if case == 0 else 1 if case == 1 else 2
            if visible != expected or instances < visible or (expected == 0 and instances != 0):
                raise ValueError("Unexpected scene counts")
            metrics[key] = [visible, instances]
        elif len(data) == 10 and data[0] == "PIXEL":
            case, variant, x, y = map(int, data[1:5])
            key = (case, variant, x, y)
            if case not in range(5) or variant not in range(2) or not 0 <= x < WIDTH or not 0 <= y < HEIGHT or key in rows:
                raise ValueError("Invalid or duplicate pixel")
            values = list(map(float, data[5:]))
            expected = oracle(case, x, y)
            if not all(math.isfinite(v) and math.isclose(v, e, abs_tol=5e-5, rel_tol=5e-5) for v, e in zip(values, expected, strict=True)):
                raise ValueError(f"Native pixel mismatch {key}: {values} != {expected}")
            rows[key] = values
        else:
            raise ValueError("Malformed native receipt")
    if len(rows) != 5 * 2 * WIDTH * HEIGHT or len(metrics) != 10:
        raise ValueError("Incomplete native receipt")
    scenes = []
    for case, name in enumerate(LABELS):
        pixels = []
        for y in range(HEIGHT):
            for x in range(WIDTH):
                a, b = rows[case, 0, x, y], rows[case, 1, x, y]
                if not all(math.isclose(v, w, abs_tol=1e-6, rel_tol=1e-6) for v, w in zip(a,b,strict=True)):
                    raise ValueError("Tile-size-dependent output")
                if case == 4 and not all(math.isclose(v, w, abs_tol=1e-6, rel_tol=1e-6) for v,w in zip(a,rows[2,0,x,y],strict=True)):
                    raise ValueError("Input-order-dependent output")
                pixels.append(a)
        scenes.append({"name": name, "visible": metrics[case,0][0], "instances": metrics[case,0][1], "pixels": pixels})
    return {"schema": 1, "width": WIDTH, "height": HEIGHT, "nativePixels": len(rows), "scalars": 5*len(rows), "scenes": scenes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    mojo = shutil.which("mojo")
    if not mojo:
        raise RuntimeError("Pinned Mojo compiler is required")
    with tempfile.TemporaryDirectory(prefix="lumen-raster-") as work:
        binary = Path(work) / "raster-receipt"
        subprocess.run([mojo, "build", "-I", ".", "tests/native_raster_receipt.mojo", "-o", str(binary)], cwd=ROOT, check=True, timeout=120)
        text = subprocess.check_output([str(binary)], cwd=ROOT, text=True, timeout=60)
    result = verify(text)
    lines = text.splitlines()
    pixel = next(i for i,line in enumerate(lines) if line.startswith("PIXEL "))
    for bad in (lines[:-1], lines+[lines[pixel]], [*lines[:pixel], lines[pixel].rsplit(" ",1)[0]+" 12345", *lines[pixel+1:]], [*lines[:pixel], lines[pixel].rsplit(" ",1)[0]+" nan", *lines[pixel+1:]]):
        try:
            verify("\n".join(bad))
        except ValueError:
            pass
        else:
            raise RuntimeError("Malformed receipt accepted")
    args.output.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False)+"\n")
    print(f"Native renderer: {result['nativePixels']} actual pixels, {result['scalars']} independent scalar checks, 4 corrupt receipts rejected")


if __name__ == "__main__":
    main()
