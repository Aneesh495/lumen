# Native raster inspection

Run `python3 scripts/verify_native_raster.py --output native-raster.json` with Mojo 1.2.0. This builds and executes a native binary that calls the same tile rasterizer as the application. Five fictional scenes use a fixed 17 by 13 pinhole camera, positive optical depths, gray-free constant SH colors, and two different non-square tile layouts. The verifier evaluates the analytical Gaussian and front-to-back opacity law independently for each pixel. It rejects missing, duplicated, changed, and nonfinite rows and checks reversed insertion against depth ordering.

The Pages build publishes the verified JSON with a separate interactive pixel inspector. The browser renders only the captured channels; it does not claim to execute Mojo in the browser. The existing procedural interactive viewer remains a separate illustration. No customer images, cameras, physical sensors, or external scene assets are used.
