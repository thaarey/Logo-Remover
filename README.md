# Logo Remover

Logo Remover is a local Windows proof of concept for finding text in photographs and restoring the detected pixels with traditional image-processing methods. It does not use generative image editing. Original images are read-only inputs; outputs and diagnostic files are written to separate locations.

## Phase 1 status

The initial single-image pipeline, tiled OCR adapter, text mask, three restoration methods, metadata-aware image I/O, and synthetic tests are implemented. The OCR adapter is built for PaddleOCR 2.9.1. Model-backed recognition on real bicycle photographs and visual quality still require review; passing synthetic tests is not proof of commercial-quality restoration. See [PROJECT_STATUS.md](PROJECT_STATUS.md).

## Setup (Windows)

Use 64-bit Python 3.11.9. From this project folder:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The OCR model weights are stored under `models\` and are downloaded by PaddleOCR the first time its engine is initialized. Image inference runs locally; photographs are not sent to a service.

## Run one image

```powershell
.\.venv\Scripts\python.exe -m app input\sample.jpg output\sample.jpg --debug-dir debug
```

The command refuses to overwrite an existing output or the source. It writes the restored image to the explicit output path and writes an original preview, detection overlay, binary mask, restored preview, side-by-side comparison, and JSON report to the debug directory. Choose a separate debug directory for each run if you want to keep prior diagnostics.

Restoration can be selected with `--method telea`, `--method ns`, or `--method local`. Tiling and mask margins can be adjusted with `--tile-size`, `--overlap`, and `--mask-expansion`. Deep Scan is enabled by default; use `--no-deep-scan` for a generic-pass-only comparison. Deep Scan prioritizes coverage over speed. The local bicycle names remain OCR/rescan hints; an optional ORB-based photographic logo database adds visual-reference regions without requiring OCR recognition. Both kinds of candidates still need pixel-level evidence in the original image before masking. Add references to `models\logo_database.json`; keep samples local under `models\`.

Residual detection/restoration runs for at most two additional passes by default and stops early when no new mask pixels have visual evidence. Adjust the finite bound with `--residual-iterations`.

## Run the desktop application

Install the requirements above, then launch the local PySide6 application from this folder:

```powershell
.\.venv\Scripts\python.exe launch_gui.py
```

The app loads photographs from `input\` by default and writes new results to `Ready Results\`. Use **Open Folder** to choose another source folder. **Process All** runs the existing automatic pipeline (Deep Scan enabled, Telea, mask expansion 1, and two bounded residual passes) in a background worker; a failure is reported per photograph, and **Stop** finishes the current image before cancelling the rest. Existing outputs are never intentionally overwritten.

The side-by-side previews support synchronized wheel zoom and drag panning, **Fit to Window**, and **100%**. **HDR** creates a separate, local single-image tone-mapped preview/output with an `_HDR` suffix; it is not multi-exposure HDR reconstruction. JPEG, PNG, TIFF, and WEBP use the existing image I/O module; Apple ProRAW DNG uses the separate rawpy/LibRaw adapter. Metadata preservation follows each adapter's documented format-specific limitations.

### Apple ProRAW DNG

Apple ProRAW `.DNG` files are decoded locally with rawpy/LibRaw to full-resolution 16-bit RGB, with camera white balance, sRGB color conversion, and the source orientation retained. The app uses that decoded image for the preview and saves processed RAW photographs as 16-bit TIFF by default; JPEG inputs continue to produce high-quality JPEG results. HDR tone mapping on DNG and 16-bit TIFF sources remains 16-bit and is saved as a separate TIFF.

The existing logo-removal engine accepts 8-bit BGR images and remains unchanged. For DNG processing, the adapter creates a temporary lossless 8-bit PNG working copy for detection/restoration, then maps the restoration delta back onto the original 16-bit decoded pixels. Unmasked 16-bit pixels remain unchanged; pixels inside a restoration mask inherit the 8-bit engine's restoration precision. No intermediate JPEG is created. The adapter writes orientation, camera make/model, capture time, XMP when present, and an sRGB ICC profile. Arbitrary DNG maker notes, GPS IFDs, and unsupported metadata are not guaranteed to survive TIFF export.

JPEG input keeps its already-rendered portrait blur: the engine only changes detected mask pixels in memory, and the existing JPEG writer recompresses the result at quality 95. Original JPEG files remain untouched.

## Run tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

The test suite uses generated synthetic examples and a fake OCR engine for deterministic tests; it does not download OCR weights or make network requests. Inspect the limitations and next approval step in [PROJECT_STATUS.md](PROJECT_STATUS.md) before using this on commercial photographs.
