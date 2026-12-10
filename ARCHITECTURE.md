# Architecture

## Phase 1 data flow

1. `app.metadata.image_io` opens a supported photograph with Pillow, converts pixels to BGR for OpenCV, captures alpha and supported metadata, and retains source JPEG application/comment markers. MPO input is read as its primary JPEG frame; invalidated MPF indexing and secondary preview frames are not copied into JPEG output.
2. `app.detection.ocr.PaddleOCRDetector` runs generic OCR on overlapping source-resolution tiles. `app.detection.bicycle_dictionary` matches OCR strings locally with RapidFuzz, groups nearby fragments, and directs a targeted OCR rescan of the suspected region. `app.detection.logo_database` uses local ORB features from real photographic references to propose additional visual regions; these are unioned with OCR candidates and never gate generic detection. Neither dictionary nor visual-reference matches alone authorize removal. Deep Scan is enabled by default and can be disabled explicitly; its current ellipse/unwrapping pass scans multiple contrast views and CLAHE rotations but does not yet use multiple scales.
3. `app.masking.text_mask.build_text_mask` restricts candidate foreground pixels to OCR polygons. Original non-wheel detections retain the existing mask path. Wheel masks use adaptive foreground polarity, local LAB/brightness/texture evidence, filled glyph contours, narrow edge expansion, and spoke/boundary guards; pixel evidence outside the OCR region is limited to a small neighborhood.
4. `app.restoration.inpaint.restore_image` offers OpenCV Telea, Navier-Stokes, and scanline local-gradient interpolation. Wheel restoration operates in unwrapped coordinates and restores seam-crossing mask copies in separate local patches to avoid bridging most of a wheel circumference. Texture cloning remains experimental; it must not be interpreted as a quality guarantee. All methods copy every pixel outside the final source mask exactly. The single-image pipeline runs up to two configurable residual detection/restoration passes by default and stops when no new evidence-backed mask pixels are found.
5. `app.pipeline.process_image` saves a new image and separate debug previews/report. Existing outputs and paths equal to the source are rejected.

## Module boundaries

- `app/detection/`: PaddleOCR adapter, tiled polygon detection, local OCR enhancement, ellipse proposals, and curved-region unwrapping.
- `app/raw_input.py`: separate rawpy/LibRaw DNG decode, orientation-aware thumbnails/previews, 16-bit TIFF I/O, and bit-depth-preserving restoration-delta composition.
- `app/raw_pipeline.py`: adapts DNG input to a temporary lossless 8-bit PNG for the unchanged existing pipeline, then composites the pipeline delta into the original 16-bit decoded pixels and writes 16-bit TIFF.
- `models/bicycle_brands.json`: editable local bicycle brand/model terms used for RapidFuzz matching and targeted OCR rescans.
- `models/logo_database.json` and `models/logo_samples/`: local text/graphic logo entries and real-photo reference patches; each reference may constrain the candidate ROI to a polygon within the sample.
- `app/masking/`: OCR-polygon-to-pixel mask generation.
- `app/restoration/`: classical masked-pixel restoration.
- `app/metadata/`: Pillow-based loading/saving and JPEG marker pass-through.
- `app/pipeline.py`: single-image orchestration and diagnostics.
- `app/gui/`: PySide6 desktop shell, synchronized image views, and a background batch worker that dispatches DNGs through the RAW adapter and other inputs through the existing pipeline.
- `app/hdr.py`: independent classical single-image tone mapping; it retains 16-bit depth for DNG/16-bit TIFF inputs and writes collision-safe `_HDR` outputs.
- `app/__main__.py`: minimal command-line entry point.
- `launch_gui.py`: Windows desktop application launcher.
- `tests/`: deterministic tests use generated images and an injected fake OCR engine.

## Known limitations

- Ellipse proposals are edge-based heuristics; partial, occluded, or strongly perspective-distorted wheels may be missed, and other elliptical structures may be proposed.
- The wheel-focused pass added candidates on two of the three validation photos but missed the tone-on-tone ELITEWHEELS example; no exhaustive wheel-text ground truth is available.
- Deep Scan and repeated residual processing prioritize completeness over speed, but every pass/iteration must be finite. Do not add arbitrary short wall-clock timeouts.
- Multi-view, multi-angle wheel scans and secondary detections substantially increase processing time; see the validation run report for measured timings.
- A detection polygon can include texture or neighboring details; wheel foreground selection can still include neighboring graphics or miss low-contrast edges.
- Real-photo wheel comparisons still show smoothing and visible patch boundaries with every tested restoration method. The seam-spanning clone crop and broad evidence margins were corrected, but the latest three-photo rerun is not validated as commercially acceptable.
- Telea and Navier-Stokes are local interpolation methods, not semantic reconstruction. They may visibly fail across large text, strong reflections, carbon weave, or complex fabric.
- The local scanline method assumes nearby pixels describe a continuous surface and can leave seams on irregular geometry.
- PaddleOCR has detected synthetic English text with downloaded weights; real-photo accuracy has not been validated.
- The initial logo database contains one PINARELLO photo reference from `IMG_6703.JPG`. ORB matching has only been verified on that image and a synthetic fixture; it does not establish generalization across cameras, lighting, or appearances.
- JPEG is recompressed into a new output file. Original bytes remain untouched.
- DNG inputs are demosaiced by LibRaw into 16-bit sRGB. Detection/restoration still uses the existing 8-bit algorithms via a temporary PNG proxy; the adapter preserves unmasked 16-bit pixels and reapplies 8-bit restoration deltas inside the evidence mask. This does not make the restoration itself 16-bit.
- DNG TIFF export retains orientation, camera make/model, capture time, XMP when present, and an sRGB ICC profile. Arbitrary MakerNote/GPS IFD metadata and unsupported tags are not guaranteed to survive.
- GUI batch processing is interactive and processes one image at a time through the existing pipeline. It finishes an active image before honoring cancellation. Unattended batch scheduling, durable recovery state, and resume support remain out of scope.
