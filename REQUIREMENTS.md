# Requirements

## Project priorities

Optimize for minimizing manual photo-editing work, not for minimizing machine time. Detection completeness and restoration fidelity take priority over processing speed. Several hours or an overnight run for a large collection are acceptable. Do not trade detection coverage, mask accuracy, texture, lighting, or metadata preservation for a shorter runtime.

## Phase 1: proof of concept (current stage)

- Keep the processing engine single-image and command-line driven. Desktop and RAW orchestration must remain in separate adapters and must not modify detection, masking, or restoration algorithms.
- Enable **Deep Scan by default**. It must remain possible to explicitly disable it for controlled comparisons or troubleshooting.
- Detect small, curved, rotated, diagonal, fragmented, partially obstructed, low-contrast, and tone-on-tone text. Use multiple local OCR passes with different rotation angles, image scales, and contrast/enhancement views.
- Process high-resolution source images using overlapping tiles. Do not permanently downscale the source; map every OCR polygon back to original-image coordinates.
- Use the editable local bicycle brand/model dictionary for conservative fuzzy matching and targeted rescanning. A dictionary match is only a rescan hint; never use it alone to create a restoration mask.
- Generate pixel-level masks from actual image evidence and OCR polygons. Include antialiased glyph edges and a restrained margin while excluding nearby frame geometry, spokes, tread, and texture where possible.
- Restore only validated mask pixels with non-generative methods. Work from original pixels and preserve original lighting, colors, gradients, reflections, material texture, and geometry outside the mask.
- After restoration, run residual text detection and restoration for a configurable, finite number of iterations. Stop early when no new OCR-backed text evidence or mask pixels are found. Never permit an unbounded loop.
- Do not impose an arbitrary short per-image processing timeout. Bound repeated work with explicit iteration/pass limits and clear termination conditions, not wall-clock cutoffs.
- Never overwrite a source photograph. Save full-resolution results, OCR overlays, masks, comparisons, processing reports, timings, detections, and confidence scores separately from source images.
- Preserve dimensions and available EXIF, IPTC, XMP, and ICC metadata wherever the source format and libraries support them. Report format-specific limitations explicitly.
- Run all OCR and image processing locally. Use no paid APIs, cloud processing, telemetry, remote image uploads, or generative image-restoration models.

## Phase 2: interactive desktop batch processing (implemented)

The desktop UI processes the loaded JPEG, PNG, TIFF, WEBP, and DNG photographs in a background worker, reports per-file status/errors, and writes results to a separate output directory. Stop requests take effect after the active photograph finishes. Unattended batch scheduling, durable recovery, and resume support are not implemented. Any future unattended batch workflow must:

- Save each photograph's completed outputs and processing record before starting the next photograph.
- Write outputs safely so a crash cannot mark a partial result as complete.
- Record enough per-photo state to recover after a crash and resume without reprocessing verified completed photographs.
- Produce detailed, persistent logs for scan passes, dictionary rescans, residual iterations, errors, timings, and output integrity checks.
- Allow long-running jobs to continue overnight without an arbitrary short per-image timeout. Keep all loops bounded and resumable.

## Phase 3: desktop GUI (implemented)

The PySide6 Windows application provides folder selection, thumbnails, original/result previews, synchronized zoom/panning, batch progress, cancellation, and independent HDR-style previews. Detection visualization, adjustable processing settings, and manual mask editing are intentionally not part of this version.

## Current supported file formats and metadata limitations

The existing image I/O accepts JPEG, PNG, TIFF, and WEBP. The separate RAW adapter uses rawpy/LibRaw to decode Apple ProRAW DNG to full-resolution 16-bit sRGB, keeps the source orientation, and exports processed DNG inputs as 16-bit TIFF. Detection/restoration still uses the unchanged 8-bit engine through a temporary lossless PNG proxy; the adapter applies its masked restoration delta to the 16-bit decoded source, preserving unmasked 16-bit pixels. DNG TIFF carries orientation, camera make/model, capture time, available XMP, and an sRGB ICC profile. Arbitrary DNG MakerNote/GPS IFD metadata is not guaranteed to survive.

Pillow-identified MPO files with a JPEG extension are processed as their primary full-resolution frame and exported as JPEG; the MPO index and lower-resolution preview frames are not retained. Preservation is best-effort per format: JPEG APP metadata segments (including EXIF, ICC, IPTC and XMP) are copied verbatim, except MPO structural MPF data; Pillow's supported EXIF/ICC/XMP/text metadata is carried for PNG, TIFF, and WEBP. Metadata unknown to Pillow or not represented by these containers is not guaranteed. JPEG output uses quality 95 and recompresses the rendered pixels; the already-rendered portrait blur remains in unmasked regions, and the original file is not changed. HDR-style processing on DNG and 16-bit TIFF inputs retains 16-bit depth; it is single-image tone mapping, not multi-exposure HDR reconstruction.

## Implementation status note

Deep Scan is now enabled by default and can be explicitly disabled for controlled comparisons. Its current implementation provides overlapping ellipse unwrap scans across several contrast views and CLAHE rotation angles, but does not yet scan at multiple image scales. The real-photo validation runner performs only a single secondary wheel-text check per restoration method. Multi-scale coverage and configurable repeated residual passes remain pending; do not describe these as completed until code and tests verify them.
