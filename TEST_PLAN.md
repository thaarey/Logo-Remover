# Test plan

Run all deterministic tests from the project root using:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

## Automated coverage

- **Detection:** overlapping tile coordinate mapping, duplicate suppression, invalid tile settings, and fake-engine OCR results.
- **Mask generation:** synthetic dark text on a light field; verify high coverage of known text pixels and that the mask does not fill the OCR polygon rectangle.
- **Restoration:** compare the restored masked region with its known clean synthetic original for Telea, Navier-Stokes, and local interpolation; assert unmasked pixels remain exactly unchanged.
- **Pipeline and metadata:** dimensions, EXIF description/orientation, ICC profile, JPEG IPTC/XMP APP segments, PNG XMP text, TIFF/WEBP metadata, debug artifacts, JSON summary, and source-file SHA-256 integrity.
- **Error handling:** reject source/output collisions and existing output files.
- **Model smoke check:** run PaddleOCR once on a generated English word after model download; do not treat it as a real-photo accuracy benchmark.
- **Wheel text:** white lettering on black rims; black lettering on a light sidewall; glossy tone-on-tone text on synthetic carbon texture; curved/rotated text unwrapping and source-coordinate mapping; local enhancement views; filled glyph coverage; adjacent high-contrast decoration; local restoration patches for seam-crossing masks; exact outside-mask pixel equality and masked-region improvement.
- **Bicycle dictionary:** exact, case-insensitive, spaced, partial, missing/incorrect-character, and fragmented OCR matches; strict short-name/model-number matching; dictionary-targeted OCR rescans; dictionary matches alone produce no mask.
- **Local logo database:** ORB photographic-reference matching maps a reference sub-polygon back to the full-resolution image. Visual-reference candidates are additive only; actual-pixel mask evidence remains required.
- **Deep Scan:** default-on and explicit opt-out are covered. Multi-scale scanning remains pending; when implemented, cover overlapping high-resolution tiles and polygon mapping across rotations, scales, and contrast passes. Verify enhanced views are used only for detection/mask evidence.
- **Residual processing:** synthetic marked/clean pairs verify that each pass uses detected pixel evidence, the configured finite iteration limit is respected, no-progress terminates early, and unmasked source pixels remain unchanged.
- **Unattended batch (future, after approval):** simulate interruption after a completed photograph, resume from persisted state, confirm completed outputs are not duplicated or overwritten, and verify detailed logs and integrity checks.
- **Desktop UI:** folder loading, thumbnails, original preview, synchronized view state, per-image batch success/failure continuation, and safe cancellation are covered by `tests/test_desktop_ui.py`.
- **HDR-style preview:** dimensions, source integrity, non-overwriting output, and invalid input rejection are covered by `tests/test_hdr.py`. This verifies tone mapping behavior, not subjective photographic quality.
- **RAW input:** `tests/test_raw_input.py` checks 16-bit DNG decode, actual local Apple ProRAW decoding when `input\IMG_7814.DNG` is present, orientation-aware JPEG/DNG previews, 16-bit TIFF metadata/depth, restoration-delta composition, and 16-bit HDR output. The actual sample test is skipped when the user-provided DNG is absent.

## Real-photo wheel/tire validation completed; manual review required

The prior real-photo baseline is in [the earlier run](debug/real_world_validation/20261209_140557/). The wheel-focused run and findings are in [the updated validation report](debug/real_world_validation/20261209_150410/validation_report.md). It reprocesses all three photos and, for each restoration method, performs a second curved-region OCR pass on the restored in-memory image. It saves wheel-region crops, per-region 2x before/mask/after comparisons, overlays, masks, full-resolution outputs, and JSON timing/metadata/integrity results.

- OCR detections: 28 total versus 18 baseline; 10 net additions (6 / 0 / 4 by photo). The original tiled OCR detections were preserved.
- Per-photo updated/baseline total times: `IMG_7081.JPG` 107.65/24.99 s; `IMG_7342.JPG` 64.26/18.56 s; `IMG_7762.JPG` 83.49/10.12 s. Timing increases reflect enhancement scans and per-method secondary detection.
- The wheel pass did **not** detect ELITEWHEELS on the black matte carbon rim in `IMG_7342.JPG`. Several added OCR strings are garbled or uncertain; no annotated real-photo ground truth exists.
- Secondary detections after restoration: `240` for Telea and `OPd` for Navier-Stokes on `IMG_7081.JPG`; none for other photo/method combinations. Empty results are not proof that no text remains.
- All 3 originals remained unchanged, all 9 full-image outputs preserved dimensions and tested primary metadata, and all 9 outputs passed pre-encoding outside-mask equality checks.
- 18 2x wheel/tire comparison crops exist (6 ellipse proposals x 3 methods), alongside full-resolution overlays/masks and per-method secondary-pass artifacts.

**Gate:** Manually inspect the updated report and 2x artifacts, especially the missed tone-on-tone rim branding, and provide feedback before more changes. No GUI or batch processing before approval.

## Dictionary validation status

The final dictionary + default Deep Scan run is documented in [the validation report](debug/real_world_validation/20261209_153236/validation_report.md). Earlier exploratory runs are in `20261209_152558/`; an interrupted run is in `20261209_152926/` and is not a completed result. The report compares against `20261209_140557` (generic) and `20261209_150410` (wheel-focused). Candidate quality is qualitative because no exhaustive annotated real-photo ground truth is available.

## Wheel restoration-mask refinement — manual review required

The final refinement run is documented in [the validation report](debug/real_world_validation/20261209_200011/validation_report.md); the earlier refinement run is retained in `20261209_192626/`. The final run retained 36 OCR regions (18 / 5 / 13), reduced aggregate wheel-mask area from 204,484 to 97,693 pixels versus `20261209_172814`, and completed in 424.28 seconds. All 3 originals remained unchanged; all 12 method outputs retained dimensions and tested primary metadata and passed pre-encoding outside-mask checks.

- Enlarged before/mask/after crops are available for every detected region and each of the 4 wheel methods, plus wheel-ellipse crops and full-resolution outputs.
- No wheel text was associated with `IMG_7342.JPG`; the known glossy black `ELITEWHEELS` lettering remains undetected.
- Secondary OCR returned only uncertain candidates (`m` and `SMO`); an empty residual scan does not establish complete removal.
- Manual spot checks still show flat patches, seams, and texture/lighting mismatch. The current restoration is not validated as commercially acceptable.

**Gate:** Review the final report and enlarged crops before further restoration changes. Keep GUI and batch processing unstarted.
