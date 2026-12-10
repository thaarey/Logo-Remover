# Project status

## Completed

- Inspected the initially empty project folder and created the requested Phase 1 directory structure.
- Verified Python 3.11.9 and 64-bit PaddlePaddle 2.6.2 Windows wheel compatibility; selected PaddleOCR 2.9.1 and NumPy 1.26.4.
- Added the initial single-image pipeline, overlapping OCR tiling, polygon-aware mask generation, three classical restoration methods, metadata-aware I/O, debug outputs, and deterministic synthetic tests.
- Added project requirements, coding restrictions, requirements, architecture, and test documentation.
- Created the project-local `.venv`, installed the pinned dependencies, and downloaded PaddleOCR weights under `models\`.
- Ran the full synthetic suite and verified actual PaddleOCR plus the end-to-end restoration methods on a generated image.
- Processed all 3 real bicycle photographs through the existing tiled OCR/mask pipeline and each of the 3 restoration methods; saved overlays, masks, full-resolution results, per-region crops, and detailed JSON results under `debug\real_world_validation\20261209_140557\`.
- Verified original SHA-256 integrity, source dimensions, tested metadata, and exact outside-mask pixel preservation before encoding; documented findings in [the real-world validation report](debug/real_world_validation/20261209_140557/validation_report.md).
- User manually reviewed the prior real-photo restoration baseline and found the overall quality generally acceptable; current work is scoped to wheel/rim/tire text only.
- Added edge-supported ellipse proposals and polar unwrapping, OCR-only enhancement views, multi-angle tiled scans, curved-fragment merging, and a wheel-specific mask-evidence path. Existing non-wheel masking and restoration algorithms are unchanged.
- Added focused synthetic tests for white-on-black, black-on-light, low-contrast carbon texture, curved/rotated lettering, and original lighting/texture preservation outside masks.
- Reprocessed all 3 photos in [the wheel-focused validation run](debug/real_world_validation/20261209_150410/validation_report.md); added 2x before/mask/after crops for all 6 ellipse proposals and all 3 restoration methods, plus per-method second-pass wheel overlays/masks.
- Confirmed the original tiled OCR results were retained. The wheel pass added 10 candidates, but did not detect the specified ELITEWHEELS lettering on the Pinarello rim; some added OCR is garbled. Recorded this as an experimental, incomplete result rather than a validated solution.
- Added the configurable local bicycle dictionary in `models\bicycle_brands.json`, RapidFuzz matching, dictionary-guided crop rescanning, and explicit safeguards against dictionary-only masks.
- Completed a dictionary-enabled run over the three photos at `debug\real_world_validation\20261209_152558\`. That run predates the latest tighter partial/fragment match filter; its results are exploratory and should not be treated as final matcher validation. A later run in `20261209_152926` was interrupted after partially processing `IMG_7081.JPG` and is not a completed validation.
- Updated project policy to prioritize detection completeness and restoration fidelity over processing time; documented overnight processing and future batch recovery/resume requirements.
- Enabled the existing Deep Scan/ellipse wheel pass by default, with `--no-deep-scan` available to opt out. Added regression coverage for the default and opt-out behavior.
- Reprocessed all 3 photos using final dictionary matching and default Deep Scan in [the final validation run](debug/real_world_validation/20261209_153236/validation_report.md). It produced 36 detections vs. 18 generic-baseline and 28 wheel-baseline detections; total runtime was 329.31 s vs. 53.68 s and 255.40 s respectively. ELITEWHEELS remained undetected.
- Refined wheel masks with adaptive foreground polarity, local LAB/brightness/texture evidence, reduced expansion, and spoke/boundary guards; isolated seam-crossing texture-clone regions to local angular patches. The original frame path is unchanged.
- Added regressions for complete glyph coverage, adjacent pixel-evidenced decoration, seam-local texture cloning, and unchanged pixels outside the mask. Full suite now passes 38 tests.
- Reprocessed all 3 photos in [the wheel restoration-mask validation run](debug/real_world_validation/20261209_200011/validation_report.md). Detection counts stayed 18 / 5 / 13; aggregate wheel-mask area fell about 52% from the earlier wheel-mask run. Originals, dimensions, tested metadata, and outside-mask pixels passed integrity checks.
- Manual visual review during validation still found obvious smooth patches, seams, and texture/lighting mismatch. The report labels the restoration as experimental and not commercially validated.
- Added `models/logo_database.json` and an ORB-based local photographic-reference matcher. Visual matches add candidate regions but never suppress generic OCR detections or authorize removal without original-pixel mask evidence. The first reference is a real PINARELLO frame crop from `IMG_6703.JPG`; it is not evidence of cross-photo generalization.
- Added configurable residual detection/restoration passes to the single-image pipeline, defaulting to a finite maximum of two and stopping early when no new evidence-backed mask pixels appear.
- Added focused synthetic ORB reference-mapping and bounded-residual tests. The complete suite passes 53 tests; `compileall` succeeds.
- Processed the only current input, `input\IMG_6703.JPG`, into separate `local`, `ns`, `telea`, and `texture_clone` result folders under `Ready Results\automatic_20261209\`. The 3024×4032 source hash was unchanged; all outputs preserved dimensions and tested primary metadata, and all methods passed exact pre-encoding outside-mask checks.
- The run began with 6 candidates (5 OCR plus the local PINARELLO visual reference), used a 69,450-pixel initial evidence mask, and ran up to two residual passes per method. Final mask areas varied by method (69,554–149,516 pixels). No wheel ellipse was found, so texture cloning had no wheel region and its output is identical to the Telea fallback.

## Pending

- Continue manual review of the latest wheel restoration report and current `Ready Results\automatic_20261209\` outputs; detection completeness and restoration artifacts remain unvalidated despite approval to proceed with the desktop UI.
- Extend default Deep Scan with multi-scale OCR passes; the existing pass currently varies contrast and some rotation angles but does not yet vary image scale.
- Validate the desktop UI against real photographs and manually inspect the local HDR-style tone mapping; current tests use synthetic images.
- Review visual quality of the 16-bit TIFF made from `IMG_7814.DNG`; the full-resolution pipeline adapter was smoke-tested with a no-text detector, not with OCR detection or restoration quality evaluation.
- Multi-scale Deep Scan and unattended batch recovery/resume are not implemented.

## Known issues

- Ellipse proposals are edge-based heuristics and may miss partial/occluded wheel arcs or include non-wheel elliptical structures.
- The wheel enhancement/unwrap pass increases OCR candidates on two photos but creates garbled/uncertain results; there is no annotated wheel-text ground truth for precision/recall.
- The black glossy ELITEWHEELS text on the black matte carbon rim in `IMG_7342.JPG` remains undetected. The synthetic tone-on-tone test does not establish real-photo performance.
- Residual OCR can return new candidates that enlarge masks substantially; the current two-pass cap prevents unbounded work but does not prove all remaining text was found.
- Detection/total runtime increased by about 3.5x, 3.5x, and 8.3x over the baseline for the three source photos.
- The dictionary can produce plausible candidates from partial OCR fragments that still require visual review; current results do not establish precision/recall or demonstrate detection of the missed ELITEWHEELS lettering.
- Tiny component text and low-contrast carbon branding have not been exhaustively annotated.
- Local interpolation creates visible streaks/banding on several materials; Telea and Navier-Stokes can flatten texture or leave blur on paint.
- Wheel-specific masks now cover detected glyphs more tightly, but all evaluated real-photo wheel restorers still show visible patch boundaries or texture/lighting mismatch. A residual pass may still miss unrecognized lettering.
- The three test inputs are MPO containers. Outputs retain the full-resolution primary image and tested metadata, but not the MPO index or smaller secondary frames.
- These three photographs are a small qualitative baseline, not evidence of production or commercial suitability.
- The experimental DBNet-only multi-view candidate union produced 136 regions and a 132,448-pixel mask on `IMG_6703.JPG`; visual inspection showed false-positive masks on background texture. Those proposals are not used directly as restoration masks.
- The current logo-reference database has one sample, taken from the same `IMG_6703.JPG` being processed. It can recover that frame inscription but does not establish general logo detection or performance on unseen photographs.
- The prior validation run used `IMG_6703.JPG`; the current `input\` folder now contains the user-supplied `IMG_7814.DNG`. No wheel ellipse was proposed for the older cropped-wheel photo, so the existing wheel-only texture-clone method had no region to process; its full-image result used the documented Telea frame fallback.
- Full unbranding and artifact-free restoration have not been established. Residual scans are bounded and evidence-based, but they cannot guarantee that all stylized, unknown, or low-contrast marks are found.
- Pillow cannot guarantee preservation of arbitrary format-specific metadata; see [REQUIREMENTS.md](REQUIREMENTS.md).
- The RAW adapter decodes to 16-bit sRGB, but the unchanged detection/restoration engine accepts 8-bit BGR. DNG processing therefore uses a temporary lossless PNG proxy and reapplies the 8-bit restoration delta to the 16-bit source inside the mask. DNG TIFF export preserves orientation, make/model, capture time, available XMP, and an sRGB ICC profile; arbitrary MakerNote, GPS, and other DNG metadata are not guaranteed.

## Desktop UI stage

- Added the separate PySide6 UI, side-by-side synchronized image views, background interactive batch worker, collision-safe HDR-style tone mapping, and `launch_gui.py`.
- UI processing uses the existing pipeline configuration: Deep Scan on, Telea restoration, mask expansion 1, and two bounded residual iterations. No detection, masking, restoration, or OCR code was changed.
- UI and HDR tests cover synthetic folder loading, preview/zoom synchronization, batch failure continuation/cancellation, HDR dimensions, and source/output collision checks. Visual restoration and HDR quality remain unvalidated on representative real photographs.
- Added a separate rawpy/LibRaw DNG adapter. Actual Apple ProRAW `IMG_7814.DNG` decoded as 16-bit RGB at its full sensor dimensions; the full-resolution adapter produced a 16-bit TIFF with orientation, camera make/model, and ICC profile while leaving the source hash unchanged. The pipeline smoke test injected a no-text detector and does not validate OCR/restoration quality on RAW data.
- The supported formats are JPEG, PNG, TIFF, WEBP, and Apple ProRAW DNG. JPEG results retain the existing quality-95 writer; DNG results default to 16-bit TIFF. Detection/restoration uses an 8-bit lossless PNG proxy for DNG and is not internally 16-bit.
- DNG metadata currently carried to TIFF includes orientation, make/model, capture time, available XMP, and an sRGB ICC profile. Arbitrary MakerNote/GPS IFD data is unsupported.
- The previous desktop build was visually inspected with the original JPG input. Relaunch the updated build with the DNG sample for current RAW UI review.

## Architectural decisions

- Keep the processing engine independent of the desktop interface.
- Pin PaddleOCR/PaddlePaddle/NumPy to a mutually compatible CPU stack for Windows Python 3.11.
- Tiling operates on original-resolution crops; overlapping duplicates are suppressed by polygon bounding-box IoU.
- PaddleOCR weights are initialized under `models\` and inference is local after model download.
- Keep restoration methods selectable and composite generated values only inside the mask.
- Preserve JPEG metadata segments verbatim in the new JPEG while leaving source bytes untouched.
- MPO inputs are processed/exported as their primary full-resolution JPEG frame; MPF structure and secondary frames are intentionally not copied because their offsets would no longer be valid.
- OCR enhancement views are detection/mask evidence only. Restoration methods continue to operate on original BGR pixels; ellipse-specific masks do not change the existing non-wheel mask path.
- Processing time is not a target for optimization unless an optimization preserves or improves detection completeness and restoration fidelity. All expensive scans must nevertheless have finite, explicit pass/iteration limits.

## Exact next development step

Launch `launch_gui.py`, review the desktop workflow on representative photographs, and assess HDR-style output quality. Do not make changes to detection/restoration algorithms without a separate approved scope.

## Validation completed

- Desktop/HDR tests: `.\.venv\Scripts\python.exe -m pytest -q tests\test_desktop_ui.py tests\test_hdr.py` — 8 passed, including folder thumbnails/previews, synchronized zoom state, batch failure continuation/cancellation, event-loop responsiveness, byte-for-byte output agreement with the existing pipeline on a synthetic fixture, HDR dimensions, and no-overwrite/source-integrity checks.
- Actual RAW/UI tests: `.\.venv\Scripts\python.exe -m pytest -q tests\test_raw_input.py tests\test_desktop_ui.py` — decoded the supplied Apple ProRAW DNG to 16-bit RGB, checked orientation/dimensions, thumbnail/preview output, DNG UI loading, TIFF output mapping, and source hash integrity.
- Full-resolution RAW pipeline smoke: `process_raw_image(IMG_7814.DNG, temporary TIFF, NoTextDetector())` — wrote 8064×6048 16-bit RGB TIFF, preserved orientation 6, Apple camera tags and sRGB ICC, and left the DNG hash unchanged. This bypassed OCR and is not a detection-quality test.
- Full suite after the actual-DNG UI integration test: `.\.venv\Scripts\python.exe -m pytest -q` — 71 passed.
- Desktop launch: the updated DNG-capable build was relaunched after the full-suite pass for manual workflow review.

- Environment: project-local Python 3.11.9 `.venv`; dependency resolver completed and `pip check` reported no broken requirements.
- Real-photo run: `.\.venv\Scripts\python.exe -m scripts.validate_real_photos` — 3 photos processed; 18 OCR regions; total durations 24.99 s, 18.56 s, and 10.12 s. Full details and per-region results are in the validation report and JSON artifacts.
- Real-photo integrity checks: all 3 source hashes unchanged; all 9 full-image outputs retained dimensions and passed tested metadata checks; all 9 full-image outputs and 54 isolated region/method crops passed pre-encoding outside-mask equality checks.
- Wheel validation: 28 detections total versus 18 baseline; per-photo updated/baseline times were 107.65/24.99 s, 64.26/18.56 s, and 83.49/10.12 s. The wheel pass added 10 candidates (6, 0, and 4 respectively) and missed the specified low-contrast Pinarello rim lettering.
- Wheel integrity: all three original hashes unchanged; dimensions and tested primary metadata preserved; all 9 full-resolution outputs passed exact outside-mask checks; 18 enlarged 2x wheel-region/method comparisons generated.
- Dictionary + default Deep Scan validation: `.\.venv\Scripts\python.exe -m scripts.validate_real_photos` — 3 photos processed in 329.31 s total. Detections/times were 18/141.11 s, 5/82.85 s, and 13/105.35 s; the report compares them with both saved baselines. All 3 originals remained unchanged; all 9 outputs preserved tested dimensions/metadata and outside-mask pixels. 108 isolated per-region/method comparisons and six wheel-region crops were saved. The low-contrast ELITEWHEELS example remains missed.
- Wheel mask/restoration validation: `.\.venv\Scripts\python.exe -m scripts.validate_real_photos` — 3 photos processed in 424.28 s (18 / 5 / 13 OCR regions). Aggregate wheel-mask area decreased from 204,484 to 97,693 pixels versus `20261209_172814`; the black-on-black ELITEWHEELS mark was still not detected. All 3 source hashes remained unchanged; all 12 method outputs preserved dimensions and tested primary metadata and passed exact pre-encoding outside-mask checks. Enlarged comparisons are saved for the detected regions and ellipse crops. Restoration artifacts remain visible; see the report.
- Automated suite: `.\.venv\Scripts\python.exe -m pytest -q` — 38 passed, including dictionary matching/rescans, dictionary-only mask protection, Deep Scan default/opt-out, wheel mask evidence, seam handling, and outside-mask preservation.
- Current logo-database/residual implementation: `.\.venv\Scripts\python.exe -m pytest -q` — 53 passed.
- Current syntax check: `.\.venv\Scripts\python.exe -m compileall -q app scripts tests` — passed.
- Current photo processing: `_process_photo(IMG_6703.JPG, residual_iterations=2)` with local PaddleOCR, dictionary rescans, and visual logo references. Report: `Ready Results\automatic_20261209\processing_summary.json`; source integrity, dimensions, tested metadata, and in-memory outside-mask equality passed for all four outputs.
- Syntax check: `.\.venv\Scripts\python.exe -m compileall -q app scripts tests` — passed.
- Environment/syntax: `pip check` reported no broken requirements; `compileall` passed.
- Model smoke test: PaddleOCR detected generated `BIKE` text at confidence 0.971 with a polygon.
- End-to-end synthetic check: OCR detected `BIKE` at confidence 0.971; the one-pixel-expanded mask covered 9,533 pixels. On a known light-gradient background, masked-region MAE changed from 137.75 to 0.83 (Telea), 0.01 (Navier-Stokes), and 0.11 (local interpolation). All three methods preserved every pixel outside the mask in this check. These controlled results do not predict bicycle-photo quality.
