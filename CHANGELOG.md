# Changelog

## Unreleased — Phase 1 initial proof of concept

- Added single-image PaddleOCR tiled detection, local text-mask generation, and Telea/Navier-Stokes/local restoration.
- Added metadata-aware image I/O, no-overwrite protections, debug previews/reports, and synthetic tests.
- Added setup, architecture, requirements, testing, and AI-agent restriction documentation.
- Installed the isolated Windows environment, validated model-backed synthetic OCR, and expanded metadata tests across JPEG, PNG, TIFF, and WEBP.
- Validated all three real MPO/JPEG bicycle photos, preserved primary-frame metadata, and recorded method-specific restoration crops under `debug/`.

## Unreleased — Wheel and tire text detection

- Added edge-supported ellipse proposals and polar unwrapping for curved wheel, rim, and sidewall text without fixed image positions or brand dictionaries.
- Added OCR-only CLAHE, local contrast, adaptive gamma, and black-hat/top-hat views plus overlapping multi-angle scans; mapped text polygons back to the original photo.
- Added wheel-specific fragmented-text merging and local contrast/morphological mask evidence. Existing non-wheel masking and all restoration methods remain unchanged; restoration still reads the original pixels.
- Added synthetic tests for light/dark/tone-on-tone lettering, curved and rotated text mapping, OCR views, and exact outside-mask restoration behavior.
- Reprocessed all 3 real photos and generated 2x wheel/tire crops plus per-method secondary detection artifacts under `debug/real_world_validation/20261209_150410/`.
- The existing OCR results were preserved; 10 additional OCR candidates were observed, with uncertain/garbled readings and a missed black-on-black ELITEWHEELS example. Runtime increased substantially. Results are experimental and await manual review.

## Unreleased — Local bicycle dictionary

- Added `models/bicycle_brands.json` and RapidFuzz-backed, case-insensitive exact/fuzzy/partial matching for the requested bicycle brands and model names.
- Added nearby OCR-fragment matching and local crop rescans guided by dictionary candidates. Dictionary matches cannot independently create restoration masks.
- Enabled Deep Scan by default while retaining an explicit opt-out; the generic tiled OCR pass is preserved.
- Added focused tests for exact, partial, fragmented, incorrect, and short-name matches; targeted rescans; and the no-dictionary-only-mask safeguard.
- The first three-photo dictionary run is exploratory and predates the latest stricter matching filter; a subsequent rerun was interrupted. Final real-photo comparison remains pending.

## Unreleased — Processing priorities

- Documented that detection completeness and restoration quality take priority over processing speed, with overnight runs acceptable and no arbitrary short per-image timeout.
- Enabled the existing Deep Scan by default and specified multi-angle/scale/contrast passes plus configurable finite residual-text iterations. Multi-scale scans and repeated residual processing remain pending implementation and validation.
- Specified future unattended batch requirements for per-photo durable saves, detailed logs, crash recovery, and resume; batch processing remains gated on Phase 1 review and approval.

## Unreleased — Wheel restoration-mask refinement

- Reduced wheel mask margins and constrained foreground evidence to OCR polygons plus a small visual-evidence neighborhood; added a test for nearby high-contrast decoration while retaining spoke guards.
- Split seam-crossing texture-clone patches into local angular segments instead of processing the span across almost an entire circumference.
- Reduced inverse unwrap interpolation blur and retained smaller-scale donor detail; texture cloning remains experimental pending manual review of real-photo artifacts.
- Added regression cases for seam-local patches, glyph coverage, adjacent visual evidence, and exact outside-mask preservation.
- Reprocessed all 3 photos in `debug/real_world_validation/20261209_200011/`; wheel-mask area was about 52% lower than the earlier wheel-mask run, but visible restoration artifacts and the missed ELITEWHEELS mark remain.

## Unreleased — Visual logo references and residual scans

- Added an expandable, local photographic logo-reference database using OpenCV ORB proposals with optional ROI polygons. Reference matches are additive and still require source-pixel evidence for masking.
- Added one real PINARELLO frame reference sample from `IMG_6703.JPG`; it is a single-image aid, not a generalization benchmark.
- Added configurable residual detection/restoration passes (default limit: two) with early termination when no new evidence-backed mask pixels are found.
- Added focused synthetic matching and finite residual-pass tests. Real-photo completeness and restoration quality remain unvalidated pending visual review.
