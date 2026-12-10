# Instructions for AI coding agents

## Mandatory project restrictions

- Use only traditional, non-generative image restoration. Never add Stable Diffusion, Firefly, LaMa, MAT, generative fill, or a similar image-generation model.
- OCR and text-detection models are allowed, but image processing and inference must run locally. Do not add paid APIs, cloud processing, telemetry, or remote image upload.
- Never modify or overwrite an original photograph. Keep debug and output artifacts separate from source images; reject paths that would overwrite a source.
- Preserve image dimensions and available EXIF, IPTC, XMP, and ICC metadata wherever the source format and libraries support them. Be explicit about unsupported metadata rather than claiming preservation.
- Stay within the defined project scope. Do not implement the GUI or batch processing before Phase 1 results are reviewed and approved.
- Avoid unnecessary dependencies; verify Windows/Python compatibility before changing pinned dependencies.

## Processing priorities

- Optimize for reducing manual photo-editing work. Detection completeness and restoration quality rank above processing speed; multi-hour or overnight processing is acceptable.
- Deep Scan must be enabled by default. It should use overlapping high-resolution tiles and complementary local OCR passes at multiple rotations, scales, and contrast levels, especially for small, curved, fragmented, rotated, and low-contrast text.
- Use the configurable local bicycle dictionary to validate OCR and target rescans. Dictionary matches are hints only: restoration masks must require actual pixel-level visual evidence.
- The expandable local logo database may use text aliases and real photographic references for text or graphical logos. Visual-reference matches only add candidate regions; they never suppress generic detections, and masks must still be derived from source-image pixel evidence.
- Re-run residual detection/restoration for a configurable finite iteration count. Stop early when no new OCR-backed text/mask evidence is found; never create an unbounded loop or use an arbitrary short wall-clock timeout as a substitute for loop bounds.
- Restoration must use original source pixels and non-generative methods. Preserve unmasked pixels exactly in memory and protect original lighting, color, gradients, reflections, geometry, material texture, and supported metadata.
- For future unattended batch processing, persist each completed photograph before proceeding, log enough detail for diagnosis, and support crash recovery and resuming verified completed work. This is future scope: do not start batch processing until Phase 1 is reviewed and approved.
- Do not claim a required behavior is implemented merely because it is documented. Keep `PROJECT_STATUS.md` explicit about gaps between these priorities and the current code.

## Coding conventions

- Keep detection, masking, restoration, metadata I/O, and orchestration in their existing modules.
- Prefer typed, small functions, explicit validation, and surfaced errors. Do not silently skip failed image writes or return success-shaped fallbacks.
- Keep all processing local and preserve pixels outside the restoration mask exactly.
- Add focused pytest cases for behavior changes. Synthetic source/marked image pairs are preferred for objective restoration tests.
- Run the smallest relevant test set, then the full test suite if practical. Report the actual commands and outcomes.
- Add focused tests for matching thresholds, actual-pixel mask evidence, scan coordinate mapping, residual-loop bounds/termination, source integrity, and output recovery when those behaviors are implemented.
- Update the relevant documentation and `PROJECT_STATUS.md` at every completed implementation stage. Keep the next step specific and do not claim unvalidated image quality.
