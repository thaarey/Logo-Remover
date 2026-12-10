from __future__ import annotations

import hashlib
import argparse
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from app.detection.ocr import DetectedText, PaddleOCRDetector
from app.detection.logo_database import LogoDatabase
from app.masking.text_mask import build_text_mask
from app.metadata.image_io import ImageMetadata, load_image, save_image
from app.restoration.inpaint import RESTORATION_METHODS, restore_image
from app.detection.wheel_regions import EllipseRegion, find_elliptic_regions
from app.masking.wheel_mask import WheelMaskBundle, build_wheel_restoration_masks
from app.restoration.wheel import WHEEL_RESTORATION_METHODS, restore_wheel_image


SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}
VALIDATION_ROOT = Path("debug") / "real_world_validation"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_png(path: Path, image: np.ndarray) -> None:
    if not cv2.imwrite(str(path), image):
        raise OSError(f"failed to write validation image: {path}")


def _write_jpeg(path: Path, image: np.ndarray) -> None:
    if not cv2.imwrite(
        str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 90]
    ):
        raise OSError(f"failed to write validation image: {path}")


def _draw_detections(image: np.ndarray, detections: list[DetectedText]) -> np.ndarray:
    overlay = image.copy()
    for index, detection in enumerate(detections, start=1):
        polygon = np.asarray(detection.polygon, dtype=np.int32)
        cv2.polylines(overlay, [polygon], True, (0, 0, 255), 3)
        x = max(0, int(polygon[:, 0].min()))
        y = max(24, int(polygon[:, 1].min()) - 8)
        label = f"{index}: {detection.text[:32]} {detection.confidence:.2f}"
        cv2.putText(
            overlay,
            label,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
    return overlay


def _crop_bounds(
    polygon: tuple[tuple[int, int], ...], width: int, height: int
) -> tuple[int, int, int, int]:
    points = np.asarray(polygon, dtype=np.int32)
    x0, y0 = points.min(axis=0)
    x1, y1 = points.max(axis=0)
    padding = max(32, int(max(x1 - x0, y1 - y0) * 0.45))
    return (
        max(0, int(x0) - padding),
        max(0, int(y0) - padding),
        min(width, int(x1) + padding + 1),
        min(height, int(y1) + padding + 1),
    )


def _ellipse_crop_bounds(
    ellipse: EllipseRegion, width: int, height: int
) -> tuple[int, int, int, int]:
    axis_a, axis_b = ellipse.axes[0] / 2.0, ellipse.axes[1] / 2.0
    angle = np.deg2rad(ellipse.angle_degrees)
    radius_x = np.sqrt(
        (axis_a * np.cos(angle)) ** 2 + (axis_b * np.sin(angle)) ** 2
    )
    radius_y = np.sqrt(
        (axis_a * np.sin(angle)) ** 2 + (axis_b * np.cos(angle)) ** 2
    )
    padding = int(round(0.08 * min(axis_a, axis_b)))
    center_x, center_y = ellipse.center
    return (
        max(0, int(center_x - radius_x - padding)),
        max(0, int(center_y - radius_y - padding)),
        min(width, int(center_x + radius_x + padding + 1)),
        min(height, int(center_y + radius_y + padding + 1)),
    )


def _detection_in_ellipse_band(
    detection: DetectedText, ellipse: EllipseRegion
) -> bool:
    center_x = float(np.mean([point[0] for point in detection.polygon]))
    center_y = float(np.mean([point[1] for point in detection.polygon]))
    dx, dy = center_x - ellipse.center[0], center_y - ellipse.center[1]
    angle = np.deg2rad(ellipse.angle_degrees)
    local_x = dx * np.cos(angle) + dy * np.sin(angle)
    local_y = -dx * np.sin(angle) + dy * np.cos(angle)
    axis_a, axis_b = ellipse.axes[0] / 2.0, ellipse.axes[1] / 2.0
    normalized_radius = np.sqrt((local_x / axis_a) ** 2 + (local_y / axis_b) ** 2)
    return 0.52 <= normalized_radius <= 1.12


def _comparison_crop(
    original: np.ndarray, restored: np.ndarray, mask: np.ndarray, scale: int = 2
) -> np.ndarray:
    before = cv2.resize(
        original, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC
    )
    after = cv2.resize(
        restored, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC
    )
    mask_overlay = original.copy()
    selected = mask > 0
    mask_overlay[selected] = (
        0.55 * mask_overlay[selected] + 0.45 * np.array([0, 0, 255])
    ).astype(np.uint8)
    mask_view = cv2.resize(
        mask_overlay, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC
    )
    return np.concatenate((before, mask_view, after), axis=1)


def _metadata_checks(
    source_path: Path,
    output_path: Path,
    source_metadata: ImageMetadata,
) -> dict[str, Any]:
    output_metadata = load_image(output_path).metadata
    with Image.open(source_path) as source, Image.open(output_path) as output:
        source_exif = dict(source.getexif())
        output_exif = dict(output.getexif())
        source_size = source.size
        output_size = output.size
        source_icc = source.info.get("icc_profile")
        output_icc = output.info.get("icc_profile")
        source_xmp = source.info.get("xmp")
        output_xmp = output.info.get("xmp")

    def matching_segments(markers: tuple[bytes, ...], marker_id: int, prefix: bytes) -> tuple[bytes, ...]:
        return tuple(
            marker
            for marker in markers
            if marker[1] == marker_id and marker[4:].startswith(prefix)
        )

    exif_segments_preserved = matching_segments(
        source_metadata.jpeg_markers, 0xE1, b"Exif\x00\x00"
    ) == matching_segments(output_metadata.jpeg_markers, 0xE1, b"Exif\x00\x00")
    icc_segments_preserved = matching_segments(
        source_metadata.jpeg_markers, 0xE2, b"ICC_PROFILE\x00"
    ) == matching_segments(output_metadata.jpeg_markers, 0xE2, b"ICC_PROFILE\x00")
    iptc_segments_preserved = matching_segments(
        source_metadata.jpeg_markers, 0xED, b"Photoshop 3.0\x00"
    ) == matching_segments(output_metadata.jpeg_markers, 0xED, b"Photoshop 3.0\x00")
    xmp_segments_preserved = matching_segments(
        source_metadata.jpeg_markers,
        0xE1,
        b"http://ns.adobe.com/xap/1.0/\x00",
    ) == matching_segments(
        output_metadata.jpeg_markers,
        0xE1,
        b"http://ns.adobe.com/xap/1.0/\x00",
    )
    checks = {
        "dimensions_preserved": source_size == output_size,
        "exif_tags_preserved": source_exif == output_exif,
        "exif_app1_segments_preserved": exif_segments_preserved,
        "icc_profile_preserved": source_icc == output_icc,
        "icc_app2_segments_preserved": icc_segments_preserved,
        "iptc_app13_segments_preserved": iptc_segments_preserved,
        "xmp_preserved": source_xmp == output_xmp,
        "xmp_app1_segments_preserved": xmp_segments_preserved,
        "jpeg_metadata_segments_preserved": (
            source_metadata.jpeg_markers == output_metadata.jpeg_markers
        ),
        "source_format": source_metadata.source_format,
        "output_format": output_metadata.image_format,
        "source_frame_count": source_metadata.source_frame_count,
        "mpf_index_and_secondary_frames_preserved": (
            source_metadata.source_format != "MPO"
        ),
        "source_exif_tags": len(source_exif),
        "source_icc_bytes": len(source_icc or b""),
        "source_xmp_bytes": len(source_xmp or b""),
        "jpeg_metadata_segment_count": len(source_metadata.jpeg_markers),
    }
    checks["primary_metadata_preserved"] = all(
        checks[key]
        for key in (
            "dimensions_preserved",
            "exif_tags_preserved",
            "exif_app1_segments_preserved",
            "icc_profile_preserved",
            "icc_app2_segments_preserved",
            "iptc_app13_segments_preserved",
            "xmp_preserved",
            "xmp_app1_segments_preserved",
            "jpeg_metadata_segments_preserved",
        )
    )
    return checks


def _build_masks(
    image: np.ndarray,
    detections: list[DetectedText],
    wheel_regions: list[EllipseRegion],
    expansion: int,
) -> tuple[WheelMaskBundle, np.ndarray, np.ndarray]:
    wheel_masks = build_wheel_restoration_masks(
        image, detections, wheel_regions, expansion=expansion
    )
    wheel_detection_indices = set(wheel_masks.detection_masks)
    frame_detections = [
        detection
        for index, detection in enumerate(detections)
        if index not in wheel_detection_indices
    ]
    frame_mask = build_text_mask(image, frame_detections, expansion=expansion)
    return wheel_masks, frame_mask, cv2.bitwise_or(frame_mask, wheel_masks.mask)


def _process_photo(
    source_path: Path,
    output_dir: Path,
    detector: PaddleOCRDetector,
    residual_iterations: int = 2,
) -> dict[str, Any]:
    processing_started = time.perf_counter()
    source_hash_before = _sha256(source_path)
    loaded = load_image(source_path)
    height, width = loaded.bgr.shape[:2]
    output_dir.mkdir(parents=True, exist_ok=False)
    restorations_dir = output_dir / "restorations"
    regions_dir = output_dir / "regions"
    wheel_regions_dir = output_dir / "wheel_regions"
    wheel_regions = (
        find_elliptic_regions(loaded.bgr) if detector.enable_wheel_scan else []
    )
    restorations_dir.mkdir()
    regions_dir.mkdir()
    wheel_regions_dir.mkdir()

    detection_started = time.perf_counter()
    detections = detector.detect(loaded.bgr)
    detection_seconds = time.perf_counter() - detection_started
    dictionary_started = time.perf_counter()
    detections, dictionary_report = detector.rescan_dictionary_candidates(
        loaded.bgr, detections
    )
    dictionary_rescan_seconds = time.perf_counter() - dictionary_started
    logo_database_path = (
        Path(__file__).resolve().parents[1] / "models" / "logo_database.json"
    )
    logo_candidates = LogoDatabase.load(
        logo_database_path
    ).find_visual_candidates(loaded.bgr)
    detections.extend(
        DetectedText(
            candidate.polygon,
            "",
            candidate.confidence,
            source_view="logo_reference",
        )
        for candidate in logo_candidates
    )

    mask_started = time.perf_counter()
    wheel_masks, frame_mask, combined_mask = _build_masks(
        loaded.bgr, detections, wheel_regions, expansion=2
    )
    wheel_detection_indices = set(wheel_masks.detection_masks)
    mask_seconds = time.perf_counter() - mask_started
    _write_png(output_dir / "detection_overlay.png", _draw_detections(loaded.bgr, detections))
    _write_png(output_dir / "text_mask.png", combined_mask)
    _write_png(output_dir / "wheel_text_mask.png", wheel_masks.mask)

    wheel_region_reports = []
    for index, ellipse in enumerate(wheel_regions, start=1):
        x0, y0, x1, y1 = _ellipse_crop_bounds(ellipse, width, height)
        region_dir = wheel_regions_dir / f"ellipse_{index:03d}"
        region_dir.mkdir()
        crop_original = loaded.bgr[y0:y1, x0:x1]
        crop_mask = combined_mask[y0:y1, x0:x1]
        _write_png(region_dir / "original.png", crop_original)
        _write_png(region_dir / "text_mask.png", crop_mask)
        wheel_region_reports.append(
            {
                "index": index,
                "center_xy": ellipse.center,
                "axes_wh": ellipse.axes,
                "angle_degrees": ellipse.angle_degrees,
                "edge_support": ellipse.edge_support,
                "crop_bounds_xyxy": [x0, y0, x1, y1],
                "crop_directory": str(region_dir),
                "methods": {},
            }
        )

    restoration_results: dict[str, Any] = {}
    restored_by_method: dict[str, np.ndarray] = {}
    masks_by_method: dict[str, np.ndarray] = {}
    for method in WHEEL_RESTORATION_METHODS:
        method_started = time.perf_counter()
        frame_method = method if method in RESTORATION_METHODS else "telea"
        restored = restore_image(loaded.bgr, frame_mask, method=frame_method)
        restored_wheels = restore_wheel_image(loaded.bgr, wheel_masks, method=method)
        restored[wheel_masks.mask > 0] = restored_wheels[wheel_masks.mask > 0]
        method_detections = list(detections)
        current_wheel_masks = wheel_masks
        current_frame_mask = frame_mask
        current_mask = combined_mask
        secondary_started = time.perf_counter()
        secondary_detections: list[DetectedText] = []
        residual_passes: list[dict[str, Any]] = []
        for iteration in range(1, residual_iterations + 1):
            candidates = detector.detect(restored)
            candidates, residual_dictionary = (
                detector.rescan_dictionary_candidates(restored, candidates)
            )
            residual_logo_candidates = LogoDatabase.load(
                logo_database_path
            ).find_visual_candidates(restored)
            candidates.extend(
                DetectedText(
                    candidate.polygon,
                    "",
                    candidate.confidence,
                    source_view="logo_reference",
                )
                for candidate in residual_logo_candidates
            )
            secondary_detections.extend(candidates)
            updated_detections = [*method_detections, *candidates]
            next_wheel_masks, next_frame_mask, next_mask = _build_masks(
                loaded.bgr, updated_detections, wheel_regions, expansion=2
            )
            new_mask_pixels = int(
                np.count_nonzero((next_mask > 0) & (current_mask == 0))
            )
            residual_passes.append(
                {
                    "iteration": iteration,
                    "candidate_count": len(candidates),
                    "new_mask_pixels": new_mask_pixels,
                    "dictionary": residual_dictionary,
                    "logo_reference_candidate_count": len(
                        residual_logo_candidates
                    ),
                    "stopped": "no_new_pixel_evidence" if not new_mask_pixels else None,
                }
            )
            if not new_mask_pixels:
                break

            method_detections = updated_detections
            current_wheel_masks = next_wheel_masks
            current_frame_mask = next_frame_mask
            current_mask = next_mask
            restored = restore_image(
                loaded.bgr, current_frame_mask, method=frame_method
            )
            restored_wheels = restore_wheel_image(
                loaded.bgr, current_wheel_masks, method=method
            )
            restored[current_wheel_masks.mask > 0] = restored_wheels[
                current_wheel_masks.mask > 0
            ]

        restored_by_method[method] = restored
        masks_by_method[method] = current_mask
        outside_mask_unchanged = bool(
            np.array_equal(restored[current_mask == 0], loaded.bgr[current_mask == 0])
        )
        if not outside_mask_unchanged:
            raise AssertionError(f"{method} changed pixels outside the text mask")
        output_path = restorations_dir / f"{method}.jpg"
        save_image(output_path, restored, loaded.metadata, loaded.alpha)
        restoration_seconds = time.perf_counter() - method_started
        wheel_residuals = [
            detection
            for detection in secondary_detections
            if any(
                _detection_in_ellipse_band(detection, ellipse)
                for ellipse in wheel_regions
            )
        ]
        residual_wheel_masks = build_wheel_restoration_masks(
            loaded.bgr, wheel_residuals, wheel_regions, expansion=2
        )
        secondary_mask = current_mask
        secondary_dir = output_dir / "secondary_detection" / method
        secondary_dir.mkdir(parents=True, exist_ok=True)
        _write_png(
            secondary_dir / "detection_overlay.png",
            _draw_detections(restored, wheel_residuals),
        )
        _write_png(secondary_dir / "text_mask.png", secondary_mask)
        for region_report in wheel_region_reports:
            x0, y0, x1, y1 = region_report["crop_bounds_xyxy"]
            comparison = _comparison_crop(
                loaded.bgr[y0:y1, x0:x1],
                restored[y0:y1, x0:x1],
                masks_by_method[method][y0:y1, x0:x1],
                scale=2,
            )
            comparison_path = (
                Path(region_report["crop_directory"])
                / f"before_mask_after_{method}_2x.jpg"
            )
            _write_jpeg(comparison_path, comparison)
            region_report["methods"][method] = str(comparison_path)
        restoration_results[method] = {
            "output": str(output_path),
            "wheel_method": method,
            "frame_method": frame_method,
            "wheel_mask_pixels": int(np.count_nonzero(current_wheel_masks.mask)),
            "final_mask_pixels": int(np.count_nonzero(current_mask)),
            "outside_mask_unchanged_before_encoding": outside_mask_unchanged,
            "residual_iteration_limit": residual_iterations,
            "residual_iterations": residual_passes,
            "secondary_detection_count": len(secondary_detections),
            "secondary_wheel_detections": [
                {
                    "text": detection.text,
                    "confidence": detection.confidence,
                    "polygon": detection.polygon,
                    "source_view": detection.source_view,
                    "angle_degrees": detection.angle_degrees,
                }
                for detection in wheel_residuals
            ],
            "secondary_wheel_detection_count": len(wheel_residuals),
            "secondary_detection_overlay": str(
                secondary_dir / "detection_overlay.png"
            ),
            "secondary_text_mask": str(secondary_dir / "text_mask.png"),
            "restoration_seconds": round(restoration_seconds, 4),
            "secondary_detection_seconds": round(
                time.perf_counter() - secondary_started, 4
            ),
        }

    region_reports = []
    for index, detection in enumerate(detections, start=1):
        region_name = f"region_{index:03d}"
        region_dir = regions_dir / region_name
        region_dir.mkdir()
        x0, y0, x1, y1 = _crop_bounds(detection.polygon, width, height)
        is_wheel_detection = index - 1 in wheel_masks.detection_masks
        region_mask = wheel_masks.detection_masks.get(index - 1)
        if region_mask is None:
            region_mask = build_text_mask(loaded.bgr, [detection])
        crop_mask = region_mask[y0:y1, x0:x1]
        crop_original = loaded.bgr[y0:y1, x0:x1]
        _write_png(region_dir / "text_mask.png", crop_mask)

        per_method = {}
        for method in WHEEL_RESTORATION_METHODS:
            method_started = time.perf_counter()
            frame_method = method if method in RESTORATION_METHODS else "telea"
            if is_wheel_detection:
                crop_restored = restored_by_method[method][y0:y1, x0:x1]
                check_mask = combined_mask[y0:y1, x0:x1]
            else:
                crop_restored = restore_image(
                    crop_original,
                    crop_mask,
                    method=frame_method,
                )
                check_mask = crop_mask
            outside_region_mask_unchanged = bool(
                np.array_equal(
                    crop_restored[check_mask == 0],
                    crop_original[check_mask == 0],
                )
            )
            if not outside_region_mask_unchanged:
                raise AssertionError(
                    f"{method} changed pixels outside mask for {region_name}"
                )
            comparison = _comparison_crop(
                crop_original, crop_restored, crop_mask
            )
            comparison_path = region_dir / f"before_mask_after_{method}_2x.png"
            _write_png(comparison_path, comparison)
            per_method[method] = {
                "comparison_crop": str(comparison_path),
                "wheel_method": method if is_wheel_detection else None,
                "frame_method": frame_method,
                "outside_mask_unchanged_before_encoding": (
                    outside_region_mask_unchanged
                ),
                "restoration_seconds": round(time.perf_counter() - method_started, 4),
            }

        region_reports.append(
            {
                "index": index,
                "text": detection.text,
                "confidence": detection.confidence,
                "polygon": detection.polygon,
                "source_view": detection.source_view,
                "angle_degrees": detection.angle_degrees,
                "wheel_masked": is_wheel_detection,
                "crop_bounds_xyxy": [x0, y0, x1, y1],
                "mask_pixels": int(np.count_nonzero(crop_mask)),
                "methods": per_method,
            }
        )

    source_hash_after = _sha256(source_path)
    if source_hash_before != source_hash_after:
        raise AssertionError(f"original photograph changed during processing: {source_path}")

    metadata_checks = {
        method: _metadata_checks(
            source_path,
            Path(result["output"]),
            loaded.metadata,
        )
        for method, result in restoration_results.items()
    }
    report = {
        "source": str(source_path.resolve()),
        "source_sha256_before": source_hash_before,
        "source_sha256_after": source_hash_after,
        "source_integrity_preserved": source_hash_before == source_hash_after,
        "dimensions": [width, height],
        "source_format": loaded.metadata.source_format,
        "source_frame_count": loaded.metadata.source_frame_count,
        "output_note": (
            "MPO input is exported as its primary full-resolution JPEG frame. "
            "The MPO index and lower-resolution secondary frames are not retained."
            if loaded.metadata.source_format == "MPO"
            else None
        ),
        "detection_seconds": round(detection_seconds, 4),
        "dictionary_rescan_seconds": round(dictionary_rescan_seconds, 4),
        "dictionary": dictionary_report,
        "logo_reference_candidates": [
            {
                "entry_id": candidate.entry_id,
                "name": candidate.name,
                "confidence": candidate.confidence,
                "polygon": candidate.polygon,
                "reference_image": str(candidate.reference_path),
            }
            for candidate in logo_candidates
        ],
        "mask_generation_seconds": round(mask_seconds, 4),
        "processing_seconds": None,
        "detected_text": [
            {
                "index": index,
                "text": detection.text,
                "confidence": detection.confidence,
                "polygon": detection.polygon,
                "source_view": detection.source_view,
                "angle_degrees": detection.angle_degrees,
            }
            for index, detection in enumerate(detections, start=1)
        ],
        "elliptic_regions": wheel_region_reports,
        "masked_pixels": int(np.count_nonzero(combined_mask)),
        "residual_iteration_limit": residual_iterations,
        "restorations": restoration_results,
        "metadata_checks": metadata_checks,
        "regions": region_reports,
    }
    report["processing_seconds"] = round(
        time.perf_counter() - processing_started, 4
    )
    (output_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate OCR on local bicycle photographs."
    )
    parser.add_argument(
        "--dictionary-file",
        default="models/bicycle_brands.json",
        help="local bicycle brand/model dictionary JSON file",
    )
    parser.add_argument(
        "--no-dictionary-rescan",
        action="store_true",
        help="disable dictionary-guided OCR rescans",
    )
    parser.add_argument(
        "--residual-iterations",
        type=int,
        default=2,
        help="maximum additional detection/restoration passes per method",
    )
    scan_group = parser.add_mutually_exclusive_group()
    scan_group.add_argument(
        "--wheel-scan",
        action="store_true",
        dest="deep_scan",
        help="enable Deep Scan (enabled by default)",
    )
    scan_group.add_argument(
        "--no-deep-scan",
        "--no-wheel-scan",
        action="store_false",
        dest="deep_scan",
        help="disable Deep Scan",
    )
    parser.set_defaults(deep_scan=True)
    args = parser.parse_args()
    if args.residual_iterations < 0:
        parser.error("--residual-iterations must be non-negative")

    input_dir = Path("test_images")
    photos = sorted(
        path
        for path in input_dir.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not photos:
        raise FileNotFoundError(f"no supported real photographs found in {input_dir}")

    run_dir = VALIDATION_ROOT / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=False)
    detector = PaddleOCRDetector(
        tile_size=1536,
        overlap=256,
        model_dir="models",
        dictionary_path=args.dictionary_file,
        enable_dictionary_rescan=not args.no_dictionary_rescan,
        enable_wheel_scan=args.deep_scan,
    )
    summary = []
    for photo in photos:
        print(f"Processing {photo.name} ...", flush=True)
        report = _process_photo(
            photo,
            run_dir / photo.stem,
            detector,
            residual_iterations=args.residual_iterations,
        )
        summary.append(report)
        print(
            f"  {len(report['detected_text'])} detections; "
            f"{report['processing_seconds']:.2f}s; "
            f"source integrity={report['source_integrity_preserved']}",
            flush=True,
        )

    manifest = {
        "input_directory": str(input_dir.resolve()),
        "run_directory": str(run_dir.resolve()),
        "photos_processed": len(summary),
        "photos": summary,
    }
    (run_dir / "summary.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Validation outputs: {run_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
