from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.detection.ocr import DetectedText, PaddleOCRDetector
from app.detection.logo_database import LogoDatabase
from app.detection.wheel_regions import EllipseRegion, find_elliptic_regions
from app.masking.text_mask import build_text_mask
from app.masking.wheel_mask import WheelMaskBundle, build_wheel_restoration_masks
from app.metadata.image_io import load_image, save_image
from app.restoration.inpaint import RESTORATION_METHODS, restore_image
from app.restoration.wheel import restore_wheel_image


def process_image(
    input_path: str | Path,
    output_path: str | Path,
    debug_dir: str | Path,
    detector: Any | None = None,
    restoration_method: str = "telea",
    mask_expansion: int = 1,
    residual_iterations: int = 2,
) -> dict[str, Any]:
    source_path = Path(input_path).resolve()
    destination_path = Path(output_path).resolve()
    debug_path = Path(debug_dir).resolve()
    if source_path == destination_path:
        raise ValueError("output_path must not overwrite the original image")
    if destination_path.exists():
        raise FileExistsError(f"output already exists: {destination_path}")
    if source_path.parent == destination_path.parent or source_path.parent in destination_path.parents:
        raise ValueError("output_path must be in a separate directory from the original")
    if source_path.parent == debug_path or source_path.parent in debug_path.parents:
        raise ValueError("debug_dir must be separate from the original image folder")
    if restoration_method not in RESTORATION_METHODS:
        raise ValueError(f"restoration_method must be one of {RESTORATION_METHODS}")
    if mask_expansion < 0:
        raise ValueError("mask_expansion must be non-negative")
    if residual_iterations < 0:
        raise ValueError("residual_iterations must be non-negative")

    started = time.perf_counter()
    loaded = load_image(source_path)
    if detector is None:
        detector = PaddleOCRDetector()
    detections: list[DetectedText] = detector.detect(loaded.bgr)
    logo_database_path = (
        Path(__file__).resolve().parent.parent / "models" / "logo_database.json"
    )
    logo_candidates = []
    if logo_database_path.is_file():
        logo_candidates = LogoDatabase.load(
            logo_database_path
        ).find_visual_candidates(loaded.bgr)
        for candidate in logo_candidates:
            detections.append(
                DetectedText(
                    polygon=candidate.polygon,
                    text="",
                    confidence=candidate.confidence,
                    source_view="logo_reference",
                )
            )
    dictionary_report: dict[str, Any] = {
        "enabled": False,
        "matches": [],
        "rescans": [],
    }
    dictionary_rescan_seconds = 0.0
    if isinstance(detector, PaddleOCRDetector):
        rescan_started = time.perf_counter()
        detections, dictionary_report = detector.rescan_dictionary_candidates(
            loaded.bgr, detections
        )
        dictionary_rescan_seconds = time.perf_counter() - rescan_started
    wheel_ellipses = (
        find_elliptic_regions(loaded.bgr)
        if isinstance(detector, PaddleOCRDetector) and detector.enable_wheel_scan
        else []
    )
    frame_mask, wheel_masks, mask = _build_masks(
        loaded.bgr, detections, wheel_ellipses, mask_expansion
    )
    restored = _restore(
        loaded.bgr, frame_mask, wheel_masks, restoration_method
    )
    residual_passes: list[dict[str, Any]] = []
    residual_detections: list[DetectedText] = []
    for iteration in range(1, residual_iterations + 1):
        candidates = detector.detect(restored)
        residual_dictionary: dict[str, Any] = {
            "enabled": False,
            "matches": [],
            "rescans": [],
        }
        if isinstance(detector, PaddleOCRDetector):
            candidates, residual_dictionary = detector.rescan_dictionary_candidates(
                restored, candidates
            )
        residual_logo_candidates = (
            LogoDatabase.load(logo_database_path).find_visual_candidates(restored)
            if logo_database_path.is_file()
            else []
        )
        candidates.extend(
            DetectedText(
                polygon=candidate.polygon,
                text="",
                confidence=candidate.confidence,
                source_view="logo_reference",
            )
            for candidate in residual_logo_candidates
        )
        new_detections = _new_detections(detections, candidates)
        residual_detections.extend(new_detections)
        if not new_detections:
            residual_passes.append(
                {
                    "iteration": iteration,
                    "new_detection_count": 0,
                    "new_mask_pixels": 0,
                    "dictionary": residual_dictionary,
                    "logo_reference_candidate_count": len(
                        residual_logo_candidates
                    ),
                    "stopped": "no_new_detections",
                }
            )
            break

        updated_detections = [*detections, *new_detections]
        next_frame_mask, next_wheel_masks, next_mask = _build_masks(
            loaded.bgr,
            updated_detections,
            wheel_ellipses,
            mask_expansion,
        )
        new_mask_pixels = int(np.count_nonzero((next_mask > 0) & (mask == 0)))
        residual_passes.append(
            {
                "iteration": iteration,
                "new_detection_count": len(new_detections),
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

        detections = updated_detections
        frame_mask, wheel_masks, mask = (
            next_frame_mask,
            next_wheel_masks,
            next_mask,
        )
        restored = _restore(
            loaded.bgr, frame_mask, wheel_masks, restoration_method
        )

    if not np.array_equal(restored[mask == 0], loaded.bgr[mask == 0]):
        raise AssertionError("restoration changed pixels outside the final mask")

    save_image(destination_path, restored, loaded.metadata, loaded.alpha)
    _write_debug_files(
        source_path,
        debug_path,
        loaded.bgr,
        restored,
        mask,
        detections,
    )
    report = {
        "input": str(source_path),
        "output": str(destination_path),
        "image_width": int(loaded.bgr.shape[1]),
        "image_height": int(loaded.bgr.shape[0]),
        "restoration_method": restoration_method,
        "mask_expansion": mask_expansion,
        "masked_pixels": int(np.count_nonzero(mask)),
        "wheel_mask_pixels": int(np.count_nonzero(wheel_masks.mask)),
        "wheel_regions_restored": len(wheel_masks.regions),
        "detected_text": [
            {
                "text": detection.text,
                "confidence": detection.confidence,
                "polygon": detection.polygon,
                "source_view": detection.source_view,
                "angle_degrees": detection.angle_degrees,
            }
            for detection in detections
        ],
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
        "dictionary": dictionary_report,
        "dictionary_rescan_seconds": round(dictionary_rescan_seconds, 4),
        "residual_iteration_limit": residual_iterations,
        "residual_iterations": residual_passes,
        "residual_detections": [
            {
                "text": detection.text,
                "confidence": detection.confidence,
                "polygon": detection.polygon,
                "source_view": detection.source_view,
            }
            for detection in residual_detections
        ],
        "processing_seconds": round(time.perf_counter() - started, 4),
    }
    report_path = debug_path / f"{source_path.stem}_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _build_masks(
    image: np.ndarray,
    detections: list[DetectedText],
    wheel_ellipses: list[EllipseRegion],
    expansion: int,
) -> tuple[np.ndarray, WheelMaskBundle, np.ndarray]:
    wheel_masks = build_wheel_restoration_masks(
        image, detections, wheel_ellipses, expansion=expansion
    )
    wheel_detection_indices = set(wheel_masks.detection_masks)
    frame_detections = [
        detection
        for index, detection in enumerate(detections)
        if index not in wheel_detection_indices
    ]
    frame_mask = build_text_mask(image, frame_detections, expansion=expansion)
    return frame_mask, wheel_masks, cv2.bitwise_or(frame_mask, wheel_masks.mask)


def _restore(
    image: np.ndarray,
    frame_mask: np.ndarray,
    wheel_masks: WheelMaskBundle,
    method: str,
) -> np.ndarray:
    restored = restore_image(image, frame_mask, method=method)
    wheel_restored = restore_wheel_image(image, wheel_masks, method="texture_clone")
    restored[wheel_masks.mask > 0] = wheel_restored[wheel_masks.mask > 0]
    return restored


def _new_detections(
    existing: list[DetectedText],
    candidates: list[DetectedText],
) -> list[DetectedText]:
    new_items: list[DetectedText] = []
    for candidate in candidates:
        if any(
            candidate.text == previous.text
            and _polygon_iou(candidate.polygon, previous.polygon) >= 0.85
            for previous in [*existing, *new_items]
        ):
            continue
        new_items.append(candidate)
    return new_items


def _polygon_iou(
    first: tuple[tuple[int, int], ...],
    second: tuple[tuple[int, int], ...],
) -> float:
    def bounds(polygon: tuple[tuple[int, int], ...]) -> tuple[int, int, int, int]:
        return (
            min(point[0] for point in polygon),
            min(point[1] for point in polygon),
            max(point[0] for point in polygon),
            max(point[1] for point in polygon),
        )

    ax0, ay0, ax1, ay1 = bounds(first)
    bx0, by0, bx1, by1 = bounds(second)
    intersection = max(0, min(ax1, bx1) - max(ax0, bx0)) * max(
        0, min(ay1, by1) - max(ay0, by0)
    )
    union = max(0, ax1 - ax0) * max(0, ay1 - ay0)
    union += max(0, bx1 - bx0) * max(0, by1 - by0) - intersection
    return intersection / union if union else 0.0


def _write_debug_files(
    source_path: Path,
    debug_path: Path,
    original: np.ndarray,
    restored: np.ndarray,
    mask: np.ndarray,
    detections: list[DetectedText],
) -> None:
    debug_path.mkdir(parents=True, exist_ok=True)
    stem = source_path.stem
    _write_png(debug_path / f"{stem}_original.png", original)
    overlay = original.copy()
    for detection in detections:
        polygon = np.asarray(detection.polygon, dtype=np.int32)
        cv2.polylines(overlay, [polygon], isClosed=True, color=(0, 0, 255), thickness=2)
    _write_png(debug_path / f"{stem}_detections.png", overlay)
    _write_png(debug_path / f"{stem}_mask.png", mask)
    _write_png(debug_path / f"{stem}_restored.png", restored)
    comparison = np.concatenate((original, restored), axis=1)
    _write_png(debug_path / f"{stem}_comparison.png", comparison)


def _write_png(path: Path, image: np.ndarray) -> None:
    if not cv2.imwrite(str(path), image):
        raise OSError(f"failed to write debug image: {path}")
