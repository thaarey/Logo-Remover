from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.detection.bicycle_dictionary import BicycleDictionary, DictionaryCandidate
from app.detection.preprocessing import create_ocr_views
from app.detection.wheel_regions import (
    EllipseRegion,
    find_elliptic_regions,
    unwrap_ellipse,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DetectedText:
    polygon: tuple[tuple[int, int], ...]
    text: str
    confidence: float
    source_view: str = "original"
    angle_degrees: int = 0


class PaddleOCRDetector:
    """Run PaddleOCR on overlapping tiles without resizing the source image."""

    def __init__(
        self,
        tile_size: int = 1536,
        overlap: int = 256,
        model_dir: str | Path = "models",
        engine: Any | None = None,
        dictionary_path: str | Path | None = None,
        enable_dictionary_rescan: bool = True,
        enable_wheel_scan: bool = True,
    ) -> None:
        if tile_size < 32:
            raise ValueError("tile_size must be at least 32 pixels")
        if overlap < 0 or overlap >= tile_size:
            raise ValueError("overlap must be non-negative and smaller than tile_size")

        self.tile_size = tile_size
        self.overlap = overlap
        self.dictionary = BicycleDictionary.load(
            dictionary_path or Path(model_dir) / "bicycle_brands.json"
        )
        self.enable_dictionary_rescan = enable_dictionary_rescan
        self.enable_wheel_scan = enable_wheel_scan
        if engine is None:
            from paddleocr import PaddleOCR

            model_path = Path(model_dir)
            self.engine = PaddleOCR(
                use_angle_cls=True,
                lang="en",
                show_log=False,
                det_model_dir=str(model_path / "det"),
                rec_model_dir=str(model_path / "rec"),
                cls_model_dir=str(model_path / "cls"),
            )
        else:
            self.engine = engine

    def detect(self, image: np.ndarray) -> list[DetectedText]:
        if image.ndim not in (2, 3) or image.shape[0] == 0 or image.shape[1] == 0:
            raise ValueError("image must be a non-empty 2D or 3D array")

        detections = _deduplicate(
            self._detect_tiled(image, source_view="original")
        )
        if self.enable_wheel_scan:
            curved_image = (
                cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
                if image.ndim == 2
                else image
            )
            curved_detections = self.detect_curved_text(curved_image)
            for candidate in curved_detections:
                if any(
                    _bbox_iou(candidate.polygon, existing.polygon) >= 0.5
                    for existing in detections
                ):
                    continue
                detections.append(candidate)
        return detections

    def rescan_dictionary_candidates(
        self, image: np.ndarray, detections: list[DetectedText]
    ) -> tuple[list[DetectedText], dict[str, Any]]:
        if image.ndim not in (2, 3) or image.shape[0] == 0 or image.shape[1] == 0:
            raise ValueError("image must be a non-empty 2D or 3D array")
        if not self.enable_dictionary_rescan:
            return detections, {"enabled": False, "matches": [], "rescans": []}

        candidates = self.dictionary.find_candidates(detections)
        additional_detections: list[DetectedText] = []
        match_reports: list[dict[str, Any]] = []
        rescan_reports: list[dict[str, Any]] = []
        for candidate in candidates:
            match_reports.append(_candidate_report(candidate))
            if (
                candidate.match.match_type == "exact"
                and len(candidate.detection_indices) == 1
            ):
                continue
            rescanned = self._rescan_candidate(image, candidate)
            additional_detections.extend(rescanned)
            rescan_reports.append(
                {
                    "dictionary_name": candidate.match.name,
                    "matched_ocr": candidate.match.query,
                    "match_type": candidate.match.match_type,
                    "score": candidate.match.score,
                    "detection_indices": candidate.detection_indices,
                    "rescan_text": [
                        {
                            "text": item.text,
                            "confidence": item.confidence,
                            "polygon": item.polygon,
                        }
                        for item in rescanned
                    ],
                }
            )

        combined = list(detections)
        for candidate in _deduplicate(additional_detections):
            if any(
                item.text == candidate.text
                and _bbox_iou(item.polygon, candidate.polygon) >= 0.85
                for item in combined
            ):
                continue
            combined.append(candidate)

        return combined, {
            "enabled": True,
            "matches": match_reports,
            "rescans": rescan_reports,
        }

    def _rescan_candidate(
        self, image: np.ndarray, candidate: DictionaryCandidate
    ) -> list[DetectedText]:
        polygon = np.asarray(candidate.polygon, dtype=np.int32)
        x0, y0 = polygon.min(axis=0)
        x1, y1 = polygon.max(axis=0)
        padding = max(8, int(max(x1 - x0, y1 - y0) * 0.45))
        left = max(0, int(x0) - padding)
        top = max(0, int(y0) - padding)
        right = min(image.shape[1], int(x1) + padding + 1)
        bottom = min(image.shape[0], int(y1) + padding + 1)
        if left >= right or top >= bottom:
            return []

        crop = image[top:bottom, left:right]
        scale = max(1.0, min(2.0, 1536.0 / max(crop.shape[:2])))
        if scale > 1.0:
            crop = cv2.resize(
                crop,
                None,
                fx=scale,
                fy=scale,
                interpolation=cv2.INTER_CUBIC,
            )
        result = self.engine.ocr(crop, cls=True)
        local_detections = _parse_result(
            result, 0, 0, source_view="dictionary_rescan"
        )
        mapped: list[DetectedText] = []
        for item in local_detections:
            mapped.append(
                DetectedText(
                    polygon=tuple(
                        (
                            int(round(point[0] / scale)) + left,
                            int(round(point[1] / scale)) + top,
                        )
                        for point in item.polygon
                    ),
                    text=item.text,
                    confidence=item.confidence,
                    source_view="dictionary_rescan",
                )
            )
        return mapped

    def detect_curved_text(
        self,
        image: np.ndarray,
        ellipses: list[EllipseRegion] | None = None,
    ) -> list[DetectedText]:
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("image must be a BGR color image")
        if image.shape[0] == 0 or image.shape[1] == 0:
            raise ValueError("image must be a non-empty BGR color image")

        regions = ellipses if ellipses is not None else find_elliptic_regions(image)
        detections: list[DetectedText] = []
        for index, ellipse in enumerate(regions, start=1):
            unwrapped = unwrap_ellipse(image, ellipse)
            curved_detections = self._detect_elliptic_text(
                unwrapped.image, index
            )
            for detection in curved_detections:
                detections.append(
                    DetectedText(
                        polygon=unwrapped.map_polygon(detection.polygon),
                        text=detection.text,
                        confidence=detection.confidence,
                        source_view=detection.source_view,
                        angle_degrees=detection.angle_degrees,
                    )
                )
        return _deduplicate(detections)

    def _detect_elliptic_text(
        self, unwrapped: np.ndarray, region_index: int
    ) -> list[DetectedText]:
        views = create_ocr_views(unwrapped)
        detections: list[DetectedText] = []
        for view_name, view in views.items():
            angles = (0, 45, 90, 135) if view_name == "clahe" else (0,)
            for angle in angles:
                detections.extend(
                    self._detect_tiled(
                        view,
                        source_view=f"ellipse_{region_index}:{view_name}",
                        angles=(angle,),
                    )
                )
        return _merge_fragments(_deduplicate(detections))

    def _detect_tiled(
        self,
        image: np.ndarray,
        source_view: str,
        angles: tuple[int, ...] = (0,),
    ) -> list[DetectedText]:
        height, width = image.shape[:2]
        detections: list[DetectedText] = []
        for top in _tile_origins(height, self.tile_size, self.overlap):
            for left in _tile_origins(width, self.tile_size, self.overlap):
                tile = image[
                    top : min(top + self.tile_size, height),
                    left : min(left + self.tile_size, width),
                ]
                for angle in angles:
                    rotated, inverse = _rotate_tile(tile, angle)
                    result = self.engine.ocr(rotated, cls=True)
                    parsed = _parse_result(
                        result,
                        0,
                        0,
                        source_view=source_view,
                        angle_degrees=angle,
                    )
                    for detection in parsed:
                        polygon = tuple(
                            _map_point(point, inverse, left, top)
                            for point in detection.polygon
                        )
                        detections.append(
                            DetectedText(
                                polygon,
                                detection.text,
                                detection.confidence,
                                source_view,
                                angle,
                            )
                        )
        return detections


def _tile_origins(length: int, tile_size: int, overlap: int) -> list[int]:
    if length <= tile_size:
        return [0]
    stride = tile_size - overlap
    origins = list(range(0, length - tile_size + 1, stride))
    last = length - tile_size
    if origins[-1] != last:
        origins.append(last)
    return origins


def _parse_result(
    result: Any,
    x_offset: int,
    y_offset: int,
    source_view: str = "original",
    angle_degrees: int = 0,
) -> list[DetectedText]:
    if not result:
        return []

    lines = result[0] if isinstance(result, (list, tuple)) else result
    if not lines:
        return []

    detections = []
    for line in lines:
        try:
            points, recognition = line
            text, confidence = recognition
            polygon = tuple(
                (int(round(float(point[0]))) + x_offset, int(round(float(point[1]))) + y_offset)
                for point in points
            )
            if len(polygon) >= 3:
                detections.append(
                    DetectedText(
                        polygon,
                        str(text),
                        float(confidence),
                        source_view,
                        angle_degrees,
                    )
                )
        except (TypeError, ValueError, IndexError):
            logger.warning("Ignoring malformed PaddleOCR result item: %r", line)
            continue
    return detections


def _deduplicate(detections: list[DetectedText]) -> list[DetectedText]:
    ranked = sorted(detections, key=lambda item: item.confidence, reverse=True)
    kept: list[DetectedText] = []
    for candidate in ranked:
        if any(_bbox_iou(candidate.polygon, item.polygon) >= 0.5 for item in kept):
            continue
        kept.append(candidate)
    return kept


def _rotate_tile(tile: np.ndarray, angle_degrees: int) -> tuple[np.ndarray, np.ndarray]:
    if angle_degrees % 360 == 0:
        return tile, np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

    height, width = tile.shape[:2]
    center = (width / 2.0, height / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle_degrees, 1.0)
    radians = np.deg2rad(angle_degrees)
    output_width = int(np.ceil(height * abs(np.sin(radians)) + width * abs(np.cos(radians))))
    output_height = int(np.ceil(height * abs(np.cos(radians)) + width * abs(np.sin(radians))))
    matrix[0, 2] += output_width / 2.0 - center[0]
    matrix[1, 2] += output_height / 2.0 - center[1]
    rotated = cv2.warpAffine(
        tile,
        matrix,
        (output_width, output_height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return rotated, cv2.invertAffineTransform(matrix)


def _map_point(
    point: tuple[int, int], inverse: np.ndarray, x_offset: int, y_offset: int
) -> tuple[int, int]:
    x, y = point
    return (
        int(round(inverse[0, 0] * x + inverse[0, 1] * y + inverse[0, 2]))
        + x_offset,
        int(round(inverse[1, 0] * x + inverse[1, 1] * y + inverse[1, 2]))
        + y_offset,
    )


def _merge_fragments(detections: list[DetectedText]) -> list[DetectedText]:
    ordered = sorted(
        detections,
        key=lambda item: (
            (min(point[1] for point in item.polygon) + max(point[1] for point in item.polygon)) / 2,
            min(point[0] for point in item.polygon),
        ),
    )
    merged: list[DetectedText] = []
    for candidate in ordered:
        if not merged:
            merged.append(candidate)
            continue
        previous = merged[-1]
        px0, py0, px1, py1 = _bounds(previous.polygon)
        cx0, cy0, cx1, cy1 = _bounds(candidate.polygon)
        previous_height = max(1, py1 - py0)
        candidate_height = max(1, cy1 - cy0)
        vertical_overlap = max(0, min(py1, cy1) - max(py0, cy0))
        overlap_ratio = vertical_overlap / min(previous_height, candidate_height)
        horizontal_gap = cx0 - px1
        if (
            overlap_ratio >= 0.5
            and -0.25 * previous_height <= horizontal_gap <= 1.5 * previous_height
        ):
            x0, y0 = min(px0, cx0), min(py0, cy0)
            x1, y1 = max(px1, cx1), max(py1, cy1)
            separator = " " if horizontal_gap > 0.25 * previous_height else ""
            merged[-1] = DetectedText(
                polygon=((x0, y0), (x1, y0), (x1, y1), (x0, y1)),
                text=f"{previous.text}{separator}{candidate.text}",
                confidence=min(previous.confidence, candidate.confidence),
                source_view=previous.source_view,
                angle_degrees=previous.angle_degrees,
            )
        else:
            merged.append(candidate)
    return merged


def _bounds(polygon: tuple[tuple[int, int], ...]) -> tuple[int, int, int, int]:
    return (
        min(point[0] for point in polygon),
        min(point[1] for point in polygon),
        max(point[0] for point in polygon),
        max(point[1] for point in polygon),
    )


def _candidate_report(candidate: DictionaryCandidate) -> dict[str, Any]:
    return {
        "dictionary_name": candidate.match.name,
        "kind": candidate.match.kind,
        "matched_ocr": candidate.match.query,
        "match_type": candidate.match.match_type,
        "score": candidate.match.score,
        "detection_indices": candidate.detection_indices,
        "polygon": candidate.polygon,
    }


def _bbox_iou(
    first: tuple[tuple[int, int], ...], second: tuple[tuple[int, int], ...]
) -> float:
    ax0 = min(point[0] for point in first)
    ay0 = min(point[1] for point in first)
    ax1 = max(point[0] for point in first)
    ay1 = max(point[1] for point in first)
    bx0 = min(point[0] for point in second)
    by0 = min(point[1] for point in second)
    bx1 = max(point[0] for point in second)
    by1 = max(point[1] for point in second)
    intersection = max(0, min(ax1, bx1) - max(ax0, bx0)) * max(
        0, min(ay1, by1) - max(ay0, by0)
    )
    union = max(0, ax1 - ax0) * max(0, ay1 - ay0)
    union += max(0, bx1 - bx0) * max(0, by1 - by0) - intersection
    return intersection / union if union else 0.0
