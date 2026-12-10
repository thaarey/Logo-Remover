from __future__ import annotations

import re
from dataclasses import dataclass

import cv2
import numpy as np

from app.detection.ocr import DetectedText
from app.detection.wheel_regions import EllipseRegion, UnwrappedRegion, unwrap_ellipse


@dataclass(frozen=True)
class SourceProjection:
    bounds: tuple[int, int, int, int]
    source_shape: tuple[int, int]
    map_x: np.ndarray
    map_y: np.ndarray
    valid: np.ndarray


@dataclass(frozen=True)
class WheelMaskRegion:
    ellipse: EllipseRegion
    unwrapped: UnwrappedRegion
    unwrapped_mask: np.ndarray
    source_mask: np.ndarray
    projection: SourceProjection
    detection_indices: tuple[int, ...]


@dataclass(frozen=True)
class WheelMaskBundle:
    mask: np.ndarray
    regions: tuple[WheelMaskRegion, ...]
    detection_masks: dict[int, np.ndarray]


def build_wheel_restoration_masks(
    image: np.ndarray,
    detections: list[DetectedText],
    ellipses: list[EllipseRegion],
    expansion: int = 2,
) -> WheelMaskBundle:
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be a BGR color image")
    if expansion < 0:
        raise ValueError("expansion must be non-negative")

    image_height, image_width = image.shape[:2]
    combined_mask = np.zeros((image_height, image_width), dtype=np.uint8)
    regions: list[WheelMaskRegion] = []
    detection_masks: dict[int, np.ndarray] = {}

    for ellipse_index, ellipse in enumerate(ellipses, start=1):
        selected = [
            (index, detection)
            for index, detection in enumerate(detections)
            if _belongs_to_ellipse(detection, ellipse, ellipse_index)
        ]
        if not selected:
            continue

        unwrapped = unwrap_ellipse(image, ellipse)
        projection = _source_projection(image.shape, unwrapped)
        region_mask = np.zeros(unwrapped.image.shape[:2], dtype=np.uint8)
        region_detection_masks: dict[int, np.ndarray] = {}
        for detection_index, detection in selected:
            polygon = unwrapped.map_source_polygon(detection.polygon)
            detection_mask = _build_inscription_mask(
                unwrapped.image, polygon, expansion
            )
            if not np.any(detection_mask):
                continue
            detection_mask = _duplicate_wrap_mask(
                detection_mask, unwrapped.circumference
            )
            region_detection_masks[detection_index] = detection_mask
            region_mask = cv2.bitwise_or(region_mask, detection_mask)

        if not np.any(region_mask):
            continue

        occupied_rows = np.flatnonzero(np.any(region_mask > 0, axis=1))
        inscription_height = int(np.ptp(occupied_rows)) + 1
        segment_height = max(3, min(7, int(round(inscription_height * 0.12)) | 1))
        segment_kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (5, segment_height)
        )
        region_mask = cv2.morphologyEx(
            region_mask, cv2.MORPH_CLOSE, segment_kernel
        )
        source_mask = _map_mask_to_source(region_mask, projection)
        if not np.any(source_mask):
            continue

        for detection_index, detection_mask in region_detection_masks.items():
            detection_masks[detection_index] = _map_mask_to_source(
                detection_mask, projection
            )
        combined_mask = cv2.bitwise_or(combined_mask, source_mask)
        regions.append(
            WheelMaskRegion(
                ellipse=ellipse,
                unwrapped=unwrapped,
                unwrapped_mask=region_mask,
                source_mask=source_mask,
                projection=projection,
                detection_indices=tuple(region_detection_masks),
            )
        )

    return WheelMaskBundle(combined_mask, tuple(regions), detection_masks)


def _belongs_to_ellipse(
    detection: DetectedText, ellipse: EllipseRegion, ellipse_index: int
) -> bool:
    match = re.match(r"ellipse_(\d+)", detection.source_view)
    if match is not None:
        return int(match.group(1)) == ellipse_index

    center_x = float(np.mean([point[0] for point in detection.polygon]))
    center_y = float(np.mean([point[1] for point in detection.polygon]))
    dx, dy = center_x - ellipse.center[0], center_y - ellipse.center[1]
    angle = np.deg2rad(ellipse.angle_degrees)
    local_x = dx * np.cos(angle) + dy * np.sin(angle)
    local_y = -dx * np.sin(angle) + dy * np.cos(angle)
    radius = np.hypot(
        local_x / (ellipse.axes[0] / 2.0),
        local_y / (ellipse.axes[1] / 2.0),
    )
    return 0.58 <= radius <= 1.08


def _source_projection(
    image_shape: tuple[int, ...], unwrapped: UnwrappedRegion
) -> SourceProjection:
    height, width = image_shape[:2]
    ellipse = unwrapped.ellipse
    axis_a, axis_b = ellipse.axes[0] / 2.0, ellipse.axes[1] / 2.0
    angle = np.deg2rad(ellipse.angle_degrees)
    outer_a = axis_a * unwrapped.outer_fraction
    outer_b = axis_b * unwrapped.outer_fraction
    radius_x = np.sqrt((outer_a * np.cos(angle)) ** 2 + (outer_b * np.sin(angle)) ** 2)
    radius_y = np.sqrt((outer_a * np.sin(angle)) ** 2 + (outer_b * np.cos(angle)) ** 2)
    x0 = max(0, int(np.floor(ellipse.center[0] - radius_x - 2)))
    y0 = max(0, int(np.floor(ellipse.center[1] - radius_y - 2)))
    x1 = min(width, int(np.ceil(ellipse.center[0] + radius_x + 3)))
    y1 = min(height, int(np.ceil(ellipse.center[1] + radius_y + 3)))
    if x0 >= x1 or y0 >= y1:
        raise ValueError("ellipse projection does not intersect the source image")

    grid_y, grid_x = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dx = grid_x - ellipse.center[0]
    dy = grid_y - ellipse.center[1]
    local_x = dx * np.cos(angle) + dy * np.sin(angle)
    local_y = -dx * np.sin(angle) + dy * np.cos(angle)
    normalized_x = local_x / axis_a
    normalized_y = local_y / axis_b
    radius = np.sqrt(normalized_x**2 + normalized_y**2)
    theta = np.mod(np.arctan2(normalized_y, normalized_x), 2.0 * np.pi)
    map_x = (
        theta / (2.0 * np.pi) * unwrapped.circumference + unwrapped.wrap_offset
    ).astype(np.float32)
    map_y = (
        (radius - unwrapped.inner_fraction)
        / (unwrapped.outer_fraction - unwrapped.inner_fraction)
        * (unwrapped.height - 1)
    ).astype(np.float32)
    valid = (
        (radius >= unwrapped.inner_fraction)
        & (radius <= unwrapped.outer_fraction)
        & (map_x >= 0)
        & (map_x < unwrapped.image.shape[1] - 1)
        & (map_y >= 0)
        & (map_y < unwrapped.image.shape[0] - 1)
    )
    return SourceProjection(
        (x0, y0, x1, y1), (height, width), map_x, map_y, valid
    )


def _map_mask_to_source(
    unwrapped_mask: np.ndarray, projection: SourceProjection
) -> np.ndarray:
    mapped = cv2.remap(
        unwrapped_mask,
        projection.map_x,
        projection.map_y,
        cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    mapped[~projection.valid] = 0
    output = np.zeros(projection.source_shape, dtype=np.uint8)
    x0, y0, x1, y1 = projection.bounds
    output[y0:y1, x0:x1] = mapped
    return output


def _duplicate_wrap_mask(mask: np.ndarray, circumference: int) -> np.ndarray:
    shifted_left = cv2.warpAffine(
        mask,
        np.float32([[1, 0, -circumference], [0, 1, 0]]),
        (mask.shape[1], mask.shape[0]),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    shifted_right = cv2.warpAffine(
        mask,
        np.float32([[1, 0, circumference], [0, 1, 0]]),
        (mask.shape[1], mask.shape[0]),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return cv2.max(mask, cv2.max(shifted_left, shifted_right))


def _build_inscription_mask(
    image: np.ndarray,
    polygon: tuple[tuple[int, int], ...],
    expansion: int,
) -> np.ndarray:
    height, width = image.shape[:2]
    output = np.zeros((height, width), dtype=np.uint8)
    points = np.asarray(polygon, dtype=np.int32)
    if points.ndim != 2 or points.shape[0] < 3:
        return output
    glyph_height = int(np.ptp(points[:, 1]))
    if glyph_height < 2:
        return output

    margin_x = max(expansion, 2, min(8, int(round(glyph_height * 0.08))))
    margin_y = max(expansion, 2, min(6, int(round(glyph_height * 0.08))))
    x0 = max(0, int(points[:, 0].min()) - margin_x - 2)
    y0 = max(0, int(points[:, 1].min()) - margin_y - 2)
    x1 = min(width, int(points[:, 0].max()) + margin_x + 3)
    y1 = min(height, int(points[:, 1].max()) + margin_y + 3)
    if x0 >= x1 or y0 >= y1:
        return output

    local_points = points - np.array([x0, y0], dtype=np.int32)
    roi_shape = (y1 - y0, x1 - x0)
    polygon_mask = np.zeros(roi_shape, dtype=np.uint8)
    cv2.fillPoly(polygon_mask, [local_points], 255)
    local_image = image[y0:y1, x0:x1]
    gray = cv2.cvtColor(local_image, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(local_image, cv2.COLOR_BGR2LAB)

    ring_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    ring = (cv2.dilate(polygon_mask, ring_kernel) > 0) & (polygon_mask == 0)
    inside = polygon_mask > 0
    if not np.any(inside):
        return output

    otsu_threshold, _ = cv2.threshold(
        gray[inside].reshape(-1, 1),
        0,
        255,
        cv2.THRESH_BINARY | cv2.THRESH_OTSU,
    )
    low_class = inside & (gray <= otsu_threshold)
    high_class = inside & (gray > otsu_threshold)
    if np.any(ring) and np.any(low_class) and np.any(high_class):
        neighboring_lab = np.median(lab[ring], axis=0).astype(np.float32)
        low_distance = float(
            np.linalg.norm(np.median(lab[low_class], axis=0) - neighboring_lab)
        )
        high_distance = float(
            np.linalg.norm(np.median(lab[high_class], axis=0) - neighboring_lab)
        )
        foreground = high_class if high_distance >= low_distance else low_class
        foreground_confident = max(low_distance, high_distance) >= 4.0
    else:
        foreground = np.zeros_like(inside)
        foreground_confident = False

    block_size = min(7, min(roi_shape) if min(roi_shape) % 2 else min(roi_shape) - 1)
    if block_size >= 3:
        local_lab = cv2.medianBlur(lab, block_size).astype(np.float32)
        lab_contrast = np.linalg.norm(
            lab.astype(np.float32) - local_lab, axis=2
        )
        lab_ring = lab_contrast[ring] if np.any(ring) else lab_contrast[~inside]
        lab_threshold = _robust_threshold(lab_ring, floor=3.0, deviation=1.8)

        local_mean = cv2.medianBlur(gray, block_size)
        local_contrast = cv2.absdiff(gray, local_mean)
        local_ring = local_contrast[ring] if np.any(ring) else local_contrast[~inside]
        local_threshold = _robust_threshold(local_ring, floor=3.0, deviation=1.8)

        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(gray)
        enhanced_mean = cv2.medianBlur(clahe, block_size)
        enhanced_contrast = cv2.absdiff(clahe, enhanced_mean)
        enhanced_ring = enhanced_contrast[ring] if np.any(ring) else enhanced_contrast[~inside]
        enhanced_threshold = _robust_threshold(
            enhanced_ring, floor=4.0, deviation=1.8
        )

        morphology_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (5, 5)
        )
        blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, morphology_kernel)
        tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, morphology_kernel)
        morphology_response = cv2.max(blackhat, tophat)
        morphology_ring = (
            morphology_response[ring]
            if np.any(ring)
            else morphology_response[~inside]
        )
        morphology_threshold = _robust_threshold(
            morphology_ring, floor=3.0, deviation=1.8
        )
    else:
        lab_contrast = np.zeros_like(gray, dtype=np.float32)
        lab_threshold = float("inf")
        local_contrast = np.zeros_like(gray)
        enhanced_contrast = np.zeros_like(gray)
        morphology_response = np.zeros_like(gray)
        local_threshold = float("inf")
        enhanced_threshold = float("inf")
        morphology_threshold = float("inf")

    contrast_evidence = (
        (lab_contrast >= lab_threshold)
        | (local_contrast >= local_threshold)
        | (enhanced_contrast >= enhanced_threshold)
        | (morphology_response >= morphology_threshold)
    )
    if foreground_confident:
        foreground_neighborhood = cv2.dilate(
            foreground.astype(np.uint8),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)),
        ) > 0
        evidence = foreground | (contrast_evidence & foreground_neighborhood)
    else:
        evidence = contrast_evidence & inside
    expanded_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * margin_x + 1, 2 * margin_y + 1)
    )
    allowed = cv2.dilate(polygon_mask, expanded_kernel) > 0
    evidence_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    evidence_area = cv2.dilate(polygon_mask, evidence_kernel) > 0
    candidates = (evidence & allowed & evidence_area).astype(np.uint8) * 255

    close_width = max(3, min(9, int(round(glyph_height * 0.16)) | 1))
    close_height = max(3, min(5, int(round(glyph_height * 0.1)) | 1))
    close_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (close_width, close_height)
    )
    candidates = cv2.morphologyEx(candidates, cv2.MORPH_CLOSE, close_kernel)
    filled = _fill_contours(candidates)

    edge_expansion = max(expansion, 1, int(round(glyph_height * 0.03)))
    if edge_expansion:
        edge_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (2 * edge_expansion + 1, 2 * edge_expansion + 1),
        )
        filled = cv2.dilate(filled, edge_kernel)
    filled = cv2.bitwise_and(filled, allowed.astype(np.uint8) * 255)

    spoke_columns, boundary_rows = _structure_guards(image)
    filled[:, spoke_columns[x0:x1]] = 0
    filled[boundary_rows[y0:y1], :] = 0
    output[y0:y1, x0:x1] = filled
    return output


def _robust_threshold(
    values: np.ndarray, floor: float, deviation: float
) -> float:
    if values.size == 0:
        return floor
    median = float(np.median(values))
    mad = float(np.median(np.abs(values.astype(np.float32) - median)))
    return max(floor, median + deviation * mad)


def _fill_contours(mask: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    filled = np.zeros_like(mask)
    if contours:
        cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
    return filled


def _structure_guards(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gradient_x = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    gradient_y = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    threshold_x = max(24.0, float(np.percentile(gradient_x, 96)))
    threshold_y = max(24.0, float(np.percentile(gradient_y, 96)))
    spoke_columns = np.mean(gradient_x >= threshold_x, axis=0) >= 0.58
    boundary_rows = np.mean(gradient_y >= threshold_y, axis=1) >= 0.92
    return spoke_columns, boundary_rows


