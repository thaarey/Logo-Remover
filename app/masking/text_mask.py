from __future__ import annotations

import cv2
import numpy as np

from app.detection.ocr import DetectedText


def build_text_mask(
    image: np.ndarray,
    detections: list[DetectedText],
    expansion: int = 1,
    min_contrast: float = 8.0,
) -> np.ndarray:
    """Build a binary mask from text contrast inside each OCR polygon."""
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be a BGR color image")
    if expansion < 0:
        raise ValueError("expansion must be non-negative")
    if min_contrast < 0:
        raise ValueError("min_contrast must be non-negative")

    height, width = image.shape[:2]
    output = np.zeros((height, width), dtype=np.uint8)
    lab_image = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    for detection in detections:
        polygon = np.asarray(detection.polygon, dtype=np.int32)
        if polygon.ndim != 2 or polygon.shape[0] < 3:
            continue
        x0 = max(0, int(polygon[:, 0].min()) - 8 - expansion)
        y0 = max(0, int(polygon[:, 1].min()) - 8 - expansion)
        x1 = min(width, int(polygon[:, 0].max()) + 9 + expansion)
        y1 = min(height, int(polygon[:, 1].max()) + 9 + expansion)
        if x0 >= x1 or y0 >= y1:
            continue

        local_polygon = polygon - np.array([x0, y0], dtype=np.int32)
        roi_shape = (y1 - y0, x1 - x0)
        polygon_mask = np.zeros(roi_shape, dtype=np.uint8)
        cv2.fillPoly(polygon_mask, [local_polygon], 255)
        lab_roi = lab_image[y0:y1, x0:x1]
        gray_roi = gray_image[y0:y1, x0:x1]

        ring_size = max(3, min(9, expansion * 2 + 5))
        ring_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (ring_size, ring_size)
        )
        expanded_polygon = cv2.dilate(polygon_mask, ring_kernel)
        ring = (expanded_polygon > 0) & (polygon_mask == 0)
        inside = polygon_mask > 0
        if not np.any(inside):
            continue

        wheel_detection = detection.source_view.startswith("ellipse_")
        contrast_mask = np.zeros(roi_shape, dtype=bool)
        if np.any(ring):
            lab_pixels = lab_roi.astype(np.float32)
            background = np.median(lab_pixels[ring], axis=0)
            ring_delta = np.linalg.norm(lab_pixels[ring] - background, axis=1)
            median = float(np.median(ring_delta))
            mad = float(np.median(np.abs(ring_delta - median)))
            if wheel_detection:
                threshold = max(5.0, median + 2.5 * mad)
                contrast_mask = (
                    np.linalg.norm(lab_pixels - background, axis=2) >= threshold
                )
            else:
                threshold = max(min_contrast, median + 3.0 * mad)
                contrast_mask = (
                    np.linalg.norm(lab_pixels - background, axis=2) > threshold
                )

        if wheel_detection:
            block_size = min(
                5,
                min(roi_shape) if min(roi_shape) % 2 else min(roi_shape) - 1,
            )
        else:
            block_size = min(
                7,
                min(roi_shape) if min(roi_shape) % 2 else min(roi_shape) - 1,
            )

        if wheel_detection and block_size >= 3:
            local_mean = cv2.medianBlur(gray_roi, block_size)
            local_contrast = cv2.absdiff(gray_roi, local_mean)
            enhanced_gray = cv2.createCLAHE(
                clipLimit=1.8, tileGridSize=(4, 4)
            ).apply(gray_roi)
            enhanced_mean = cv2.medianBlur(enhanced_gray, block_size)
            enhanced_contrast = cv2.absdiff(enhanced_gray, enhanced_mean)

            if np.any(ring):
                ring_contrast = local_contrast[ring].astype(np.float32)
                ring_median = float(np.median(ring_contrast))
                ring_mad = float(
                    np.median(np.abs(ring_contrast - ring_median))
                )
                local_threshold = max(5.0, ring_median + 2.5 * ring_mad)
                enhanced_ring = enhanced_contrast[ring].astype(np.float32)
                enhanced_median = float(np.median(enhanced_ring))
                enhanced_mad = float(
                    np.median(np.abs(enhanced_ring - enhanced_median))
                )
                enhanced_threshold = max(
                    7.0, enhanced_median + 2.0 * enhanced_mad
                )
            else:
                local_threshold = 7.0
                enhanced_threshold = 9.0

            kernel_size = min(9, max(5, block_size | 1))
            morphology_kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
            )
            blackhat = cv2.morphologyEx(
                gray_roi, cv2.MORPH_BLACKHAT, morphology_kernel
            )
            tophat = cv2.morphologyEx(
                gray_roi, cv2.MORPH_TOPHAT, morphology_kernel
            )
            morphology_response = cv2.max(blackhat, tophat)
            if np.any(ring):
                ring_response = morphology_response[ring].astype(np.float32)
                response_median = float(np.median(ring_response))
                response_mad = float(
                    np.median(np.abs(ring_response - response_median))
                )
                morphology_threshold = max(
                    4.0, response_median + 2.5 * response_mad
                )
            else:
                morphology_threshold = 6.0

            candidates = (
                contrast_mask
                | (local_contrast >= local_threshold)
                | (enhanced_contrast >= enhanced_threshold)
                | (
                    (morphology_response >= morphology_threshold)
                    & (
                        (local_contrast >= local_threshold * 0.65)
                        | (enhanced_contrast >= enhanced_threshold * 0.65)
                    )
                )
            )
        elif block_size >= 3:
            local_mean = cv2.GaussianBlur(gray_roi, (block_size, block_size), 0)
            local_contrast = np.abs(
                gray_roi.astype(np.int16) - local_mean.astype(np.int16)
            )
            candidates = contrast_mask | (local_contrast >= 16)
        else:
            candidates = contrast_mask

        local_mask = (candidates & inside).astype(np.uint8) * 255
        local_mask = cv2.morphologyEx(
            local_mask,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)),
        )
        if expansion:
            margin_kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (2 * expansion + 1, 2 * expansion + 1)
            )
            local_mask = cv2.dilate(local_mask, margin_kernel)
            allowed = cv2.dilate(
                polygon_mask,
                cv2.getStructuringElement(
                    cv2.MORPH_ELLIPSE, (2 * expansion + 1, 2 * expansion + 1)
                ),
            )
            local_mask = cv2.bitwise_and(local_mask, allowed)

        output[y0:y1, x0:x1] = cv2.bitwise_or(
            output[y0:y1, x0:x1], local_mask
        )

    return output
