from __future__ import annotations

import cv2
import numpy as np


def create_ocr_views(image: np.ndarray) -> dict[str, np.ndarray]:
    """Create local-contrast views for OCR without altering the source image."""
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be a BGR color image")

    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lightness, a_channel, b_channel = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    clahe_view = _replace_lightness(lab, clahe.apply(lightness))

    local_mean = cv2.GaussianBlur(
        lightness.astype(np.float32), (0, 0), sigmaX=max(3.0, min(image.shape[:2]) / 24)
    )
    local_lightness = np.clip(
        lightness.astype(np.float32) - local_mean + float(np.mean(local_mean)),
        0,
        255,
    ).astype(np.uint8)
    local_view = _replace_lightness(lab, local_lightness)

    mean_luminance = float(np.mean(lightness)) / 255.0
    gamma = (
        1.8
        if mean_luminance >= 0.999
        else float(
            np.clip(
                np.log(0.5) / np.log(max(mean_luminance, 1e-3)),
                0.55,
                1.8,
            )
        )
    )
    lookup = np.clip(
        np.rint(((np.arange(256, dtype=np.float32) / 255.0) ** gamma) * 255),
        0,
        255,
    ).astype(np.uint8)
    gamma_view = _replace_lightness(lab, cv2.LUT(lightness, lookup))

    kernel_size = max(7, int(round(min(image.shape[:2]) * 0.06)) | 1)
    kernel_size = min(kernel_size, 31)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
    )
    blackhat = cv2.morphologyEx(lightness, cv2.MORPH_BLACKHAT, kernel)
    tophat = cv2.morphologyEx(lightness, cv2.MORPH_TOPHAT, kernel)
    response = cv2.max(blackhat, tophat)
    morphology_view = cv2.normalize(
        response, None, 0, 255, cv2.NORM_MINMAX
    )
    morphology_view = cv2.cvtColor(255 - morphology_view, cv2.COLOR_GRAY2BGR)

    return {
        "original": image,
        "clahe": clahe_view,
        "local_contrast": local_view,
        "adaptive_gamma": gamma_view,
        "blackhat_tophat": morphology_view,
    }


def _replace_lightness(lab: np.ndarray, lightness: np.ndarray) -> np.ndarray:
    enhanced = cv2.merge((lightness, lab[:, :, 1], lab[:, :, 2]))
    return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
