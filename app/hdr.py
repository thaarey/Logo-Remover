from __future__ import annotations

import os
import uuid
from pathlib import Path

import cv2
import numpy as np

from app.metadata.image_io import load_image, save_image
from app.raw_input import decode_pro_raw, load_rgb16_tiff, save_rgb16_tiff


def enhance_hdr(image_bgr: np.ndarray) -> np.ndarray:
    """Apply local, non-generative HDR-style tone mapping at the input bit depth."""
    if image_bgr.dtype not in {np.dtype(np.uint8), np.dtype(np.uint16)}:
        raise ValueError("image_bgr must use 8-bit or 16-bit channels")
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError("image_bgr must be a BGR color image")

    if image_bgr.dtype == np.uint16:
        return _enhance_hdr_16bit(image_bgr)

    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    lightness, channel_a, channel_b = cv2.split(lab)
    local_lightness = cv2.createCLAHE(
        clipLimit=2.0, tileGridSize=(8, 8)
    ).apply(lightness)
    blended = cv2.addWeighted(lightness, 0.35, local_lightness, 0.65, 0)
    tone_curve = np.clip(
        np.rint(np.power(np.arange(256, dtype=np.float32) / 255.0, 0.9) * 255.0),
        0,
        255,
    ).astype(np.uint8)
    enhanced_lightness = cv2.LUT(blended, tone_curve)
    enhanced_lab = cv2.merge((enhanced_lightness, channel_a, channel_b))
    return cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)


def _enhance_hdr_16bit(image_bgr: np.ndarray) -> np.ndarray:
    normalized = image_bgr.astype(np.float32) / 65535.0
    lab = cv2.cvtColor(normalized, cv2.COLOR_BGR2LAB)
    lightness = np.clip(
        np.rint(lab[:, :, 0] * 65535.0 / 100.0), 0, 65535
    ).astype(np.uint16)
    local_lightness = cv2.createCLAHE(
        clipLimit=2.0, tileGridSize=(8, 8)
    ).apply(lightness)
    blended = (
        lightness.astype(np.float32) * 0.35
        + local_lightness.astype(np.float32) * 0.65
    ) / 65535.0
    lab[:, :, 0] = np.power(np.clip(blended, 0.0, 1.0), 0.9) * 100.0
    enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return np.clip(np.rint(enhanced * 65535.0), 0, 65535).astype(np.uint16)


def save_hdr_version(source_path: str | Path, destination_path: str | Path) -> Path:
    source = Path(source_path).resolve()
    destination = Path(destination_path).resolve()
    if source == destination:
        raise ValueError("HDR output must not overwrite the source image")
    if destination.exists():
        raise FileExistsError(f"HDR output already exists: {destination}")

    if source.suffix.lower() == ".dng":
        decoded = decode_pro_raw(source)
        enhanced_rgb = enhance_hdr(decoded.rgb16[:, :, ::-1].copy())
        save_rgb16_tiff(
            destination,
            enhanced_rgb[:, :, ::-1].copy(),
            decoded.metadata,
            source_path=source,
        )
        return destination

    if source.suffix.lower() in {".tif", ".tiff"}:
        high_bit = load_rgb16_tiff(source, required=False)
        if high_bit is not None:
            rgb16, metadata = high_bit
            enhanced_rgb = enhance_hdr(rgb16[:, :, ::-1].copy())
            save_rgb16_tiff(
                destination,
                enhanced_rgb[:, :, ::-1].copy(),
                metadata,
                source_path=source,
            )
            return destination

    loaded = load_image(source)
    enhanced = enhance_hdr(loaded.bgr)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(
        f".{destination.stem}.{uuid.uuid4().hex}.tmp{destination.suffix}"
    )
    try:
        save_image(temporary, enhanced, loaded.metadata, loaded.alpha)
        os.link(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    return destination
