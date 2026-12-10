from __future__ import annotations

import cv2
import numpy as np


RESTORATION_METHODS = ("telea", "ns", "local")


def restore_image(
    image: np.ndarray,
    mask: np.ndarray,
    method: str = "telea",
    radius: int = 3,
) -> np.ndarray:
    """Restore masked pixels and copy all unmasked pixels from the input exactly."""
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be a BGR color image")
    if mask.shape != image.shape[:2]:
        raise ValueError("mask dimensions must match the image")
    if method not in RESTORATION_METHODS:
        raise ValueError(f"method must be one of {RESTORATION_METHODS}")
    if radius < 1:
        raise ValueError("radius must be at least 1")

    binary_mask = np.where(mask > 0, 255, 0).astype(np.uint8)
    if not np.any(binary_mask):
        return image.copy()
    if method == "local":
        restored = _local_gradient_interpolation(image, binary_mask)
    else:
        flag = cv2.INPAINT_TELEA if method == "telea" else cv2.INPAINT_NS
        restored = cv2.inpaint(image, binary_mask, radius, flag)

    result = image.copy()
    selected = binary_mask > 0
    result[selected] = restored[selected]
    return result


def _local_gradient_interpolation(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    result = image.copy()
    selected = mask > 0
    height, width = selected.shape

    for y in range(height):
        _interpolate_runs(image[y], result[y], selected[y])
    for x in range(width):
        _interpolate_runs(image[:, x], result[:, x], selected[:, x])

    return result


def _interpolate_runs(
    source: np.ndarray, destination: np.ndarray, mask_line: np.ndarray
) -> None:
    positions = np.flatnonzero(mask_line)
    if positions.size == 0:
        return
    breaks = np.flatnonzero(np.diff(positions) > 1) + 1
    for run in np.split(positions, breaks):
        start = int(run[0])
        end = int(run[-1])
        left = start - 1 if start > 0 else None
        right = end + 1 if end + 1 < len(mask_line) else None
        if left is not None and right is not None:
            steps = (run - left) / (right - left)
            values = (
                source[left].astype(np.float32)[None, :]
                * (1.0 - steps[:, None])
                + source[right].astype(np.float32)[None, :] * steps[:, None]
            )
            destination[run] = np.clip(np.rint(values), 0, 255).astype(np.uint8)
        elif left is not None:
            destination[run] = source[left]
        elif right is not None:
            destination[run] = source[right]
