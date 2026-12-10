from __future__ import annotations

import cv2
import numpy as np

from app.masking.wheel_mask import WheelMaskBundle, WheelMaskRegion
from app.restoration.inpaint import RESTORATION_METHODS, restore_image


WHEEL_RESTORATION_METHODS = (*RESTORATION_METHODS, "texture_clone")


def restore_wheel_image(
    image: np.ndarray,
    masks: WheelMaskBundle,
    method: str = "texture_clone",
) -> np.ndarray:
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be a BGR color image")
    if masks.mask.shape != image.shape[:2]:
        raise ValueError("wheel mask dimensions must match the image")
    if method not in WHEEL_RESTORATION_METHODS:
        raise ValueError(f"method must be one of {WHEEL_RESTORATION_METHODS}")

    result = image.copy()
    for region in masks.regions:
        if not np.any(region.unwrapped_mask):
            continue
        if method == "texture_clone":
            restored_strip = _texture_clone(region)
        else:
            restored_strip = restore_image(
                region.unwrapped.image,
                region.unwrapped_mask,
                method=method,
            )
        x0, y0, x1, y1 = region.projection.bounds
        restored_source = cv2.remap(
            restored_strip,
            region.projection.map_x,
            region.projection.map_y,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        local_mask = region.source_mask[y0:y1, x0:x1] > 0
        result_region = result[y0:y1, x0:x1]
        result_region[local_mask] = restored_source[local_mask]

    return result


def _texture_clone(region: WheelMaskRegion) -> np.ndarray:
    source = region.unwrapped.image
    mask = region.unwrapped_mask
    ys, xs = np.where(mask > 0)
    if not len(xs):
        return source.copy()

    maximum_gap = max(16, int(round((ys.max() - ys.min() + 1) * 1.5)))
    x_groups = _group_mask_columns(xs, maximum_gap)
    restored = source.copy()
    for group in x_groups:
        group_mask = np.isin(xs, group)
        group_xs = xs[group_mask]
        group_ys = ys[group_mask]
        _texture_clone_patch(
            region,
            restored,
            (
                int(group_xs.min()),
                int(group_ys.min()),
                int(group_xs.max()) + 1,
                int(group_ys.max()) + 1,
            ),
        )
    return restored


def _group_mask_columns(xs: np.ndarray, maximum_gap: int) -> list[np.ndarray]:
    columns = np.unique(xs)
    if not len(columns):
        return []
    split_indices = np.flatnonzero(np.diff(columns) > maximum_gap) + 1
    return list(np.split(columns, split_indices))


def _texture_clone_patch(
    region: WheelMaskRegion,
    restored: np.ndarray,
    bounds: tuple[int, int, int, int],
) -> None:
    source = region.unwrapped.image
    mask = region.unwrapped_mask
    x0, y0, x1, y1 = bounds
    glyph_height = max(1, y1 - y0)
    padding = max(4, int(round(glyph_height * 0.25)))
    x0 = max(0, x0 - padding)
    y0 = max(0, y0 - padding)
    x1 = min(source.shape[1], x1 + padding)
    y1 = min(source.shape[0], y1 + padding)
    local_mask = mask[y0:y1, x0:x1]
    target = source[y0:y1, x0:x1]
    if not np.any(local_mask):
        return

    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    ring = cv2.subtract(cv2.dilate(local_mask, close_kernel), local_mask) > 0
    if not np.any(ring):
        ring = local_mask == 0
    sigma = max(1.0, min(3.0, glyph_height * 0.08))
    target_low = cv2.GaussianBlur(
        target, (0, 0), sigmaX=sigma, sigmaY=sigma
    ).astype(np.float32)

    donor = _select_donor(
        region,
        (x0, y0, x1, y1),
        local_mask,
        ring,
        target_low,
        sigma,
    )
    donor_low = cv2.GaussianBlur(
        donor, (0, 0), sigmaX=sigma, sigmaY=sigma
    ).astype(np.float32)
    donor_detail = donor.astype(np.float32) - donor_low
    restored_base = cv2.inpaint(
        np.clip(np.rint(target_low), 0, 255).astype(np.uint8),
        local_mask,
        max(1, int(round(sigma))),
        cv2.INPAINT_TELEA,
    ).astype(np.float32)
    cloned = np.clip(np.rint(restored_base + donor_detail), 0, 255).astype(np.uint8)

    selected = local_mask > 0
    restored_patch = restored[y0:y1, x0:x1]
    restored_patch[selected] = cloned[selected]


def _select_donor(
    region: WheelMaskRegion,
    bounds: tuple[int, int, int, int],
    target_mask: np.ndarray,
    ring: np.ndarray,
    target_low: np.ndarray,
    sigma: float,
) -> np.ndarray:
    source = region.unwrapped.image
    full_mask = region.unwrapped_mask
    x0, y0, x1, y1 = bounds
    circumference = region.unwrapped.circumference
    wrap_offset = region.unwrapped.wrap_offset
    patch_width = x1 - x0
    minimum_offset = max(patch_width + 8, int(circumference * 0.04))
    maximum_offset = max(minimum_offset, circumference // 2 - 2)
    step = max(8, int(circumference * 0.025))
    offsets = [
        sign * distance
        for distance in range(minimum_offset, maximum_offset + 1, step)
        for sign in (-1, 1)
    ]

    best: tuple[float, np.ndarray] | None = None
    target_context = target_low[ring]
    for offset in offsets:
        source_x = (
            (np.arange(x0, x1, dtype=np.int32) - wrap_offset + offset)
            % circumference
            + wrap_offset
        )
        donor_mask = full_mask[y0:y1, source_x] > 0
        if np.count_nonzero(donor_mask & (target_mask > 0)) > max(
            1, int(0.01 * np.count_nonzero(target_mask))
        ):
            continue
        donor = source[y0:y1, source_x]
        donor_low = cv2.GaussianBlur(
            donor, (0, 0), sigmaX=sigma, sigmaY=sigma
        ).astype(np.float32)
        if np.any(ring):
            color_distance = float(
                np.mean(
                    np.linalg.norm(
                        target_context - donor_low[ring],
                        axis=1,
                    )
                )
            )
        else:
            color_distance = float(
                np.mean(np.linalg.norm(target_low - donor_low, axis=2))
            )
        gradient_distance = _texture_difference(
            target_low, donor_low, target_mask == 0
        )
        score = color_distance + 0.35 * gradient_distance
        if best is None or score < best[0]:
            best = (score, donor)

    if best is None:
        raise ValueError(
            "could not find an unmasked neighboring wheel section for texture cloning"
        )
    return best[1]


def _texture_difference(
    target: np.ndarray, donor: np.ndarray, context: np.ndarray
) -> float:
    if not np.any(context):
        return 0.0
    target_gray = cv2.cvtColor(
        np.clip(target, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY
    )
    donor_gray = cv2.cvtColor(
        np.clip(donor, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY
    )
    target_x = cv2.Sobel(target_gray, cv2.CV_32F, 1, 0, ksize=3)
    target_y = cv2.Sobel(target_gray, cv2.CV_32F, 0, 1, ksize=3)
    donor_x = cv2.Sobel(donor_gray, cv2.CV_32F, 1, 0, ksize=3)
    donor_y = cv2.Sobel(donor_gray, cv2.CV_32F, 0, 1, ksize=3)
    target_energy = np.sqrt(target_x**2 + target_y**2)[context]
    donor_energy = np.sqrt(donor_x**2 + donor_y**2)[context]
    return abs(float(np.mean(target_energy)) - float(np.mean(donor_energy)))

