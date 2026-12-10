import cv2
import numpy as np

from app.detection.ocr import DetectedText
from app.detection.wheel_regions import EllipseRegion, unwrap_ellipse
from app.masking.wheel_mask import (
    _build_inscription_mask,
    build_wheel_restoration_masks,
)
from app.restoration.wheel import (
    _group_mask_columns,
    restore_wheel_image,
)


def _wheel_text_pair():
    size = 260
    center = (130, 130)
    ellipse = EllipseRegion(
        center=(float(center[0]), float(center[1])),
        axes=(220.0, 220.0),
        angle_degrees=0.0,
        edge_support=0.95,
    )
    clean = np.full((size, size, 3), 24, dtype=np.uint8)
    cv2.circle(clean, center, 96, (38, 38, 38), 2)
    cv2.circle(clean, center, 105, (44, 44, 44), 2)
    cv2.line(clean, center, (130, 25), (170, 170, 170), 2)

    marked = clean.copy()
    glyph_strip = np.zeros((16, 68), dtype=np.uint8)
    cv2.putText(
        glyph_strip,
        "G540db",
        (1, 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.35,
        255,
        1,
        cv2.LINE_AA,
    )
    glyph_mask = np.zeros((size, size), dtype=np.uint8)
    rotated_glyph = cv2.rotate(glyph_strip, cv2.ROTATE_90_CLOCKWISE)
    glyph_mask[100:168, 197:213] = rotated_glyph
    glyph_region = marked[100:168, 197:213]
    glyph_region[rotated_glyph > 0] = (225, 225, 225)
    ys, xs = np.where(glyph_mask > 10)
    detection = DetectedText(
        polygon=(
            (int(xs.min()) - 2, int(ys.min()) - 2),
            (int(xs.max()) + 3, int(ys.min()) - 2),
            (int(xs.max()) + 3, int(ys.max()) + 2),
            (int(xs.min()) - 2, int(ys.max()) + 2),
        ),
        text="G540db",
        confidence=0.94,
        source_view="ellipse_1:clahe",
    )
    return clean, marked, glyph_mask, detection, ellipse


def test_wheel_mask_fills_complete_glyphs_and_stays_inside_surface_band():
    clean, marked, glyph_mask, detection, ellipse = _wheel_text_pair()

    masks = build_wheel_restoration_masks(
        marked, [detection], [ellipse], expansion=2
    )
    known_glyphs = glyph_mask > 10

    assert np.count_nonzero(masks.mask[known_glyphs]) / np.count_nonzero(known_glyphs) >= 0.98
    assert masks.mask.shape == marked.shape[:2]
    assert np.count_nonzero(masks.mask) < 0.05 * masks.mask.size
    assert np.count_nonzero(masks.mask[clean[:, :, 0] == 170]) == 0


def test_inscription_mask_includes_adjacent_high_contrast_decoration():
    image = np.full((110, 190, 3), 34, dtype=np.uint8)
    cv2.putText(
        image,
        "G540db",
        (22, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (230, 230, 230),
        2,
        cv2.LINE_AA,
    )
    decoration = np.zeros(image.shape[:2], dtype=np.uint8)
    cv2.line(image, (22, 76), (158, 76), (0, 170, 230), 2)
    cv2.line(decoration, (22, 76), (158, 76), 255, 2)

    mask = _build_inscription_mask(
        image,
        ((18, 35), (162, 35), (162, 80), (18, 80)),
        expansion=2,
    )

    assert np.count_nonzero(mask[decoration > 0]) / np.count_nonzero(decoration) >= 0.8


def test_seam_crossing_mask_has_local_texture_clone_patches():
    _, marked, _, detection, ellipse = _wheel_text_pair()
    masks = build_wheel_restoration_masks(marked, [detection], [ellipse], expansion=2)
    region = masks.regions[0]
    ys, xs = np.where(region.unwrapped_mask > 0)
    groups = _group_mask_columns(xs, max(16, int(round((ys.max() - ys.min() + 1) * 1.5))))

    restored = restore_wheel_image(marked, masks, method="texture_clone")

    assert len(groups) == 2
    assert all(len(group) < region.unwrapped.circumference // 4 for group in groups)
    assert np.array_equal(restored[masks.mask == 0], marked[masks.mask == 0])


def test_wheel_restoration_preserves_all_pixels_outside_its_final_mask():
    clean, marked, _, detection, ellipse = _wheel_text_pair()
    masks = build_wheel_restoration_masks(
        marked, [detection], [ellipse], expansion=2
    )

    restored = restore_wheel_image(marked, masks, method="texture_clone")

    assert np.array_equal(restored[masks.mask == 0], marked[masks.mask == 0])
    before_error = np.mean(
        np.abs(
            marked[masks.mask > 0].astype(np.int16)
            - clean[masks.mask > 0].astype(np.int16)
        )
    )
    after_error = np.mean(
        np.abs(
            restored[masks.mask > 0].astype(np.int16)
            - clean[masks.mask > 0].astype(np.int16)
        )
    )
    assert after_error < before_error * 0.5


def test_unwrapped_source_mapping_round_trips_wheel_points():
    _, marked, _, _, ellipse = _wheel_text_pair()
    unwrapped = unwrap_ellipse(marked, ellipse)
    source_point = (200.0, 130.0)

    mapped = unwrapped.to_unwrapped(*source_point)
    restored = unwrapped.to_source(*mapped)

    assert np.linalg.norm(np.asarray(restored) - source_point) < 1.0
