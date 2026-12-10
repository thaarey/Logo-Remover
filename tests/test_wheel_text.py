import cv2
import numpy as np
import pytest

from app.detection.ocr import DetectedText, PaddleOCRDetector
from app.detection.preprocessing import create_ocr_views
from app.detection.wheel_regions import (
    EllipseRegion,
    find_elliptic_regions,
    unwrap_ellipse,
)
from app.masking.text_mask import build_text_mask
from app.restoration.inpaint import restore_image


def _text_pair(surface: str):
    height, width = 120, 430
    y, x = np.mgrid[:height, :width]
    if surface == "black_rim":
        clean = np.full((height, width, 3), 24, dtype=np.uint8)
        color = (242, 242, 242)
    elif surface == "light_sidewall":
        lightness = np.clip(190 + 0.06 * x + 0.04 * y, 0, 255).astype(np.uint8)
        clean = np.repeat(lightness[:, :, None], 3, axis=2)
        color = (22, 22, 22)
    else:
        texture = (
            24
            + 3 * np.sin(x * 0.31)
            + 2 * np.sin(y * 0.75)
            + 2 * np.sin((x + y) * 0.17)
        )
        lightness = np.clip(texture, 0, 255).astype(np.uint8)
        clean = np.repeat(lightness[:, :, None], 3, axis=2)
        color = (36, 36, 36)

    image = clean.copy()
    glyph_mask = np.zeros((height, width), dtype=np.uint8)
    origin = (40, 78)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(glyph_mask, "DT SWISS", origin, font, 1.1, 255, 2, cv2.LINE_AA)
    cv2.putText(image, "DT SWISS", origin, font, 1.1, color, 2, cv2.LINE_AA)
    ys, xs = np.where(glyph_mask > 20)
    detection = DetectedText(
        polygon=(
            (int(xs.min()) - 4, int(ys.min()) - 4),
            (int(xs.max()) + 4, int(ys.min()) - 4),
            (int(xs.max()) + 4, int(ys.max()) + 4),
            (int(xs.min()) - 4, int(ys.max()) + 4),
        ),
        text="DT SWISS",
        confidence=0.9,
        source_view="ellipse_1:clahe",
    )
    return clean, image, glyph_mask, detection


@pytest.mark.parametrize("surface", ["black_rim", "light_sidewall", "carbon"])
def test_wheel_text_mask_covers_glyphs_on_light_dark_and_tone_on_tone_surfaces(surface):
    _, image, glyph_mask, detection = _text_pair(surface)

    mask = build_text_mask(image, [detection], expansion=1)
    known_glyphs = glyph_mask > 20

    assert np.count_nonzero(mask[known_glyphs]) / np.count_nonzero(known_glyphs) >= 0.9
    assert np.count_nonzero(mask) < 0.12 * mask.size


def test_ocr_enhancement_views_keep_source_geometry_and_do_not_mutate_input():
    _, image, _, _ = _text_pair("carbon")
    original = image.copy()

    views = create_ocr_views(image)

    assert set(views) == {
        "original",
        "clahe",
        "local_contrast",
        "adaptive_gamma",
        "blackhat_tophat",
    }
    assert all(view.shape == image.shape and view.dtype == np.uint8 for view in views.values())
    assert np.array_equal(image, original)
    assert any(not np.array_equal(views["original"], view) for view in views.values())


class BrightRegionOCR:
    def ocr(self, image, cls=True):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        ys, xs = np.where(gray > 180)
        if not len(xs):
            return [[]]
        points = [
            [int(xs.min()), int(ys.min())],
            [int(xs.max()), int(ys.min())],
            [int(xs.max()), int(ys.max())],
            [int(xs.min()), int(ys.max())],
        ]
        return [[[points, ("CURVED", 0.92)]]]


def test_curved_inscription_unwraps_and_maps_back_to_ellipse():
    source = np.full((360, 360, 3), 35, dtype=np.uint8)
    ellipse = EllipseRegion(
        center=(180.0, 180.0),
        axes=(260.0, 230.0),
        angle_degrees=12.0,
        edge_support=0.9,
    )
    template = unwrap_ellipse(source, ellipse)
    flat = np.full_like(template.image, 35)
    cv2.putText(
        flat,
        "ELITEWHEELS",
        (template.wrap_offset + 90, template.height // 2 + 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (245, 245, 245),
        2,
        cv2.LINE_AA,
    )

    height, width = source.shape[:2]
    y_grid, x_grid = np.mgrid[:height, :width].astype(np.float32)
    angle = np.deg2rad(ellipse.angle_degrees)
    dx, dy = x_grid - ellipse.center[0], y_grid - ellipse.center[1]
    local_x = dx * np.cos(angle) + dy * np.sin(angle)
    local_y = -dx * np.sin(angle) + dy * np.cos(angle)
    radius = np.sqrt(
        (local_x / (ellipse.axes[0] / 2)) ** 2
        + (local_y / (ellipse.axes[1] / 2)) ** 2
    )
    theta = np.mod(
        np.arctan2(
            local_y / (ellipse.axes[1] / 2),
            local_x / (ellipse.axes[0] / 2),
        ),
        2 * np.pi,
    )
    map_x = (
        theta / (2 * np.pi) * template.circumference + template.wrap_offset
    ).astype(np.float32)
    map_y = (
        (radius - template.inner_fraction)
        / (template.outer_fraction - template.inner_fraction)
        * (template.height - 1)
    ).astype(np.float32)
    curved = cv2.remap(
        flat, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
        borderValue=(35, 35, 35),
    )

    unwrapped = unwrap_ellipse(curved, ellipse)
    detector = PaddleOCRDetector(engine=BrightRegionOCR())
    detections = detector._detect_tiled(unwrapped.image, source_view="test")
    assert detections
    mapped = unwrapped.map_polygon(detections[0].polygon)
    assert len(mapped) >= 8
    assert max(point[0] for point in mapped) - min(point[0] for point in mapped) > 40
    assert max(point[1] for point in mapped) - min(point[1] for point in mapped) > 10


class DarkRegionOCR:
    def ocr(self, image, cls=True):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        ys, xs = np.where(gray < 80)
        if not len(xs):
            return [[]]
        points = [
            [int(xs.min()), int(ys.min())],
            [int(xs.max()), int(ys.min())],
            [int(xs.max()), int(ys.max())],
            [int(xs.min()), int(ys.max())],
        ]
        return [[[points, ("ROTATED", 0.91)]]]


def test_multi_angle_tile_scan_maps_rotated_text_back_to_source():
    image = np.full((140, 180, 3), 240, dtype=np.uint8)
    text = np.zeros((32, 110), dtype=np.uint8)
    cv2.putText(
        text,
        "ROTATE",
        (2, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        255,
        2,
        cv2.LINE_AA,
    )
    matrix = cv2.getRotationMatrix2D((55, 16), 37, 1.0)
    rotated = cv2.warpAffine(text, matrix, (110, 32))
    ys, xs = np.where(rotated > 0)
    image[50 : 50 + rotated.shape[0], 35 : 35 + rotated.shape[1]][
        rotated > 0
    ] = 20
    detector = PaddleOCRDetector(engine=DarkRegionOCR())

    detections = detector._detect_tiled(image, source_view="test", angles=(37,))

    assert len(detections) == 1
    points = np.asarray(detections[0].polygon)
    assert 45 < np.mean(points[:, 0]) < 135
    assert 25 < np.mean(points[:, 1]) < 115
    assert np.ptp(points[:, 0]) > 40 and np.ptp(points[:, 1]) > 40
    assert detections[0].angle_degrees == 37


def test_restoration_keeps_rim_texture_and_lighting_outside_glyph_mask_exact():
    clean, image, glyph_mask, detection = _text_pair("carbon")
    mask = build_text_mask(image, [detection], expansion=1)

    restored = restore_image(image, mask, method="telea")

    assert np.array_equal(restored[mask == 0], image[mask == 0])
    before_error = np.mean(
        np.abs(image[mask > 0].astype(np.int16) - clean[mask > 0].astype(np.int16))
    )
    after_error = np.mean(
        np.abs(
            restored[mask > 0].astype(np.int16) - clean[mask > 0].astype(np.int16)
        )
    )
    assert after_error < before_error
    assert np.count_nonzero(mask & (glyph_mask == 0)) < 0.5 * np.count_nonzero(mask)


def test_ellipse_proposals_are_edge_supported_and_input_size_independent():
    image = np.full((600, 800, 3), 24, dtype=np.uint8)
    cv2.ellipse(image, (420, 330), (170, 140), 15, 0, 360, (180, 180, 180), 3)

    regions = find_elliptic_regions(image)

    assert regions
    largest = max(regions, key=lambda item: item.axes[0] * item.axes[1])
    assert np.linalg.norm(np.asarray(largest.center) - (420, 330)) < 12
    assert largest.edge_support > 0.6
