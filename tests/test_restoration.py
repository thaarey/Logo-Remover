import cv2
import numpy as np

from app.restoration.inpaint import restore_image


def _synthetic_text_image():
    clean = np.full((100, 180, 3), 220, dtype=np.uint8)
    with_text = clean.copy()
    cv2.putText(
        with_text,
        "BIKE",
        (38, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.1,
        (15, 15, 15),
        3,
        cv2.LINE_AA,
    )
    text_mask = np.any(with_text != clean, axis=2).astype(np.uint8) * 255
    return clean, with_text, text_mask


def test_telea_improves_synthetic_text_region_without_changing_other_pixels():
    clean, with_text, mask = _synthetic_text_image()

    restored = restore_image(with_text, mask, method="telea")

    assert np.array_equal(restored[mask == 0], with_text[mask == 0])
    before_error = np.mean(np.abs(with_text[mask > 0].astype(np.int16) - clean[mask > 0]))
    after_error = np.mean(np.abs(restored[mask > 0].astype(np.int16) - clean[mask > 0]))
    assert after_error < before_error * 0.5


def test_navier_stokes_and_local_methods_preserve_pixels_outside_mask():
    clean, with_text, mask = _synthetic_text_image()

    for method in ("ns", "local"):
        restored = restore_image(with_text, mask, method=method)
        assert np.array_equal(restored[mask == 0], with_text[mask == 0])
        assert np.mean(np.abs(restored[mask > 0].astype(np.int16) - clean[mask > 0])) < 50
