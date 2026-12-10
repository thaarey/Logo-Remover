import cv2
import numpy as np

from app.detection.ocr import DetectedText
from app.masking.text_mask import build_text_mask


def test_mask_follows_text_pixels_instead_of_filling_ocr_rectangle():
    image = np.full((100, 160, 3), 225, dtype=np.uint8)
    cv2.putText(
        image,
        "BIKE",
        (35, 63),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (25, 25, 25),
        2,
        cv2.LINE_AA,
    )
    detection = DetectedText(
        polygon=((30, 35), (120, 35), (120, 70), (30, 70)),
        text="BIKE",
        confidence=0.95,
    )

    mask = build_text_mask(image, [detection], expansion=1)
    text_pixels = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) < 100

    assert mask.shape == image.shape[:2]
    assert np.count_nonzero(mask[text_pixels]) / np.count_nonzero(text_pixels) >= 0.95
    assert np.count_nonzero(mask) < 0.65 * 90 * 35
