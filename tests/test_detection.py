import cv2
import numpy as np

from app.detection.ocr import DetectedText, PaddleOCRDetector, _deduplicate


class DarkRegionOCR:
    def ocr(self, image, cls=True):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        ys, xs = np.where(gray < 80)
        if not len(xs):
            return [[]]
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        points = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
        return [[[points, ("BIKE", 0.91)]]]


def test_tiled_detection_maps_and_deduplicates_overlapping_regions():
    image = np.full((80, 180, 3), 255, dtype=np.uint8)
    cv2.rectangle(image, (88, 20), (98, 35), (0, 0, 0), thickness=-1)
    detector = PaddleOCRDetector(
        tile_size=100,
        overlap=20,
        engine=DarkRegionOCR(),
        enable_wheel_scan=True,
    )

    detections = detector.detect(image)

    assert len(detections) == 1
    assert detections[0].text == "BIKE"
    assert detections[0].confidence == 0.91
    assert min(point[0] for point in detections[0].polygon) == 88
    assert max(point[0] for point in detections[0].polygon) == 98


def test_detector_rejects_invalid_tile_configuration():
    try:
        PaddleOCRDetector(tile_size=20)
    except ValueError as error:
        assert "tile_size" in str(error)
    else:
        raise AssertionError("invalid tile size should fail")


def test_deduplication_keeps_partially_overlapping_text_regions():
    first = DetectedText(
        polygon=((0, 0), (100, 0), (100, 20), (0, 20)),
        text="DT",
        confidence=0.9,
    )
    second = DetectedText(
        polygon=((40, 0), (140, 0), (140, 20), (40, 20)),
        text="SWISS",
        confidence=0.8,
    )

    detections = _deduplicate([first, second])

    assert detections == [first, second]


def test_curved_pass_does_not_replace_existing_tiled_detection(monkeypatch):
    image = np.full((80, 180, 3), 255, dtype=np.uint8)
    cv2.rectangle(image, (88, 20), (98, 35), (0, 0, 0), thickness=-1)
    detector = PaddleOCRDetector(
        tile_size=100,
        overlap=20,
        engine=DarkRegionOCR(),
    )
    curved = DetectedText(
        polygon=((87, 19), (100, 19), (100, 36), (87, 36)),
        text="FALSE",
        confidence=0.99,
        source_view="ellipse_1:clahe",
    )
    monkeypatch.setattr(detector, "detect_curved_text", lambda _: [curved])

    detections = detector.detect(image)

    assert len(detections) == 1
    assert detections[0].text == "BIKE"
    assert detections[0].source_view == "original"


def test_deep_scan_is_enabled_by_default(monkeypatch):
    image = np.full((80, 180, 3), 255, dtype=np.uint8)
    detector = PaddleOCRDetector(engine=DarkRegionOCR())
    calls = []

    def record_scan(*_args, **_kwargs):
        calls.append(True)
        return []

    monkeypatch.setattr(
        detector,
        "detect_curved_text",
        record_scan,
    )

    detections = detector.detect(image)

    assert detector.enable_wheel_scan is True
    assert detections == []
    assert calls == [True]


def test_deep_scan_can_be_disabled(monkeypatch):
    image = np.full((80, 180, 3), 255, dtype=np.uint8)
    detector = PaddleOCRDetector(engine=DarkRegionOCR(), enable_wheel_scan=False)

    def unexpected_scan(*_args, **_kwargs):
        raise AssertionError("disabled Deep Scan must not run")

    monkeypatch.setattr(detector, "detect_curved_text", unexpected_scan)

    assert detector.detect(image) == []


class GrayRegionOCR:
    def ocr(self, image, cls=True):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        ys, xs = np.where(gray < 80)
        if not len(xs):
            return [[]]
        points = [
            [int(xs.min()), int(ys.min())],
            [int(xs.max()), int(ys.min())],
            [int(xs.max()), int(ys.max())],
            [int(xs.min()), int(ys.max())],
        ]
        return [[[points, ("GRAY", 0.9)]]]


def test_grayscale_input_remains_supported_by_tiled_detector():
    image = np.full((80, 180), 255, dtype=np.uint8)
    cv2.rectangle(image, (88, 20), (98, 35), 0, thickness=-1)
    detector = PaddleOCRDetector(
        tile_size=100,
        overlap=20,
        engine=GrayRegionOCR(),
    )

    detections = detector.detect(image)

    assert any(item.text == "GRAY" and item.source_view == "original" for item in detections)
