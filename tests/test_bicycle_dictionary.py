import json

import numpy as np

from app.detection.bicycle_dictionary import BicycleDictionary
from app.detection.ocr import DetectedText, PaddleOCRDetector
from app.masking.text_mask import build_text_mask


def _dictionary_file(tmp_path):
    path = tmp_path / "bicycle_brands.json"
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "brands": [
                    "PINARELLO",
                    "ELITEWHEELS",
                    "ELITE WHEELS",
                    "DT SWISS",
                    "CANNONDALE",
                ],
                "models": ["X1", "105", "G540db", "TOPSTONE"],
            }
        ),
        encoding="utf-8",
    )
    return path


def test_dictionary_matches_exact_case_and_spacing(tmp_path):
    dictionary = BicycleDictionary.load(_dictionary_file(tmp_path))

    exact = dictionary.match("pinarello")
    spaced = dictionary.match("elite wheels")
    punctuated = dictionary.match("DT-SWISS")

    assert exact is not None
    assert (exact.name, exact.kind, exact.match_type, exact.score) == (
        "PINARELLO",
        "brand",
        "exact",
        100.0,
    )
    assert spaced is not None and spaced.name == "ELITEWHEELS"
    assert punctuated is not None and punctuated.name == "DT SWISS"


def test_dictionary_matches_partial_missing_and_incorrect_characters(tmp_path):
    dictionary = BicycleDictionary.load(_dictionary_file(tmp_path))

    partial = dictionary.match("ELITE")
    missing = dictionary.match("PiNARELL")
    incorrect = dictionary.match("CANNONDA1E")

    assert partial is not None and partial.name == "ELITEWHEELS"
    assert partial.match_type == "partial"
    assert dictionary.match("ELLO") is None
    assert missing is not None and missing.name == "PINARELLO"
    assert missing.match_type == "fuzzy"
    assert incorrect is not None and incorrect.name == "CANNONDALE"
    assert incorrect.match_type == "fuzzy"


def test_dictionary_matches_fragmented_words_and_enforces_short_name_rules(tmp_path):
    dictionary = BicycleDictionary.load(_dictionary_file(tmp_path))

    fragmented = dictionary.match_fragments(["ELITE", "WHEELS"])

    assert fragmented is not None and fragmented.name == "ELITEWHEELS"
    assert fragmented.match_type == "exact"
    assert dictionary.match("X1") is not None
    assert dictionary.match("Xl") is None
    assert dictionary.match("105") is not None
    assert dictionary.match("10S") is None
    assert dictionary.match("GR") is None


def test_nearby_ocr_fragments_are_combined_as_dictionary_candidates(tmp_path):
    dictionary = BicycleDictionary.load(_dictionary_file(tmp_path))
    detections = [
        DetectedText(((10, 20), (50, 20), (50, 40), (10, 40)), "ELITE", 0.8),
        DetectedText(((55, 20), (100, 20), (100, 40), (55, 40)), "WHEELS", 0.7),
    ]

    candidates = dictionary.find_candidates(detections)

    assert any(
        candidate.match.name == "ELITEWHEELS"
        and candidate.detection_indices == (0, 1)
        for candidate in candidates
    )


def test_fragment_merging_rejects_weaker_cross_word_matches(tmp_path):
    dictionary = BicycleDictionary.load(_dictionary_file(tmp_path))
    detections = [
        DetectedText(((10, 20), (80, 20), (80, 40), (10, 40)), "NEWBOLER", 0.9),
        DetectedText(((84, 20), (120, 20), (120, 40), (84, 40)), "cann", 0.8),
    ]

    candidates = dictionary.find_candidates(detections)

    assert not any(candidate.detection_indices == (0, 1) for candidate in candidates)


class CorrectedNameOCR:
    def ocr(self, image, cls=True):
        points = [[10, 10], [100, 10], [100, 30], [10, 30]]
        return [[[points, ("PINARELLO", 0.93)]]]


class NoTextOCR:
    def ocr(self, image, cls=True):
        return [[]]


def test_partial_dictionary_match_guides_local_ocr_rescan(tmp_path):
    dictionary_path = _dictionary_file(tmp_path)
    detector = PaddleOCRDetector(
        engine=CorrectedNameOCR(),
        dictionary_path=dictionary_path,
    )
    source_detection = DetectedText(
        ((40, 35), (130, 35), (130, 57), (40, 57)),
        "PiNARELL",
        0.74,
    )
    image = np.full((120, 180, 3), 255, dtype=np.uint8)

    detections, report = detector.rescan_dictionary_candidates(
        image, [source_detection]
    )

    assert report["matches"][0]["dictionary_name"] == "PINARELLO"
    assert report["rescans"][0]["rescan_text"][0]["text"] == "PINARELLO"
    assert detections[0] == source_detection
    assert any(item.source_view == "dictionary_rescan" for item in detections)


def test_dictionary_match_alone_does_not_create_restoration_mask(tmp_path):
    dictionary = BicycleDictionary.load(_dictionary_file(tmp_path))
    image = np.full((80, 120, 3), 120, dtype=np.uint8)
    assert dictionary.match("PINARELLO") is not None

    mask = build_text_mask(image, [])

    assert np.count_nonzero(mask) == 0


def test_dictionary_rescan_without_ocr_pixels_adds_no_detections_or_mask(tmp_path):
    detector = PaddleOCRDetector(
        engine=NoTextOCR(),
        dictionary_path=_dictionary_file(tmp_path),
    )
    detection = DetectedText(
        ((20, 20), (100, 20), (100, 40), (20, 40)),
        "PiNARELL",
        0.74,
    )
    image = np.full((80, 120, 3), 120, dtype=np.uint8)

    detections, report = detector.rescan_dictionary_candidates(image, [detection])

    assert detections == [detection]
    assert report["rescans"][0]["rescan_text"] == []
    assert np.count_nonzero(build_text_mask(image, [])) == 0
