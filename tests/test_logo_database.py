from __future__ import annotations

import json

import cv2
import numpy as np

from app.detection.logo_database import LogoDatabase


def test_visual_reference_proposes_roi_without_restricting_scan(tmp_path) -> None:
    sample = np.zeros((220, 320, 3), dtype=np.uint8)
    cv2.rectangle(sample, (8, 8), (311, 211), (235, 235, 235), -1)
    for x in range(20, 310, 19):
        cv2.line(sample, (x, 12), (319 - x // 2, 205), (x % 255, 40, 180), 2)
    cv2.putText(
        sample,
        "LOGO",
        (32, 132),
        cv2.FONT_HERSHEY_COMPLEX,
        1.6,
        (0, 0, 0),
        4,
        cv2.LINE_AA,
    )
    sample_path = tmp_path / "reference.png"
    assert cv2.imwrite(str(sample_path), sample)
    document = {
        "version": 1,
        "entries": [
            {
                "id": "sample-logo",
                "name": "Sample",
                "aliases": ["SAMPLE"],
                "kind": "graphic",
                "reference_images": [
                    {
                        "path": "reference.png",
                        "search_polygon": [[20, 20], [300, 20], [300, 200], [20, 200]],
                    }
                ],
            }
        ],
    }
    database_path = tmp_path / "database.json"
    database_path.write_text(json.dumps(document), encoding="utf-8")
    database = LogoDatabase.load(database_path)

    image = np.zeros((460, 700, 3), dtype=np.uint8)
    image[113:333, 207:527] = sample
    candidates = database.find_visual_candidates(image)

    assert candidates
    candidate = candidates[0]
    assert candidate.name == "Sample"
    assert min(point[0] for point in candidate.polygon) < 230
    assert max(point[0] for point in candidate.polygon) > 500
    assert min(point[1] for point in candidate.polygon) < 140
    assert max(point[1] for point in candidate.polygon) > 305
