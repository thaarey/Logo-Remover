from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rapidfuzz import fuzz

if TYPE_CHECKING:
    from app.detection.ocr import DetectedText


@dataclass(frozen=True)
class BicycleName:
    name: str
    kind: str
    normalized: str


@dataclass(frozen=True)
class DictionaryMatch:
    query: str
    name: str
    kind: str
    score: float
    match_type: str


@dataclass(frozen=True)
class DictionaryCandidate:
    match: DictionaryMatch
    detection_indices: tuple[int, ...]
    polygon: tuple[tuple[int, int], ...]


def normalize_name(value: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", value.upper())


class BicycleDictionary:
    """Local bicycle brand/model dictionary with conservative fuzzy matching."""

    def __init__(self, names: list[BicycleName]) -> None:
        if not names:
            raise ValueError("bicycle dictionary must contain at least one name")
        self.names = names

    @classmethod
    def load(cls, path: str | Path) -> BicycleDictionary:
        dictionary_path = Path(path)
        document: Any = json.loads(dictionary_path.read_text(encoding="utf-8"))
        if not isinstance(document, dict) or document.get("version") != 1:
            raise ValueError(f"unsupported bicycle dictionary format: {dictionary_path}")

        names: list[BicycleName] = []
        for kind in ("brands", "models"):
            values = document.get(kind)
            if not isinstance(values, list) or any(
                not isinstance(value, str) or not value.strip() for value in values
            ):
                raise ValueError(
                    f"bicycle dictionary '{kind}' must be a list of non-empty strings"
                )
            for value in values:
                normalized = normalize_name(value)
                if normalized:
                    names.append(BicycleName(value.strip(), kind[:-1], normalized))
        return cls(names)

    def match(self, text: str) -> DictionaryMatch | None:
        query = normalize_name(text)
        if not query:
            return None

        candidates: list[tuple[float, int, int, BicycleName, str]] = []
        for name in self.names:
            expected = name.normalized
            if query == expected:
                candidates.append((100.0, 3, len(expected), name, "exact"))
                continue

            # Short acronyms and model numbers have too little context for fuzzy matching.
            if len(expected) <= 4 or len(query) < 4:
                continue

            ratio = float(fuzz.ratio(query, expected))
            if ratio >= (80.0 if len(expected) <= 7 else 76.0):
                candidates.append((ratio, 2, len(expected), name, "fuzzy"))
                continue

            minimum_fragment_length = max(5, int(len(expected) * 0.35 + 0.999))
            if (
                len(query) >= minimum_fragment_length
                and len(query) <= len(expected)
                and float(fuzz.partial_ratio(query, expected)) >= 90.0
            ):
                score = float(fuzz.partial_ratio(query, expected))
                candidates.append((score, 1, len(expected), name, "partial"))

        if not candidates:
            return None

        score, _, _, name, match_type = max(
            candidates, key=lambda item: (item[0], item[1], item[2])
        )
        return DictionaryMatch(text, name.name, name.kind, score, match_type)

    def match_fragments(self, fragments: list[str] | tuple[str, ...]) -> DictionaryMatch | None:
        clean_fragments = [fragment.strip() for fragment in fragments if fragment.strip()]
        if len(clean_fragments) < 2:
            return None
        return self.match(" ".join(clean_fragments))

    def find_candidates(
        self, detections: list[DetectedText]
    ) -> list[DictionaryCandidate]:
        candidates: list[DictionaryCandidate] = []

        for index, detection in enumerate(detections):
            match = self.match(detection.text)
            if match is not None:
                candidates.append(
                    DictionaryCandidate(match, (index,), detection.polygon)
                )

        ordered_indices = sorted(
            range(len(detections)),
            key=lambda index: (
                _center(detections[index].polygon)[1],
                _center(detections[index].polygon)[0],
            ),
        )
        for left_position, first_index in enumerate(ordered_indices):
            for second_index in ordered_indices[left_position + 1 :]:
                first = detections[first_index]
                second = detections[second_index]
                if not _nearby_text_regions(first.polygon, second.polygon):
                    continue
                fragments = sorted(
                    (first, second),
                    key=lambda item: _center(item.polygon)[0],
                )
                match = self.match_fragments([item.text for item in fragments])
                if match is None:
                    continue
                individual_matches = [
                    self.match(item.text) for item in fragments
                ]
                best_individual_score = max(
                    (
                        item.score
                        for item in individual_matches
                        if item is not None
                    ),
                    default=0.0,
                )
                if match.score < best_individual_score:
                    continue
                polygon = _combined_polygon(first.polygon, second.polygon)
                candidate = DictionaryCandidate(
                    match, (first_index, second_index), polygon
                )
                candidates.append(candidate)

        return _deduplicate_candidates(candidates)


def _center(polygon: tuple[tuple[int, int], ...]) -> tuple[float, float]:
    return (
        sum(point[0] for point in polygon) / len(polygon),
        sum(point[1] for point in polygon) / len(polygon),
    )


def _bounds(
    polygon: tuple[tuple[int, int], ...],
) -> tuple[int, int, int, int]:
    return (
        min(point[0] for point in polygon),
        min(point[1] for point in polygon),
        max(point[0] for point in polygon),
        max(point[1] for point in polygon),
    )


def _nearby_text_regions(
    first: tuple[tuple[int, int], ...],
    second: tuple[tuple[int, int], ...],
) -> bool:
    ax0, ay0, ax1, ay1 = _bounds(first)
    bx0, by0, bx1, by1 = _bounds(second)
    height_scale = max(1, ay1 - ay0, by1 - by0)
    vertical_gap = max(0, max(ay0, by0) - min(ay1, by1))
    horizontal_gap = max(0, max(ax0, bx0) - min(ax1, bx1))
    return (
        vertical_gap <= 1.25 * height_scale
        and horizontal_gap <= 1.5 * height_scale
    )


def _combined_polygon(
    first: tuple[tuple[int, int], ...],
    second: tuple[tuple[int, int], ...],
) -> tuple[tuple[int, int], ...]:
    ax0, ay0, ax1, ay1 = _bounds(first)
    bx0, by0, bx1, by1 = _bounds(second)
    x0, y0 = min(ax0, bx0), min(ay0, by0)
    x1, y1 = max(ax1, bx1), max(ay1, by1)
    return ((x0, y0), (x1, y0), (x1, y1), (x0, y1))


def _deduplicate_candidates(
    candidates: list[DictionaryCandidate],
) -> list[DictionaryCandidate]:
    ranked = sorted(
        candidates,
        key=lambda item: (
            item.match.score,
            item.match.match_type == "exact",
            len(item.detection_indices),
        ),
        reverse=True,
    )
    kept: list[DictionaryCandidate] = []
    for candidate in ranked:
        if any(
            candidate.match.name == existing.match.name
            and _bbox_iou(candidate.polygon, existing.polygon) >= 0.35
            for existing in kept
        ):
            continue
        kept.append(candidate)
    return kept


def _bbox_iou(
    first: tuple[tuple[int, int], ...],
    second: tuple[tuple[int, int], ...],
) -> float:
    ax0, ay0, ax1, ay1 = _bounds(first)
    bx0, by0, bx1, by1 = _bounds(second)
    intersection = max(0, min(ax1, bx1) - max(ax0, bx0)) * max(
        0, min(ay1, by1) - max(ay0, by0)
    )
    union = max(0, ax1 - ax0) * max(0, ay1 - ay0)
    union += max(0, bx1 - bx0) * max(0, by1 - by0) - intersection
    return intersection / union if union else 0.0
