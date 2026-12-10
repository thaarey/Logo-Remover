from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class LogoReference:
    entry_id: str
    name: str
    aliases: tuple[str, ...]
    kind: str
    image_path: Path
    search_polygon: tuple[tuple[float, float], ...] | None


@dataclass(frozen=True)
class LogoCandidate:
    entry_id: str
    name: str
    polygon: tuple[tuple[int, int], ...]
    confidence: float
    reference_path: Path


class LogoDatabase:
    """Local photographic references that propose ROIs without gating removal."""

    def __init__(self, references: list[LogoReference]) -> None:
        self.references = references

    @classmethod
    def load(cls, path: str | Path) -> LogoDatabase:
        database_path = Path(path).resolve()
        document: Any = json.loads(database_path.read_text(encoding="utf-8"))
        if not isinstance(document, dict) or document.get("version") != 1:
            raise ValueError(f"unsupported logo database format: {database_path}")
        entries = document.get("entries")
        if not isinstance(entries, list):
            raise ValueError("logo database 'entries' must be a list")

        references: list[LogoReference] = []
        seen_ids: set[str] = set()
        for entry in entries:
            if not isinstance(entry, dict):
                raise ValueError("logo database entries must be objects")
            entry_id = entry.get("id")
            name = entry.get("name")
            aliases = entry.get("aliases", [])
            kind = entry.get("kind")
            samples = entry.get("reference_images", [])
            if (
                not isinstance(entry_id, str)
                or not entry_id.strip()
                or entry_id in seen_ids
                or not isinstance(name, str)
                or not name.strip()
                or not isinstance(aliases, list)
                or any(not isinstance(alias, str) or not alias.strip() for alias in aliases)
                or kind not in {"text", "graphic", "mixed"}
                or not isinstance(samples, list)
            ):
                raise ValueError(f"invalid logo database entry: {entry!r}")
            seen_ids.add(entry_id)
            for sample in samples:
                if isinstance(sample, str):
                    sample_path_value = sample
                    search_polygon = None
                elif isinstance(sample, dict):
                    sample_path_value = sample.get("path")
                    raw_polygon = sample.get("search_polygon")
                    if (
                        not isinstance(raw_polygon, list)
                        or len(raw_polygon) < 3
                        or any(
                            not isinstance(point, list)
                            or len(point) != 2
                            or any(not isinstance(value, (int, float)) for value in point)
                            for point in raw_polygon
                        )
                    ):
                        raise ValueError(
                            f"search_polygon for {entry_id!r} must contain coordinate pairs"
                        )
                    search_polygon = tuple(
                        (float(point[0]), float(point[1])) for point in raw_polygon
                    )
                else:
                    raise ValueError(
                        f"reference_images for {entry_id!r} must contain paths"
                    )
                if not isinstance(sample_path_value, str) or not sample_path_value.strip():
                    raise ValueError(
                        f"reference_images for {entry_id!r} must contain paths"
                    )
                sample_path = (database_path.parent / sample_path_value).resolve()
                if not sample_path.is_relative_to(database_path.parent):
                    raise ValueError(
                        "logo reference must remain inside the database folder: "
                        f"{sample_path_value}"
                    )
                if not sample_path.is_file():
                    raise FileNotFoundError(
                        f"logo reference image does not exist: {sample_path}"
                    )
                references.append(
                    LogoReference(
                        entry_id,
                        name.strip(),
                        tuple(alias.strip() for alias in aliases),
                        kind,
                        sample_path,
                        search_polygon,
                    )
                )
        return cls(references)

    def find_visual_candidates(
        self,
        image: np.ndarray,
        minimum_inliers: int = 8,
        ratio_threshold: float = 0.75,
    ) -> list[LogoCandidate]:
        if image.ndim != 3 or image.shape[2] != 3 or not image.size:
            raise ValueError("image must be a non-empty BGR color image")
        if minimum_inliers < 4:
            raise ValueError("minimum_inliers must be at least 4")
        if not 0.0 < ratio_threshold < 1.0:
            raise ValueError("ratio_threshold must be between 0 and 1")

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        feature_detector = cv2.ORB_create(nfeatures=6000)
        image_keypoints, image_descriptors = feature_detector.detectAndCompute(
            gray, None
        )
        if image_descriptors is None:
            return []

        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        candidates: list[LogoCandidate] = []
        for reference in self.references:
            sample = cv2.imread(str(reference.image_path), cv2.IMREAD_GRAYSCALE)
            if sample is None:
                raise OSError(
                    f"could not read logo reference image: {reference.image_path}"
                )
            sample_keypoints, sample_descriptors = feature_detector.detectAndCompute(
                sample, None
            )
            if sample_descriptors is None or len(sample_keypoints) < minimum_inliers:
                continue
            pairs = matcher.knnMatch(sample_descriptors, image_descriptors, k=2)
            good = [
                first
                for pair in pairs
                if len(pair) == 2
                for first, second in [pair]
                if first.distance < ratio_threshold * second.distance
            ]
            if len(good) < minimum_inliers:
                continue

            source_points = np.float32(
                [sample_keypoints[item.queryIdx].pt for item in good]
            ).reshape(-1, 1, 2)
            target_points = np.float32(
                [image_keypoints[item.trainIdx].pt for item in good]
            ).reshape(-1, 1, 2)
            transform, inlier_mask = cv2.findHomography(
                source_points, target_points, cv2.RANSAC, 5.0
            )
            if transform is None or inlier_mask is None:
                continue
            inliers = int(np.count_nonzero(inlier_mask))
            if inliers < minimum_inliers:
                continue

            height, width = sample.shape
            reference_polygon = reference.search_polygon or (
                (0.0, 0.0),
                (float(width - 1), 0.0),
                (float(width - 1), float(height - 1)),
                (0.0, float(height - 1)),
            )
            corners = cv2.perspectiveTransform(
                np.asarray(reference_polygon, dtype=np.float32).reshape(-1, 1, 2),
                transform,
            ).reshape(-1, 2)
            if not np.isfinite(corners).all():
                continue
            polygon = tuple(
                (int(round(point[0])), int(round(point[1]))) for point in corners
            )
            if not _valid_candidate(polygon, image.shape[:2]):
                continue
            candidates.append(
                LogoCandidate(
                    reference.entry_id,
                    reference.name,
                    polygon,
                    inliers / len(good),
                    reference.image_path,
                )
            )

        return _deduplicate(candidates)


def _valid_candidate(
    polygon: tuple[tuple[int, int], ...], image_shape: tuple[int, int]
) -> bool:
    x = np.asarray([point[0] for point in polygon], dtype=np.float32)
    y = np.asarray([point[1] for point in polygon], dtype=np.float32)
    area = abs(float(cv2.contourArea(np.column_stack((x, y)))))
    image_area = image_shape[0] * image_shape[1]
    return (
        area >= 64
        and area <= image_area * 0.25
        and np.ptp(x) >= 8
        and np.ptp(y) >= 8
    )


def _deduplicate(candidates: list[LogoCandidate]) -> list[LogoCandidate]:
    ranked = sorted(candidates, key=lambda item: item.confidence, reverse=True)
    kept: list[LogoCandidate] = []
    for candidate in ranked:
        if any(
            candidate.entry_id == existing.entry_id
            and _bbox_iou(candidate.polygon, existing.polygon) >= 0.5
            for existing in kept
        ):
            continue
        kept.append(candidate)
    return kept


def _bbox_iou(
    first: tuple[tuple[int, int], ...],
    second: tuple[tuple[int, int], ...],
) -> float:
    ax0 = min(point[0] for point in first)
    ay0 = min(point[1] for point in first)
    ax1 = max(point[0] for point in first)
    ay1 = max(point[1] for point in first)
    bx0 = min(point[0] for point in second)
    by0 = min(point[1] for point in second)
    bx1 = max(point[0] for point in second)
    by1 = max(point[1] for point in second)
    intersection = max(0, min(ax1, bx1) - max(ax0, bx0)) * max(
        0, min(ay1, by1) - max(ay0, by0)
    )
    union = max(0, ax1 - ax0) * max(0, ay1 - ay0)
    union += max(0, bx1 - bx0) * max(0, by1 - by0) - intersection
    return intersection / union if union else 0.0
