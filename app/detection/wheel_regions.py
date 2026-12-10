from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class EllipseRegion:
    center: tuple[float, float]
    axes: tuple[float, float]
    angle_degrees: float
    edge_support: float


@dataclass(frozen=True)
class UnwrappedRegion:
    image: np.ndarray
    ellipse: EllipseRegion
    circumference: int
    height: int
    inner_fraction: float
    outer_fraction: float
    wrap_offset: int

    def to_source(self, x: float, y: float) -> tuple[float, float]:
        theta = ((x - self.wrap_offset) % self.circumference) / self.circumference
        theta *= 2.0 * np.pi
        radial_position = np.clip(y / max(1, self.height - 1), 0.0, 1.0)
        fraction = self.inner_fraction + radial_position * (
            self.outer_fraction - self.inner_fraction
        )
        axis_a, axis_b = self.ellipse.axes[0] / 2.0, self.ellipse.axes[1] / 2.0
        angle = np.deg2rad(self.ellipse.angle_degrees)
        local_x = fraction * axis_a * np.cos(theta)
        local_y = fraction * axis_b * np.sin(theta)
        source_x = (
            self.ellipse.center[0]
            + local_x * np.cos(angle)
            - local_y * np.sin(angle)
        )
        source_y = (
            self.ellipse.center[1]
            + local_x * np.sin(angle)
            + local_y * np.cos(angle)
        )
        return float(source_x), float(source_y)

    def to_unwrapped(self, x: float, y: float) -> tuple[float, float]:
        dx = x - self.ellipse.center[0]
        dy = y - self.ellipse.center[1]
        angle = np.deg2rad(self.ellipse.angle_degrees)
        local_x = dx * np.cos(angle) + dy * np.sin(angle)
        local_y = -dx * np.sin(angle) + dy * np.cos(angle)
        axis_a, axis_b = self.ellipse.axes[0] / 2.0, self.ellipse.axes[1] / 2.0
        normalized_x = local_x / axis_a
        normalized_y = local_y / axis_b
        radius = float(np.hypot(normalized_x, normalized_y))
        theta = float(np.arctan2(normalized_y, normalized_x) % (2.0 * np.pi))
        unwrapped_x = theta / (2.0 * np.pi) * self.circumference + self.wrap_offset
        radial = (radius - self.inner_fraction) / (
            self.outer_fraction - self.inner_fraction
        )
        unwrapped_y = radial * (self.height - 1)
        return float(unwrapped_x), float(unwrapped_y)

    def map_polygon(self, polygon: tuple[tuple[int, int], ...]) -> tuple[tuple[int, int], ...]:
        mapped: list[tuple[int, int]] = []
        for index, first in enumerate(polygon):
            second = polygon[(index + 1) % len(polygon)]
            for step in range(8):
                ratio = step / 8.0
                x = first[0] + (second[0] - first[0]) * ratio
                y = first[1] + (second[1] - first[1]) * ratio
                source_x, source_y = self.to_source(x, y)
                point = (int(round(source_x)), int(round(source_y)))
                if not mapped or mapped[-1] != point:
                    mapped.append(point)
        return tuple(mapped)

    def map_source_polygon(
        self, polygon: tuple[tuple[int, int], ...]
    ) -> tuple[tuple[int, int], ...]:
        mapped: list[tuple[float, float]] = []
        for index, first in enumerate(polygon):
            second = polygon[(index + 1) % len(polygon)]
            for step in range(8):
                ratio = step / 8.0
                x = first[0] + (second[0] - first[0]) * ratio
                y = first[1] + (second[1] - first[1]) * ratio
                mapped.append(self.to_unwrapped(x, y))
        x_values = np.asarray([point[0] for point in mapped], dtype=np.float32)
        if np.ptp(x_values) > self.circumference / 2:
            ordered_x = np.sort(x_values)
            gaps = np.diff(ordered_x)
            largest_gap = int(np.argmax(gaps))
            if gaps[largest_gap] > self.circumference / 2:
                seam = float(
                    (ordered_x[largest_gap] + ordered_x[largest_gap + 1]) / 2
                )
                x_values[x_values > seam] -= self.circumference
        if float(np.max(x_values)) >= self.image.shape[1]:
            x_values -= self.circumference
        if float(np.min(x_values)) < 0:
            x_values += self.circumference
        return tuple(
            (int(round(x)), int(round(point[1])))
            for x, point in zip(x_values, mapped)
        )


def find_elliptic_regions(
    image: np.ndarray, max_dimension: int = 1600
) -> list[EllipseRegion]:
    """Propose large, edge-supported ellipses without assuming image locations."""
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be a BGR color image")
    if max_dimension < 128:
        raise ValueError("max_dimension must be at least 128")

    height, width = image.shape[:2]
    scale = min(1.0, max_dimension / max(height, width))
    small = (
        image
        if scale == 1.0
        else cv2.resize(
            image,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_AREA,
        )
    )
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    median = float(np.median(blurred))
    edges = cv2.Canny(
        blurred,
        max(0, int(0.66 * median)),
        min(255, int(1.33 * median)),
    )
    nearby_edges = cv2.dilate(
        edges, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    )
    contours, _ = cv2.findContours(
        edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE
    )

    candidates: list[tuple[float, float, EllipseRegion]] = []
    minimum_axis = max(64.0, 0.25 * min(small.shape[:2]))
    for contour in contours:
        if len(contour) < 40:
            continue
        (center_x, center_y), (axis_a, axis_b), angle = cv2.fitEllipse(contour)
        major = max(axis_a, axis_b)
        minor = min(axis_a, axis_b)
        if major < minimum_axis or minor / major < 0.45:
            continue

        theta = np.linspace(0, 2 * np.pi, 240, endpoint=False)
        radians = np.deg2rad(angle)
        local_x = axis_a * 0.5 * np.cos(theta)
        local_y = axis_b * 0.5 * np.sin(theta)
        sample_x = center_x + local_x * np.cos(radians) - local_y * np.sin(radians)
        sample_y = center_y + local_x * np.sin(radians) + local_y * np.cos(radians)
        points = np.rint(np.column_stack((sample_x, sample_y))).astype(np.int32)
        valid = (
            (points[:, 0] >= 0)
            & (points[:, 0] < nearby_edges.shape[1])
            & (points[:, 1] >= 0)
            & (points[:, 1] < nearby_edges.shape[0])
        )
        points = points[valid]
        if len(points) < 80:
            continue
        support = float(
            np.mean(nearby_edges[points[:, 1], points[:, 0]] > 0)
        )
        if support < 0.55:
            continue

        ellipse = EllipseRegion(
            center=(center_x / scale, center_y / scale),
            axes=(axis_a / scale, axis_b / scale),
            angle_degrees=float(angle),
            edge_support=support,
        )
        candidates.append((support, major / scale, ellipse))

    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    kept: list[tuple[float, float, EllipseRegion]] = []
    for candidate in candidates:
        _, major, ellipse = candidate
        duplicate = False
        for _, kept_major, other in kept:
            center_distance = np.hypot(
                ellipse.center[0] - other.center[0],
                ellipse.center[1] - other.center[1],
            )
            size_ratio = min(major, kept_major) / max(major, kept_major)
            if center_distance < 0.35 * max(major, kept_major) and size_ratio > 0.72:
                duplicate = True
                break
        if not duplicate:
            kept.append(candidate)

    return [ellipse for _, _, ellipse in kept]


def unwrap_ellipse(
    image: np.ndarray,
    ellipse: EllipseRegion,
    inner_fraction: float = 0.58,
    outer_fraction: float = 1.04,
) -> UnwrappedRegion:
    if not 0.0 < inner_fraction < outer_fraction <= 1.25:
        raise ValueError("ellipse unwrap fractions must satisfy 0 < inner < outer <= 1.25")

    axis_a, axis_b = ellipse.axes[0] / 2.0, ellipse.axes[1] / 2.0
    mean_radius = (axis_a + axis_b) / 2.0
    circumference = max(64, int(round(2.0 * np.pi * mean_radius)))
    output_height = max(
        24, int(round(min(axis_a, axis_b) * (outer_fraction - inner_fraction)))
    )
    theta = np.arange(circumference, dtype=np.float32) / circumference * (
        2.0 * np.pi
    )
    radius = np.linspace(
        inner_fraction, outer_fraction, output_height, dtype=np.float32
    )
    radius_grid, theta_grid = np.meshgrid(radius, theta, indexing="ij")
    local_x = radius_grid * axis_a * np.cos(theta_grid)
    local_y = radius_grid * axis_b * np.sin(theta_grid)
    angle = np.deg2rad(ellipse.angle_degrees)
    map_x = (
        ellipse.center[0]
        + local_x * np.cos(angle)
        - local_y * np.sin(angle)
    ).astype(np.float32)
    map_y = (
        ellipse.center[1]
        + local_x * np.sin(angle)
        + local_y * np.cos(angle)
    ).astype(np.float32)
    ring = cv2.remap(
        image,
        map_x,
        map_y,
        interpolation=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )

    wrap_offset = circumference // 8
    wrapped = np.concatenate(
        (ring[:, -wrap_offset:], ring, ring[:, :wrap_offset]), axis=1
    )
    return UnwrappedRegion(
        image=wrapped,
        ellipse=ellipse,
        circumference=circumference,
        height=output_height,
        inner_fraction=inner_fraction,
        outer_fraction=outer_fraction,
        wrap_offset=wrap_offset,
    )
