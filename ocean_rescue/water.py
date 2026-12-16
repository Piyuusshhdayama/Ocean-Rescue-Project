from __future__ import annotations

from collections.abc import Sequence
import json
import os
from pathlib import Path
import tempfile
from typing import Any

import cv2
import numpy as np

from ocean_rescue.crossing import Point


WaterRegion = tuple[Point, ...]


def normalize_water_point(
    point: Point, display_size: tuple[int, int]
) -> Point:
    width, height = display_size
    if width <= 0 or height <= 0:
        raise ValueError("Displayed frame dimensions must be positive.")
    x, y = point
    return (
        min(max(float(x) / width, 0.0), 1.0),
        min(max(float(y) / height, 0.0), 1.0),
    )


def water_region_config_path(output_dir: str | Path) -> Path:
    return Path(output_dir) / "water_regions.json"


def load_saved_water_region(
    output_dir: str | Path, source_key: str
) -> WaterRegion | None:
    path = water_region_config_path(output_dir)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Could not read saved water regions: {error}") from error
    coordinates = data.get(source_key)
    if coordinates is None:
        return None
    if not isinstance(coordinates, list):
        raise ValueError(f"Saved water region for {source_key} is invalid.")
    return parse_water_region("\n".join(f"{x},{y}" for x, y in coordinates))


def save_water_region(
    output_dir: str | Path,
    source_key: str,
    region: Sequence[Point] | None,
) -> None:
    path = water_region_config_path(output_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Could not load saved water regions: {error}") from error
    if region is None:
        data.pop(source_key, None)
    else:
        data[source_key] = [list(point) for point in region]
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        json.dump(data, handle, indent=2)
        temporary_path = Path(handle.name)
    try:
        os.replace(temporary_path, path)
    except OSError:
        temporary_path.unlink(missing_ok=True)
        raise


def parse_water_region(value: str) -> WaterRegion | None:
    """Parse normalized x,y coordinates, one polygon vertex per line."""
    coordinates: list[Point] = []
    for line_number, line in enumerate(value.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        parts = line.split(",")
        if len(parts) != 2:
            raise ValueError(f"Water polygon line {line_number} must be x,y.")
        try:
            point = (float(parts[0].strip()), float(parts[1].strip()))
        except ValueError as error:
            raise ValueError(
                f"Water polygon line {line_number} must contain numeric x,y values."
            ) from error
        if not all(0.0 <= coordinate <= 1.0 for coordinate in point):
            raise ValueError(
                f"Water polygon line {line_number} coordinates must be between 0 and 1."
            )
        coordinates.append(point)

    if not coordinates:
        return None
    if len(coordinates) < 3 or len(set(coordinates)) < 3:
        raise ValueError("A water polygon requires at least three distinct points.")
    if abs(
        sum(
            coordinates[index][0] * coordinates[(index + 1) % len(coordinates)][1]
            - coordinates[(index + 1) % len(coordinates)][0]
            * coordinates[index][1]
            for index in range(len(coordinates))
        )
    ) < 1e-9:
        raise ValueError("Water polygon points must enclose a non-zero area.")
    return tuple(coordinates)


def point_in_water_region(
    point: Point,
    region: Sequence[Point] | None,
    frame_size: tuple[int, int],
) -> bool:
    if region is None:
        return False
    width, height = frame_size
    if width <= 0 or height <= 0:
        return False
    polygon = np.asarray(
        [[(x * width, y * height) for x, y in region]], dtype=np.float32
    )
    return cv2.pointPolygonTest(
        polygon[0], (float(point[0]), float(point[1])), False
    ) >= 0


def filter_detections_to_water(
    detections: Sequence[dict[str, Any]],
    region: Sequence[Point] | None,
    frame_size: tuple[int, int],
) -> list[dict[str, Any]]:
    """Keep detections eligible by point containment or visible box overlap."""
    accepted, _ = evaluate_water_region(detections, region, frame_size)
    return accepted


def evaluate_water_region(
    detections: Sequence[dict[str, Any]],
    region: Sequence[Point] | None,
    frame_size: tuple[int, int],
    minimum_box_overlap: float = 0.25,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return eligible tracks and an auditable decision for every tracked detection."""
    if not 0.0 <= minimum_box_overlap <= 1.0:
        raise ValueError("minimum_box_overlap must be between 0 and 1.")
    if region is None:
        return [], [
            {
                "track_id": detection.get("track_id"),
                "accepted": False,
                "reason": "water polygon is not configured",
                "box_overlap_percent": 0.0,
            }
            for detection in detections
        ]
    width, height = frame_size
    if width <= 0 or height <= 0:
        return [], [
            {
                "track_id": detection.get("track_id"),
                "accepted": False,
                "reason": "invalid frame dimensions",
                "box_overlap_percent": 0.0,
            }
            for detection in detections
        ]
    polygon = np.asarray(
        [[(round(x * width), round(y * height)) for x, y in region]],
        dtype=np.int32,
    )
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, polygon, 1)
    accepted: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    for detection in detections:
        track_id = detection.get("track_id")
        try:
            x1, y1, x2, y2 = (float(value) for value in detection["box"])
            point_x, point_y = (float(value) for value in detection["point"])
        except (KeyError, TypeError, ValueError):
            decisions.append({
                "track_id": track_id,
                "accepted": False,
                "reason": "missing or invalid box/reference point",
                "box_overlap_percent": 0.0,
            })
            continue
        if not np.isfinite((x1, y1, x2, y2, point_x, point_y)).all():
            decisions.append({
                "track_id": track_id,
                "accepted": False,
                "reason": "non-finite box/reference point",
                "box_overlap_percent": 0.0,
            })
            continue
        if x2 <= x1 or y2 <= y1:
            decisions.append({
                "track_id": track_id,
                "accepted": False,
                "reason": "empty or reversed bounding box",
                "box_overlap_percent": 0.0,
            })
            continue

        center = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
        center_inside = point_in_water_region(center, region, frame_size)
        reference_inside = point_in_water_region(
            (point_x, point_y), region, frame_size
        )
        left = max(0, min(width, int(np.floor(x1))))
        top = max(0, min(height, int(np.floor(y1))))
        right = max(0, min(width, int(np.ceil(x2))))
        bottom = max(0, min(height, int(np.ceil(y2))))
        if right <= left or bottom <= top:
            decisions.append({
                "track_id": track_id,
                "accepted": False,
                "reason": "bounding box lies outside frame",
                "box_overlap_percent": 0.0,
                "center_inside": center_inside,
                "reference_inside": reference_inside,
            })
            continue
        box_mask = mask[top:bottom, left:right]
        overlap_percent = (
            100.0 * float(np.count_nonzero(box_mask)) / box_mask.size
        )
        is_accepted = (
            center_inside
            or reference_inside
            or overlap_percent >= minimum_box_overlap * 100.0
        )
        reason = (
            "body center inside water"
            if center_inside
            else "bottom-center inside water"
            if reference_inside
            else "bounding-box overlap meets threshold"
            if is_accepted
            else "body center and bottom-center outside; "
            f"box overlap {overlap_percent:.1f}% below "
            f"{minimum_box_overlap * 100:.0f}%"
        )
        decisions.append({
            "track_id": track_id,
            "accepted": is_accepted,
            "reason": reason,
            "box_overlap_percent": round(overlap_percent, 1),
            "center_inside": center_inside,
            "reference_inside": reference_inside,
        })
        if is_accepted:
            accepted.append(detection)
    return accepted, decisions


def select_eligible_detections(
    detections: Sequence[dict[str, Any]],
    region: Sequence[Point] | None,
    frame_size: tuple[int, int],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Apply the water gate only when a polygon is configured.

    With no polygon configured there is nothing to gate on, so every tracked
    person stays eligible for display, counting, crossing and alerts. Once a
    polygon exists, the strict ``evaluate_water_region`` rules apply unchanged.
    """
    if region is None:
        return list(detections), [
            {
                "track_id": detection.get("track_id"),
                "accepted": True,
                "reason": "no water region configured; water gate not applied",
                "box_overlap_percent": 0.0,
            }
            for detection in detections
        ]
    return evaluate_water_region(detections, region, frame_size)
