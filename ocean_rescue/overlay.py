from __future__ import annotations

import cv2
import numpy as np

from ocean_rescue.crossing import Point
from ocean_rescue.water import WaterRegion


def draw_zone_overlay(
    frame: np.ndarray,
    boundary: tuple[Point, Point],
    danger_side: str,
    monitoring_status: str,
) -> np.ndarray:
    """Draw translucent safe/danger halves, boundary, labels, and status.

    Supports both horizontal (Y-axis) and vertical (X-axis) boundaries.
    """
    height, width = frame.shape[:2]
    safe_color = (180, 90, 30)
    danger_color = (35, 35, 210)
    overlay = frame.copy()

    # Check if boundary is vertical (same x for both endpoints) or horizontal
    x1, y1 = boundary[0]
    x2, y2 = boundary[1]
    is_vertical = abs(x1 - x2) < 1e-6  # Same x = vertical line (along Y-axis)
    is_horizontal = abs(y1 - y2) < 1e-6  # Same y = horizontal line (along X-axis)

    if is_vertical:
        # Vertical boundary: line runs top-to-bottom at x = constant
        x = max(0, min(width - 1, round(x1 * (width - 1))))
        left_is_danger = danger_side == "lower"  # lower = left side
        cv2.rectangle(
            overlay,
            (0, 0),
            (x, height - 1),
            danger_color if left_is_danger else safe_color,
            -1,
        )
        cv2.rectangle(
            overlay,
            (x, 0),
            (width - 1, height - 1),
            safe_color if left_is_danger else danger_color,
            -1,
        )
        cv2.addWeighted(overlay, 0.13, frame, 0.87, 0, frame)
        # Draw vertical boundary line
        start = (x, 0)
        end = (x, height - 1)
        cv2.line(frame, start, end, (0, 0, 255), 3)

        # Labels
        font = cv2.FONT_HERSHEY_SIMPLEX
        safe_x = max(22, (x // 2) - 50) if left_is_danger else min(width - 22, x + ((width - x) // 2) - 50)
        danger_x = min(width - 22, x + ((width - x) // 2) - 50) if left_is_danger else max(22, (x // 2) - 50)
        safe_label_x, danger_label_x = (danger_x, safe_x) if left_is_danger else (safe_x, danger_x)
        for label, baseline_x in (
            ("SAFE ZONE", safe_label_x),
            ("DANGER ZONE", danger_label_x),
        ):
            (text_width, text_height), _ = cv2.getTextSize(label, font, 0.75, 2)
            cv2.putText(
                frame,
                label,
                (baseline_x, height // 2 + text_height // 2),
                font,
                0.75,
                (255, 255, 255),
                2,
            )
    else:
        # Horizontal boundary (original logic): line runs left-to-right at y = constant
        y = max(0, min(height - 1, round(y1 * height)))
        upper_is_danger = danger_side == "upper"
        cv2.rectangle(
            overlay,
            (0, 0),
            (width - 1, y),
            danger_color if upper_is_danger else safe_color,
            -1,
        )
        cv2.rectangle(
            overlay,
            (0, y),
            (width - 1, height - 1),
            safe_color if upper_is_danger else danger_color,
            -1,
        )
        cv2.addWeighted(overlay, 0.13, frame, 0.87, 0, frame)
        start = (
            round(boundary[0][0] * (width - 1)),
            y,
        )
        end = (
            round(boundary[1][0] * (width - 1)),
            y,
        )
        cv2.line(frame, start, end, (0, 0, 255), 3)

        font = cv2.FONT_HERSHEY_SIMPLEX
        safe_y = max(22, (y // 2) + 8)
        danger_y = min(height - 8, y + ((height - y) // 2) + 8)
        safe_label_y, danger_label_y = (
            (danger_y, safe_y) if upper_is_danger else (safe_y, danger_y)
        )
        for label, baseline in (
            ("SAFE ZONE", safe_label_y),
            ("DANGER ZONE", danger_label_y),
        ):
            (text_width, _), _ = cv2.getTextSize(label, font, 0.75, 2)
            cv2.putText(
                frame,
                label,
                ((width - text_width) // 2, baseline),
                font,
                0.75,
                (255, 255, 255),
                2,
            )

    cv2.putText(
        frame,
        monitoring_status.upper(),
        (16, height - 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
    )
    return frame


def draw_water_region(
    frame: np.ndarray, water_region: WaterRegion | None
) -> np.ndarray:
    if water_region is None:
        return frame
    height, width = frame.shape[:2]
    polygon = np.asarray(
        [[(round(x * width), round(y * height)) for x, y in water_region]],
        dtype=np.int32,
    )
    overlay = frame.copy()
    cv2.fillPoly(overlay, polygon, (220, 150, 40))
    cv2.addWeighted(overlay, 0.18, frame, 0.82, 0, frame)
    cv2.polylines(frame, polygon, True, (255, 190, 60), 3)
    cv2.putText(
        frame,
        "CONFIGURED WATER REGION",
        (16, height - 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 220, 140),
        2,
    )
    return frame


class PersonNumbering:
    """Give each tracker ID a stable, human-readable number (Person 1, Person 2...).

    Numbers follow first appearance and are never reused, so a person keeps the
    same label for as long as the tracker keeps the same ID. The tracker ID
    itself is untouched and still used for crossing events and incident logs.
    """

    def __init__(self) -> None:
        self._numbers: dict[object, int] = {}

    def label(self, track_id: object) -> str:
        if track_id not in self._numbers:
            self._numbers[track_id] = len(self._numbers) + 1
        return f"Person {self._numbers[track_id]}"


_ZONE_COLORS = {
    "danger": (0, 0, 230),
    "safe": (0, 220, 0),
    None: (0, 200, 255),
}


def draw_detections(
    frame: np.ndarray, detections: list[dict], simulated: bool = False
) -> np.ndarray:
    """Draw person boxes with a label and, when known, the current zone.

    Items may carry ``label`` (e.g. "Person 1") and ``zone`` ("safe", "danger",
    or None for the boundary deadband). Without them the tracker ID is shown.
    """
    for item in detections:
        x1, y1, x2, y2 = item["box"]
        has_zone = "zone" in item
        zone = item.get("zone")
        color = _ZONE_COLORS.get(zone, _ZONE_COLORS[None]) if has_zone else (0, 220, 0)
        name = item.get("label") or f"PERSON ID {item['track_id']}"
        suffix = f" | {(zone or 'boundary').upper()}" if has_zone else ""
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
        cv2.putText(
            frame,
            f"{'SIMULATED ' if simulated else ''}{name}{suffix}",
            (int(x1), max(20, int(y1) - 7)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
        )
    return frame


def draw_raw_detections(frame: np.ndarray, detections: list[dict]) -> np.ndarray:
    """Draw pre-confidence person boxes distinctly for diagnosis."""
    for index, item in enumerate(detections, start=1):
        x1, y1, x2, y2 = item["box"]
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
        cv2.putText(
            frame,
            f"RAW PERSON {index} · {item['confidence']:.2f}",
            (int(x1), max(20, int(y1) - 7)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 255),
            2,
        )
    return frame


def draw_danger_alert(frame: np.ndarray) -> np.ndarray:
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 72), (0, 0, 200), -1)
    cv2.putText(
        frame,
        "DANGER ZONE ENTRY DETECTED - LOCAL RESCUE ALERT",
        (16, 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
    )
    return frame
