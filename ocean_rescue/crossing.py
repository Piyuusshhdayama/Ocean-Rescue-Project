from __future__ import annotations

from dataclasses import dataclass
from typing import Hashable
import time


Point = tuple[float, float]


@dataclass(frozen=True)
class CrossingEvent:
    track_id: Hashable
    point: Point


class BoundaryMonitor:
    """Detect one safe-to-danger crossing for each danger-zone entry.

    A crossing is only confirmed after the tracked point stays on the danger
    side for ``min_consecutive_frames`` consecutive updates, preventing
    flicker from single-frame noise. Short detection gaps are tolerated via
    ``max_gap_frames`` (the danger-side streak persists across brief misses).
    """

    def __init__(
        self,
        start: Point,
        end: Point,
        danger_side: str = "lower",
        deadband: float = 3.0,
        cooldown_seconds: float = 0.0,
        min_consecutive_frames: int = 5,
        max_gap_frames: int = 3,
    ) -> None:
        if start == end:
            raise ValueError("Boundary endpoints must be different.")
        if danger_side not in {"upper", "lower"}:
            raise ValueError("danger_side must be 'upper' or 'lower'.")
        if deadband < 0:
            raise ValueError("deadband cannot be negative.")
        if cooldown_seconds < 0:
            raise ValueError("cooldown_seconds cannot be negative.")
        if min_consecutive_frames < 1:
            raise ValueError("min_consecutive_frames must be at least 1.")
        if max_gap_frames < 0:
            raise ValueError("max_gap_frames cannot be negative.")
        self.start = start
        self.end = end
        self.danger_side = danger_side
        self.deadband = deadband
        self.cooldown_seconds = cooldown_seconds
        self.min_consecutive_frames = min_consecutive_frames
        self.max_gap_frames = max_gap_frames
        self._states: dict[Hashable, str] = {}
        self._danger_streak: dict[Hashable, int] = {}
        self._gap_counter: dict[Hashable, int] = {}
        self._last_alert: dict[Hashable, float] = {}
        self._has_alerted: dict[Hashable, bool] = {}
        self._last_point: dict[Hashable, Point] = {}
        self._last_frame: dict[Hashable, int] = {}

    def _side(self, point: Point) -> str | None:
        ax, ay = self.start
        bx, by = self.end
        line_length = ((bx - ax) ** 2 + (by - ay) ** 2) ** 0.5
        signed_distance = (
            (bx - ax) * (point[1] - ay) - (by - ay) * (point[0] - ax)
        ) / line_length
        if abs(signed_distance) <= self.deadband:
            return None
        positive = signed_distance > 0
        is_danger = positive if self.danger_side == "lower" else not positive
        return "danger" if is_danger else "safe"

    def classify_zone(self, point: Point) -> str | None:
        """Return the configured zone for a point, or None inside the deadband."""
        return self._side(point)

    def _check_and_alert(
        self, track_id: Hashable, point: Point, now: float
    ) -> CrossingEvent | None:
        """Check if streak meets threshold and we haven't alerted for this entry."""
        if self._danger_streak[track_id] >= self.min_consecutive_frames:
            if not self._has_alerted.get(track_id, False):
                last_alert = self._last_alert.get(track_id)
                if last_alert is None or now - last_alert >= self.cooldown_seconds:
                    event = CrossingEvent(track_id=track_id, point=point)
                    self._last_alert[track_id] = now
                    self._has_alerted[track_id] = True
                    return event
        return None

    def update(
        self,
        track_id: Hashable,
        point: Point,
        timestamp: float | None = None,
        frame_number: int | None = None,
    ) -> CrossingEvent | None:
        side = self._side(point)
        now = time.monotonic() if timestamp is None else timestamp
        frame = frame_number if frame_number is not None else 0

        # Handle gaps in detection for this track
        if track_id in self._last_frame:
            gap = frame - self._last_frame[track_id]
            if gap > 1:
                if gap <= self.max_gap_frames + 1:
                    # Short gap: preserve the danger streak
                    if self._danger_streak.get(track_id, 0) > 0:
                        self._gap_counter[track_id] = min(
                            self._gap_counter.get(track_id, 0) + (gap - 1),
                            self.max_gap_frames,
                        )
                else:
                    # Long gap: reset streak and gap counter
                    self._danger_streak[track_id] = 0
                    self._gap_counter[track_id] = 0
                    self._has_alerted[track_id] = False

        self._last_frame[track_id] = frame
        self._last_point[track_id] = point

        if side is None:
            # Inside deadband: reset danger streak but keep state
            self._danger_streak[track_id] = 0
            self._gap_counter[track_id] = 0
            self._has_alerted[track_id] = False
            return None

        previous = self._states.get(track_id)
        event = None

        if previous is None:
            # First sighting: initialize state, no alert even if in danger.
            # If first seen in danger, set streak=1 but mark as already alerted
            # to prevent false crossing alert (track was already there).
            self._states[track_id] = side
            if side == "danger":
                self._danger_streak[track_id] = 1
                self._has_alerted[track_id] = True
            else:
                self._danger_streak[track_id] = 0
                self._has_alerted[track_id] = False
            return event

        if previous == "safe" and side == "danger":
            # Transition to danger: start streak at 1
            self._danger_streak[track_id] = 1
            self._has_alerted[track_id] = False
            event = self._check_and_alert(track_id, point, now)
        elif previous == "danger" and side == "danger":
            # Still in danger: increment streak
            self._danger_streak[track_id] = self._danger_streak.get(track_id, 0) + 1
            event = self._check_and_alert(track_id, point, now)
        elif previous == "danger" and side == "safe":
            # Left danger zone: reset streak and alerted flag
            self._danger_streak[track_id] = 0
            self._gap_counter[track_id] = 0
            self._has_alerted[track_id] = False
        # safe -> safe: streak stays 0

        self._states[track_id] = side
        return event

    def associate_track(
        self,
        old_track_id: Hashable,
        new_track_id: Hashable,
        max_distance: float = 50.0,
        max_frame_gap: int = 5,
    ) -> bool:
        """Transfer crossing state from an old track ID to a new one.

        Returns True if association was successful (track IDs were close in
        space and time), False otherwise.

        Note: The caller should verify spatial proximity before calling.
        This method checks temporal proximity (frame gap).
        """
        if old_track_id not in self._last_point:
            return False
        if new_track_id in self._states:
            return False
        if old_track_id not in self._last_frame:
            return False
        # Allow association even if new_track_id hasn't been seen yet (frame gap
        # will be checked on next update). This handles the case where the new
        # track appears in the current frame and we want to associate immediately.
        if new_track_id in self._last_frame:
            frame_gap = self._last_frame[new_track_id] - self._last_frame[old_track_id]
            if frame_gap < 0 or frame_gap > max_frame_gap:
                return False

        # Transfer state
        self._states[new_track_id] = self._states.get(old_track_id, "safe")
        self._danger_streak[new_track_id] = self._danger_streak.get(old_track_id, 0)
        self._gap_counter[new_track_id] = self._gap_counter.get(old_track_id, 0)
        # Only transfer last_alert if the old track actually alerted (cooldown applies)
        if old_track_id in self._last_alert:
            self._last_alert[new_track_id] = self._last_alert[old_track_id]
        self._has_alerted[new_track_id] = self._has_alerted.get(old_track_id, False)
        self._last_point[new_track_id] = self._last_point[old_track_id]
        self._last_frame[new_track_id] = self._last_frame[old_track_id]

        # Clean up old track
        for d in (
            self._states,
            self._danger_streak,
            self._gap_counter,
            self._last_alert,
            self._has_alerted,
            self._last_point,
            self._last_frame,
        ):
            d.pop(old_track_id, None)
        return True
