import unittest

import numpy as np

from ocean_rescue.overlay import PersonNumbering, draw_detections, draw_zone_overlay


class PersonNumberingTests(unittest.TestCase):
    def test_numbers_follow_first_appearance_and_are_stable(self):
        numbering = PersonNumbering()
        self.assertEqual(numbering.label(41), "Person 1")
        self.assertEqual(numbering.label(7), "Person 2")
        self.assertEqual(numbering.label(41), "Person 1")

    def test_numbers_are_not_reused_after_a_person_leaves(self):
        numbering = PersonNumbering()
        numbering.label(1)
        numbering.label(2)
        self.assertEqual(numbering.label(3), "Person 3")


class DrawDetectionsTests(unittest.TestCase):
    BOX = (20, 40, 60, 100)

    def _draw(self, **extra):
        frame = np.zeros((120, 120, 3), dtype=np.uint8)
        draw_detections(
            frame, [{"track_id": 5, "box": self.BOX, "point": (40, 100), **extra}]
        )
        return frame

    def test_legacy_detection_without_zone_is_drawn_green(self):
        frame = self._draw()
        self.assertEqual(tuple(frame[40, 30]), (0, 220, 0))

    def test_safe_person_is_green_and_danger_person_is_red(self):
        self.assertEqual(tuple(self._draw(zone="safe", label="Person 1")[40, 30]),
                         (0, 220, 0))
        self.assertEqual(tuple(self._draw(zone="danger", label="Person 1")[40, 30]),
                         (0, 0, 230))

    def test_boundary_deadband_uses_a_distinct_colour(self):
        self.assertEqual(tuple(self._draw(zone=None)[40, 30]), (0, 200, 255))


class DrawZoneOverlayTests(unittest.TestCase):
    def test_horizontal_boundary_scales_and_marks_upper_safe_lower_danger(self):
        frame = np.zeros((200, 400, 3), dtype=np.uint8)
        draw_zone_overlay(
            frame,
            ((0.0, 0.25), (1.0, 0.25)),
            "lower",
            "live monitoring",
        )
        self.assertEqual(tuple(frame[20, 10]), (23, 12, 4))
        self.assertEqual(tuple(frame[100, 10]), (5, 5, 27))
        self.assertEqual(tuple(frame[50, 0]), (0, 0, 255))
        self.assertEqual(tuple(frame[50, 399]), (0, 0, 255))

    def test_upper_danger_side_reverses_zone_tints(self):
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        draw_zone_overlay(
            frame,
            ((0.0, 0.5), (1.0, 0.5)),
            "upper",
            "video processing",
        )
        self.assertEqual(tuple(frame[10, 10]), (5, 5, 27))
        self.assertEqual(tuple(frame[90, 10]), (23, 12, 4))


if __name__ == "__main__":
    unittest.main()
