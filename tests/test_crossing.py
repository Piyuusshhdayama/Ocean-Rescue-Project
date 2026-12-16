import unittest

from ocean_rescue.crossing import BoundaryMonitor


class BoundaryMonitorTests(unittest.TestCase):
    def setUp(self):
        # Use min_consecutive_frames=1 to preserve legacy behavior for basic tests
        self.monitor = BoundaryMonitor(
            (0, 500), (1000, 500), danger_side="lower", min_consecutive_frames=1
        )

    def test_approaching_without_crossing_does_not_alert(self):
        self.assertIsNone(self.monitor.update(1, (500, 200)))
        self.assertIsNone(self.monitor.update(1, (500, 350)))
        self.assertIsNone(self.monitor.update(1, (500, 480)))

    def test_safe_to_danger_crossing_alerts_once(self):
        self.assertIsNone(self.monitor.update(1, (500, 200)))
        event = self.monitor.update(1, (500, 800))
        self.assertEqual(event.track_id, 1)
        self.assertIsNone(self.monitor.update(1, (500, 900)))

    def test_return_to_safe_allows_a_new_danger_entry_alert(self):
        self.monitor.update(1, (500, 200))
        self.assertIsNotNone(self.monitor.update(1, (500, 800)))
        self.assertIsNone(self.monitor.update(1, (500, 200)))
        self.assertIsNotNone(self.monitor.update(1, (500, 800)))

    def test_boundary_deadband_is_not_a_crossing(self):
        self.monitor.update(1, (500, 200))
        self.assertIsNone(self.monitor.update(1, (500, 501)))

    def test_tracks_are_independent(self):
        self.monitor.update(1, (500, 200))
        self.assertIsNone(self.monitor.update(2, (500, 800)))

    def test_classifies_points_on_both_sides_of_the_boundary(self):
        self.assertEqual(self.monitor.classify_zone((500, 200)), "safe")
        self.assertEqual(self.monitor.classify_zone((500, 800)), "danger")
        self.assertIsNone(self.monitor.classify_zone((500, 501)))

    def test_return_crossing_respects_cooldown(self):
        monitor = BoundaryMonitor(
            (0, 500), (1000, 500), danger_side="lower", cooldown_seconds=20, min_consecutive_frames=1
        )
        self.assertIsNone(monitor.update(1, (500, 200), timestamp=0))
        self.assertIsNotNone(monitor.update(1, (500, 800), timestamp=1))
        self.assertIsNone(monitor.update(1, (500, 200), timestamp=2))
        self.assertIsNone(monitor.update(1, (500, 800), timestamp=5))
        self.assertIsNone(monitor.update(1, (500, 200), timestamp=6))
        self.assertIsNotNone(monitor.update(1, (500, 800), timestamp=22))

    def test_staying_in_danger_zone_never_repeats_the_alert(self):
        monitor = BoundaryMonitor(
            (0, 500), (1000, 500), danger_side="lower", cooldown_seconds=20, min_consecutive_frames=1
        )
        self.assertIsNone(monitor.update(1, (500, 200), timestamp=0))
        events = [
            monitor.update(1, (500, 800 + frame), timestamp=1 + frame * 0.2)
            for frame in range(200)
        ]
        self.assertEqual(sum(event is not None for event in events), 1)

    def test_track_first_seen_inside_danger_zone_does_not_alert(self):
        # A tracker that re-IDs someone already standing in the danger zone must
        # not look like a fresh entry.
        self.assertIsNone(self.monitor.update(5, (500, 800), timestamp=0))
        self.assertIsNone(self.monitor.update(5, (500, 810), timestamp=1))

    def test_upper_danger_region_reverses_safe_to_danger_direction(self):
        monitor = BoundaryMonitor((0, 500), (1000, 500), danger_side="upper", min_consecutive_frames=1)
        self.assertEqual(monitor.classify_zone((500, 200)), "danger")
        self.assertEqual(monitor.classify_zone((500, 800)), "safe")
        self.assertIsNone(monitor.update(1, (500, 800)))
        self.assertIsNotNone(monitor.update(1, (500, 200)))

    def test_invalid_boundary_and_side_are_rejected(self):
        with self.assertRaises(ValueError):
            BoundaryMonitor((0.5, 0.5), (0.5, 0.5))
        with self.assertRaises(ValueError):
            BoundaryMonitor((0, 0), (1, 1), danger_side="left")

    # --- New tests for consecutive frames and gap handling ---

    def test_crossing_requires_min_consecutive_frames(self):
        """Alert only fires after N consecutive danger-side frames."""
        monitor = BoundaryMonitor(
            (0, 500), (1000, 500), danger_side="lower", min_consecutive_frames=3
        )
        self.assertIsNone(monitor.update(1, (500, 200), frame_number=0))
        self.assertIsNone(monitor.update(1, (500, 600), frame_number=1))  # 1st danger
        self.assertIsNone(monitor.update(1, (500, 650), frame_number=2))  # 2nd danger
        event = monitor.update(1, (500, 700), frame_number=3)  # 3rd danger -> alert
        self.assertIsNotNone(event)
        self.assertEqual(event.track_id, 1)
        # Subsequent danger frames don't re-alert
        self.assertIsNone(monitor.update(1, (500, 750), frame_number=4))

    def test_crossing_resets_on_return_to_safe(self):
        """Returning to safe zone resets the danger streak."""
        monitor = BoundaryMonitor(
            (0, 500), (1000, 500), danger_side="lower", min_consecutive_frames=3
        )
        monitor.update(1, (500, 200), frame_number=0)
        monitor.update(1, (500, 600), frame_number=1)  # 1st danger
        monitor.update(1, (500, 300), frame_number=2)  # back to safe -> reset
        monitor.update(1, (500, 600), frame_number=3)  # 1st danger again
        monitor.update(1, (500, 650), frame_number=4)  # 2nd danger
        event = monitor.update(1, (500, 700), frame_number=5)  # 3rd danger -> alert
        self.assertIsNotNone(event)

    def test_short_gap_preserves_danger_streak(self):
        """Short detection gaps (within max_gap_frames) preserve the danger streak."""
        monitor = BoundaryMonitor(
            (0, 500), (1000, 500), danger_side="lower", min_consecutive_frames=3, max_gap_frames=2
        )
        monitor.update(1, (500, 200), frame_number=0)
        monitor.update(1, (500, 600), frame_number=1)  # 1st danger
        # Frame 2: no detection (gap of 1)
        monitor.update(1, (500, 650), frame_number=3)  # 2nd danger (streak preserved)
        event = monitor.update(1, (500, 700), frame_number=4)  # 3rd danger -> alert
        self.assertIsNotNone(event)

    def test_long_gap_resets_danger_streak(self):
        """Long detection gaps (exceeding max_gap_frames) reset the danger streak."""
        monitor = BoundaryMonitor(
            (0, 500), (1000, 500), danger_side="lower", min_consecutive_frames=3, max_gap_frames=2
        )
        monitor.update(1, (500, 200), frame_number=0)
        monitor.update(1, (500, 600), frame_number=1)  # 1st danger
        # Frames 2, 3: no detection (gap of 2, within max_gap_frames=2)
        monitor.update(1, (500, 650), frame_number=4)  # 2nd danger (streak preserved)
        # Frames 5, 6, 7: no detection (gap of 3, exceeds max_gap_frames=2)
        monitor.update(1, (500, 700), frame_number=8)  # streak reset, 1st danger
        monitor.update(1, (500, 750), frame_number=9)  # 2nd danger
        event = monitor.update(1, (500, 800), frame_number=10)  # 3rd danger -> alert
        self.assertIsNotNone(event)

    def test_deadband_resets_danger_streak(self):
        """Entering the deadband resets the danger streak."""
        monitor = BoundaryMonitor(
            (0, 500), (1000, 500), danger_side="lower", min_consecutive_frames=3, deadband=5.0
        )
        monitor.update(1, (500, 200), frame_number=0)
        monitor.update(1, (500, 600), frame_number=1)  # 1st danger
        monitor.update(1, (500, 502), frame_number=2)  # deadband -> reset
        monitor.update(1, (500, 600), frame_number=3)  # 1st danger again
        monitor.update(1, (500, 650), frame_number=4)  # 2nd danger
        event = monitor.update(1, (500, 700), frame_number=5)  # 3rd danger -> alert
        self.assertIsNotNone(event)

    def test_associate_track_transfers_state(self):
        """associate_track transfers crossing state to a new track ID."""
        monitor = BoundaryMonitor(
            (0, 500), (1000, 500), danger_side="lower", min_consecutive_frames=3
        )
        monitor.update(1, (500, 200), frame_number=0)
        monitor.update(1, (500, 600), frame_number=1)  # 1st danger
        monitor.update(1, (500, 650), frame_number=2)  # 2nd danger

        # Associate track 1 -> track 2 (simulating ID flip)
        success = monitor.associate_track(1, 2, max_distance=50.0, max_frame_gap=5)
        self.assertTrue(success)

        # Track 2 should have inherited the danger streak
        event = monitor.update(2, (500, 700), frame_number=3)  # 3rd danger -> alert
        self.assertIsNotNone(event)
        self.assertEqual(event.track_id, 2)

    def test_associate_track_succeeds_before_new_track_seen(self):
        """associate_track succeeds when new track hasn't been seen yet (pipeline use case)."""
        monitor = BoundaryMonitor(
            (0, 500), (1000, 500), danger_side="lower", min_consecutive_frames=3
        )
        monitor.update(1, (500, 200), frame_number=0)
        # Pipeline calls associate_track when new track appears near lost track,
        # before the new track has a frame entry in the monitor.
        success = monitor.associate_track(1, 2, max_distance=50.0, max_frame_gap=5)
        self.assertTrue(success)
        # State should be transferred
        self.assertEqual(monitor._states[2], "safe")
        self.assertEqual(monitor._danger_streak[2], 0)

    def test_associate_track_fails_on_frame_gap(self):
        """associate_track fails if frame gap exceeds max_frame_gap."""
        monitor = BoundaryMonitor(
            (0, 500), (1000, 500), danger_side="lower", min_consecutive_frames=3
        )
        monitor.update(1, (500, 200), frame_number=0)
        # Simulate a new track appearing much later
        monitor._last_frame[2] = 100  # frame 100
        success = monitor.associate_track(1, 2, max_distance=50.0, max_frame_gap=5)
        self.assertFalse(success)

    def test_associate_track_preserves_cooldown(self):
        """associate_track preserves the cooldown timestamp."""
        monitor = BoundaryMonitor(
            (0, 500), (1000, 500), danger_side="lower", min_consecutive_frames=1, cooldown_seconds=10
        )
        monitor.update(1, (500, 200), timestamp=0, frame_number=0)
        event1 = monitor.update(1, (500, 600), timestamp=1, frame_number=1)
        self.assertIsNotNone(event1)

        # Associate to new track
        monitor.associate_track(1, 2, max_distance=50.0, max_frame_gap=5)
        # Cooldown should transfer, so immediate re-entry should not alert
        event2 = monitor.update(2, (500, 200), timestamp=2, frame_number=2)
        self.assertIsNone(event2)
        event3 = monitor.update(2, (500, 600), timestamp=3, frame_number=3)
        self.assertIsNone(event3)
        # After cooldown
        event4 = monitor.update(2, (500, 200), timestamp=12, frame_number=12)
        self.assertIsNone(event4)
        event5 = monitor.update(2, (500, 600), timestamp=13, frame_number=13)
        self.assertIsNotNone(event5)


if __name__ == "__main__":
    unittest.main()