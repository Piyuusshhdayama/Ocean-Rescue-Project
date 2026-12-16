import re
import threading
import tempfile
import time
import unittest
from concurrent.futures import Future
from pathlib import Path
from urllib.request import urlopen
from unittest.mock import patch

import cv2
import numpy as np

from ocean_rescue.alerts import read_incidents
from ocean_rescue.live import LiveMonitor, _ACTIVE_CAMERA_LOCK, open_camera_source


HORIZONTAL_BOUNDARY = ((0.0, 0.5), (1.0, 0.5))
DANGER_SIDE = "lower"
# Use min_consecutive_frames=1 for backward compatibility in existing tests
LEGACY_CROSSING_KWARGS = {"min_consecutive_frames": 1, "max_gap_frames": 3}


class FakeCapture:
    def __init__(self, source):
        self.source = source
        self.released = False
        self.settings = {}

    def isOpened(self):
        return True

    def read(self):
        time.sleep(0.03)
        if self.released:
            return False, None
        return True, np.zeros((100, 100, 3), dtype=np.uint8)

    def set(self, property_id, value):
        self.settings[property_id] = value
        return True

    def release(self):
        self.released = True


class NumberedCapture(FakeCapture):
    def __init__(self, source):
        super().__init__(source)
        self.read_count = 0

    def read(self):
        time.sleep(0.005)
        if self.released:
            return False, None
        self.read_count += 1
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        frame[0, 0, 0] = self.read_count % 256
        frame[0, 0, 1] = self.read_count // 256
        return True, frame


class FakeDetector:
    def __init__(self):
        self.y_positions = iter((25, 75))

    def track(self, frame):
        try:
            y = next(self.y_positions)
        except StopIteration:
            y = 75
        return [{
            "track_id": 1,
            "confidence": 0.9,
            "box": (46, y - 22, 54, y + 23),
            "point": (50, y),
        }]


class ApproachingDetector:
    def __init__(self):
        self.y_positions = iter((20, 48, 49, 49))

    def track(self, frame):
        y = next(self.y_positions, 49)
        return [{
            "track_id": 1,
            "confidence": 0.9,
            "box": (46, y - 22, 54, y + 23),
            "point": (50, y),
        }]


class LiveMonitorTests(unittest.TestCase):
    def test_missing_camera_releases_capture_and_reports_error(self):
        class MissingCapture(FakeCapture):
            def isOpened(self):
                return False

        capture = MissingCapture(0)
        with patch("ocean_rescue.live.cv2.VideoCapture", return_value=capture):
            with self.assertRaisesRegex(RuntimeError, "Unable to open"):
                open_camera_source(0)
        self.assertTrue(capture.released)

    def test_webcam_requests_640_by_480_resolution(self):
        capture = FakeCapture(0)
        with patch("ocean_rescue.live.cv2.VideoCapture", return_value=capture):
            open_camera_source(0)
        self.assertEqual(capture.settings[cv2.CAP_PROP_FRAME_WIDTH], 640)
        self.assertEqual(capture.settings[cv2.CAP_PROP_FRAME_HEIGHT], 480)
        self.assertEqual(capture.settings[cv2.CAP_PROP_BUFFERSIZE], 1)

    def test_invalid_cctv_url_is_rejected_without_opening_source(self):
        with patch("ocean_rescue.live.cv2.VideoCapture") as video_capture:
            with self.assertRaisesRegex(RuntimeError, "CCTV URL must use"):
                open_camera_source("not-a-url")
        video_capture.assert_not_called()

    def test_cctv_connection_failure_does_not_expose_credentials(self):
        class MissingCapture(FakeCapture):
            def isOpened(self):
                return False

        source = "rtsp://operator:demo123@camera.example/stream"
        capture = MissingCapture(source)
        with patch("ocean_rescue.live.cv2.VideoCapture", return_value=capture):
            with self.assertRaises(RuntimeError) as raised:
                open_camera_source(source)
        self.assertNotIn("demo123", str(raised.exception))
        self.assertNotIn("operator", str(raised.exception))
        self.assertTrue(capture.released)

    def test_stream_read_failure_is_reported_and_capture_released(self):
        class FailingCapture(FakeCapture):
            def read(self):
                return False, None

        capture = FailingCapture(0)
        with patch("ocean_rescue.live.cv2.VideoCapture", return_value=capture):
            with self.assertRaisesRegex(RuntimeError, "stream stopped or could not read"):
                LiveMonitor(
                    0,
                    "webcam-0",
                    HORIZONTAL_BOUNDARY,
                    DANGER_SIDE,
                    tempfile.gettempdir(),
                    detector=FakeDetector(),
                    **LEGACY_CROSSING_KWARGS,
                )
        self.assertTrue(capture.released)

    def test_stream_disconnect_after_start_is_reported(self):
        class DisconnectingCapture(FakeCapture):
            def __init__(self, source):
                super().__init__(source)
                self.read_count = 0

            def read(self):
                self.read_count += 1
                if self.read_count == 1:
                    return True, np.zeros((100, 100, 3), dtype=np.uint8)
                return False, None

        capture = DisconnectingCapture(0)
        with tempfile.TemporaryDirectory() as folder, patch(
            "ocean_rescue.live.cv2.VideoCapture", return_value=capture
        ):
            monitor = LiveMonitor(
                0,
                "webcam-0",
                HORIZONTAL_BOUNDARY,
                DANGER_SIDE,
                Path(folder),
                detector=FakeDetector(),
                **LEGACY_CROSSING_KWARGS,
            )
            deadline = time.monotonic() + 3.0
            while monitor.metrics()["error"] is None and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertIn("stream stopped", monitor.metrics()["error"])
            monitor.close()
        self.assertTrue(capture.released)

    def test_preview_stream_serves_jpeg_frames_and_stops_cleanly(self):
        capture = FakeCapture(0)
        with tempfile.TemporaryDirectory() as folder, patch(
            "ocean_rescue.live.cv2.VideoCapture", return_value=capture
        ):
            monitor = LiveMonitor(
                0,
                "webcam-0",
                HORIZONTAL_BOUNDARY,
                DANGER_SIDE,
                Path(folder),
                detector=FakeDetector(),
                **LEGACY_CROSSING_KWARGS,
            )
            response = urlopen(monitor.preview_url, timeout=3)
            try:
                self.assertIn(
                    "multipart/x-mixed-replace",
                    response.headers["Content-Type"],
                )
                self.assertEqual(response.readline(), b"--frame\r\n")
                for frame_index in range(4):
                    if frame_index:
                        self.assertEqual(response.readline(), b"--frame\r\n")
                    self.assertIn(b"image/jpeg", response.readline())
                    length_line = response.readline().decode("ascii")
                    content_length = int(re.search(r"\d+", length_line).group())
                    self.assertEqual(response.readline(), b"\r\n")
                    self.assertTrue(
                        response.read(content_length).startswith(b"\xff\xd8")
                    )
                    self.assertEqual(response.read(2), b"\r\n")
                metrics = monitor.metrics()
                self.assertGreater(metrics["preview_fps"], 0)
                self.assertGreater(metrics["capture_to_preview_latency_ms"], 0)
            finally:
                response.close()
                monitor.close()
        self.assertTrue(capture.released)

    def test_inference_preview_keeps_detections_on_their_processed_frame(self):
        capture = FakeCapture(0)

        class StationaryDetector:
            def track(self, frame):
                return [{
                    "track_id": 1,
                    "confidence": 0.9,
                    "box": (16, 25, 24, 70),
                    "point": (20, 25),
                }]

        with tempfile.TemporaryDirectory() as folder, patch(
            "ocean_rescue.live.cv2.VideoCapture", return_value=capture
        ):
            monitor = LiveMonitor(
                0,
                "webcam-0",
                HORIZONTAL_BOUNDARY,
                DANGER_SIDE,
                Path(folder),
                detector=StationaryDetector(),
            )
            try:
                with monitor._condition:
                    self.assertTrue(
                        monitor._condition.wait_for(
                            lambda: monitor._inference_sequence > 0, timeout=2
                        )
                    )
                processed = monitor.next_inference_preview(0, timeout=0)
                self.assertIsNotNone(processed)
                inference_frame, sequence, captured_at = processed
                self.assertGreater(sequence, 0)
                self.assertGreater(captured_at, 0)
                self.assertEqual(tuple(inference_frame[25, 16]), (0, 220, 0))

                current_preview = monitor.next_preview(0, timeout=0)
                self.assertIsNotNone(current_preview)
                self.assertNotEqual(
                    tuple(current_preview[0][25, 16]),
                    tuple(inference_frame[25, 16]),
                )
                self.assertIsNotNone(monitor.metrics()["inference_frame_age_ms"])
            finally:
                monitor.close()
        self.assertTrue(capture.released)

    def test_slow_inference_uses_latest_frame_without_blocking_capture(self):
        capture = NumberedCapture(0)

        class PausingDetector:
            def __init__(self):
                self.started = threading.Event()
                self.resume = threading.Event()
                self.seen = []

            def track(self, frame):
                frame_number = int(frame[0, 0, 0]) + 256 * int(frame[0, 0, 1])
                self.seen.append(frame_number)
                if len(self.seen) == 1:
                    self.started.set()
                    if not self.resume.wait(timeout=3):
                        raise RuntimeError("Test detector was not resumed.")
                return []

        detector = PausingDetector()
        with tempfile.TemporaryDirectory() as folder, patch(
            "ocean_rescue.live.cv2.VideoCapture", return_value=capture
        ):
            monitor = LiveMonitor(
                0,
                "webcam-0",
                HORIZONTAL_BOUNDARY,
                DANGER_SIDE,
                Path(folder),
                detector=detector,
                **LEGACY_CROSSING_KWARGS,
            )
            try:
                self.assertTrue(detector.started.wait(timeout=2))
                time.sleep(0.2)
                with monitor._condition:
                    latest_number = (
                        int(monitor._latest_frame[0, 0, 0])
                        + 256 * int(monitor._latest_frame[0, 0, 1])
                    )
                self.assertGreater(monitor._capture_sequence, 10)
                detector.resume.set()
                deadline = time.monotonic() + 2
                while len(detector.seen) < 2 and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertGreaterEqual(len(detector.seen), 2)
                self.assertGreater(detector.seen[1] - detector.seen[0], 10)
                self.assertGreaterEqual(detector.seen[1], latest_number)
            finally:
                detector.resume.set()
                monitor.close()
        self.assertTrue(capture.released)

    def test_only_one_camera_monitor_can_own_the_capture(self):
        capture = FakeCapture(0)
        with tempfile.TemporaryDirectory() as folder, patch(
            "ocean_rescue.live.cv2.VideoCapture", return_value=capture
        ) as video_capture:
            monitor = LiveMonitor(
                0,
                "webcam-0",
                HORIZONTAL_BOUNDARY,
                DANGER_SIDE,
                Path(folder),
                detector=FakeDetector(),
                **LEGACY_CROSSING_KWARGS,
            )
            with self.assertRaisesRegex(RuntimeError, "Another dashboard session"):
                LiveMonitor(
                    0,
                    "webcam-0",
                    HORIZONTAL_BOUNDARY,
                    DANGER_SIDE,
                    Path(folder),
                    detector=FakeDetector(),
                    **LEGACY_CROSSING_KWARGS,
                )
            self.assertEqual(video_capture.call_count, 1)
            monitor.close()
        self.assertTrue(capture.released)

    def test_watchdog_releases_camera_without_dashboard_heartbeat(self):
        capture = FakeCapture(0)
        with tempfile.TemporaryDirectory() as folder, patch(
            "ocean_rescue.live.cv2.VideoCapture", return_value=capture
        ), patch("ocean_rescue.live._SESSION_HEARTBEAT_TIMEOUT", 0.1):
            monitor = LiveMonitor(
                0,
                "webcam-0",
                HORIZONTAL_BOUNDARY,
                DANGER_SIDE,
                Path(folder),
                detector=FakeDetector(),
                **LEGACY_CROSSING_KWARGS,
            )
            # close() sets _closed first but frees the process-wide camera lock
            # last (after joining threads), so wait for the lock, not the flag.
            deadline = time.monotonic() + 5.0
            while (
                not monitor._closed or _ACTIVE_CAMERA_LOCK.locked()
            ) and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertTrue(monitor._closed)
            self.assertFalse(_ACTIVE_CAMERA_LOCK.locked())
        self.assertTrue(capture.released)

    def test_live_feed_records_crossing_and_releases_camera(self):
        capture = FakeCapture(0)
        with tempfile.TemporaryDirectory() as folder, patch(
            "ocean_rescue.live.cv2.VideoCapture", return_value=capture
        ), patch.dict(
            "os.environ",
            {"TELEGRAM_BOT_TOKEN": "", "TELEGRAM_CHAT_ID": ""},
            clear=False,
        ):
            monitor = LiveMonitor(
                0,
                "webcam-0",
                HORIZONTAL_BOUNDARY,
                DANGER_SIDE,
                Path(folder),
                detector=FakeDetector(),
                cooldown_seconds=0,
                water_region=((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)),
                **LEGACY_CROSSING_KWARGS,
            )
            monitor.process_next_frame()
            monitor.process_next_frame()
            monitor.process_next_frame()
            self.assertEqual(len(monitor.incidents), 1)
            self.assertEqual(monitor.incidents[0]["camera_id"], "webcam-0")
            self.assertIn(
                "configuration error", monitor.incidents[0]["telegram_status"]
            )
            self.assertEqual(len(read_incidents(Path(folder))), 1)
            metrics = monitor.metrics()
            self.assertGreater(metrics["capture_fps"], 0)
            self.assertGreater(metrics["inference_fps"], 0)
            self.assertGreater(metrics["inference_latency_ms"], 0)
            self.assertEqual(metrics["frame_size"], (100, 100))
            monitor.close()
        self.assertTrue(capture.released)

    def test_live_feed_hides_tracked_person_outside_water_polygon(self):
        class BeachDetector:
            def track(self, frame):
                return [{
                    "track_id": 12,
                    "confidence": 0.9,
                    "box": (16, 25, 24, 70),
                    "point": (20, 70),
                }]

        capture = FakeCapture(0)
        with tempfile.TemporaryDirectory() as folder, patch(
            "ocean_rescue.live.cv2.VideoCapture", return_value=capture
        ):
            monitor = LiveMonitor(
                0,
                "webcam-0",
                HORIZONTAL_BOUNDARY,
                DANGER_SIDE,
                Path(folder),
                detector=BeachDetector(),
                water_region=((0.4, 0.0), (1.0, 0.0), (1.0, 1.0), (0.4, 1.0)),
                **LEGACY_CROSSING_KWARGS,
            )
            try:
                monitor.process_next_frame()
                monitor.process_next_frame()
                self.assertEqual(monitor.detections_seen, 0)
                self.assertEqual(monitor._inference_detections, [])
                self.assertEqual(monitor.incidents, [])
            finally:
                monitor.close()

    def test_metrics_separate_tracker_tracks_from_water_eligible_tracks(self):
        capture = FakeCapture(0)
        with tempfile.TemporaryDirectory() as folder, patch(
            "ocean_rescue.live.cv2.VideoCapture", return_value=capture
        ):
            monitor = LiveMonitor(
                0,
                "webcam-0",
                HORIZONTAL_BOUNDARY,
                DANGER_SIDE,
                Path(folder),
                detector=FakeDetector(),
                water_region=None,
                **LEGACY_CROSSING_KWARGS,
            )
            try:
                monitor.process_next_frame()
                counts = monitor.metrics()["detection_counts"]
                self.assertEqual(counts["raw_person_detections"], 1)
                self.assertEqual(counts["tracked_detections"], 1)
                # With no polygon configured the water gate is not applied, so the
                # tracked person is eligible (regression: it used to be dropped).
                self.assertEqual(counts["water_eligible_tracks"], 1)
                self.assertEqual(counts["safe_zone_tracks"], 1)
                self.assertEqual(counts["danger_zone_tracks"], 0)
                self.assertEqual(counts["active_track_ids"], [1])
                self.assertEqual(monitor.incidents, [])
            finally:
                monitor.close()

    def test_confirmed_crossing_submits_one_telegram_notification(self):
        capture = FakeCapture(0)
        sent = Future()
        sent.set_result(True)
        with tempfile.TemporaryDirectory() as folder, patch(
            "ocean_rescue.live.cv2.VideoCapture", return_value=capture
        ), patch(
            "ocean_rescue.live._NOTIFICATION_POOL.submit", return_value=sent
        ) as submit, patch.dict(
            "os.environ",
            {
                "TELEGRAM_BOT_TOKEN": "123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdef",
                "TELEGRAM_CHAT_ID": "-1001234567890",
            },
        ):
            monitor = LiveMonitor(
                0,
                "webcam-0",
                HORIZONTAL_BOUNDARY,
                DANGER_SIDE,
                Path(folder),
                detector=FakeDetector(),
                cooldown_seconds=0,
                water_region=((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)),
                **LEGACY_CROSSING_KWARGS,
            )
            try:
                for _ in range(5):
                    monitor.process_next_frame()
                self.assertEqual(submit.call_count, 1)
                self.assertEqual(len(monitor.incidents), 1)
                notification_args = submit.call_args.args
                self.assertEqual(notification_args[0].__name__, "send_telegram_alert")
                self.assertEqual(
                    notification_args[4], monitor.incidents[0]["snapshot"]
                )
                self.assertIn(
                    "OCEAN RESCUE — DANGER ZONE ENTRY", notification_args[3]
                )
                self.assertEqual(
                    monitor.incidents[0]["telegram_status"],
                    "accepted by Telegram API",
                )
                crop = cv2.imread(monitor.incidents[0]["snapshot"])
                self.assertEqual(crop.shape[:2], (45, 8))
            finally:
                monitor.close()

    def _monitor(self, folder, detector, **kwargs):
        kwargs.setdefault("water_region", None)
        kwargs.setdefault("cooldown_seconds", 0)
        kwargs.setdefault("min_consecutive_frames", 1)
        kwargs.setdefault("max_gap_frames", 3)
        return LiveMonitor(
            0,
            "webcam-0",
            HORIZONTAL_BOUNDARY,
            DANGER_SIDE,
            Path(folder),
            detector=detector,
            **kwargs,
        )

    def test_webcam_without_water_polygon_labels_person_and_zone(self):
        with tempfile.TemporaryDirectory() as folder, patch(
            "ocean_rescue.live.cv2.VideoCapture", return_value=FakeCapture(0)
        ):
            monitor = self._monitor(folder, self._path_detector([20]))
            try:
                monitor.process_next_frame()
                self.assertGreaterEqual(monitor.detections_seen, 1)
                shown = monitor._inference_detections
                self.assertEqual([item["label"] for item in shown], ["Person 1"])
                self.assertEqual(shown[0]["zone"], "safe")
                self.assertEqual(shown[0]["track_id"], 1)
                self.assertEqual(monitor.incidents, [])
            finally:
                monitor.close()
        with tempfile.TemporaryDirectory() as folder, patch(
            "ocean_rescue.live.cv2.VideoCapture", return_value=FakeCapture(0)
        ):
            monitor = self._monitor(folder, self._path_detector([80]))
            try:
                monitor.process_next_frame()
                shown = monitor._inference_detections
                self.assertEqual(shown[0]["zone"], "danger")
                # First seen inside the danger zone: no safe->danger transition.
                self.assertEqual(monitor.incidents, [])
            finally:
                monitor.close()

    def test_two_people_get_distinct_labels_and_independent_zones(self):
        class TwoPeople:
            def track(self, frame):
                return [
                    {"track_id": 7, "confidence": 0.9,
                     "box": (16, 25, 24, 70), "point": (20, 20)},
                    {"track_id": 9, "confidence": 0.8,
                     "box": (76, 25, 84, 70), "point": (80, 80)},
                ]

        with tempfile.TemporaryDirectory() as folder, patch(
            "ocean_rescue.live.cv2.VideoCapture", return_value=FakeCapture(0)
        ):
            monitor = self._monitor(folder, TwoPeople())
            try:
                for _ in range(3):
                    monitor.process_next_frame()
                shown = {i["track_id"]: i for i in monitor._inference_detections}
                self.assertEqual(shown[7]["label"], "Person 1")
                self.assertEqual(shown[9]["label"], "Person 2")
                self.assertEqual(shown[7]["zone"], "safe")
                self.assertEqual(shown[9]["zone"], "danger")
                counts = monitor.metrics()["detection_counts"]
                self.assertEqual(counts["tracked_detections"], 2)
                self.assertEqual(counts["safe_zone_tracks"], 1)
                self.assertEqual(counts["danger_zone_tracks"], 1)
                # Neither person crossed; each simply started in its own zone.
                self.assertEqual(monitor.incidents, [])
            finally:
                monitor.close()

    def test_webcam_without_water_polygon_alerts_once_while_staying_in_danger(self):
        sent = Future()
        sent.set_result(True)
        with tempfile.TemporaryDirectory() as folder, patch(
            "ocean_rescue.live.cv2.VideoCapture", return_value=FakeCapture(0)
        ), patch(
            "ocean_rescue.live._NOTIFICATION_POOL.submit", return_value=sent
        ) as submit, patch.dict(
            "os.environ",
            {
                "TELEGRAM_BOT_TOKEN": "123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdef",
                "TELEGRAM_CHAT_ID": "-1001234567890",
            },
        ):
            monitor = self._monitor(folder, FakeDetector(), cooldown_seconds=30)
            try:
                for _ in range(8):
                    monitor.process_next_frame()
                self.assertEqual(len(monitor.incidents), 1)
                self.assertEqual(submit.call_count, 1)
            finally:
                monitor.close()

    def _path_detector(self, xs):
        class PathDetector:
            def __init__(self):
                self.positions = iter(xs)

            def track(self, frame):
                y = next(self.positions, xs[-1])
                return [{"track_id": 1, "confidence": 0.9,
                         "box": (46, y - 22, 54, y + 23), "point": (50, y)}]

        return PathDetector()

    def test_exit_and_new_entry_alerts_again_after_cooldown(self):
        with tempfile.TemporaryDirectory() as folder, patch(
            "ocean_rescue.live.cv2.VideoCapture", return_value=FakeCapture(0)
        ), patch.dict("os.environ", {"TELEGRAM_BOT_TOKEN": "", "TELEGRAM_CHAT_ID": ""}):
            monitor = self._monitor(
                folder, self._path_detector([20, 80, 80, 20, 20, 80]),
                cooldown_seconds=0,
            )
            try:
                for _ in range(6):
                    monitor.process_next_frame()
                self.assertEqual(len(monitor.incidents), 2)
                self.assertEqual(
                    monitor._inference_detections[0]["zone"], "danger"
                )
            finally:
                monitor.close()

    def test_re_entry_inside_cooldown_does_not_alert_again(self):
        with tempfile.TemporaryDirectory() as folder, patch(
            "ocean_rescue.live.cv2.VideoCapture", return_value=FakeCapture(0)
        ), patch.dict("os.environ", {"TELEGRAM_BOT_TOKEN": "", "TELEGRAM_CHAT_ID": ""}):
            monitor = self._monitor(
                folder, self._path_detector([20, 80, 20, 80, 20, 80]),
                cooldown_seconds=30,
            )
            try:
                for _ in range(6):
                    monitor.process_next_frame()
                self.assertEqual(len(monitor.incidents), 1)
            finally:
                monitor.close()

    def test_live_feed_does_not_alert_when_person_only_approaches_boundary(self):
        capture = FakeCapture(0)
        with tempfile.TemporaryDirectory() as folder, patch(
            "ocean_rescue.live.cv2.VideoCapture", return_value=capture
        ):
            monitor = LiveMonitor(
                0,
                "webcam-0",
                HORIZONTAL_BOUNDARY,
                DANGER_SIDE,
                Path(folder),
                detector=ApproachingDetector(),
                cooldown_seconds=0,
                **LEGACY_CROSSING_KWARGS,
            )
            try:
                for _ in range(3):
                    monitor.process_next_frame()
                self.assertEqual(monitor.incidents, [])
                self.assertEqual(read_incidents(Path(folder)), [])
                self.assertEqual(list(Path(folder).rglob("*.jpg")), [])
            finally:
                monitor.close()


if __name__ == "__main__":
    unittest.main()
