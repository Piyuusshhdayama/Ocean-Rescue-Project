import tempfile
import os
import unittest
from concurrent.futures import Future
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from ocean_rescue.pipeline import process_video
from ocean_rescue.water import point_in_water_region


FULL_FRAME_WATER = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
HORIZONTAL_BOUNDARY = ((0.0, 0.5), (1.0, 0.5))
DANGER_SIDE = "lower"
# Use min_consecutive_frames=1 for backward compatibility in existing tests
LEGACY_CROSSING_KWARGS = {"min_consecutive_frames": 1, "max_gap_frames": 3}


class SequenceDetector:
    def __init__(self, y_positions):
        self.y_positions = iter(y_positions)

    def track(self, frame):
        y = next(self.y_positions)
        return [{
            "track_id": 7,
            "confidence": 0.9,
            "box": (35, y - 12, 65, y + 13),
            "point": (50, y),
        }]


class PipelineTests(unittest.TestCase):
    def make_video(self, folder, size=(100, 100)):
        path = Path(folder) / "input.mp4"
        writer = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, size
        )
        self.assertTrue(writer.isOpened())
        for _ in range(4):
            writer.write(np.zeros((size[1], size[0], 3), dtype=np.uint8))
        writer.release()
        return path

    def test_non_simulated_pipeline_saves_crossing_and_annotated_video(self):
        future = Future()
        future.set_result(True)
        with tempfile.TemporaryDirectory() as folder, patch(
            "ocean_rescue.pipeline._NOTIFICATION_POOL.submit",
            return_value=future,
        ) as submit, patch("ocean_rescue.pipeline.local_siren.start") as siren, patch(
            "ocean_rescue.pipeline.local_siren.stop"
        ) as siren_stop, patch.dict(
            os.environ,
            {
                "TELEGRAM_BOT_TOKEN": "123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdef",
                "TELEGRAM_CHAT_ID": "-1001234567890",
            },
        ):
            video = self.make_video(folder)
            result = process_video(
                video, HORIZONTAL_BOUNDARY, DANGER_SIDE,
                output_dir=Path(folder) / "output",
                detector=SequenceDetector([20, 45, 55, 80]),
                water_region=FULL_FRAME_WATER,
                **LEGACY_CROSSING_KWARGS,
            )
            self.assertEqual(result["detections_seen"], 4)
            self.assertEqual(len(result["incidents"]), 1)
            self.assertFalse(result["incidents"][0]["simulated"])
            self.assertTrue(Path(result["incidents"][0]["snapshot"]).is_file())
            self.assertEqual(submit.call_count, 1)
            self.assertIn("Tracking ID: 7", submit.call_args.args[3])
            self.assertIn("Incident timestamp:", submit.call_args.args[3])
            self.assertIn("OCEAN RESCUE — DANGER ZONE ENTRY", submit.call_args.args[3])
            self.assertEqual(
                submit.call_args.args[4], result["incidents"][0]["snapshot"]
            )
            snapshot = cv2.imread(result["incidents"][0]["snapshot"])
            self.assertEqual(snapshot.shape[:2], (25, 30))
            siren.assert_called_once_with()
            self.assertEqual(siren_stop.call_count, 2)
            output = cv2.VideoCapture(result["processed_video"])
            self.assertTrue(output.isOpened())
            self.assertEqual(int(output.get(cv2.CAP_PROP_FRAME_COUNT)), 4)
            self.assertEqual(int(output.get(cv2.CAP_PROP_FRAME_WIDTH)), 100)
            self.assertEqual(int(output.get(cv2.CAP_PROP_FRAME_HEIGHT)), 100)
            output.release()

    def test_invalid_person_crop_keeps_incident_and_sends_saved_snapshot(self):
        future = Future()
        future.set_result(True)

        class InvalidBoxDetector(SequenceDetector):
            def track(self, frame):
                detection = super().track(frame)[0]
                detection["box"] = (50, 50, 52, 52)
                return [detection]

        with tempfile.TemporaryDirectory() as folder, patch(
            "ocean_rescue.pipeline._NOTIFICATION_POOL.submit",
            return_value=future,
        ) as submit, patch.dict(
            os.environ,
            {
                "TELEGRAM_BOT_TOKEN": "123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdef",
                "TELEGRAM_CHAT_ID": "-1001234567890",
            },
        ):
            result = process_video(
                self.make_video(folder),
                HORIZONTAL_BOUNDARY,
                DANGER_SIDE,
                output_dir=Path(folder) / "output",
                detector=InvalidBoxDetector([20, 45, 55, 80]),
                water_region=FULL_FRAME_WATER,
                **LEGACY_CROSSING_KWARGS,
            )
            self.assertEqual(len(result["incidents"]), 1)
            self.assertTrue(Path(result["incidents"][0]["snapshot"]).is_file())
            self.assertEqual(submit.call_args.args[4], result["incidents"][0]["snapshot"])

    def test_different_tracked_people_get_individual_crossing_alerts(self):
        class TwoPersonDetector:
            def __init__(self):
                self.positions = iter(((20, 20), (45, 45), (55, 55), (80, 80)))

            def track(self, frame):
                first_y, second_y = next(self.positions)
                return [
                    {
                        "track_id": track_id,
                        "confidence": 0.9,
                        "box": (40, y - 20, 60, y + 20),
                        "point": (50, y),
                    }
                    for track_id, y in ((7, first_y), (8, second_y))
                ]

        future = Future()
        future.set_result(True)
        with tempfile.TemporaryDirectory() as folder, patch(
            "ocean_rescue.pipeline._NOTIFICATION_POOL.submit",
            return_value=future,
        ) as submit, patch.dict(
            os.environ,
            {
                "TELEGRAM_BOT_TOKEN": "123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdef",
                "TELEGRAM_CHAT_ID": "-1001234567890",
            },
        ):
            result = process_video(
                self.make_video(folder),
                HORIZONTAL_BOUNDARY,
                DANGER_SIDE,
                output_dir=Path(folder) / "output",
                detector=TwoPersonDetector(),
                water_region=FULL_FRAME_WATER,
                **LEGACY_CROSSING_KWARGS,
            )
            self.assertEqual(len(result["incidents"]), 2)
            self.assertEqual(submit.call_count, 2)
            self.assertEqual(
                {str(incident["track_id"]) for incident in result["incidents"]},
                {"7", "8"},
            )

    def test_telegram_failure_is_saved_without_aborting_video_processing(self):
        failed_future = Future()
        failed_future.set_exception(RuntimeError("Telegram rejected the request"))
        with tempfile.TemporaryDirectory() as folder, patch(
            "ocean_rescue.pipeline._NOTIFICATION_POOL.submit",
            return_value=failed_future,
        ), patch("ocean_rescue.pipeline.local_siren.start"), patch.dict(
            os.environ,
            {
                "TELEGRAM_BOT_TOKEN": "123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdef",
                "TELEGRAM_CHAT_ID": "-1001234567890",
            },
        ):
            result = process_video(
                self.make_video(folder),
                HORIZONTAL_BOUNDARY,
                DANGER_SIDE,
                output_dir=Path(folder) / "output",
                detector=SequenceDetector([20, 45, 55, 80]),
                water_region=FULL_FRAME_WATER,
                **LEGACY_CROSSING_KWARGS,
            )
            self.assertEqual(result["frames_processed"], 4)
            self.assertIn("Telegram rejected", result["incidents"][0]["telegram_status"])

    def test_preview_callback_receives_annotated_frames_and_measured_fps(self):
        with tempfile.TemporaryDirectory() as folder:
            video = self.make_video(folder)
            preview_frames = []
            progress_frames = []
            diagnostic_counts = []
            result = process_video(
                video,
                HORIZONTAL_BOUNDARY,
                DANGER_SIDE,
                output_dir=Path(folder) / "output",
                detector=SequenceDetector([20, 45, 55, 80]),
                water_region=FULL_FRAME_WATER,
                **LEGACY_CROSSING_KWARGS,
                frame_callback=lambda frame, current, total, fps: preview_frames.append(
                    (frame.copy(), current, total, fps)
                ),
                diagnostic_callback=lambda frame, counts: diagnostic_counts.append(
                    (frame.copy(), counts)
                ),
                progress=lambda current, total: progress_frames.append(current),
            )
            self.assertTrue(preview_frames)
            self.assertEqual(preview_frames[-1][1:3], (4, 4))
            self.assertGreater(preview_frames[-1][3], 0)
            self.assertEqual(progress_frames[-1], 4)
            self.assertGreater(result["processing_fps"], 0)
            self.assertGreater(result["processing_elapsed_seconds"], 0)
            self.assertTrue(diagnostic_counts)
            self.assertEqual(diagnostic_counts[-1][1]["raw_person_detections"], 1)
            self.assertEqual(diagnostic_counts[-1][1]["water_region_detections"], 1)
            self.assertEqual(
                diagnostic_counts[-1][1]["active_track_ids"], [7]
            )
            self.assertEqual(
                diagnostic_counts[-1][1]["water_decisions"][0]["reason"],
                "body center inside water",
            )

    def test_approaching_line_without_crossing_saves_no_incident(self):
        with tempfile.TemporaryDirectory() as folder, patch(
            "ocean_rescue.pipeline._NOTIFICATION_POOL.submit"
        ) as submit, patch("ocean_rescue.pipeline.local_siren.start") as siren, patch(
            "ocean_rescue.pipeline.local_siren.stop"
        ) as siren_stop:
            video = self.make_video(folder)
            result = process_video(
                video, HORIZONTAL_BOUNDARY, DANGER_SIDE,
                output_dir=Path(folder) / "output",
                detector=SequenceDetector([20, 35, 44, 48]),
                water_region=FULL_FRAME_WATER,
                **LEGACY_CROSSING_KWARGS,
            )
            self.assertEqual(result["incidents"], [])
            submit.assert_not_called()
            siren.assert_not_called()
            self.assertEqual(siren_stop.call_count, 2)

    def test_simulated_crossing_does_not_trigger_alert_or_siren_without_demo_opt_in(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(
            os.environ,
            {
                "TELEGRAM_BOT_TOKEN": "123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdef",
                "TELEGRAM_CHAT_ID": "-1001234567890",
            },
        ), patch("ocean_rescue.pipeline._NOTIFICATION_POOL.submit") as submit, patch(
            "ocean_rescue.pipeline.local_siren.start"
        ) as siren:
            video = self.make_video(folder)
            result = process_video(
                video,
                HORIZONTAL_BOUNDARY,
                DANGER_SIDE,
                output_dir=Path(folder) / "output",
                simulated=True,
                water_region=FULL_FRAME_WATER,
                **LEGACY_CROSSING_KWARGS,
            )
            self.assertEqual(len(result["incidents"]), 1)
            self.assertTrue(result["incidents"][0]["simulated"])
            self.assertEqual(
                result["incidents"][0]["telegram_status"],
                "simulated — notifications disabled (opt-in required)",
            )
            submit.assert_not_called()
            siren.assert_not_called()

    def test_simulated_alerts_require_explicit_demo_mode_and_siren_opt_in(self):
        future = Future()
        future.set_result(True)
        with tempfile.TemporaryDirectory() as folder, patch.dict(
            os.environ,
            {
                "TELEGRAM_BOT_TOKEN": "123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdef",
                "TELEGRAM_CHAT_ID": "-1001234567890",
            },
        ), patch(
            "ocean_rescue.pipeline._NOTIFICATION_POOL.submit",
            return_value=future,
        ) as submit, patch("ocean_rescue.pipeline.local_siren.start") as siren:
            video = self.make_video(folder)
            process_video(
                video,
                HORIZONTAL_BOUNDARY,
                DANGER_SIDE,
                output_dir=Path(folder) / "output",
                simulated=True,
                demo_mode=True,
                siren_for_simulated=True,
                water_region=FULL_FRAME_WATER,
                **LEGACY_CROSSING_KWARGS,
            )
            self.assertEqual(submit.call_count, 1)
            self.assertIn("[SIMULATED]", submit.call_args.args[3])
            siren.assert_called_once_with()

    def test_frame_stride_starts_on_first_frame_and_keeps_full_output(self):
        with tempfile.TemporaryDirectory() as folder:
            video = self.make_video(folder)
            result = process_video(
                video, HORIZONTAL_BOUNDARY, DANGER_SIDE,
                output_dir=Path(folder) / "output",
                detector=SequenceDetector([20, 80]),
                frame_stride=2,
                water_region=FULL_FRAME_WATER,
                **LEGACY_CROSSING_KWARGS,
            )
            self.assertEqual(result["detections_seen"], 2)
            self.assertEqual(len(result["incidents"]), 1)
            output = cv2.VideoCapture(result["processed_video"])
            self.assertEqual(int(output.get(cv2.CAP_PROP_FRAME_COUNT)), 4)
            self.assertEqual(output.get(cv2.CAP_PROP_FPS), 10.0)
            output.release()

    def test_invalid_video_input_is_reported(self):
        with tempfile.TemporaryDirectory() as folder:
            missing = Path(folder) / "missing.mp4"
            with self.assertRaises(FileNotFoundError):
                process_video(
                    missing,
                    HORIZONTAL_BOUNDARY,
                    DANGER_SIDE,
                    output_dir=Path(folder) / "output",
                )

    def test_corrupt_video_file_is_reported(self):
        with tempfile.TemporaryDirectory() as folder:
            invalid = Path(folder) / "invalid.mp4"
            invalid.write_bytes(b"not a video")
            with self.assertRaisesRegex(RuntimeError, "could not open video"):
                process_video(
                    invalid,
                    HORIZONTAL_BOUNDARY,
                    DANGER_SIDE,
                    output_dir=Path(folder) / "output",
                )

    def test_crossing_is_logged_when_telegram_is_not_configured(self):
        with tempfile.TemporaryDirectory() as folder:
            video = self.make_video(folder)
            with patch.dict(
                "os.environ",
                {"TELEGRAM_BOT_TOKEN": "", "TELEGRAM_CHAT_ID": ""},
                clear=False,
            ):
                result = process_video(
                    video,
                    HORIZONTAL_BOUNDARY,
                    DANGER_SIDE,
                    output_dir=Path(folder) / "output",
                    detector=SequenceDetector([20, 45, 55, 80]),
                    camera_id="test-camera",
                    water_region=FULL_FRAME_WATER,
                    **LEGACY_CROSSING_KWARGS,
                )
            incident = result["incidents"][0]
            self.assertIn("configuration error", incident["telegram_status"])
            self.assertEqual(incident["camera_id"], "test-camera")
            self.assertTrue(Path(incident["snapshot"]).is_file())
            self.assertTrue(result["playback_message"])

    def test_crossing_outside_water_polygon_does_not_create_rescue_incident(self):
        with tempfile.TemporaryDirectory() as folder, patch(
            "ocean_rescue.pipeline._NOTIFICATION_POOL.submit"
        ) as submit, patch("ocean_rescue.pipeline.local_siren.start") as siren:
            video = self.make_video(folder)
            result = process_video(
                video,
                HORIZONTAL_BOUNDARY,
                DANGER_SIDE,
                output_dir=Path(folder) / "output",
                detector=SequenceDetector([20, 45, 55, 80]),
                water_region=((0.0, 0.0), (0.3, 0.0), (0.3, 1.0), (0.0, 1.0)),
                **LEGACY_CROSSING_KWARGS,
            )
            self.assertEqual(result["incidents"], [])
            submit.assert_not_called()
            siren.assert_not_called()
            self.assertFalse(point_in_water_region((55, 60), None, (100, 100)))

    def test_uploaded_video_preview_hides_detection_outside_water_polygon(self):
        class BeachDetector:
            def __init__(self):
                self.index = 0

            def track(self, frame):
                self.index += 1
                point = (20, 60)
                return [{
                    "track_id": 9,
                    "confidence": 0.9,
                    "box": (point[0] - 8, 35, point[0] + 8, 60),
                    "point": point,
                }]

        with tempfile.TemporaryDirectory() as folder:
            previews = []
            process_video(
                self.make_video(folder),
                HORIZONTAL_BOUNDARY,
                DANGER_SIDE,
                output_dir=Path(folder) / "output",
                detector=BeachDetector(),
                water_region=((0.4, 0.0), (1.0, 0.0), (1.0, 1.0), (0.4, 1.0)),
                frame_callback=lambda frame, *_: previews.append(frame.copy()),
                **LEGACY_CROSSING_KWARGS,
            )
            self.assertTrue(previews)
            # The first detection is outside the water polygon and must not be drawn.
            self.assertFalse(np.any(np.all(previews[0] == (0, 220, 0), axis=2)))

    def test_crossing_inside_water_polygon_generates_one_incident(self):
        with tempfile.TemporaryDirectory() as folder:
            video = self.make_video(folder)
            result = process_video(
                video,
                HORIZONTAL_BOUNDARY,
                DANGER_SIDE,
                output_dir=Path(folder) / "output",
                detector=SequenceDetector([40, 45, 55, 60]),
                water_region=((0.35, 0.2), (0.7, 0.2), (0.7, 0.8), (0.35, 0.8)),
                **LEGACY_CROSSING_KWARGS,
            )
            self.assertEqual(len(result["incidents"]), 1)

    def test_crossing_reports_confirmed_track_in_diagnostic_callback(self):
        with tempfile.TemporaryDirectory() as folder:
            diagnostics = []
            result = process_video(
                self.make_video(folder),
                HORIZONTAL_BOUNDARY,
                DANGER_SIDE,
                output_dir=Path(folder) / "output",
                detector=SequenceDetector([40, 45, 55, 60]),
                water_region=FULL_FRAME_WATER,
                diagnostic_callback=lambda frame, counts: diagnostics.append(counts),
                **LEGACY_CROSSING_KWARGS,
            )
            self.assertEqual(len(result["incidents"]), 1)
            self.assertTrue(
                any(7 in item["confirmed_crossing_track_ids"] for item in diagnostics)
            )

    def test_horizontal_crossing_scales_with_video_resolution(self):
        future = Future()
        future.set_result(True)
        with tempfile.TemporaryDirectory() as folder, patch(
            "ocean_rescue.pipeline._NOTIFICATION_POOL.submit",
            return_value=future,
        ) as submit, patch.dict(
            os.environ,
            {
                "TELEGRAM_BOT_TOKEN": "123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdef",
                "TELEGRAM_CHAT_ID": "-1001234567890",
            },
        ):
            result = process_video(
                self.make_video(folder, size=(320, 180)),
                HORIZONTAL_BOUNDARY,
                DANGER_SIDE,
                output_dir=Path(folder) / "output",
                detector=SequenceDetector([40, 85, 95, 120]),
                water_region=FULL_FRAME_WATER,
                **LEGACY_CROSSING_KWARGS,
            )
            self.assertEqual(len(result["incidents"]), 1)
            self.assertEqual(result["incidents"][0]["frame_number"], 3)
            self.assertEqual(submit.call_count, 1)

    # --- New tests for consecutive frames, gap handling, and track re-association ---

    def test_crossing_requires_min_consecutive_frames_in_pipeline(self):
        """Pipeline respects min_consecutive_frames parameter."""
        # With min_consecutive_frames=3, need 3 danger frames to alert
        # Sequence: safe(20), safe(30), danger(55), danger(65), danger(75), danger(85)
        # Frames 0-1: safe, Frames 2-5: danger (4 danger frames)
        # Alert should fire on frame 4 (3rd danger frame)
        future = Future()
        future.set_result(True)
        with tempfile.TemporaryDirectory() as folder, patch(
            "ocean_rescue.pipeline._NOTIFICATION_POOL.submit",
            return_value=future,
        ) as submit, patch.dict(
            os.environ,
            {
                "TELEGRAM_BOT_TOKEN": "123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdef",
                "TELEGRAM_CHAT_ID": "-1001234567890",
            },
        ):
            video = self.make_video(folder, size=(100, 100))
            # Need more frames for the test
            class SixFrameDetector:
                def __init__(self):
                    self.y_positions = iter([20, 30, 55, 65, 75, 85])

                def track(self, frame):
                    y = next(self.y_positions)
                    return [{
                        "track_id": 7,
                        "confidence": 0.9,
                        "box": (35, y - 12, 65, y + 13),
                        "point": (50, y),
                    }]

            # Make a 6-frame video
            path = Path(folder) / "input.mp4"
            writer = cv2.VideoWriter(
                str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (100, 100)
            )
            for _ in range(6):
                writer.write(np.zeros((100, 100, 3), dtype=np.uint8))
            writer.release()

            result = process_video(
                path,
                HORIZONTAL_BOUNDARY,
                DANGER_SIDE,
                output_dir=Path(folder) / "output",
                detector=SixFrameDetector(),
                water_region=FULL_FRAME_WATER,
                min_consecutive_frames=3,
                max_gap_frames=3,
            )
            # Should have exactly 1 incident (fires on 3rd consecutive danger frame)
            self.assertEqual(len(result["incidents"]), 1)
            # Incident should be on frame 5 (1-indexed frame_number, 3rd danger frame)
            self.assertEqual(result["incidents"][0]["frame_number"], 5)

    def test_short_gap_tolerated_in_pipeline(self):
        """Short detection gaps don't reset the danger streak."""
        # Sequence with a gap: safe, danger, danger, (gap), danger -> should alert
        future = Future()
        future.set_result(True)
        with tempfile.TemporaryDirectory() as folder, patch(
            "ocean_rescue.pipeline._NOTIFICATION_POOL.submit",
            return_value=future,
        ) as submit, patch.dict(
            os.environ,
            {
                "TELEGRAM_BOT_TOKEN": "123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdef",
                "TELEGRAM_CHAT_ID": "-1001234567890",
            },
        ):
            video = self.make_video(folder, size=(100, 100))
            class GapDetector:
                def __init__(self):
                    # Frame 0: safe, 1: danger, 2: danger, 3: NO DETECTION, 4: danger
                    self.y_positions = iter([20, 55, 65, None, 75])

                def track(self, frame):
                    y = next(self.y_positions)
                    if y is None:
                        return []  # Simulate detection gap
                    return [{
                        "track_id": 7,
                        "confidence": 0.9,
                        "box": (35, y - 12, 65, y + 13),
                        "point": (50, y),
                    }]

            # Make a 5-frame video
            path = Path(folder) / "input.mp4"
            writer = cv2.VideoWriter(
                str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (100, 100)
            )
            for _ in range(5):
                writer.write(np.zeros((100, 100, 3), dtype=np.uint8))
            writer.release()

            result = process_video(
                path,
                HORIZONTAL_BOUNDARY,
                DANGER_SIDE,
                output_dir=Path(folder) / "output",
                detector=GapDetector(),
                water_region=FULL_FRAME_WATER,
                min_consecutive_frames=3,
                max_gap_frames=2,  # Gap of 1 frame should be tolerated
            )
            # Should still alert because gap is within max_gap_frames
            self.assertEqual(len(result["incidents"]), 1)

    def test_long_gap_resets_streak_in_pipeline(self):
        """Long detection gaps reset the danger streak."""
        future = Future()
        future.set_result(True)
        with tempfile.TemporaryDirectory() as folder, patch(
            "ocean_rescue.pipeline._NOTIFICATION_POOL.submit",
            return_value=future,
        ) as submit, patch.dict(
            os.environ,
            {
                "TELEGRAM_BOT_TOKEN": "123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdef",
                "TELEGRAM_CHAT_ID": "-1001234567890",
            },
        ):
            video = self.make_video(folder, size=(100, 100))
            class LongGapDetector:
                def __init__(self):
                    # Frame 0: safe, 1: danger, 2: danger, 3: NO DETECTION, 4: NO DETECTION, 5: NO DETECTION, 6: danger
                    self.y_positions = iter([20, 55, 65, None, None, None, 75])

                def track(self, frame):
                    y = next(self.y_positions)
                    if y is None:
                        return []
                    return [{
                        "track_id": 7,
                        "confidence": 0.9,
                        "box": (35, y - 12, 65, y + 13),
                        "point": (50, y),
                    }]

            # Make a 7-frame video
            path = Path(folder) / "input.mp4"
            writer = cv2.VideoWriter(
                str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (100, 100)
            )
            for _ in range(7):
                writer.write(np.zeros((100, 100, 3), dtype=np.uint8))
            writer.release()

            result = process_video(
                path,
                HORIZONTAL_BOUNDARY,
                DANGER_SIDE,
                output_dir=Path(folder) / "output",
                detector=LongGapDetector(),
                water_region=FULL_FRAME_WATER,
                min_consecutive_frames=3,
                max_gap_frames=2,  # Gap of 3 frames exceeds max_gap_frames
            )
            # Should NOT alert because gap exceeds max_gap_frames, streak resets
            self.assertEqual(len(result["incidents"]), 0)

    def test_track_reassociation_in_pipeline(self):
        """Track ID flip mid-swim still triggers alert via re-association."""
        future = Future()
        future.set_result(True)
        with tempfile.TemporaryDirectory() as folder, patch(
            "ocean_rescue.pipeline._NOTIFICATION_POOL.submit",
            return_value=future,
        ) as submit, patch.dict(
            os.environ,
            {
                "TELEGRAM_BOT_TOKEN": "123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdef",
                "TELEGRAM_CHAT_ID": "-1001234567890",
            },
        ):
            video = self.make_video(folder, size=(100, 100))
            class ReassocDetector:
                def __init__(self):
                    # Track 1: frames 0-2 (safe, danger, danger), then disappears
                    # Track 2: frames 3-4 (danger, danger) appears nearby
                    self.frame = 0

                def track(self, frame):
                    self.frame += 1
                    if self.frame <= 3:
                        # Track 1
                        y = [20, 55, 65][self.frame - 1]
                        return [{
                            "track_id": 1,
                            "confidence": 0.9,
                            "box": (35, y - 12, 65, y + 13),
                            "point": (50, y),
                        }]
                    else:
                        # Track 2 (new ID, same position)
                        y = [75, 85][self.frame - 4]
                        return [{
                            "track_id": 2,
                            "confidence": 0.9,
                            "box": (35, y - 12, 65, y + 13),
                            "point": (50, y),
                        }]

            # Make a 5-frame video
            path = Path(folder) / "input.mp4"
            writer = cv2.VideoWriter(
                str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (100, 100)
            )
            for _ in range(5):
                writer.write(np.zeros((100, 100, 3), dtype=np.uint8))
            writer.release()

            result = process_video(
                path,
                HORIZONTAL_BOUNDARY,
                DANGER_SIDE,
                output_dir=Path(folder) / "output",
                detector=ReassocDetector(),
                water_region=FULL_FRAME_WATER,
                min_consecutive_frames=3,
                max_gap_frames=3,
            )
            # Should alert on track 2 (re-associated from track 1)
            self.assertEqual(len(result["incidents"]), 1)
            self.assertEqual(result["incidents"][0]["track_id"], "2")

    def test_vertical_boundary_crossing_right_to_left(self):
        """Vertical boundary at 40% width, danger_side='lower' (left is danger),
        swimmer crosses right-to-left -> exactly one alert."""
        future = Future()
        future.set_result(True)
        with tempfile.TemporaryDirectory() as folder, patch(
            "ocean_rescue.pipeline._NOTIFICATION_POOL.submit",
            return_value=future,
        ) as submit, patch.dict(
            os.environ,
            {
                "TELEGRAM_BOT_TOKEN": "123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdef",
                "TELEGRAM_CHAT_ID": "-1001234567890",
            },
        ):
            # Vertical boundary at x=40 (40% of 100px width)
            VERTICAL_BOUNDARY = ((0.4, 0.0), (0.4, 1.0))
            # danger_side="lower" -> left side (x < 40) is danger
            # Swimmer moves right-to-left: x=80, 70, 60, 50, 45, 35, 25, 15, 10
            class VerticalCrossingDetector:
                def __init__(self):
                    # Frames 0-4: safe (x > 40), Frames 5-8: danger (x < 40)
                    self.x_positions = iter([80, 70, 60, 50, 45, 35, 25, 15, 10])

                def track(self, frame):
                    x = next(self.x_positions)
                    return [{
                        "track_id": 7,
                        "confidence": 0.9,
                        "box": (x - 5, 40, x + 5, 60),
                        "point": (x, 50),
                    }]

            # Make a 9-frame video
            path = Path(folder) / "input.mp4"
            writer = cv2.VideoWriter(
                str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (100, 100)
            )
            for _ in range(9):
                writer.write(np.zeros((100, 100, 3), dtype=np.uint8))
            writer.release()

            result = process_video(
                path,
                VERTICAL_BOUNDARY,
                "lower",  # left side is danger
                output_dir=Path(folder) / "output",
                detector=VerticalCrossingDetector(),
                water_region=FULL_FRAME_WATER,
                min_consecutive_frames=3,
                max_gap_frames=3,
            )
            # Exactly one crossing alert when swimmer enters danger zone (x < 40)
            self.assertEqual(len(result["incidents"]), 1)
            # Should be on frame where 3rd consecutive danger frame occurs (frame 8: x=15)
            self.assertEqual(result["incidents"][0]["frame_number"], 8)

    def test_angled_boundary_crossing(self):
        """Angled boundary (diagonal line) works correctly."""
        future = Future()
        future.set_result(True)
        with tempfile.TemporaryDirectory() as folder, patch(
            "ocean_rescue.pipeline._NOTIFICATION_POOL.submit",
            return_value=future,
        ) as submit, patch.dict(
            os.environ,
            {
                "TELEGRAM_BOT_TOKEN": "123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdef",
                "TELEGRAM_CHAT_ID": "-1001234567890",
            },
        ):
            # Diagonal boundary from top-left to bottom-right
            # Points below the line (toward bottom-right) are "danger" with danger_side="lower"
            ANGLED_BOUNDARY = ((0.0, 0.0), (1.0, 1.0))
            # Swimmer moves from top-right (safe) to bottom-left (danger)
            class AngledCrossingDetector:
                def __init__(self):
                    # Points: (80, 20) safe, (70, 30) safe, (60, 40) on line/deadband,
                    # (50, 50) on line/deadband, (40, 60) danger, (30, 70) danger, (20, 80) danger
                    self.positions = iter([(80, 20), (70, 30), (60, 40), (50, 50), (40, 60), (30, 70), (20, 80)])

                def track(self, frame):
                    x, y = next(self.positions)
                    return [{
                        "track_id": 7,
                        "confidence": 0.9,
                        "box": (x - 5, y - 10, x + 5, y + 10),
                        "point": (x, y),
                    }]

            # Make a 7-frame video
            path = Path(folder) / "input.mp4"
            writer = cv2.VideoWriter(
                str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (100, 100)
            )
            for _ in range(7):
                writer.write(np.zeros((100, 100, 3), dtype=np.uint8))
            writer.release()

            result = process_video(
                path,
                ANGLED_BOUNDARY,
                "lower",  # below diagonal is danger
                output_dir=Path(folder) / "output",
                detector=AngledCrossingDetector(),
                water_region=FULL_FRAME_WATER,
                min_consecutive_frames=3,
                max_gap_frames=3,
            )
            # Should alert once when crossing into danger zone (3rd danger frame at frame 7)
            self.assertEqual(len(result["incidents"]), 1)
            self.assertEqual(result["incidents"][0]["frame_number"], 7)


if __name__ == "__main__":
    unittest.main()