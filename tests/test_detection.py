import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from ocean_rescue.detection import SwimmerDetector


class FakeBox:
    def __init__(self, class_id, confidence, track_id, coords):
        self.cls = SimpleNamespace(item=lambda: class_id)
        self.conf = SimpleNamespace(item=lambda: confidence)
        self.id = None if track_id is None else SimpleNamespace(item=lambda: track_id)
        self.xyxy = [SimpleNamespace(tolist=lambda: coords)]


class DetectorDiagnosticsTests(unittest.TestCase):
    def test_counts_raw_confidence_filtered_and_tracked_person_boxes(self):
        detector = SwimmerDetector.__new__(SwimmerDetector)
        track = Mock(
            return_value=[
                SimpleNamespace(
                    boxes=[
                        FakeBox(0, 0.12, 4, [1, 2, 20, 30]),
                        FakeBox(0, 0.35, 5, [20, 2, 40, 30]),
                        FakeBox(0, 0.40, None, [40, 2, 60, 30]),
                        FakeBox(1, 0.90, 6, [60, 2, 80, 30]),
                    ]
                )
            ]
        )
        detector.model = SimpleNamespace(track=track)
        detector.person_class_id = 0
        detector.confidence = 0.20
        detector.device = "cpu"
        with patch("ocean_rescue.detection.Path.with_name", return_value="bytetrack.yaml"):
            detections = detector.track(object())
        self.assertEqual(len(detector.last_raw_detections), 3)
        self.assertEqual(detector.last_stats["raw_person_detections"], 3)
        self.assertEqual(detector.last_stats["valid_bounding_boxes"], 3)
        self.assertEqual(detector.last_stats["invalid_bounding_boxes"], 0)
        self.assertEqual(detector.last_stats["confidence_filtered_detections"], 2)
        self.assertEqual(detector.last_stats["tracked_detections"], 1)
        self.assertEqual([item["track_id"] for item in detections], [5])
        self.assertEqual(track.call_args.kwargs["classes"], [0])
        self.assertEqual(track.call_args.kwargs["conf"], 0.001)

    def test_invalid_person_boxes_are_counted_and_not_passed_on(self):
        detector = SwimmerDetector.__new__(SwimmerDetector)
        detector.model = SimpleNamespace(
            track=Mock(
                return_value=[
                    SimpleNamespace(
                        boxes=[
                            FakeBox(0, 0.9, 7, [20, 10, 10, 30]),
                            FakeBox(0, 0.9, 8, [1, 2, float("nan"), 30]),
                            FakeBox(0, 0.9, 9, [1, 2, 20, 30]),
                        ]
                    )
                ]
            )
        )
        detector.person_class_id = 0
        detector.confidence = 0.2
        detector.device = "cpu"
        with patch("ocean_rescue.detection.Path.with_name", return_value="bytetrack.yaml"):
            detections = detector.track(object())
        self.assertEqual([item["track_id"] for item in detections], [9])
        self.assertEqual(detector.last_stats["raw_person_detections"], 3)
        self.assertEqual(detector.last_stats["valid_bounding_boxes"], 1)
        self.assertEqual(detector.last_stats["invalid_bounding_boxes"], 2)
        self.assertEqual(detector.last_stats["confidence_filtered_detections"], 1)


if __name__ == "__main__":
    unittest.main()
