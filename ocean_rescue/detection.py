from __future__ import annotations

import logging
import math
import os
from pathlib import Path
from typing import Any


_LOGGER = logging.getLogger(__name__)


class SwimmerDetector:
    """YOLO person detector with persistent ByteTrack object tracking."""

    def __init__(self, model_path: str | None = None, confidence: float = 0.15) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as error:
            raise RuntimeError(
                "Ultralytics is missing. Install the project requirements first."
            ) from error

        local_weights = Path(__file__).resolve().parent.parent / "yolo11n.pt"
        selected_model = (
            model_path
            or os.getenv("OCEAN_YOLO_MODEL")
            or (str(local_weights) if local_weights.is_file() else "yolo11n.pt")
        )
        if (
            selected_model.lower().endswith((".pt", ".onnx", ".engine"))
            and not os.path.isfile(selected_model)
            and not os.path.basename(selected_model).startswith("yolo")
        ):
            raise FileNotFoundError(f"YOLO model file not found: {selected_model}")
        self.model = YOLO(selected_model)
        self.confidence = confidence
        self.person_class_id = 0
        self.person_class_name = self.model.names.get(0, "unknown")
        self.last_raw_detections: list[dict[str, Any]] = []
        self.last_stats = {
            "raw_person_detections": 0,
            "valid_bounding_boxes": 0,
            "invalid_bounding_boxes": 0,
            "confidence_filtered_detections": 0,
            "untracked_confidence_detections": 0,
            "tracked_detections": 0,
            "max_person_confidence": 0.0,
        }
        try:
            import torch

            self.device = "0" if torch.cuda.is_available() else "cpu"
        except ImportError:
            self.device = "cpu"
        _LOGGER.info(
            "YOLO initialized: model=%s, person_class=%s (%s), confidence=%.3f, "
            "inference_confidence=0.001, device=%s",
            selected_model,
            self.person_class_id,
            self.person_class_name,
            self.confidence,
            self.device,
        )

    def track(self, frame: Any) -> list[dict[str, Any]]:
        results = self.model.track(
            source=frame,
            persist=True,
            tracker=str(Path(__file__).with_name("bytetrack.yaml")),
            classes=[0],
            # Retain low-confidence candidates for diagnostics and tracking; the
            # configured confidence threshold is applied explicitly below.
            conf=0.001,
            device=self.device,
            verbose=False,
        )
        raw_detections: list[dict[str, Any]] = []
        detections: list[dict[str, Any]] = []
        raw_person_count = 0
        valid_box_count = 0
        invalid_box_count = 0
        confidence_count = 0
        untracked_confidence_count = 0
        max_person_confidence = 0.0
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for box in boxes:
                class_id = int(box.cls.item()) if box.cls is not None else -1
                if class_id != self.person_class_id:
                    continue
                raw_person_count += 1
                try:
                    coordinates = tuple(
                        float(value) for value in box.xyxy[0].tolist()
                    )
                except (AttributeError, IndexError, TypeError, ValueError):
                    invalid_box_count += 1
                    continue
                if (
                    len(coordinates) != 4
                    or not all(math.isfinite(value) for value in coordinates)
                    or coordinates[2] <= coordinates[0]
                    or coordinates[3] <= coordinates[1]
                ):
                    invalid_box_count += 1
                    continue
                x1, y1, x2, y2 = coordinates
                valid_box_count += 1
                confidence = float(box.conf.item())
                max_person_confidence = max(max_person_confidence, confidence)
                track_id = int(box.id.item()) if box.id is not None else None
                item = {
                    "track_id": track_id,
                    "confidence": confidence,
                    "box": (x1, y1, x2, y2),
                    "point": ((x1 + x2) / 2.0, y2),
                    "center_point": ((x1 + x2) / 2.0, (y1 + y2) / 2.0),
                }
                raw_detections.append(item)
                if confidence < self.confidence:
                    continue
                confidence_count += 1
                if track_id is not None:
                    detections.append(item)
                else:
                    untracked_confidence_count += 1
        self.last_raw_detections = raw_detections
        self.last_stats = {
            "raw_person_detections": raw_person_count,
            "valid_bounding_boxes": valid_box_count,
            "invalid_bounding_boxes": invalid_box_count,
            "confidence_filtered_detections": confidence_count,
            "untracked_confidence_detections": untracked_confidence_count,
            "tracked_detections": len(detections),
            "max_person_confidence": max_person_confidence,
        }
        return detections
