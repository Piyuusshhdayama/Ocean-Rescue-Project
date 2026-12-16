from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import logging
import os
from pathlib import Path
import threading
import time
from typing import Any
from urllib.parse import urlsplit

import cv2

from ocean_rescue.alerts import (
    crop_person_image,
    queue_telegram_alert,
    save_incident,
)
from ocean_rescue.crossing import BoundaryMonitor, Point
from ocean_rescue.detection import SwimmerDetector
from ocean_rescue.overlay import (
    PersonNumbering,
    draw_danger_alert,
    draw_detections,
    draw_water_region,
    draw_zone_overlay,
)
from ocean_rescue.siren import local_siren
from ocean_rescue.water import (
    WaterRegion,
    select_eligible_detections,
)


_NOTIFICATION_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="rescue-alert")
_CAMERA_WIDTH = 640
_CAMERA_HEIGHT = 480
_CAPTURE_FAILURE_LIMIT = 20
_ACTIVE_CAMERA_LOCK = threading.Lock()
_SESSION_HEARTBEAT_TIMEOUT = 5.0
_LOGGER = logging.getLogger(__name__)


def _preview_handler(monitor: "LiveMonitor") -> type[BaseHTTPRequestHandler]:
    class PreviewHandler(BaseHTTPRequestHandler):
        server_version = "OceanRescuePreview/1.0"

        def do_GET(self) -> None:
            if self.path not in {"/", "/inference"}:
                self.send_error(404)
                return
            inference_preview = self.path == "/inference"
            self.send_response(200)
            self.send_header(
                "Content-Type", "multipart/x-mixed-replace; boundary=frame"
            )
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.end_headers()

            try:
                sequence = 0
                while not monitor._stop_event.is_set():
                    preview = (
                        monitor.next_inference_preview(sequence)
                        if inference_preview
                        else monitor.next_preview(sequence)
                    )
                    if preview is None:
                        continue
                    frame, sequence, captured_at = preview
                    ok, encoded = cv2.imencode(
                        ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80]
                    )
                    if not ok:
                        with monitor._condition:
                            monitor._error = "OpenCV could not encode the live preview."
                            monitor._condition.notify_all()
                        return
                    payload = encoded.tobytes()
                    self.wfile.write(
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        + f"Content-Length: {len(payload)}\r\n\r\n".encode("ascii")
                        + payload
                        + b"\r\n"
                    )
                    self.wfile.flush()
                    if not inference_preview:
                        monitor.record_preview_delivery(captured_at)
            except (BrokenPipeError, ConnectionResetError, OSError):
                return

        def log_message(self, format: str, *args: Any) -> None:
            return

    return PreviewHandler


def _validate_cctv_url(source: str) -> None:
    try:
        parsed = urlsplit(source)
        hostname = parsed.hostname
    except ValueError:
        hostname = None
        parsed = None
    if (
        parsed is None
        or parsed.scheme.lower() not in {"rtsp", "rtsps", "http", "https"}
        or not hostname
    ):
        raise RuntimeError(
            "CCTV URL must use rtsp://, rtsps://, http://, or https:// and include a host."
        )


def open_camera_source(source: int | str) -> cv2.VideoCapture:
    """Open a webcam at 640x480 or a validated, authorized IP camera stream."""
    if isinstance(source, str):
        _validate_cctv_url(source)
    try:
        if isinstance(source, str):
            capture = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
        else:
            capture = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        opened = capture.isOpened()
    except (cv2.error, OSError):
        if "capture" in locals():
            capture.release()
        if isinstance(source, str):
            raise RuntimeError(
                "Unable to connect to the CCTV/IP stream. Check the URL, credentials, "
                "network, and camera availability."
            ) from None
        raise RuntimeError(f"Unable to open webcam index {source}.") from None
    if not opened:
        capture.release()
        if isinstance(source, str):
            raise RuntimeError(
                "Unable to connect to the CCTV/IP stream. Check the URL, credentials, "
                "network, and camera availability."
            )
        raise RuntimeError(f"Unable to open webcam index {source}.")

    try:
        if not isinstance(source, str):
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, _CAMERA_WIDTH)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, _CAMERA_HEIGHT)
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except cv2.error:
        capture.release()
        raise RuntimeError("The camera backend rejected capture settings.") from None
    return capture


class LiveMonitor:
    def __init__(
        self,
        source: int | str,
        camera_id: str,
        boundary: tuple[Point, Point],
        danger_side: str,
        output_dir: str | Path,
        confidence: float = 0.15,
        cooldown_seconds: float = 30.0,
        detector: Any | None = None,
        water_region: WaterRegion | None = None,
        telegram_token: str | None = None,
        telegram_chat_id: str | None = None,
        min_consecutive_frames: int = 5,
        max_gap_frames: int = 3,
    ) -> None:
        local_siren.stop()
        self.source = source
        self.camera_id = camera_id
        self.boundary = boundary
        self.danger_side = danger_side
        self.water_region = water_region
        self.output_dir = Path(output_dir)
        self.telegram_token = (
            os.getenv("TELEGRAM_BOT_TOKEN", "")
            if telegram_token is None
            else telegram_token
        )
        self.telegram_chat_id = (
            os.getenv("TELEGRAM_CHAT_ID", "")
            if telegram_chat_id is None
            else telegram_chat_id
        )
        self._close_lock = threading.Lock()
        if not _ACTIVE_CAMERA_LOCK.acquire(blocking=False):
            raise RuntimeError(
                "Another dashboard session is using the camera. Stop that monitor first."
            )
        self._owns_camera_lock = True
        try:
            self.capture = open_camera_source(source)
        except Exception:
            self._release_camera_lock()
            raise
        try:
            self.detector = detector or SwimmerDetector(confidence=confidence)
        except Exception:
            self.capture.release()
            self._release_camera_lock()
            raise

        self.monitor: BoundaryMonitor | None = None
        self.cooldown_seconds = cooldown_seconds
        # Use lower default for live mode to reduce alert latency
        # (3 frames at 30fps = 0.1s delay vs 5 frames = 0.17s)
        self.min_consecutive_frames = min_consecutive_frames
        self.max_gap_frames = max_gap_frames
        self.frame_number = 0
        self.detections_seen = 0
        self._latest_detection_counts = {
            "raw_person_detections": 0,
            "valid_bounding_boxes": 0,
            "invalid_bounding_boxes": 0,
            "confidence_filtered_detections": 0,
            "tracked_detections": 0,
            "water_eligible_tracks": 0,
            "safe_zone_tracks": 0,
            "danger_zone_tracks": 0,
            "deadband_tracks": 0,
            "confirmed_crossings_this_frame": 0,
            "confirmed_crossings_total": 0,
            "active_track_ids": [],
            "frame_dimensions": (0, 0),
        }
        self._last_diagnostic_log = 0.0
        self.incidents: list[dict[str, Any]] = []
        self._numbering = PersonNumbering()
        self.device = getattr(self.detector, "device", "injected detector")

        self._condition = threading.Condition()
        self._stop_event = threading.Event()
        self._closed = False
        self._last_heartbeat = time.monotonic()
        self._error: str | None = None
        self._latest_frame: Any | None = None
        self._latest_frame_time = 0.0
        self._capture_sequence = 0
        self._capture_times: deque[float] = deque(maxlen=60)
        self._inference_times: deque[float] = deque(maxlen=60)
        self._inference_latencies: deque[float] = deque(maxlen=30)
        self._preview_times: deque[float] = deque(maxlen=60)
        self._preview_latencies: deque[float] = deque(maxlen=30)
        self._inference_frame: Any | None = None
        self._inference_detections: list[dict[str, Any]] = []
        self._inference_frame_time = 0.0
        self._inference_sequence = 0
        self._capture_thread = threading.Thread(
            target=self._capture_loop, name="ocean-camera-capture", daemon=True
        )
        self._inference_thread = threading.Thread(
            target=self._inference_loop, name="ocean-yolo-inference", daemon=True
        )
        try:
            self._capture_thread.start()
            if not self._wait_for_first_frame(timeout=5.0):
                error = self._error or "Camera did not provide a frame within five seconds."
                self.close()
                raise RuntimeError(error)
            self._inference_thread.start()
            self._preview_server = ThreadingHTTPServer(
                ("127.0.0.1", 0), _preview_handler(self)
            )
            self._preview_server.daemon_threads = True
            self.preview_url = f"http://127.0.0.1:{self._preview_server.server_port}/"
            self.inference_preview_url = (
                f"http://127.0.0.1:{self._preview_server.server_port}/inference"
            )
            self._preview_thread = threading.Thread(
                target=self._preview_server.serve_forever,
                name="ocean-live-preview",
                daemon=True,
            )
            self._preview_thread.start()
            self._watchdog_thread = threading.Thread(
                target=self._watchdog_loop,
                name="ocean-session-watchdog",
                daemon=True,
            )
            self._watchdog_thread.start()
        except Exception:
            self.close()
            raise

    def _wait_for_first_frame(self, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        with self._condition:
            while self._latest_frame is None and self._error is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._condition.wait(remaining)
            return self._latest_frame is not None

    def _capture_loop(self) -> None:
        consecutive_failures = 0
        while not self._stop_event.is_set():
            try:
                ok, frame = self.capture.read()
            except (cv2.error, OSError):
                with self._condition:
                    self._error = "Camera capture failed. Check the connection and stream permissions."
                    self._condition.notify_all()
                return

            if not ok or frame is None:
                consecutive_failures += 1
                if consecutive_failures >= _CAPTURE_FAILURE_LIMIT:
                    with self._condition:
                        self._error = (
                            "Camera stream stopped or could not read frames. "
                            "Check the camera connection and stream permissions."
                        )
                        self._condition.notify_all()
                    return
                self._stop_event.wait(0.05)
                continue

            consecutive_failures = 0
            captured_at = time.perf_counter()
            with self._condition:
                self._latest_frame = frame
                self._latest_frame_time = captured_at
                self._capture_sequence += 1
                self._capture_times.append(captured_at)
                self._condition.notify_all()

    def _inference_loop(self) -> None:
        last_sequence = 0
        while not self._stop_event.is_set():
            with self._condition:
                self._condition.wait_for(
                    lambda: self._stop_event.is_set()
                    or self._capture_sequence > last_sequence
                    or self._error is not None
                )
                if self._stop_event.is_set():
                    return
                if self._capture_sequence <= last_sequence:
                    if self._error is not None:
                        return
                    continue
                sequence = self._capture_sequence
                frame = self._latest_frame.copy()
                captured_at = self._latest_frame_time
            last_sequence = sequence

            try:
                inference_started = time.perf_counter()
                detections = self.detector.track(frame)
                inference_latency = time.perf_counter() - inference_started
                self.frame_number += 1
                height, width = frame.shape[:2]
                detector_stats = getattr(self.detector, "last_stats", {})
                water_detections, _ = select_eligible_detections(
                    detections, self.water_region, (width, height)
                )
                water_track_ids = {
                    detection["track_id"] for detection in water_detections
                }
                self.detections_seen += len(water_detections)
                start = (
                    self.boundary[0][0] * width,
                    self.boundary[0][1] * height,
                )
                end = (
                    self.boundary[1][0] * width,
                    self.boundary[1][1] * height,
                )
                if self.monitor is None:
                    self.monitor = BoundaryMonitor(
                        start,
                        end,
                        danger_side=self.danger_side,
                        cooldown_seconds=self.cooldown_seconds,
                        min_consecutive_frames=self.min_consecutive_frames,
                        max_gap_frames=self.max_gap_frames,
                    )

                safe_count = 0
                danger_count = 0
                deadband_count = 0
                confirmed_crossings = 0
                zones = {
                    detection["track_id"]: self.monitor.classify_zone(
                        detection["point"]
                    )
                    for detection in detections
                }
                display_detections = [
                    {
                        **detection,
                        "label": self._numbering.label(detection["track_id"]),
                        "zone": zones[detection["track_id"]],
                    }
                    for detection in water_detections
                ]
                for detection in detections:
                    zone = zones[detection["track_id"]]
                    if zone == "safe":
                        safe_count += 1
                    elif zone == "danger":
                        danger_count += 1
                    else:
                        deadband_count += 1
                    crossing = self.monitor.update(
                        detection["track_id"],
                        detection["point"],
                        timestamp=captured_at,
                    )
                    if crossing and detection["track_id"] in water_track_ids:
                        confirmed_crossings += 1
                        _LOGGER.info(
                            "live confirmed water-eligible crossing camera=%s frame=%d track=%s",
                            self.camera_id,
                            self.frame_number,
                            crossing.track_id,
                        )
                        incident_frame = draw_zone_overlay(
                            frame.copy(), self.boundary, self.danger_side, "live monitoring"
                        )
                        incident_frame = draw_water_region(
                            incident_frame, self.water_region
                        )
                        draw_detections(incident_frame, display_detections)
                        self._record_crossing(
                            draw_danger_alert(incident_frame),
                            crossing.track_id,
                            detection["box"],
                            frame,
                        )

                latest_counts = {
                    "raw_person_detections": int(
                        detector_stats.get("raw_person_detections", len(detections))
                    ),
                    "valid_bounding_boxes": int(
                        detector_stats.get("valid_bounding_boxes", len(detections))
                    ),
                    "invalid_bounding_boxes": int(
                        detector_stats.get("invalid_bounding_boxes", 0)
                    ),
                    "confidence_filtered_detections": int(
                        detector_stats.get(
                            "confidence_filtered_detections", len(detections)
                        )
                    ),
                    "tracked_detections": len(detections),
                    "water_eligible_tracks": len(water_detections),
                    "safe_zone_tracks": safe_count,
                    "danger_zone_tracks": danger_count,
                    "deadband_tracks": deadband_count,
                    "confirmed_crossings_this_frame": confirmed_crossings,
                    "confirmed_crossings_total": len(self.incidents),
                    "active_track_ids": sorted(
                        {
                            detection["track_id"]
                            for detection in detections
                            if detection.get("track_id") is not None
                        },
                        key=str,
                    ),
                    "frame_dimensions": (width, height),
                }
                now = time.monotonic()
                if now - self._last_diagnostic_log >= 5.0:
                    _LOGGER.info(
                        "Live pipeline source=%s frame=%d captured=%d processed=%d "
                        "raw_person=%d valid_boxes=%d invalid_boxes=%d "
                        "confidence_passed=%d bytetrack_tracks=%d water_eligible=%d "
                        "safe=%d danger=%d deadband=%d crossings_frame=%d "
                        "crossings_total=%d frame_size=%dx%d water_polygon=%s",
                        self.camera_id,
                        self.frame_number,
                        self._capture_sequence,
                        sequence,
                        latest_counts["raw_person_detections"],
                        latest_counts["valid_bounding_boxes"],
                        latest_counts["invalid_bounding_boxes"],
                        latest_counts["confidence_filtered_detections"],
                        latest_counts["tracked_detections"],
                        latest_counts["water_eligible_tracks"],
                        safe_count,
                        danger_count,
                        deadband_count,
                        confirmed_crossings,
                        latest_counts["confirmed_crossings_total"],
                        width,
                        height,
                        self.water_region is not None,
                    )
                    self._last_diagnostic_log = now

                annotated = draw_zone_overlay(
                    frame.copy(), self.boundary, self.danger_side, "live monitoring"
                )
                annotated = draw_water_region(annotated, self.water_region)
                draw_detections(annotated, display_detections)
                completed = time.perf_counter()
                with self._condition:
                    self._latest_detection_counts = latest_counts
                    self._inference_frame = annotated
                    self._inference_detections = display_detections
                    self._inference_sequence = sequence
                    self._inference_frame_time = captured_at
                    self._inference_times.append(completed)
                    self._inference_latencies.append(inference_latency)
                    self._condition.notify_all()
            except Exception as error:
                with self._condition:
                    self._error = f"YOLO inference failed: {error}"
                    self._condition.notify_all()
                return

    def _watchdog_loop(self) -> None:
        while not self._stop_event.wait(1.0):
            if time.monotonic() - self._last_heartbeat > _SESSION_HEARTBEAT_TIMEOUT:
                with self._condition:
                    self._error = (
                        "Dashboard connection timed out; camera monitoring was stopped."
                    )
                    self._condition.notify_all()
                self.close()
                return

    def heartbeat(self) -> None:
        self._last_heartbeat = time.monotonic()

    def _release_camera_lock(self) -> None:
        if self._owns_camera_lock:
            self._owns_camera_lock = False
            _ACTIVE_CAMERA_LOCK.release()

    def preview(self) -> Any | None:
        """Return the newest camera image without overlays from older frames."""
        with self._condition:
            if self._latest_frame is None:
                return None
            frame = self._latest_frame.copy()

        frame = draw_zone_overlay(
            frame, self.boundary, self.danger_side, "live monitoring"
        )
        frame = draw_water_region(frame, self.water_region)
        return frame

    def next_inference_preview(
        self, after_sequence: int, timeout: float = 1.0
    ) -> tuple[Any, int, float] | None:
        """Return a new annotated inference frame with its matching capture time."""
        with self._condition:
            ready = self._condition.wait_for(
                lambda: self._stop_event.is_set()
                or self._inference_sequence > after_sequence,
                timeout=timeout,
            )
            if not ready or self._stop_event.is_set() or self._inference_frame is None:
                return None
            frame = self._inference_frame.copy()
            sequence = self._inference_sequence
            captured_at = self._inference_frame_time

        return frame, sequence, captured_at

    def next_preview(
        self, after_sequence: int, timeout: float = 1.0
    ) -> tuple[Any, int, float] | None:
        """Return the newest preview frame after a sequence without queuing frames."""
        with self._condition:
            ready = self._condition.wait_for(
                lambda: self._stop_event.is_set()
                or self._capture_sequence > after_sequence,
                timeout=timeout,
            )
            if not ready or self._stop_event.is_set():
                return None

            frame = self._latest_frame.copy()
            sequence = self._capture_sequence
            captured_at = self._latest_frame_time

        frame = draw_zone_overlay(
            frame, self.boundary, self.danger_side, "live monitoring"
        )
        frame = draw_water_region(frame, self.water_region)
        return frame, sequence, captured_at

    def record_preview_delivery(self, captured_at: float) -> None:
        delivered_at = time.perf_counter()
        with self._condition:
            self._preview_times.append(delivered_at)
            self._preview_latencies.append(max(0.0, delivered_at - captured_at))

    def metrics(self) -> dict[str, Any]:
        with self._condition:
            capture_times = list(self._capture_times)
            inference_times = list(self._inference_times)
            inference_latencies = list(self._inference_latencies)
            preview_times = list(self._preview_times)
            preview_latencies = list(self._preview_latencies)
            frame_age = (
                max(0.0, time.perf_counter() - self._latest_frame_time)
                if self._latest_frame_time
                else 0.0
            )
            inference_frame_age = (
                max(0.0, time.perf_counter() - self._inference_frame_time)
                if self._inference_frame_time
                else None
            )
            error = self._error
            captured_frames = self._capture_sequence
            processed_frames = self._inference_sequence
            frame_size = (
                (self._latest_frame.shape[1], self._latest_frame.shape[0])
                if self._latest_frame is not None
                else (0, 0)
            )
            detection_counts = dict(self._latest_detection_counts)

        def rate(times: list[float]) -> float:
            if len(times) < 2 or times[-1] <= times[0]:
                return 0.0
            return (len(times) - 1) / (times[-1] - times[0])

        return {
            "capture_fps": rate(capture_times),
            "preview_fps": rate(preview_times),
            "inference_fps": rate(inference_times),
            "inference_latency_ms": (
                sum(inference_latencies) / len(inference_latencies) * 1000
                if inference_latencies
                else 0.0
            ),
            "capture_to_preview_latency_ms": (
                sum(preview_latencies) / len(preview_latencies) * 1000
                if preview_latencies
                else 0.0
            ),
            "frame_age_ms": frame_age * 1000,
            "inference_frame_age_ms": (
                inference_frame_age * 1000
                if inference_frame_age is not None
                else None
            ),
            "captured_frames": captured_frames,
            "processed_frames": processed_frames,
            "frame_size": frame_size,
            "error": error,
            "device": self.device,
            "detection_counts": detection_counts,
        }

    def process_next_frame(self, timeout: float = 5.0) -> Any:
        """Wait for a new inference result and return its annotated preview."""
        with self._condition:
            target = self._inference_sequence + 1
            ready = self._condition.wait_for(
                lambda: self._inference_sequence >= target
                or self._error is not None
                or self._stop_event.is_set(),
                timeout=timeout,
            )
            if not ready:
                raise RuntimeError("Timed out waiting for the next inference result.")
            if self._error is not None:
                raise RuntimeError(self._error)
            if self._inference_frame is None:
                raise RuntimeError("No processed camera frame is available.")
            return self._inference_frame.copy()

    def _record_crossing(
        self, frame: Any, track_id: Any, box: Any = None, source_frame: Any = None
    ) -> None:
        person_crop = (
            crop_person_image(source_frame, box)
            if source_frame is not None and box is not None
            else None
        )
        incident = save_incident(
            self.output_dir,
            str(track_id),
            self.frame_number,
            0.0,
            person_crop if person_crop is not None else frame,
            camera_id=self.camera_id,
        )
        self.incidents.append(incident)
        local_siren.start()
        _LOGGER.info(
            "live incident created timestamp=%s camera=%s track=%s",
            incident["timestamp_utc"],
            self.camera_id,
            track_id,
        )
        message = (
            "OCEAN RESCUE — DANGER ZONE ENTRY\n"
            f"Camera: {self.camera_id}\n"
            f"Incident timestamp: {incident['timestamp_utc']}\n"
            f"Tracking ID: {track_id}\n"
            "A tracked person crossed from the safe zone into the danger zone."
        )
        queue_telegram_alert(
            _NOTIFICATION_POOL,
            self.output_dir,
            incident,
            self.telegram_token,
            self.telegram_chat_id,
            message,
            str(incident["snapshot"]),
            _LOGGER,
            "Live",
        )

    def close(self) -> None:
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
            self._stop_event.set()
            with self._condition:
                self._condition.notify_all()
            current = threading.current_thread()
            try:
                preview_server = getattr(self, "_preview_server", None)
                preview_thread = getattr(self, "_preview_thread", None)
                if preview_server is not None:
                    if preview_thread is not None and preview_thread.is_alive():
                        preview_server.shutdown()
                    preview_server.server_close()
                # Join capture/inference threads before releasing the capture,
                # so OpenCV is never released while another thread is reading.
                for thread in (self._capture_thread, self._inference_thread):
                    if thread.is_alive() and thread is not current:
                        thread.join(timeout=2.0)
                if preview_thread is not None and preview_thread is not current:
                    preview_thread.join(timeout=2.0)
                watchdog_thread = getattr(self, "_watchdog_thread", None)
                if watchdog_thread is not None and watchdog_thread is not current:
                    watchdog_thread.join(timeout=2.0)
                self.capture.release()
            finally:
                self._release_camera_lock()
