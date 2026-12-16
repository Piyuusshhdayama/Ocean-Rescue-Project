from __future__ import annotations

import os
import logging
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable
from datetime import datetime, timezone
import time

import cv2

from ocean_rescue.alerts import (
    crop_person_image,
    queue_telegram_alert,
    save_incident,
    update_telegram_status,
)
from ocean_rescue.crossing import BoundaryMonitor, Point
from ocean_rescue.detection import SwimmerDetector
from ocean_rescue.overlay import (
    PersonNumbering,
    draw_danger_alert,
    draw_detections,
    draw_raw_detections,
    draw_water_region,
    draw_zone_overlay,
)
from ocean_rescue.siren import local_siren
from ocean_rescue.water import (
    WaterRegion,
    select_eligible_detections,
)


_NOTIFICATION_POOL = ThreadPoolExecutor(
    max_workers=2, thread_name_prefix="rescue-alert"
)
_LOGGER = logging.getLogger(__name__)
_LOGGER.setLevel(logging.INFO)


def process_video(
    video_path: str | Path,
    boundary: tuple[Point, Point],
    danger_side: str,
    output_dir: str | Path = "data",
    confidence: float = 0.15,
    frame_stride: int = 1,
    max_frames: int = 0,
    progress: Callable[[int, int], None] | None = None,
    detector: Any | None = None,
    simulated: bool = False,
    demo_mode: bool = False,
    siren_for_simulated: bool = False,
    cooldown_seconds: float = 30.0,
    camera_id: str = "uploaded-video",
    water_region: WaterRegion | None = None,
    frame_callback: Callable[[Any, int, int, float], None] | None = None,
    diagnostic_callback: Callable[[Any, dict[str, int]], None] | None = None,
    telegram_token: str | None = None,
    telegram_chat_id: str | None = None,
    min_consecutive_frames: int = 5,
    max_gap_frames: int = 3,
) -> dict[str, Any]:
    local_siren.stop()
    telegram_token = (
        os.getenv("TELEGRAM_BOT_TOKEN", "")
        if telegram_token is None
        else telegram_token
    )
    telegram_chat_id = (
        os.getenv("TELEGRAM_CHAT_ID", "")
        if telegram_chat_id is None
        else telegram_chat_id
    )
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")
    if frame_stride < 1:
        raise ValueError("frame_stride must be at least 1.")
    if boundary[0] == boundary[1]:
        raise ValueError("Boundary endpoints must be different.")
    if danger_side not in {"upper", "lower"}:
        raise ValueError("danger_side must be 'upper' or 'lower'.")

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {path}")
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = capture.get(cv2.CAP_PROP_FPS) or 0.0
    try:
        detector = detector or (None if simulated else SwimmerDetector(confidence=confidence))
    except (RuntimeError, FileNotFoundError, OSError):
        capture.release()
        raise
    incidents: list[dict[str, Any]] = []
    detections_seen = 0
    raw_person_total = 0
    confidence_pass_total = 0
    tracked_total = 0
    frame_number = 0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    pixel_start = (boundary[0][0] * width, boundary[0][1] * height)
    pixel_end = (boundary[1][0] * width, boundary[1][1] * height)
    monitor = BoundaryMonitor(
        pixel_start,
        pixel_end,
        danger_side=danger_side,
        cooldown_seconds=cooldown_seconds,
        min_consecutive_frames=min_consecutive_frames,
        max_gap_frames=max_gap_frames,
    )
    output_path = Path(output_dir) / (
        f"processed_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')}.mp4"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps if fps else 24.0,
        (width, height),
    )
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"OpenCV could not create processed video: {output_path}")

    processing_started = time.perf_counter()
    last_ui_update = processing_started
    last_diagnostic_update = processing_started
    latest_frame = None
    numbering = PersonNumbering()

    def publish_progress(frame: Any, force: bool = False) -> None:
        nonlocal last_ui_update, last_diagnostic_update, latest_frame
        latest_frame = frame
        now = time.perf_counter()
        if not force and now - last_ui_update < 0.15:
            return
        processing_fps = frame_number / max(now - processing_started, 1e-9)
        if frame_callback:
            frame_callback(frame, frame_number, total, processing_fps)
        if progress:
            progress(frame_number, total)
        last_ui_update = now

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if max_frames and frame_number >= max_frames:
                break
            frame_number += 1
            source_frame = (
                frame.copy()
                if (frame_number - 1) % frame_stride == 0
                else None
            )
            if (frame_number - 1) % frame_stride:
                frame = draw_zone_overlay(
                    frame, boundary, danger_side, "processing video"
                )
                frame = draw_water_region(frame, water_region)
                writer.write(frame)
                publish_progress(frame)
                continue
            current_detections = []
            if simulated:
                # This marker is intentionally synthetic and always labelled in the UI.
                simulated_y = ((frame_number - 1) / max(total - 1, 1)) * height
                simulated_box = (
                    width * 0.475,
                    max(0, simulated_y - height * 0.15),
                    width * 0.525,
                    min(height - 1, simulated_y + height * 0.15),
                )
                current_detections = [{
                    "track_id": "SIM-1",
                    "confidence": 1.0,
                    "box": simulated_box,
                    "point": (width / 2, simulated_y),
                }]
            else:
                current_detections = detector.track(frame)

            detector_stats = getattr(detector, "last_stats", {})
            raw_detections = getattr(
                detector, "last_raw_detections", current_detections
            )
            frame_stats = {
                "frame_number": frame_number,
                "raw_person_detections": int(
                    detector_stats.get("raw_person_detections", len(raw_detections))
                ),
                "confidence_filtered_detections": int(
                    detector_stats.get(
                        "confidence_filtered_detections", len(current_detections)
                    )
                ),
                "tracked_detections": int(
                    detector_stats.get("tracked_detections", len(current_detections))
                ),
            }
            water_detections, water_decisions = select_eligible_detections(
                current_detections, water_region, (width, height)
            )
            frame_stats["water_region_detections"] = len(water_detections)
            frame_stats["active_track_ids"] = sorted({
                detection["track_id"]
                for detection in current_detections
                if detection.get("track_id") is not None
            }, key=str)
            frame_stats["water_eligible_track_ids"] = sorted({
                detection["track_id"] for detection in water_detections
            }, key=str)
            frame_stats["water_decisions"] = water_decisions
            frame_stats["frame_dimensions"] = (width, height)
            frame_stats["water_polygon_pixels"] = (
                [
                    (round(x * width), round(y * height))
                    for x, y in water_region
                ]
                if water_region
                else []
            )
            raw_person_total += frame_stats["raw_person_detections"]
            confidence_pass_total += frame_stats["confidence_filtered_detections"]
            tracked_total += frame_stats["tracked_detections"]
            detections_seen += len(water_detections)
            _LOGGER.info(
                "video frame=%d raw_person=%d confidence_pass=%d tracked=%d water_accepted=%d",
                frame_number,
                frame_stats["raw_person_detections"],
                frame_stats["confidence_filtered_detections"],
                frame_stats["tracked_detections"],
                frame_stats["water_region_detections"],
            )
            for decision in water_decisions:
                _LOGGER.debug(
                    "video frame=%d track=%s water=%s overlap=%.1f%% reason=%s",
                    frame_number,
                    decision["track_id"],
                    decision["accepted"],
                    decision["box_overlap_percent"],
                    decision["reason"],
                )
            frame = draw_zone_overlay(
                frame, boundary, danger_side, "processing video"
            )
            frame = draw_water_region(frame, water_region)
            labelled_detections = [
                {
                    **detection,
                    "label": numbering.label(detection["track_id"]),
                    "zone": monitor.classify_zone(detection["point"]),
                }
                for detection in water_detections
            ]
            frame = draw_detections(frame, labelled_detections, simulated=simulated)
            water_track_ids = {
                detection["track_id"] for detection in water_detections
            }
            confirmed_crossing_track_ids: list[int | str] = []

            # Track ID re-association: match lost tracks to new ones within distance/time
            current_track_ids = {item["track_id"] for item in current_detections}
            for lost_id in list(monitor._last_point.keys()):
                if lost_id in current_track_ids:
                    continue
                lost_point = monitor._last_point[lost_id]
                lost_frame = monitor._last_frame.get(lost_id, 0)
                # Look for a new track that appeared nearby
                for item in current_detections:
                    new_id = item["track_id"]
                    if new_id in monitor._states:
                        continue  # already known
                    dist = ((item["point"][0] - lost_point[0]) ** 2 + (item["point"][1] - lost_point[1]) ** 2) ** 0.5
                    frame_gap = frame_number - lost_frame
                    if dist <= 50.0 and 0 < frame_gap <= 5:
                        monitor.associate_track(lost_id, new_id, max_distance=50.0, max_frame_gap=5)
                        break

            for item in current_detections:
                video_seconds = (frame_number - 1) / fps if fps else (frame_number - 1) / 24.0
                crossing = monitor.update(
                    item["track_id"],
                    item["point"],
                    timestamp=video_seconds,
                    frame_number=frame_number,
                )
                if crossing and item["track_id"] in water_track_ids:
                    confirmed_crossing_track_ids.append(crossing.track_id)
                    _LOGGER.info(
                        "video confirmed water-eligible crossing frame=%d track=%s",
                        frame_number,
                        crossing.track_id,
                    )
                    person_crop = crop_person_image(source_frame, item["box"])
                    frame = draw_water_region(frame, water_region)
                    frame = draw_danger_alert(frame)
                    incident = save_incident(
                        Path(output_dir),
                        str(crossing.track_id),
                        frame_number,
                        video_seconds,
                        person_crop if person_crop is not None else frame,
                        simulated=simulated,
                        camera_id=camera_id,
                    )
                    incidents.append(incident)
                    _LOGGER.info(
                        "video incident created timestamp=%s track=%s",
                        incident["timestamp_utc"],
                        crossing.track_id,
                    )
                    # Both siren and Telegram require explicit opt-in for simulated events
                    allow_simulated_alerts = not simulated or siren_for_simulated
                    if allow_simulated_alerts:
                        local_siren.start()
                    if allow_simulated_alerts:
                        message = (
                            f"{'[SIMULATED] ' if simulated else ''}"
                            "OCEAN RESCUE — DANGER ZONE ENTRY\n"
                            f"Camera: {camera_id}\n"
                            f"Incident timestamp: {incident['timestamp_utc']}\n"
                            f"Tracking ID: {crossing.track_id}\n"
                            "A tracked person crossed from the safe zone into the danger zone."
                        )
                        queue_telegram_alert(
                            _NOTIFICATION_POOL,
                            Path(output_dir),
                            incident,
                            telegram_token,
                            telegram_chat_id,
                            message,
                            str(incident["snapshot"]),
                            _LOGGER,
                            "Uploaded-video",
                        )
                    else:
                        incident["telegram_status"] = "simulated — notifications disabled (opt-in required)"
                        update_telegram_status(
                            Path(output_dir),
                            str(incident["timestamp_utc"]),
                            str(incident["telegram_status"]),
                        )

            now = time.perf_counter()
            if diagnostic_callback and (
                now - last_diagnostic_update >= 0.15
                or frame_number == 1
                or confirmed_crossing_track_ids
            ):
                raw_frame = source_frame.copy()
                raw_frame = draw_zone_overlay(
                    raw_frame, boundary, danger_side, "raw YOLO person detections"
                )
                raw_frame = draw_water_region(raw_frame, water_region)
                raw_frame = draw_raw_detections(raw_frame, raw_detections)
                frame_stats["confirmed_crossing_track_ids"] = (
                    confirmed_crossing_track_ids
                )
                diagnostic_callback(raw_frame, frame_stats.copy())
                last_diagnostic_update = now

            writer.write(frame)
            publish_progress(frame)
    finally:
        capture.release()
        writer.release()
        local_siren.stop()

    if latest_frame is not None:
        publish_progress(latest_frame, force=True)
    processing_elapsed = time.perf_counter() - processing_started

    if frame_number == 0:
        output_path.unlink(missing_ok=True)
        raise RuntimeError(f"No readable frames were found in video: {path}")
    if not output_path.is_file() or output_path.stat().st_size == 0:
        raise RuntimeError(f"Processed video was not written correctly: {output_path}")
    verification = cv2.VideoCapture(str(output_path))
    try:
        if not verification.isOpened() or not verification.read()[0]:
            raise RuntimeError(f"Processed video cannot be reopened: {output_path}")
    finally:
        verification.release()
    playback_path = output_path
    playback_message = "Using verified OpenCV MP4 output."
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        browser_path = output_path.with_name(f"{output_path.stem}_h264.mp4")
        try:
            conversion = subprocess.run(
                [
                    ffmpeg,
                    "-y",
                    "-i",
                    str(output_path),
                    "-c:v",
                    "libx264",
                    "-preset",
                    "fast",
                    "-crf",
                    "22",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    "-an",
                    str(browser_path),
                ],
                capture_output=True,
                text=True,
                timeout=180,
                check=False,
            )
        except subprocess.TimeoutExpired:
            browser_path.unlink(missing_ok=True)
            playback_message = "H.264 conversion timed out; using verified OpenCV MP4."
        except OSError as error:
            browser_path.unlink(missing_ok=True)
            playback_message = f"H.264 conversion could not start ({error}); using verified OpenCV MP4."
        else:
            if conversion.returncode == 0 and browser_path.is_file() and browser_path.stat().st_size:
                browser_capture = cv2.VideoCapture(str(browser_path))
                try:
                    browser_ok = browser_capture.isOpened() and browser_capture.read()[0]
                finally:
                    browser_capture.release()
                if browser_ok:
                    playback_path = browser_path
                    playback_message = "H.264 browser-compatible MP4 verified."
                else:
                    browser_path.unlink(missing_ok=True)
                    playback_message = "H.264 output could not be decoded; using verified OpenCV MP4."
            else:
                browser_path.unlink(missing_ok=True)
                detail = conversion.stderr.strip().splitlines()
                reason = detail[-1] if detail else "FFmpeg returned an error."
                playback_message = (
                    f"H.264 conversion failed ({reason}); using verified OpenCV MP4."
                )

    return {
        "video": str(path),
        "processed_video": str(playback_path),
        "opencv_video": str(output_path),
        "playback_message": playback_message,
        "frames_processed": frame_number,
        "total_frames": total,
        "fps": fps,
        "processing_fps": frame_number / max(processing_elapsed, 1e-9),
        "processing_elapsed_seconds": processing_elapsed,
        "detections_seen": detections_seen,
        "raw_person_detections": raw_person_total,
        "confidence_filtered_detections": confidence_pass_total,
        "tracked_detections": tracked_total,
        "incidents": incidents,
        "simulated": simulated,
    }
