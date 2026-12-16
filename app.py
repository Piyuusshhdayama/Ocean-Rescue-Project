from __future__ import annotations

import os
import csv
import hashlib
import io
import tempfile
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from dotenv import load_dotenv
from streamlit_image_coordinates import streamlit_image_coordinates

from ocean_rescue.alerts import (
    TelegramResult,
    read_incidents,
    redact_telegram_secrets,
    send_telegram_alert,
    validate_telegram_config,
)
from ocean_rescue.live import LiveMonitor, open_camera_source
from ocean_rescue.pipeline import process_video
from ocean_rescue.siren import local_siren
from ocean_rescue.overlay import draw_water_region
from ocean_rescue.water import (
    WaterRegion,
    load_saved_water_region,
    normalize_water_point,
    parse_water_region,
    save_water_region,
)


ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
OUTPUT_DIR = Path(os.getenv("OCEAN_OUTPUT_DIR", str(ROOT / "data")))
_TELEGRAM_TEST_POOL = ThreadPoolExecutor(
    max_workers=1, thread_name_prefix="telegram-test"
)
DEFAULT_VIDEO = os.getenv("OCEAN_VIDEO_PATH", "")

st.set_page_config(page_title="Ocean Rescue Monitor", page_icon="🌊", layout="wide")

if "live_monitor" not in st.session_state:
    st.session_state.live_monitor = None
if "live_error" not in st.session_state:
    st.session_state.live_error = None
if "telegram_test_future" not in st.session_state:
    st.session_state.telegram_test_future = None
if "telegram_test_status" not in st.session_state:
    st.session_state.telegram_test_status = "Not tested"
if "telegram_test_credentials" not in st.session_state:
    st.session_state.telegram_test_credentials = None
if "telegram_bot_token" not in st.session_state:
    st.session_state.telegram_bot_token = os.getenv("TELEGRAM_BOT_TOKEN", "")
if "telegram_chat_id" not in st.session_state:
    st.session_state.telegram_chat_id = os.getenv("TELEGRAM_CHAT_ID", "")

def show_incident_history() -> None:
    incidents = read_incidents(OUTPUT_DIR)
    st.subheader("Incident history")
    if not incidents:
        st.info("No incidents have been logged. Approaching without crossing does not alert.")
        return

    csv_buffer = io.StringIO()
    writer = csv.DictWriter(csv_buffer, fieldnames=incidents[0].keys())
    writer.writeheader()
    writer.writerows(incidents)
    st.download_button(
        "Download incident CSV",
        data=csv_buffer.getvalue().encode("utf-8"),
        file_name="ocean_rescue_incidents.csv",
        mime="text/csv",
    )
    for incident in reversed(incidents[-10:]):
        simulated = incident.get("simulated", "").lower() == "true"
        prefix = "SIMULATED — NOT AN AI DETECTION · " if simulated else ""
        telegram_status = incident.get("telegram_status", "unknown")
        if telegram_status == "configured and sent":
            telegram_status = "accepted by Telegram API; phone delivery unconfirmed"
        st.markdown(
            f"**{prefix}DANGER ZONE ENTRY DETECTED** · "
            f"Camera `{incident.get('camera_id', 'unknown')}` · "
            f"Track `{incident['track_id']}` · {incident['timestamp_utc']}"
        )
        st.caption(
            f"Telegram: {telegram_status} · "
            f"{incident.get('event_description', '')}"
        )
        snapshot = Path(incident["snapshot"])
        if snapshot.is_file():
            st.image(str(snapshot), width=360)


with st.sidebar:
    page = st.radio("Page", ("Monitoring", "Incident History"), index=0)

if page == "Incident History":
    st.title("Incident History")
    if st.session_state.live_monitor is not None:
        @st.fragment(run_every=1.0)
        def keep_live_monitor_heartbeat() -> None:
            monitor = st.session_state.live_monitor
            if monitor is not None:
                monitor.heartbeat()

        keep_live_monitor_heartbeat()
    show_incident_history()
    st.stop()

st.title("Ocean Rescue Monitor")
st.caption("Virtual safe/danger zones · YOLO person detection · ByteTrack · rescue alerts")

with st.sidebar:
    st.header("Monitoring input")
    input_mode = st.radio(
        "Input mode",
        ("Live Camera / CCTV", "Uploaded Video"),
        index=0,
    )
    camera_index = st.number_input("Webcam index", min_value=0, value=0, step=1)
    cctv_url = st.text_input(
        "Optional CCTV RTSP/HTTP URL",
        value="",
        placeholder="rtsp://camera-host/stream",
        type="password",
        help="Enter an authorized RTSP/HTTP(S) URL. The URL is masked and is never written to incident history.",
    )
    video_path = st.text_input("Video file path", value=DEFAULT_VIDEO)
    video_upload = st.file_uploader(
        "Or upload a video file",
        type=["mp4", "avi", "mov", "mkv"],
        disabled=input_mode != "Uploaded Video",
    )

    if input_mode == "Live Camera / CCTV":
        water_source_key = (
            f"cctv:{cctv_url.strip()}"
            if cctv_url.strip()
            else f"webcam:{int(camera_index)}"
        )
    else:
        selected_video_name = (
            f"{video_upload.name}:{hashlib.sha256(video_upload.getvalue()).hexdigest()}"
            if video_upload is not None
            else video_path.strip()
        )
        water_source_key = f"video:{selected_video_name}"
    water_widget_key = hashlib.sha256(
        water_source_key.encode("utf-8")
    ).hexdigest()[:16]
    water_text_key = f"water_region_{water_widget_key}"
    water_canvas_key = f"water_canvas_{water_widget_key}"
    water_canvas_generation_key = f"water_canvas_generation_{water_widget_key}"
    water_frame_key = f"water_source_frame_{water_widget_key}"
    points_key = f"water_marked_points_{water_widget_key}"
    if water_text_key not in st.session_state:
        try:
            saved_region = load_saved_water_region(OUTPUT_DIR, water_widget_key)
            st.session_state[water_text_key] = (
                "\n".join(f"{x:.6f},{y:.6f}" for x, y in saved_region)
                if saved_region
                else ""
            )
        except (RuntimeError, ValueError) as error:
            st.session_state[water_text_key] = ""
            st.error(f"Saved water polygon could not be loaded: {error}")
    st.session_state.setdefault(water_canvas_generation_key, 0)
    st.session_state.setdefault(points_key, [])

    with st.expander(
        "Advanced settings",
        expanded=not bool(st.session_state[water_text_key].strip()),
    ):
        boundary_orientation = st.radio(
            "Danger boundary orientation",
            ("Horizontal (Y-axis)", "Vertical (X-axis)"),
            index=0,
            help="Horizontal: line runs left-right, danger is above/below. "
                 "Vertical: line runs top-bottom, danger is left/right."
        )
        if boundary_orientation == "Horizontal (Y-axis)":
            boundary_pos = st.slider("Danger boundary Y position (%)", 1, 99, 50)
            boundary = ((0.0, boundary_pos / 100), (1.0, boundary_pos / 100))
            danger_side = st.selectbox(
                "Danger zone side", ("lower (below line)", "upper (above line)"), index=0
            )
            danger_side = "lower" if danger_side.startswith("lower") else "upper"
        else:
            boundary_pos = st.slider("Danger boundary X position (%)", 1, 99, 50)
            boundary = ((boundary_pos / 100, 0.0), (boundary_pos / 100, 1.0))
            danger_side = st.selectbox(
                "Danger zone side", ("lower (left of line)", "upper (right of line)"), index=0
            )
            danger_side = "lower" if danger_side.startswith("lower") else "upper"
        confidence = st.slider(
            "YOLO confidence",
            0.05, 0.80, 0.15, 0.05,
            help="Maximum recommended: 0.80. Higher values may miss detections. "
                 "For this video, detections range from ~0.3 to 0.8 confidence. "
                 "Default 0.15 catches all detections."
        )
        frame_stride = st.number_input("Process every Nth frame", min_value=1, value=1)
        max_frames = st.number_input("Maximum frames (0 = full video)", min_value=0, value=0)
        cooldown = st.number_input(
            "Repeat-alert cooldown (seconds)",
            min_value=0,
            value=30,
            step=5,
        )
        st.markdown("#### Configure water region")
        st.caption(
            "Load a frame from this source, click at least three water-boundary "
            "vertices, then use and save the polygon. Coordinates are normalized "
            "to the original source frame."
        )

        def capture_water_reference_frame() -> None:
            if input_mode == "Uploaded Video" and video_upload is not None:
                suffix = Path(video_upload.name).suffix or ".mp4"
                with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as handle:
                    temporary_video = Path(handle.name)
                    handle.write(video_upload.getvalue())
                try:
                    source_capture = cv2.VideoCapture(str(temporary_video))
                    try:
                        ok, frame = source_capture.read()
                    finally:
                        source_capture.release()
                finally:
                    temporary_video.unlink(missing_ok=True)
                if not ok:
                    raise RuntimeError("The uploaded video could not provide a frame.")
            elif input_mode == "Uploaded Video":
                source_capture = cv2.VideoCapture(video_path.strip())
                try:
                    ok, frame = source_capture.read()
                finally:
                    source_capture.release()
                if not ok:
                    raise RuntimeError("Could not read a frame from the selected video.")
            elif st.session_state.live_monitor is not None:
                frame = st.session_state.live_monitor._latest_frame
                if frame is None:
                    raise RuntimeError("The live source has not produced a frame yet.")
                frame = frame.copy()
            else:
                source: int | str = (
                    cctv_url.strip() if cctv_url.strip() else int(camera_index)
                )
                capture = open_camera_source(source)
                try:
                    ok, frame = capture.read()
                finally:
                    capture.release()
                if not ok:
                    raise RuntimeError("Could not read a frame from the selected camera.")
            source_height, source_width = frame.shape[:2]
            scale = min(800 / source_width, 450 / source_height, 1.0)
            display_size = (
                max(1, round(source_width * scale)),
                max(1, round(source_height * scale)),
            )
            frame = cv2.resize(frame, display_size, interpolation=cv2.INTER_AREA)
            st.session_state[water_frame_key] = {
                "rgb": cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                "source_size": (source_width, source_height),
                "display_size": display_size,
            }
            st.session_state[water_canvas_generation_key] += 1

        if st.button("Load frame to mark water region", key=f"load_water_frame_{water_widget_key}"):
            try:
                capture_water_reference_frame()
            except (RuntimeError, OSError, cv2.error) as error:
                st.error(f"Could not load a water-region reference frame: {error}")

        reference = st.session_state.get(water_frame_key)
        canvas_region: WaterRegion | None = None
        if reference is not None:
            canvas_width, canvas_height = reference["display_size"]
            marked_points = st.session_state[points_key]
            canvas_region = (
                parse_water_region(
                    "\n".join(f"{x:.8f},{y:.8f}" for x, y in marked_points)
                )
                if len(marked_points) >= 3
                else None
            )
            overlay = cv2.cvtColor(reference["rgb"], cv2.COLOR_RGB2BGR)
            if canvas_region:
                overlay = draw_water_region(overlay, canvas_region)
            else:
                for x, y in marked_points:
                    cv2.circle(
                        overlay,
                        (round(x * canvas_width), round(y * canvas_height)),
                        5,
                        (0, 0, 255),
                        -1,
                    )
            source_width, source_height = reference["source_size"]
            st.caption(
                f"Click water boundary vertices on the source frame "
                f"({source_width}×{source_height}). Marked points: "
                f"{len(marked_points)}."
            )
            clicked = streamlit_image_coordinates(
                cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB),
                width=canvas_width,
                height=canvas_height,
                cursor="crosshair",
                key=f"{water_canvas_key}_{st.session_state[water_canvas_generation_key]}",
            )
            if clicked and clicked.get("x") is not None and clicked.get("y") is not None:
                event_id = clicked.get("unix_time")
                if event_id != st.session_state.get(
                    f"{water_canvas_key}_last_click"
                ):
                    try:
                        normalized_point = normalize_water_point(
                            (float(clicked["x"]), float(clicked["y"])),
                            (int(clicked.get("width", 0)), int(clicked.get("height", 0))),
                        )
                    except (TypeError, ValueError) as error:
                        st.error(f"Could not map the clicked water point: {error}")
                    else:
                        st.session_state[points_key].append(normalized_point)
                        st.session_state[f"{water_canvas_key}_last_click"] = event_id
                        st.rerun()
            undo_col, clear_col, use_col = st.columns(3)
            if undo_col.button(
                "Undo last point",
                disabled=not marked_points,
                key=f"undo_water_point_{water_widget_key}",
            ):
                st.session_state[points_key].pop()
                st.rerun()
            if clear_col.button(
                "Clear marked points",
                disabled=not marked_points,
                key=f"clear_water_points_{water_widget_key}",
            ):
                st.session_state[points_key] = []
                st.rerun()
            if canvas_region:
                st.caption(
                    f"{len(canvas_region)} valid vertices · converted to source "
                    f"pixels at {source_width}×{source_height}"
                )
                if use_col.button(
                    "Use marked vertices",
                    key=f"use_water_points_{water_widget_key}",
                ):
                    st.session_state[water_text_key] = "\n".join(
                        f"{x:.6f},{y:.6f}" for x, y in canvas_region
                    )
                    st.rerun()

        water_polygon_text = st.text_area(
            "Water-region polygon (normalized x,y)",
            key=water_text_key,
            height=110,
            placeholder="0.05,0.55\n0.95,0.55\n0.95,0.98\n0.05,0.98",
            help=(
                "Enter at least three x,y vertices, one per line, using frame "
                "coordinates from 0.0 to 1.0, relative to the original source "
                "frame (not the resized dashboard preview). This field is kept "
                "separately for the selected camera or video in this session."
            ),
        )
        water_region: WaterRegion | None = None
        water_region_error: str | None = None
        try:
            water_region = parse_water_region(water_polygon_text)
        except ValueError as error:
            water_region_error = str(error)
            st.error(water_region_error)

        water_reset_error_key = f"water_reset_error_{water_widget_key}"

        def reset_water_region() -> None:
            st.session_state[water_text_key] = ""
            st.session_state[points_key] = []
            st.session_state[water_canvas_generation_key] += 1
            try:
                save_water_region(OUTPUT_DIR, water_widget_key, None)
            except (OSError, RuntimeError, ValueError) as error:
                st.session_state[water_reset_error_key] = (
                    f"Saved polygon could not be reset: {error}"
                )
            else:
                st.session_state.pop(water_reset_error_key, None)

        save_col, reset_col = st.columns(2)
        if save_col.button(
            "Save polygon for this source",
            disabled=water_region is None,
            key=f"save_water_{water_widget_key}",
        ):
            try:
                save_water_region(OUTPUT_DIR, water_widget_key, water_region)
                st.success("Valid water polygon saved for this source.")
            except (OSError, RuntimeError, ValueError) as error:
                st.error(f"Water polygon could not be saved: {error}")
        reset_col.button(
            "Reset polygon",
            key=f"reset_water_{water_widget_key}",
            on_click=reset_water_region,
        )
        if st.session_state.get(water_reset_error_key):
            st.error(st.session_state[water_reset_error_key])
        if water_region is None and water_region_error is None:
            st.warning(
                "No water polygon is configured, so the water gate is off and every "
                "tracked person is treated as eligible for zone alerts. Configure a "
                "polygon to restrict alerts to the water region."
            )
        elif water_region is not None:
            st.caption(
                "Polygon coordinates are normalized to the original frame. "
                "Eligibility uses body center, bottom-center, or at least 25% "
                "bounding-box overlap; this does not identify swimming, distress, "
                "or drowning."
            )

    with st.expander("Rescue team notifications", expanded=False):
        token_value = st.text_input(
            "Telegram bot token",
            type="password",
            key="telegram_bot_token",
        )
        chat_value = st.text_input(
            "Telegram chat ID",
            key="telegram_chat_id",
        )
        token_value = token_value.strip()
        chat_value = chat_value.strip()
        if token_value and chat_value:
            try:
                validate_telegram_config(token_value, chat_value)
            except ValueError as error:
                telegram_config_present = False
                notification_config = f"Configuration error: {error}"
                st.error(notification_config)
            else:
                telegram_config_present = True
                notification_config = (
                    "Credentials present; destination not verified. Send a test "
                    "message to check bot access and chat ID."
                )
                st.caption(notification_config)
        else:
            telegram_config_present = False
            missing = []
            if not token_value:
                missing.append("bot token")
            if not chat_value:
                missing.append("chat ID")
            notification_config = (
                f"Configuration error: missing Telegram {' and '.join(missing)}."
            )
            st.error(notification_config)
        test_future: Future[TelegramResult] | None = (
            st.session_state.telegram_test_future
        )
        if st.button(
            "Send Test Telegram Message",
            key="test_telegram_notification",
            disabled=test_future is not None and not test_future.done(),
        ):
            if not telegram_config_present:
                st.session_state.telegram_test_status = notification_config
            else:
                try:
                    st.session_state.telegram_test_future = _TELEGRAM_TEST_POOL.submit(
                        send_telegram_alert,
                        token_value,
                        chat_value,
                        "Ocean Rescue test notification. Telegram API acceptance does "
                        "not confirm phone delivery.",
                    )
                except Exception as error:
                    st.session_state.telegram_test_status = (
                        "Test message could not be queued: "
                        + redact_telegram_secrets(
                            str(error), token_value, chat_value
                        )
                    )
                else:
                    st.session_state.telegram_test_credentials = (
                        token_value,
                        chat_value,
                    )
                    st.session_state.telegram_test_status = "Request pending"

# Use the boundary defined in the Advanced settings section above
# (boundary_orientation and boundary_pos are defined in the sidebar expander)
# This is re-evaluated on each rerun when settings change
# Default fallback if not set:
if "boundary_orientation" not in locals():
    boundary_orientation = "Horizontal (Y-axis)"
    boundary_pos = 50
if boundary_orientation == "Horizontal (Y-axis)":
    boundary = ((0.0, boundary_pos / 100), (1.0, boundary_pos / 100))
    if "danger_side" not in locals():
        danger_side = "lower"
else:
    boundary = ((boundary_pos / 100, 0.0), (boundary_pos / 100, 1.0))
    if "danger_side" not in locals():
        danger_side = "lower"

if input_mode != "Live Camera / CCTV" and st.session_state.live_monitor is not None:
    st.session_state.live_monitor.close()
    st.session_state.live_monitor = None

@st.fragment(run_every=1.0)
def telegram_status_panel() -> None:
    future: Future[TelegramResult] | None = st.session_state.telegram_test_future
    if future is not None and future.done():
        test_token, test_chat_id = st.session_state.telegram_test_credentials or (
            "",
            "",
        )
        try:
            result = future.result()
            st.session_state.telegram_test_status = (
                f"Accepted by Telegram API (HTTP {result.http_status}; "
                f"{result.response}); phone delivery is not confirmed."
                if result.accepted
                else f"Rejected by Telegram API (HTTP {result.http_status}; "
                f"{result.response})."
            )
        except Exception as error:
            st.session_state.telegram_test_status = redact_telegram_secrets(
                str(error),
                test_token,
                test_chat_id,
            )
        st.session_state.telegram_test_future = None
        st.session_state.telegram_test_credentials = None

    incidents = read_incidents(OUTPUT_DIR)
    latest_incident_status = (
        incidents[-1].get("telegram_status", "unknown")
        if incidents
        else "No incidents"
    )
    if latest_incident_status == "configured and sent":
        latest_incident_status = "accepted by Telegram API; phone delivery unconfirmed"
    telegram_token = str(st.session_state.telegram_bot_token).strip()
    telegram_chat_id = str(st.session_state.telegram_chat_id).strip()
    try:
        validate_telegram_config(telegram_token, telegram_chat_id)
    except ValueError as error:
        credentials = "Missing" if not telegram_token or not telegram_chat_id else "Invalid"
        st.warning(f"Telegram configuration error: {error}")
    else:
        credentials = "Present; destination not verified"
    config_col, test_col, incident_col = st.columns(3)
    config_col.metric("Telegram credentials", credentials)
    test_col.metric("Telegram test request", st.session_state.telegram_test_status)
    incident_col.metric("Latest incident notification", latest_incident_status)
    siren = local_siren.status()
    siren_col, siren_control_col = st.columns(2)
    siren_col.metric(
        "Local siren",
        "Muted" if siren["muted"] else "Active" if siren["active"] else "Stopped",
    )
    if siren["active"] and siren["muted"]:
        if siren_control_col.button("Unmute Siren", key="unmute_local_siren"):
            local_siren.unmute()
    elif siren["active"]:
        if siren_control_col.button("Mute Siren", key="mute_local_siren"):
            local_siren.mute()
    else:
        siren_control_col.button(
            "Mute Siren", disabled=True, key="mute_local_siren_disabled"
        )
    stop_col, error_col = st.columns(2)
    if stop_col.button(
        "Stop Siren",
        disabled=not siren["active"],
        key="stop_local_siren",
    ):
        local_siren.stop()
    if siren["error"]:
        error_col.warning(str(siren["error"]))


telegram_status_panel()

if input_mode == "Live Camera / CCTV":
    source: int | str = cctv_url.strip() if cctv_url.strip() else int(camera_index)
    camera_id = "CCTV stream" if isinstance(source, str) else f"webcam-{source}"
    start_monitoring = st.button(
        "Start Monitoring",
        type="primary",
        disabled=st.session_state.live_monitor is not None,
    )
    if start_monitoring:
        local_siren.stop()
        st.session_state.live_error = None
        try:
            st.session_state.live_monitor = LiveMonitor(
                source,
                camera_id,
                boundary,
                danger_side,
                OUTPUT_DIR,
                confidence=float(confidence),
                cooldown_seconds=float(cooldown),
                water_region=water_region,
                telegram_token=str(st.session_state.telegram_bot_token).strip(),
                telegram_chat_id=str(st.session_state.telegram_chat_id).strip(),
                min_consecutive_frames=3,
                max_gap_frames=3,
            )
            st.success(f"Connected to {camera_id}. Live monitoring started.")
        except (RuntimeError, FileNotFoundError, OSError, ValueError) as error:
            st.session_state.live_monitor = None
            st.error(f"Camera connection failed: {error}")

    mode_col, camera_col, monitor_col = st.columns(3)
    mode_col.metric("Input mode", "LIVE CAMERA / CCTV")
    camera_col.metric(
        "Camera connection",
        "Connected" if st.session_state.live_monitor is not None else "Not connected",
    )
    monitor_col.metric(
        "Monitoring status",
        "Monitoring" if st.session_state.live_monitor is not None else "Stopped",
    )
    safe_zone = "LOWER" if danger_side == "upper" else "UPPER"
    safe_col, danger_col = st.columns(2)
    safe_col.success(f"SAFE ZONE · {safe_zone} REGION")
    danger_col.error(f"DANGER ZONE · {danger_side.upper()} REGION")

    if st.session_state.live_error:
        st.error(f"Live monitoring stopped: {st.session_state.live_error}")
    if st.session_state.live_monitor is None:
        st.info("Camera disconnected. Select webcam index 0 or enter an authorized CCTV stream.")
    else:
        monitor = st.session_state.live_monitor
        live_col, ai_col = st.columns(2)
        with live_col:
            st.caption(f"LIVE CAMERA — {monitor.camera_id}")
            st.html(
                f'<img src="{monitor.preview_url}" '
                f'alt="Live camera preview for {monitor.camera_id}" '
                'style="display:block;width:100%;height:auto;">',
                width="stretch",
            )
        with ai_col:
            st.caption("LATEST YOLO-PROCESSED FRAME — tracked detections")
            st.html(
                f'<img src="{monitor.inference_preview_url}" '
                f'alt="Latest YOLO-processed frame for {monitor.camera_id}" '
                'style="display:block;width:100%;height:auto;">',
                width="stretch",
            )

    @st.fragment(run_every=1.0 if st.session_state.live_monitor is not None else None)
    def live_monitor_panel() -> None:
        monitor = st.session_state.live_monitor
        if st.button(
            "Stop Monitoring",
            disabled=monitor is None,
            key="stop_live_monitor",
        ):
            monitor.close()
            st.session_state.live_monitor = None
            st.rerun()

        if monitor is None:
            return

        monitor.heartbeat()
        metrics = monitor.metrics()
        if metrics["error"]:
            st.session_state.live_error = metrics["error"]
            monitor.close()
            st.session_state.live_monitor = None
            st.rerun()
        capture_col, preview_col, inference_col, device_col = st.columns(4)
        capture_col.metric("Camera capture FPS", f"{metrics['capture_fps']:.1f}")
        preview_col.metric("Preview stream FPS", f"{metrics['preview_fps']:.1f}")
        inference_col.metric("YOLO inference FPS", f"{metrics['inference_fps']:.1f}")
        device_col.metric("YOLO device", str(metrics["device"]).upper())
        latency_col, delivery_col, age_col, size_col = st.columns(4)
        latency_col.metric("YOLO inference latency", f"{metrics['inference_latency_ms']:.0f} ms")
        delivery_col.metric(
            "Capture-to-preview send",
            f"{metrics['capture_to_preview_latency_ms']:.0f} ms",
        )
        age_col.metric("Camera frame age", f"{metrics['frame_age_ms']:.0f} ms")
        size_col.metric("Camera resolution", f"{metrics['frame_size'][0]}×{metrics['frame_size'][1]}")
        inference_age = metrics["inference_frame_age_ms"]
        st.metric(
            "YOLO-processed frame age",
            f"{inference_age:.0f} ms" if inference_age is not None else "Waiting for inference",
        )
        st.caption(
            "Capture-to-preview measures from OpenCV frame read through local MJPEG send; "
            "it excludes camera sensor/driver buffering and browser paint time."
        )
        detection_counts = metrics["detection_counts"]
        st.caption("Counts below are from the most recently completed inference frame.")
        raw_col, valid_col, confidence_col, tracks_col, water_col = st.columns(5)
        raw_col.metric("Raw person boxes", detection_counts["raw_person_detections"])
        valid_col.metric("Valid boxes", detection_counts["valid_bounding_boxes"])
        confidence_col.metric(
            "Confidence passed",
            detection_counts["confidence_filtered_detections"],
        )
        tracks_col.metric("ByteTrack tracks", detection_counts["tracked_detections"])
        water_col.metric("Water-eligible tracks", detection_counts["water_eligible_tracks"])
        safe_col, danger_col, deadband_col, alerts_col, notify_col = st.columns(5)
        safe_col.metric("Safe-zone tracks", detection_counts["safe_zone_tracks"])
        danger_col.metric("Danger-zone tracks", detection_counts["danger_zone_tracks"])
        deadband_col.metric("Boundary deadband", detection_counts["deadband_tracks"])
        alerts_col.metric("Confirmed crossings", detection_counts["confirmed_crossings_total"])
        latest_status = (
            monitor.incidents[-1].get("telegram_status", "not configured")
            if monitor.incidents
            else notification_config
        )
        if latest_status == "configured and sent":
            latest_status = "accepted by Telegram API; phone delivery unconfirmed"
        notify_col.metric("Latest Telegram status", latest_status)
        if detection_counts["active_track_ids"]:
            st.caption(
                f"Active ByteTrack IDs: {detection_counts['active_track_ids']} · "
                f"Invalid boxes: {detection_counts['invalid_bounding_boxes']}"
            )
        if water_region is None:
            st.warning(
                "No water polygon is configured for this camera, so the water gate "
                "is off: every tracked person counts as eligible for zone checks "
                "and rescue alerts. Configure a polygon to ignore people outside "
                "the water."
            )
        for incident in reversed(monitor.incidents[-3:]):
            st.error(
                f"DANGER ZONE ENTRY DETECTED · Camera {incident['camera_id']} · "
                f"Track {incident['track_id']} · {incident['timestamp_utc']}"
            )

    live_monitor_panel()

else:
    st.info("Upload a clip or use the supplied video path. Default settings process every frame.")
    run_video = st.button("Start Video Monitoring", type="primary")
    run_demo = st.button("Run clearly labelled synthetic workflow test")
    alert_for_demo = st.checkbox(
        "Allow siren and Telegram alerts during synthetic demo events (opt-in)",
        value=False,
    )

    if run_video or run_demo:
        local_siren.stop()
        temporary_input: Path | None = None
        selected_video = video_path
        if video_upload is not None:
            suffix = Path(video_upload.name).suffix or ".mp4"
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as handle:
                handle.write(video_upload.getvalue())
                temporary_input = Path(handle.name)
            selected_video = str(temporary_input)

        progress = st.progress(0.0, text="Preparing video...")
        st.subheader("Video detection diagnostics")
        raw_column, accepted_column = st.columns(2)
        with raw_column:
            st.caption("Raw YOLO person boxes (red)")
            raw_preview = st.empty()
        with accepted_column:
            st.caption("Accepted water-region detections (green)")
            preview = st.empty()
        debug_metrics = st.empty()
        rejection_diagnostics = st.empty()
        processing_status = st.empty()
        input_fps_status = st.empty()

        def update_progress(current: int, total: int) -> None:
            progress.progress(
                min(current / total, 1.0) if total else 0.0,
                text=f"Processing frame {current} of {total or '?'}",
            )

        def update_diagnostics(
            frame: cv2.typing.MatLike, counts: dict[str, int]
        ) -> None:
            raw_preview.image(frame, channels="BGR", use_container_width=True)
            frame_width, frame_height = counts["frame_dimensions"]
            polygon_pixels = counts["water_polygon_pixels"]
            accepted_ids = counts["water_eligible_track_ids"]
            active_ids = counts["active_track_ids"]
            debug_metrics.caption(
                f"Source frame {frame_width}×{frame_height} (preview scales without "
                "changing normalized coordinates) · water polygon vertices in source "
                f"pixels: {polygon_pixels} · active ByteTrack IDs: {active_ids} · "
                f"water-eligible IDs: {accepted_ids} · confirmed crossing IDs: "
                f"{counts['confirmed_crossing_track_ids']} · raw YOLO person boxes: "
                f"{counts['raw_person_detections']} · confidence passed: "
                f"{counts['confidence_filtered_detections']} · tracked: "
                f"{counts['tracked_detections']} · inside water: "
                f"{counts['water_region_detections']}"
            )
            decisions = counts["water_decisions"]
            if decisions:
                rejection_diagnostics.dataframe(
                    [
                        {
                            "Track ID": item["track_id"],
                            "Water eligible": item["accepted"],
                            "Eligibility/rejection reason": item["reason"],
                            "Box overlap": f"{item['box_overlap_percent']:.1f}%",
                        }
                        for item in decisions
                    ],
                    hide_index=True,
                    use_container_width=True,
                )
            else:
                rejection_diagnostics.empty()

        def update_processing_preview(
            frame: cv2.typing.MatLike,
            current: int,
            total: int,
            processing_fps: float,
        ) -> None:
            preview.image(frame, channels="BGR", use_container_width=True)
            processing_status.metric("Actual processing FPS", f"{processing_fps:.1f}")
            input_fps_status.caption(
                f"Source video: {result_fps[0]:.1f} FPS · "
                f"Processing is {'slower than' if processing_fps < result_fps[0] else 'at least'} "
                "the source playback rate; this is not real-time playback."
                if result_fps[0] > 0
                else "Source video FPS unavailable; displayed processing FPS is measured."
            )

        result_fps = [0.0]

        try:
            source_capture = cv2.VideoCapture(selected_video)
            try:
                result_fps[0] = source_capture.get(cv2.CAP_PROP_FPS) or 0.0
            finally:
                source_capture.release()
            result = process_video(
                selected_video,
                boundary,
                danger_side,
                output_dir=OUTPUT_DIR,
                confidence=float(confidence),
                frame_stride=int(frame_stride),
                max_frames=int(max_frames),
                progress=update_progress,
                simulated=run_demo,
                demo_mode=run_demo,
                siren_for_simulated=run_demo and alert_for_demo,
                cooldown_seconds=float(cooldown),
                camera_id="uploaded-video",
                water_region=water_region,
                frame_callback=update_processing_preview,
                diagnostic_callback=update_diagnostics,
                telegram_token=str(st.session_state.telegram_bot_token).strip(),
                telegram_chat_id=str(st.session_state.telegram_chat_id).strip(),
                min_consecutive_frames=5,
                max_gap_frames=3,
            )
            progress.progress(1.0, text=f"Processed {result['frames_processed']} frames")
            if result["simulated"]:
                st.warning("SYNTHETIC WORKFLOW TEST — marker and alert are not AI detections.")
            elif result["raw_person_detections"] == 0:
                st.warning(
                    "YOLO produced no person boxes in processed frames. Check model "
                    "availability, source frames, and confidence setting."
                )
            elif result["detections_seen"] == 0:
                st.warning(
                    "YOLO found person boxes, but none passed tracking and water-region "
                    "eligibility. Review the raw/accepted previews and polygon."
                )
            else:
                st.success("YOLO + ByteTrack video processing completed.")
            first, second, third = st.columns(3)
            first.metric("Frames processed", result["frames_processed"])
            second.metric(
                "Tracked detections" if not result["simulated"] else "Synthetic marker frames",
                result["detections_seen"],
            )
            third.metric("Confirmed crossing alerts", len(result["incidents"]))
            st.caption(
                "Video totals — raw YOLO person boxes: "
                f"{result['raw_person_detections']} · confidence passed: "
                f"{result['confidence_filtered_detections']} · tracked: "
                f"{result['tracked_detections']} · water-region accepted: "
                f"{result['detections_seen']}"
            )
            st.metric("Measured video processing FPS", f"{result['processing_fps']:.1f}")

            output_path = Path(result["processed_video"])
            if not output_path.is_file() or output_path.stat().st_size == 0:
                st.error("Annotated video output is missing or empty.")
            else:
                st.subheader("Finalized annotated video")
                if not result["playback_message"].startswith("H.264 browser-compatible"):
                    st.warning(result["playback_message"])
                else:
                    st.caption(result["playback_message"])
                st.video(str(output_path))
                st.download_button(
                    "Download annotated video",
                    data=output_path.read_bytes(),
                    file_name=output_path.name,
                    mime="video/mp4",
                )
            for incident in result["incidents"]:
                st.error(
                    f"{'SIMULATED — NOT AN AI DETECTION · ' if incident['simulated'] else ''}"
                    f"DANGER ZONE ENTRY DETECTED · Camera {incident['camera_id']} · "
                    f"Track {incident['track_id']} · {incident['timestamp_utc']}"
                )
                st.caption(f"Telegram: {incident['telegram_status']}")
        except (FileNotFoundError, RuntimeError, ValueError, cv2.error) as error:
            st.error(f"Video processing failed: {error}")
        finally:
            if temporary_input and temporary_input.is_file():
                temporary_input.unlink()
st.divider()
st.divider()
st.caption(f"Incidents, snapshots, and processed video are saved in: {OUTPUT_DIR}")
