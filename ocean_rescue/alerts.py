from __future__ import annotations

import csv
import json
import logging
import math
import os
import re
import socket
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import Executor, Future
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

_HISTORY_LOCK = threading.Lock()
INCIDENT_FIELDS = (
    "timestamp_utc",
    "camera_id",
    "track_id",
    "event_description",
    "frame_number",
    "video_seconds",
    "snapshot",
    "simulated",
    "telegram_status",
)


class TelegramApiError(RuntimeError):
    """A safe, useful Telegram API failure without request credentials."""

    def __init__(self, message: str, http_status: int | None = None) -> None:
        super().__init__(message)
        self.http_status = http_status


@dataclass(frozen=True)
class TelegramResult:
    accepted: bool
    http_status: int
    response: str

    def __bool__(self) -> bool:
        return self.accepted


def redact_telegram_secrets(message: str, token: str, chat_id: str) -> str:
    for secret in (token.strip(), chat_id.strip()):
        if secret:
            message = message.replace(secret, "[redacted]")
    return message


def crop_person_image(
    frame: np.ndarray, box: tuple[float, float, float, float], minimum_size: int = 8
) -> np.ndarray | None:
    """Return a bounded person crop, or None when the detected box is unusable."""
    if frame is None or frame.ndim < 2:
        return None
    try:
        x1, y1, x2, y2 = (float(value) for value in box)
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(value) for value in (x1, y1, x2, y2)):
        return None

    height, width = frame.shape[:2]
    left = max(0, min(width, math.floor(x1)))
    top = max(0, min(height, math.floor(y1)))
    right = max(0, min(width, math.ceil(x2)))
    bottom = max(0, min(height, math.ceil(y2)))
    if right - left < minimum_size or bottom - top < minimum_size:
        return None
    crop = frame[top:bottom, left:right]
    return crop.copy() if crop.size else None


def validate_telegram_config(token: str, chat_id: str) -> None:
    if not token.strip() or not chat_id.strip():
        raise ValueError("Enter both a Telegram bot token and chat ID.")
    if not re.fullmatch(r"\d+:[A-Za-z0-9_-]{20,}", token.strip()):
        raise ValueError("The bot token format is invalid; expected a Telegram bot token.")
    if not re.fullmatch(r"-?\d+|@[A-Za-z0-9_]{5,32}", chat_id.strip()):
        raise ValueError("Chat ID must be a numeric ID or a channel @username.")


def _telegram_error_description(
    body: bytes, status: int, token: str, chat_id: str
) -> str:
    try:
        parsed = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        parsed = {}
    result = parsed if isinstance(parsed, dict) else {}
    description = result.get("description")
    if not isinstance(description, str) or not description:
        description = "Telegram rejected the request."
    description = redact_telegram_secrets(description, token, chat_id)
    return f"Telegram rejected the request (HTTP {status}): {description}"


def _safe_retry_after(body: bytes) -> float | None:
    try:
        result = json.loads(body.decode("utf-8"))
        retry_after = float(result.get("parameters", {}).get("retry_after"))
    except (AttributeError, TypeError, ValueError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return retry_after if math.isfinite(retry_after) and retry_after >= 0 else None


def save_incident(
    output_dir: Path,
    track_id: str,
    frame_number: int,
    video_seconds: float,
    frame: np.ndarray,
    simulated: bool = False,
    camera_id: str = "uploaded-video",
    event_description: str = "Tracked person crossed from safe zone into danger zone.",
) -> dict[str, str | int | float | bool]:
    """Persist an incident snapshot and append its metadata to a CSV history."""
    output_dir = Path(output_dir)
    snapshots = output_dir / "snapshots"
    snapshots.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc)
    stamp = timestamp.strftime("%Y%m%dT%H%M%S_%fZ")
    snapshot_name = f"incident_{stamp}_track_{track_id}.jpg"
    snapshot_path = snapshots / snapshot_name

    ok, encoded = cv2.imencode(".jpg", frame)
    if not ok:
        raise RuntimeError("OpenCV could not encode the incident snapshot.")
    with tempfile.NamedTemporaryFile(dir=snapshots, suffix=".jpg", delete=False) as handle:
        temporary_path = Path(handle.name)
        handle.write(encoded.tobytes())
    os.replace(temporary_path, snapshot_path)

    incident: dict[str, str | int | float | bool] = {
        "timestamp_utc": timestamp.isoformat(),
        "camera_id": camera_id,
        "track_id": track_id,
        "event_description": event_description,
        "frame_number": frame_number,
        "video_seconds": round(video_seconds, 3),
        "snapshot": str(snapshot_path),
        "simulated": simulated,
        "telegram_status": "not configured",
    }
    history_path = output_dir / "incidents.csv"
    with _HISTORY_LOCK:
        old_rows: list[dict[str, str]] = []
        old_fields: list[str] = []
        if history_path.exists():
            with history_path.open(newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                old_fields = reader.fieldnames or []
                old_rows = list(reader)
        if old_fields != list(INCIDENT_FIELDS):
            with tempfile.NamedTemporaryFile(
                mode="w", newline="", encoding="utf-8", dir=output_dir, delete=False
            ) as handle:
                writer = csv.DictWriter(handle, fieldnames=INCIDENT_FIELDS)
                writer.writeheader()
                for row in old_rows:
                    writer.writerow({field: row.get(field, "") for field in INCIDENT_FIELDS})
                writer.writerow(incident)
                temporary_history = Path(handle.name)
            os.replace(temporary_history, history_path)
        else:
            with history_path.open("a", newline="", encoding="utf-8") as handle:
                csv.DictWriter(handle, fieldnames=INCIDENT_FIELDS).writerow(incident)
    return incident


def read_incidents(output_dir: Path) -> list[dict[str, str]]:
    path = Path(output_dir) / "incidents.csv"
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        incidents = list(csv.DictReader(handle))
    for incident in incidents:
        incident["camera_id"] = incident.get("camera_id") or "unknown"
        incident["event_description"] = incident.get("event_description") or (
            "Tracked person crossed from safe zone into danger zone."
        )
        incident["telegram_status"] = incident.get("telegram_status") or "not configured"
    return incidents


def update_telegram_status(
    output_dir: Path, incident_timestamp: str, status: str
) -> None:
    """Update delivery status for one incident without exposing credentials."""
    history_path = Path(output_dir) / "incidents.csv"
    if not history_path.exists():
        return
    with _HISTORY_LOCK:
        with history_path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            fields = reader.fieldnames or list(INCIDENT_FIELDS)
            rows = list(reader)
        for row in rows:
            if row.get("timestamp_utc") == incident_timestamp:
                row["telegram_status"] = status
                break
        with tempfile.NamedTemporaryFile(
            mode="w", newline="", encoding="utf-8", dir=history_path.parent, delete=False
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
            temporary_history = Path(handle.name)
        os.replace(temporary_history, history_path)


def send_telegram_alert(
    token: str,
    chat_id: str,
    text: str,
    snapshot_path: str | None = None,
    timeout: float = 10.0,
) -> TelegramResult:
    """Send an alert message and, when available, its snapshot to Telegram."""
    validate_telegram_config(token, chat_id)
    token = token.strip()
    chat_id = chat_id.strip()
    if snapshot_path:
        boundary = "----OceanRescueBoundary7MA4YWxkTrZu0gW"
        image = Path(snapshot_path)
        try:
            photo_bytes = image.read_bytes()
        except OSError as error:
            raise RuntimeError("The incident photo could not be read.") from error
        try:
            decoded_photo = cv2.imdecode(
                np.frombuffer(photo_bytes, dtype=np.uint8), cv2.IMREAD_COLOR
            )
        except cv2.error as error:
            raise RuntimeError("The incident photo could not be decoded as JPEG.") from error
        if decoded_photo is None:
            raise RuntimeError("The incident photo could not be decoded as JPEG.")
        logging.getLogger(__name__).info(
            "Telegram photo validated bytes=%d", len(photo_bytes)
        )
        body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="chat_id"\r\n\r\n{chat_id}\r\n'
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="caption"\r\n\r\n{text}\r\n'
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="photo"; filename="{image.name}"\r\n'
            "Content-Type: image/jpeg\r\n\r\n"
        ).encode() + photo_bytes + f"\r\n--{boundary}--\r\n".encode()
        endpoint = f"https://api.telegram.org/bot{token}/sendPhoto"
        content_type = f"multipart/form-data; boundary={boundary}"
        method = "sendPhoto"
    else:
        body = urllib.parse.urlencode({"chat_id": chat_id, "text": text}).encode()
        endpoint = f"https://api.telegram.org/bot{token}/sendMessage"
        content_type = "application/x-www-form-urlencoded"
        method = "sendMessage"

    request = urllib.request.Request(
        endpoint,
        data=body,
        headers={"Content-Type": content_type},
        method="POST",
    )
    logger = logging.getLogger(__name__)
    logger.info("Telegram request started method=%s", method)
    attempt = 0
    while True:
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                response_body = response.read()
                if response.status != 200:
                    description = _telegram_error_description(
                        response_body, response.status, token, chat_id
                    )
                    logger.warning(
                        "Telegram API rejected method=%s: %s", method, description
                    )
                    raise TelegramApiError(description, response.status)
                try:
                    result = json.loads(response_body.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as error:
                    raise RuntimeError(
                        "Telegram returned an invalid response (HTTP 200)."
                    ) from error
                if not isinstance(result, dict) or not result.get("ok", False):
                    description = _telegram_error_description(
                        response_body, response.status, token, chat_id
                    )
                    logger.warning(
                        "Telegram API rejected method=%s: %s", method, description
                    )
                    raise TelegramApiError(description, response.status)
                logger.info(
                    "Telegram API accepted method=%s HTTP=%d ok=true",
                    method,
                    response.status,
                )
                return TelegramResult(True, response.status, "ok=true")
        except urllib.error.HTTPError as error:
            try:
                response_body = error.read()
            except OSError:
                response_body = b""
            retry_after = _safe_retry_after(response_body)
            if (
                error.code == 429
                and attempt == 0
                and retry_after is not None
                and retry_after <= 3
            ):
                logger.warning(
                    "Telegram API rate limited method=%s; retrying once after %.1f seconds",
                    method,
                    retry_after,
                )
                time.sleep(retry_after)
                attempt += 1
                continue
            description = _telegram_error_description(
                response_body, error.code, token, chat_id
            )
            logger.warning("Telegram API rejected method=%s: %s", method, description)
            raise TelegramApiError(description, error.code) from None
        except urllib.error.URLError as error:
            if isinstance(error.reason, (TimeoutError, socket.timeout)):
                message = (
                    "Telegram request timed out; API acceptance could not be confirmed."
                )
            else:
                reason = redact_telegram_secrets(str(error.reason), token, chat_id)
                message = f"Telegram request failed before an API response: {reason}"
            logger.warning("Telegram request failed method=%s: %s", method, message)
            raise RuntimeError(message) from None
        except TimeoutError as error:
            message = (
                "Telegram request timed out; API acceptance could not be confirmed."
            )
            logger.warning("Telegram request failed method=%s: %s", method, message)
            raise RuntimeError(message) from None
        except TelegramApiError:
            raise


def queue_telegram_alert(
    executor: Executor,
    output_dir: Path,
    incident: dict[str, Any],
    token: str,
    chat_id: str,
    message: str,
    snapshot_path: str | None,
    logger: logging.Logger,
    source: str,
) -> Future[TelegramResult] | None:
    timestamp = str(incident["timestamp_utc"])
    logger.info("%s Telegram handler invoked incident=%s", source, timestamp)
    try:
        validate_telegram_config(token, chat_id)
    except ValueError as error:
        status = f"configuration error: {error}"
        incident["telegram_status"] = status
        update_telegram_status(output_dir, timestamp, status)
        logger.warning("%s Telegram notification not queued: %s", source, status)
        return None

    incident["telegram_status"] = "sending"
    update_telegram_status(output_dir, timestamp, "sending")
    try:
        future = executor.submit(
            send_telegram_alert, token, chat_id, message, snapshot_path
        )
    except Exception as error:
        detail = redact_telegram_secrets(str(error), token, chat_id)
        status = f"queue failed: {detail}"
        incident["telegram_status"] = status
        update_telegram_status(output_dir, timestamp, status)
        logger.error("%s Telegram notification could not be queued: %s", source, status)
        return None

    logger.info(
        "%s Telegram notification queued once for incident=%s",
        source,
        timestamp,
    )

    def finish_notification(done: Future[TelegramResult]) -> None:
        try:
            result = done.result()
            if isinstance(result, TelegramResult):
                status = (
                    f"accepted by Telegram API (HTTP {result.http_status}; "
                    f"{result.response})"
                    if result.accepted
                    else f"rejected by Telegram API (HTTP {result.http_status}; "
                    f"{result.response})"
                )
            else:
                status = (
                    "accepted by Telegram API"
                    if bool(result)
                    else "rejected by Telegram API"
                )
        except Exception as error:
            detail = redact_telegram_secrets(str(error), token, chat_id)
            status = f"delivery failed: {detail}"
            logger.warning("%s Telegram notification failed: %s", source, status)
        incident["telegram_status"] = status
        try:
            update_telegram_status(output_dir, timestamp, status)
        except OSError as error:
            logger.error(
                "%s Telegram status could not be saved: %s",
                source,
                redact_telegram_secrets(str(error), token, chat_id),
            )
        else:
            logger.info("%s Telegram incident=%s status=%s", source, timestamp, status)

    future.add_done_callback(finish_notification)
    return future
