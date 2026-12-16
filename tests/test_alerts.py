import csv
import io
import logging
import socket
import tempfile
import unittest
from concurrent.futures import Future
from pathlib import Path
from urllib.error import HTTPError, URLError
from unittest.mock import patch

import cv2
import numpy as np

from ocean_rescue.alerts import (
    queue_telegram_alert,
    crop_person_image,
    read_incidents,
    save_incident,
    send_telegram_alert,
)


class IncidentStorageTests(unittest.TestCase):
    def test_person_crop_is_clamped_and_rejects_tiny_boxes(self):
        frame = np.zeros((20, 30, 3), dtype=np.uint8)
        crop = crop_person_image(frame, (-5, 2, 12, 25))
        self.assertEqual(crop.shape, (18, 12, 3))
        self.assertIsNone(crop_person_image(frame, (1, 1, 5, 5)))
        self.assertIsNone(crop_person_image(frame, (float("nan"), 0, 10, 10)))

    def test_snapshot_and_history_are_saved_with_simulation_label(self):
        with tempfile.TemporaryDirectory() as directory:
            incident = save_incident(
                Path(directory), "SIM-1", 42, 1.4, np.zeros((40, 60, 3), dtype=np.uint8),
                simulated=True,
            )
            self.assertTrue(Path(incident["snapshot"]).is_file())
            history = read_incidents(Path(directory))
            self.assertEqual(len(history), 1)
            self.assertEqual(history[0]["simulated"], "True")
            self.assertEqual(history[0]["frame_number"], "42")
            self.assertEqual(history[0]["camera_id"], "uploaded-video")
            self.assertIn("telegram_status", history[0])

    def test_missing_history_is_empty(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(read_incidents(Path(directory)), [])

    def test_telegram_requires_both_credentials(self):
        with self.assertRaisesRegex(ValueError, "both a Telegram"):
            send_telegram_alert("", "chat", "alert")

    def test_telegram_accepts_numeric_or_channel_chat_id(self):
        token = "123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdef"
        with patch("ocean_rescue.alerts.urllib.request.urlopen") as urlopen:
            class Response:
                status = 200

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

                def read(self):
                    return b'{"ok": true}'

            urlopen.return_value = Response()
            self.assertTrue(send_telegram_alert(token, "-1001234567890", "alert"))
            self.assertTrue(send_telegram_alert(token, "@ocean_rescue", "alert"))

    def test_telegram_sends_correct_endpoint_and_form_payload(self):
        token = "123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdef"
        chat_id = "-1001234567890"

        class Response:
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return b'{"ok": true}'

        with patch(
            "ocean_rescue.alerts.urllib.request.urlopen", return_value=Response()
        ) as urlopen:
            self.assertTrue(send_telegram_alert(token, chat_id, "test alert"))
        request = urlopen.call_args.args[0]
        self.assertEqual(
            request.full_url,
            f"https://api.telegram.org/bot{token}/sendMessage",
        )
        self.assertEqual(
            request.data.decode(),
            "chat_id=-1001234567890&text=test+alert",
        )
        self.assertEqual(
            request.get_header("Content-type"),
            "application/x-www-form-urlencoded",
        )

    def test_telegram_http_error_includes_safe_api_description(self):
        token = "123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdef"
        error = HTTPError(
            f"https://api.telegram.org/bot{token}/sendMessage",
            400,
            "Bad Request",
            {},
            io.BytesIO(b'{"ok":false,"error_code":400,"description":"Bad Request: chat not found"}'),
        )
        with patch("ocean_rescue.alerts.urllib.request.urlopen", side_effect=error):
            with self.assertRaisesRegex(RuntimeError, "HTTP 400.*chat not found") as raised:
                send_telegram_alert(token, "-1001234567890", "alert")
        self.assertNotIn(token, str(raised.exception))
        self.assertEqual(raised.exception.http_status, 400)

    def test_telegram_api_rejection_includes_description_without_token(self):
        token = "123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdef"

        class Response:
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return b'{"ok":false,"description":"bot was blocked"}'

        with patch("ocean_rescue.alerts.urllib.request.urlopen", return_value=Response()):
            with self.assertRaisesRegex(RuntimeError, "bot was blocked") as raised:
                send_telegram_alert(token, "-1001234567890", "alert")
        self.assertNotIn(token, str(raised.exception))

    def test_telegram_requires_api_success_confirmation(self):
        class FakeResponse:
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return b'{"ok": false}'

        with patch("ocean_rescue.alerts.urllib.request.urlopen", return_value=FakeResponse()):
            with self.assertRaisesRegex(RuntimeError, "rejected"):
                send_telegram_alert(
                    "123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdef",
                    "-1001234567890",
                    "alert",
                )

    def test_telegram_reports_delivery_only_after_api_success(self):
        class FakeResponse:
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return b'{"ok": true}'

        with patch("ocean_rescue.alerts.urllib.request.urlopen", return_value=FakeResponse()):
            self.assertTrue(
                send_telegram_alert(
                    "123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdef",
                    "-1001234567890",
                    "alert",
                )
            )

    def test_telegram_sends_cropped_photo_with_rescue_caption(self):
        token = "123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdef"
        chat_id = "-1001234567890"

        class Response:
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return b'{"ok": true}'

        with tempfile.TemporaryDirectory() as directory:
            image_path = Path(directory) / "person.jpg"
            self.assertTrue(cv2.imwrite(str(image_path), np.zeros((20, 10, 3), dtype=np.uint8)))
            with patch(
                "ocean_rescue.alerts.urllib.request.urlopen",
                return_value=Response(),
            ) as urlopen:
                self.assertTrue(
                    send_telegram_alert(
                        token,
                        chat_id,
                        "OCEAN RESCUE — DANGER ZONE ENTRY\nCamera: uploaded-video\n"
                        "Incident timestamp: 2026-10-29T12:00:00+00:00\nTracking ID: 7",
                        str(image_path),
                    )
                )
            request = urlopen.call_args.args[0]
            self.assertTrue(request.full_url.endswith("/sendPhoto"))
            self.assertIn(b"name=\"photo\"", request.data)
            self.assertIn(b"OCEAN RESCUE", request.data)

    def test_telegram_photo_failure_is_reported_without_exposing_token(self):
        token = "123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdef"
        error = HTTPError(
            f"https://api.telegram.org/bot{token}/sendPhoto",
            400,
            "Bad Request",
            {},
            io.BytesIO(b'{"ok":false,"description":"photo is invalid"}'),
        )
        with tempfile.TemporaryDirectory() as directory:
            image_path = Path(directory) / "person.jpg"
            self.assertTrue(
                cv2.imwrite(
                    str(image_path),
                    np.zeros((20, 10, 3), dtype=np.uint8),
                )
            )
            with patch("ocean_rescue.alerts.urllib.request.urlopen", side_effect=error):
                with self.assertRaisesRegex(RuntimeError, "photo is invalid") as raised:
                    send_telegram_alert(token, "-1001234567890", "caption", str(image_path))
        self.assertNotIn(token, str(raised.exception))

    def test_telegram_retries_one_explicit_rate_limit_then_reports_api_acceptance(self):
        token = "123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdef"
        rate_limit = HTTPError(
            "https://api.telegram.org/bot123456:fake/sendMessage",
            429,
            "Too Many Requests",
            {},
            io.BytesIO(
                b'{"ok":false,"description":"retry","parameters":{"retry_after":0}}'
            ),
        )

        class Response:
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return b'{"ok":true}'

        with patch(
            "ocean_rescue.alerts.urllib.request.urlopen",
            side_effect=[rate_limit, Response()],
        ) as urlopen:
            result = send_telegram_alert(token, "-1001234567890", "alert")
        self.assertTrue(result.accepted)
        self.assertEqual(result.http_status, 200)
        self.assertEqual(result.response, "ok=true")
        self.assertEqual(urlopen.call_count, 2)

    def test_telegram_timeout_is_reported_without_ambiguous_retry(self):
        timeout = URLError(socket.timeout("timed out"))
        with patch(
            "ocean_rescue.alerts.urllib.request.urlopen",
            side_effect=timeout,
        ) as urlopen:
            with self.assertRaisesRegex(
                RuntimeError, "timed out.*acceptance could not be confirmed"
            ):
                send_telegram_alert(
                    "123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdef",
                    "-1001234567890",
                    "alert",
                )
        self.assertEqual(urlopen.call_count, 1)

    def test_queue_captures_worker_exceptions_in_incident_status(self):
        class FailedExecutor:
            def submit(self, function, *args):
                future = Future()
                future.set_exception(
                    RuntimeError(
                        "failure with token 123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdef "
                        "and chat -1001234567890"
                    )
                )
                return future

        token = "123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdef"
        chat_id = "-1001234567890"
        with tempfile.TemporaryDirectory() as directory:
            incident = save_incident(
                Path(directory),
                "7",
                12,
                1.2,
                np.zeros((20, 20, 3), dtype=np.uint8),
            )
            future = queue_telegram_alert(
                FailedExecutor(),
                Path(directory),
                incident,
                token,
                chat_id,
                "alert",
                str(incident["snapshot"]),
                logging.getLogger("test"),
                "Test",
            )
            self.assertIsNotNone(future)
            self.assertIn("delivery failed", incident["telegram_status"])
            self.assertNotIn(token, incident["telegram_status"])
            self.assertNotIn(chat_id, incident["telegram_status"])
            stored = read_incidents(Path(directory))[0]["telegram_status"]
            self.assertEqual(stored, incident["telegram_status"])

    def test_queue_reports_missing_credentials_without_submitting(self):
        class NeverCalledExecutor:
            def submit(self, function, *args):
                self.fail("missing configuration must not queue")

        with tempfile.TemporaryDirectory() as directory:
            incident = save_incident(
                Path(directory),
                "7",
                12,
                1.2,
                np.zeros((20, 20, 3), dtype=np.uint8),
            )
            result = queue_telegram_alert(
                NeverCalledExecutor(),
                Path(directory),
                incident,
                "",
                "",
                "alert",
                str(incident["snapshot"]),
                logging.getLogger("test"),
                "Test",
            )
            self.assertIsNone(result)
            self.assertIn("configuration error", incident["telegram_status"])


if __name__ == "__main__":
    unittest.main()
