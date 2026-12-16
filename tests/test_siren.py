import threading
import time
import unittest
from unittest.mock import patch

from ocean_rescue.siren import LocalSiren


class LocalSirenTests(unittest.TestCase):
    def wait_for(self, predicate):
        deadline = time.monotonic() + 2
        while not predicate() and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertTrue(predicate())

    def test_start_is_nonblocking_and_repeated_start_does_not_replay(self):
        started = threading.Event()
        with patch.object(LocalSiren, "_play_loop", side_effect=lambda path: started.set()):
            siren = LocalSiren()
            siren.start()
            self.wait_for(started.is_set)
            siren.start()
            self.assertTrue(siren.status()["active"])
            siren.stop()

    def test_mute_unmute_and_stop_control_looping_audio(self):
        with patch.object(LocalSiren, "_play_loop") as play, patch.object(
            LocalSiren, "_stop_playback"
        ) as stop:
            siren = LocalSiren()
            siren.start()
            self.wait_for(lambda: siren._wave_path is not None)
            self.assertEqual(play.call_count, 1)
            siren.mute()
            self.assertTrue(siren.status()["muted"])
            siren.unmute()
            self.assertFalse(siren.status()["muted"])
            self.assertEqual(play.call_count, 2)
            siren.stop()
            self.assertFalse(siren.status()["active"])
            stop.assert_called_with()

    def test_audio_backend_failure_is_reported_without_raising(self):
        with patch.object(
            LocalSiren, "_play_loop", side_effect=RuntimeError("audio device unavailable")
        ):
            siren = LocalSiren()
            siren.start()
            self.wait_for(lambda: siren.status()["error"] is not None)
            self.assertFalse(siren.status()["active"])
            self.assertIn("audio device unavailable", siren.status()["error"])
            siren.stop()

    def test_siren_automatically_stops_after_configured_duration(self):
        timers = []

        class FakeTimer:
            def __init__(self, duration, callback):
                self.duration = duration
                self.callback = callback
                self.daemon = False
                self.started = False
                self.cancelled = False
                timers.append(self)

            def start(self):
                self.started = True

            def cancel(self):
                self.cancelled = True

        with patch("ocean_rescue.siren.threading.Timer", FakeTimer), patch.object(
            LocalSiren, "_play_loop"
        ):
            siren = LocalSiren()
            siren.start()
            self.wait_for(lambda: siren._wave_path is not None)
            self.assertEqual(timers[0].duration, 5.0)
            self.assertTrue(timers[0].started)
            self.assertTrue(siren.status()["active"])
            timers[0].callback()
            self.assertFalse(siren.status()["active"])
            self.assertTrue(timers[0].cancelled)


if __name__ == "__main__":
    unittest.main()
