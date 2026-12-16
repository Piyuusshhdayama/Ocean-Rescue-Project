from __future__ import annotations

import math
import os
from pathlib import Path
import struct
import tempfile
import threading
import wave


class LocalSiren:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._active = False
        self._muted = False
        self._error: str | None = None
        self._wave_path: Path | None = None
        self._auto_stop_timer: threading.Timer | None = None

    def start(self, duration_seconds: float = 5.0) -> None:
        if duration_seconds <= 0:
            raise ValueError("Siren duration must be greater than zero.")
        with self._lock:
            if self._active:
                return
            self._active = True
            self._muted = False
            self._error = None
            timer = threading.Timer(duration_seconds, self.stop)
            timer.daemon = True
            self._auto_stop_timer = timer
        try:
            timer.start()
            threading.Thread(
                target=self._prepare_and_play,
                name="ocean-local-siren",
                daemon=True,
            ).start()
        except RuntimeError as error:
            with self._lock:
                self._active = False
                self._auto_stop_timer = None
                timer.cancel()
                self._error = f"Local siren unavailable: {error}"

    def _prepare_and_play(self) -> None:
        path: Path | None = None
        try:
            sample_rate = 16000
            with tempfile.NamedTemporaryFile(
                suffix=".wav", prefix="ocean_rescue_siren_", delete=False
            ) as output:
                path = Path(output.name)
            samples = bytearray()
            duration_seconds = 1.6
            for sample in range(int(sample_rate * duration_seconds)):
                frequency = 650 if (sample // (sample_rate // 2)) % 2 == 0 else 1050
                phase = 2 * math.pi * frequency * sample / sample_rate
                samples.extend(struct.pack("<h", int(22000 * math.sin(phase))))
            with wave.open(str(path), "wb") as audio:
                audio.setnchannels(1)
                audio.setsampwidth(2)
                audio.setframerate(sample_rate)
                audio.writeframes(samples)

            with self._lock:
                if not self._active:
                    path.unlink(missing_ok=True)
                    return
                self._wave_path = path
                if not self._muted:
                    self._play_loop(path)
        except (ImportError, OSError, RuntimeError) as error:
            if path is not None:
                path.unlink(missing_ok=True)
            with self._lock:
                self._active = False
                self._error = f"Local siren unavailable: {error}"

    @staticmethod
    def _play_loop(path: Path) -> None:
        if os.name != "nt":
            raise RuntimeError("The built-in siren player requires Windows.")
        import winsound

        winsound.PlaySound(
            str(path),
            winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_LOOP,
        )

    @staticmethod
    def _stop_playback() -> None:
        if os.name == "nt":
            import winsound

            winsound.PlaySound(None, 0)

    def mute(self) -> None:
        with self._lock:
            if not self._active or self._muted:
                return
            self._muted = True
            try:
                self._stop_playback()
            except (ImportError, OSError, RuntimeError) as error:
                self._error = f"Could not mute local siren: {error}"

    def unmute(self) -> None:
        with self._lock:
            if not self._active or not self._muted:
                return
            self._muted = False
            try:
                if self._wave_path is not None:
                    self._play_loop(self._wave_path)
            except (ImportError, OSError, RuntimeError) as error:
                self._error = f"Could not resume local siren: {error}"

    def stop(self) -> None:
        with self._lock:
            self._active = False
            self._muted = False
            timer = self._auto_stop_timer
            self._auto_stop_timer = None
            if timer is not None and timer is not threading.current_thread():
                timer.cancel()
            try:
                self._stop_playback()
            except (ImportError, OSError, RuntimeError) as error:
                self._error = f"Could not stop local siren: {error}"
            path = self._wave_path
            self._wave_path = None
            if path is not None:
                try:
                    path.unlink(missing_ok=True)
                except OSError as error:
                    self._error = f"Could not remove local siren audio file: {error}"

    def status(self) -> dict[str, bool | str | None]:
        with self._lock:
            return {
                "active": self._active,
                "muted": self._muted,
                "error": self._error,
            }


local_siren = LocalSiren()
