from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections import deque

from jarvis.speech.audio_utils import AudioActivityDetector, CapturedAudio, pcm16_bytes_to_float32, rms_energy


logger = logging.getLogger(__name__)


class ListenerEngine:
    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        channels: int = 1,
        block_ms: int = 30,
        silence_ms: int = 900,
        max_phrase_seconds: float = 10.0,
        energy_threshold: float = 0.015,
        noise_calibration_seconds: float = 0.6,
    ) -> None:
        self.sample_rate = sample_rate
        self.channels = channels
        self.block_ms = block_ms
        self.silence_ms = silence_ms
        self.max_phrase_seconds = max_phrase_seconds
        self.energy_threshold = energy_threshold
        self.noise_calibration_seconds = noise_calibration_seconds
        self.block_size = int(sample_rate * block_ms / 1000)
        self._activity_detector = AudioActivityDetector(sample_rate, energy_threshold)
        self._stop_signal = threading.Event()
        self._noise_floor = energy_threshold * 0.5
        self._last_error: str | None = None

    def is_available(self) -> bool:
        try:
            import sounddevice  # type: ignore

            _ = sounddevice.query_devices()
            return True
        except Exception as exc:
            self._last_error = str(exc)
            return False

    async def calibrate(self) -> float:
        return await asyncio.to_thread(self._calibrate_sync)

    def _calibrate_sync(self) -> float:
        try:
            import sounddevice as sd  # type: ignore

            blocks = max(1, int((self.noise_calibration_seconds * 1000) / self.block_ms))
            energies: list[float] = []
            with sd.RawInputStream(
                samplerate=self.sample_rate,
                channels=self.channels,
                dtype="int16",
                blocksize=self.block_size,
            ) as stream:
                for _ in range(blocks):
                    data, _overflowed = stream.read(self.block_size)
                    energies.append(rms_energy(pcm16_bytes_to_float32(data)))
            if energies:
                self._noise_floor = max(self.energy_threshold * 0.5, sum(energies) / len(energies))
        except Exception as exc:
            self._last_error = str(exc)
            logger.warning("Noise calibration failed: %s", exc)
        return self._noise_floor

    async def capture_phrase(
        self,
        *,
        mode: str,
        timeout_seconds: float | None,
        max_phrase_seconds: float | None = None,
    ) -> CapturedAudio | None:
        return await asyncio.to_thread(
            self._capture_phrase_sync,
            mode,
            timeout_seconds,
            max_phrase_seconds or self.max_phrase_seconds,
        )

    def _capture_phrase_sync(
        self,
        mode: str,
        timeout_seconds: float | None,
        max_phrase_seconds: float,
    ) -> CapturedAudio | None:
        try:
            import sounddevice as sd  # type: ignore
        except Exception as exc:
            self._last_error = str(exc)
            logger.warning("Listener unavailable: %s", exc)
            return None

        self._stop_signal.clear()
        start_wait = time.monotonic()
        pre_roll_blocks = max(1, int(300 / self.block_ms))
        pre_roll: deque[bytes] = deque(maxlen=pre_roll_blocks)
        speech_blocks: list[bytes] = []
        energy_trace: list[float] = []
        speech_started = False
        speech_start_time = 0.0
        silent_blocks = 0
        minimum_active_seconds = 0.35
        max_silent_blocks = max(1, int(self.silence_ms / self.block_ms))
        threshold = max(self.energy_threshold, self._noise_floor * 2.2)

        try:
            with sd.RawInputStream(
                samplerate=self.sample_rate,
                channels=self.channels,
                dtype="int16",
                blocksize=self.block_size,
            ) as stream:
                while not self._stop_signal.is_set():
                    if timeout_seconds is not None and not speech_started:
                        if time.monotonic() - start_wait > timeout_seconds:
                            return None

                    block, _overflowed = stream.read(self.block_size)
                    samples = pcm16_bytes_to_float32(block)
                    energy = rms_energy(samples)
                    energy_trace.append(energy)
                    is_speech = self._activity_detector.is_speech(block, samples, threshold)

                    if not speech_started:
                        pre_roll.append(block)
                        if is_speech:
                            speech_started = True
                            speech_start_time = time.monotonic()
                            speech_blocks.extend(pre_roll)
                            silent_blocks = 0
                        continue

                    speech_blocks.append(block)
                    if is_speech:
                        silent_blocks = 0
                    else:
                        silent_blocks += 1

                    elapsed = time.monotonic() - speech_start_time
                    if elapsed >= max_phrase_seconds:
                        break
                    if elapsed >= minimum_active_seconds and silent_blocks >= max_silent_blocks:
                        break
        except Exception as exc:
            self._last_error = str(exc)
            logger.warning("Microphone capture failed: %s", exc)
            return None

        if not speech_blocks:
            return None

        return CapturedAudio(
            samples=pcm16_bytes_to_float32(b"".join(speech_blocks)),
            sample_rate=self.sample_rate,
            channels=self.channels,
            mode=mode,
            metadata={"activity_backend": self._activity_detector.backend, "noise_floor": self._noise_floor},
            energy_trace=energy_trace,
        )

    def request_stop(self) -> None:
        self._stop_signal.set()

    def snapshot(self) -> dict[str, object]:
        return {
            "available": self.is_available(),
            "sample_rate": self.sample_rate,
            "block_ms": self.block_ms,
            "silence_ms": self.silence_ms,
            "noise_floor": self._noise_floor,
            "activity_backend": self._activity_detector.backend,
            "last_error": self._last_error,
        }
