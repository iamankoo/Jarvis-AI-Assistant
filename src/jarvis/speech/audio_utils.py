from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


def pcm16_bytes_to_float32(data: bytes) -> np.ndarray:
    if not data:
        return np.zeros(0, dtype=np.float32)
    samples = np.frombuffer(data, dtype=np.int16).astype(np.float32)
    return samples / 32768.0


def float32_to_pcm16_bytes(samples: np.ndarray) -> bytes:
    if samples.size == 0:
        return b""
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    return pcm.tobytes()


def rms_energy(samples: np.ndarray) -> float:
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(samples.astype(np.float32)))))


def is_double_clap(energy_trace: list[float], block_ms: int, threshold: float = 0.15) -> bool:
    peak_indices = [index for index, value in enumerate(energy_trace) if value >= threshold]
    if len(peak_indices) < 2:
        return False
    for left, right in zip(peak_indices, peak_indices[1:]):
        gap_ms = (right - left) * block_ms
        if 80 <= gap_ms <= 450:
            return True
    return False


@dataclass(slots=True)
class CapturedAudio:
    samples: np.ndarray
    sample_rate: int
    channels: int = 1
    mode: str = "command"
    metadata: dict[str, Any] = field(default_factory=dict)
    energy_trace: list[float] = field(default_factory=list)

    @property
    def duration_seconds(self) -> float:
        if self.sample_rate <= 0:
            return 0.0
        return float(self.samples.size / self.sample_rate)


class AudioActivityDetector:
    def __init__(self, sample_rate: int, energy_threshold: float = 0.015) -> None:
        self.sample_rate = sample_rate
        self.energy_threshold = energy_threshold
        self.backend = "energy"
        self._vad = None
        try:
            import webrtcvad  # type: ignore

            self._vad = webrtcvad.Vad(2)
            self.backend = "webrtcvad"
        except Exception:
            self._vad = None

    def is_speech(self, pcm_bytes: bytes, samples: np.ndarray, threshold: float | None = None) -> bool:
        energy_floor = threshold if threshold is not None else self.energy_threshold
        energy_hit = rms_energy(samples) >= energy_floor
        if self._vad is None:
            return energy_hit
        try:
            return bool(self._vad.is_speech(pcm_bytes, self.sample_rate)) or energy_hit
        except Exception:
            return energy_hit
