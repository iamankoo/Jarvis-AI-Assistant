"""
Wake-word detection module for Jarvis.

Implements a production-grade, CPU-efficient audio wake-word detection system.
Supports voice wake-words, double-clap physical triggers, and stop triggers.
Includes backward compatibility for text-based wake-word matching used by the Orchestrator.
"""

import asyncio
import logging
import time
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Literal

import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


# ============================================================
# Pydantic Models
# ============================================================

class WakeConfig(BaseModel):

    wake_words: list[str] = Field(
        default_factory=lambda: [
            "hey jarvis",
            "jarvis",
            "hello jarvis",
            "time to work jarvis",
        ]
    )

    stop_words: list[str] = Field(
        default_factory=lambda: [
            "jarvis stop",
            "jarvis cancel",
            "stop speaking",
        ]
    )

    sensitivity: float = Field(
        default=0.75,
        ge=0.0,
        le=1.0,
    )

    sample_rate: int = Field(default=16000)

    chunk_duration_ms: int = Field(default=100)

    idle_timeout_seconds: int = Field(default=300)

    clap_duration_min_ms: int = Field(default=20)

    clap_duration_max_ms: int = Field(default=80)

    clap_window_ms: int = Field(default=800)

    clap_energy_threshold_multiplier: float = Field(
        default=3.0
    )


class WakeEvent(BaseModel):
    trigger_type: Literal["voice", "clap"]
    confidence: float
    timestamp: datetime


class StopEvent(BaseModel):
    trigger_type: Literal["voice"]
    timestamp: datetime


class MicHealthEvent(BaseModel):
    status: Literal[
        "ok",
        "muted",
        "disconnected",
    ]

    level: float


class IdleStateEvent(BaseModel):
    entering: bool


class WakeWordMatch(BaseModel):
    wake_word: str
    remainder: str


# ============================================================
# WakeWord Engine
# ============================================================

class WakeWordEngine:

    def __init__(
        self,
        config: WakeConfig | list[str],
        callback: Callable[[BaseModel], None] | None = None,
    ) -> None:

        print("[WAKEWORD] Initializing WakeWordEngine")

        # ====================================================
        # BACKWARD COMPATIBILITY
        # ====================================================

        if isinstance(config, list):

            print(
                "[WAKEWORD] Received legacy wake-word list"
            )

            config = WakeConfig(
                wake_words=config
            )

        self.config = config
        self.callback = callback

        # ====================================================
        # ENGINE STATE
        # ====================================================

        self._is_active = False
        self._is_listening = False
        self._task: asyncio.Task | None = None

        # ====================================================
        # AUDIO STATE
        # ====================================================

        self._audio_queue: asyncio.Queue[np.ndarray] = (
            asyncio.Queue()
        )

        self._stream: sd.InputStream | None = None

        self._noise_floor: float = 0.0

        # ====================================================
        # IDLE TRACKING
        # ====================================================

        self._last_interaction_time: float = (
            time.monotonic()
        )

        self._is_idle: bool = False

        # ====================================================
        # TRANSCRIPTION STATE
        # ====================================================

        self._whisper: WhisperModel | None = None

        self._audio_buffer: bytearray = bytearray()

        self._last_wake_time: float = 0.0

        # ====================================================
        # CLAP TRACKING
        # ====================================================

        self._claps: list[float] = []

        # ====================================================
        # MIC HEALTH
        # ====================================================

        self._last_mic_check: float = 0.0

        # ====================================================
        # WAKE WORDS
        # ====================================================

        self._wake_words = [
            phrase.lower().strip()
            for phrase in self.config.wake_words
        ]

        self._stop_words = [
            phrase.lower().strip()
            for phrase in self.config.stop_words
        ]

        print(
            f"[WAKEWORD] Loaded wake words: "
            f"{self._wake_words}"
        )

    # ========================================================
    # PROPERTIES
    # ========================================================

    @property
    def is_active(self) -> bool:
        return self._is_active

    @property
    def is_listening(self) -> bool:
        return self._is_listening

    @property
    def wake_words(self) -> list[str]:
        return self._wake_words

    @property
    def stop_words(self) -> list[str]:
        return self._stop_words

    # ========================================================
    # SETTINGS
    # ========================================================

    async def set_sensitivity(
        self,
        level: float,
    ) -> None:

        if 0.0 <= level <= 1.0:

            self.config.sensitivity = level

            logger.info(
                f"WakeWordEngine sensitivity set to {level}"
            )

    # ========================================================
    # START
    # ========================================================

    async def start(self) -> None:

        if self._is_active:
            return

        logger.info(
            "Starting WakeWordEngine..."
        )

        self._is_active = True

        loop = asyncio.get_running_loop()

        self._whisper = await loop.run_in_executor(
            None,
            lambda: WhisperModel(
                "base",
                device="cpu",
                compute_type="int8",
            ),
        )

        # ====================================================
        # AUDIO CALLBACK
        # ====================================================

        def audio_callback(
            indata: np.ndarray,
            frames: int,
            time_info: dict,
            status: sd.CallbackFlags,
        ) -> None:

            if status:

                logger.warning(
                    f"Audio callback status: {status}"
                )

            if self._is_active:

                try:

                    self._audio_queue.put_nowait(
                        indata.copy()
                    )

                except asyncio.QueueFull:
                    pass

        try:

            self._stream = sd.InputStream(
                samplerate=self.config.sample_rate,
                channels=1,
                dtype=np.float32,
                callback=audio_callback,
                blocksize=int(
                    self.config.sample_rate
                    * (
                        self.config.chunk_duration_ms
                        / 1000.0
                    )
                ),
            )

            self._stream.start()

            self._is_listening = True

            self._task = asyncio.create_task(
                self._process_audio_loop()
            )

            self._last_interaction_time = (
                time.monotonic()
            )

            logger.info(
                "WakeWordEngine started successfully."
            )

        except Exception as e:

            logger.error(
                f"Failed to start audio stream: {e}"
            )

            self._is_active = False
            self._is_listening = False

    # ========================================================
    # STOP
    # ========================================================

    async def stop(self) -> None:

        logger.info(
            "Stopping WakeWordEngine..."
        )

        self._is_active = False
        self._is_listening = False

        if self._stream:

            self._stream.stop()
            self._stream.close()
            self._stream = None

        if self._task:

            self._task.cancel()

            try:

                await self._task

            except asyncio.CancelledError:
                pass

            self._task = None

        logger.info(
            "WakeWordEngine stopped."
        )

    # ========================================================
    # MAIN AUDIO LOOP
    # ========================================================

    async def _process_audio_loop(self) -> None:

        loop = asyncio.get_running_loop()

        calibration_chunks = []

        for _ in range(10):

            chunk = await self._audio_queue.get()

            calibration_chunks.append(chunk)

        if calibration_chunks:

            all_calib = np.concatenate(
                calibration_chunks
            )

            self._noise_floor = (
                np.sqrt(np.mean(all_calib**2))
                + 1e-6
            )

            logger.info(
                f"Noise floor calibrated to: "
                f"{self._noise_floor:.6f}"
            )

        buffer_max_frames = (
            self.config.sample_rate * 2
        )

        sliding_buffer = np.zeros(
            0,
            dtype=np.float32,
        )

        while self._is_active:

            try:

                chunk = await asyncio.wait_for(
                    self._audio_queue.get(),
                    timeout=1.0,
                )

            except asyncio.TimeoutError:

                await self._check_mic_health(
                    0.0,
                    disconnected=True,
                )

                continue

            current_time = time.monotonic()

            # =================================================
            # ENERGY
            # =================================================

            energy = float(
                np.sqrt(np.mean(chunk**2))
            )

            # =================================================
            # MIC HEALTH
            # =================================================

            if (
                current_time
                - self._last_mic_check
                > 30.0
            ):

                await self._check_mic_health(
                    energy,
                    disconnected=False,
                )

                self._last_mic_check = current_time

            # =================================================
            # IDLE TRACKING
            # =================================================

            if (
                current_time
                - self._last_interaction_time
                > self.config.idle_timeout_seconds
            ):

                if not self._is_idle:

                    self._is_idle = True

                    self._emit_event(
                        IdleStateEvent(
                            entering=True
                        )
                    )

            else:

                if self._is_idle:

                    self._is_idle = False

                    self._emit_event(
                        IdleStateEvent(
                            entering=False
                        )
                    )

            # =================================================
            # CLAP DETECTION
            # =================================================

            if (
                energy
                > self._noise_floor
                * self.config.clap_energy_threshold_multiplier
            ):

                self._claps.append(
                    current_time
                )

                self._claps = [
                    c
                    for c in self._claps
                    if current_time - c
                    <= (
                        self.config.clap_window_ms
                        / 1000.0
                    )
                ]

                if len(self._claps) >= 2:

                    time_diff = (
                        self._claps[-1]
                        - self._claps[-2]
                    )

                    min_diff = (
                        self.config.clap_duration_min_ms
                        / 1000.0
                    )

                    if time_diff > min_diff:

                        logger.info(
                            "Double clap detected!"
                        )

                        self._emit_event(
                            WakeEvent(
                                trigger_type="clap",
                                confidence=1.0,
                                timestamp=datetime.now(
                                    timezone.utc
                                ),
                            )
                        )

                        self._claps.clear()

                        self._last_interaction_time = (
                            current_time
                        )

            # =================================================
            # SLIDING BUFFER
            # =================================================

            sliding_buffer = np.concatenate(
                (
                    sliding_buffer,
                    chunk.flatten(),
                )
            )

            if (
                len(sliding_buffer)
                > buffer_max_frames
            ):

                sliding_buffer = sliding_buffer[
                    -buffer_max_frames:
                ]

            # =================================================
            # TRANSCRIBE
            # =================================================

            if (
                len(sliding_buffer)
                == buffer_max_frames
                and (
                    current_time
                    - self._last_wake_time
                    > 2.0
                )
            ):

                text = await loop.run_in_executor(
                    None,
                    self._transcribe_chunk,
                    sliding_buffer,
                )

                if text:

                    lowered = text.lower()

                    print(
                        f"[WAKEWORD DEBUG] Heard: "
                        f"{lowered}"
                    )

                    # =========================================
                    # STOP WORDS
                    # =========================================

                    if any(
                        w in lowered
                        for w in self._stop_words
                    ):

                        self._emit_event(
                            StopEvent(
                                trigger_type="voice",
                                timestamp=datetime.now(
                                    timezone.utc
                                ),
                            )
                        )

                        self._last_wake_time = (
                            current_time
                        )

                        self._last_interaction_time = (
                            current_time
                        )

                        continue

                    # =========================================
                    # ROBUST WAKE DETECTION
                    # =========================================

                    normalized = (
                        lowered
                        .replace(",", "")
                        .replace(".", "")
                        .replace("!", "")
                        .strip()
                    )

                    wake_variants = [
                        "jarvis",
                        "hey jarvis",
                        "hello jarvis",
                        "hey jervis",
                        "hello jervis",
                        "hey service",
                        "jarviss",
                        "jarves",
                        "jarvice",
                        "hey drivers",
                        "hey harvest",
                    ]

                    if any(
                        variant in normalized
                        for variant in wake_variants
                    ):

                        logger.info(
                            f"Wake word detected in: "
                            f"'{normalized}'"
                        )

                        self._emit_event(
                            WakeEvent(
                                trigger_type="voice",
                                confidence=0.85,
                                timestamp=datetime.now(
                                    timezone.utc
                                ),
                            )
                        )

                        self._last_wake_time = (
                            current_time
                        )

                        self._last_interaction_time = (
                            current_time
                        )

    # ========================================================
    # TRANSCRIBE
    # ========================================================

    def _transcribe_chunk(
        self,
        audio: np.ndarray,
    ) -> str:

        if self._whisper is None:
            return ""

        try:

            segments, _ = self._whisper.transcribe(
                audio,
                language="en",
                beam_size=1,
                temperature=0.0,
                condition_on_previous_text=False,
                vad_filter=True,
                vad_parameters=dict(
                    min_silence_duration_ms=500
                ),
            )

            return " ".join(
                segment.text
                for segment in segments
            ).strip()

        except Exception as e:

            logger.debug(
                f"Transcription error: {e}"
            )

            return ""

    # ========================================================
    # MIC HEALTH
    # ========================================================

    async def _check_mic_health(
        self,
        level: float,
        disconnected: bool,
    ) -> None:

        if disconnected:

            self._emit_event(
                MicHealthEvent(
                    status="disconnected",
                    level=0.0,
                )
            )

        elif level < 1e-5:

            self._emit_event(
                MicHealthEvent(
                    status="muted",
                    level=level,
                )
            )

        else:

            self._emit_event(
                MicHealthEvent(
                    status="ok",
                    level=level,
                )
            )

    # ========================================================
    # EVENT EMITTER
    # ========================================================

    def _emit_event(
        self,
        event: BaseModel,
    ) -> None:

        if self.callback:

            try:

                self.callback(event)

            except Exception as e:

                logger.error(
                    f"Callback error emitting "
                    f"{type(event).__name__}: {e}"
                )

    # ========================================================
    # BACKWARD COMPATIBILITY
    # ========================================================

    def matches(self, text: str) -> bool:
        return self.detect(text) is not None

    def strip(self, text: str) -> str:

        match = self.detect(text)

        if match is None:
            return text.strip()

        return match.remainder

    def detect(
        self,
        text: str,
    ) -> WakeWordMatch | None:

        lowered = text.lower().strip()

        for phrase in self._wake_words:

            if lowered == phrase:

                return WakeWordMatch(
                    wake_word=phrase,
                    remainder="",
                )

            if lowered.startswith(
                f"{phrase} "
            ):

                return WakeWordMatch(
                    wake_word=phrase,
                    remainder=text[
                        len(phrase):
                    ].strip(" ,"),
                )

        return None