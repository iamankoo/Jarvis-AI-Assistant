from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from jarvis.speech.audio_utils import (
    CapturedAudio,
    float32_to_pcm16_bytes,
)

logger = logging.getLogger(__name__)


# =========================================================
# TRANSCRIPTION RESULT
# =========================================================

@dataclass(slots=True)
class TranscriptionResult:
    text: str
    language: str | None
    confidence: float | None
    backend: str


# =========================================================
# WHISPER ENGINE
# =========================================================

class WhisperTranscriptionEngine:

    SUPPORTED_LANGS = {"en", "hi"}

    def __init__(
        self,
        *,
        # =================================================
        # MODEL SETTINGS
        # =================================================

        # "base" is fast enough for real-time on CPU
        # "medium" or "large-v3" if you have a GPU
        model_name: str = "small",

        # auto / cpu / cuda
        device: str = "auto",

        # cpu  -> int8
        # gpu  -> float16
        compute_type: str = "int8",

        download_root: Path | None = None,

        # =================================================
        # AUDIO FILTERING
        # =================================================

        # Skip tiny audio clips
        min_audio_duration_sec: float = 0.35,

        # Ignore weak language detections
        # Lowered so English at 0.60+ passes through
        min_language_confidence: float = 0.50,

        # Allow single-word commands like "jarvis"
        min_transcript_length: int = 1,

        # Energy gate — skip silence/background noise
        # RMS below this is treated as silence
        min_audio_energy: float = 0.0015,

        # Force language — prevents hallucination on short clips
        # Set to "en" to lock English, None to auto-detect
        force_language: str | None = "en",

    ) -> None:

        self.model_name = model_name
        self.device = device
        self.compute_type = compute_type
        self.download_root = download_root

        self.min_audio_duration_sec = min_audio_duration_sec
        self.min_language_confidence = min_language_confidence
        self.min_transcript_length = min_transcript_length
        self.min_audio_energy = min_audio_energy
        self.force_language = force_language

        self._model = None
        self._backend = "uninitialized"
        self._last_error: str | None = None
        self._recognizer = None

    # =========================================================
    # LOAD WHISPER
    # =========================================================

    def _load_model(self):

        if self._model is not None:
            return self._model

        from faster_whisper import WhisperModel  # type: ignore

        self._model = WhisperModel(
            self.model_name,
            device=self.device,
            compute_type=self.compute_type,
            download_root=(
                str(self.download_root)
                if self.download_root
                else None
            ),
        )

        self._backend = "faster-whisper"

        logger.info(
            "Loaded Whisper model: %s on device: %s",
            self.model_name,
            self.device,
        )

        return self._model

    # =========================================================
    # GOOGLE FALLBACK
    # =========================================================

    def _load_google_fallback(self):

        if self._recognizer is not None:
            return self._recognizer

        import speech_recognition as sr  # type: ignore

        recognizer = sr.Recognizer()

        # Better realtime tuning
        recognizer.energy_threshold = 300
        recognizer.dynamic_energy_threshold = True
        recognizer.pause_threshold = 0.6

        self._recognizer = recognizer

        return recognizer

    # =========================================================
    # PUBLIC TRANSCRIBE
    # =========================================================

    async def transcribe(
        self,
        audio: CapturedAudio,
        *,
        language_hint: str | None = None,
    ) -> TranscriptionResult:

        return await asyncio.to_thread(
            self._transcribe_sync,
            audio,
            language_hint,
        )

    # =========================================================
    # MAIN TRANSCRIPTION
    # =========================================================

    def _transcribe_sync(
        self,
        audio: CapturedAudio,
        language_hint: str | None,
    ) -> TranscriptionResult:

        # =====================================================
        # FILTER 0 — ENERGY GATE (silence check)
        # Prevents Whisper from hallucinating on noise/silence
        # =====================================================

        rms_energy = float(
            np.sqrt(np.mean(audio.samples.astype(np.float32) ** 2))
        )

        if rms_energy < self.min_audio_energy:

            logger.debug(
                "Skipping silent audio: RMS=%.5f",
                rms_energy,
            )

            return TranscriptionResult(
                text="",
                language=None,
                confidence=None,
                backend="skipped-silent-audio",
            )

        # =====================================================
        # FILTER 1 — AUDIO LENGTH
        # =====================================================

        duration_sec = len(audio.samples) / audio.sample_rate

        if duration_sec < self.min_audio_duration_sec:

            logger.debug(
                "Skipping short audio: %.2fs",
                duration_sec,
            )

            return TranscriptionResult(
                text="",
                language=None,
                confidence=None,
                backend="skipped-short-audio",
            )

        # =====================================================
        # WHISPER
        # =====================================================

        try:

            model = self._load_model()

            transcribe_kwargs = dict(

                # =============================================
                # DECODING QUALITY
                # =============================================

                beam_size=1,
                best_of=1,

                # =============================================
                # VERY IMPORTANT
                # Prevent translation behavior
                # =============================================

                task="transcribe",

                initial_prompt="The user may say Hey Jarvis or Jarvis.",    
                # =============================================
                # Prevent context hallucination
                # =============================================

                condition_on_previous_text=False,

                # =============================================
                # Lower randomness — deterministic output
                # =============================================

                temperature=0.0,

                # =============================================
                # Voice Activity Detection
                # =============================================

                vad_filter=True,

                vad_parameters=dict(
                    min_silence_duration_ms=300,
                    speech_pad_ms=100,
                    threshold=0.4,
                ),

                # =============================================
                # Hallucination suppression
                # =============================================

                suppress_tokens=[-1],

                word_timestamps=False,
            )

            # =============================================
            # LANGUAGE — forced takes priority over hint
            # Forcing "en" stops hallucination into Arabic,
            # Spanish, etc. on short clips
            # =============================================

            active_language = (
                self.force_language
                or language_hint
                or None
            )

            if active_language:
                transcribe_kwargs["language"] = active_language

            # =============================================
            # TRANSCRIBE
            # =============================================

            segments, info = model.transcribe(
                audio.samples,
                **transcribe_kwargs,
            )

            # =============================================
            # BUILD TEXT
            # =============================================

            text = " ".join(
                segment.text.strip()
                for segment in segments
            ).strip()

            text = (
                text.replace(".", "")
                .replace(",", "")
                .replace("!", "")
                .strip()
            )    

            detected_lang = getattr(
                info,
                "language",
                "unknown",
            )

            lang_confidence = getattr(
                info,
                "language_probability",
                1.0,
            )

            # =============================================
            # DEBUG OUTPUT
            # =============================================

            print(
                f"\nTRANSCRIBED "
                f"[{detected_lang.upper()} | "
                f"conf={lang_confidence:.2f}]"
                f": {text}\n"
            )

            # =================================================
            # FILTER 2 — EMPTY TEXT
            # =================================================

            if not text:

                return TranscriptionResult(
                    text="",
                    language=detected_lang,
                    confidence=lang_confidence,
                    backend="empty-text",
                )

            # =================================================
            # FILTER 3 — LOW LANGUAGE CONFIDENCE
            # Only applied when language was auto-detected
            # When forced, we trust the output regardless
            # =================================================

            if (
                not self.force_language
                and lang_confidence < self.min_language_confidence
            ):

                logger.warning(
                    "Low language confidence: %s (%.2f)",
                    detected_lang,
                    lang_confidence,
                )

                return TranscriptionResult(
                    text="",
                    language=detected_lang,
                    confidence=lang_confidence,
                    backend="low-confidence",
                )

            # =================================================
            # FILTER 4 — UNSUPPORTED LANGUAGE
            # Only applied when language was auto-detected
            # =================================================

            if (
                not self.force_language
                and detected_lang not in self.SUPPORTED_LANGS
            ):

                logger.warning(
                    "Unsupported language detected: %s",
                    detected_lang,
                )

                return TranscriptionResult(
                    text="",
                    language=detected_lang,
                    confidence=lang_confidence,
                    backend="unsupported-language",
                )

            # =================================================
            # FILTER 5 — TOO SHORT
            # min_transcript_length=1 allows "jarvis" alone
            # =================================================

            if len(text.split()) < self.min_transcript_length:

                logger.debug(
                    "Transcript too short: %s",
                    text,
                )

                return TranscriptionResult(
                    text="",
                    language=detected_lang,
                    confidence=lang_confidence,
                    backend="too-short-transcript",
                )

            # =================================================
            # FILTER 6 — REPETITION HALLUCINATION
            # =================================================

            words = text.lower().split()

            if len(words) > 8 and len(set(words)) <= 2:

                logger.warning(
                    "Detected repetitive hallucination: %s",
                    text,
                )

                return TranscriptionResult(
                    text="",
                    language=detected_lang,
                    confidence=lang_confidence,
                    backend="hallucination-filter",
                )

            # =================================================
            # FILTER 7 — GARBAGE CHARACTER FILTER
            # =================================================

            garbage_ratio = len(
                re.findall(r"[^\w\s.,?!]", text)
            ) / max(len(text), 1)

            if garbage_ratio > 0.30:

                logger.warning(
                    "High garbage character ratio: %s",
                    text,
                )

                return TranscriptionResult(
                    text="",
                    language=detected_lang,
                    confidence=lang_confidence,
                    backend="garbage-filter",
                )

            # =================================================
            # FINAL SUCCESS
            # =================================================

            self._backend = "faster-whisper"

            return TranscriptionResult(
                text=text,
                language=detected_lang,
                confidence=lang_confidence,
                backend=self._backend,
            )

        except Exception as exc:

            self._last_error = str(exc)

            logger.warning(
                "Whisper failed. "
                "Trying Google fallback: %s",
                exc,
            )

        # =====================================================
        # GOOGLE FALLBACK
        # =====================================================

        try:

            recognizer = self._load_google_fallback()

            import speech_recognition as sr  # type: ignore

            pcm = float32_to_pcm16_bytes(audio.samples)

            audio_data = sr.AudioData(
                pcm,
                audio.sample_rate,
                2,
            )

            # Better Hinglish handling
            language = language_hint or "en-IN"

            text = recognizer.recognize_google(
                audio_data,
                language=language,
            ).strip()

            print(
                f"\nGOOGLE TRANSCRIBED "
                f"[{language}]: {text}\n"
            )

            self._backend = "google-fallback"

            return TranscriptionResult(
                text=text,
                language=language,
                confidence=None,
                backend=self._backend,
            )

        except Exception as exc:

            self._last_error = str(exc)

            logger.warning(
                "Google fallback failed: %s",
                exc,
            )

            return TranscriptionResult(
                text="",
                language=language_hint,
                confidence=None,
                backend="unavailable",
            )

    # =========================================================
    # SNAPSHOT
    # =========================================================

    def snapshot(self) -> dict[str, object]:

        return {
            "backend": self._backend,
            "model_name": self.model_name,
            "device": self.device,
            "compute_type": self.compute_type,
            "last_error": self._last_error,
        }