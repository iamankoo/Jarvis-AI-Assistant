from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timezone

from jarvis.core.event_bus import EventBus
from jarvis.core.models import AssistantResponse, Event
from jarvis.speech.audio_utils import is_double_clap
from jarvis.speech.listener import ListenerEngine
from jarvis.speech.speaker import SpeakerEngine
from jarvis.speech.wakeword import WakeWordEngine
from jarvis.speech.whisper_engine import TranscriptionResult, WhisperTranscriptionEngine


logger = logging.getLogger(__name__)


ProcessTextHandler = Callable[[str, str, str, dict[str, object] | None], Awaitable[AssistantResponse]]


@dataclass(slots=True)
class VoiceRuntimeState:
    active: bool = False
    state: str = "idle"
    session_id: str = "boss"
    mood: str = "neutral"
    last_transcript: str = ""
    last_response: str = ""
    last_error: str | None = None
    last_backend: str | None = None
    last_language: str | None = None
    last_heard_at: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "active": self.active,
            "state": self.state,
            "session_id": self.session_id,
            "mood": self.mood,
            "last_transcript": self.last_transcript,
            "last_response": self.last_response,
            "last_error": self.last_error,
            "last_backend": self.last_backend,
            "last_language": self.last_language,
            "last_heard_at": self.last_heard_at,
        }


class VoiceConversationLoop:
    def __init__(
        self,
        *,
        event_bus: EventBus,
        wake_word: WakeWordEngine,
        listener: ListenerEngine,
        transcriber: WhisperTranscriptionEngine,
        speaker: SpeakerEngine,
        process_text: ProcessTextHandler,
        default_session_id: str,
        command_timeout_seconds: float = 8.0,
        followup_timeout_seconds: float = 10.0,
        max_followup_turns: int = 2,
    ) -> None:
        self.event_bus = event_bus
        self.wake_word = wake_word
        self.listener = listener
        self.transcriber = transcriber
        self.speaker = speaker
        self.process_text = process_text
        self.default_session_id = default_session_id
        self.command_timeout_seconds = command_timeout_seconds
        self.followup_timeout_seconds = followup_timeout_seconds
        self.max_followup_turns = max_followup_turns
        self.state = VoiceRuntimeState(session_id=default_session_id)
        self._task: asyncio.Task[None] | None = None
        self._stop_requested = asyncio.Event()

    async def start(
        self,
        *,
        session_id: str | None = None,
        mood: str = "neutral",
    ) -> dict[str, object]:

        if self._task and not self._task.done():
            self.state.mood = mood
            return self.snapshot()

        if not self.listener.is_available():
            self.state.active = False
            self.state.last_error = (
                self.listener.snapshot().get("last_error")
                or "Microphone is unavailable."
            )
            await self._emit(
                "voice.error",
                state="error",
                error=self.state.last_error,
            )
            return self.snapshot()

        self._stop_requested = asyncio.Event()
        self.state.active = True
        self.state.session_id = session_id or self.default_session_id
        self.state.mood = mood

        await self.listener.calibrate()

        self._task = asyncio.create_task(
            self._run_forever(),
            name="jarvis-voice-loop",
        )

        await self._emit("voice.started", state="online", mood=mood)

        return self.snapshot()

    async def stop(self) -> dict[str, object]:

        self.state.active = False
        self._stop_requested.set()
        self.listener.request_stop()

        await self.speaker.stop()

        if self._task is not None:
            try:
                await asyncio.wait_for(self._task, timeout=2.0)
            except asyncio.TimeoutError:
                self._task.cancel()
            self._task = None

        await self._emit("voice.stopped", state="idle")

        return self.snapshot()

    async def interrupt(self) -> dict[str, object]:
        await self.speaker.stop()
        await self._emit("voice.interrupted", state="listening")
        return self.snapshot()

    async def run_once(
        self,
        *,
        session_id: str | None = None,
        mood: str = "neutral",
    ) -> bool:

        self.state.active = True
        self.state.session_id = session_id or self.default_session_id
        self.state.mood = mood

        heard = await self._passive_cycle()

        self.state.active = False
        self.state.state = "idle"

        return heard

    async def _run_forever(self) -> None:

        while not self._stop_requested.is_set():
            try:
                await self._passive_cycle()
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.exception("Voice loop error")
                await self._fail(str(exc))
                await asyncio.sleep(0.4)

    async def _passive_cycle(self) -> bool:

        if self._stop_requested.is_set():
            return False

        await self._emit(
            "voice.listening",
            state="listening",
            mode="passive",
        )

        audio = await self.listener.capture_phrase(
            mode="passive",
            timeout_seconds=None,
        )

        if audio is None or self._stop_requested.is_set():
            return False

        # =====================================================
        # DOUBLE CLAP CHECK — before transcription
        # Check on raw audio energy, not transcribed text
        # =====================================================

        energy_trace = getattr(audio, "energy_trace", None)

        if energy_trace:

            try:

                if is_double_clap(
                    energy_trace,
                    self.listener.block_ms,
                ):

                    logger.info("Double clap detected — triggering wake")

                    response = await self._process_text(
                        "hey",
                        source="voice.clap",
                        metadata={"mood": self.state.mood},
                    )

                    await self._speak_response(response)

                    return True

            except Exception as exc:

                logger.warning(
                    "Double clap check failed: %s",
                    exc,
                )

        # =====================================================
        # TRANSCRIBE
        # =====================================================

        # Passive mode always uses English — no language hint
        # language_hint=None lets force_language in whisper
        # engine apply (defaults to "en")
        transcription = await self._transcribe(
            audio,
            mode="passive",
            language_hint=None,
        )

        if not transcription.text:
            return False

        # =====================================================
        # WAKE WORD CHECK
        # =====================================================

        match = self.wake_word.detect(transcription.text)

        if match is None:
            await self._emit(
                "voice.ignored",
                state="listening",
                mode="passive",
                transcript=transcription.text,
            )
            return True

        # =====================================================
        # WAKE WORD + INLINE COMMAND
        # e.g. "hey jarvis what time is it"
        # =====================================================

        if match.remainder:
            await self._handle_command(
                transcript=match.remainder,
                mode="wake-inline",
                transcription=transcription,
            )
            return True

        # =====================================================
        # WAKE WORD ONLY — greet then wait for command
        # =====================================================

        response = await self._process_text(
            match.wake_word,
            source="voice.wake",
            metadata={"mood": self.state.mood},
        )

        await self._speak_response(response)

        # =====================================================
        # FOLLOW-UP COMMAND TURNS
        # =====================================================

        for turn_index in range(self.max_followup_turns):

            if self._stop_requested.is_set():
                break

            timeout = (
                self.command_timeout_seconds
                if turn_index == 0
                else self.followup_timeout_seconds
            )

            await self._emit(
                "voice.listening",
                state="listening",
                mode="command",
            )

            audio = await self.listener.capture_phrase(
                mode="command",
                timeout_seconds=timeout,
            )

            if audio is None:
                await self._emit(
                    "voice.session.ended",
                    state="idle",
                    reason="timeout",
                )
                break

            # Command mode — no language hint
            # Whisper engine handles language forcing internally
            transcription = await self._transcribe(
                audio,
                mode="command",
                language_hint=None,
            )

            if not transcription.text:
                # Let user know we didn't catch that
                logger.debug(
                    "Empty transcript on turn %d — skipping",
                    turn_index,
                )
                continue

            await self._handle_command(
                transcript=transcription.text,
                mode="command",
                transcription=transcription,
            )

        return True

    async def _transcribe(
        self,
        audio,
        *,
        mode: str,
        language_hint: str | None,
    ) -> TranscriptionResult:

        await self._emit(
            "voice.transcribing",
            state="transcribing",
            mode=mode,
            duration=audio.duration_seconds,
        )

        transcription = await self.transcriber.transcribe(
            audio,
            language_hint=language_hint,
        )

        self.state.last_transcript = transcription.text
        self.state.last_backend = transcription.backend
        self.state.last_language = transcription.language
        self.state.last_heard_at = datetime.now(timezone.utc).isoformat()

        await self._emit(
            "voice.transcribed",
            state="processing",
            mode=mode,
            transcript=transcription.text,
            backend=transcription.backend,
            language=transcription.language,
        )

        return transcription

    async def _handle_command(
        self,
        *,
        transcript: str,
        mode: str,
        transcription: TranscriptionResult,
    ) -> None:

        lowered = transcript.lower().strip()

        # Stop/interrupt commands
        if lowered in {
            "jarvis stop",
            "stop",
            "jarvis pause",
            "pause",
        }:
            await self.speaker.stop()
            await self._emit(
                "voice.interrupted",
                state="listening",
                transcript=transcript,
            )
            return

        await self._emit(
            "voice.processing",
            state="processing",
            mode=mode,
            transcript=transcript,
        )

        response = await self._process_text(
            transcript,
            source="voice.command",
            metadata={
                "mood": self.state.mood,
                "transcription_backend": transcription.backend,
                "transcription_language": transcription.language,
                "voice_mode": mode,
            },
        )

        await self._speak_response(response)

    async def _process_text(
        self,
        text: str,
        *,
        source: str,
        metadata: dict[str, object] | None,
    ) -> AssistantResponse:

        return await self.process_text(
            self.state.session_id,
            text,
            source,
            metadata or {},
        )

    async def _speak_response(
        self,
        response: AssistantResponse,
    ) -> None:

        self.state.last_response = response.text

        await self._emit(
            "voice.speaking",
            state="speaking",
            text=response.text,
            provider=response.provider,
        )

        await self._emit(
            "speech.started",
            state="speaking",
            text=response.text,
        )

        await self.speaker.speak(
            response.text,
            language=response.style,
        )

        await self._emit(
            "speech.ended",
            state="idle",
            text=response.text,
        )

    async def _emit(
        self,
        event_type: str,
        *,
        state: str,
        **payload: object,
    ) -> None:

        self.state.state = state

        await self.event_bus.emit(
            Event(
                type=event_type,
                payload={**self.state.to_dict(), **payload},
            )
        )

    async def _fail(self, message: str) -> None:

        self.state.last_error = message

        await self._emit(
            "voice.error",
            state="error",
            error=message,
        )

    def snapshot(self) -> dict[str, object]:

        return {
            **self.state.to_dict(),
            "listener": self.listener.snapshot(),
            "speaker": self.speaker.snapshot(),
            "transcriber": self.transcriber.snapshot(),
            "wake_words": self.wake_word.wake_words,
        }