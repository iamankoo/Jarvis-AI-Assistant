from __future__ import annotations

import asyncio
import sys
import unittest
from pathlib import Path

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jarvis.core.event_bus import EventBus
from jarvis.core.models import AssistantResponse, LanguageStyle
from jarvis.speech.audio_utils import CapturedAudio, is_double_clap
from jarvis.speech.conversation_loop import VoiceConversationLoop
from jarvis.speech.wakeword import WakeWordEngine
from jarvis.speech.whisper_engine import TranscriptionResult


class FakeListener:
    def __init__(self, audio_queue):
        self.audio_queue = list(audio_queue)

    async def calibrate(self):
        return 0.01

    async def capture_phrase(self, *, mode, timeout_seconds, max_phrase_seconds=None):
        if not self.audio_queue:
            return None
        return self.audio_queue.pop(0)

    def request_stop(self):
        return None

    def snapshot(self):
        return {"available": True, "sample_rate": 16000, "activity_backend": "energy", "last_error": None}


class FakeTranscriber:
    def __init__(self, outputs):
        self.outputs = list(outputs)

    async def transcribe(self, audio, *, language_hint=None):
        return self.outputs.pop(0)

    def snapshot(self):
        return {"backend": "fake", "model_name": "test", "last_error": None}


class FakeSpeaker:
    def __init__(self):
        self.messages = []

    async def speak(self, text, *, language):
        self.messages.append((text, language))

    async def stop(self):
        return None

    def snapshot(self):
        return {"available": True, "is_speaking": False, "last_error": None}


class VoiceLoopTests(unittest.TestCase):
    def test_wake_then_command_round_trip(self) -> None:
        audio = CapturedAudio(samples=np.zeros(1600, dtype=np.float32), sample_rate=16000, mode="passive")
        listener = FakeListener([audio, audio])
        transcriber = FakeTranscriber(
            [
                TranscriptionResult(text="Hello Jarvis", language="en", confidence=0.9, backend="fake"),
                TranscriptionResult(text="Aaj weather kaisa hai", language="hi", confidence=0.9, backend="fake"),
            ]
        )
        speaker = FakeSpeaker()
        seen_requests = []

        async def process_text(session_id, text, source, metadata):
            seen_requests.append((session_id, text, source, metadata))
            if text.lower() == "hello jarvis":
                return AssistantResponse(
                    text="Good evening sir, Jarvis is online.",
                    style=LanguageStyle.ENGLISH,
                    provider="system",
                    mood="neutral",
                    agent_route=["wakeword", "conversation"],
                )
            return AssistantResponse(
                text="Boss, aaj mausam kaafi balanced rahega.",
                style=LanguageStyle.HINGLISH,
                provider="mock",
                mood="neutral",
                agent_route=["planner", "conversation"],
            )

        loop = VoiceConversationLoop(
            event_bus=EventBus(),
            wake_word=WakeWordEngine(["hello jarvis", "jarvis"]),
            listener=listener,
            transcriber=transcriber,
            speaker=speaker,
            process_text=process_text,
            default_session_id="boss",
            command_timeout_seconds=2.0,
            followup_timeout_seconds=2.0,
            max_followup_turns=1,
        )

        heard = asyncio.run(loop.run_once(session_id="boss", mood="neutral"))
        self.assertTrue(heard)
        self.assertEqual(len(seen_requests), 2)
        self.assertEqual(seen_requests[1][1], "Aaj weather kaisa hai")
        self.assertEqual(len(speaker.messages), 2)

    def test_inline_wake_command_skips_prompt_turn(self) -> None:
        audio = CapturedAudio(samples=np.zeros(1600, dtype=np.float32), sample_rate=16000, mode="passive")
        listener = FakeListener([audio])
        transcriber = FakeTranscriber(
            [TranscriptionResult(text="Jarvis open chrome", language="en", confidence=0.9, backend="fake")]
        )
        speaker = FakeSpeaker()
        seen_requests = []

        async def process_text(session_id, text, source, metadata):
            seen_requests.append(text)
            return AssistantResponse(
                text="Opening Chrome.",
                style=LanguageStyle.ENGLISH,
                provider="mock",
                mood="neutral",
                agent_route=["planner", "automation"],
            )

        loop = VoiceConversationLoop(
            event_bus=EventBus(),
            wake_word=WakeWordEngine(["hello jarvis", "jarvis"]),
            listener=listener,
            transcriber=transcriber,
            speaker=speaker,
            process_text=process_text,
            default_session_id="boss",
            max_followup_turns=1,
        )

        asyncio.run(loop.run_once(session_id="boss", mood="neutral"))
        self.assertEqual(seen_requests, ["open chrome"])
        self.assertEqual(speaker.messages[0][0], "Opening Chrome.")

    def test_double_clap_detector(self) -> None:
        self.assertTrue(is_double_clap([0.01, 0.18, 0.03, 0.2, 0.02], 100))

    def test_stop_command_interrupts_without_provider_round_trip(self) -> None:
        audio = CapturedAudio(samples=np.zeros(1600, dtype=np.float32), sample_rate=16000, mode="command")
        listener = FakeListener([audio, audio])
        transcriber = FakeTranscriber(
            [
                TranscriptionResult(text="Hello Jarvis", language="en", confidence=0.9, backend="fake"),
                TranscriptionResult(text="stop", language="en", confidence=0.9, backend="fake"),
            ]
        )
        speaker = FakeSpeaker()
        seen_requests = []

        async def process_text(session_id, text, source, metadata):
            seen_requests.append(text)
            return AssistantResponse(
                text="Speaking now.",
                style=LanguageStyle.ENGLISH,
                provider="mock",
                mood="neutral",
                agent_route=["planner", "conversation"],
            )

        loop = VoiceConversationLoop(
            event_bus=EventBus(),
            wake_word=WakeWordEngine(["hello jarvis", "jarvis"]),
            listener=listener,
            transcriber=transcriber,
            speaker=speaker,
            process_text=process_text,
            default_session_id="boss",
            max_followup_turns=1,
        )

        asyncio.run(loop.run_once(session_id="boss", mood="neutral"))
        self.assertEqual(seen_requests, ["hello jarvis"])


if __name__ == "__main__":
    unittest.main()
