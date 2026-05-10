"""Async tests for the feedback engine's public methods and non-blocking persistence path."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from jarvis.core.models import AssistantRequest, AssistantResponse, LanguageStyle
from jarvis.learning.feedback_engine import FeedbackEngine
from jarvis.memory.memory_service import MemoryService


class FeedbackEngineAsyncTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.service = MemoryService(Path(self.temp_dir.name))
        request = AssistantRequest(session_id="boss", text="Schedule batao", source="voice.command")
        response = AssistantResponse(
            text="Schedule ready hai.",
            style=LanguageStyle.HINGLISH,
            provider="mock",
            mood="neutral",
            agent_route=["planner"],
        )
        self.record = await self.service.record_interaction(request, response, LanguageStyle.HINGLISH, ["planner"])
        self.engine = FeedbackEngine(self.service)

    async def asyncTearDown(self) -> None:
        self.service.sqlite_store.close()
        self.temp_dir.cleanup()

    async def test_process_explicit_feedback_public_method(self) -> None:
        updated = await self.engine.process_explicit_feedback(self.record.id, 1.0)
        self.assertIsNotNone(updated)
        self.assertGreater(updated.feedback_score, 0.0)

    async def test_process_implicit_feedback_public_method(self) -> None:
        await self.engine.process_implicit_feedback("stop doing that")
        recent = await self.service.recent(limit=1, memory_type=self.record.memory_type)
        self.assertLess(recent[0].feedback_score, 0.0)


if __name__ == "__main__":
    unittest.main()
