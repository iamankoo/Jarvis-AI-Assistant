"""Async tests for the production memory service."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from jarvis.core.models import AssistantRequest, AssistantResponse, LanguageStyle
from jarvis.memory.memory_service import MemoryService


class MemoryServiceAsyncTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.service = MemoryService(Path(self.temp_dir.name))

    async def asyncTearDown(self) -> None:
        self.service.sqlite_store.close()
        self.temp_dir.cleanup()

    async def test_profile_snapshot_public_method(self) -> None:
        snapshot = await self.service.profile_snapshot()
        self.assertEqual(snapshot["interaction_count"], 0)

    async def test_remember_public_method(self) -> None:
        record = await self.service.remember("Remember the Indo Pay backlog.")
        self.assertEqual(record.category, "note")

    async def test_record_interaction_public_method(self) -> None:
        request = AssistantRequest(session_id="boss", text="Aaj schedule batao", source="voice.command")
        response = AssistantResponse(
            text="Boss, schedule ready hai.",
            style=LanguageStyle.HINGLISH,
            provider="mock",
            mood="neutral",
            agent_route=["planner", "scheduler"],
        )
        record = await self.service.record_interaction(request, response, LanguageStyle.HINGLISH, ["planner", "scheduler"])
        self.assertEqual(record.category, "conversation")

    async def test_search_public_method(self) -> None:
        await self.service.remember("Indo Pay Flutter checkout bug", category="conversation")
        results = await self.service.search("Indo Pay checkout", limit=3)
        self.assertTrue(results)

    async def test_debug_search_public_method(self) -> None:
        await self.service.remember("Search diagnostics record", category="conversation")
        results = await self.service.debug_search("diagnostics", limit=3)
        self.assertIsInstance(results, list)

    async def test_recent_public_method(self) -> None:
        await self.service.remember("Recent memory one")
        recent = await self.service.recent(limit=1)
        self.assertEqual(len(recent), 1)

    async def test_build_context_public_method(self) -> None:
        await self.service.remember("Context memory for testing", category="conversation")
        context = await self.service.build_context("context testing", limit=3)
        self.assertIsInstance(context, list)

    async def test_snapshot_public_method(self) -> None:
        await self.service.remember("Snapshot memory")
        snapshot = await self.service.snapshot(limit=5)
        self.assertIn("profile", snapshot)
        self.assertIn("memories", snapshot)

    async def test_update_public_method(self) -> None:
        record = await self.service.remember("Old content")
        updated = await self.service.update(record.id, content="New content")
        self.assertIsNotNone(updated)
        self.assertEqual(updated.content, "New content")

    async def test_delete_public_method(self) -> None:
        record = await self.service.remember("Delete me")
        deleted = await self.service.delete(record.id)
        self.assertTrue(deleted)


if __name__ == "__main__":
    unittest.main()
