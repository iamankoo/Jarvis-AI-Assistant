"""Async contract tests for Jarvis core Pydantic data models."""

from __future__ import annotations

import unittest
from datetime import datetime, timezone

from jarvis.core.models import (
    AgentDirective,
    AssistantResponse,
    AutomationAction,
    Event,
    LanguageProfile,
    LanguageStyle,
    MemoryRecord,
    utc_now,
)


class CoreModelsAsyncTests(unittest.IsolatedAsyncioTestCase):
    async def test_utc_now_public_method(self) -> None:
        self.assertIsInstance(utc_now(), datetime)

    async def test_language_profile_to_dict_public_method(self) -> None:
        profile = LanguageProfile(style=LanguageStyle.HINGLISH, code="hi-IN", confidence=0.88)
        self.assertEqual(profile.to_dict()["style"], LanguageStyle.HINGLISH.value)

    async def test_agent_directive_to_dict_public_method(self) -> None:
        directive = AgentDirective(name="planner", objective="prepare", reason="task planning")
        self.assertEqual(directive.to_dict()["name"], "planner")

    async def test_automation_action_to_dict_public_method(self) -> None:
        action = AutomationAction(name="open_url", parameters={"url": "https://example.com"})
        self.assertEqual(action.to_dict()["parameters"]["url"], "https://example.com")

    async def test_memory_record_create_public_method(self) -> None:
        record = MemoryRecord.create(category="note", content="Remember this", importance=0.7)
        self.assertEqual(record.category, "note")

    async def test_memory_record_touch_public_method(self) -> None:
        record = MemoryRecord.create(category="note", content="Touch me", importance=0.6)
        original_updated_at = record.updated_at
        record.touch()
        self.assertGreaterEqual(record.updated_at, original_updated_at)

    async def test_memory_record_to_dict_public_method(self) -> None:
        record = MemoryRecord.create(category="note", content="Serialize", importance=0.5)
        payload = record.to_dict()
        self.assertEqual(payload["content"], "Serialize")

    async def test_memory_record_from_dict_public_method(self) -> None:
        now = datetime.now(timezone.utc).isoformat()
        record = MemoryRecord.from_dict(
            {
                "id": "abc123",
                "category": "note",
                "content": "Deserialize",
                "importance": 0.5,
                "tags": ["tag"],
                "attributes": {"source": "test"},
                "created_at": now,
                "updated_at": now,
            }
        )
        self.assertEqual(record.id, "abc123")

    async def test_assistant_response_to_dict_public_method(self) -> None:
        response = AssistantResponse(
            text="Ready.",
            style=LanguageStyle.ENGLISH,
            provider="mock",
            mood="neutral",
            agent_route=["planner"],
        )
        self.assertEqual(response.to_dict()["provider"], "mock")

    async def test_event_to_dict_public_method(self) -> None:
        event = Event(type="system.online", payload={"ok": True})
        self.assertEqual(event.to_dict()["type"], "system.online")


if __name__ == "__main__":
    unittest.main()
