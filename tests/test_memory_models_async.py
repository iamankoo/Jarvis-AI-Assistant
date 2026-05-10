"""Async contract tests for Jarvis persistent Pydantic memory models."""

from __future__ import annotations

import unittest
from datetime import datetime

from jarvis.memory.memory_models import AdvancedMemoryRecord, MemoryType, utc_now


class MemoryModelsAsyncTests(unittest.IsolatedAsyncioTestCase):
    async def test_utc_now_public_method(self) -> None:
        self.assertIsInstance(utc_now(), datetime)

    async def test_advanced_memory_record_create_public_method(self) -> None:
        record = AdvancedMemoryRecord.create(category="conversation", content="Hello Jarvis")
        self.assertEqual(record.memory_type, MemoryType.EPISODIC)

    async def test_advanced_memory_record_touch_public_method(self) -> None:
        record = AdvancedMemoryRecord.create(category="conversation", content="Touch this")
        original_access_count = record.access_count
        record.touch()
        self.assertEqual(record.access_count, original_access_count + 1)

    async def test_advanced_memory_record_to_dict_public_method(self) -> None:
        record = AdvancedMemoryRecord.create(category="conversation", content="Serialize this")
        self.assertEqual(record.to_dict()["content"], "Serialize this")

    async def test_advanced_memory_record_from_dict_public_method(self) -> None:
        original = AdvancedMemoryRecord.create(
            category="conversation",
            content="Deserialize this",
            memory_type=MemoryType.SEMANTIC,
        )
        restored = AdvancedMemoryRecord.from_dict(original.to_dict())
        self.assertEqual(restored.memory_type, MemoryType.SEMANTIC)


if __name__ == "__main__":
    unittest.main()
