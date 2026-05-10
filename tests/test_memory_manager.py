from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jarvis.core.models import AssistantRequest, AssistantResponse, LanguageStyle
from jarvis.memory.manager import MemoryManager


class MemoryManagerTests(unittest.TestCase):
    def test_memory_lifecycle(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            file_path = Path(temp_dir) / "memory.json"
            memory = MemoryManager(file_path)

            created = memory.remember("Remember that I prefer evening planning sessions.", importance=0.9)
            self.assertEqual(len(memory.records), 1)

            found = memory.search("planning sessions")
            self.assertEqual(found[0].id, created.id)

            updated = memory.update(created.id, content="Remember that I prefer morning planning sessions.")
            self.assertIsNotNone(updated)
            self.assertIn("morning", updated.content)

            deleted = memory.delete(created.id)
            self.assertTrue(deleted)

    def test_record_interaction_updates_profile(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            memory = MemoryManager(Path(temp_dir) / "memory.json")
            request = AssistantRequest(session_id="boss", text="Aaj mera schedule batao")
            response = AssistantResponse(
                text="Boss, aapka schedule ready hai.",
                style=LanguageStyle.HINGLISH,
                provider="mock",
                mood="neutral",
                agent_route=["planner", "scheduler"],
            )
            memory.record_interaction(request, response, LanguageStyle.HINGLISH, ["planner", "scheduler"])
            self.assertEqual(memory.profile["preferred_style"], LanguageStyle.HINGLISH.value)

    def test_voice_interaction_updates_voice_profile(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            memory = MemoryManager(Path(temp_dir) / "memory.json")
            request = AssistantRequest(
                session_id="boss",
                text="Jarvis aaj weather kaisa hai",
                source="voice.command",
                metadata={"transcription_backend": "faster-whisper"},
            )
            response = AssistantResponse(
                text="Boss, aaj mausam theek rahega.",
                style=LanguageStyle.HINGLISH,
                provider="mock",
                mood="neutral",
                agent_route=["planner", "conversation"],
            )
            memory.record_interaction(request, response, LanguageStyle.HINGLISH, ["planner", "conversation"])
            self.assertEqual(memory.profile["voice_profile"]["last_backend"], "faster-whisper")
            self.assertGreater(memory.profile["voice_profile"]["interaction_count"], 0)


if __name__ == "__main__":
    unittest.main()
