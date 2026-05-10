"""Async runtime and orchestrator tests."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from jarvis.config import JarvisSettings
from jarvis.runtime import build_runtime


class OrchestratorTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.settings = JarvisSettings(
            storage_dir=Path(self.temp_dir.name),
            memory_file=Path(self.temp_dir.name) / "memory.json",
            plugin_dir=Path(self.temp_dir.name) / "plugins",
            ui_dir=Path(__file__).resolve().parents[1] / "src" / "jarvis" / "ui" / "assets",
            workspace_root=Path(self.temp_dir.name),
            default_provider="mock",
            fallback_providers=["mock"],
        )
        self.runtime = build_runtime(self.settings)

    async def asyncTearDown(self) -> None:
        self.runtime.memory.sqlite_store.close()
        self.temp_dir.cleanup()

    async def test_startup_public_method(self) -> None:
        await self.runtime.startup()
        history = self.runtime.event_bus.history(limit=5)
        self.assertTrue(any(event.type == "system.online" for event in history))

    async def test_wake_public_method(self) -> None:
        response = await self.runtime.wake(session_id="boss", mood="neutral")
        self.assertEqual(response.provider, "system")
        self.assertIn("Jarvis", response.text)

    async def test_process_text_public_method(self) -> None:
        response = await self.runtime.process_text(
            session_id="boss",
            text="Prepare my day and check my schedule",
        )
        self.assertTrue(len(response.agent_route) >= 1)
        memories = await self.runtime.memory.recent(limit=10, session_id="boss")
        self.assertTrue(memories)

    async def test_state_snapshot_public_method(self) -> None:
        snapshot = await self.runtime.state_snapshot()
        self.assertIn("profile", snapshot)
        self.assertIn("voice", snapshot)


if __name__ == "__main__":
    unittest.main()
