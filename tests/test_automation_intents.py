from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jarvis.automation.engine import AutomationEngine, DesktopAdapter
from jarvis.automation.intents import HinglishIntentParser, IntentContext
from jarvis.config import JarvisSettings
from jarvis.workflows.engine import WorkflowEngine


class AutomationIntentTests(unittest.TestCase):
    def test_hinglish_volume_intent(self) -> None:
        parser = HinglishIntentParser(Path.cwd())
        intent = parser.parse("Jarvis volume kam karo", IntentContext())
        self.assertIsNotNone(intent)
        self.assertEqual(intent.name, "set_volume")
        self.assertEqual(intent.slots["direction"], "down")

    def test_contextual_follow_up_volume(self) -> None:
        parser = HinglishIntentParser(Path.cwd())
        context = IntentContext(last_domain="volume")
        intent = parser.parse("thoda aur kam karo", context)
        self.assertIsNotNone(intent)
        self.assertEqual(intent.name, "set_volume")
        self.assertEqual(intent.slots["steps"], 2)

    def test_message_follow_up_uses_previous_target(self) -> None:
        parser = HinglishIntentParser(Path.cwd())
        context = IntentContext(pending_message={"platform": "whatsapp", "person": "Rishii"})
        intent = parser.parse("bolna 8 baje aana", context)
        self.assertIsNotNone(intent)
        self.assertEqual(intent.name, "send_message")
        self.assertEqual(intent.slots["person"], "Rishii")
        self.assertIn("8 baje", intent.slots["body"])

    def test_message_target_extraction(self) -> None:
        parser = HinglishIntentParser(Path.cwd())
        intent = parser.parse("Rishii ko message bhejo", IntentContext())
        self.assertIsNotNone(intent)
        self.assertEqual(intent.slots["person"], "Rishii")
        self.assertIsNone(intent.slots["body"])

    def test_continue_project_workflow(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            (workspace / "indo-pay").mkdir()
            engine = WorkflowEngine(workspace)
            suggestion = engine.suggest("Jarvis continue Indo Pay")
            self.assertIsNotNone(suggestion)
            self.assertEqual(suggestion["name"], "continue_project")
            self.assertTrue(suggestion["project"].endswith("indo-pay"))

    def test_engine_plans_project_actions(self) -> None:
        class FakeAdapter(DesktopAdapter):
            def __init__(self, workspace_root: Path) -> None:
                super().__init__(workspace_root)

        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            (workspace / "indo-pay").mkdir()
            settings = JarvisSettings(workspace_root=workspace)
            engine = AutomationEngine(settings, adapter=FakeAdapter(workspace))
            actions = engine.plan("Jarvis VS Code kholo aur Indo Pay continue karo")
            self.assertEqual(len(actions), 2)
            self.assertEqual(actions[1].name, "open_project_in_vscode")


if __name__ == "__main__":
    unittest.main()
