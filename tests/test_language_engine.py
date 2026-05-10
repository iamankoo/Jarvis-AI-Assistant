from __future__ import annotations

import sys
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jarvis.core.models import LanguageStyle
from jarvis.speech.engine import GreetingEngine, LanguageEngine, WakeWordEngine


class LanguageEngineTests(unittest.TestCase):
    def test_detects_hinglish(self) -> None:
        engine = LanguageEngine()
        profile = engine.detect("Aaj weather kaisa hai boss?")
        self.assertEqual(profile.style, LanguageStyle.HINGLISH)

    def test_detects_hindi_script(self) -> None:
        engine = LanguageEngine()
        profile = engine.detect("आज मौसम कैसा है?")
        self.assertEqual(profile.style, LanguageStyle.HINDI)

    def test_keeps_plain_english_as_english(self) -> None:
        engine = LanguageEngine()
        profile = engine.detect("Prepare my day and check my schedule")
        self.assertEqual(profile.style, LanguageStyle.ENGLISH)

    def test_wake_word_stripping(self) -> None:
        wake = WakeWordEngine(["hello jarvis", "jarvis"])
        self.assertTrue(wake.matches("Hello Jarvis open chrome"))
        self.assertEqual(wake.strip("Hello Jarvis open chrome"), "open chrome")

    def test_greeting_returns_text(self) -> None:
        greeting = GreetingEngine().compose(
            LanguageEngine().detect("hello jarvis"),
            {"interaction_count": 3},
            "neutral",
        )
        self.assertTrue(isinstance(greeting, str))
        self.assertTrue(len(greeting) > 10)


if __name__ == "__main__":
    unittest.main()
