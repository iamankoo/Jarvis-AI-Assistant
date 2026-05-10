from __future__ import annotations

import re
from datetime import datetime

from jarvis.core.models import LanguageProfile, LanguageStyle
from jarvis.speech.wakeword import WakeWordEngine


HINGLISH_HINTS = {
    "aaj",
    "kaise",
    "kya",
    "bolo",
    "khol",
    "kholo",
    "band",
    "suno",
    "jaldi",
    "mera",
    "mujhe",
    "kaam",
    "batao",
    "kyun",
    "raha",
    "rahi",
    "hain",
    "hai",
}

HINDI_SCRIPT_PATTERN = re.compile(r"[\u0900-\u097F]")


class LanguageEngine:
    def detect(self, text: str) -> LanguageProfile:
        lowered = text.lower()
        tokens = set(re.findall(r"[a-zA-Z']+", lowered))

        if HINDI_SCRIPT_PATTERN.search(text):
            return LanguageProfile(style=LanguageStyle.HINDI, code="hi-IN", confidence=0.94)

        hinglish_overlap = len(tokens.intersection(HINGLISH_HINTS))
        if hinglish_overlap >= 2:
            return LanguageProfile(style=LanguageStyle.HINGLISH, code="hi-IN", confidence=0.84)

        if hinglish_overlap == 1 and len(tokens) <= 6:
            return LanguageProfile(style=LanguageStyle.HINGLISH, code="en-IN", confidence=0.68)

        return LanguageProfile(style=LanguageStyle.ENGLISH, code="en-IN", confidence=0.91)


class GreetingEngine:
    def compose(
        self,
        language: LanguageProfile,
        profile: dict[str, object],
        mood: str = "neutral",
    ) -> str:
        hour = datetime.now().hour
        interactions = int(profile.get("interaction_count", 0))

        time_bucket = "morning"
        if 12 <= hour < 17:
            time_bucket = "afternoon"
        elif hour >= 17:
            time_bucket = "evening"

        english = {
            "morning": [
                "Good morning sir, Jarvis is online.",
                "Hello boss, good morning. Systems are ready.",
                "Morning sir. Jarvis is up and listening.",
            ],
            "afternoon": [
                "Good afternoon sir, Jarvis is online.",
                "Hello boss, I am up and ready.",
                "Afternoon sir. What can I take care of for you?",
            ],
            "evening": [
                "Good evening sir, Jarvis is online.",
                "Evening boss. All systems are ready.",
                "Hello sir. Jarvis is online and listening.",
            ],
        }
        hinglish = {
            "morning": [
                "Good morning boss, Jarvis online hai.",
                "Namaste boss, subah ke liye systems ready hain.",
                "Morning sir, main sun raha hoon.",
            ],
            "afternoon": [
                "Good afternoon boss, Jarvis ready hai.",
                "Namaste sir, aapke liye sab kuch online hai.",
                "Boss, main active hoon. Kaise help karun?",
            ],
            "evening": [
                "Good evening boss, Jarvis online hai.",
                "Namaste boss, shaam ke liye systems ready hain.",
                "Sir, main active hoon. Bataiye kya karna hai.",
            ],
        }
        hindi = {
            "morning": [
                "\u0938\u0941\u092a\u094d\u0930\u092d\u093e\u0924 \u0938\u0930, \u091c\u093e\u0930\u094d\u0935\u093f\u0938 \u0911\u0928\u0932\u093e\u0907\u0928 \u0939\u0948\u0964",
                "\u0928\u092e\u0938\u094d\u0924\u0947 \u0938\u0930, \u092e\u0948\u0902 \u0924\u0948\u092f\u093e\u0930 \u0939\u0942\u0902\u0964",
            ],
            "afternoon": [
                "\u0928\u092e\u0938\u094d\u0924\u0947 \u0938\u0930, \u091c\u093e\u0930\u094d\u0935\u093f\u0938 \u0938\u0915\u094d\u0930\u093f\u092f \u0939\u0948\u0964",
                "\u0936\u0941\u092d \u0926\u094b\u092a\u0939\u0930 \u0938\u0930, \u092e\u0948\u0902 \u0924\u0948\u092f\u093e\u0930 \u0939\u0942\u0902\u0964",
            ],
            "evening": [
                "\u0936\u0941\u092d \u0938\u0902\u0927\u094d\u092f\u093e \u0938\u0930, \u091c\u093e\u0930\u094d\u0935\u093f\u0938 \u0911\u0928\u0932\u093e\u0907\u0928 \u0939\u0948\u0964",
                "\u0928\u092e\u0938\u094d\u0924\u0947 \u0938\u0930, \u092e\u0948\u0902 \u0906\u092a\u0915\u0940 \u0938\u0939\u093e\u092f\u0924\u093e \u0915\u0947 \u0932\u093f\u090f \u0924\u0948\u092f\u093e\u0930 \u0939\u0942\u0902\u0964",
            ],
        }

        if language.style == LanguageStyle.HINDI:
            options = hindi[time_bucket]
        elif language.style == LanguageStyle.HINGLISH:
            options = hinglish[time_bucket]
        else:
            options = english[time_bucket]

        if mood.lower() in {"tired", "stressed"} and language.style != LanguageStyle.HINDI:
            options = options + ["I am here, boss. We can take this one step at a time."]

        return options[interactions % len(options)]
