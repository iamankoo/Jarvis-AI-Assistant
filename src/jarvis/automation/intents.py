from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


APP_ALIASES = {
    "chrome": "chrome",
    "google chrome": "chrome",
    "whatsapp": "whatsapp",
    "vs code": "code",
    "vscode": "code",
    "code": "code",
    "youtube": "youtube",
    "downloads": "downloads",
}

WEB_ALIASES = {
    "youtube": "https://youtube.com",
    "google": "https://google.com",
    "whatsapp": "https://web.whatsapp.com",
}

STOP_PHRASES = {"jarvis stop", "stop jarvis", "jarvis pause", "jarvis chup", "jarvis bas"}
FOLLOW_UP_MESSAGE_PREFIXES = ("bolna ", "message ", "reply ", "kehna ")


@dataclass(slots=True)
class IntentContext:
    last_domain: str | None = None
    last_target: str | None = None
    last_slots: dict[str, Any] = field(default_factory=dict)
    pending_message: dict[str, Any] | None = None


@dataclass(slots=True)
class ParsedIntent:
    name: str
    normalized_text: str
    slots: dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.7
    requires_confirmation: bool = False
    context_domain: str | None = None
    raw_text: str = ""


class HinglishIntentParser:
    def __init__(self, workspace_root: Path) -> None:
        self.workspace_root = workspace_root

    def parse(self, text: str, context: IntentContext | None = None) -> ParsedIntent | None:
        raw = text.strip()
        lowered = raw.lower().strip()
        normalized = self._normalize(lowered)

        if lowered in STOP_PHRASES:
            return ParsedIntent(name="interrupt_speech", normalized_text=normalized, raw_text=raw, context_domain="speech")

        if context and context.last_domain == "volume" and any(phrase in lowered for phrase in ("aur kam karo", "thoda aur kam")):
            return ParsedIntent(
                name="set_volume",
                normalized_text=normalized,
                raw_text=raw,
                slots={"direction": "down", "steps": 2},
                context_domain="volume",
            )

        if self._contains_any(lowered, ("volume", "sound", "awaaz")):
            if self._contains_any(lowered, ("kam karo", "decrease", "lower", "mute")):
                steps = 3 if "mute" in lowered else 2 if "aur" in lowered else 1
                return ParsedIntent(
                    name="set_volume",
                    normalized_text=normalized,
                    raw_text=raw,
                    slots={"direction": "down", "steps": steps},
                    context_domain="volume",
                )
            if self._contains_any(lowered, ("badh", "increase", "raise", "up")):
                steps = 2 if "aur" in lowered else 1
                return ParsedIntent(
                    name="set_volume",
                    normalized_text=normalized,
                    raw_text=raw,
                    slots={"direction": "up", "steps": steps},
                    context_domain="volume",
                )

        if self._contains_any(lowered, ("brightness", "screen")) and self._contains_any(lowered, ("kam", "low", "decrease", "badh", "increase")):
            direction = "down" if self._contains_any(lowered, ("kam", "decrease", "low")) else "up"
            return ParsedIntent(
                name="set_brightness",
                normalized_text=normalized,
                raw_text=raw,
                slots={"direction": direction, "steps": 2 if "aur" in lowered else 1},
                context_domain="brightness",
            )

        if self._contains_any(lowered, ("pause music", "music pause", "gaana pause", "music stop", "gaana band")):
            return ParsedIntent(name="media_pause", normalized_text=normalized, raw_text=raw, context_domain="media")

        if self._contains_any(lowered, ("play music", "music play", "gaana chalao", "play song")):
            return ParsedIntent(name="play_music", normalized_text=normalized, raw_text=raw, context_domain="media")

        if lowered.startswith("search ") or "search this on google" in lowered or "google search" in lowered:
            query = raw[7:].strip() if lowered.startswith("search ") else raw.replace("search this on google", "").replace("google search", "").strip()
            if query:
                return ParsedIntent(
                    name="search_web",
                    normalized_text=normalized,
                    raw_text=raw,
                    slots={"query": query},
                    context_domain="browser",
                )

        if self._contains_any(lowered, ("google", "search")) and "par" not in lowered and "ko" not in lowered and "query" not in lowered:
            search_target = re.sub(r".*?(search|google)", "", raw, flags=re.IGNORECASE).strip(" :-")
            if search_target:
                return ParsedIntent(
                    name="search_web",
                    normalized_text=normalized,
                    raw_text=raw,
                    slots={"query": search_target},
                    context_domain="browser",
                )

        if self._contains_any(lowered, ("downloads folder", "downloads kholo", "mera downloads")):
            return ParsedIntent(
                name="open_folder",
                normalized_text=normalized,
                raw_text=raw,
                slots={"target": "downloads"},
                context_domain="files",
            )

        project = self._extract_project(raw)
        if project:
            return ParsedIntent(
                name="continue_project",
                normalized_text=normalized,
                raw_text=raw,
                slots={"project": project},
                context_domain="project",
            )

        if self._contains_any(lowered, ("focus mode", "study environment", "study setup", "focus environment")):
            workflow = "focus_mode" if "focus" in lowered else "prepare_study_environment"
            return ParsedIntent(
                name="run_workflow",
                normalized_text=normalized,
                raw_text=raw,
                slots={"workflow": workflow},
                context_domain="workflow",
            )

        message_intent = self._parse_message(raw, lowered, context)
        if message_intent:
            return message_intent

        if self._contains_any(lowered, ("shutdown", "system band", "laptop band")):
            minutes = self._extract_minutes(lowered) or 0
            return ParsedIntent(
                name="shutdown_system",
                normalized_text=normalized,
                raw_text=raw,
                slots={"minutes": minutes},
                requires_confirmation=True,
                context_domain="system",
            )

        if self._contains_any(lowered, ("restart", "reboot")):
            return ParsedIntent(
                name="restart_system",
                normalized_text=normalized,
                raw_text=raw,
                requires_confirmation=True,
                context_domain="system",
            )

        if self._contains_any(lowered, ("lock screen", "screen lock", "lock karo")):
            return ParsedIntent(
                name="lock_screen",
                normalized_text=normalized,
                raw_text=raw,
                requires_confirmation=True,
                context_domain="system",
            )

        app_or_site = self._extract_open_target(lowered)
        if app_or_site:
            return app_or_site

        if self._contains_any(lowered, ("reply to this message", "reply to this", "is message ka reply")):
            return ParsedIntent(
                name="reply_message",
                normalized_text=normalized,
                raw_text=raw,
                slots={"platform": context.pending_message["platform"] if context and context.pending_message else None},
                requires_confirmation=True,
                context_domain="messaging",
            )

        return None

    def update_context(self, context: IntentContext, intent: ParsedIntent) -> IntentContext:
        context.last_domain = intent.context_domain
        context.last_slots = dict(intent.slots)
        if intent.context_domain in {"volume", "brightness"}:
            context.last_target = intent.context_domain
        if intent.name == "send_message":
            context.pending_message = dict(intent.slots)
        return context

    def _normalize(self, text: str) -> str:
        replacements = {
            "kholo": "open",
            "khol do": "open",
            "band karo": "stop",
            "kam karo": "decrease",
            "badhado": "increase",
            "badhao": "increase",
            "bhejo": "send",
            "yaad dilao": "remind",
            "yaad dilana": "remind",
            "call lagao": "call",
            "play karo": "play",
            "continue karo": "continue",
        }
        normalized = text
        for source, target in replacements.items():
            normalized = normalized.replace(source, target)
        return re.sub(r"\s+", " ", normalized).strip()

    def _extract_open_target(self, lowered: str) -> ParsedIntent | None:
        if not self._contains_any(lowered, ("open", "kholo", "khol", "launch")):
            return None
        for alias, canonical in APP_ALIASES.items():
            if alias in lowered:
                if canonical in WEB_ALIASES:
                    return ParsedIntent(
                        name="open_url",
                        normalized_text=lowered,
                        raw_text=lowered,
                        slots={"url": WEB_ALIASES[canonical], "target": canonical},
                        context_domain="browser",
                    )
                return ParsedIntent(
                    name="open_application",
                    normalized_text=lowered,
                    raw_text=lowered,
                    slots={"name": canonical},
                    context_domain="application",
                )
        folder_match = re.search(r"open\s+(.+?)\s+folder", lowered)
        if folder_match:
            return ParsedIntent(
                name="open_folder",
                normalized_text=lowered,
                raw_text=lowered,
                slots={"target": folder_match.group(1).strip()},
                context_domain="files",
            )
        return None

    def _parse_message(self, raw: str, lowered: str, context: IntentContext | None) -> ParsedIntent | None:
        if any(lowered.startswith(prefix) for prefix in FOLLOW_UP_MESSAGE_PREFIXES) and context and context.pending_message:
            body = raw
            for prefix in FOLLOW_UP_MESSAGE_PREFIXES:
                if lowered.startswith(prefix):
                    body = raw[len(prefix):].strip()
                    break
            slots = dict(context.pending_message)
            slots["body"] = body
            return ParsedIntent(
                name="send_message",
                normalized_text=lowered,
                raw_text=raw,
                slots=slots,
                requires_confirmation=True,
                context_domain="messaging",
            )

        if not self._contains_any(lowered, ("message", "reply", "yaad dilao", "yaad dilana", "msg")):
            return None

        target_match = re.search(r"([A-Za-z][A-Za-z0-9_-]*)\s+ko\s+(?:message|msg|yaad dilao|yaad dilana|reply)", raw, flags=re.IGNORECASE)
        if target_match is None and "whatsapp" in lowered:
            target_match = re.search(r"whatsapp(?:\s+par)?\s+([A-Za-z][A-Za-z0-9_-]*)\s+ko", raw, flags=re.IGNORECASE)
        if target_match is None:
            target_match = re.search(r"(?:to)\s+([A-Za-z][A-Za-z0-9_-]*)", raw, flags=re.IGNORECASE)
        platform = "whatsapp" if "whatsapp" in lowered else "message"
        body_match = re.search(r"(?:message|bolna|kehna|yaad dilao(?:\ski)?)\s+(.+)$", raw, flags=re.IGNORECASE)
        body = body_match.group(1).strip() if body_match else None
        if body and body.lower() in {"bhejo", "send", "karo"}:
            body = None
        slots = {
            "platform": platform,
            "person": target_match.group(1) if target_match else None,
            "body": body,
            "time": self._extract_time(raw),
        }
        return ParsedIntent(
            name="send_message",
            normalized_text=lowered,
            raw_text=raw,
            slots=slots,
            requires_confirmation=True,
            context_domain="messaging",
        )

    def _extract_time(self, text: str) -> str | None:
        match = re.search(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm|baje)?\b", text, flags=re.IGNORECASE)
        if not match:
            return None
        hour = match.group(1)
        minute = match.group(2) or "00"
        suffix = match.group(3) or ""
        return f"{hour}:{minute} {suffix}".strip()

    def _extract_minutes(self, text: str) -> int | None:
        match = re.search(r"(\d+)\s*minute", text)
        if match:
            return int(match.group(1))
        return None

    def _extract_project(self, raw: str) -> str | None:
        lowered = raw.lower()
        if "continue" not in lowered and "project" not in lowered:
            return None
        if "indo pay" in lowered or "indo-pay" in lowered:
            return "indo-pay"
        match = re.search(r"continue\s+([A-Za-z0-9 _-]+)", raw, flags=re.IGNORECASE)
        if match:
            return match.group(1).strip().replace(" project", "")
        return None

    @staticmethod
    def _contains_any(text: str, needles: tuple[str, ...]) -> bool:
        return any(needle in text for needle in needles)
