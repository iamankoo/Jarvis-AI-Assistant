from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

from jarvis.core.models import AssistantRequest, AssistantResponse, LanguageStyle, MemoryRecord
from jarvis.memory.graph import KnowledgeGraph


STOP_WORDS = {
    "the",
    "a",
    "an",
    "and",
    "or",
    "to",
    "for",
    "of",
    "is",
    "are",
    "please",
    "jarvis",
    "sir",
    "boss",
}


class MemoryManager:
    def __init__(self, memory_file: Path) -> None:
        self.memory_file = memory_file
        self.records: list[MemoryRecord] = []
        self.profile: dict[str, Any] = {
            "interaction_count": 0,
            "language_counts": {},
            "habit_counts": {},
            "preferred_style": LanguageStyle.ENGLISH.value,
        }
        self.graph = KnowledgeGraph()
        self._load()

    def _rebuild_graph(self) -> None:
        self.graph = KnowledgeGraph()
        for record in self.records:
            self.graph.index(record)

    def _load(self) -> None:
        if not self.memory_file.exists():
            self._save()
            return

        payload = json.loads(self.memory_file.read_text(encoding="utf-8"))
        self.records = [MemoryRecord.from_dict(item) for item in payload.get("memories", [])]
        self.profile.update(payload.get("profile", {}))
        self._rebuild_graph()

    def _save(self) -> None:
        payload = {
            "profile": self.profile,
            "memories": [record.to_dict() for record in self.records],
            "knowledge_graph": self.graph.snapshot(),
        }
        self.memory_file.parent.mkdir(parents=True, exist_ok=True)
        self.memory_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    def _tokenize(self, text: str) -> Counter[str]:
        tokens = re.findall(r"[A-Za-z0-9\u0900-\u097F']+", text.lower())
        filtered = [token for token in tokens if token not in STOP_WORDS and len(token) > 2]
        return Counter(filtered)

    def _extract_tags(self, text: str) -> list[str]:
        counts = self._tokenize(text)
        return [token for token, _ in counts.most_common(6)]

    def _score(self, query: str, record: MemoryRecord) -> float:
        left = self._tokenize(query)
        right = self._tokenize(record.content)
        if not left or not right:
            return 0.0

        shared = sum(min(left[token], right[token]) for token in left if token in right)
        magnitude = math.sqrt(sum(value * value for value in left.values())) * math.sqrt(
            sum(value * value for value in right.values())
        )
        if magnitude == 0:
            return 0.0
        return (shared / magnitude) + record.importance * 0.15

    def remember(
        self,
        content: str,
        *,
        category: str = "note",
        importance: float = 0.5,
        tags: list[str] | None = None,
        attributes: dict[str, Any] | None = None,
    ) -> MemoryRecord:
        record = MemoryRecord.create(
            category=category,
            content=content,
            importance=max(0.0, min(1.0, importance)),
            tags=tags or self._extract_tags(content),
            attributes=attributes,
        )
        self.records.append(record)
        self.graph.index(record)
        self._save()
        return record

    def record_interaction(
        self,
        request: AssistantRequest,
        response: AssistantResponse,
        style: LanguageStyle,
        route: list[str],
    ) -> MemoryRecord:
        content = f"user: {request.text}\nassistant: {response.text}"
        importance = 0.55
        if any(keyword in request.text.lower() for keyword in ("remember", "important", "preference", "always")):
            importance = 0.82

        record = self.remember(
            content,
            category="conversation",
            importance=importance,
            tags=self._extract_tags(request.text) + [style.value],
            attributes={
                "session_id": request.session_id,
                "source": request.source,
                "provider": response.provider,
                "agent_route": route,
            },
        )

        self.profile["interaction_count"] = int(self.profile.get("interaction_count", 0)) + 1
        language_counts = dict(self.profile.get("language_counts", {}))
        language_counts[style.value] = int(language_counts.get(style.value, 0)) + 1
        self.profile["language_counts"] = language_counts
        preferred_style = max(language_counts, key=language_counts.get)
        if language_counts.get(style.value, 0) == language_counts.get(preferred_style, 0):
            preferred_style = style.value
        self.profile["preferred_style"] = preferred_style

        habit_counts = dict(self.profile.get("habit_counts", {}))
        for tag in self._extract_tags(request.text):
            habit_counts[tag] = int(habit_counts.get(tag, 0)) + 1
        self.profile["habit_counts"] = habit_counts

        if request.source.startswith("voice"):
            voice_profile = dict(self.profile.get("voice_profile", {}))
            voice_profile["interaction_count"] = int(voice_profile.get("interaction_count", 0)) + 1
            voice_profile["last_style"] = style.value
            voice_profile["last_backend"] = request.metadata.get("transcription_backend")
            voice_profile["last_source"] = request.source
            phrases = dict(voice_profile.get("phrases", {}))
            for tag in self._extract_tags(request.text):
                phrases[tag] = int(phrases.get(tag, 0)) + 1
            voice_profile["phrases"] = phrases
            self.profile["voice_profile"] = voice_profile

        self._save()
        return record

    def search(self, query: str, limit: int = 5) -> list[MemoryRecord]:
        scored = [(self._score(query, record), record) for record in self.records]
        scored.sort(key=lambda item: item[0], reverse=True)
        return [record for score, record in scored if score > 0][:limit]

    def recent(self, limit: int = 10, session_id: str | None = None) -> list[MemoryRecord]:
        if not session_id:
            return self.records[-limit:]
        filtered = [record for record in self.records if record.attributes.get("session_id") == session_id]
        return filtered[-limit:]

    def update(
        self,
        memory_id: str,
        *,
        content: str | None = None,
        importance: float | None = None,
        tags: list[str] | None = None,
    ) -> MemoryRecord | None:
        for record in self.records:
            if record.id != memory_id:
                continue
            if content is not None:
                record.content = content
            if importance is not None:
                record.importance = max(0.0, min(1.0, importance))
            if tags is not None:
                record.tags = tags
            record.touch()
            self._rebuild_graph()
            self._save()
            return record
        return None

    def delete(self, memory_id: str) -> bool:
        before = len(self.records)
        self.records = [record for record in self.records if record.id != memory_id]
        if len(self.records) == before:
            return False
        self._rebuild_graph()
        self._save()
        return True

    def build_context(self, query: str, limit: int = 5) -> list[str]:
        memories = self.search(query, limit=limit)
        return [f"[{record.category}] {record.content}" for record in memories]

    def snapshot(self, limit: int = 20) -> dict[str, Any]:
        return {
            "profile": self.profile,
            "memories": [record.to_dict() for record in self.records[-limit:]],
            "knowledge_graph": self.graph.snapshot(),
        }
