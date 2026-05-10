from __future__ import annotations

from collections import defaultdict

from jarvis.core.models import MemoryRecord


class KnowledgeGraph:
    def __init__(self) -> None:
        self._tag_index: dict[str, set[str]] = defaultdict(set)
        self._adjacency: dict[str, set[str]] = defaultdict(set)

    def index(self, record: MemoryRecord) -> None:
        for tag in record.tags:
            normalized = tag.lower()
            self._tag_index[normalized].add(record.id)

        for left in record.tags:
            for right in record.tags:
                if left != right:
                    self._adjacency[left.lower()].add(right.lower())

    def forget(self, memory_id: str) -> None:
        for ids in self._tag_index.values():
            ids.discard(memory_id)

    def related_tags(self, tag: str) -> list[str]:
        return sorted(self._adjacency.get(tag.lower(), set()))

    def search_by_tag(self, tag: str) -> list[str]:
        return sorted(self._tag_index.get(tag.lower(), set()))

    def snapshot(self) -> dict[str, object]:
        return {
            "tag_index": {key: sorted(value) for key, value in self._tag_index.items()},
            "adjacency": {key: sorted(value) for key, value in self._adjacency.items()},
        }
