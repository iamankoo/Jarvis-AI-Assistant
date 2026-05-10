"""SQLite-backed repository for Jarvis memory records and profile state."""

import json
from typing import Any

from jarvis.memory.memory_models import AdvancedMemoryRecord, MemoryType
from jarvis.memory.memory_store import MemoryStore


class ConversationRepository:
    def __init__(self, store: MemoryStore) -> None:
        self.store = store

    def save(self, record: AdvancedMemoryRecord) -> None:
        with self.store.get_cursor() as cursor:
            cursor.execute(
                """
                INSERT OR REPLACE INTO memories (
                    id, memory_type, category, content, importance_score, access_count,
                    feedback_score, tags, attributes, created_at, updated_at, last_accessed
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.id,
                    record.memory_type.value,
                    record.category,
                    record.content,
                    record.importance_score,
                    record.access_count,
                    record.feedback_score,
                    json.dumps(record.tags),
                    json.dumps(record.attributes),
                    record.created_at.isoformat(),
                    record.updated_at.isoformat(),
                    record.last_accessed.isoformat(),
                ),
            )

    def get(self, memory_id: str) -> AdvancedMemoryRecord | None:
        with self.store.get_cursor() as cursor:
            cursor.execute("SELECT * FROM memories WHERE id = ?", (memory_id,))
            row = cursor.fetchone()
            if not row:
                return None
            return self._row_to_record(row)

    def get_recent(self, limit: int = 10, memory_type: MemoryType | None = None) -> list[AdvancedMemoryRecord]:
        with self.store.get_cursor() as cursor:
            if memory_type:
                cursor.execute(
                    "SELECT * FROM memories WHERE memory_type = ? ORDER BY created_at DESC LIMIT ?",
                    (memory_type.value, limit)
                )
            else:
                cursor.execute(
                    "SELECT * FROM memories ORDER BY created_at DESC LIMIT ?",
                    (limit,)
                )
            rows = cursor.fetchall()
            return [self._row_to_record(row) for row in reversed(rows)]

    def get_all(self) -> list[AdvancedMemoryRecord]:
        with self.store.get_cursor() as cursor:
            cursor.execute("SELECT * FROM memories ORDER BY created_at ASC")
            rows = cursor.fetchall()
            return [self._row_to_record(row) for row in rows]

    def delete(self, memory_id: str) -> bool:
        with self.store.get_cursor() as cursor:
            cursor.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
            return cursor.rowcount > 0

    def update_profile(self, key: str, value: Any) -> None:
        with self.store.get_cursor() as cursor:
            cursor.execute(
                "INSERT OR REPLACE INTO profile (key, value) VALUES (?, ?)",
                (key, json.dumps(value)),
            )

    def get_profile(self) -> dict[str, Any]:
        with self.store.get_cursor() as cursor:
            cursor.execute("SELECT key, value FROM profile")
            rows = cursor.fetchall()
            return {row[0]: json.loads(row[1]) for row in rows}

    def _row_to_record(self, row: tuple) -> AdvancedMemoryRecord:
        from datetime import datetime
        return AdvancedMemoryRecord(
            id=row[0],
            memory_type=MemoryType(row[1]),
            category=row[2],
            content=row[3],
            importance_score=row[4],
            access_count=row[5],
            feedback_score=row[6],
            tags=json.loads(row[7]),
            attributes=json.loads(row[8]),
            created_at=datetime.fromisoformat(row[9]),
            updated_at=datetime.fromisoformat(row[10]),
            last_accessed=datetime.fromisoformat(row[11]),
        )
