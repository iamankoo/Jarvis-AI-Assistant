"""Persistent Pydantic memory record contracts used by Jarvis storage and retrieval layers."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, cast
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


def utc_now() -> datetime:
    """Return the current UTC timestamp for memory model defaults."""
    return datetime.now(timezone.utc)


class MemoryModel(BaseModel):
    """Base Pydantic configuration shared across Jarvis memory models."""

    model_config = ConfigDict(validate_assignment=True, extra="forbid")


class MemoryType(str, Enum):
    SHORT_TERM = "short_term_memory"
    EPISODIC = "episodic_memory"
    SEMANTIC = "semantic_memory"
    PROCEDURAL = "procedural_memory"
    FEEDBACK = "feedback_memory"


class AdvancedMemoryRecord(MemoryModel):
    id: str
    memory_type: MemoryType
    category: str
    content: str
    importance_score: float
    access_count: int = 0
    feedback_score: float = 0.0
    tags: list[str] = Field(default_factory=list)
    attributes: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
    last_accessed: datetime = Field(default_factory=utc_now)

    @classmethod
    def create(
        cls,
        *,
        memory_type: MemoryType = MemoryType.EPISODIC,
        category: str,
        content: str,
        importance_score: float = 0.5,
        tags: list[str] | None = None,
        attributes: dict[str, Any] | None = None,
    ) -> "AdvancedMemoryRecord":
        return cls(
            id=uuid4().hex,
            memory_type=memory_type,
            category=category,
            content=content,
            importance_score=max(0.0, min(1.0, importance_score)),
            tags=tags or [],
            attributes=attributes or {},
        )

    def touch(self) -> None:
        self.updated_at = utc_now()
        self.access_count += 1
        self.last_accessed = utc_now()

    def to_dict(self) -> dict[str, Any]:
        return cast(dict[str, Any], self.model_dump(mode="json"))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AdvancedMemoryRecord":
        if "last_accessed" not in data and "updated_at" in data:
            data = {**data, "last_accessed": data["updated_at"]}
        return cls.model_validate(data)
