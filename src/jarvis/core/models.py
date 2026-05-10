"""Shared Pydantic data contracts for Jarvis core request, response, and event flows."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, cast
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


def utc_now() -> datetime:
    """Return the current UTC timestamp for model defaults."""
    return datetime.now(timezone.utc)


class JarvisModel(BaseModel):
    """Base Pydantic configuration shared across Jarvis core models."""

    model_config = ConfigDict(validate_assignment=True, extra="forbid")


class LanguageStyle(str, Enum):
    ENGLISH = "english"
    HINDI = "hindi"
    HINGLISH = "hinglish"


class LanguageProfile(JarvisModel):
    style: LanguageStyle
    code: str
    confidence: float

    def to_dict(self) -> dict[str, Any]:
        return cast(dict[str, Any], self.model_dump(mode="json"))


class AssistantRequest(JarvisModel):
    session_id: str
    text: str
    source: str = "text"
    metadata: dict[str, Any] = Field(default_factory=dict)
    received_at: datetime = Field(default_factory=utc_now)


class AgentDirective(JarvisModel):
    name: str
    objective: str
    reason: str
    confidence: float = 0.6

    def to_dict(self) -> dict[str, Any]:
        return cast(dict[str, Any], self.model_dump(mode="json"))


class AutomationAction(JarvisModel):
    name: str
    parameters: dict[str, Any]
    dry_run: bool = True
    requires_confirmation: bool = False
    status: str = "planned"
    result: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return cast(dict[str, Any], self.model_dump(mode="json"))


class MemoryRecord(JarvisModel):
    id: str
    category: str
    content: str
    importance: float
    tags: list[str] = Field(default_factory=list)
    attributes: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)

    @classmethod
    def create(
        cls,
        *,
        category: str,
        content: str,
        importance: float,
        tags: list[str] | None = None,
        attributes: dict[str, Any] | None = None,
    ) -> "MemoryRecord":
        return cls(
            id=uuid4().hex,
            category=category,
            content=content,
            importance=importance,
            tags=tags or [],
            attributes=attributes or {},
        )

    def touch(self) -> None:
        self.updated_at = utc_now()

    def to_dict(self) -> dict[str, Any]:
        return cast(dict[str, Any], self.model_dump(mode="json"))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MemoryRecord":
        return cls.model_validate(data)


class AssistantResponse(JarvisModel):
    text: str
    style: LanguageStyle
    provider: str
    mood: str
    agent_route: list[str]
    memory_refs: list[str] = Field(default_factory=list)
    automation_actions: list[AutomationAction] = Field(default_factory=list)
    thoughts: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)

    def to_dict(self) -> dict[str, Any]:
        return cast(dict[str, Any], self.model_dump(mode="json"))


class Event(JarvisModel):
    type: str
    payload: dict[str, Any]
    id: str = Field(default_factory=lambda: uuid4().hex)
    created_at: datetime = Field(default_factory=utc_now)

    def to_dict(self) -> dict[str, Any]:
        return cast(dict[str, Any], self.model_dump(mode="json"))
