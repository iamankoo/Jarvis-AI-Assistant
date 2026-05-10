from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    session_id: str = Field(default="boss")
    text: str
    execute: bool = False
    mood: str = "neutral"
    local_only: bool = False
    screen_text: str | None = None


class MemoryCreateRequest(BaseModel):
    content: str
    category: str = "note"
    importance: float = 0.5
    tags: list[str] = Field(default_factory=list)
    attributes: dict[str, Any] = Field(default_factory=dict)


class MemoryUpdateRequest(BaseModel):
    content: str | None = None
    importance: float | None = None
    tags: list[str] | None = None


class WakeRequest(BaseModel):
    mood: str = "neutral"
    session_id: str = "boss"


class VoiceControlRequest(BaseModel):
    session_id: str = "boss"
    mood: str = "neutral"
