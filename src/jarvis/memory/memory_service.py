"""Async-first memory service backed by SQLite and optional Chroma retrieval."""

from __future__ import annotations

import asyncio
import logging
import os
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

from jarvis.core.models import (
    AssistantRequest,
    AssistantResponse,
    LanguageStyle,
)
from jarvis.memory.conversation_repository import (
    ConversationRepository,
)
from jarvis.memory.embedding_service import (
    EmbeddingService,
)
from jarvis.memory.memory_models import (
    AdvancedMemoryRecord,
    MemoryType,
)
from jarvis.memory.memory_store import MemoryStore
from jarvis.memory.retrieval.compression import (
    MemoryCompressor,
)
from jarvis.memory.retrieval.ranker import (
    HybridRanker,
)
from jarvis.memory.vector_store import VectorStore

logger = logging.getLogger(__name__)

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

DEFAULT_PROFILE: dict[str, Any] = {
    "interaction_count": 0,
    "language_counts": {},
    "habit_counts": {},
    "preferred_style": LanguageStyle.ENGLISH.value,
}


class MemoryService:
    """Coordinates persistent memory, semantic retrieval, and profile adaptation."""

    def __init__(self, data_dir: Path) -> None:

        print("\n" + "=" * 60)
        print("MEMORY SERVICE BOOT START")
        print("=" * 60 + "\n")

        self.data_dir = data_dir

        # =====================================================
        # ENSURE DIRECTORIES EXIST
        # =====================================================

        print("[MEMORY] Creating data directories...")

        os.makedirs(self.data_dir, exist_ok=True)
        os.makedirs(
            self.data_dir / "chroma_db",
            exist_ok=True,
        )

        print("[OK] Data directories ready\n")

        # =====================================================
        # SQLITE STORE
        # =====================================================

        print("[MEMORY] Initializing SQLite MemoryStore...")
        t = time.time()

        db_path = self.data_dir / "jarvis_memory.db"

        print(f"[MEMORY] Database path: {db_path}")

        try:

            self.sqlite_store = MemoryStore(
                db_path
            )

            print(
                f"[OK] SQLite MemoryStore initialized "
                f"({time.time() - t:.2f}s)\n"
            )

        except Exception as exc:

            print(
                f"[FATAL] MemoryStore failed: {exc}"
            )

            raise

        # =====================================================
        # REPOSITORY
        # =====================================================

        print("[MEMORY] Initializing ConversationRepository...")
        t = time.time()

        self.repository = ConversationRepository(
            self.sqlite_store
        )

        print(
            f"[OK] ConversationRepository initialized "
            f"({time.time() - t:.2f}s)\n"
        )

        # =====================================================
        # EMBEDDING SERVICE
        # =====================================================

        print("[MEMORY] Initializing EmbeddingService...")
        t = time.time()

        try:

            self.embedding_service = EmbeddingService()

            print(
                f"[OK] EmbeddingService initialized "
                f"({time.time() - t:.2f}s)\n"
            )

        except Exception as exc:

            print(
                f"[WARNING] EmbeddingService failed: {exc}"
            )

            self.embedding_service = None

        # =====================================================
        # VECTOR STORE
        # =====================================================

        print("[MEMORY] Initializing VectorStore...")
        t = time.time()

        try:

            if self.embedding_service is not None:

                self.vector_store = VectorStore(
                    self.data_dir / "chroma_db",
                    self.embedding_service,
                )

                print(
                    f"[OK] VectorStore initialized "
                    f"({time.time() - t:.2f}s)\n"
                )

            else:

                self.vector_store = None

                print(
                    "[WARNING] VectorStore disabled\n"
                )

        except Exception as exc:

            print(
                f"[WARNING] VectorStore failed: {exc}"
            )

            self.vector_store = None

        # =====================================================
        # RANKER
        # =====================================================

        print("[MEMORY] Initializing HybridRanker...")
        t = time.time()

        self.ranker = HybridRanker()

        print(
            f"[OK] HybridRanker initialized "
            f"({time.time() - t:.2f}s)\n"
        )

        # =====================================================
        # COMPRESSOR
        # =====================================================

        print("[MEMORY] Initializing MemoryCompressor...")
        t = time.time()

        self.compressor = MemoryCompressor(
            max_tokens=2500
        )

        print(
            f"[OK] MemoryCompressor initialized "
            f"({time.time() - t:.2f}s)\n"
        )

        # =====================================================
        # COMPLETE
        # =====================================================

        print("=" * 60)
        print("MEMORY SERVICE READY")
        print("=" * 60 + "\n")

    @property
    def profile(self) -> dict[str, Any]:
        """Return the merged user profile with stable defaults."""

        return self._merge_profile_defaults(
            self.repository.get_profile()
        )

    async def profile_snapshot(self) -> dict[str, Any]:
        """Return profile asynchronously."""

        return await asyncio.to_thread(
            lambda: self.profile
        )

    async def remember(
        self,
        content: str,
        *,
        memory_type: MemoryType = MemoryType.EPISODIC,
        category: str = "note",
        importance_score: float = 0.5,
        tags: list[str] | None = None,
        attributes: dict[str, Any] | None = None,
    ) -> AdvancedMemoryRecord:
        """Persist one memory record."""

        record = AdvancedMemoryRecord.create(
            memory_type=memory_type,
            category=category,
            content=content,
            importance_score=importance_score,
            tags=tags,
            attributes=attributes,
        )

        await asyncio.to_thread(
            self.repository.save,
            record,
        )

        if self.vector_store is not None:

            try:

                await asyncio.wait_for(
                    asyncio.to_thread(
                        self.vector_store.upsert,
                        record,
                    ),
                    timeout=3.0,
                )

            except Exception as exc:

                logger.warning(
                    "Vector save failed for %s: %s",
                    record.id,
                    exc,
                )

        return record

    async def record_interaction(
        self,
        request: AssistantRequest,
        response: AssistantResponse,
        style: LanguageStyle,
        route: list[str],
    ) -> AdvancedMemoryRecord:
        """Persist conversational interaction."""

        content = (
            f"user: {request.text}\n"
            f"assistant: {response.text}"
        )

        importance = 0.55

        if any(
            keyword in request.text.lower()
            for keyword in (
                "remember",
                "important",
                "preference",
                "always",
            )
        ):
            importance = 0.82

        record = await self.remember(
            content=content,
            memory_type=MemoryType.EPISODIC,
            category="conversation",
            importance_score=importance,
            tags=self._extract_tags(request.text)
            + [style.value],
            attributes={
                "session_id": request.session_id,
                "source": request.source,
                "provider": response.provider,
                "agent_route": route,
            },
        )

        await asyncio.to_thread(
            self._update_interaction_profile,
            request,
            style,
        )

        return record

    def _update_interaction_profile(
        self,
        request: AssistantRequest,
        style: LanguageStyle,
    ) -> None:

        profile = self.profile

        interaction_count = (
            int(profile.get("interaction_count", 0))
            + 1
        )

        self.repository.update_profile(
            "interaction_count",
            interaction_count,
        )

    def _merge_profile_defaults(
        self,
        raw_profile: dict[str, Any],
    ) -> dict[str, Any]:

        merged = dict(DEFAULT_PROFILE)

        merged.update(raw_profile)

        for nested_key in (
            "language_counts",
            "habit_counts",
        ):
            merged[nested_key] = dict(
                merged.get(nested_key, {})
            )

        if "voice_profile" in merged:

            merged["voice_profile"] = dict(
                merged["voice_profile"]
            )

        return merged

    async def snapshot(
        self,
        limit: int = 25,
    ) -> dict[str, Any]:

        try:

            profile = await self.profile_snapshot()

            return {
                "status": "ok",
                "profile": profile,
                "recent_memories": [],
                "count": 0,
                "limit": limit,
            }

        except Exception as exc:

            logger.exception(
                "Memory snapshot failed: %s",
                exc,
            )

            return {
                "status": "error",
                "error": str(exc),
            }

    def _tokenize(self, text: str) -> Counter[str]:

        tokens = re.findall(
            r"[A-Za-z0-9\u0900-\u097F']+",
            text.lower(),
        )

        filtered = [
            token
            for token in tokens
            if token not in STOP_WORDS
            and len(token) > 2
        ]

        return Counter(filtered)

    def _extract_tags(self, text: str) -> list[str]:

        counts = self._tokenize(text)

        return [
            token
            for token, _
            in counts.most_common(6)
        ]
    
    async def search(
        self,
        query: str,
        limit: int = 5,
    ) -> list[dict[str, Any]]:

        try:

            print(
                f"[MEMORY SEARCH] Query: {query}"
            )

            # Compatibility placeholder
            # Prevent orchestrator crashes.

            return []

        except Exception as exc:

            logger.exception(
                "Memory search failed: %s",
                exc,
            )

            return []