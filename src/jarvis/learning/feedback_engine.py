"""Async-safe feedback processing for Jarvis long-term memory adaptation."""

import asyncio
import logging
from typing import Any

from jarvis.memory.memory_service import MemoryService
from jarvis.memory.memory_models import AdvancedMemoryRecord, MemoryType

logger = logging.getLogger(__name__)


class FeedbackEngine:
    def __init__(self, memory_service: MemoryService) -> None:
        self.memory_service = memory_service

    async def process_explicit_feedback(self, memory_id: str, score_delta: float) -> AdvancedMemoryRecord | None:
        """
        Processes explicit user feedback (thumbs up/down, corrections) 
        and updates the importance/feedback score of a specific memory.
        """
        # Fetch the original record
        record = await self.memory_service.search(f"id:{memory_id}", limit=1)
        if not record:
            logger.warning(f"Feedback target memory {memory_id} not found.")
            return None
            
        target = record[0]
        
        # Update feedback score (-5.0 to 5.0 bounds)
        target.feedback_score = max(-5.0, min(5.0, target.feedback_score + score_delta))
        
        # If it was strongly corrected, it becomes more important
        if score_delta > 0:
            target.importance_score = min(1.0, target.importance_score + 0.1)
        else:
            target.importance_score = max(0.0, target.importance_score - 0.1)
            
        target.touch()

        await asyncio.to_thread(self.memory_service.repository.save, target)
        try:
            await asyncio.wait_for(asyncio.to_thread(self.memory_service.vector_store.upsert, target), timeout=2.0)
        except Exception as exc:
            logger.warning("Failed to sync feedback update for memory %s to vector store: %s", memory_id, exc)
        
        return target

    async def process_implicit_feedback(self, user_input: str) -> None:
        """
        Detects implicit feedback like "stop doing that", "good job", "nevermind".
        """
        lower_input = user_input.lower()
        
        positive_cues = ["good", "great", "perfect", "thanks", "exactly"]
        negative_cues = ["no", "stop", "wrong", "not that", "nevermind"]
        
        # Determine if there's an implicit cue
        score_delta = 0.0
        if any(cue in lower_input for cue in positive_cues):
            score_delta = 0.5
        elif any(cue in lower_input for cue in negative_cues):
            score_delta = -1.0
            
        if score_delta != 0.0:
            # Apply to the most recent conversation record
            recent = await self.memory_service.recent(limit=1, memory_type=MemoryType.EPISODIC)
            if recent:
                await self.process_explicit_feedback(recent[0].id, score_delta)
