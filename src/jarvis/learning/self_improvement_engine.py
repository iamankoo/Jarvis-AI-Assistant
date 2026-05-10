import logging
from typing import Any

from jarvis.memory.memory_service import MemoryService
from jarvis.memory.memory_models import MemoryType

logger = logging.getLogger(__name__)


class SelfImprovementEngine:
    def __init__(self, memory_service: MemoryService) -> None:
        self.memory_service = memory_service

    async def analyze_recent_failures(self, days: int = 7) -> list[dict[str, Any]]:
        """
        Analyzes recent conversation memories to detect repeated failures or
        negative feedback trends.
        """
        # Fetch recent episodic memories
        recent_memories = await self.memory_service.recent(limit=100, memory_type=MemoryType.EPISODIC)
        
        failures = []
        for memory in recent_memories:
            if memory.feedback_score <= -1.0:
                failures.append({
                    "id": memory.id,
                    "content": memory.content,
                    "feedback_score": memory.feedback_score,
                    "tags": memory.tags,
                })
                
        # Simple analysis: find common tags among failures
        failed_tags = {}
        for f in failures:
            for tag in f["tags"]:
                failed_tags[tag] = failed_tags.get(tag, 0) + 1
                
        suggestions = []
        for tag, count in failed_tags.items():
            if count >= 3:
                suggestions.append({
                    "issue": f"Repeated negative feedback on topic/tag: {tag}",
                    "recommendation": f"Add constraint to system prompt regarding {tag}",
                    "severity": "medium",
                })
                
        return suggestions
