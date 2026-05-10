import math
from datetime import datetime
from typing import Any

from jarvis.memory.memory_models import AdvancedMemoryRecord, utc_now


class HybridRanker:
    def __init__(self, decay_rate: float = 0.05) -> None:
        # decay_rate per day
        self.decay_rate = decay_rate

    def _calculate_time_decay(self, record_time: datetime, current_time: datetime) -> float:
        # Exponential decay based on days elapsed
        days_elapsed = (current_time - record_time).total_seconds() / (24 * 3600)
        return math.exp(-self.decay_rate * max(0, days_elapsed))

    def score(
        self, 
        record: AdvancedMemoryRecord, 
        semantic_score: float, 
        current_time: datetime | None = None
    ) -> float:
        """
        Calculates hybrid score:
        S = w1*semantic_score + w2*(importance_score) + w3*(feedback_score) * time_decay
        """
        current_time = current_time or utc_now()
        
        time_decay = self._calculate_time_decay(record.created_at, current_time)
        
        # Access frequency bonus (logarithmic)
        access_bonus = 0.1 * math.log1p(record.access_count)
        
        # Weights
        w_semantic = 0.6
        w_importance = 0.2
        w_feedback = 0.1
        w_access = 0.1
        
        normalized_feedback = max(0.0, min(1.0, (record.feedback_score + 5) / 10)) # Normalize -5 to 5 into 0.0 to 1.0
        
        final_score = (
            w_semantic * semantic_score +
            w_importance * record.importance_score +
            w_feedback * normalized_feedback +
            w_access * access_bonus
        ) * time_decay
        
        return final_score

    def rank(
        self, 
        semantic_results: list[dict[str, Any]], 
        records_map: dict[str, AdvancedMemoryRecord]
    ) -> list[tuple[float, AdvancedMemoryRecord]]:
        """
        Takes semantic search results and SQLite records, returns ranked tuples.
        """
        ranked = []
        current_time = utc_now()
        
        for result in semantic_results:
            record_id = result["id"]
            if record_id in records_map:
                record = records_map[record_id]
                score = self.score(record, result["score"], current_time)
                ranked.append((score, record))
                
        # Sort descending
        ranked.sort(key=lambda x: x[0], reverse=True)
        return ranked
