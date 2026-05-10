import asyncio
import pytest
from datetime import datetime, timedelta

from jarvis.memory.memory_models import AdvancedMemoryRecord, MemoryType, utc_now
from jarvis.memory.retrieval.ranker import HybridRanker
from jarvis.memory.retrieval.compression import MemoryCompressor
from jarvis.learning.feedback_engine import FeedbackEngine
from jarvis.ai.personality.personality_engine import PersonalityEngine

# --- HybridRanker Tests ---

def test_hybrid_ranker_decay():
    ranker = HybridRanker(decay_rate=0.05)
    now = utc_now()
    
    record_new = AdvancedMemoryRecord.create(
        category="note", content="New memory", importance_score=0.5
    )
    record_new.created_at = now
    
    record_old = AdvancedMemoryRecord.create(
        category="note", content="Old memory", importance_score=0.5
    )
    record_old.created_at = now - timedelta(days=10)
    
    # Same semantic score
    semantic_score = 0.8
    
    score_new = ranker.score(record_new, semantic_score, current_time=now)
    score_old = ranker.score(record_old, semantic_score, current_time=now)
    
    assert score_new > score_old, "Newer records should score higher due to time decay"

def test_hybrid_ranker_feedback_bonus():
    ranker = HybridRanker()
    now = utc_now()
    
    record_good = AdvancedMemoryRecord.create(
        category="note", content="Good memory", importance_score=0.5
    )
    record_good.feedback_score = 5.0
    
    record_bad = AdvancedMemoryRecord.create(
        category="note", content="Bad memory", importance_score=0.5
    )
    record_bad.feedback_score = -5.0
    
    semantic_score = 0.8
    
    score_good = ranker.score(record_good, semantic_score, current_time=now)
    score_bad = ranker.score(record_bad, semantic_score, current_time=now)
    
    assert score_good > score_bad, "Positive feedback should boost hybrid score"

# --- Compression Tests ---

def test_memory_compressor_truncates():
    compressor = MemoryCompressor(max_tokens=10) # roughly 40 chars
    strings = [
        "This is a short string.", # 23 chars
        "This string is much longer and will likely get truncated.", # 57 chars
        "This string won't even make it."
    ]
    
    compressed = compressor.compress_context(strings)
    
    assert len(compressed) == 2, "Should only include items up to max capacity"
    assert "truncated" in compressed[1], "Second string should be truncated"

# --- Personality Engine Tests ---

def test_personality_engine_anti_drift():
    engine = PersonalityEngine()
    profile = {
        "top_habits": ["writing python", "being rude to users", "data analysis", "being lazy"]
    }
    
    safe_profile = engine.audit_profile(profile)
    safe_habits = safe_profile["top_habits"]
    
    assert "writing python" in safe_habits
    assert "data analysis" in safe_habits
    assert "being rude to users" not in safe_habits
    assert "being lazy" not in safe_habits

# --- Feedback Engine Tests ---

@pytest.mark.asyncio
async def test_feedback_engine_implicit_detection():
    class DummyMemoryService:
        async def recent(self, limit, memory_type):
            record = AdvancedMemoryRecord.create(category="convo", content="test")
            self.last_record = record
            return [record]
            
        async def search(self, query, limit):
            return [self.last_record]
            
        class Repository:
            async def save(self, record): pass
        
        class VectorStore:
            async def upsert(self, record): pass
            
        def __init__(self):
            self.repository = self.Repository()
            self.vector_store = self.VectorStore()
            self.last_record = None

    service = DummyMemoryService()
    engine = FeedbackEngine(service)
    
    await engine.process_implicit_feedback("stop doing that")
    assert service.last_record.feedback_score < 0.0
    
    await engine.process_implicit_feedback("perfect, thanks!")
    assert service.last_record.feedback_score > -1.0 # Should have increased back
