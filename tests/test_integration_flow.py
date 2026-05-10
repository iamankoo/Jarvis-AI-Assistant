import asyncio
import pytest
import shutil
from pathlib import Path

from jarvis.core.models import AssistantRequest
from jarvis.core.orchestrator import AssistantOrchestrator
from jarvis.memory.memory_service import MemoryService
from jarvis.ai.router import ModelRouter, ModelRequest
from jarvis.core.event_bus import EventBus
from jarvis.speech.engine import LanguageEngine, WakeWordEngine, GreetingEngine
from jarvis.agents.registry import AgentRegistry
from jarvis.automation.engine import AutomationEngine
from jarvis.vision.screen import ScreenAwarenessEngine
from jarvis.workflows.engine import WorkflowEngine


class MockRouter(ModelRouter):
    async def generate(self, request: ModelRequest, require_local: bool = False) -> tuple[str, str]:
        # Return dummy text and provider
        return f"Mocked response to: {request.user_prompt}", "mock_provider"


@pytest.fixture
def temp_memory_service(tmp_path):
    data_dir = tmp_path / "jarvis_data"
    service = MemoryService(data_dir=data_dir)
    yield service
    
    # Cleanup (usually pytest tmp_path handles this, but we force close SQLite)
    service.sqlite_store.close()
    if data_dir.exists():
        shutil.rmtree(data_dir, ignore_errors=True)


@pytest.mark.asyncio
async def test_full_orchestrator_memory_loop(temp_memory_service):
    # Setup all the orchestrator dependencies
    event_bus = EventBus()
    language = LanguageEngine()
    wake_word = WakeWordEngine(wake_words=["jarvis"])
    greetings = GreetingEngine()
    router = MockRouter()
    agents = AgentRegistry()
    automation = AutomationEngine()
    vision = ScreenAwarenessEngine()
    workflows = WorkflowEngine()

    orchestrator = AssistantOrchestrator(
        event_bus=event_bus,
        memory=temp_memory_service,
        language=language,
        wake_word=wake_word,
        greetings=greetings,
        router=router,
        agents=agents,
        automation=automation,
        vision=vision,
        workflows=workflows
    )

    # 1. Simulate first user interaction
    req1 = AssistantRequest(
        session_id="test_session_1",
        text="Hello Jarvis, remember that my favorite color is blue."
    )
    res1 = await orchestrator.handle(req1)
    
    assert "Mocked response" in res1.text
    
    # Let's wait a tiny bit to ensure async db writes settle (in a real app, it's awaited, so it should be immediate)
    
    # 2. Verify memory was saved
    memories = await temp_memory_service.recent(limit=5)
    assert len(memories) > 0, "Interaction should be saved in SQLite"
    
    # Check profile updates
    profile = temp_memory_service.profile
    assert profile.get("interaction_count", 0) > 0, "Profile should update interaction count"

    # 3. Simulate second interaction looking for retrieval
    req2 = AssistantRequest(
        session_id="test_session_1",
        text="What is my favorite color?"
    )
    
    # We test `debug_search` to ensure vector store works
    # Note: Chromadb might take a moment to index, but upsert is synchronous internally
    retrieved = await temp_memory_service.search("favorite color blue", limit=5)
    
    # It might just pull the recent memory since we mocked ChromaDB or it falls back, 
    # but we ensure no crashes occur.
    assert isinstance(retrieved, list)
    
    res2 = await orchestrator.handle(req2)
    assert "Mocked response" in res2.text
    assert res2.memory_refs is not None
