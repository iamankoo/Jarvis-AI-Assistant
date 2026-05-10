import asyncio
import time
import uuid
import random
import statistics
from pathlib import Path

from jarvis.core.models import AssistantRequest, Event
from jarvis.core.orchestrator import AssistantOrchestrator
from jarvis.memory.memory_service import MemoryService
from jarvis.memory.memory_models import AdvancedMemoryRecord, MemoryType
from jarvis.ai.router import ModelRouter, ModelRequest
from jarvis.core.event_bus import EventBus
from jarvis.speech.engine import LanguageEngine, WakeWordEngine, GreetingEngine
from jarvis.agents.registry import AgentRegistry
from jarvis.automation.engine import AutomationEngine
from jarvis.vision.screen import ScreenAwarenessEngine
from jarvis.workflows.engine import WorkflowEngine


from jarvis.config import JarvisSettings


class MockRouter(ModelRouter):
    def __init__(self):
        super().__init__(settings=JarvisSettings())
        
    async def generate(self, request: ModelRequest, require_local: bool = False) -> tuple[str, str]:
        # Simulate LLM latency
        await asyncio.sleep(0.05)
        return f"Mocked response to {request.user_prompt}", "mock_provider"


async def generate_mock_memories(memory_service: MemoryService, count: int) -> list[str]:
    print(f"Injecting {count} mock memories (bypassing embeddings for speed)...")
    
    records = []
    for i in range(count):
        # We write directly to SQLite to simulate massive history growth quickly
        record = AdvancedMemoryRecord.create(
            memory_type=MemoryType.EPISODIC,
            category="conversation",
            content=f"Mock memory {i} with some random context: {uuid.uuid4()}",
            importance_score=random.uniform(0.1, 0.9)
        )
        records.append(record)
        
    start_time = time.time()
    for rec in records:
        memory_service.repository.save(rec)
    print(f"SQLite insertion took: {time.time() - start_time:.2f}s")
    
    return [r.id for r in records]

async def run_latency_profile(orchestrator: AssistantOrchestrator, iterations: int = 50) -> dict:
    print(f"Running latency profile for {iterations} interactions...")
    latencies = []
    
    for i in range(iterations):
        req = AssistantRequest(
            session_id="perf_session",
            text=f"Test interaction {i}"
        )
        start = time.time()
        await orchestrator.handle(req)
        latencies.append(time.time() - start)
        
    return {
        "avg": statistics.mean(latencies) * 1000,
        "p95": statistics.quantiles(latencies, n=20)[18] * 1000 if len(latencies) >= 20 else max(latencies) * 1000,
        "max": max(latencies) * 1000
    }

async def run_failure_stress_test(orchestrator: AssistantOrchestrator, memory_service: MemoryService):
    print("Running failure injection test...")
    # Monkeypatch the vector store search to simulate a timeout/hang
    original_search = memory_service.vector_store.search
    
    def hanging_search(*args, **kwargs):
        time.sleep(10) # Simulate a freeze that should be caught by asyncio.wait_for
        return []
        
    memory_service.vector_store.search = hanging_search
    
    req = AssistantRequest(
        session_id="perf_session",
        text="What is my favorite color?"
    )
    start = time.time()
    res = await orchestrator.handle(req)
    latency = (time.time() - start) * 1000
    
    # Restore
    memory_service.vector_store.search = original_search
    
    return latency, res

async def main():
    print("Starting Final Memory Validation Suite...\n")
    
    # Setup
    data_dir = Path("validation_data")
    data_dir.mkdir(exist_ok=True)
    memory_service = MemoryService(data_dir=data_dir)
    settings = JarvisSettings()
    
    orchestrator = AssistantOrchestrator(
        event_bus=EventBus(),
        memory=memory_service,
        language=LanguageEngine(),
        wake_word=WakeWordEngine(["jarvis"]),
        greetings=GreetingEngine(),
        router=MockRouter(),
        agents=AgentRegistry(),
        automation=AutomationEngine(settings),
        vision=ScreenAwarenessEngine(),
        workflows=WorkflowEngine()
    )

    # 1. Base Latency Profile (Empty DB)
    base_metrics = await run_latency_profile(orchestrator, iterations=20)
    
    # 2. Inject 10,000 memories
    await generate_mock_memories(memory_service, 10000)
    
    # 3. Scale Latency Profile (10k DB)
    scale_metrics = await run_latency_profile(orchestrator, iterations=50)
    
    # 4. Failure Mode Profile
    fallback_latency, fallback_res = await run_failure_stress_test(orchestrator, memory_service)
    
    print("\n--- VALIDATION REPORT ---")
    print(f"Base Latency (Empty DB): Avg {base_metrics['avg']:.2f}ms | P95 {base_metrics['p95']:.2f}ms | Max {base_metrics['max']:.2f}ms")
    print(f"Scale Latency (10k DB):  Avg {scale_metrics['avg']:.2f}ms | P95 {scale_metrics['p95']:.2f}ms | Max {scale_metrics['max']:.2f}ms")
    print(f"Fallback Latency:        {fallback_latency:.2f}ms")
    
    # 5. Websocket Stress Test
    print("\nRunning Websocket Stress Test...")
    ws_start = time.time()
    subscribers = [orchestrator.event_bus.subscribe() for _ in range(50)]
    for i in range(100):
        await orchestrator.event_bus.emit(Event(type="test", payload={"msg": i}))
    
    # Drain queues
    for sub in subscribers:
        for _ in range(100):
            try:
                sub.get_nowait()
            except asyncio.QueueEmpty:
                pass
        orchestrator.event_bus.unsubscribe(sub)
    ws_latency = (time.time() - ws_start) * 1000
    print(f"Websocket 50 Subs * 100 Evts: {ws_latency:.2f}ms")

    # Assertions based on User constraints
    assert scale_metrics['avg'] < 500, "Orchestrator overhead exceeded 500ms at scale"
    # Fallback latency includes a 3s search timeout + a 2s upsert timeout = ~5s total expected
    assert fallback_latency < 6500, f"Fallback recovery took too long: {fallback_latency:.2f}ms"
    print("\nValidation Complete: Architecture is stable.")

if __name__ == "__main__":
    asyncio.run(main())
