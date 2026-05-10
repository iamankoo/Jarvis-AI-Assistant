import pytest
from jarvis.automation.intent_router import IntentRouter, SafetyLevel
from jarvis.automation.workflow_engine import WorkflowEngine, WorkflowStep

@pytest.mark.asyncio
async def test_intent_routing():
    router = IntentRouter()
    
    # Mock handlers
    async def handle_open(target): return f"Opened {target}"
    async def handle_shutdown(target): return "Shutting down"
    
    router.register("open_app", SafetyLevel.SAFE)(handle_open)
    router.register("shutdown", SafetyLevel.DANGEROUS)(handle_shutdown)
    
    # Test 1: Safe route
    res = await router.route("open_app", "vscode")
    assert res == "Opened vscode"
    
    # Test 2: Dangerous route blocks without confirmation
    res = await router.route("shutdown", None, confirmation_state=False)
    assert "requires confirmation" in res
    
    # Test 3: Dangerous route proceeds with confirmation
    res = await router.route("shutdown", None, confirmation_state=True)
    assert res == "Shutting down"
    
    # Test 4: Unknown route
    res = await router.route("unknown_action", None)
    assert "don't know how" in res

@pytest.mark.asyncio
async def test_workflow_execution():
    narrations = []
    async def mock_tts(text):
        narrations.append(text)
        
    engine = WorkflowEngine(tts_callback=mock_tts)
    
    # Mock steps
    async def step1(): return "Step 1 done"
    async def step2(): return "Step 2 done"
    
    steps = [
        WorkflowStep("Action A", step1),
        WorkflowStep("Action B", step2)
    ]
    
    await engine.execute_workflow(steps)
    
    # Should narrate completion for each step
    assert len(narrations) == 2
    assert "Completed Action A. Step 1 done" in narrations[0]
    assert "Completed Action B. Step 2 done" in narrations[1]
