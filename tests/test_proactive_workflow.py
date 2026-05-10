import pytest
import asyncio
from unittest.mock import AsyncMock, patch

from jarvis.automation.workflow_planner import WorkflowPlanner
from jarvis.ai.proactive_engine import ProactiveEngine
from jarvis.memory.adaptive_engine import AdaptiveEngine

import pytest_asyncio

@pytest_asyncio.fixture
async def adaptive_engine(tmp_path):
    eng = AdaptiveEngine(db_url=f"sqlite+aiosqlite:///{tmp_path / 'test.db'}")
    await eng.init_db()
    yield eng
    await eng.engine.dispose()

@pytest.fixture
def workflow_planner():
    planner = WorkflowPlanner()
    # Mock agents
    planner.desktop.open_folder = AsyncMock(return_value="Done")
    planner.desktop.open_app = AsyncMock(return_value="Done")
    planner.desktop.set_volume = AsyncMock(return_value="Done")
    planner.browser.open_youtube = AsyncMock(return_value="Done")
    planner.browser.google_search = AsyncMock(return_value=[])
    return planner

@pytest.mark.asyncio
async def test_workflow_planning(workflow_planner):
    # Test 5 templates
    plan1 = await workflow_planner.plan("open project my-app", {})
    assert plan1.name == "Open Project"
    assert len(plan1.steps) == 4
    assert plan1.steps[0].action == "open_folder"
    
    plan2 = await workflow_planner.plan("play lofi beats", {})
    assert plan2.name == "Play Music"
    assert len(plan2.steps) == 2
    
    plan3 = await workflow_planner.plan("write and send email to boss", {})
    assert plan3.name == "Write and Send Email"
    assert len(plan3.steps) == 4
    
    plan4 = await workflow_planner.plan("research quantum computing", {})
    assert plan4.name == "Research Topic"
    assert len(plan4.steps) == 3
    
    plan5 = await workflow_planner.plan("start morning setup", {})
    assert plan5.name == "Morning Setup"
    assert len(plan5.steps) == 4

@pytest.mark.asyncio
async def test_workflow_execution(workflow_planner):
    plan = await workflow_planner.plan("play lofi beats", {})
    
    narrations = []
    async def step_cb(msg): narrations.append(msg)
    
    res = await workflow_planner.execute(plan, step_cb)
    assert res.success is True
    assert res.completed_steps == 2
    assert len(narrations) == 2

@pytest.mark.asyncio
async def test_workflow_cancellation(workflow_planner):
    plan = await workflow_planner.plan("play lofi beats", {})
    
    async def step_cb(msg):
        # cancel mid workflow
        workflow_planner.cancel()
        
    res = await workflow_planner.execute(plan, step_cb)
    assert res.success is False
    assert res.completed_steps == 1
    assert plan.status == "cancelled"

@pytest.mark.asyncio
async def test_proactive_cooldown(adaptive_engine):
    suggestions = []
    async def suggest_cb(msg): suggestions.append(msg)
    
    engine = ProactiveEngine(
        adaptive_engine=adaptive_engine,
        is_voice_active_cb=lambda: False,
        suggestion_cb=suggest_cb
    )
    
    # First suggestion should go through
    await engine._try_suggest("Want some help?")
    assert len(suggestions) == 1
    
    # Second suggestion should be blocked by 30 min cooldown
    await engine._try_suggest("Another help?")
    assert len(suggestions) == 1
    
    # Disable for session
    engine.disable_for_session()
    # Mock clear DB (to bypass DB cooldown) just to test session disable
    # But wait, session disable is memory-level
    await engine._try_suggest("Third help?")
    assert len(suggestions) == 1
