import pytest
import asyncio
from jarvis.memory.adaptive_engine import AdaptiveEngine

import pytest_asyncio

@pytest_asyncio.fixture
async def engine(tmp_path):
    db_file = tmp_path / "adaptive_test.db"
    # use aiosqlite in-memory or temp file
    eng = AdaptiveEngine(db_url=f"sqlite+aiosqlite:///{db_file}")
    await eng.init_db()
    yield eng
    # cleanup
    await eng.engine.dispose()

@pytest.mark.asyncio
async def test_routine_detection(engine):
    # Fire 5 events to trigger routine
    for _ in range(5):
        await engine.track_event("open_app", "vscode")
        
    # Check if prediction is available
    prediction = await engine.predict_intent({})
    assert prediction is not None
    assert prediction.action == "open_app"
    assert prediction.target == "vscode"

@pytest.mark.asyncio
async def test_time_period_modes(engine):
    from unittest.mock import patch
    
    with patch("jarvis.memory.adaptive_engine.datetime") as mock_dt:
        mock_dt.datetime.now.return_value.hour = 8
        ctx = engine.get_time_context()
        assert ctx["mode"] == "energetic"
        
        mock_dt.datetime.now.return_value.hour = 23
        ctx = engine.get_time_context()
        assert ctx["mode"] == "quiet"

@pytest.mark.asyncio
async def test_preference_learning(engine):
    await engine.learn_preference("make it shorter")
    
    injection = await engine.get_context_injection()
    assert "concise" in injection
    
    # Test persistence (updating)
    await engine.learn_preference("explain more")
    injection = await engine.get_context_injection()
    assert "detailed" in injection
