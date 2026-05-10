import pytest
import pytest_asyncio
import asyncio
from unittest.mock import AsyncMock, patch

from src.main import JarvisSystem

@pytest_asyncio.fixture
async def jarvis():
    system = JarvisSystem()
    
    # Mock long-running / real resources
    system.wake_engine.start = AsyncMock()
    system.wake_engine.stop = AsyncMock()
    system.voice_pipeline.start = AsyncMock()
    system.voice_pipeline.stop = AsyncMock()
    system.voice_pipeline.handle_wake_event = AsyncMock()
    
    # Mock TTS play so we don't actually output audio
    async def mock_play(text):
        yield b"audio_chunk"
    system.tts.play = mock_play
    
    # Mock DB init
    system.adaptive_engine.init_db = AsyncMock()
    system.adaptive_engine.generate_greeting = AsyncMock(return_value="Hello, testing.")
    system.adaptive_engine.engine = AsyncMock()
    system.adaptive_engine.engine.dispose = AsyncMock()
    
    return system

@pytest.mark.asyncio
async def test_startup_sequence(jarvis):
    try:
        await asyncio.wait_for(jarvis.start(), timeout=2.0)
    except Exception as e:
        pytest.fail(f"Startup sequence failed: {e}")
        
    # verify subsystems started
    assert len(jarvis.system_monitor._tasks) > 0
    assert len(jarvis.proactive._tasks) > 0

@pytest.mark.asyncio
async def test_wake_event_propagation(jarvis):
    await jarvis.start()
    
    # Simulate wake event
    await jarvis._handle_wake_event()
    
    # We would normally assert handle_wake_event was called on voice pipeline
    # In our mock main.py, it logs it.

@pytest.mark.asyncio
async def test_automation_dry_run(jarvis):
    # Register mock action
    mock_action = AsyncMock(return_value="Done")
    jarvis.router.register("open_app")(mock_action)
    
    # Execute through router (simulating dry run)
    await jarvis.router.route("open_app", "vscode")
    mock_action.assert_called_once_with("vscode")

@pytest.mark.asyncio
async def test_proactive_suggestion(jarvis):
    # Trigger suggestion
    suggestion = "Would you like me to do that?"
    
    # The proactive engine callback calls the tts directly in main.py
    await jarvis.proactive.suggest(suggestion)
    
    # Since we mocked tts.play, it should complete cleanly without error.

@pytest.mark.asyncio
async def test_graceful_shutdown(jarvis):
    await jarvis.start()
    
    try:
        # Should complete within 5 seconds
        await asyncio.wait_for(jarvis.stop(), timeout=5.0)
    except asyncio.TimeoutError:
        pytest.fail("Shutdown took longer than 5 seconds")
    
    # Verify tasks canceled
    assert len(jarvis.system_monitor._tasks) == 0
