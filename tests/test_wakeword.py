import asyncio
import time
from datetime import datetime, timezone
import numpy as np
import pytest
from unittest.mock import MagicMock, patch

from jarvis.speech.wakeword import (
    WakeWordEngine,
    WakeConfig,
    WakeEvent,
    IdleStateEvent,
    StopEvent,
)


@pytest.fixture
def mock_whisper():
    with patch('jarvis.speech.wakeword.WhisperModel') as mock:
        yield mock


@pytest.fixture
def config():
    return WakeConfig(
        idle_timeout_seconds=2,
        chunk_duration_ms=100,
        sample_rate=16000,
    )


@pytest.mark.asyncio
async def test_engine_starts_and_stops_cleanly(config, mock_whisper):
    callback = MagicMock()
    engine = WakeWordEngine(config=config, callback=callback)
    
    with patch('sounddevice.InputStream') as mock_stream:
        await engine.start()
        assert engine.is_active is True
        assert engine.is_listening is True
        
        await engine.stop()
        assert engine.is_active is False
        assert engine.is_listening is False
        mock_stream.return_value.stop.assert_called_once()
        mock_stream.return_value.close.assert_called_once()


@pytest.mark.asyncio
async def test_sensitivity_adjustment(config):
    engine = WakeWordEngine(config=config)
    await engine.set_sensitivity(0.5)
    assert engine.config.sensitivity == 0.5
    
    # Should ignore invalid values
    await engine.set_sensitivity(1.5)
    assert engine.config.sensitivity == 0.5


@pytest.mark.asyncio
async def test_clap_pattern_detection(config, mock_whisper):
    events = []
    def callback(event):
        events.append(event)
        
    engine = WakeWordEngine(config=config, callback=callback)
    engine._is_active = True
    
    # Calibrate noise floor manually to 0.1
    engine._noise_floor = 0.1
    
    # Simulate first clap (energy = 0.4)
    clap_chunk = np.full((1600,), 0.4, dtype=np.float32)
    await engine._audio_queue.put(clap_chunk)
    
    # Simulate silence
    silence_chunk = np.zeros((1600,), dtype=np.float32)
    await engine._audio_queue.put(silence_chunk)
    
    # Simulate second clap
    await engine._audio_queue.put(clap_chunk)
    
    # We run the process loop just long enough to process the queue
    with patch('jarvis.speech.wakeword.time.monotonic') as mock_time:
        mock_time.side_effect = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
        
        task = asyncio.create_task(engine._process_audio_loop())
        await asyncio.sleep(0.1) # yield to task
        engine._is_active = False # signal task to stop
        await task
        
    clap_events = [e for e in events if isinstance(e, WakeEvent) and e.trigger_type == "clap"]
    assert len(clap_events) == 1
    assert clap_events[0].confidence == 1.0


@pytest.mark.asyncio
async def test_idle_mode_entry(config, mock_whisper):
    events = []
    def callback(event):
        events.append(event)
        
    # very short timeout
    config.idle_timeout_seconds = 0.1
    engine = WakeWordEngine(config=config, callback=callback)
    engine._is_active = True
    engine._last_interaction_time = time.monotonic() - 1.0 # 1 second ago
    
    # put dummy audio to trigger processing
    await engine._audio_queue.put(np.zeros((1600,), dtype=np.float32))
    
    task = asyncio.create_task(engine._process_audio_loop())
    await asyncio.sleep(0.1)
    engine._is_active = False
    await task
    
    idle_events = [e for e in events if isinstance(e, IdleStateEvent)]
    assert len(idle_events) >= 1
    assert idle_events[0].entering is True
