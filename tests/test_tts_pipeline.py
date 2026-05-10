import asyncio
import pytest
from typing import AsyncGenerator
from jarvis.speech.tts_providers import TTSProvider, VoiceConfig
from jarvis.speech.tts_pipeline import TTSPipeline, PlaybackController

class MockProvider(TTSProvider):
    def __init__(self, name: str, is_healthy: bool = True):
        self.name = name
        self.is_healthy = is_healthy

    async def health_check(self) -> bool:
        return self.is_healthy

    async def synthesize(self, text: str, config: VoiceConfig) -> AsyncGenerator[bytes, None]:
        # Dummy audio bytes
        yield b'chunk1'
        yield b'chunk2'

@pytest.mark.asyncio
async def test_provider_fallback_chain():
    p1 = MockProvider("p1", is_healthy=False) # Should fail
    p2 = MockProvider("p2", is_healthy=False) # Should fail
    p3 = MockProvider("p3", is_healthy=True)  # Should succeed
    p4 = MockProvider("p4", is_healthy=True)  # Should not be reached
    
    pipeline = TTSPipeline(providers=[p1, p2, p3, p4])
    
    # We monkey-patch the controller to track what got passed
    called = []
    
    class MockController(PlaybackController):
        async def play_stream(self, audio_gen, is_mp3=False):
            async for chunk in audio_gen:
                called.append(chunk)
                
    pipeline.controller = MockController()
    
    await pipeline.speak("Hello", VoiceConfig())
    
    assert called == [b'chunk1', b'chunk2']

@pytest.mark.asyncio
async def test_interrupt_stops_playback():
    controller = PlaybackController()
    
    # Dummy async generator that takes a long time
    async def slow_gen():
        for i in range(10):
            yield b'\x00' * 1000
            await asyncio.sleep(0.5)
            
    # Mock stream so we don't actually output audio
    class MockStream:
        def start(self): pass
        def stop(self): pass
        def close(self): pass
        def write(self, data): pass
        def abort(self): pass
        
    import sounddevice as sd
    sd.OutputStream = lambda **kw: MockStream()
    
    # Start playback
    task = asyncio.create_task(controller.play_stream(slow_gen(), is_mp3=False))
    
    # Give it a tiny bit of time to start
    await asyncio.sleep(0.1)
    
    assert controller.is_playing is True
    
    # Interrupt
    import time
    start_time = time.time()
    await controller.interrupt()
    end_time = time.time()
    
    # Ensure it stopped within 100ms
    assert (end_time - start_time) < 0.1
    assert controller.is_playing is False
    
    await task # Should exit cleanly
