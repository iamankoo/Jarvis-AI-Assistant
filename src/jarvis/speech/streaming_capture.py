import asyncio
import logging
from typing import AsyncGenerator
import numpy as np
import sounddevice as sd

from jarvis.speech.streaming_models import PipelineConfig

logger = logging.getLogger(__name__)

class AudioCapturer:
    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self._queue: asyncio.Queue[np.ndarray] = asyncio.Queue(maxsize=self.config.max_queue_size)
        self._stream: sd.InputStream | None = None
        self._is_active: bool = False

    def _audio_callback(self, indata: np.ndarray, frames: int, time_info: dict, status: sd.CallbackFlags) -> None:
        if status:
            logger.warning(f"Audio stream status: {status}")
        if self._is_active:
            try:
                # Store a flat float32 array
                self._queue.put_nowait(indata.copy().flatten())
            except asyncio.QueueFull:
                logger.warning("Audio capture queue is full. Dropping audio frame.")

    async def start_stream(self) -> AsyncGenerator[np.ndarray, None]:
        """Starts audio capture and yields numpy arrays of chunk_size samples."""
        if self._is_active:
            raise RuntimeError("Audio stream is already active.")
        
        self._is_active = True
        
        # Ensure queue is empty before starting
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except asyncio.QueueEmpty:
                break
                
        try:
            self._stream = sd.InputStream(
                samplerate=self.config.sample_rate,
                channels=1,
                dtype=np.float32,
                blocksize=self.config.chunk_size,
                callback=self._audio_callback
            )
            self._stream.start()
            logger.info("Audio capture stream started.")
            
            while self._is_active:
                try:
                    # Use a timeout to allow graceful shutdown when _is_active becomes False
                    chunk = await asyncio.wait_for(self._queue.get(), timeout=0.5)
                    yield chunk
                except asyncio.TimeoutError:
                    continue
                    
        except Exception as e:
            logger.error(f"Failed to start audio stream: {e}")
            self._is_active = False
            raise
        finally:
            if self._stream:
                self._stream.stop()
                self._stream.close()
                self._stream = None
            logger.info("Audio capture stream stopped.")

    async def stop(self) -> None:
        """Stops the audio capture stream."""
        self._is_active = False
