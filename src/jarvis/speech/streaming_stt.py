import asyncio
import logging
import numpy as np
from typing import AsyncGenerator
from faster_whisper import WhisperModel

from jarvis.speech.streaming_models import PipelineConfig, TranscriptChunk

logger = logging.getLogger(__name__)

class StreamingSTT:
    def __init__(self, config: PipelineConfig, download_root: str = "data/models") -> None:
        self.config = config
        self.download_root = download_root
        self._model: WhisperModel | None = None
        self._is_active = False
        
        # We will use a queue to receive audio chunks to process
        self._queue: asyncio.Queue[tuple[np.ndarray, bool]] = asyncio.Queue()

    def _init_model(self) -> None:
        if self._model is not None:
            return
        logger.info(f"Loading faster-whisper model '{self.config.stt_model}' for streaming STT...")
        self._model = WhisperModel(
            self.config.stt_model,
            device="cpu",
            compute_type="int8",
            download_root=self.download_root
        )
        logger.info("faster-whisper model loaded.")

    async def start(self) -> None:
        self._is_active = True
        await asyncio.to_thread(self._init_model)

    async def stop(self) -> None:
        self._is_active = False

    async def push_audio(self, audio: np.ndarray, is_final: bool = False) -> None:
        """Push accumulated audio buffer to be transcribed."""
        await self._queue.put((audio, is_final))

    async def transcribe_stream(self) -> AsyncGenerator[TranscriptChunk, None]:
        """Continuously pulls from queue and yields transcript chunks."""
        loop = asyncio.get_running_loop()
        
        while self._is_active:
            try:
                audio_buffer, is_final = await asyncio.wait_for(self._queue.get(), timeout=0.5)
            except asyncio.TimeoutError:
                continue
                
            if len(audio_buffer) == 0:
                continue
                
            # Transcribe
            try:
                segments, info = await loop.run_in_executor(None, self._transcribe, audio_buffer)
                
                text = " ".join(segment.text.strip() for segment in segments).strip()
                
                if text:
                    yield TranscriptChunk(
                        text=text,
                        is_final=is_final,
                        confidence=getattr(info, "language_probability", 1.0),
                        language=getattr(info, "language", "unknown")
                    )
            except Exception as e:
                logger.error(f"Streaming STT error: {e}")

    def _transcribe(self, audio: np.ndarray):
        if self._model is None:
            raise RuntimeError("Model not initialized")
            
        return self._model.transcribe(
            audio,
            language="en", # You can make this dynamic later
            task="transcribe",
            beam_size=5,
            condition_on_previous_text=False,
            temperature=0.0,
            vad_filter=False # We already did VAD
        )
