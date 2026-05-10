import os
import asyncio
import logging
from abc import ABC, abstractmethod
from typing import AsyncGenerator, Literal
from pathlib import Path
import urllib.request
import httpx
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

class VoiceConfig(BaseModel):
    provider: Literal["piper", "elevenlabs", "gtts"] = "piper"
    voice_mode: Literal["CASUAL", "PROFESSIONAL", "ASSISTANT"] = "ASSISTANT"
    speaking_rate: float = Field(default=1.0, ge=0.8, le=1.2)
    volume: float = Field(default=1.0, ge=0.0, le=1.0)
    language: str = "en" # 'en' or 'hi'

class TTSProvider(ABC):
    @abstractmethod
    async def synthesize(self, text: str, config: VoiceConfig) -> AsyncGenerator[bytes, None]:
        pass
        
    @abstractmethod
    async def health_check(self) -> bool:
        pass


class PiperTTSProvider(TTSProvider):
    """PRIMARY, local, free. Indian English voice model."""
    def __init__(self, model_dir: str | Path = "data/models/piper"):
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        # Using a default Indian English female voice
        self.model_name = "en_IN-hfc_female-medium"
        self.model_path = self.model_dir / f"{self.model_name}.onnx"
        self.config_path = self.model_dir / f"{self.model_name}.onnx.json"
        self._voice = None

    def _download_if_missing(self) -> None:
        base_url = f"https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_IN/hfc_female/medium/{self.model_name}"
        if not self.model_path.exists():
            logger.info(f"Downloading Piper model {self.model_name}.onnx...")
            urllib.request.urlretrieve(f"{base_url}.onnx", self.model_path)
        if not self.config_path.exists():
            logger.info(f"Downloading Piper config {self.model_name}.onnx.json...")
            urllib.request.urlretrieve(f"{base_url}.onnx.json", self.config_path)

    def _init_piper(self) -> None:
        if self._voice is not None:
            return
        self._download_if_missing()
        
        from piper.voice import PiperVoice
        self._voice = PiperVoice.load(str(self.model_path), config_path=str(self.config_path))

    async def health_check(self) -> bool:
        try:
            await asyncio.to_thread(self._init_piper)
            return True
        except Exception as e:
            logger.error(f"Piper health check failed: {e}")
            return False

    async def synthesize(self, text: str, config: VoiceConfig) -> AsyncGenerator[bytes, None]:
        await asyncio.to_thread(self._init_piper)
        
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[bytes | None] = asyncio.Queue()
        
        def synthesize_sync():
            try:
                # Piper generates audio as 16-bit PCM 
                # synthesize_stream_raw yields raw bytes
                # Adjusted for rate if needed, though Piper natively might not support dynamic rate easily
                for audio_bytes in self._voice.synthesize_stream_raw(text):
                    loop.call_soon_threadsafe(queue.put_nowait, audio_bytes)
            except Exception as e:
                logger.error(f"Piper synthesis error: {e}")
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        # Run synthesis in executor since it's synchronous
        synthesis_task = asyncio.create_task(asyncio.to_thread(synthesize_sync))
        
        while True:
            chunk = await queue.get()
            if chunk is None:
                break
            yield chunk
            
        await synthesis_task


class ElevenLabsProvider(TTSProvider):
    """PREMIUM fallback. ElevenLabs API with Indian accent voice."""
    def __init__(self):
        self.api_key = os.getenv("ELEVENLABS_API_KEY")
        self.voice_id = os.getenv("ELEVENLABS_VOICE_ID", "pFZP5JQG7iQjIQuC4Bku") # Default fallback if unset

    async def health_check(self) -> bool:
        return bool(self.api_key)

    async def synthesize(self, text: str, config: VoiceConfig) -> AsyncGenerator[bytes, None]:
        if not self.api_key:
            raise RuntimeError("ElevenLabs API Key not set.")
            
        url = f"https://api.elevenlabs.io/v1/text-to-speech/{self.voice_id}/stream"
        headers = {
            "Accept": "audio/mpeg",
            "Content-Type": "application/json",
            "xi-api-key": self.api_key
        }
        data = {
            "text": text,
            "model_id": "eleven_multilingual_v2",
            "voice_settings": {
                "stability": 0.5,
                "similarity_boost": 0.5
            }
        }
        
        backoff = 1
        max_retries = 3
        
        async with httpx.AsyncClient() as client:
            for attempt in range(max_retries):
                try:
                    async with client.stream("POST", url, json=data, headers=headers) as response:
                        if response.status_code == 429:
                            raise httpx.HTTPStatusError("Rate Limit", request=response.request, response=response)
                        response.raise_for_status()
                        async for chunk in response.aiter_bytes():
                            yield chunk
                    break # Success
                except httpx.HTTPStatusError as e:
                    if e.response.status_code == 429 and attempt < max_retries - 1:
                        logger.warning(f"ElevenLabs rate limited. Backing off {backoff}s...")
                        await asyncio.sleep(backoff)
                        backoff *= 2
                    else:
                        logger.error(f"ElevenLabs error: {e}")
                        raise
                except Exception as e:
                    logger.error(f"ElevenLabs connection error: {e}")
                    raise


class GTTSProvider(TTSProvider):
    """EMERGENCY fallback. Google TTS."""
    async def health_check(self) -> bool:
        return True # Always available as long as we have internet

    async def synthesize(self, text: str, config: VoiceConfig) -> AsyncGenerator[bytes, None]:
        from gtts import gTTS
        import io
        
        loop = asyncio.get_running_loop()
        
        def synthesize_sync() -> bytes:
            lang = 'hi' if config.language == 'hi' else 'en'
            tld = 'co.in' # Indian accent
            tts = gTTS(text=text, lang=lang, tld=tld, slow=(config.speaking_rate < 1.0))
            fp = io.BytesIO()
            tts.write_to_fp(fp)
            return fp.getvalue()
            
        try:
            audio_bytes = await loop.run_in_executor(None, synthesize_sync)
            # gTTS doesn't stream natively (it writes the whole MP3 to buffer)
            # So we yield it as one chunk
            yield audio_bytes
        except Exception as e:
            logger.error(f"gTTS synthesis error: {e}")
            raise
