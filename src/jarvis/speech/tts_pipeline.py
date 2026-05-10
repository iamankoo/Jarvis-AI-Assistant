import asyncio
import io
import re
import logging
import threading
from typing import AsyncGenerator
import numpy as np
import sounddevice as sd
from pydub import AudioSegment

from jarvis.speech.tts_providers import TTSProvider, VoiceConfig

logger = logging.getLogger(__name__)

class PlaybackController:
    def __init__(self, sample_rate: int = 22050):
        self.sample_rate = sample_rate
        self._is_playing = False
        self._is_paused = False
        self._shutdown_event = threading.Event()
        self._stream: sd.OutputStream | None = None
        self._audio_queue: asyncio.Queue[np.ndarray | None] = asyncio.Queue()
        self._playback_task: asyncio.Task | None = None

    @property
    def is_playing(self) -> bool:
        return self._is_playing

    async def play_stream(self, audio_gen: AsyncGenerator[bytes, None], is_mp3: bool = False) -> None:
        """Plays an async stream of audio bytes."""
        self._is_playing = True
        self._shutdown_event.clear()
        self._is_paused = False
        
        # Start the playback consumer loop if not running
        if not self._playback_task or self._playback_task.done():
            self._playback_task = asyncio.create_task(self._playback_consumer())
            
        try:
            async for chunk in audio_gen:
                if self._shutdown_event.is_set():
                    break
                    
                if not chunk:
                    continue
                    
                # Process and normalize chunk
                # For Piper (raw PCM 16-bit)
                if not is_mp3:
                    # Convert raw bytes to numpy float32
                    audio_data = np.frombuffer(chunk, dtype=np.int16).astype(np.float32) / 32768.0
                    
                    # Target -14 LUFS is roughly equivalent to normalizing RMS
                    # Simplistic volume normalization
                    rms = np.sqrt(np.mean(audio_data**2))
                    target_rms = 10 ** (-14 / 20)
                    if rms > 0:
                        audio_data = audio_data * (target_rms / rms)
                        # Clip to prevent distortion
                        audio_data = np.clip(audio_data, -1.0, 1.0)
                        
                    await self._audio_queue.put(audio_data)
                else:
                    # For ElevenLabs/gTTS (MP3 chunks)
                    # We need to accumulate enough to decode, or decode sequentially
                    # For simplicity, decode each chunk (assumes chunk is decodable MP3)
                    # Note: Production MP3 streaming requires a proper streaming decoder
                    try:
                        segment = AudioSegment.from_file(io.BytesIO(chunk), format="mp3")
                        # Normalize to -14 LUFS (approx)
                        change_in_dBFS = -14.0 - segment.dBFS
                        segment = segment.apply_gain(change_in_dBFS)
                        
                        samples = np.array(segment.get_array_of_samples(), dtype=np.float32) / 32768.0
                        if segment.channels == 2:
                            # Convert to mono
                            samples = samples.reshape(-1, 2).mean(axis=1)
                            
                        await self._audio_queue.put(samples)
                    except Exception as e:
                        logger.error(f"MP3 decode error in chunk: {e}")
                        
        except asyncio.CancelledError:
            self._shutdown_event.set()
        finally:
            if not self._shutdown_event.is_set():
                # Signal end of stream
                await self._audio_queue.put(None)

    async def _playback_consumer(self) -> None:
        """Consumes the audio queue and writes to the sounddevice stream."""
        # Wait for the first chunk to know the buffer
        first_chunk = await self._audio_queue.get()
        if first_chunk is None:
            self._is_playing = False
            return

        def callback(outdata: np.ndarray, frames: int, time, status):
            if status:
                logger.warning(f"Playback status: {status}")
            
            # This is a synchronous callback, we must manage it carefully
            # Usually better to write to stream directly, but sd.OutputStream allows callback
            pass # We will use blocking write instead of callback for simplicity

        try:
            self._stream = sd.OutputStream(
                samplerate=self.sample_rate, 
                channels=1, 
                dtype=np.float32
            )
            self._stream.start()
            
            # Write first chunk
            self._stream.write(first_chunk)
            
            while not self._shutdown_event.is_set():
                if self._is_paused:
                    await asyncio.sleep(0.1)
                    continue
                    
                chunk = await self._audio_queue.get()
                if chunk is None:
                    break
                    
                # write blocks until the audio is played
                # To prevent blocking the event loop, we run it in executor
                loop = asyncio.get_running_loop()
                await loop.run_in_executor(None, self._stream.write, chunk)
                
        except Exception as e:
            logger.error(f"Playback error: {e}")
        finally:
            if self._stream:
                self._stream.stop()
                self._stream.close()
                self._stream = None
            self._is_playing = False
            # Clear queue
            while not self._audio_queue.empty():
                self._audio_queue.get_nowait()

    async def interrupt(self) -> None:
        """Stops within 50ms."""
        self._shutdown_event.set()
        if self._stream:
            self._stream.abort() # Immediate stop
        self._is_playing = False
        
        # Clear queue
        while not self._audio_queue.empty():
            try:
                self._audio_queue.get_nowait()
            except asyncio.QueueEmpty:
                break

    async def pause(self) -> None:
        self._is_paused = True

    async def resume(self) -> None:
        self._is_paused = False


class TextPreprocessor:
    def __init__(self):
        self.abbreviations = {
            "mr.": "mister",
            "mrs.": "missus",
            "dr.": "doctor",
            "vs.": "versus",
            "etc.": "et cetera",
            "eg": "for example",
            "ie": "that is"
        }

    def preprocess(self, text: str) -> str:
        # Expand abbreviations
        for abbr, full in self.abbreviations.items():
            text = re.sub(rf'\b{re.escape(abbr)}\b', full, text, flags=re.IGNORECASE)
            
        # Basic number to word expansion (placeholder for a robust library like num2words)
        # e.g., '100' -> 'one hundred'
        # For this prototype, we pass them as is to Piper since Piper handles numbers okay.
        
        # Replace pauses with SSML or commas (Piper handles commas automatically)
        # We enforce commas for mid-sentence pauses
        text = text.replace(";", ",")
        text = text.replace(":", ",")
        
        return text


class TTSPipeline:
    def __init__(self, providers: list[TTSProvider]):
        self.providers = providers
        self.controller = PlaybackController()
        self.preprocessor = TextPreprocessor()
        
    async def speak(self, text: str, config: VoiceConfig) -> None:
        # Preprocess text
        clean_text = self.preprocessor.preprocess(text)
        
        # Select provider based on fallback chain
        selected_provider = None
        for provider in self.providers:
            if await provider.health_check():
                selected_provider = provider
                break
                
        if not selected_provider:
            logger.error("No TTS providers available!")
            return
            
        logger.info(f"Synthesizing using {selected_provider.__class__.__name__}")
        
        # 200ms natural pause before responding
        await asyncio.sleep(0.2)
        
        # Determine if output is mp3
        is_mp3 = not isinstance(selected_provider, __import__("jarvis.speech.tts_providers", fromlist=["PiperTTSProvider"]).PiperTTSProvider)
        
        try:
            audio_stream = selected_provider.synthesize(clean_text, config)
            await self.controller.play_stream(audio_stream, is_mp3=is_mp3)
        except Exception as e:
            logger.error(f"TTS synthesis error: {e}")
