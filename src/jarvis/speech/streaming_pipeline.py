import asyncio
import logging
import re
import time
from uuid import uuid4

from jarvis.core.models import AssistantRequest, LanguageStyle
from jarvis.core.orchestrator import AssistantOrchestrator
from jarvis.speech.speaker import SpeakerEngine
from jarvis.speech.streaming_models import PipelineConfig, TranscriptChunk
from jarvis.speech.streaming_capture import AudioCapturer
from jarvis.speech.streaming_vad import StreamingVAD
from jarvis.speech.streaming_stt import StreamingSTT

logger = logging.getLogger(__name__)

class VoicePipeline:
    def __init__(
        self,
        config: PipelineConfig,
        orchestrator: AssistantOrchestrator,
        speaker: SpeakerEngine
    ) -> None:
        self.config = config
        self.orchestrator = orchestrator
        self.speaker = speaker
        
        self.capturer = AudioCapturer(config)
        self.vad = StreamingVAD(config)
        self.stt = StreamingSTT(config)
        
        self._is_active = False
        self._tasks: list[asyncio.Task] = []
        
        # Context management
        self._conversation_id = uuid4().hex
        self._utterance_history: list[str] = []
        self._last_interaction = time.monotonic()
        
        # Interruption tracking
        self._tts_active = False
        self._playback_tasks: list[asyncio.Task] = []

    async def start(self) -> None:
        if self._is_active:
            return
            
        logger.info("Starting Streaming Voice Pipeline...")
        self._is_active = True
        
        await self.stt.start()
        
        # Start core pipeline loops
        self._tasks.append(asyncio.create_task(self._audio_processing_loop()))
        self._tasks.append(asyncio.create_task(self._stt_processing_loop()))

    async def stop(self) -> None:
        logger.info("Stopping Streaming Voice Pipeline...")
        self._is_active = False
        await self.capturer.stop()
        await self.stt.stop()
        
        for task in self._tasks:
            task.cancel()
        for task in self._playback_tasks:
            task.cancel()
            
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()
        
        await self.speaker.stop()

    async def pause_output(self) -> None:
        """Interrupts currently speaking TTS."""
        if self._tts_active:
            logger.info("Interrupting TTS output...")
            self._tts_active = False
            await self.speaker.stop()
            # Cancel any pending playback pushing tasks
            for task in self._playback_tasks:
                if not task.done():
                    task.cancel()
            self._playback_tasks.clear()

    async def resume_output(self) -> None:
        # Not applicable if we flushed, but could be implemented if we cached the stream
        pass

    async def handle_wake_event(self) -> None:
        await self.pause_output()
        logger.info("Wake event handled in pipeline.")

    async def _audio_processing_loop(self) -> None:
        """Pulls audio from microphone, runs VAD, pushes to STT if speech is detected."""
        try:
            audio_stream = self.capturer.start_stream()
            
            async for chunk in audio_stream:
                if not self._is_active:
                    break
                    
                vad_res = await self.vad.process_chunk(chunk)
                
                # Full-duplex interruption: if we are speaking and user starts speaking
                if vad_res.is_speech and self._tts_active:
                    # Simple heuristic: Only interrupt if confident speech
                    if vad_res.speech_probability > 0.8:
                        await self.pause_output()
                
                if vad_res.is_speech:
                    await self.stt.push_audio(chunk, is_final=False)
                elif vad_res.is_end:
                    # Push final chunk of silence to flush STT
                    await self.stt.push_audio(chunk, is_final=True)
                    
        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.error(f"Audio processing loop error: {e}")

    async def _stt_processing_loop(self) -> None:
        """Consumes transcripts from STT and routes to orchestrator."""
        try:
            async for transcript in self.stt.transcribe_stream():
                if not self._is_active:
                    break
                    
                if not transcript.is_final:
                    # Could update a live UI here
                    logger.debug(f"Partial: {transcript.text}")
                    continue
                    
                logger.info(f"Final Transcript: {transcript.text} (conf={transcript.confidence:.2f})")
                
                # Check confidence
                if transcript.confidence < self.config.stt_min_confidence:
                    await self.speaker.speak("Could you repeat that?", language=LanguageStyle.ENGLISH)
                    continue
                    
                # Context reset check
                if time.monotonic() - self._last_interaction > (self.config.context_reset_timeout_minutes * 60):
                    self._utterance_history.clear()
                    self._conversation_id = uuid4().hex
                    logger.info("Conversation context reset due to timeout.")
                
                self._last_interaction = time.monotonic()
                self._utterance_history.append(f"User: {transcript.text}")
                if len(self._utterance_history) > self.config.context_window_size * 2:
                    self._utterance_history.pop(0)

                # Route to orchestrator
                task = asyncio.create_task(self._process_orchestrator_stream(transcript))
                self._playback_tasks.append(task)
                
        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.error(f"STT processing loop error: {e}")

    async def _process_orchestrator_stream(self, transcript: TranscriptChunk) -> None:
        """Handles streaming the orchestrator response to TTS."""
        self._tts_active = True
        
        request = AssistantRequest(
            session_id=self._conversation_id,
            source="voice_pipeline",
            text=transcript.text,
            metadata={
                "language": transcript.language,
                "confidence": transcript.confidence,
                "timestamp": time.time(),
                "history": self._utterance_history
            }
        )
        
        buffer = ""
        full_response = ""
        
        try:
            async for chunk in self.orchestrator.stream(request):
                if not self._tts_active:
                    break # Interrupted!
                    
                buffer += chunk
                full_response += chunk
                
                # Sentence boundary detection
                if re.search(r'[.!?]\s+$', buffer) or re.search(r'[.!?]$', buffer):
                    sentence = buffer.strip()
                    buffer = ""
                    if sentence:
                        # Dispatch to speaker sequentially without blocking stream ingestion
                        await self.speaker.speak(sentence, language=LanguageStyle(transcript.language) if transcript.language in ["hi", "en"] else LanguageStyle.ENGLISH)
            
            # Flush remaining buffer
            if buffer.strip() and self._tts_active:
                await self.speaker.speak(buffer.strip(), language=LanguageStyle(transcript.language) if transcript.language in ["hi", "en"] else LanguageStyle.ENGLISH)
                
            self._utterance_history.append(f"Jarvis: {full_response}")
            if len(self._utterance_history) > self.config.context_window_size * 2:
                self._utterance_history.pop(0)
                
        except asyncio.CancelledError:
            logger.info("Orchestrator stream processing cancelled (interrupted).")
        except Exception as e:
            logger.error(f"Orchestrator stream error: {e}")
        finally:
            self._tts_active = False
