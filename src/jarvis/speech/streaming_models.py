from typing import Literal
from pydantic import BaseModel, Field
from datetime import datetime

class VADResult(BaseModel):
    speech_probability: float
    is_speech: bool
    is_end: bool

class TranscriptChunk(BaseModel):
    text: str
    is_final: bool
    confidence: float
    language: str

class PipelineConfig(BaseModel):
    # Audio capture
    sample_rate: int = 16000
    chunk_size: int = 512
    max_queue_size: int = 100
    
    # VAD
    vad_threshold_start: float = 0.7
    vad_threshold_end: float = 0.3
    vad_min_silence_ms: int = 800
    vad_end_duration_ms: int = 500
    
    # STT
    stt_model: str = "tiny.en"
    stt_partial_interval_ms: int = 500
    stt_min_confidence: float = 0.6
    
    # Pipeline limits
    context_window_size: int = 3
    context_reset_timeout_minutes: int = 5
