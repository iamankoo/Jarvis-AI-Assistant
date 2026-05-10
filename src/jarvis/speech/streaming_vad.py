import logging
import asyncio
import numpy as np
from pathlib import Path
import urllib.request
import os

from jarvis.speech.streaming_models import PipelineConfig, VADResult

logger = logging.getLogger(__name__)

class StreamingVAD:
    def __init__(self, config: PipelineConfig, model_dir: Path | str = "data/models") -> None:
        self.config = config
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.model_path = self.model_dir / "silero_vad.onnx"
        
        self._session = None
        self._h = None
        self._c = None
        
        # State tracking
        self._is_speech = False
        self._speech_frames = 0
        self._silence_frames = 0
        
        # Calculations based on sample rate and chunk size
        # 512 samples at 16kHz = 32ms per frame
        self._frame_ms = (self.config.chunk_size / self.config.sample_rate) * 1000
        self._start_frames_required = 3
        self._end_frames_required = int(self.config.vad_end_duration_ms / self._frame_ms)

    def _download_model_if_missing(self) -> None:
        if not self.model_path.exists():
            logger.info("Downloading Silero VAD ONNX model...")
            url = "https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx"
            urllib.request.urlretrieve(url, str(self.model_path))
            logger.info("Silero VAD model downloaded.")

    def _init_onnx(self) -> None:
        if self._session is not None:
            return
            
        import onnxruntime as ort
        
        self._download_model_if_missing()
        
        options = ort.SessionOptions()
        options.inter_op_num_threads = 1
        options.intra_op_num_threads = 1
        
        self._session = ort.InferenceSession(
            str(self.model_path), 
            providers=['CPUExecutionProvider'],
            sess_options=options
        )
        
        self._reset_states()

    def _reset_states(self) -> None:
        self._h = np.zeros((2, 1, 64), dtype=np.float32)
        self._c = np.zeros((2, 1, 64), dtype=np.float32)

    async def process_chunk(self, chunk: np.ndarray) -> VADResult:
        """Processes a chunk of audio and returns VAD state."""
        if self._session is None:
            # Init in a thread to not block if downloading
            await asyncio.to_thread(self._init_onnx)
            
        # Run inference in thread pool to not block async loop
        prob = await asyncio.to_thread(self._run_inference, chunk)
        
        is_end = False
        
        if prob > self.config.vad_threshold_start:
            self._speech_frames += 1
            self._silence_frames = 0
            if self._speech_frames >= self._start_frames_required:
                self._is_speech = True
        elif prob < self.config.vad_threshold_end:
            self._silence_frames += 1
            self._speech_frames = 0
            if self._is_speech and self._silence_frames >= self._end_frames_required:
                self._is_speech = False
                is_end = True
                
        # If it was an end, reset the RNN states to cleanly start next utterance
        if is_end:
            self._reset_states()
            
        return VADResult(
            speech_probability=prob,
            is_speech=self._is_speech,
            is_end=is_end
        )

    def _run_inference(self, chunk: np.ndarray) -> float:
        # Silero VAD expects [batch, samples]
        # Ensure it's float32
        x = chunk.astype(np.float32)
        if len(x.shape) == 1:
            x = np.expand_dims(x, 0)
            
        sr = np.array(self.config.sample_rate, dtype=np.int64)
        
        inputs = {
            'input': x,
            'sr': sr,
            'h': self._h,
            'c': self._c
        }
        
        out, h, c = self._session.run(None, inputs)
        
        self._h = h
        self._c = c
        
        return float(out[0][0])
