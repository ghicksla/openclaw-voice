"""
Speech-to-Text module using Whisper.
"""

import asyncio
from functools import partial

import numpy as np
from loguru import logger

try:
    from .audio_processing import preprocess as _preprocess_audio
except Exception as e:  # scipy/noisereduce missing — preprocessing is optional
    _preprocess_audio = None
    logger.warning(f"Audio preprocessing unavailable, STT will use raw audio: {e}")

# Noise reduction on a short clip can take as long as the recording.
SHORT_CLIP_MAX_SECONDS = 8.0
SAMPLE_RATE_HZ = 16000


class WhisperSTT:
    """Whisper-based Speech-to-Text."""
    
    def __init__(
        self,
        model_name: str = "base",
        device: str = "auto",
        language: str = "en",
    ):
        self.model_name = model_name
        self.device = device
        self.language = language
        self.model = None
        self._backend = "mock"
        self._load_model()
    
    def _load_model(self):
        """Load the Whisper model."""
        # Prefer faster-whisper (CPU-friendly, no torch required).
        try:
            from faster_whisper import WhisperModel
            
            if self.device == "auto":
                self.device = "cpu"

            if self.device not in ("cpu", "cuda"):
                logger.warning(f"Unknown STT device '{self.device}', falling back to cpu")
                self.device = "cpu"

            # int8 is extremely slow on CPUs without AVX. float32 is the fast path.
            compute_type = "float16" if self.device == "cuda" else "float32"
            
            logger.info(f"Loading faster-whisper {self.model_name} on {self.device}")
            self.model = WhisperModel(
                self.model_name,
                device=self.device,
                compute_type=compute_type,
            )
            self._backend = "faster-whisper"
            logger.info("✅ faster-whisper loaded")
            return
        except ImportError:
            logger.warning("faster-whisper not available")
        except Exception as e:
            logger.warning(f"faster-whisper failed: {e}")

        # Mock mode for testing
        logger.warning("⚠️ No STT backend - using mock mode")
        self._backend = "mock"
    
    def _final_pass_settings(self, audio: np.ndarray) -> tuple[int, bool, bool]:
        """Return (beam_size, preprocess, vad_filter) for the reply transcript.

        On CPU, beam 5 plus a VAD filter is the slow path. Use beam 1 and skip
        the VAD filter. Skip noise reduction on short clips.
        """
        short_clip = len(audio) < int(SHORT_CLIP_MAX_SECONDS * SAMPLE_RATE_HZ)
        if self.device == "cpu":
            return 1, not short_clip, False
        return 5, True, True

    async def transcribe(self, audio: np.ndarray) -> str:
        """Transcribe audio to text. This is the pass that may start a reply."""
        beam_size, preprocess, vad_filter = self._final_pass_settings(audio)
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None,
            partial(
                self._transcribe_sync,
                audio,
                beam_size,
                preprocess=preprocess,
                vad_filter=vad_filter,
            ),
        )

    def _transcribe_sync(
        self,
        audio: np.ndarray,
        beam_size: int = 5,
        *,
        preprocess: bool = True,
        vad_filter: bool = True,
    ) -> str:
        """Synchronous transcription."""
        if self._backend == "faster-whisper":
            if preprocess and _preprocess_audio is not None:
                try:
                    audio = _preprocess_audio(audio)
                except Exception as e:
                    logger.warning(f"Audio preprocessing failed, using raw audio: {e}")
            segments, info = self.model.transcribe(
                audio,
                language=self.language,
                beam_size=beam_size,
                vad_filter=vad_filter,
            )
            return " ".join(segment.text for segment in segments).strip()

        else:
            # Mock mode - return placeholder
            logger.debug(f"Mock STT: received {len(audio)} samples")
            return "[Mock transcription - install whisper for real STT]"
