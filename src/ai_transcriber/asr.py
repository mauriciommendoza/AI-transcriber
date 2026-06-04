"""faster-whisper implementation of the Transcriber interface.

Isolated from the pure transcript-shaping module so importing the shaper does not
require the heavy ASR stack. The model is loaded lazily and falls back from GPU to
CPU when CUDA/cuDNN is unavailable, so transcription degrades instead of crashing.
"""

import datetime as dt
import gc
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Protocol

import structlog
from faster_whisper import WhisperModel

from ai_transcriber.config import Settings
from ai_transcriber.models import AsrInfo, Transcript
from ai_transcriber.transcription import WhisperSegment, build_transcript

_logger = structlog.get_logger(__name__)
_CPU_COMPUTE_TYPE = "int8"


class _TranscriptionInfo(Protocol):
    @property
    def duration(self) -> float: ...


class _WhisperModel(Protocol):
    def transcribe(
        self, audio: str, *, language: str, word_timestamps: bool, vad_filter: bool
    ) -> tuple[Iterable[WhisperSegment], _TranscriptionInfo]: ...


type ModelLoader = Callable[[str, str, str], _WhisperModel]


def _default_loader(model: str, device: str, compute_type: str) -> _WhisperModel:
    loaded: _WhisperModel = WhisperModel(model, device=device, compute_type=compute_type)
    return loaded


def load_model(
    loader: ModelLoader,
    *,
    model: str,
    device: str,
    gpu_compute: str,
    cpu_compute: str,
) -> tuple[_WhisperModel, str, str]:
    """Load the ASR model, falling back from GPU to CPU when CUDA is unusable.

    Returns the model plus the device and compute type actually used (recorded in the
    transcript's provenance). ``device="cpu"`` skips the GPU attempt entirely.
    """
    if device == "cpu":
        return loader(model, "cpu", cpu_compute), "cpu", cpu_compute
    try:
        return loader(model, "cuda", gpu_compute), "cuda", gpu_compute
    except Exception as exc:  # ctranslate2 raises various errors when CUDA/cuDNN is unusable
        _logger.warning("asr_cuda_unavailable_falling_back_to_cpu", error=str(exc))
        return loader(model, "cpu", cpu_compute), "cpu", cpu_compute


class FasterWhisperTranscriber:
    """Transcribes Spanish audio with faster-whisper (word timestamps + VAD filter)."""

    def __init__(self, settings: Settings, *, loader: ModelLoader = _default_loader) -> None:
        self._settings = settings
        self._loader = loader
        self._model: _WhisperModel | None = None
        self._device = ""
        self._compute_type = ""

    def transcribe(self, audio_path: Path, *, video_id: str, source_path: str) -> Transcript:
        model = self._ensure_model()
        segments, info = model.transcribe(
            str(audio_path),
            language=self._settings.language,
            word_timestamps=True,
            vad_filter=True,
        )
        asr = AsrInfo(
            engine="faster-whisper",
            model=self._settings.whisper_model,
            compute_type=self._compute_type,
            device=self._device,
        )
        return build_transcript(
            video_id=video_id,
            source_path=source_path,
            duration_s=info.duration,
            language=self._settings.language,
            asr=asr,
            segments=segments,
            created_at=dt.datetime.now(dt.UTC),
        )

    def unload(self) -> None:
        # Drop the model reference and force GC so CTranslate2 frees its GPU memory
        # before the Ollama auditor runs (the 8 GB budget can't hold both).
        self._model = None
        gc.collect()

    def _ensure_model(self) -> _WhisperModel:
        if self._model is None:
            self._model, self._device, self._compute_type = load_model(
                self._loader,
                model=self._settings.whisper_model,
                device=self._settings.whisper_device,
                gpu_compute=self._settings.whisper_compute_type,
                cpu_compute=_CPU_COMPUTE_TYPE,
            )
        return self._model
