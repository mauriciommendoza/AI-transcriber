"""Swappable engine interfaces -- the seams for changing ASR/LLM implementations."""

from pathlib import Path
from typing import Protocol

from ai_transcriber.models import Transcript


class Transcriber(Protocol):
    """Produces a word-timestamped Spanish transcript from an audio file.

    Concrete engines (e.g. faster-whisper) live behind this seam so the ASR engine
    can be swapped without touching the rest of the pipeline.
    """

    def transcribe(self, audio_path: Path, *, video_id: str, source_path: str) -> Transcript: ...
