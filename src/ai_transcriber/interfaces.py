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

    def unload(self) -> None:
        """Release the loaded model and its GPU memory (no-op if nothing is loaded)."""
        ...


class ChatModel(Protocol):
    """Completes a text prompt with a local LLM and returns the raw response.

    Implementations (e.g. Ollama) live behind this seam so the auditor LLM can be
    swapped without touching the audit logic.
    """

    def complete(self, prompt: str) -> str: ...
