"""Orchestration that ties the transcriber to storage and status tracking."""

from pathlib import Path

import structlog

from ai_transcriber.interfaces import Transcriber
from ai_transcriber.models import Transcript, VideoStatus
from ai_transcriber.storage import VideoRepository
from ai_transcriber.transcripts import TranscriptStore

_logger = structlog.get_logger(__name__)


class VideoNotFoundError(LookupError):
    """Raised when transcription is requested for an unknown video id."""


class TranscriptionService:
    """Runs the ASR stage for a stored video and tracks its status.

    Depends on the `Transcriber` interface, not a concrete engine, so the ASR
    implementation stays swappable.
    """

    def __init__(
        self, transcriber: Transcriber, store: TranscriptStore, repository: VideoRepository
    ) -> None:
        self._transcriber = transcriber
        self._store = store
        self._repository = repository

    def transcribe(self, video_id: str) -> Transcript:
        """Transcribe a video's audio, persist the transcript, and update its status."""
        video = self._repository.get(video_id)
        if video is None:
            raise VideoNotFoundError(video_id)
        self._repository.set_status(video_id, VideoStatus.TRANSCRIBING)
        try:
            transcript = self._transcriber.transcribe(
                Path(video.audio_path), video_id=video.id, source_path=video.source_path
            )
        except Exception:
            self._repository.set_status(video_id, VideoStatus.FAILED)
            _logger.exception("transcription_failed", video_id=video_id)
            raise
        self._store.save(transcript)
        self._repository.set_status(video_id, VideoStatus.TRANSCRIBED)
        return transcript
