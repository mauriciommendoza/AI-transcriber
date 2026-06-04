"""Ingestion service: turn a saved upload into extracted audio + persisted metadata."""

import datetime as dt
import uuid
from pathlib import Path

from ai_transcriber.audio import extract_wav, probe_duration_seconds
from ai_transcriber.config import Settings
from ai_transcriber.models import Video, VideoStatus
from ai_transcriber.storage import VideoRepository


def new_video_id() -> str:
    """Return a unique, filesystem-safe identifier for a newly uploaded video."""
    return uuid.uuid4().hex


class IngestionService:
    """Extracts audio from a saved upload, probes its duration, and persists metadata."""

    def __init__(self, settings: Settings, repository: VideoRepository) -> None:
        self._settings = settings
        self._repository = repository

    def ingest(self, *, video_id: str, original_filename: str, source_path: Path) -> Video:
        """Extract the WAV track for `source_path`, persist a `Video`, and return it."""
        audio_path = self._settings.audio_dir / f"{video_id}.wav"
        extract_wav(source_path, audio_path)
        duration = probe_duration_seconds(audio_path)
        video = Video(
            id=video_id,
            original_filename=original_filename,
            source_path=str(source_path),
            audio_path=str(audio_path),
            duration_s=duration,
            language=self._settings.language,
            status=VideoStatus.UPLOADED,
            created_at=dt.datetime.now(dt.UTC),
        )
        self._repository.add(video)
        return video
