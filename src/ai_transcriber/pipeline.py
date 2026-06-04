"""Orchestration tying the ASR/LLM stages to storage and status tracking."""

from pathlib import Path

import structlog

from ai_transcriber.auditing import Auditor
from ai_transcriber.interfaces import Transcriber
from ai_transcriber.models import AuditResult, Summary, Transcript, VideoStatus
from ai_transcriber.storage import VideoRepository
from ai_transcriber.suggestions import SuggestionStore
from ai_transcriber.summaries import SummaryStore
from ai_transcriber.summarization import Summarizer
from ai_transcriber.transcripts import TranscriptStore

_logger = structlog.get_logger(__name__)


class VideoNotFoundError(LookupError):
    """Raised when an operation targets an unknown video id."""


class TranscriptNotFoundError(LookupError):
    """Raised when auditing a video that has no transcript yet."""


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


class AuditService:
    """Runs the auditor over a stored transcript and persists its suggestions."""

    def __init__(
        self,
        auditor: Auditor,
        transcript_store: TranscriptStore,
        suggestion_store: SuggestionStore,
        repository: VideoRepository,
    ) -> None:
        self._auditor = auditor
        self._transcript_store = transcript_store
        self._suggestion_store = suggestion_store
        self._repository = repository

    def audit(self, video_id: str) -> AuditResult:
        """Audit a video's transcript, persist suggestions, and update its status."""
        if self._repository.get(video_id) is None:
            raise VideoNotFoundError(video_id)
        transcript = self._transcript_store.load(video_id)
        if transcript is None:
            raise TranscriptNotFoundError(video_id)
        self._repository.set_status(video_id, VideoStatus.AUDITING)
        try:
            result = self._auditor.audit(transcript)
        except Exception:
            self._repository.set_status(video_id, VideoStatus.FAILED)
            _logger.exception("audit_failed", video_id=video_id)
            raise
        self._suggestion_store.save(result)
        self._repository.set_status(video_id, VideoStatus.AUDITED)
        return result


class SummaryService:
    """Generates a grounded summary for a stored transcript and persists it."""

    def __init__(
        self,
        summarizer: Summarizer,
        transcript_store: TranscriptStore,
        summary_store: SummaryStore,
        repository: VideoRepository,
    ) -> None:
        self._summarizer = summarizer
        self._transcript_store = transcript_store
        self._summary_store = summary_store
        self._repository = repository

    def summarize(self, video_id: str) -> Summary:
        if self._repository.get(video_id) is None:
            raise VideoNotFoundError(video_id)
        transcript = self._transcript_store.load(video_id)
        if transcript is None:
            raise TranscriptNotFoundError(video_id)
        summary = self._summarizer.summarize(transcript)
        self._summary_store.save(summary)
        return summary
