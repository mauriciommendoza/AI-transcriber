import datetime as dt
import json
from pathlib import Path

import pytest

from ai_transcriber.auditing import Auditor
from ai_transcriber.models import AsrInfo, Segment, Transcript, Video, VideoStatus, Word
from ai_transcriber.pipeline import (
    AuditService,
    SummaryService,
    TranscriptionService,
    TranscriptNotFoundError,
    VideoNotFoundError,
)
from ai_transcriber.storage import VideoRepository
from ai_transcriber.suggestions import SuggestionStore
from ai_transcriber.summaries import SummaryStore
from ai_transcriber.summarization import Summarizer
from ai_transcriber.transcripts import TranscriptStore


class _StubTranscriber:
    def __init__(self, *, fail: bool = False) -> None:
        self._fail = fail

    def transcribe(self, audio_path: Path, *, video_id: str, source_path: str) -> Transcript:
        if self._fail:
            raise RuntimeError("engine boom")
        return Transcript(
            video_id=video_id,
            source_path=source_path,
            duration_s=1.0,
            language="es",
            asr=AsrInfo(engine="stub", model="stub", compute_type="int8", device="cpu"),
            created_at=dt.datetime(2026, 6, 3, tzinfo=dt.UTC),
            segments=[],
        )

    def unload(self) -> None:
        pass


class _FakeChat:
    def __init__(self, response: str, *, fail: bool = False) -> None:
        self._response = response
        self._fail = fail

    def complete(self, prompt: str) -> str:
        if self._fail:
            raise RuntimeError("llm boom")
        return self._response


def _video(video_id: str) -> Video:
    return Video(
        id=video_id,
        original_filename=f"{video_id}.mp4",
        source_path=f"data/videos/{video_id}.mp4",
        audio_path=f"data/audio/{video_id}.wav",
        duration_s=1.0,
        language="es",
        status=VideoStatus.UPLOADED,
        created_at=dt.datetime(2026, 6, 3, tzinfo=dt.UTC),
    )


def _transcript_with_low_confidence(video_id: str) -> Transcript:
    return Transcript(
        video_id=video_id,
        source_path=f"data/videos/{video_id}.mp4",
        duration_s=1.0,
        language="es",
        asr=AsrInfo(engine="e", model="m", compute_type="c", device="cpu"),
        created_at=dt.datetime(2026, 6, 3, tzinfo=dt.UTC),
        segments=[
            Segment(
                id=0,
                start=0.0,
                end=1.0,
                text="hola mundo",
                avg_logprob=-0.2,
                words=[
                    Word(w="hola", start=0.0, end=0.5, prob=0.3),
                    Word(w="mundo", start=0.5, end=1.0, prob=0.95),
                ],
            )
        ],
    )


# --- TranscriptionService ----------------------------------------------------


def _transcription(
    tmp_path: Path, *, fail: bool = False
) -> tuple[TranscriptionService, VideoRepository]:
    repository = VideoRepository(tmp_path / "db.sqlite")
    repository.initialize()
    store = TranscriptStore(tmp_path / "transcripts")
    service = TranscriptionService(_StubTranscriber(fail=fail), store, repository)
    return service, repository


def test_transcribe_saves_transcript_and_marks_transcribed(tmp_path: Path) -> None:
    # Arrange
    service, repository = _transcription(tmp_path)
    repository.add(_video("vid1"))

    # Act
    transcript = service.transcribe("vid1")

    # Assert
    assert transcript.video_id == "vid1"
    fetched = repository.get("vid1")
    assert fetched is not None
    assert fetched.status is VideoStatus.TRANSCRIBED


def test_transcribe_when_engine_fails_marks_failed_and_reraises(tmp_path: Path) -> None:
    # Arrange
    service, repository = _transcription(tmp_path, fail=True)
    repository.add(_video("vid1"))

    # Act / Assert
    with pytest.raises(RuntimeError, match="engine boom"):
        service.transcribe("vid1")
    fetched = repository.get("vid1")
    assert fetched is not None
    assert fetched.status is VideoStatus.FAILED


def test_transcribe_when_video_unknown_raises_video_not_found(tmp_path: Path) -> None:
    # Arrange
    service, _ = _transcription(tmp_path)

    # Act / Assert
    with pytest.raises(VideoNotFoundError):
        service.transcribe("missing")


# --- AuditService ------------------------------------------------------------


def _audit(
    tmp_path: Path, chat: _FakeChat
) -> tuple[AuditService, VideoRepository, TranscriptStore]:
    repository = VideoRepository(tmp_path / "db.sqlite")
    repository.initialize()
    transcript_store = TranscriptStore(tmp_path / "transcripts")
    suggestion_store = SuggestionStore(tmp_path / "suggestions")
    auditor = Auditor(chat, model_name="qwen2.5", temperature=0.1, threshold=0.5)
    service = AuditService(auditor, transcript_store, suggestion_store, repository)
    return service, repository, transcript_store


_SUGGESTION_JSON = json.dumps(
    {"suggestions": [{"word_range": [0, 0], "original": "hola", "suggested": "ola", "reason": "r"}]}
)


def test_audit_saves_suggestions_and_marks_audited(tmp_path: Path) -> None:
    # Arrange
    service, repository, transcript_store = _audit(tmp_path, _FakeChat(_SUGGESTION_JSON))
    repository.add(_video("vid1"))
    transcript_store.save(_transcript_with_low_confidence("vid1"))

    # Act
    result = service.audit("vid1")

    # Assert
    assert len(result.suggestions) == 1
    fetched = repository.get("vid1")
    assert fetched is not None
    assert fetched.status is VideoStatus.AUDITED


def test_audit_when_no_transcript_raises(tmp_path: Path) -> None:
    # Arrange
    service, repository, _ = _audit(tmp_path, _FakeChat("{}"))
    repository.add(_video("vid1"))

    # Act / Assert
    with pytest.raises(TranscriptNotFoundError):
        service.audit("vid1")


def test_audit_when_video_unknown_raises(tmp_path: Path) -> None:
    # Arrange
    service, _, _ = _audit(tmp_path, _FakeChat("{}"))

    # Act / Assert
    with pytest.raises(VideoNotFoundError):
        service.audit("missing")


def test_audit_when_llm_fails_marks_failed_and_reraises(tmp_path: Path) -> None:
    # Arrange
    service, repository, transcript_store = _audit(tmp_path, _FakeChat("", fail=True))
    repository.add(_video("vid1"))
    transcript_store.save(_transcript_with_low_confidence("vid1"))

    # Act / Assert
    with pytest.raises(RuntimeError, match="llm boom"):
        service.audit("vid1")
    fetched = repository.get("vid1")
    assert fetched is not None
    assert fetched.status is VideoStatus.FAILED


# --- SummaryService ----------------------------------------------------------


def _summary_service(
    tmp_path: Path, chat: _FakeChat
) -> tuple[SummaryService, VideoRepository, TranscriptStore]:
    repository = VideoRepository(tmp_path / "db.sqlite")
    repository.initialize()
    transcript_store = TranscriptStore(tmp_path / "transcripts")
    summary_store = SummaryStore(tmp_path / "summaries")
    summarizer = Summarizer(chat, model_name="qwen2.5")
    service = SummaryService(summarizer, transcript_store, summary_store, repository)
    return service, repository, transcript_store


def test_summarize_saves_and_returns(tmp_path: Path) -> None:
    # Arrange
    service, repository, transcript_store = _summary_service(tmp_path, _FakeChat("Resumen."))
    repository.add(_video("vid1"))
    transcript_store.save(_transcript_with_low_confidence("vid1"))

    # Act
    summary = service.summarize("vid1")

    # Assert
    assert summary.text == "Resumen."
    assert SummaryStore(tmp_path / "summaries").load("vid1") is not None


def test_summarize_when_no_transcript_raises(tmp_path: Path) -> None:
    # Arrange
    service, repository, _ = _summary_service(tmp_path, _FakeChat("x"))
    repository.add(_video("vid1"))

    # Act / Assert
    with pytest.raises(TranscriptNotFoundError):
        service.summarize("vid1")
