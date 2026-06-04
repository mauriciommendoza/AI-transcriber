import datetime as dt
from pathlib import Path

import pytest

from ai_transcriber.models import AsrInfo, Transcript, Video, VideoStatus
from ai_transcriber.pipeline import TranscriptionService, VideoNotFoundError
from ai_transcriber.storage import VideoRepository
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


def _service(tmp_path: Path, *, fail: bool = False) -> tuple[TranscriptionService, VideoRepository]:
    repository = VideoRepository(tmp_path / "db.sqlite")
    repository.initialize()
    store = TranscriptStore(tmp_path / "transcripts")
    service = TranscriptionService(_StubTranscriber(fail=fail), store, repository)
    return service, repository


def test_transcribe_saves_transcript_and_marks_transcribed(tmp_path: Path) -> None:
    # Arrange
    service, repository = _service(tmp_path)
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
    service, repository = _service(tmp_path, fail=True)
    repository.add(_video("vid1"))

    # Act / Assert
    with pytest.raises(RuntimeError, match="engine boom"):
        service.transcribe("vid1")
    fetched = repository.get("vid1")
    assert fetched is not None
    assert fetched.status is VideoStatus.FAILED


def test_transcribe_when_video_unknown_raises_video_not_found(tmp_path: Path) -> None:
    # Arrange
    service, _ = _service(tmp_path)

    # Act / Assert
    with pytest.raises(VideoNotFoundError):
        service.transcribe("missing")
