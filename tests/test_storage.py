import datetime as dt
from pathlib import Path

from ai_transcriber.models import Video, VideoStatus
from ai_transcriber.storage import VideoRepository


def _video(video_id: str, created_at: dt.datetime) -> Video:
    return Video(
        id=video_id,
        original_filename=f"{video_id}.mp4",
        source_path=f"/data/videos/{video_id}.mp4",
        audio_path=f"/data/audio/{video_id}.wav",
        duration_s=12.5,
        language="es",
        status=VideoStatus.UPLOADED,
        created_at=created_at,
    )


def _repository(tmp_path: Path) -> VideoRepository:
    repository = VideoRepository(tmp_path / "test.sqlite")
    repository.initialize()
    return repository


def test_add_then_get_returns_equal_video(tmp_path: Path) -> None:
    # Arrange
    repository = _repository(tmp_path)
    video = _video("abc123", dt.datetime(2026, 6, 3, 12, 0, tzinfo=dt.UTC))
    repository.add(video)

    # Act
    fetched = repository.get("abc123")

    # Assert
    assert fetched == video


def test_get_when_id_unknown_returns_none(tmp_path: Path) -> None:
    # Arrange
    repository = _repository(tmp_path)

    # Act / Assert
    assert repository.get("missing") is None


def test_list_all_orders_by_created_at_descending(tmp_path: Path) -> None:
    # Arrange
    repository = _repository(tmp_path)
    repository.add(_video("older", dt.datetime(2026, 6, 1, tzinfo=dt.UTC)))
    repository.add(_video("newer", dt.datetime(2026, 6, 3, tzinfo=dt.UTC)))

    # Act
    listed = repository.list_all()

    # Assert
    assert [video.id for video in listed] == ["newer", "older"]


def test_set_status_updates_persisted_status(tmp_path: Path) -> None:
    # Arrange
    repository = _repository(tmp_path)
    repository.add(_video("abc", dt.datetime(2026, 6, 3, tzinfo=dt.UTC)))

    # Act
    repository.set_status("abc", VideoStatus.TRANSCRIBED)

    # Assert
    fetched = repository.get("abc")
    assert fetched is not None
    assert fetched.status is VideoStatus.TRANSCRIBED


def test_delete_removes_the_video(tmp_path: Path) -> None:
    # Arrange
    repository = _repository(tmp_path)
    repository.add(_video("abc", dt.datetime(2026, 6, 3, tzinfo=dt.UTC)))

    # Act
    repository.delete("abc")

    # Assert
    assert repository.get("abc") is None
