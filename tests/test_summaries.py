import datetime as dt
from pathlib import Path

from ai_transcriber.models import Summary
from ai_transcriber.summaries import SummaryStore


def _summary(video_id: str) -> Summary:
    return Summary(
        video_id=video_id,
        model="qwen2.5:7b-instruct",
        created_at=dt.datetime(2026, 6, 3, tzinfo=dt.UTC),
        text="Un resumen fiel del video.",
    )


def test_save_then_load_round_trips(tmp_path: Path) -> None:
    # Arrange
    store = SummaryStore(tmp_path / "summaries")
    summary = _summary("vid1")

    # Act
    store.save(summary)

    # Assert
    assert store.load("vid1") == summary


def test_load_when_missing_returns_none(tmp_path: Path) -> None:
    # Act / Assert
    assert SummaryStore(tmp_path / "summaries").load("missing") is None
