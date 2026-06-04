import datetime as dt
from pathlib import Path

from ai_transcriber.models import AsrInfo, Segment, Transcript, Word
from ai_transcriber.transcripts import TranscriptStore


def _transcript(video_id: str) -> Transcript:
    return Transcript(
        video_id=video_id,
        source_path=f"data/videos/{video_id}.mp4",
        duration_s=3.21,
        language="es",
        asr=AsrInfo(
            engine="faster-whisper", model="large-v3", compute_type="int8_float16", device="cuda"
        ),
        created_at=dt.datetime(2026, 6, 3, tzinfo=dt.UTC),
        segments=[
            Segment(
                id=0,
                start=0.0,
                end=1.0,
                text="hola",
                avg_logprob=-0.1,
                words=[Word(w="hola", start=0.0, end=1.0, prob=0.9)],
            )
        ],
    )


def test_save_then_load_round_trips(tmp_path: Path) -> None:
    # Arrange
    store = TranscriptStore(tmp_path / "transcripts")
    transcript = _transcript("vid1")

    # Act
    store.save(transcript)
    loaded = store.load("vid1")

    # Assert
    assert loaded == transcript


def test_save_writes_json_at_expected_path(tmp_path: Path) -> None:
    # Arrange
    store = TranscriptStore(tmp_path / "transcripts")

    # Act
    path = store.save(_transcript("abc"))

    # Assert
    assert path == tmp_path / "transcripts" / "abc.json"
    assert path.exists()


def test_load_when_missing_returns_none(tmp_path: Path) -> None:
    # Arrange
    store = TranscriptStore(tmp_path / "transcripts")

    # Act / Assert
    assert store.load("missing") is None
