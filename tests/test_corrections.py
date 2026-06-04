import datetime as dt
from pathlib import Path

import pytest

from ai_transcriber.corrections import CorrectionService, CorrectionStore
from ai_transcriber.models import (
    AsrInfo,
    CorrectionRecord,
    Segment,
    Transcript,
    Video,
    VideoStatus,
    Word,
)


def _record(edit_id: str) -> CorrectionRecord:
    return CorrectionRecord(
        edit_id=edit_id,
        video_id="v",
        audio_start=0.0,
        audio_end=1.0,
        audio_clip="data/clips/x.wav",
        original_text="a",
        corrected_text="b",
        edit_type="replace",
        source="human",
        origin="asr",
        word_probs=[0.5],
        editor="t",
        ts=dt.datetime(2026, 6, 3, tzinfo=dt.UTC),
    )


def _video() -> Video:
    return Video(
        id="v1",
        original_filename="v1.mp4",
        source_path="data/videos/v1.mp4",
        audio_path="data/audio/v1.wav",
        duration_s=2.0,
        language="es",
        status=VideoStatus.TRANSCRIBED,
        created_at=dt.datetime(2026, 6, 3, tzinfo=dt.UTC),
    )


def _transcript() -> Transcript:
    return Transcript(
        video_id="v1",
        source_path="data/videos/v1.mp4",
        duration_s=2.0,
        language="es",
        asr=AsrInfo(engine="e", model="m", compute_type="c", device="cpu"),
        created_at=dt.datetime(2026, 6, 3, tzinfo=dt.UTC),
        segments=[
            Segment(
                id=0,
                start=0.0,
                end=2.0,
                text="hola mundo",
                avg_logprob=-0.1,
                words=[
                    Word(w="hola", start=0.0, end=1.0, prob=0.3),
                    Word(w="mundo", start=1.0, end=2.0, prob=0.9),
                ],
            )
        ],
    )


def test_correction_store_appends_one_line_per_record(tmp_path: Path) -> None:
    # Arrange
    store = CorrectionStore(tmp_path / "corrections.jsonl")

    # Act
    store.append(_record("e1"))
    store.append(_record("e2"))

    # Assert
    lines = (tmp_path / "corrections.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2


def test_record_word_edit_captures_segment_span_and_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange — avoid real ffmpeg; the source WAV doesn't exist in this test
    monkeypatch.setattr("ai_transcriber.corrections.cut_wav_clip", lambda *args, **kwargs: None)
    store = CorrectionStore(tmp_path / "corrections.jsonl")
    service = CorrectionService(store, tmp_path / "clips", "tester")
    transcript = _transcript()
    transcript.segments[0].words[0].w = "ola"  # the edit has already been applied

    # Act
    record = service.record_word_edit(
        video=_video(),
        transcript=transcript,
        segment_id=0,
        word_index=0,
        original_word="hola",
    )

    # Assert — segment-level audio span + reconstructed original/corrected text
    assert record.original_text == "hola mundo"
    assert record.corrected_text == "ola mundo"
    assert record.audio_start == 0.0
    assert record.audio_end == 2.0
    assert record.word_probs == [0.3, 0.9]
    assert record.editor == "tester"
    assert record.edit_type == "replace"
    assert (tmp_path / "corrections.jsonl").exists()
