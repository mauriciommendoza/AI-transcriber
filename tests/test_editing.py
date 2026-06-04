import datetime as dt

import pytest

from ai_transcriber.editing import WordEditError, apply_word_edit
from ai_transcriber.models import AsrInfo, Segment, Transcript, Word


def _transcript() -> Transcript:
    return Transcript(
        video_id="v",
        source_path="s",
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


def test_apply_word_edit_replaces_text_and_marks_edited() -> None:
    # Act
    updated, original = apply_word_edit(_transcript(), 0, 0, "ola")

    # Assert
    assert original == "hola"
    assert updated.segments[0].words[0].w == "ola"
    assert updated.segments[0].words[0].edited is True


def test_apply_word_edit_when_segment_unknown_raises() -> None:
    # Act / Assert
    with pytest.raises(WordEditError):
        apply_word_edit(_transcript(), 99, 0, "x")


def test_apply_word_edit_when_word_out_of_range_raises() -> None:
    # Act / Assert
    with pytest.raises(WordEditError):
        apply_word_edit(_transcript(), 0, 5, "x")
