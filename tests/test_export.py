import datetime as dt

import pytest

from ai_transcriber.export import UnsupportedFormatError, render, to_srt, to_txt, to_vtt
from ai_transcriber.models import AsrInfo, Segment, Transcript, Word


def _transcript() -> Transcript:
    return Transcript(
        video_id="v",
        source_path="s",
        duration_s=5.0,
        language="es",
        asr=AsrInfo(engine="e", model="m", compute_type="c", device="cpu"),
        created_at=dt.datetime(2026, 6, 3, tzinfo=dt.UTC),
        segments=[
            Segment(id=0, start=0.0, end=3661.5, text="Hola mundo", avg_logprob=-0.1, words=[]),
            Segment(id=1, start=3661.5, end=3662.0, text="Adios", avg_logprob=-0.2, words=[]),
        ],
    )


def test_to_srt_numbers_cues_and_uses_comma_timestamps() -> None:
    # Act
    srt = to_srt(_transcript())

    # Assert
    assert "1\n00:00:00,000 --> 01:01:01,500\nHola mundo" in srt
    assert "\n2\n" in srt


def test_to_vtt_has_header_and_dot_timestamps() -> None:
    # Act
    vtt = to_vtt(_transcript())

    # Assert
    assert vtt.startswith("WEBVTT")
    assert "00:00:00.000 --> 01:01:01.500" in vtt


def test_to_txt_is_one_segment_per_line() -> None:
    # Act / Assert
    assert to_txt(_transcript()) == "Hola mundo\nAdios\n"


def test_render_dispatches_to_the_named_formatter() -> None:
    # Arrange
    transcript = _transcript()

    # Act / Assert
    assert render(transcript, "vtt") == to_vtt(transcript)


def test_render_when_format_unsupported_raises() -> None:
    # Act / Assert
    with pytest.raises(UnsupportedFormatError):
        render(_transcript(), "json")


def test_exports_reflect_word_edits_over_stale_segment_text() -> None:
    # Arrange — words were edited ("hola" -> "ola") but segment.text is the stale original
    transcript = Transcript(
        video_id="v",
        source_path="s",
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
                avg_logprob=-0.1,
                words=[
                    Word(w="ola", start=0.0, end=0.5, prob=0.3, edited=True),
                    Word(w="mundo", start=0.5, end=1.0, prob=0.9),
                ],
            )
        ],
    )

    # Act / Assert — exports use the edited words, not "hola mundo"
    assert to_txt(transcript) == "ola mundo\n"
    assert "ola mundo" in to_srt(transcript)
    assert "ola mundo" in to_vtt(transcript)
