import datetime as dt
from dataclasses import dataclass

from ai_transcriber.models import AsrInfo, Transcript
from ai_transcriber.transcription import build_transcript


@dataclass
class FakeWord:
    word: str
    start: float
    end: float
    probability: float | None


@dataclass
class FakeSegment:
    id: int
    start: float
    end: float
    text: str
    avg_logprob: float
    words: list[FakeWord]


_ASR = AsrInfo(engine="faster-whisper", model="large-v3", compute_type="int8_float16", device="cpu")
_CREATED = dt.datetime(2026, 6, 3, 12, 0, tzinfo=dt.UTC)


def _build(segments: list[FakeSegment]) -> Transcript:
    return build_transcript(
        video_id="vid1",
        source_path="data/videos/vid1.mp4",
        duration_s=12.34567,
        language="es",
        asr=_ASR,
        segments=segments,
        created_at=_CREATED,
    )


def test_build_transcript_strips_text_and_word_whitespace() -> None:
    # Arrange — faster-whisper emits leading spaces on words and pads segment text
    segment = FakeSegment(
        id=0,
        start=0.0,
        end=1.5,
        text="  Hola mundo  ",
        avg_logprob=-0.2,
        words=[FakeWord(" Hola", 0.0, 0.4, 0.98), FakeWord(" mundo", 0.4, 1.5, 0.71)],
    )

    # Act
    transcript = _build([segment])

    # Assert
    assert [word.w for word in transcript.segments[0].words] == ["Hola", "mundo"]
    assert transcript.segments[0].text == "Hola mundo"


def test_build_transcript_defaults_missing_probability_to_zero() -> None:
    # Arrange
    segment = FakeSegment(
        id=0,
        start=0.0,
        end=1.0,
        text="x",
        avg_logprob=-0.1,
        words=[FakeWord("x", 0.0, 1.0, None)],
    )

    # Act
    transcript = _build([segment])

    # Assert
    assert transcript.segments[0].words[0].prob == 0.0


def test_build_transcript_rounds_times_and_probabilities() -> None:
    # Arrange
    segment = FakeSegment(
        id=0,
        start=0.0,
        end=2.0,
        text="x",
        avg_logprob=-0.123456,
        words=[FakeWord("x", 0.111111, 0.999999, 0.987654)],
    )

    # Act
    transcript = _build([segment])

    # Assert
    word = transcript.segments[0].words[0]
    assert word.start == 0.111
    assert word.end == 1.0
    assert word.prob == 0.9877
    assert transcript.segments[0].avg_logprob == -0.1235
    assert transcript.duration_s == 12.346


def test_build_transcript_handles_segment_without_words() -> None:
    # Arrange
    segment = FakeSegment(id=3, start=0.0, end=2.0, text="silencio", avg_logprob=-0.5, words=[])

    # Act
    transcript = _build([segment])

    # Assert
    assert transcript.segments[0].words == []


def test_build_transcript_preserves_top_level_and_segment_metadata() -> None:
    # Arrange
    segment = FakeSegment(id=7, start=1.0, end=2.0, text="hola", avg_logprob=-0.3, words=[])

    # Act
    transcript = _build([segment])

    # Assert
    assert transcript.video_id == "vid1"
    assert transcript.language == "es"
    assert transcript.asr.model == "large-v3"
    assert transcript.segments[0].id == 7
