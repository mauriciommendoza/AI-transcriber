"""Transcript shaping: convert raw ASR segments into the project's schema.

The shaping is a pure function so the JSON structure and confidence handling can be
tested without running a model. Inputs are read-only Protocols that faster-whisper's
``Segment``/``Word`` objects satisfy structurally (and that test fakes can mimic).
"""

import datetime as dt
from collections.abc import Iterable, Sequence
from typing import Protocol

from ai_transcriber.models import AsrInfo, Segment, Transcript, Word

_TIME_PRECISION = 3
_PROB_PRECISION = 4


class WhisperWord(Protocol):
    @property
    def word(self) -> str: ...
    @property
    def start(self) -> float: ...
    @property
    def end(self) -> float: ...
    @property
    def probability(self) -> float | None: ...


class WhisperSegment(Protocol):
    @property
    def id(self) -> int: ...
    @property
    def start(self) -> float: ...
    @property
    def end(self) -> float: ...
    @property
    def text(self) -> str: ...
    @property
    def avg_logprob(self) -> float: ...
    @property
    def words(self) -> Sequence[WhisperWord] | None: ...


def build_transcript(
    *,
    video_id: str,
    source_path: str,
    duration_s: float,
    language: str,
    asr: AsrInfo,
    segments: Iterable[WhisperSegment],
    created_at: dt.datetime,
) -> Transcript:
    """Shape raw ASR segments/words into a `Transcript`.

    Strips surrounding whitespace from word/segment text, rounds times and
    probabilities for stable JSON, and defaults a missing word probability to 0.0 so
    it surfaces as low-confidence to the auditor rather than silently passing.
    """
    shaped = [_shape_segment(segment) for segment in segments]
    return Transcript(
        video_id=video_id,
        source_path=source_path,
        duration_s=round(duration_s, _TIME_PRECISION),
        language=language,
        asr=asr,
        created_at=created_at,
        segments=shaped,
    )


def _shape_segment(segment: WhisperSegment) -> Segment:
    words = [_shape_word(word) for word in (segment.words or [])]
    return Segment(
        id=segment.id,
        start=round(segment.start, _TIME_PRECISION),
        end=round(segment.end, _TIME_PRECISION),
        text=segment.text.strip(),
        avg_logprob=round(segment.avg_logprob, _PROB_PRECISION),
        words=words,
    )


def _shape_word(word: WhisperWord) -> Word:
    probability = word.probability if word.probability is not None else 0.0
    return Word(
        w=word.word.strip(),
        start=round(word.start, _TIME_PRECISION),
        end=round(word.end, _TIME_PRECISION),
        prob=round(probability, _PROB_PRECISION),
    )
