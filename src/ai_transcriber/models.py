"""Domain value objects for videos and their transcripts."""

import datetime as dt
import enum

from pydantic import BaseModel


class VideoStatus(enum.StrEnum):
    UPLOADED = "uploaded"
    TRANSCRIBING = "transcribing"
    TRANSCRIBED = "transcribed"
    AUDITING = "auditing"
    AUDITED = "audited"
    FAILED = "failed"


class Video(BaseModel):
    """Metadata for one ingested video and its extracted 16 kHz mono audio track."""

    id: str
    original_filename: str
    source_path: str
    audio_path: str
    duration_s: float | None
    language: str
    status: VideoStatus
    created_at: dt.datetime


class Word(BaseModel):
    """A single transcribed word with its time span and ASR confidence (0-1)."""

    w: str
    start: float
    end: float
    prob: float
    edited: bool = False


class Segment(BaseModel):
    """A contiguous transcribed span; `words` carries the per-word timing/confidence."""

    id: int
    start: float
    end: float
    text: str
    avg_logprob: float
    words: list[Word]


class AsrInfo(BaseModel):
    """Provenance of a transcript: which engine/model/precision/device produced it."""

    engine: str
    model: str
    compute_type: str
    device: str


class Transcript(BaseModel):
    """A full Spanish transcript with per-word timestamps and confidence."""

    video_id: str
    source_path: str
    duration_s: float
    language: str
    asr: AsrInfo
    created_at: dt.datetime
    segments: list[Segment]


class SuggestionStatus(enum.StrEnum):
    PENDING = "pending"
    ACCEPTED = "accepted"
    REJECTED = "rejected"


class Suggestion(BaseModel):
    """A span-scoped correction the auditor proposes for low-confidence words.

    `word_range` is an inclusive ``[start, end]`` index range into the segment's words.
    """

    segment_id: int
    word_range: tuple[int, int]
    original: str
    suggested: str
    reason: str
    min_word_prob: float
    status: SuggestionStatus = SuggestionStatus.PENDING


class AuditorInfo(BaseModel):
    model: str
    temperature: float


class AuditResult(BaseModel):
    """All auditor suggestions for one video (kept separate from the transcript)."""

    video_id: str
    auditor: AuditorInfo
    suggestions: list[Suggestion]


class CorrectionRecord(BaseModel):
    """One accepted human correction.

    Carries the audio span (and a cut clip) plus original/corrected text so an
    ``(audio, corrected_text)`` fine-tuning pair is reconstructable later.
    """

    edit_id: str
    video_id: str
    audio_start: float
    audio_end: float
    audio_clip: str
    original_text: str
    corrected_text: str
    edit_type: str
    source: str
    origin: str
    word_probs: list[float]
    editor: str
    ts: dt.datetime


class Summary(BaseModel):
    """A detailed summary of a video, grounded strictly in its transcript."""

    video_id: str
    model: str
    created_at: dt.datetime
    text: str
