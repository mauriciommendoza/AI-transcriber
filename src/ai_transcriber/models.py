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
