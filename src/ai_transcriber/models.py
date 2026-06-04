"""Domain value objects for ingested videos."""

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
