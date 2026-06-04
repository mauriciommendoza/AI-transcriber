"""Capture accepted edits as a JSONL fine-tuning dataset (audio span + text)."""

import datetime as dt
import uuid
from pathlib import Path

import structlog

from ai_transcriber.audio import AudioExtractionError, cut_wav_clip
from ai_transcriber.models import CorrectionRecord, Transcript, Video

_logger = structlog.get_logger(__name__)


class CorrectionStore:
    """Append-only JSONL store of correction records."""

    def __init__(self, jsonl_path: Path) -> None:
        self._path = jsonl_path

    @property
    def path(self) -> Path:
        return self._path

    def append(self, record: CorrectionRecord) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("a", encoding="utf-8") as handle:
            handle.write(record.model_dump_json() + "\n")


class CorrectionService:
    """Builds a correction record for an accepted word edit and persists it.

    Captures the whole segment's audio span + text (better fine-tuning context than a
    lone word), and cuts a WAV clip. A clip-cut failure is logged but never blocks the
    edit -- the audio offsets plus the source WAV still reconstruct the pair.
    """

    def __init__(self, store: CorrectionStore, clips_dir: Path, editor: str) -> None:
        self._store = store
        self._clips_dir = clips_dir
        self._editor = editor

    def record_word_edit(
        self,
        *,
        video: Video,
        transcript: Transcript,
        segment_id: int,
        word_index: int,
        original_word: str,
    ) -> CorrectionRecord:
        segment = next((seg for seg in transcript.segments if seg.id == segment_id), None)
        if segment is None:
            raise ValueError(f"segment {segment_id} not found")
        corrected_words = [word.w for word in segment.words]
        original_words = list(corrected_words)
        original_words[word_index] = original_word
        start, end = segment.start, segment.end
        clip_path = self._clips_dir / f"{video.id}_{round(start * 1000)}_{round(end * 1000)}.wav"
        try:
            cut_wav_clip(Path(video.audio_path), clip_path, start=start, end=end)
        except AudioExtractionError:
            _logger.warning("clip_cut_failed", video_id=video.id, clip=str(clip_path))
        record = CorrectionRecord(
            edit_id=uuid.uuid4().hex,
            video_id=video.id,
            audio_start=round(start, 3),
            audio_end=round(end, 3),
            audio_clip=str(clip_path),
            original_text=" ".join(original_words),
            corrected_text=" ".join(corrected_words),
            edit_type="replace",
            source="human",
            origin="asr",
            word_probs=[round(word.prob, 4) for word in segment.words],
            editor=self._editor,
            ts=dt.datetime.now(dt.UTC),
        )
        self._store.append(record)
        return record
