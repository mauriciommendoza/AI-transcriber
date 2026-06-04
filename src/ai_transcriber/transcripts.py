"""JSON-file storage for transcripts (one file per video)."""

from pathlib import Path

from ai_transcriber.models import Transcript


class TranscriptStore:
    """Reads and writes transcripts as ``{video_id}.json`` under a directory."""

    def __init__(self, transcripts_dir: Path) -> None:
        self._dir = transcripts_dir

    def path_for(self, video_id: str) -> Path:
        return self._dir / f"{video_id}.json"

    def save(self, transcript: Transcript) -> Path:
        self._dir.mkdir(parents=True, exist_ok=True)
        path = self.path_for(transcript.video_id)
        path.write_text(transcript.model_dump_json(indent=2), encoding="utf-8")
        return path

    def load(self, video_id: str) -> Transcript | None:
        path = self.path_for(video_id)
        if not path.exists():
            return None
        return Transcript.model_validate_json(path.read_text(encoding="utf-8"))
