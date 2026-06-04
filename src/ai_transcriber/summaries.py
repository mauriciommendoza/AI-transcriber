"""JSON-file storage for video summaries (one per video)."""

from pathlib import Path

from ai_transcriber.models import Summary


class SummaryStore:
    """Reads and writes a grounded summary as ``{video_id}.json`` under a directory."""

    def __init__(self, summaries_dir: Path) -> None:
        self._dir = summaries_dir

    def path_for(self, video_id: str) -> Path:
        return self._dir / f"{video_id}.json"

    def save(self, summary: Summary) -> Path:
        self._dir.mkdir(parents=True, exist_ok=True)
        path = self.path_for(summary.video_id)
        path.write_text(summary.model_dump_json(indent=2), encoding="utf-8")
        return path

    def load(self, video_id: str) -> Summary | None:
        path = self.path_for(video_id)
        if not path.exists():
            return None
        return Summary.model_validate_json(path.read_text(encoding="utf-8"))
