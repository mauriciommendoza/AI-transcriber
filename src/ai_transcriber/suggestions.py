"""JSON-file storage for auditor suggestions (one file per video)."""

from pathlib import Path

from ai_transcriber.models import AuditResult


class SuggestionStore:
    """Reads and writes auditor results as ``{video_id}.json`` under a directory."""

    def __init__(self, suggestions_dir: Path) -> None:
        self._dir = suggestions_dir

    def path_for(self, video_id: str) -> Path:
        return self._dir / f"{video_id}.json"

    def save(self, result: AuditResult) -> Path:
        self._dir.mkdir(parents=True, exist_ok=True)
        path = self.path_for(result.video_id)
        path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
        return path

    def load(self, video_id: str) -> AuditResult | None:
        path = self.path_for(video_id)
        if not path.exists():
            return None
        return AuditResult.model_validate_json(path.read_text(encoding="utf-8"))
