"""FastAPI application: video ingestion endpoints."""

import shutil
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile

from ai_transcriber.audio import AudioExtractionError
from ai_transcriber.config import Settings, get_settings
from ai_transcriber.ingestion import IngestionService, new_video_id
from ai_transcriber.models import Video
from ai_transcriber.storage import VideoRepository


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the FastAPI app, wiring storage + ingestion against `settings`.

    Used as the uvicorn factory (``uvicorn ai_transcriber.api:create_app --factory``)
    and in tests, where a temp-directory ``Settings`` keeps each run isolated.
    """
    active_settings = settings or get_settings()
    repository = VideoRepository(active_settings.db_path)
    repository.initialize()
    active_settings.videos_dir.mkdir(parents=True, exist_ok=True)
    active_settings.audio_dir.mkdir(parents=True, exist_ok=True)
    service = IngestionService(active_settings, repository)

    app = FastAPI(title="AI Transcriber")

    @app.post("/api/videos", status_code=201)
    def upload_video(file: UploadFile) -> Video:
        if not file.filename:
            raise HTTPException(status_code=400, detail="uploaded file is missing a filename")
        video_id = new_video_id()
        suffix = Path(file.filename).suffix or ".mp4"
        source_path = active_settings.videos_dir / f"{video_id}{suffix}"
        with source_path.open("wb") as destination:
            shutil.copyfileobj(file.file, destination)
        try:
            return service.ingest(
                video_id=video_id,
                original_filename=file.filename,
                source_path=source_path,
            )
        except AudioExtractionError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/videos/{video_id}")
    def get_video(video_id: str) -> Video:
        video = repository.get(video_id)
        if video is None:
            raise HTTPException(status_code=404, detail="video not found")
        return video

    return app
