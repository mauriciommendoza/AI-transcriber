"""FastAPI application: ingestion, transcription, audit, and media endpoints."""

import shutil
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse, Response
from pydantic import BaseModel

from ai_transcriber.asr import FasterWhisperTranscriber
from ai_transcriber.audio import AudioExtractionError
from ai_transcriber.auditing import Auditor
from ai_transcriber.config import Settings, get_settings
from ai_transcriber.corrections import CorrectionService, CorrectionStore
from ai_transcriber.editing import WordEditError, apply_word_edit
from ai_transcriber.export import (
    SUPPORTED_FORMATS,
    UnsupportedFormatError,
    media_type_for,
    render,
)
from ai_transcriber.ingestion import IngestionService, new_video_id
from ai_transcriber.interfaces import ChatModel, Transcriber
from ai_transcriber.models import AuditResult, Summary, Transcript, Video, VideoStatus
from ai_transcriber.ollama_chat import OllamaChatModel, OllamaError
from ai_transcriber.pipeline import AuditService, SummaryService, TranscriptionService
from ai_transcriber.storage import VideoRepository
from ai_transcriber.suggestions import SuggestionStore
from ai_transcriber.summaries import SummaryStore
from ai_transcriber.summarization import Summarizer
from ai_transcriber.transcripts import TranscriptStore

_WEB_DIR = Path(__file__).parent / "web"


class WordEditRequest(BaseModel):
    text: str


def create_app(
    settings: Settings | None = None,
    *,
    transcriber: Transcriber | None = None,
    chat_model: ChatModel | None = None,
) -> FastAPI:
    """Build the FastAPI app, wiring the pipeline against `settings`.

    Used as the uvicorn factory (``uvicorn ai_transcriber.api:create_app --factory``)
    and in tests, where a temp-directory ``Settings`` plus injected fake ``Transcriber``
    / ``ChatModel`` keep each run isolated and fast.
    """
    active_settings = settings or get_settings()
    repository = VideoRepository(active_settings.db_path)
    repository.initialize()
    for directory in (
        active_settings.videos_dir,
        active_settings.audio_dir,
        active_settings.transcripts_dir,
        active_settings.suggestions_dir,
        active_settings.summaries_dir,
        active_settings.clips_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)

    ingestion = IngestionService(active_settings, repository)
    transcript_store = TranscriptStore(active_settings.transcripts_dir)
    suggestion_store = SuggestionStore(active_settings.suggestions_dir)
    engine = transcriber if transcriber is not None else FasterWhisperTranscriber(active_settings)
    transcription = TranscriptionService(engine, transcript_store, repository)

    audit_chat = (
        chat_model
        if chat_model is not None
        else OllamaChatModel(
            active_settings.ollama_host,
            active_settings.ollama_model,
            temperature=active_settings.ollama_temperature,
            num_ctx=active_settings.ollama_num_ctx,
            response_format="json",
        )
    )
    summary_chat = (
        chat_model
        if chat_model is not None
        else OllamaChatModel(
            active_settings.ollama_host,
            active_settings.ollama_model,
            temperature=active_settings.ollama_temperature,
            num_ctx=active_settings.ollama_num_ctx,
            response_format=None,
        )
    )
    auditor = Auditor(
        audit_chat,
        model_name=active_settings.ollama_model,
        temperature=active_settings.ollama_temperature,
        threshold=active_settings.audit_confidence_threshold,
    )
    audit = AuditService(auditor, transcript_store, suggestion_store, repository)
    correction_store = CorrectionStore(active_settings.corrections_path)
    corrections = CorrectionService(
        correction_store, active_settings.clips_dir, active_settings.editor
    )
    summary_store = SummaryStore(active_settings.summaries_dir)
    summarizer = Summarizer(summary_chat, model_name=active_settings.ollama_model)
    summaries = SummaryService(summarizer, transcript_store, summary_store, repository)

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
            return ingestion.ingest(
                video_id=video_id,
                original_filename=file.filename,
                source_path=source_path,
            )
        except AudioExtractionError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/videos")
    def list_videos() -> list[Video]:
        return repository.list_all()

    @app.get("/api/videos/{video_id}")
    def get_video(video_id: str) -> Video:
        video = repository.get(video_id)
        if video is None:
            raise HTTPException(status_code=404, detail="video not found")
        return video

    @app.delete("/api/videos/{video_id}", status_code=204)
    def delete_video(video_id: str) -> Response:
        video = repository.get(video_id)
        if video is None:
            raise HTTPException(status_code=404, detail="video not found")
        for path in (
            Path(video.source_path),
            Path(video.audio_path),
            transcript_store.path_for(video_id),
            suggestion_store.path_for(video_id),
        ):
            path.unlink(missing_ok=True)
        for clip in active_settings.clips_dir.glob(f"{video_id}_*.wav"):
            clip.unlink(missing_ok=True)
        repository.delete(video_id)
        return Response(status_code=204)

    @app.post("/api/videos/{video_id}/transcribe", status_code=202)
    def transcribe_video(video_id: str, background: BackgroundTasks) -> Video:
        video = repository.get(video_id)
        if video is None:
            raise HTTPException(status_code=404, detail="video not found")
        repository.set_status(video_id, VideoStatus.TRANSCRIBING)
        background.add_task(transcription.transcribe, video_id)
        return video.model_copy(update={"status": VideoStatus.TRANSCRIBING})

    @app.get("/api/videos/{video_id}/transcript")
    def get_transcript(video_id: str) -> Transcript:
        transcript = transcript_store.load(video_id)
        if transcript is None:
            raise HTTPException(status_code=404, detail="transcript not found")
        return transcript

    @app.patch("/api/videos/{video_id}/segments/{segment_id}/words/{word_index}")
    def edit_word(
        video_id: str, segment_id: int, word_index: int, edit: WordEditRequest
    ) -> Transcript:
        video = repository.get(video_id)
        if video is None:
            raise HTTPException(status_code=404, detail="video not found")
        transcript = transcript_store.load(video_id)
        if transcript is None:
            raise HTTPException(status_code=404, detail="transcript not found")
        try:
            updated, original = apply_word_edit(transcript, segment_id, word_index, edit.text)
        except WordEditError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        transcript_store.save(updated)
        corrections.record_word_edit(
            video=video,
            transcript=updated,
            segment_id=segment_id,
            word_index=word_index,
            original_word=original,
        )
        return updated

    @app.post("/api/videos/{video_id}/audit", status_code=202)
    def audit_video(video_id: str, background: BackgroundTasks) -> Video:
        video = repository.get(video_id)
        if video is None:
            raise HTTPException(status_code=404, detail="video not found")
        if transcript_store.load(video_id) is None:
            raise HTTPException(status_code=409, detail="video has no transcript yet")
        # Free the ASR model's VRAM before the LLM runs (sequential 8 GB budget).
        engine.unload()
        repository.set_status(video_id, VideoStatus.AUDITING)
        background.add_task(audit.audit, video_id)
        return video.model_copy(update={"status": VideoStatus.AUDITING})

    @app.get("/api/videos/{video_id}/suggestions")
    def get_suggestions(video_id: str) -> AuditResult:
        result = suggestion_store.load(video_id)
        if result is None:
            raise HTTPException(status_code=404, detail="no suggestions found")
        return result

    @app.post("/api/videos/{video_id}/summarize")
    def summarize_video(video_id: str) -> Summary:
        video = repository.get(video_id)
        if video is None:
            raise HTTPException(status_code=404, detail="video not found")
        if transcript_store.load(video_id) is None:
            raise HTTPException(status_code=409, detail="video has no transcript yet")
        engine.unload()  # free the ASR model's VRAM before the LLM runs
        try:
            return summaries.summarize(video_id)
        except OllamaError as exc:
            raise HTTPException(status_code=502, detail=f"summary failed: {exc}") from exc

    @app.get("/api/videos/{video_id}/summary")
    def get_summary(video_id: str) -> Summary:
        summary = summary_store.load(video_id)
        if summary is None:
            raise HTTPException(status_code=404, detail="no summary found")
        return summary

    @app.get("/api/videos/{video_id}/export")
    def export_transcript(video_id: str, fmt: str = "srt") -> PlainTextResponse:
        transcript = transcript_store.load(video_id)
        if transcript is None:
            raise HTTPException(status_code=404, detail="transcript not found")
        try:
            body = render(transcript, fmt)
        except UnsupportedFormatError as exc:
            supported = ", ".join(SUPPORTED_FORMATS)
            raise HTTPException(
                status_code=400, detail=f"unsupported format '{fmt}'; use one of {supported}"
            ) from exc
        return PlainTextResponse(body, media_type=media_type_for(fmt))

    @app.get("/media/{video_id}")
    def stream_media(video_id: str) -> FileResponse:
        video = repository.get(video_id)
        if video is None:
            raise HTTPException(status_code=404, detail="video not found")
        source = Path(video.source_path)
        if not source.exists():
            raise HTTPException(status_code=404, detail="media file is missing")
        return FileResponse(source)

    @app.get("/api/dataset.jsonl")
    def download_dataset() -> Response:
        path = correction_store.path
        if not path.exists():
            return PlainTextResponse("", media_type="application/x-ndjson")
        return FileResponse(path, media_type="application/x-ndjson", filename="dataset.jsonl")

    @app.get("/", response_class=FileResponse)
    def index() -> FileResponse:
        return FileResponse(_WEB_DIR / "index.html", media_type="text/html")

    return app
