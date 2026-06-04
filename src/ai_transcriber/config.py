"""Application settings, overridable via ``AIT_``-prefixed environment variables.

Centralizing configuration here lets one build adapt to different machines without
code edits -- e.g. ``AIT_WHISPER_COMPUTE_TYPE=int8`` on a smaller GPU, or
``AIT_OLLAMA_MODEL=qwen2.5:3b`` when the post-ASR VRAM budget is tight.
"""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration; every field is overridable via an ``AIT_`` env var."""

    model_config = SettingsConfigDict(env_prefix="AIT_", env_file=".env", extra="ignore")

    # Storage
    data_dir: Path = Path("data")

    # ASR (Stage 1 -- faster-whisper)
    whisper_model: str = "large-v3"
    whisper_compute_type: str = "int8_float16"
    whisper_device: str = "auto"
    language: str = "es"

    # Auditor (Stage 2 -- Ollama)
    ollama_host: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen2.5:7b-instruct"
    ollama_temperature: float = 0.1
    ollama_num_ctx: int = 8192
    audit_confidence_threshold: float = 0.5

    # Correction dataset
    editor: str = "local"

    # Web server
    host: str = "127.0.0.1"
    port: int = 8000

    # Preflight: recommended VRAM for the GPU transcription path (GB).
    # large-v3 at int8_float16 needs roughly 2 GB; 6 GB leaves headroom for activations.
    recommended_vram_gb: float = 6.0

    @property
    def videos_dir(self) -> Path:
        return self.data_dir / "videos"

    @property
    def audio_dir(self) -> Path:
        return self.data_dir / "audio"

    @property
    def transcripts_dir(self) -> Path:
        return self.data_dir / "transcripts"

    @property
    def suggestions_dir(self) -> Path:
        return self.data_dir / "suggestions"

    @property
    def summaries_dir(self) -> Path:
        return self.data_dir / "summaries"

    @property
    def clips_dir(self) -> Path:
        return self.data_dir / "clips"

    @property
    def corrections_path(self) -> Path:
        return self.data_dir / "corrections.jsonl"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "ai_transcriber.sqlite"


@lru_cache
def get_settings() -> Settings:
    """Return a process-cached Settings instance (environment is read once)."""
    return Settings()
