# Minimal CPU image. For GPU transcription use a CUDA base image + the NVIDIA Container
# Toolkit (`--gpus all`); Ollama runs as a separate service (set AIT_OLLAMA_HOST).
FROM python:3.12-slim

# uv (package/venv manager) from its official distroless image.
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

# Dependencies first for better layer caching. ffmpeg ships via imageio-ffmpeg, so no apt.
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --frozen --no-dev

ENV AIT_DATA_DIR=/data
VOLUME ["/data"]
EXPOSE 8000

CMD ["uv", "run", "uvicorn", "ai_transcriber.api:create_app", \
     "--factory", "--host", "0.0.0.0", "--port", "8000"]
