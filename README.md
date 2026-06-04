# AI Transcriber

Local, offline, zero-cost studio that turns a Spanish-language video into a
timestamped Spanish transcript, plays the video with the current word highlighted
in sync, supports inline editing, and captures every correction as clean training
data for later fine-tuning.

**Spanish in, Spanish text out.** Runs entirely on a local NVIDIA GPU — no paid
APIs, no API keys, fully offline after the one-time model downloads.

## Architecture

A two-stage pipeline (the stages never sit in VRAM at the same time):

1. **Transcriber (ASR)** — `faster-whisper` produces the Spanish transcript with
   per-word timestamps and per-word confidence.
2. **Auditor (LLM via Ollama)** — reviews only the low-confidence words and
   proposes targeted, span-scoped corrections. It suggests; the human disposes.

## Requirements

- Python 3.12 (managed by [uv](https://docs.astral.sh/uv/))
- A local NVIDIA GPU with CUDA for GPU transcription (CPU fallback supported)
- [Ollama](https://ollama.com/) for the auditor stage

## Preflight check

Before running on a new machine, verify it meets the requirements:

```bash
uv run ai-transcriber-doctor
```

It checks Python, GPU/VRAM, CUDA, ffmpeg, and Ollama (server + required model),
printing `OK` / `WARN` / `FAIL` per component. A `WARN` means a degraded fallback
exists (e.g. no GPU falls back to CPU transcription); a `FAIL` means the app cannot
run as-is. The command exits non-zero if any check fails, so it can gate startup.
Defaults are overridable via `AIT_`-prefixed environment variables (e.g.
`AIT_OLLAMA_MODEL`, `AIT_WHISPER_COMPUTE_TYPE`).

## Development

```bash
uv sync
uv run ruff check .
uv run mypy
uv run pytest
```

## Branching

`main` is the protected/stable branch — a local `pre-commit` hook blocks direct
commits to it. All work happens on `develop` and is merged into `main`.
