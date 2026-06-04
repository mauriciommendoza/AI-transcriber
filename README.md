# AI Transcriber

Local, offline, zero-cost studio that turns a Spanish-language video into a
timestamped Spanish transcript, plays the video with the current word highlighted
in sync, supports inline editing, and captures every correction as clean training
data for later fine-tuning.

**Spanish in, Spanish text out.** Runs entirely on a local NVIDIA GPU — no paid
APIs, no API keys, fully offline after the one-time model downloads.

> **Status — in active development.** Implemented so far: the environment preflight
> (`ai-transcriber-doctor`), video ingestion (upload → 16 kHz mono WAV → SQLite
> metadata), and the faster-whisper transcriber (word-timestamped Spanish transcript
> with GPU→CPU fallback), the transcription API, Range-enabled media streaming, transcript
> export (SRT/VTT/TXT), a **web player** with synced word highlighting + click-to-seek,
> the **Ollama auditor**, a full **in-browser editor**, and **correction capture** — every
> accepted edit is logged to `data/corrections.jsonl` as an (audio, corrected-text) pair.
> Next: end-to-end smoke + hand-off docs.

## Architecture

A two-stage pipeline (the stages never sit in VRAM at the same time):

1. **Transcriber (ASR)** — `faster-whisper` produces the Spanish transcript with
   per-word timestamps and per-word confidence.
2. **Auditor (LLM via Ollama)** — reviews only the low-confidence words and
   proposes targeted, span-scoped corrections. It suggests; the human disposes.

A FastAPI backend serves a single hand-built HTML/JS page (the player/editor).

## Requirements

- Python 3.12 (managed by [uv](https://docs.astral.sh/uv/))
- A local NVIDIA GPU with CUDA for GPU transcription (CPU fallback supported)
- [Ollama](https://ollama.com/) for the auditor stage, with a Spanish-capable model
  pulled: `ollama pull qwen2.5:7b-instruct`

ffmpeg is **not** required system-wide — a static binary ships with the
`imageio-ffmpeg` dependency.

The first transcription downloads the chosen Whisper model from Hugging Face
(~3 GB for `large-v3`); after that it runs fully offline.

## Preflight check

Before running on a new machine, verify it meets the requirements:

```bash
uv run ai-transcriber-doctor
```

It checks Python, GPU/VRAM, CUDA, ffmpeg, and Ollama (server + required model),
printing `OK` / `WARN` / `FAIL` per component. A `WARN` means a degraded fallback
exists (e.g. no GPU falls back to CPU transcription); a `FAIL` means the app cannot
run as-is. The command exits non-zero if any check fails, so it can gate startup.

## Running

```bash
# Start the API (create_app is a uvicorn factory)
uv run uvicorn ai_transcriber.api:create_app --factory --host 127.0.0.1 --port 8000
```

Then open **http://127.0.0.1:8000/** in a browser for the player: upload a Spanish video,
watch it transcribe, then play it with the active word highlighted in sync — click any
word to jump there, and press Space to play/pause. Double-click a word to correct it
(saved automatically); low-confidence words are underlined amber, edited words turn green.
After an audit, suggested corrections appear as badges you can accept (✓) or reject (✗).

Or drive the same API directly (this is what the page uses):

```bash
# 1. Upload a Spanish video; returns JSON metadata including the new video_id
curl -F "file=@/path/to/clip.mp4" http://127.0.0.1:8000/api/videos

# 2. Start transcription (background job; returns 202 with status "transcribing")
curl -X POST http://127.0.0.1:8000/api/videos/<video_id>/transcribe

# 3. Poll status until it reads "transcribed" (or "failed")
curl http://127.0.0.1:8000/api/videos/<video_id>

# 4. Fetch the word-timestamped transcript JSON
curl http://127.0.0.1:8000/api/videos/<video_id>/transcript

# 5. Export the transcript (fmt = srt | vtt | txt)
curl "http://127.0.0.1:8000/api/videos/<video_id>/export?fmt=srt"

# 6. (Optional) Audit low-confidence words with the local LLM, then read suggestions
curl -X POST http://127.0.0.1:8000/api/videos/<video_id>/audit
curl http://127.0.0.1:8000/api/videos/<video_id>/suggestions

# 7. Download the correction dataset (one JSONL training pair per accepted edit)
curl http://127.0.0.1:8000/api/dataset.jsonl
```

The auditor runs Ollama with `keep_alive=0` and the ASR model is released from VRAM
first, so the two stages never sit in GPU memory together (the 8 GB budget).

The video itself streams (with HTTP Range support, so browser seeking works) at
`GET /media/<video_id>`.

Uploaded videos, extracted audio, and the SQLite database are written under
`./data/` by default (override with `AIT_DATA_DIR`).

## Configuration

All settings are overridable via `AIT_`-prefixed environment variables (or a
`.env` file in the project root):

| Variable | Default | Purpose |
|---|---|---|
| `AIT_DATA_DIR` | `data` | Root for videos, audio, and the SQLite database |
| `AIT_WHISPER_MODEL` | `large-v3` | faster-whisper model |
| `AIT_WHISPER_COMPUTE_TYPE` | `int8_float16` | ASR precision / VRAM trade-off (GPU) |
| `AIT_WHISPER_DEVICE` | `auto` | ASR device: `auto` (GPU→CPU), `cuda`, or `cpu` |
| `AIT_LANGUAGE` | `es` | Forced transcription language |
| `AIT_OLLAMA_HOST` | `http://127.0.0.1:11434` | Ollama server URL |
| `AIT_OLLAMA_MODEL` | `qwen2.5:7b-instruct` | Auditor model |
| `AIT_RECOMMENDED_VRAM_GB` | `6.0` | Preflight VRAM warning threshold |
| `AIT_EDITOR` | `local` | Name recorded as the editor in correction records |

## Project layout

```
src/ai_transcriber/
  config.py      env-overridable Settings (AIT_ prefix)
  doctor.py      preflight environment check
  models.py      Video / VideoStatus value objects
  audio.py       ffmpeg WAV extraction + duration probing
  storage.py     SQLite VideoRepository
  ingestion.py   IngestionService (upload -> audio -> metadata)
  api.py         FastAPI app factory + endpoints
tests/           unit + integration tests (pytest)
```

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
