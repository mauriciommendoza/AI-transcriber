# AI Transcriber

Local, offline, zero-cost studio that turns a Spanish-language video into a
timestamped Spanish transcript, plays the video with the current word highlighted
in sync, supports inline editing, and captures every correction as clean training
data for later fine-tuning.

**Spanish in, Spanish text out.** Runs entirely on a local NVIDIA GPU — no paid
APIs, no API keys, fully offline after the one-time model downloads.

> **Status — feature-complete.** The full pipeline works end to end: ingest → transcribe
> (faster-whisper, word timestamps + confidence) → audit (Ollama, low-confidence spans) →
> in-browser player/editor (synced highlight, inline edits, accept/reject suggestions,
> transcript-grounded summaries) →
> correction capture to `data/corrections.jsonl` as (audio, corrected-text) training pairs.
> Out of scope for now: the LoRA/GGUF training pipeline (this build only *collects* the
> dataset), speaker diarization, auth, and any non-Spanish language.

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

GPU transcription uses CTranslate2, which needs the **CUDA 12 runtime + cuDNN 9** libraries
on the system path. If they are missing, the transcriber automatically falls back to CPU
(slower) — the preflight reports this, and `AIT_WHISPER_DEVICE=cpu` forces it.

## Setup (new machine)

1. Install [uv](https://docs.astral.sh/uv/) and clone this repo.
2. `uv sync` — creates the virtualenv and fetches all dependencies (incl. the bundled ffmpeg).
3. Install [Ollama](https://ollama.com/) and pull the auditor model:
   `ollama pull qwen2.5:7b-instruct`.
4. `uv run ai-transcriber-doctor` — verify the machine (see Preflight check).
5. Start the server and open it in a browser (see Running).

Everything is local and offline after the one-time model downloads.

**One command (non-technical):** double-click **`run.bat`** (Windows) or run **`./run.sh`**
(macOS/Linux) to sync deps, run the preflight, start the server, and open the browser.
A step-by-step guide in Spanish is in **[`GUIA.md`](GUIA.md)**.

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
# Start the API (create_app is a uvicorn factory). Ctrl+C stops it within a few seconds;
# or just close the terminal window.
uv run uvicorn ai_transcriber.api:create_app --factory --host 127.0.0.1 --port 8000 --timeout-graceful-shutdown 5
```

Then open **http://127.0.0.1:8000/** in a browser for the player: upload a Spanish video,
watch it transcribe, then play it with the active word highlighted in sync — click any
word to jump there, and press Space to play/pause. Double-click a word to correct it
(saved automatically); low-confidence words are underlined amber, edited words turn green.
After an audit, suggested corrections appear as badges you can accept (✓) or reject (✗).
The **Summary** button produces a detailed summary grounded only in the transcript.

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

# 8. (Optional) Generate a detailed summary grounded ONLY in the transcript
curl -X POST http://127.0.0.1:8000/api/videos/<video_id>/summarize
curl http://127.0.0.1:8000/api/videos/<video_id>/summary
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
| `AIT_OLLAMA_MODEL` | `qwen2.5:7b-instruct` | Auditor + summary model |
| `AIT_OLLAMA_NUM_CTX` | `8192` | LLM context window (fits longer transcripts for summaries) |
| `AIT_RECOMMENDED_VRAM_GB` | `6.0` | Preflight VRAM warning threshold |
| `AIT_EDITOR` | `local` | Name recorded as the editor in correction records |

## Project layout

```
src/ai_transcriber/
  config.py        env-overridable Settings (AIT_ prefix)
  doctor.py        preflight environment check (ai-transcriber-doctor)
  models.py        Pydantic value objects (Video, Transcript, Suggestion, CorrectionRecord, ...)
  interfaces.py    Transcriber + ChatModel Protocols (the swap seams)
  audio.py         ffmpeg WAV extraction, duration probe, clip cutting
  storage.py       SQLite VideoRepository
  ingestion.py     IngestionService (upload -> audio -> metadata)
  transcription.py transcript shaping (raw ASR -> schema)
  asr.py           FasterWhisperTranscriber (GPU->CPU fallback)
  transcripts.py   TranscriptStore (per-video JSON)
  auditing.py      Auditor (prompt build + suggestion parse/validate)
  ollama_chat.py   OllamaChatModel (local LLM over HTTP)
  suggestions.py   SuggestionStore (per-video JSON)
  editing.py       apply_word_edit
  corrections.py   CorrectionStore + CorrectionService (JSONL dataset + audio clips)
  export.py        SRT / VTT / TXT formatters
  pipeline.py      TranscriptionService + AuditService (orchestration + status)
  api.py           FastAPI app factory + all endpoints
  web/index.html   single-page player/editor (offline, vanilla JS)
tests/             unit + integration tests (pytest)
```

## Docker

```bash
docker build -t ai-transcriber .
docker run --rm -p 8000:8000 -v ai-transcriber-data:/data \
  -e AIT_OLLAMA_HOST=http://host.docker.internal:11434 ai-transcriber
```

The image runs CPU transcription by default; for GPU use a CUDA base image + the NVIDIA
Container Toolkit (`--gpus all`). Ollama runs on the host — point `AIT_OLLAMA_HOST` at it.

## Development

```bash
uv sync
uv run ruff check .
uv run mypy
uv run pytest
```

These same checks run in CI (`.github/workflows/ci.yml`) on every push and pull request.

## Branching

`main` is the protected/stable branch — a local `pre-commit` hook blocks direct
commits to it. All work happens on `develop` and is merged into `main`.
