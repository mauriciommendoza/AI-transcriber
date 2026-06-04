#!/usr/bin/env bash
# AI Transcriber -- one-command launcher (macOS / Linux).  Run:  ./run.sh   (or: bash run.sh)
set -e
cd "$(dirname "$0")"

echo "==> Preparing dependencies (the first run can take a few minutes)..."
uv sync

echo
echo "==> Checking this computer..."
uv run ai-transcriber-doctor || true   # informational: warnings/failures are printed, not fatal

echo
echo "==> Starting AI Transcriber on http://127.0.0.1:8000 (Ctrl+C to stop)..."
(
  sleep 4
  if command -v open >/dev/null 2>&1; then open "http://127.0.0.1:8000"
  elif command -v xdg-open >/dev/null 2>&1; then xdg-open "http://127.0.0.1:8000"
  fi
) &
uv run uvicorn ai_transcriber.api:create_app --factory --host 127.0.0.1 --port 8000 --timeout-graceful-shutdown 5
