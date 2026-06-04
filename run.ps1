# AI Transcriber -- one-command launcher (Windows).
# Easiest: double-click run.bat. Or run:  powershell -ExecutionPolicy Bypass -File run.ps1
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot

Write-Host "==> Preparing dependencies (the first run can take a few minutes)..." -ForegroundColor Cyan
uv sync

Write-Host "`n==> Checking this computer..." -ForegroundColor Cyan
uv run ai-transcriber-doctor

Write-Host "`n==> Starting AI Transcriber on http://127.0.0.1:8000" -ForegroundColor Cyan
Write-Host "    (a browser tab will open; close this window to stop the app)`n" -ForegroundColor DarkGray
Start-Job -ScriptBlock { Start-Sleep -Seconds 4; Start-Process "http://127.0.0.1:8000" } | Out-Null
uv run uvicorn ai_transcriber.api:create_app --factory --host 127.0.0.1 --port 8000 --timeout-graceful-shutdown 5
