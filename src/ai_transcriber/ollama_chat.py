"""Ollama implementation of the ChatModel interface (local LLM over HTTP)."""

import json
import urllib.error
import urllib.request


class OllamaError(RuntimeError):
    """Raised when the Ollama server cannot complete a request."""


class OllamaChatModel:
    """Completes prompts via a local Ollama server, constrained to JSON output.

    Runs with ``keep_alive=0`` so Ollama unloads the model from VRAM after each call,
    keeping the auditor LLM and the ASR model from sitting in GPU memory together.
    """

    def __init__(
        self, host: str, model: str, *, temperature: float, timeout: float = 120.0
    ) -> None:
        self._host = host.rstrip("/")
        self._model = model
        self._temperature = temperature
        self._timeout = timeout

    def complete(self, prompt: str) -> str:
        body = json.dumps(
            {
                "model": self._model,
                "prompt": prompt,
                "stream": False,
                "format": "json",
                "keep_alive": 0,
                "options": {"temperature": self._temperature},
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            f"{self._host}/api/generate",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self._timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise OllamaError(f"Ollama request failed: {exc}") from exc
        if not isinstance(payload, dict):
            raise OllamaError("unexpected Ollama response shape")
        return str(payload.get("response", ""))
