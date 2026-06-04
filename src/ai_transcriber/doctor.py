"""Preflight environment check.

Verifies that the host can actually run the transcription pipeline and flags any
component that is missing or below the recommended spec. A check is a FAIL only when
the app genuinely cannot run; it is a WARN when a degraded fallback exists (e.g. no
GPU -> CPU transcription, model not pulled -> auditor stage unavailable).

Run via ``uv run ai-transcriber-doctor`` (or ``python -m ai_transcriber.doctor``).
The process exits non-zero if any check fails, so it can gate app startup.
"""

import enum
import importlib.util
import json
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from ai_transcriber.config import Settings, get_settings

MIN_PYTHON: tuple[int, int] = (3, 12)
REQUIRED_IMPORTS: tuple[str, ...] = (
    "fastapi",
    "uvicorn",
    "pydantic",
    "pydantic_settings",
    "structlog",
)
_GPU_QUERY: tuple[str, ...] = (
    "--query-gpu=name,memory.total,driver_version",
    "--format=csv,noheader,nounits",
)
_ANSI: dict[str, str] = {"OK": "\033[32m", "WARN": "\033[33m", "FAIL": "\033[31m"}
_ANSI_RESET: str = "\033[0m"


class Status(enum.Enum):
    OK = "OK"
    WARN = "WARN"
    FAIL = "FAIL"


@dataclass(frozen=True, slots=True)
class CheckResult:
    name: str
    status: Status
    detail: str


@dataclass(frozen=True, slots=True)
class GpuInfo:
    name: str
    total_vram_mib: float
    driver_version: str


# --- Pure evaluation / parsing (unit-tested) ---------------------------------


def evaluate_python(version: tuple[int, int], minimum: tuple[int, int]) -> CheckResult:
    target = f"{minimum[0]}.{minimum[1]}"
    found = f"{version[0]}.{version[1]}"
    if version >= minimum:
        return CheckResult("Python", Status.OK, f"{found} (>= {target})")
    return CheckResult("Python", Status.FAIL, f"{found} found; need >= {target}")


def parse_gpu_query(csv_line: str) -> GpuInfo | None:
    """Parse one line of ``nvidia-smi --query-gpu=name,memory.total,driver_version``.

    Returns None when the line is empty or malformed (no GPU, or a driver fault).
    """
    parts = [field.strip() for field in csv_line.split(",")]
    if len(parts) < 3 or not parts[0]:
        return None
    try:
        total_mib = float(parts[1].split()[0])  # "8188" or "8188 MiB"
    except (ValueError, IndexError):
        return None
    return GpuInfo(name=parts[0], total_vram_mib=total_mib, driver_version=parts[2])


def parse_cuda_version(smi_text: str) -> str | None:
    """Extract the CUDA version from plain ``nvidia-smi`` header output, if present."""
    marker = "CUDA Version:"
    for line in smi_text.splitlines():
        idx = line.find(marker)
        if idx != -1:
            tail = line[idx + len(marker) :].strip().split()
            return tail[0] if tail else None
    return None


def evaluate_vram(gpu: GpuInfo | None, recommended_gb: float) -> CheckResult:
    if gpu is None:
        return CheckResult(
            "GPU",
            Status.WARN,
            "no NVIDIA GPU detected -- transcription will fall back to CPU (much slower)",
        )
    vram_gb = gpu.total_vram_mib / 1024.0
    detail = f"{gpu.name}, {vram_gb:.1f} GB VRAM, driver {gpu.driver_version}"
    if vram_gb < recommended_gb:
        return CheckResult(
            "GPU",
            Status.WARN,
            f"{detail} -- below the recommended {recommended_gb:.0f} GB; "
            "use a smaller model or int8",
        )
    return CheckResult("GPU", Status.OK, detail)


def model_present(tags: object, model: str) -> bool:
    """Return True if ``model`` is in an Ollama ``/api/tags`` payload.

    Ollama implies a ``:latest`` tag when none is given, so a bare name matches its
    ``:latest`` entry. Matching is exact on the full ``name:tag`` to avoid accepting a
    different tag of the same family.
    """
    if not isinstance(tags, dict):
        return False
    models = tags.get("models")
    if not isinstance(models, list):
        return False
    wanted = model if ":" in model else f"{model}:latest"
    return any(isinstance(entry, dict) and entry.get("name") == wanted for entry in models)


def worst_status(results: Iterable[CheckResult]) -> Status:
    statuses = {result.status for result in results}
    if Status.FAIL in statuses:
        return Status.FAIL
    if Status.WARN in statuses:
        return Status.WARN
    return Status.OK


def summarize(results: Sequence[CheckResult]) -> str:
    counts = {status: 0 for status in Status}
    for result in results:
        counts[result.status] += 1
    return (
        f"{counts[Status.OK]} OK, {counts[Status.WARN]} warning(s), "
        f"{counts[Status.FAIL]} failure(s)"
    )


def format_report(results: Sequence[CheckResult], *, color: bool) -> str:
    lines: list[str] = []
    for result in results:
        token = f"[{result.status.value}]"
        padded = token.ljust(7)
        if color:
            padded = _ANSI[result.status.value] + token + _ANSI_RESET + " " * (7 - len(token))
        lines.append(f"{padded} {result.name.ljust(13)} {result.detail}")
    return "\n".join(lines)


# --- I/O wrappers (thin; not unit-tested) ------------------------------------


def _run_nvidia_smi(args: Sequence[str]) -> str | None:
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        result = subprocess.run(["nvidia-smi", *args], capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout if result.returncode == 0 else None


def _fetch_ollama_tags(host: str, timeout: float = 5.0) -> object | None:
    url = host.rstrip("/") + "/api/tags"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            payload: object = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, ValueError):
        return None
    return payload


# --- Checks (compose I/O + pure logic) ---------------------------------------


def check_python() -> CheckResult:
    return evaluate_python((sys.version_info.major, sys.version_info.minor), MIN_PYTHON)


def check_imports(modules: Iterable[str]) -> CheckResult:
    missing = [name for name in modules if importlib.util.find_spec(name) is None]
    if missing:
        detail = f"missing: {', '.join(missing)} -- run `uv sync`"
        return CheckResult("Python deps", Status.FAIL, detail)
    return CheckResult("Python deps", Status.OK, "core packages importable")


def check_ffmpeg() -> CheckResult:
    if importlib.util.find_spec("imageio_ffmpeg") is not None:
        return CheckResult("ffmpeg", Status.OK, "bundled via imageio-ffmpeg")
    if shutil.which("ffmpeg") is not None:
        return CheckResult("ffmpeg", Status.OK, "system ffmpeg on PATH")
    return CheckResult(
        "ffmpeg",
        Status.FAIL,
        "not found -- `uv sync` installs imageio-ffmpeg, or install system ffmpeg",
    )


def check_gpu(recommended_gb: float) -> CheckResult:
    output = _run_nvidia_smi(_GPU_QUERY)
    first_line = output.splitlines()[0] if output and output.strip() else ""
    return evaluate_vram(parse_gpu_query(first_line), recommended_gb)


def check_cuda() -> CheckResult:
    output = _run_nvidia_smi(())
    if output is None:
        return CheckResult("CUDA", Status.WARN, "nvidia-smi unavailable -- GPU acceleration off")
    version = parse_cuda_version(output)
    if version is None:
        return CheckResult("CUDA", Status.WARN, "driver present but CUDA version not reported")
    return CheckResult("CUDA", Status.OK, f"driver supports up to CUDA {version}")


def _ctranslate2_cuda_count() -> int:
    # Imported lazily: the doctor must still run (and report) when the ASR stack is absent.
    try:
        import ctranslate2

        return int(ctranslate2.get_cuda_device_count())
    except Exception:
        return 0


def check_faster_whisper() -> CheckResult:
    if importlib.util.find_spec("faster_whisper") is None:
        return CheckResult("ASR (faster-whisper)", Status.FAIL, "not installed -- run `uv sync`")
    cuda_count = _ctranslate2_cuda_count()
    if cuda_count > 0:
        return CheckResult(
            "ASR (faster-whisper)", Status.OK, f"installed; {cuda_count} CUDA device(s)"
        )
    return CheckResult(
        "ASR (faster-whisper)",
        Status.WARN,
        "installed; no usable CUDA -- transcription will run on CPU (slow)",
    )


def check_ollama(settings: Settings) -> list[CheckResult]:
    tags = _fetch_ollama_tags(settings.ollama_host)
    if tags is None:
        hint = (
            "installed but not running"
            if shutil.which("ollama")
            else "not found -- install from ollama.com"
        )
        return [CheckResult("Ollama", Status.WARN, f"{hint}; auditor stage unavailable")]
    server = CheckResult("Ollama", Status.OK, f"reachable at {settings.ollama_host}")
    if model_present(tags, settings.ollama_model):
        model = CheckResult("Ollama model", Status.OK, f"{settings.ollama_model} pulled")
    else:
        model = CheckResult(
            "Ollama model",
            Status.WARN,
            f"{settings.ollama_model} not pulled -- run `ollama pull {settings.ollama_model}`",
        )
    return [server, model]


def run_checks(settings: Settings) -> list[CheckResult]:
    results = [
        check_python(),
        check_imports(REQUIRED_IMPORTS),
        check_ffmpeg(),
        check_gpu(settings.recommended_vram_gb),
        check_cuda(),
        check_faster_whisper(),
    ]
    results.extend(check_ollama(settings))
    return results


def main() -> int:
    settings = get_settings()
    results = run_checks(settings)
    color = sys.stdout.isatty()
    print("AI Transcriber -- environment preflight\n")
    print(format_report(results, color=color))
    print(f"\n{summarize(results)}")
    if worst_status(results) is Status.FAIL:
        print("\nOne or more requirements are not met; the app will not run correctly.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
