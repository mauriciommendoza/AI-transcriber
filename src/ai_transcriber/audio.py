"""Audio extraction from video using the ffmpeg binary bundled by imageio-ffmpeg."""

import subprocess
import wave
from pathlib import Path

import imageio_ffmpeg

DEFAULT_SAMPLE_RATE: int = 16000


class AudioExtractionError(RuntimeError):
    """Raised when ffmpeg fails to produce the expected WAV output."""


def ffmpeg_executable() -> str:
    """Return the path to the bundled ffmpeg binary (no system install required)."""
    exe: str = imageio_ffmpeg.get_ffmpeg_exe()
    return exe


def extract_wav(source: Path, dest: Path, *, sample_rate: int = DEFAULT_SAMPLE_RATE) -> None:
    """Extract a mono 16-bit PCM WAV at `sample_rate` Hz from `source`.

    Whisper expects 16 kHz mono; producing it once at ingestion keeps the ASR stage
    simple and lets the stdlib ``wave`` module read the result back for duration.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    command = [
        ffmpeg_executable(),
        "-nostdin",
        "-i",
        str(source),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-acodec",
        "pcm_s16le",
        "-f",
        "wav",
        str(dest),
        "-y",
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True)
    except OSError as exc:
        raise AudioExtractionError(f"could not launch ffmpeg: {exc}") from exc
    if result.returncode != 0:
        tail = " / ".join(result.stderr.strip().splitlines()[-3:])
        raise AudioExtractionError(f"ffmpeg exited with {result.returncode}: {tail}")


def probe_duration_seconds(wav_path: Path) -> float:
    """Return the duration of a PCM WAV file in seconds, from its frame count."""
    with wave.open(str(wav_path), "rb") as wav_file:
        frames = wav_file.getnframes()
        framerate = wav_file.getframerate()
    return duration_from_frames(frames, framerate)


def duration_from_frames(frames: int, framerate: int) -> float:
    """Compute audio duration in seconds from a frame count and sample rate."""
    if framerate <= 0:
        raise ValueError(f"framerate must be positive, got {framerate}")
    return frames / framerate


def cut_wav_clip(source: Path, dest: Path, *, start: float, end: float) -> None:
    """Write the ``[start, end]`` span of `source` to `dest` as 16 kHz mono PCM WAV."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    duration = max(end - start, 0.0)
    command = [
        ffmpeg_executable(),
        "-nostdin",
        "-ss",
        f"{start:.3f}",
        "-i",
        str(source),
        "-t",
        f"{duration:.3f}",
        "-ac",
        "1",
        "-ar",
        str(DEFAULT_SAMPLE_RATE),
        "-acodec",
        "pcm_s16le",
        "-f",
        "wav",
        str(dest),
        "-y",
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True)
    except OSError as exc:
        raise AudioExtractionError(f"could not launch ffmpeg: {exc}") from exc
    if result.returncode != 0:
        tail = " / ".join(result.stderr.strip().splitlines()[-3:])
        raise AudioExtractionError(f"ffmpeg clip failed with {result.returncode}: {tail}")
