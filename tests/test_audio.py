import subprocess
import wave
from pathlib import Path

import imageio_ffmpeg
import pytest

from ai_transcriber.audio import (
    AudioExtractionError,
    cut_wav_clip,
    duration_from_frames,
    extract_wav,
    probe_duration_seconds,
)


def _synthesize_audio_source(dest: Path, *, duration: int = 1) -> None:
    """Create a short AAC clip with a sine tone, to feed real ffmpeg extraction."""
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run(
        [
            ffmpeg,
            "-nostdin",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:duration={duration}",
            str(dest),
            "-y",
        ],
        check=True,
        capture_output=True,
    )


# --- 🟢 Unit: duration_from_frames -------------------------------------------


@pytest.mark.parametrize(
    "frames,framerate,expected",
    [
        (16000, 16000, 1.0),
        (32000, 16000, 2.0),
        (8000, 16000, 0.5),
        (0, 16000, 0.0),
    ],
    ids=["one_second", "two_seconds", "half_second", "empty"],
)
def test_duration_from_frames_returns_seconds(frames: int, framerate: int, expected: float) -> None:
    # Act / Assert
    assert duration_from_frames(frames, framerate) == pytest.approx(expected)


@pytest.mark.parametrize("framerate", [0, -1], ids=["zero", "negative"])
def test_duration_from_frames_when_framerate_not_positive_raises(framerate: int) -> None:
    # Act / Assert
    with pytest.raises(ValueError, match="framerate must be positive"):
        duration_from_frames(1000, framerate)


# --- 🟡 Integration: real ffmpeg extraction ----------------------------------


def test_extract_wav_then_probe_returns_source_duration(tmp_path: Path) -> None:
    # Arrange
    source = tmp_path / "source.m4a"
    _synthesize_audio_source(source, duration=1)
    dest = tmp_path / "out.wav"

    # Act
    extract_wav(source, dest)
    duration = probe_duration_seconds(dest)

    # Assert
    assert dest.exists()
    assert duration == pytest.approx(1.0, abs=0.2)


def test_extract_wav_produces_16khz_mono_pcm(tmp_path: Path) -> None:
    # Arrange
    source = tmp_path / "source.m4a"
    _synthesize_audio_source(source, duration=1)
    dest = tmp_path / "out.wav"

    # Act
    extract_wav(source, dest)

    # Assert — facets of one outcome: the produced WAV's format
    with wave.open(str(dest), "rb") as wav_file:
        assert wav_file.getframerate() == 16000
        assert wav_file.getnchannels() == 1
        assert wav_file.getsampwidth() == 2


def test_extract_wav_when_source_missing_raises(tmp_path: Path) -> None:
    # Act / Assert
    with pytest.raises(AudioExtractionError):
        extract_wav(tmp_path / "does-not-exist.mp4", tmp_path / "out.wav")


def test_cut_wav_clip_extracts_requested_span(tmp_path: Path) -> None:
    # Arrange
    source = tmp_path / "source.m4a"
    _synthesize_audio_source(source, duration=2)
    full = tmp_path / "full.wav"
    extract_wav(source, full)
    clip = tmp_path / "clip.wav"

    # Act
    cut_wav_clip(full, clip, start=0.5, end=1.5)

    # Assert
    assert clip.exists()
    assert probe_duration_seconds(clip) == pytest.approx(1.0, abs=0.2)
