from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from ai_transcriber.asr import FasterWhisperTranscriber, load_model
from ai_transcriber.config import Settings


@dataclass
class FakeWord:
    word: str
    start: float
    end: float
    probability: float | None


@dataclass
class FakeSegment:
    id: int
    start: float
    end: float
    text: str
    avg_logprob: float
    words: list[FakeWord]


@dataclass
class FakeInfo:
    duration: float


class FakeModel:
    def __init__(self, *, duration: float = 0.0, segments: list[FakeSegment] | None = None) -> None:
        self._duration = duration
        self._segments = segments or []
        self.last_call: dict[str, object] = {}

    def transcribe(
        self, audio: str, *, language: str, word_timestamps: bool, vad_filter: bool
    ) -> tuple[Iterator[FakeSegment], FakeInfo]:
        self.last_call = {
            "audio": audio,
            "language": language,
            "word_timestamps": word_timestamps,
            "vad_filter": vad_filter,
        }
        return iter(self._segments), FakeInfo(self._duration)


# --- 🟢 Unit: load_model GPU->CPU fallback -----------------------------------


def test_load_model_uses_cuda_when_loader_succeeds() -> None:
    # Arrange
    devices_tried: list[str] = []

    def loader(model: str, device: str, compute_type: str) -> FakeModel:
        devices_tried.append(device)
        return FakeModel()

    # Act
    _, device, compute_type = load_model(
        loader, model="large-v3", device="auto", gpu_compute="int8_float16", cpu_compute="int8"
    )

    # Assert
    assert device == "cuda"
    assert compute_type == "int8_float16"
    assert devices_tried == ["cuda"]


def test_load_model_falls_back_to_cpu_when_cuda_raises() -> None:
    # Arrange
    def loader(model: str, device: str, compute_type: str) -> FakeModel:
        if device == "cuda":
            raise RuntimeError("CUDA / cuDNN unavailable")
        return FakeModel()

    # Act
    _, device, compute_type = load_model(
        loader, model="large-v3", device="auto", gpu_compute="int8_float16", cpu_compute="int8"
    )

    # Assert
    assert device == "cpu"
    assert compute_type == "int8"


def test_load_model_when_device_is_cpu_skips_cuda() -> None:
    # Arrange
    devices_tried: list[str] = []

    def loader(model: str, device: str, compute_type: str) -> FakeModel:
        devices_tried.append(device)
        return FakeModel()

    # Act
    _, device, _ = load_model(
        loader, model="large-v3", device="cpu", gpu_compute="int8_float16", cpu_compute="int8"
    )

    # Assert
    assert device == "cpu"
    assert devices_tried == ["cpu"]


# --- 🟢 Unit: FasterWhisperTranscriber.transcribe ----------------------------


def test_transcribe_builds_transcript_and_requests_spanish_word_timestamps() -> None:
    # Arrange
    model = FakeModel(
        duration=2.0,
        segments=[
            FakeSegment(
                id=0,
                start=0.0,
                end=2.0,
                text=" hola mundo ",
                avg_logprob=-0.2,
                words=[FakeWord(" hola", 0.0, 1.0, 0.95), FakeWord(" mundo", 1.0, 2.0, 0.4)],
            )
        ],
    )

    def loader(model_name: str, device: str, compute_type: str) -> FakeModel:
        return model

    transcriber = FasterWhisperTranscriber(Settings(), loader=loader)

    # Act
    transcript = transcriber.transcribe(
        Path("data/audio/vid1.wav"), video_id="vid1", source_path="data/videos/vid1.mp4"
    )

    # Assert
    assert transcript.video_id == "vid1"
    assert transcript.source_path == "data/videos/vid1.mp4"
    assert transcript.duration_s == 2.0
    assert [word.w for word in transcript.segments[0].words] == ["hola", "mundo"]
    assert transcript.asr.device == "cuda"
    assert transcript.asr.compute_type == "int8_float16"
    assert model.last_call["language"] == "es"
    assert model.last_call["word_timestamps"] is True
    assert model.last_call["vad_filter"] is True


def test_unload_forces_model_reload_on_next_transcribe() -> None:
    # Arrange
    devices: list[str] = []

    def loader(model_name: str, device: str, compute_type: str) -> FakeModel:
        devices.append(device)
        return FakeModel()

    transcriber = FasterWhisperTranscriber(Settings(), loader=loader)

    # Act
    transcriber.transcribe(Path("a.wav"), video_id="v", source_path="s")
    transcriber.unload()
    transcriber.transcribe(Path("a.wav"), video_id="v", source_path="s")

    # Assert — the model is loaded again after unload
    assert len(devices) == 2
