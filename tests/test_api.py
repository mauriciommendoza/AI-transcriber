import datetime as dt
import json
import re
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import ai_transcriber.ingestion as ingestion
from ai_transcriber.api import create_app
from ai_transcriber.audio import AudioExtractionError
from ai_transcriber.config import Settings
from ai_transcriber.ingestion import new_video_id
from ai_transcriber.models import AsrInfo, Segment, Transcript, Word

_SUGGESTION_JSON = json.dumps(
    {"suggestions": [{"word_range": [0, 0], "original": "hola", "suggested": "ola", "reason": "r"}]}
)


class _FakeTranscriber:
    """A fast, deterministic Transcriber (one low-confidence word) for endpoint tests."""

    def transcribe(self, audio_path: Path, *, video_id: str, source_path: str) -> Transcript:
        return Transcript(
            video_id=video_id,
            source_path=source_path,
            duration_s=1.0,
            language="es",
            asr=AsrInfo(engine="fake", model="fake", compute_type="int8", device="cpu"),
            created_at=dt.datetime(2026, 6, 3, tzinfo=dt.UTC),
            segments=[
                Segment(
                    id=0,
                    start=0.0,
                    end=1.0,
                    text="hola mundo",
                    avg_logprob=-0.2,
                    words=[
                        Word(w="hola", start=0.0, end=0.5, prob=0.3),
                        Word(w="mundo", start=0.5, end=1.0, prob=0.95),
                    ],
                )
            ],
        )

    def unload(self) -> None:
        pass


class _FakeChat:
    def complete(self, prompt: str) -> str:
        return _SUGGESTION_JSON


# --- 🟢 Unit: new_video_id ---------------------------------------------------


def test_new_video_id_returns_32_lowercase_hex() -> None:
    # Act / Assert
    assert re.fullmatch(r"[0-9a-f]{32}", new_video_id()) is not None


def test_new_video_id_returns_unique_values() -> None:
    # Act / Assert
    assert new_video_id() != new_video_id()


# --- 🟡 Integration: API endpoints (real app + SQLite, ffmpeg + ASR + LLM faked) ---


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    # No real audio in endpoint tests, so skip the ffmpeg clip cut on each edit.
    monkeypatch.setattr("ai_transcriber.corrections.cut_wav_clip", lambda *args, **kwargs: None)
    settings = Settings(data_dir=tmp_path / "data")
    app = create_app(settings, transcriber=_FakeTranscriber(), chat_model=_FakeChat())
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def stub_extraction(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace the external ffmpeg calls so endpoint tests stay fast and hermetic."""
    monkeypatch.setattr(ingestion, "extract_wav", lambda *args, **kwargs: None)
    monkeypatch.setattr(ingestion, "probe_duration_seconds", lambda *args, **kwargs: 1.5)


def _upload(client: TestClient) -> str:
    created = client.post("/api/videos", files={"file": ("clip.mp4", b"fake", "video/mp4")})
    return str(created.json()["id"])


def test_upload_video_when_valid_returns_201_with_metadata(
    client: TestClient, stub_extraction: None
) -> None:
    # Act
    response = client.post("/api/videos", files={"file": ("clip.mp4", b"fake-bytes", "video/mp4")})

    # Assert
    assert response.status_code == 201
    body = response.json()
    assert body["duration_s"] == 1.5
    assert body["status"] == "uploaded"
    assert body["language"] == "es"


def test_uploaded_video_is_retrievable_via_get(client: TestClient, stub_extraction: None) -> None:
    # Arrange
    video_id = _upload(client)

    # Act
    fetched = client.get(f"/api/videos/{video_id}")

    # Assert
    assert fetched.status_code == 200
    assert fetched.json()["id"] == video_id


def test_upload_video_when_extraction_fails_returns_422(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    def _raise(*args: object, **kwargs: object) -> None:
        raise AudioExtractionError("no audio stream found")

    monkeypatch.setattr(ingestion, "extract_wav", _raise)

    # Act
    response = client.post("/api/videos", files={"file": ("clip.mp4", b"x", "video/mp4")})

    # Assert
    assert response.status_code == 422


def test_get_video_when_id_unknown_returns_404(client: TestClient) -> None:
    # Act / Assert
    assert client.get("/api/videos/unknown-id").status_code == 404


def test_transcribe_runs_and_makes_transcript_available(
    client: TestClient, stub_extraction: None
) -> None:
    # Arrange
    video_id = _upload(client)

    # Act — POST returns 202; TestClient runs the background task before returning
    accepted = client.post(f"/api/videos/{video_id}/transcribe")

    # Assert
    assert accepted.status_code == 202
    assert accepted.json()["status"] == "transcribing"
    assert client.get(f"/api/videos/{video_id}").json()["status"] == "transcribed"
    transcript = client.get(f"/api/videos/{video_id}/transcript")
    assert transcript.status_code == 200
    assert transcript.json()["video_id"] == video_id


def test_transcribe_when_video_unknown_returns_404(client: TestClient) -> None:
    # Act / Assert
    assert client.post("/api/videos/unknown-id/transcribe").status_code == 404


def test_get_transcript_before_transcription_returns_404(
    client: TestClient, stub_extraction: None
) -> None:
    # Arrange
    video_id = _upload(client)

    # Act / Assert
    assert client.get(f"/api/videos/{video_id}/transcript").status_code == 404


def test_edit_word_updates_and_persists_transcript(
    client: TestClient, stub_extraction: None
) -> None:
    # Arrange
    video_id = _upload(client)
    client.post(f"/api/videos/{video_id}/transcribe")

    # Act
    response = client.patch(f"/api/videos/{video_id}/segments/0/words/0", json={"text": "ola"})

    # Assert
    assert response.status_code == 200
    word = response.json()["segments"][0]["words"][0]
    assert word["w"] == "ola"
    assert word["edited"] is True
    persisted = client.get(f"/api/videos/{video_id}/transcript").json()
    assert persisted["segments"][0]["words"][0]["w"] == "ola"


def test_edit_word_before_transcription_returns_404(
    client: TestClient, stub_extraction: None
) -> None:
    # Arrange
    video_id = _upload(client)

    # Act / Assert
    assert (
        client.patch(f"/api/videos/{video_id}/segments/0/words/0", json={"text": "x"}).status_code
        == 404
    )


def test_edit_word_when_index_out_of_range_returns_404(
    client: TestClient, stub_extraction: None
) -> None:
    # Arrange
    video_id = _upload(client)
    client.post(f"/api/videos/{video_id}/transcribe")

    # Act / Assert
    assert (
        client.patch(f"/api/videos/{video_id}/segments/0/words/99", json={"text": "x"}).status_code
        == 404
    )


def test_edit_word_appends_to_dataset(client: TestClient, stub_extraction: None) -> None:
    # Arrange
    video_id = _upload(client)
    client.post(f"/api/videos/{video_id}/transcribe")
    client.patch(f"/api/videos/{video_id}/segments/0/words/0", json={"text": "ola"})

    # Act
    dataset = client.get("/api/dataset.jsonl")

    # Assert
    assert dataset.status_code == 200
    assert "ola mundo" in dataset.text


def test_dataset_is_empty_before_any_edit(client: TestClient) -> None:
    # Act
    dataset = client.get("/api/dataset.jsonl")

    # Assert
    assert dataset.status_code == 200
    assert dataset.text.strip() == ""


def test_audit_runs_and_makes_suggestions_available(
    client: TestClient, stub_extraction: None
) -> None:
    # Arrange
    video_id = _upload(client)
    client.post(f"/api/videos/{video_id}/transcribe")

    # Act
    accepted = client.post(f"/api/videos/{video_id}/audit")

    # Assert
    assert accepted.status_code == 202
    assert accepted.json()["status"] == "auditing"
    assert client.get(f"/api/videos/{video_id}").json()["status"] == "audited"
    suggestions = client.get(f"/api/videos/{video_id}/suggestions")
    assert suggestions.status_code == 200
    assert len(suggestions.json()["suggestions"]) == 1


def test_audit_when_video_unknown_returns_404(client: TestClient) -> None:
    # Act / Assert
    assert client.post("/api/videos/unknown-id/audit").status_code == 404


def test_audit_when_no_transcript_returns_409(client: TestClient, stub_extraction: None) -> None:
    # Arrange
    video_id = _upload(client)

    # Act / Assert
    assert client.post(f"/api/videos/{video_id}/audit").status_code == 409


def test_get_suggestions_when_none_returns_404(client: TestClient, stub_extraction: None) -> None:
    # Arrange
    video_id = _upload(client)

    # Act / Assert
    assert client.get(f"/api/videos/{video_id}/suggestions").status_code == 404


def test_media_serves_full_file_with_accept_ranges(
    client: TestClient, stub_extraction: None
) -> None:
    # Arrange
    content = b"0123456789abcdef"
    created = client.post("/api/videos", files={"file": ("clip.mp4", content, "video/mp4")}).json()

    # Act
    response = client.get(f"/media/{created['id']}")

    # Assert
    assert response.status_code == 200
    assert response.headers.get("accept-ranges") == "bytes"
    assert response.content == content


def test_media_supports_range_request(client: TestClient, stub_extraction: None) -> None:
    # Arrange
    content = b"0123456789abcdef"
    created = client.post("/api/videos", files={"file": ("clip.mp4", content, "video/mp4")}).json()

    # Act
    response = client.get(f"/media/{created['id']}", headers={"Range": "bytes=0-3"})

    # Assert
    assert response.status_code == 206
    assert response.headers["content-range"] == f"bytes 0-3/{len(content)}"
    assert response.content == b"0123"


def test_media_when_unknown_returns_404(client: TestClient) -> None:
    # Act / Assert
    assert client.get("/media/unknown-id").status_code == 404


def test_export_returns_srt_after_transcription(client: TestClient, stub_extraction: None) -> None:
    # Arrange
    video_id = _upload(client)
    client.post(f"/api/videos/{video_id}/transcribe")

    # Act
    response = client.get(f"/api/videos/{video_id}/export?fmt=srt")

    # Assert
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/x-subrip")


def test_export_when_format_unsupported_returns_400(
    client: TestClient, stub_extraction: None
) -> None:
    # Arrange
    video_id = _upload(client)
    client.post(f"/api/videos/{video_id}/transcribe")

    # Act / Assert
    assert client.get(f"/api/videos/{video_id}/export?fmt=json").status_code == 400


def test_list_videos_returns_uploaded_videos(client: TestClient, stub_extraction: None) -> None:
    # Arrange
    first = _upload(client)
    second = _upload(client)

    # Act
    listing = client.get("/api/videos")

    # Assert
    assert listing.status_code == 200
    ids = {video["id"] for video in listing.json()}
    assert {first, second} <= ids


def test_index_serves_the_player_page(client: TestClient) -> None:
    # Act
    response = client.get("/")

    # Assert
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "AI Transcriber" in response.text


def test_delete_video_removes_it_from_the_list(client: TestClient, stub_extraction: None) -> None:
    # Arrange
    video_id = _upload(client)

    # Act
    deleted = client.delete(f"/api/videos/{video_id}")

    # Assert
    assert deleted.status_code == 204
    assert client.get(f"/api/videos/{video_id}").status_code == 404
    ids = {video["id"] for video in client.get("/api/videos").json()}
    assert video_id not in ids


def test_delete_video_when_unknown_returns_404(client: TestClient) -> None:
    # Act / Assert
    assert client.delete("/api/videos/unknown-id").status_code == 404


def test_summarize_returns_a_grounded_summary(client: TestClient, stub_extraction: None) -> None:
    # Arrange
    video_id = _upload(client)
    client.post(f"/api/videos/{video_id}/transcribe")

    # Act
    response = client.post(f"/api/videos/{video_id}/summarize")

    # Assert
    assert response.status_code == 200
    body = response.json()
    assert body["video_id"] == video_id
    assert body["text"]
    assert client.get(f"/api/videos/{video_id}/summary").status_code == 200


def test_summarize_when_no_transcript_returns_409(
    client: TestClient, stub_extraction: None
) -> None:
    # Arrange
    video_id = _upload(client)

    # Act / Assert
    assert client.post(f"/api/videos/{video_id}/summarize").status_code == 409


def test_summarize_when_video_unknown_returns_404(client: TestClient) -> None:
    # Act / Assert
    assert client.post("/api/videos/unknown-id/summarize").status_code == 404


def test_get_summary_when_none_returns_404(client: TestClient, stub_extraction: None) -> None:
    # Arrange
    video_id = _upload(client)

    # Act / Assert
    assert client.get(f"/api/videos/{video_id}/summary").status_code == 404
