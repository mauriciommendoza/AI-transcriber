from pathlib import Path

from ai_transcriber.models import AuditorInfo, AuditResult, Suggestion, SuggestionStatus
from ai_transcriber.suggestions import SuggestionStore


def _result(video_id: str) -> AuditResult:
    return AuditResult(
        video_id=video_id,
        auditor=AuditorInfo(model="qwen2.5:7b-instruct", temperature=0.1),
        suggestions=[
            Suggestion(
                segment_id=12,
                word_range=(3, 4),
                original="vaca del coche",
                suggested="baca del coche",
                reason="low-confidence homophone",
                min_word_prob=0.41,
                status=SuggestionStatus.PENDING,
            )
        ],
    )


def test_save_then_load_round_trips(tmp_path: Path) -> None:
    # Arrange
    store = SuggestionStore(tmp_path / "suggestions")
    result = _result("vid1")

    # Act
    store.save(result)
    loaded = store.load("vid1")

    # Assert
    assert loaded == result


def test_save_writes_json_at_expected_path(tmp_path: Path) -> None:
    # Arrange
    store = SuggestionStore(tmp_path / "suggestions")

    # Act
    path = store.save(_result("abc"))

    # Assert
    assert path == tmp_path / "suggestions" / "abc.json"
    assert path.exists()


def test_load_when_missing_returns_none(tmp_path: Path) -> None:
    # Arrange
    store = SuggestionStore(tmp_path / "suggestions")

    # Act / Assert
    assert store.load("missing") is None
