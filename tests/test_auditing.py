import datetime as dt
import json

from ai_transcriber.auditing import (
    Auditor,
    build_audit_prompt,
    find_low_confidence_indices,
    parse_suggestions,
)
from ai_transcriber.models import AsrInfo, Segment, Transcript, Word


def _segment(probs: list[float]) -> Segment:
    words = [
        Word(w=f"w{i}", start=float(i), end=float(i) + 1, prob=prob) for i, prob in enumerate(probs)
    ]
    return Segment(
        id=0,
        start=0.0,
        end=float(len(probs)),
        text=" ".join(word.w for word in words),
        avg_logprob=-0.2,
        words=words,
    )


def _transcript(segment: Segment) -> Transcript:
    return Transcript(
        video_id="v",
        source_path="s",
        duration_s=float(len(segment.words)),
        language="es",
        asr=AsrInfo(engine="e", model="m", compute_type="c", device="cpu"),
        created_at=dt.datetime(2026, 6, 3, tzinfo=dt.UTC),
        segments=[segment],
    )


def _response(*items: dict[str, object]) -> str:
    return json.dumps({"suggestions": list(items)})


class _FakeChat:
    def __init__(self, response: str) -> None:
        self._response = response
        self.prompts: list[str] = []

    def complete(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self._response


def test_find_low_confidence_indices_flags_words_below_threshold() -> None:
    # Act / Assert
    assert find_low_confidence_indices(_segment([0.9, 0.4, 0.95, 0.3]), 0.5) == [1, 3]


def test_build_audit_prompt_lists_indexed_words_and_flags() -> None:
    # Act
    prompt = build_audit_prompt(_segment([0.9, 0.4]), [1])

    # Assert
    assert "0: w0" in prompt
    assert "1: w1" in prompt
    assert "[1]" in prompt
    assert "JSON" in prompt


def test_parse_suggestions_accepts_valid_object() -> None:
    # Arrange
    segment = _segment([0.4, 0.4, 0.9])
    raw = _response({"word_range": [0, 1], "original": "w0 w1", "suggested": "x y", "reason": "r"})

    # Act
    suggestions = parse_suggestions(raw, segment)

    # Assert
    assert len(suggestions) == 1
    assert suggestions[0].word_range == (0, 1)
    assert suggestions[0].segment_id == 0
    assert suggestions[0].min_word_prob == 0.4


def test_parse_suggestions_accepts_bare_array() -> None:
    # Arrange
    segment = _segment([0.4, 0.9])
    raw = json.dumps([{"word_range": [0, 0], "original": "w0", "suggested": "z", "reason": "r"}])

    # Act / Assert
    assert len(parse_suggestions(raw, segment)) == 1


def test_parse_suggestions_drops_out_of_bounds_range() -> None:
    # Arrange
    segment = _segment([0.4])
    raw = _response({"word_range": [0, 5], "original": "w0", "suggested": "z", "reason": "r"})

    # Act / Assert
    assert parse_suggestions(raw, segment) == []


def test_parse_suggestions_drops_noop_suggestion() -> None:
    # Arrange
    segment = _segment([0.4])
    raw = _response({"word_range": [0, 0], "original": "w0", "suggested": "w0", "reason": "r"})

    # Act / Assert
    assert parse_suggestions(raw, segment) == []


def test_parse_suggestions_when_not_json_returns_empty() -> None:
    # Act / Assert
    assert parse_suggestions("definitely not json", _segment([0.4])) == []


def test_auditor_skips_segments_without_low_confidence_words() -> None:
    # Arrange
    chat = _FakeChat(_response())
    transcript = _transcript(_segment([0.9, 0.95]))

    # Act
    result = Auditor(chat, model_name="m", temperature=0.1, threshold=0.5).audit(transcript)

    # Assert — the LLM is never consulted when nothing is flagged
    assert chat.prompts == []
    assert result.suggestions == []


def test_auditor_collects_suggestions_for_low_confidence_segment() -> None:
    # Arrange
    chat = _FakeChat(
        _response({"word_range": [0, 0], "original": "w0", "suggested": "z", "reason": "r"})
    )
    transcript = _transcript(_segment([0.4, 0.9]))

    # Act
    result = Auditor(chat, model_name="qwen2.5", temperature=0.1, threshold=0.5).audit(transcript)

    # Assert
    assert len(result.suggestions) == 1
    assert result.auditor.model == "qwen2.5"
    assert result.video_id == "v"
