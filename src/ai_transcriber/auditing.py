"""Stage 2 auditor: propose span-scoped corrections on low-confidence words.

The auditor never hears the audio; it only sees the transcript text and per-word
confidence. So it is constrained to suggest fixes on flagged low-confidence spans and
to return structured JSON. Every suggestion is validated against the segment and
malformed ones are dropped -- the LLM suggests, the human disposes.
"""

import json

import structlog

from ai_transcriber.interfaces import ChatModel
from ai_transcriber.models import (
    AuditorInfo,
    AuditResult,
    Segment,
    Suggestion,
    SuggestionStatus,
    Transcript,
)

_logger = structlog.get_logger(__name__)

DEFAULT_CONFIDENCE_THRESHOLD = 0.5


def find_low_confidence_indices(segment: Segment, threshold: float) -> list[int]:
    """Return the indices of words whose confidence is below `threshold`."""
    return [index for index, word in enumerate(segment.words) if word.prob < threshold]


def build_audit_prompt(segment: Segment, low_confidence_indices: list[int]) -> str:
    """Build a JSON-only prompt asking for corrections on the flagged words only."""
    numbered = "\n".join(f"{index}: {word.w}" for index, word in enumerate(segment.words))
    flagged = ", ".join(str(index) for index in low_confidence_indices)
    return (
        "You are auditing a Spanish speech-to-text transcript for likely errors.\n"
        'Below is one segment as "index: word". Words flagged as low-confidence may be '
        "mis-recognized (often homophones).\n\n"
        f"Segment words:\n{numbered}\n\n"
        f"Low-confidence indices: [{flagged}]\n\n"
        "For the low-confidence words only, if a different Spanish word or short phrase is "
        "clearly more plausible in context, propose a correction. Do not change words that "
        "are not flagged, and do not rewrite the whole segment.\n\n"
        "Respond with JSON only, of the form:\n"
        '{"suggestions": [{"word_range": [start, end], "original": "<words>", '
        '"suggested": "<corrected>", "reason": "<short why>"}]}\n'
        "Indices are inclusive and refer to the list above. If nothing should change, "
        'respond {"suggestions": []}.'
    )


def parse_suggestions(raw: str, segment: Segment) -> list[Suggestion]:
    """Parse and validate an auditor JSON response, dropping malformed entries."""
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        _logger.warning("auditor_response_not_json", segment_id=segment.id)
        return []
    items = payload.get("suggestions") if isinstance(payload, dict) else payload
    if not isinstance(items, list):
        return []
    suggestions: list[Suggestion] = []
    for item in items:
        suggestion = _coerce_suggestion(item, segment)
        if suggestion is not None:
            suggestions.append(suggestion)
    return suggestions


def _coerce_suggestion(item: object, segment: Segment) -> Suggestion | None:
    if not isinstance(item, dict):
        return None
    word_range = item.get("word_range")
    original = item.get("original")
    suggested = item.get("suggested")
    reason = item.get("reason", "")
    if (
        not isinstance(word_range, list)
        or len(word_range) != 2
        or not all(isinstance(value, int) for value in word_range)
        or not isinstance(original, str)
        or not isinstance(suggested, str)
        or not isinstance(reason, str)
    ):
        return None
    start, end = int(word_range[0]), int(word_range[1])
    if not (0 <= start <= end < len(segment.words)):
        return None
    if not suggested.strip() or suggested.strip() == original.strip():
        return None
    min_prob = min(segment.words[index].prob for index in range(start, end + 1))
    return Suggestion(
        segment_id=segment.id,
        word_range=(start, end),
        original=original,
        suggested=suggested,
        reason=reason,
        min_word_prob=round(min_prob, 4),
        status=SuggestionStatus.PENDING,
    )


class Auditor:
    """Reviews low-confidence spans of a transcript via a swappable `ChatModel`."""

    def __init__(
        self,
        chat_model: ChatModel,
        *,
        model_name: str,
        temperature: float,
        threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    ) -> None:
        self._chat_model = chat_model
        self._model_name = model_name
        self._temperature = temperature
        self._threshold = threshold

    def audit(self, transcript: Transcript) -> AuditResult:
        suggestions: list[Suggestion] = []
        for segment in transcript.segments:
            low_confidence = find_low_confidence_indices(segment, self._threshold)
            if not low_confidence:
                continue
            raw = self._chat_model.complete(build_audit_prompt(segment, low_confidence))
            suggestions.extend(parse_suggestions(raw, segment))
        return AuditResult(
            video_id=transcript.video_id,
            auditor=AuditorInfo(model=self._model_name, temperature=self._temperature),
            suggestions=suggestions,
        )
