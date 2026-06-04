"""Apply human word edits to a transcript."""

from ai_transcriber.models import Transcript


class WordEditError(LookupError):
    """Raised when an edit targets a segment or word that does not exist."""


def apply_word_edit(
    transcript: Transcript, segment_id: int, word_index: int, new_text: str
) -> tuple[Transcript, str]:
    """Replace one word's text, mark it edited, and return (transcript, original_text).

    The original text is returned so the caller can record an (original -> corrected)
    training pair. Raises WordEditError for an unknown segment or out-of-range word.
    """
    segment = next((seg for seg in transcript.segments if seg.id == segment_id), None)
    if segment is None:
        raise WordEditError(f"segment {segment_id} not found")
    if not (0 <= word_index < len(segment.words)):
        raise WordEditError(f"word {word_index} out of range in segment {segment_id}")
    word = segment.words[word_index]
    original = word.w
    word.w = new_text
    word.edited = True
    return transcript, original
