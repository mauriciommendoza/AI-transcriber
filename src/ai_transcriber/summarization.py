"""Generate a detailed summary grounded strictly in the transcript text.

The LLM is given only the transcript and is instructed to use no outside knowledge and to
invent nothing, so the summary stays faithful to what was actually said.
"""

import datetime as dt

from ai_transcriber.interfaces import ChatModel
from ai_transcriber.models import Summary, Transcript


def transcript_text(transcript: Transcript) -> str:
    """Full current transcript text, one line per segment (reflects word edits)."""
    lines: list[str] = []
    for segment in transcript.segments:
        if segment.words:
            lines.append(" ".join(word.w for word in segment.words))
        else:
            lines.append(segment.text)
    return "\n".join(lines)


def build_summary_prompt(transcript: Transcript) -> str:
    """Build a prompt that constrains the summary to the transcript only."""
    return (
        "You summarize a video using ONLY the transcript provided below.\n\n"
        "Strict rules:\n"
        "- Use ONLY information explicitly present in the transcript. Do NOT add facts, "
        "names, numbers, opinions, or context that are not in it.\n"
        "- Do NOT use outside knowledge, and do NOT speculate or infer beyond the text.\n"
        "- If the transcript is too short, empty, or unclear to summarize, say exactly that "
        "instead of inventing content.\n"
        f"- Write the summary in the same language as the transcript ({transcript.language}).\n"
        "- Be detailed and faithful: cover the main topics, key points, and any conclusions, "
        "in the order they appear.\n\n"
        "Transcript:\n"
        '"""\n'
        f"{transcript_text(transcript)}\n"
        '"""\n\n'
        "Detailed summary, grounded strictly in the transcript above:"
    )


class Summarizer:
    """Produces a grounded summary of a transcript via a swappable `ChatModel`."""

    def __init__(self, chat_model: ChatModel, *, model_name: str) -> None:
        self._chat_model = chat_model
        self._model_name = model_name

    def summarize(self, transcript: Transcript) -> Summary:
        text = self._chat_model.complete(build_summary_prompt(transcript))
        return Summary(
            video_id=transcript.video_id,
            model=self._model_name,
            created_at=dt.datetime.now(dt.UTC),
            text=text.strip(),
        )
