import datetime as dt

from ai_transcriber.models import AsrInfo, Segment, Transcript, Word
from ai_transcriber.summarization import Summarizer, build_summary_prompt, transcript_text


def _transcript(segments: list[Segment]) -> Transcript:
    return Transcript(
        video_id="vid1",
        source_path="s",
        duration_s=2.0,
        language="es",
        asr=AsrInfo(engine="e", model="m", compute_type="c", device="cpu"),
        created_at=dt.datetime(2026, 6, 3, tzinfo=dt.UTC),
        segments=segments,
    )


class _FakeChat:
    def __init__(self, response: str) -> None:
        self._response = response
        self.last_prompt = ""

    def complete(self, prompt: str) -> str:
        self.last_prompt = prompt
        return self._response


def test_transcript_text_uses_edited_words() -> None:
    # Arrange — word edited "hola" -> "ola"; segment.text is the stale original
    segment = Segment(
        id=0,
        start=0.0,
        end=1.0,
        text="hola mundo",
        avg_logprob=-0.1,
        words=[
            Word(w="ola", start=0.0, end=0.5, prob=0.3, edited=True),
            Word(w="mundo", start=0.5, end=1.0, prob=0.9),
        ],
    )

    # Act / Assert
    assert transcript_text(_transcript([segment])) == "ola mundo"


def test_build_summary_prompt_includes_transcript_and_grounding_rules() -> None:
    # Arrange
    segment = Segment(id=0, start=0.0, end=1.0, text="hola mundo", avg_logprob=-0.1, words=[])

    # Act
    prompt = build_summary_prompt(_transcript([segment]))

    # Assert
    assert "hola mundo" in prompt
    assert "ONLY" in prompt
    assert "Do NOT use outside knowledge" in prompt
    assert "(es)" in prompt


def test_summarizer_returns_grounded_summary() -> None:
    # Arrange
    chat = _FakeChat("Resumen detallado del video.")
    segment = Segment(id=0, start=0.0, end=1.0, text="hola mundo", avg_logprob=-0.1, words=[])

    # Act
    summary = Summarizer(chat, model_name="qwen2.5").summarize(_transcript([segment]))

    # Assert
    assert summary.text == "Resumen detallado del video."
    assert summary.model == "qwen2.5"
    assert summary.video_id == "vid1"
    assert "hola mundo" in chat.last_prompt
