"""Export a transcript as SRT, VTT, or plain text."""

from collections.abc import Callable

from ai_transcriber.models import Transcript


class UnsupportedFormatError(ValueError):
    """Raised when an unknown export format is requested."""


def _format_timestamp(seconds: float, *, decimal: str) -> str:
    """Format `seconds` as HH:MM:SS<decimal>mmm (``,`` for SRT, ``.`` for VTT)."""
    total_ms = round(max(seconds, 0.0) * 1000)
    hours, remainder = divmod(total_ms, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{decimal}{millis:03d}"


def to_txt(transcript: Transcript) -> str:
    return "\n".join(segment.text for segment in transcript.segments) + "\n"


def to_srt(transcript: Transcript) -> str:
    blocks: list[str] = []
    for index, segment in enumerate(transcript.segments, start=1):
        start = _format_timestamp(segment.start, decimal=",")
        end = _format_timestamp(segment.end, decimal=",")
        blocks.append(f"{index}\n{start} --> {end}\n{segment.text}\n")
    return "\n".join(blocks)


def to_vtt(transcript: Transcript) -> str:
    cues: list[str] = ["WEBVTT\n"]
    for segment in transcript.segments:
        start = _format_timestamp(segment.start, decimal=".")
        end = _format_timestamp(segment.end, decimal=".")
        cues.append(f"{start} --> {end}\n{segment.text}\n")
    return "\n".join(cues)


_EXPORTERS: dict[str, Callable[[Transcript], str]] = {
    "srt": to_srt,
    "vtt": to_vtt,
    "txt": to_txt,
}
_MEDIA_TYPES: dict[str, str] = {
    "srt": "application/x-subrip",
    "vtt": "text/vtt",
    "txt": "text/plain; charset=utf-8",
}
SUPPORTED_FORMATS: tuple[str, ...] = tuple(_EXPORTERS)


def render(transcript: Transcript, fmt: str) -> str:
    """Render `transcript` in `fmt` (srt/vtt/txt); raise on an unknown format."""
    try:
        exporter = _EXPORTERS[fmt]
    except KeyError as exc:
        raise UnsupportedFormatError(fmt) from exc
    return exporter(transcript)


def media_type_for(fmt: str) -> str:
    return _MEDIA_TYPES[fmt]
