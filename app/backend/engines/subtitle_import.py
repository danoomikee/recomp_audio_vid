"""Transcription-stage engine that imports a manual subtitle file instead of running ASR.

Emits the same coarse-segment shape as faster-whisper, so the alignment stage refines it to
word level identically. No VAD/Whisper — `inputs=[]`. This is the owner's "upload a transcript
and align it" path, essential where Whisper fails (e.g. Amharic).
"""
from __future__ import annotations

from .base import Field


class SubtitleImport:
    id = "subtitle-import"
    stage = "transcribe"
    label = "Subtitle import (.srt/.vtt)"
    inputs: list = []

    def available(self) -> bool:
        return True

    def config_schema(self) -> list[Field]:
        return [
            Field("subtitle_path", "Subtitle file (.srt/.vtt)", "str", "",
                  help="Path to a manual transcript; alignment will refine it to word level."),
            Field("language", "Language code", "str", "",
                  help="Used to pick the alignment model (e.g. 'am' for Amharic)."),
            Field("encoding", "File encoding", "str", "utf-8"),
        ]

    def run(self, ctx, media: dict, config: dict, inputs: dict) -> dict:
        from ..subtitles import parse_subtitles

        path = (config.get("subtitle_path") or "").strip()
        if not path:
            raise ValueError("subtitle_path is required for the subtitle-import engine")

        ctx.report(f"reading {path}", 0.0)
        with open(path, encoding=config.get("encoding", "utf-8"), errors="replace") as fh:
            subs = parse_subtitles(fh.read())
        if not subs:
            raise ValueError(f"no subtitle cues parsed from {path}")

        language = config.get("language", "") or ""
        items = [
            {"id": f"seg-{i}", "type": "segment", "idx": i,
             "start": round(s["start"], 3), "end": round(s["end"], 3),
             "text": s["text"], "avg_logprob": None, "language": language}
            for i, s in enumerate(subs)
        ]
        ctx.report(f"{len(items)} cues imported", 1.0)
        return {"kind": "segments", "items": items, "language": language or "und"}


def builtin_engines() -> list:
    return [SubtitleImport()]
