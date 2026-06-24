"""Minimal .srt / .vtt parser → coarse segments (the same shape transcription emits).

This is the "normalize on import" boundary (roadmap D5). It lets a user supply a manual
transcript that forced alignment then refines to word level — the path for languages where
Whisper is unusable (e.g. Amharic).
"""
from __future__ import annotations

import re

_TS = re.compile(r"(\d{1,2}:\d{2}:\d{2}[.,]\d{1,3}|\d{1,2}:\d{2}[.,]\d{1,3})\s*-->\s*"
                 r"(\d{1,2}:\d{2}:\d{2}[.,]\d{1,3}|\d{1,2}:\d{2}[.,]\d{1,3})")


def _to_seconds(ts: str) -> float:
    ts = ts.strip().replace(",", ".")
    parts = ts.split(":")
    if len(parts) == 3:
        h, m, s = parts
    else:  # mm:ss.mmm
        h, (m, s) = 0, parts
    return int(h) * 3600 + int(m) * 60 + float(s)


def parse_subtitles(text: str) -> list[dict]:
    """Parse SRT or WebVTT text into [{start, end, text}] sorted by start time."""
    items = []
    for block in re.split(r"\n\s*\n", text.replace("\r\n", "\n").strip()):
        lines = [ln for ln in block.splitlines() if ln.strip()]
        ts_idx = next((i for i, ln in enumerate(lines) if "-->" in ln), None)
        if ts_idx is None:
            continue  # header (WEBVTT), index-only, or note block
        m = _TS.search(lines[ts_idx])
        if not m:
            continue
        body = " ".join(lines[ts_idx + 1:]).strip()
        if body:
            items.append({"start": _to_seconds(m.group(1)), "end": _to_seconds(m.group(2)), "text": body})
    items.sort(key=lambda x: x["start"])
    return items
