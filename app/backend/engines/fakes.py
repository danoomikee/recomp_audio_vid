"""Stub engines for Phase 0 — deterministic, no model downloads.

They prove the whole spine loop (registry -> job -> cached run -> inspect -> edit ->
regenerate) and give tests something to swap between. Two stages with a real input
dependency:

    transcribe (fake-asr / fake-asr-2)  ->  align (fake-aligner)

When real engines arrive (faster-whisper, extracted whisperX CTC, ...) they register
under the same stage names and the rest of the system is unchanged.
"""
from __future__ import annotations

from .base import Field


class _FakeASR:
    """Splits a media's duration into evenly spaced 'segments'."""

    stage = "transcribe"
    inputs: list = []

    def __init__(self, engine_id: str, label: str, words_per_segment: int):
        self.id = engine_id
        self.label = label
        self._wps = words_per_segment

    def config_schema(self) -> list[Field]:
        return [
            Field("max_segment_len", "Max segment length (s)", "float", 8.0, min=0.5, max=30.0,
                  help="Upper bound on segment duration; 0.5 surfaces transcription errors."),
            Field("language", "Language", "str", "en"),
        ]

    def run(self, ctx, media: dict, config: dict, inputs: dict) -> dict:
        duration = float(media.get("duration") or 30.0)
        seg_len = max(0.5, float(config.get("max_segment_len", 8.0)))
        n = max(1, int(duration // seg_len) + (1 if duration % seg_len else 0))
        items = []
        for i in range(n):
            start = round(i * seg_len, 3)
            end = round(min((i + 1) * seg_len, duration), 3)
            ctx.report(f"segment {i + 1}/{n}", (i + 1) / n)
            ctx.check_cancel()
            items.append({
                "id": f"seg-{i}",
                "type": "segment",
                "idx": i,
                "start": start,
                "end": end,
                "text": " ".join(f"word{i}_{w}" for w in range(self._wps)),
                "avg_logprob": -0.25,
                "language": config.get("language", "en"),
            })
        return {"kind": "segments", "items": items}


class _FakeShots:
    """Splits a media's duration into evenly spaced 'shots' (no video decode).

    Stand-in for PySceneDetect so the video pipeline's spine + downstream scene grouping
    are testable without a real file. Emits the same contract as the real shot engine.
    """

    id = "fake-shots"
    stage = "shot"
    label = "Fake shots (even split)"
    inputs: list = []

    def config_schema(self) -> list[Field]:
        return [
            Field("shot_len", "Shot length (s)", "float", 4.0, min=0.5, max=60.0,
                  help="Synthetic shot duration; small values surface boundary handling."),
        ]

    def run(self, ctx, media: dict, config: dict, inputs: dict) -> dict:
        duration = float(media.get("duration") or 30.0)
        shot_len = max(0.5, float(config.get("shot_len", 4.0)))
        n = max(1, int(duration // shot_len) + (1 if duration % shot_len else 0))
        items = []
        for i in range(n):
            start = round(i * shot_len, 3)
            end = round(min((i + 1) * shot_len, duration), 3)
            ctx.report(f"shot {i + 1}/{n}", (i + 1) / n)
            ctx.check_cancel()
            items.append({"id": f"shot-{i}", "type": "shot", "idx": i, "start": start, "end": end})
        return {"kind": "shots", "items": items, "duration": round(duration, 3)}


class _FakeAligner:
    """Expands each transcribe segment into evenly spaced word tokens."""

    id = "fake-aligner"
    stage = "align"
    label = "Fake aligner (even split)"
    inputs = ["transcribe"]

    def config_schema(self) -> list[Field]:
        return [
            Field("language", "Language", "str", "en"),
            Field("interpolate_method", "Interpolate method", "enum", "nearest",
                  options=["nearest", "linear", "ignore"]),
        ]

    def run(self, ctx, media: dict, config: dict, inputs: dict) -> dict:
        segments = inputs["transcribe"]["items"]
        items: list = []
        for seg in segments:
            words = (seg.get("text") or "").split()
            if not words:
                continue
            span = (seg["end"] - seg["start"]) / len(words)
            for w, word in enumerate(words):
                start = round(seg["start"] + w * span, 3)
                end = round(seg["start"] + (w + 1) * span, 3)
                items.append({
                    "id": f"{seg['id']}-tok-{w}",
                    "type": "token",
                    "word": word,
                    "start": start,
                    "end": end,
                    "score": 0.9,
                    "segment_id": seg["id"],
                    "is_gap": False,
                })
        ctx.report(f"{len(items)} tokens", 1.0)
        return {"kind": "tokens", "items": items}


def builtin_engines() -> list:
    return [
        _FakeASR("fake-asr", "Fake ASR (3 words/seg)", words_per_segment=3),
        _FakeASR("fake-asr-2", "Fake ASR alt (5 words/seg)", words_per_segment=5),
        _FakeAligner(),
        _FakeShots(),
    ]
