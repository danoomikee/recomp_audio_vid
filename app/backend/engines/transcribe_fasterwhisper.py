"""Level 1 transcription — faster-whisper (CTranslate2), CPU/int8 by default.

Coarse segments only (text/start/end/avg_logprob/language); word timestamps are the
aligner's job (Level 2). Exposes the SubtitleEdit-style knobs incl. the VAD pre-segment
silence/gap threshold (`min_silence_ms`) — the "space-between" control the brief places
upstream of alignment. `device`/`compute_type` fall back to the app defaults (cpu/int8)
when left blank.
"""
from __future__ import annotations

import importlib.util

from .base import Field

_MODELS: dict = {}


class FasterWhisperASR:
    id = "faster-whisper"
    stage = "transcribe"
    label = "faster-whisper (CTranslate2)"
    inputs: list = []

    def available(self) -> bool:
        return importlib.util.find_spec("faster_whisper") is not None

    def config_schema(self) -> list[Field]:
        return [
            Field("model", "Model", "enum", "small",
                  options=["tiny", "base", "small", "medium", "large-v3", "distil-large-v3"],
                  help="Smaller = faster on CPU. 'base'/'small' are good low-spec defaults."),
            Field("language", "Language (blank = auto-detect)", "str", ""),
            Field("device", "Device (blank = app default)", "enum", "", options=["", "cpu", "cuda", "auto"]),
            Field("compute_type", "Compute (blank = app default)", "enum", "",
                  options=["", "int8", "int8_float16", "float16", "float32"]),
            Field("beam_size", "Beam size", "int", 5, min=1, max=10),
            Field("vad_filter", "VAD filter (Silero)", "bool", True),
            Field("min_silence_ms", "Min silence gap (ms)", "int", 500, min=0, max=5000,
                  help="VAD space-between threshold — how much silence splits a segment."),
            Field("condition_on_previous_text", "Condition on previous text", "bool", True),
            Field("temperature", "Temperature", "float", 0.0, min=0.0, max=1.0),
        ]

    def _model(self, name: str, device: str, compute_type: str):
        key = (name, device, compute_type)
        if key not in _MODELS:
            from faster_whisper import WhisperModel
            _MODELS[key] = WhisperModel(name, device=device, compute_type=compute_type)
        return _MODELS[key]

    def run(self, ctx, media: dict, config: dict, inputs: dict) -> dict:
        settings = getattr(ctx, "settings", {}) or {}
        device = config.get("device") or settings.get("device", "cpu")
        compute = config.get("compute_type") or settings.get("compute_type", "int8")
        vad = bool(config.get("vad_filter", True))

        ctx.report(f"loading {config.get('model', 'small')} ({device}/{compute})", 0.0)
        model = self._model(config.get("model", "small"), device, compute)

        ctx.report("transcribing", 0.05)
        segments, info = model.transcribe(
            media["path"],
            language=(config.get("language") or None),
            beam_size=int(config.get("beam_size", 5)),
            vad_filter=vad,
            vad_parameters={"min_silence_duration_ms": int(config.get("min_silence_ms", 500))} if vad else None,
            condition_on_previous_text=bool(config.get("condition_on_previous_text", True)),
            temperature=float(config.get("temperature", 0.0)),
            word_timestamps=False,
        )

        items = []
        for i, seg in enumerate(segments):  # generator — iteration drives inference
            ctx.check_cancel()
            items.append({
                "id": f"seg-{i}",
                "type": "segment",
                "idx": i,
                "start": round(seg.start, 3),
                "end": round(seg.end, 3),
                "text": seg.text.strip(),
                "avg_logprob": seg.avg_logprob,
                "language": info.language,
            })
            ctx.report(f"segment {i + 1} ({seg.end:.1f}s)", None)

        return {"kind": "segments", "items": items, "language": info.language, "duration": info.duration}


def builtin_engines() -> list:
    return [FasterWhisperASR()]
