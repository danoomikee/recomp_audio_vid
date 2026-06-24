"""Level 1 transcription — faster-whisper driven by the WhisperX pipeline.

Consumes the VAD stage's merged ≤30s chunks and transcribes each chunk independently,
exactly as whisperX does: `condition_on_previous_text=False` (no cross-chunk context, which
is what stops the repeat/hallucination loops), `without_timestamps=True`, temperature
fallback, `suppress_tokens=[-1]`, and **each segment's start/end set to the VAD chunk
boundaries** (not Whisper's internal guesses). Language is detected once and reused.

CPU/int8 by default; `device`/`compute_type` fall back to the app settings when blank.
"""
from __future__ import annotations

import importlib.util

from .base import Field

SAMPLE_RATE = 16000
# whisperX default temperature fallback schedule (anti-hallucination)
_TEMPS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
_MODELS: dict = {}


class FasterWhisperASR:
    id = "faster-whisper"
    stage = "transcribe"
    label = "faster-whisper (WhisperX pipeline)"
    inputs = ["vad"]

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
        ]

    def _model(self, name: str, device: str, compute_type: str):
        key = (name, device, compute_type)
        if key not in _MODELS:
            from faster_whisper import WhisperModel
            _MODELS[key] = WhisperModel(name, device=device, compute_type=compute_type)
        return _MODELS[key]

    def run(self, ctx, media: dict, config: dict, inputs: dict) -> dict:
        import numpy as np
        from faster_whisper.audio import decode_audio

        settings = getattr(ctx, "settings", {}) or {}
        device = config.get("device") or settings.get("device", "cpu")
        compute = config.get("compute_type") or settings.get("compute_type", "int8")

        ctx.report(f"loading {config.get('model', 'small')} ({device}/{compute})", 0.0)
        model = self._model(config.get("model", "small"), device, compute)

        chunks = inputs["vad"]["items"]
        if not chunks:
            return {"kind": "segments", "items": [], "language": config.get("language", "")}

        audio = np.asarray(decode_audio(media["path"], sampling_rate=SAMPLE_RATE), dtype=np.float32)
        lang = config.get("language") or None
        beam = int(config.get("beam_size", 5))

        items: list = []
        detected = lang
        for i, ch in enumerate(chunks):
            ctx.check_cancel()
            clip = audio[int(ch["start"] * SAMPLE_RATE):int(ch["end"] * SAMPLE_RATE)]
            if clip.size == 0:
                continue
            segs, info = model.transcribe(
                clip,
                language=(lang or detected),
                beam_size=beam,
                temperature=_TEMPS,
                condition_on_previous_text=False,
                without_timestamps=True,
                vad_filter=False,  # already VAD-segmented upstream
                no_speech_threshold=0.6,
                compression_ratio_threshold=2.4,
                log_prob_threshold=-1.0,
                suppress_tokens=[-1],
            )
            seglist = list(segs)
            detected = info.language
            text = " ".join(s.text.strip() for s in seglist).strip()
            if not text:
                continue
            logprobs = [s.avg_logprob for s in seglist if s.avg_logprob is not None]
            items.append({
                "id": f"seg-{len(items)}",
                "type": "segment",
                "idx": len(items),
                "start": round(ch["start"], 3),   # segment bounds = VAD chunk bounds
                "end": round(ch["end"], 3),
                "text": text,
                "avg_logprob": (sum(logprobs) / len(logprobs)) if logprobs else None,
                "language": info.language,
            })
            ctx.report(f"chunk {i + 1}/{len(chunks)}: {text[:40]}", (i + 1) / len(chunks))

        return {
            "kind": "segments",
            "items": items,
            "language": detected or config.get("language", ""),
            "duration": round(len(audio) / SAMPLE_RATE, 3),
        }


def builtin_engines() -> list:
    return [FasterWhisperASR()]
