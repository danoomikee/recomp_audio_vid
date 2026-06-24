"""Level 0 VAD pre-segmentation — the first box in the WhisperX diagram.

Faithful to whisperX's pipeline: run Silero VAD to find speech regions, then `merge_chunks`
to group them into windows of at most `chunk_size` (30s) cut at silence. Those chunks are
what get fed to Whisper — this is what prevents the hallucination loops and 15-second
mega-segments seen when Whisper transcribes raw audio.

`merge_chunks` is whisperX's algorithm verbatim (BSD-2-Clause, C. Max Bain). Detection uses
faster-whisper's *bundled* Silero VAD (`get_speech_timestamps`, ONNX) rather than whisperX's
torch.hub model, so it needs no extra download and runs CPU-native. The `min_silence_ms`
knob is the "space-between" threshold the owner asked to expose.
"""
from __future__ import annotations

import importlib.util

from .base import Field

SAMPLE_RATE = 16000


def merge_chunks(regions, chunk_size, onset: float = 0.5, offset=None):
    """whisperX merge operation: accumulate speech regions [(start,end)s] into chunks of
    at most `chunk_size` seconds. onset/offset kept for signature parity (unused here, as
    binarization already happened in the VAD)."""
    if not regions:
        return []
    curr_end = 0.0
    merged = []
    seg_idxs: list = []
    curr_start = regions[0][0]
    for (s, e) in regions:
        if e - curr_start > chunk_size and curr_end - curr_start > 0:
            merged.append({"start": curr_start, "end": curr_end, "segments": seg_idxs})
            curr_start = s
            seg_idxs = []
        curr_end = e
        seg_idxs.append((s, e))
    merged.append({"start": curr_start, "end": curr_end, "segments": seg_idxs})
    return merged


class SileroVAD:
    id = "silero-vad"
    stage = "vad"
    label = "Silero VAD (faster-whisper bundled)"
    inputs: list = []

    def available(self) -> bool:
        return importlib.util.find_spec("faster_whisper") is not None

    def config_schema(self) -> list[Field]:
        return [
            Field("chunk_size", "Chunk size (s)", "float", 30.0, min=5.0, max=30.0,
                  help="Max length of a merged chunk fed to Whisper (WhisperX uses 30)."),
            Field("vad_onset", "VAD threshold", "float", 0.5, min=0.1, max=0.9,
                  help="Speech probability threshold (whisperX vad_onset)."),
            Field("min_silence_ms", "Min silence gap (ms)", "int", 500, min=0, max=5000,
                  help="Space-between threshold — silence shorter than this won't split speech."),
            Field("min_speech_ms", "Min speech (ms)", "int", 250, min=0, max=5000),
            Field("speech_pad_ms", "Speech padding (ms)", "int", 30, min=0, max=1000),
        ]

    def run(self, ctx, media: dict, config: dict, inputs: dict) -> dict:
        import numpy as np
        from faster_whisper.audio import decode_audio
        from faster_whisper.vad import VadOptions, get_speech_timestamps

        ctx.report("decoding audio", 0.0)
        audio = np.asarray(decode_audio(media["path"], sampling_rate=SAMPLE_RATE), dtype=np.float32)
        duration = round(len(audio) / SAMPLE_RATE, 3)
        chunk_size = float(config.get("chunk_size", 30.0))

        ctx.report("running VAD", 0.3)
        options = VadOptions(
            threshold=float(config.get("vad_onset", 0.5)),
            min_speech_duration_ms=int(config.get("min_speech_ms", 250)),
            max_speech_duration_s=chunk_size,
            min_silence_duration_ms=int(config.get("min_silence_ms", 500)),
            speech_pad_ms=int(config.get("speech_pad_ms", 30)),
        )
        stamps = get_speech_timestamps(audio, options, sampling_rate=SAMPLE_RATE)
        regions = [(s["start"] / SAMPLE_RATE, s["end"] / SAMPLE_RATE) for s in stamps]

        merged = merge_chunks(regions, chunk_size) if regions else [{"start": 0.0, "end": duration, "segments": []}]
        items = [
            {"id": f"chunk-{i}", "type": "chunk", "idx": i,
             "start": round(m["start"], 3), "end": round(m["end"], 3),
             "regions": [[round(a, 3), round(b, 3)] for a, b in m["segments"]]}
            for i, m in enumerate(merged)
        ]
        ctx.report(f"{len(items)} chunks from {len(regions)} speech regions", 1.0)
        return {"kind": "chunks", "items": items, "duration": duration}


def builtin_engines() -> list:
    return [SileroVAD()]
