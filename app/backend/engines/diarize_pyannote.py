"""Speaker diarization — "who spoke when" (roadmap §B5, the audio half of Phase-4 fusion).

pyannote.audio's pretrained pipeline segments the audio into speaker turns. It's the standard
choice and runs on CPU (~2× real-time), but the pretrained pipeline is gated on Hugging Face:
accept the model terms and supply an access token (config `hf_token` or env `HUGGINGFACE_TOKEN`).

Emits raw diarization turns; the `fusion` step then stamps `tokens.speaker_id` and links each
speaker to the on-screen cast (face identities). Active-speaker lip-sync refinement (LR-ASD) is
a later enhancement layered on top of these turns.
"""
from __future__ import annotations

import importlib.util
import os

from .base import Field


def _has(mod: str) -> bool:
    try:
        return importlib.util.find_spec(mod) is not None
    except (ImportError, ValueError):
        return False


class DiarizePyannote:
    id = "pyannote"
    stage = "diarize"
    label = "pyannote speaker diarization"
    inputs: list = []

    def available(self) -> bool:
        return _has("pyannote.audio")

    def config_schema(self) -> list[Field]:
        return [
            Field("model", "Pipeline", "str", "pyannote/speaker-diarization-3.1",
                  help="Hugging Face pipeline id (gated — accept its terms first)."),
            Field("hf_token", "HF access token", "str", "",
                  help="Or set env HUGGINGFACE_TOKEN. Needed to download the gated pipeline."),
            Field("num_speakers", "Number of speakers", "int", 0, min=0, max=20,
                  help="0 = let the model decide; set if you know the count."),
            Field("min_speakers", "Min speakers", "int", 0, min=0, max=20),
            Field("max_speakers", "Max speakers", "int", 0, min=0, max=20),
        ]

    def run(self, ctx, media: dict, config: dict, inputs: dict) -> dict:
        from pyannote.audio import Pipeline

        token = (config.get("hf_token") or os.environ.get("HUGGINGFACE_TOKEN")
                 or os.environ.get("HF_TOKEN"))
        ctx.report("loading pyannote pipeline", 0.05)
        pipeline = Pipeline.from_pretrained(str(config.get("model")), use_auth_token=token)

        device = (ctx.settings or {}).get("device", "cpu")
        try:
            import torch
            pipeline.to(torch.device(device))
        except Exception:  # noqa: BLE001 - stay on CPU if device move fails
            pass

        kw = {}
        if int(config.get("num_speakers", 0)):
            kw["num_speakers"] = int(config["num_speakers"])
        if int(config.get("min_speakers", 0)):
            kw["min_speakers"] = int(config["min_speakers"])
        if int(config.get("max_speakers", 0)):
            kw["max_speakers"] = int(config["max_speakers"])

        ctx.report("diarizing", 0.2)
        diarization = pipeline(media["path"], **kw)

        items, labels, end = [], set(), 0.0
        for i, (seg, _, label) in enumerate(diarization.itertracks(yield_label=True)):
            items.append({"id": f"turn-{i}", "type": "turn", "speaker": label,
                          "start": round(seg.start, 3), "end": round(seg.end, 3)})
            labels.add(label)
            end = max(end, seg.end)
        ctx.report(f"{len(items)} turns, {len(labels)} speakers", 1.0)
        return {"kind": "diarization", "items": items,
                "speakers": sorted(labels), "duration": round(end, 3)}


def builtin_engines() -> list:
    return [DiarizePyannote()]
