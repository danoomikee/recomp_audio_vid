"""Stage / engine registry — the declarative source for the Stage Inspector.

`schema()` is what the frontend reads to render, per stage, the list of engines and
each engine's config fields (roadmap §3.1). Engines self-describe their upstream
dependencies via `engine.inputs`.
"""
from __future__ import annotations

from .engines import (
    align_whisperx,
    diarize_pyannote,
    face_insightface,
    fakes,
    person_yolo,
    scene_clip,
    scene_histogram,
    scene_places365,
    shot_pyscenedetect,
    subtitle_import,
    transcribe_fasterwhisper,
    vad_silero,
)
from .engines.base import Engine

# stage -> { engine_id -> Engine }
_STAGES: dict[str, dict[str, Engine]] = {}


def register(engine: Engine) -> None:
    _STAGES.setdefault(engine.stage, {})[engine.id] = engine


def load_builtin() -> None:
    for module in (fakes, vad_silero, transcribe_fasterwhisper, subtitle_import,
                   align_whisperx, shot_pyscenedetect, scene_histogram, scene_clip,
                   scene_places365, person_yolo, face_insightface, diarize_pyannote):
        for engine in module.builtin_engines():
            register(engine)


def stages() -> list[str]:
    return sorted(_STAGES)


def engines(stage: str) -> dict:
    return _STAGES.get(stage, {})


def get_engine(stage: str, engine_id: str) -> Engine:
    try:
        return _STAGES[stage][engine_id]
    except KeyError as exc:
        raise KeyError(f"no engine '{engine_id}' for stage '{stage}'") from exc


def schema() -> dict:
    """{stage: {"engines": {engine_id: {label, available, inputs, config:[fields]}}}}

    `inputs` is per-engine because engines under one stage can have different upstream
    dependencies (e.g. faster-whisper needs 'vad'; subtitle-import needs nothing).
    """
    out: dict = {}
    for stage, engs in _STAGES.items():
        out[stage] = {
            "engines": {
                eid: {
                    "label": e.label,
                    "available": getattr(e, "available", lambda: True)(),
                    "inputs": list(getattr(e, "inputs", [])),
                    "config": [f.as_dict() for f in e.config_schema()],
                }
                for eid, e in engs.items()
            },
        }
    return out


# Populate on import so the API and tests see the builtin engines.
load_builtin()
