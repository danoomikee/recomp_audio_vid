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


class _FakeScenes:
    """Groups shots into scenes by a fixed run length (no frame decode).

    Stand-in for the histogram/CLIP scene grouper so downstream + the spine are testable.
    """

    id = "fake-scenes"
    stage = "scene"
    label = "Fake scenes (fixed grouping)"
    inputs = ["shot"]

    def config_schema(self) -> list[Field]:
        return [Field("shots_per_scene", "Shots per scene", "int", 2, min=1, max=20)]

    def run(self, ctx, media: dict, config: dict, inputs: dict) -> dict:
        shots = inputs["shot"]["items"]
        per = max(1, int(config.get("shots_per_scene", 2)))
        items = []
        for new_idx, base in enumerate(range(0, len(shots), per)):
            group = shots[base:base + per]
            items.append({"id": f"scene-{new_idx}", "type": "scene", "idx": new_idx,
                          "start": group[0]["start"], "end": group[-1]["end"],
                          "shots": [s["idx"] for s in group], "n_shots": len(group)})
        ctx.report(f"{len(items)} scenes", 1.0)
        return {"kind": "scenes", "items": items, "duration": inputs["shot"].get("duration")}


class _FakePerson:
    """One person track per shot; the speaker alternates left/right by shot parity.

    Simulates a two-person podcast cutting between two cameras — exactly the case the
    scene/character logic must handle. Left box -> person A, right box -> person B.
    """

    id = "fake-person"
    stage = "person"
    label = "Fake person tracks (alternating speaker)"
    inputs = ["shot"]

    def config_schema(self) -> list[Field]:
        return []

    def run(self, ctx, media: dict, config: dict, inputs: dict) -> dict:
        shots = inputs["shot"]["items"]
        items = []
        for sh in shots:
            left = sh["idx"] % 2 == 0
            box = [0.0, 0.0, 50.0, 100.0] if left else [50.0, 0.0, 100.0, 100.0]
            frames = [{"t": sh["start"], "box": box, "conf": 0.9},
                      {"t": sh["end"], "box": box, "conf": 0.9}]
            items.append({"id": f"person-{sh['idx']}-0", "type": "person_track", "track_id": 0,
                          "shot_idx": sh["idx"], "start": sh["start"], "end": sh["end"],
                          "n": 2, "box": box, "frames": frames})
        ctx.report(f"{len(items)} person tracks", 1.0)
        return {"kind": "person_tracks", "items": items,
                "duration": inputs["shot"].get("duration"), "fps": 25.0}


class _FakeFace:
    """A face track per person track; identity + gender keyed off the body-box side.

    Left box -> identity 'id-0' (female), right box -> 'id-1' (male). Gives the character
    profiler a deterministic two-person cast with known presence spans.
    """

    id = "fake-face"
    stage = "face"
    label = "Fake face tracks (deterministic cast)"
    inputs = ["person", "shot"]

    def config_schema(self) -> list[Field]:
        return []

    def run(self, ctx, media: dict, config: dict, inputs: dict) -> dict:
        persons = inputs["person"]["items"]
        items, identities = [], {}
        for p in persons:
            cx = (p["box"][0] + p["box"][2]) / 2.0
            if cx < 50.0:
                identity, gender, emb = "id-0", "female", [1.0, 0.0]
            else:
                identity, gender, emb = "id-1", "male", [0.0, 1.0]
            items.append({"id": f"face-{p['id']}", "type": "face_track",
                          "person_track_id": p["id"], "shot_idx": p["shot_idx"],
                          "start": p["start"], "end": p["end"], "box": p["box"],
                          "identity_id": identity, "gender": gender, "gender_conf": 1.0,
                          "age": 30, "n_faces": 2, "review": False, "embedding": emb})
            idn = identities.setdefault(identity, {"identity_id": identity, "n_tracks": 0,
                                                   "gender": gender, "gender_conf": 1.0,
                                                   "review": False})
            idn["n_tracks"] += 1
        ctx.report(f"{len(items)} face tracks, {len(identities)} identities", 1.0)
        return {"kind": "face_tracks", "items": items,
                "identities": list(identities.values()),
                "duration": inputs["person"].get("duration")}


class _FakeDiarize:
    """Alternating two-speaker turns of fixed length (no audio analysis).

    Stand-in for pyannote so fusion (token stamping + speaker↔cast linking) is testable. With
    turn_len matching the fake shot length, SPEAKER_00 lines up with the even-shot speaker and
    SPEAKER_01 with the odd-shot speaker — exactly the two-person podcast the cast fakes model.
    """

    id = "fake-diarize"
    stage = "diarize"
    label = "Fake diarization (alternating turns)"
    inputs: list = []

    def config_schema(self) -> list[Field]:
        return [
            Field("turn_len", "Turn length (s)", "float", 3.0, min=0.5, max=60.0),
            Field("n_speakers", "Speakers", "int", 2, min=1, max=8),
        ]

    def run(self, ctx, media: dict, config: dict, inputs: dict) -> dict:
        duration = float(media.get("duration") or 30.0)
        turn_len = max(0.5, float(config.get("turn_len", 3.0)))
        n_spk = max(1, int(config.get("n_speakers", 2)))
        items, t, i = [], 0.0, 0
        while t < duration - 1e-6:
            end = min(t + turn_len, duration)
            items.append({"id": f"turn-{i}", "type": "turn", "speaker": f"SPEAKER_{i % n_spk:02d}",
                          "start": round(t, 3), "end": round(end, 3)})
            t, i = end, i + 1
        labels = sorted({it["speaker"] for it in items})
        ctx.report(f"{len(items)} turns, {len(labels)} speakers", 1.0)
        return {"kind": "diarization", "items": items, "speakers": labels, "duration": round(duration, 3)}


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
        _FakeScenes(),
        _FakePerson(),
        _FakeFace(),
        _FakeDiarize(),
    ]
