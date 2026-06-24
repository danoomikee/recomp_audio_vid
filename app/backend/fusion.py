"""Audio↔video fusion — the join that completes the backend (roadmap §A4/§B5, Phase 4).

The audio side (transcript) and video side (scenes + cast) are computed independently; fusion
stamps the unified token model with both:
  - `scene_id`  — which scene covers each token's time (drives cut-aware export later),
  - `speaker_id`— which diarization speaker said each word,
and then links each speaker to the on-screen cast by temporal co-occurrence (the face identity
most present while that speaker talks), with an `onscreen_ratio` that flags off-screen/narrator
voices. Result: a speaker- and scene-labelled transcript, and a cast list whose speaking
dimension is filled in.

Pure assignment/correlation helpers are unit-tested; the rest is SQLite persistence. Like the
document and profiler, a rebuild starts fresh (regenerate-forgets-edits). Active-speaker
lip-sync refinement (LR-ASD) would layer on top of `correlate_speakers_to_identities`.
"""
from __future__ import annotations

from datetime import datetime, timezone

from . import cache, document, profile


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# --- pure logic ---------------------------------------------------------------------

def _overlap(a0, a1, b0, b1) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def assign_speakers_to_tokens(word_tokens, turns) -> dict:
    """Map each word token id → the diarization speaker whose turn overlaps it most.

    Tokens with no overlapping turn are omitted (→ left NULL). `turns` = [{speaker,start,end}].
    """
    out = {}
    for t in word_tokens:
        s, e = t.get("start_s"), t.get("end_s")
        if s is None or e is None:
            continue
        best, best_ov = None, 0.0
        for turn in turns:
            ov = _overlap(s, e, turn["start"], turn["end"])
            if ov > best_ov:
                best_ov, best = ov, turn["speaker"]
        if best is not None:
            out[t["id"]] = best
    return out


def assign_scenes_to_tokens(tokens, scenes) -> dict:
    """Map each token id → the scene idx covering its midpoint (last scene wins ties)."""
    out = {}
    for t in tokens:
        s, e = t.get("start_s"), t.get("end_s")
        if s is None or e is None:
            continue
        mid = (s + e) / 2.0
        for sc in scenes:
            if sc["start"] <= mid < sc["end"]:
                out[t["id"]] = sc["idx"]
                break
        else:
            if scenes and mid >= scenes[-1]["end"]:
                out[t["id"]] = scenes[-1]["idx"]
    return out


def correlate_speakers_to_identities(turns, face_items) -> dict:
    """Link each speaker to the face identity most on-screen while they speak.

    Returns `{speaker: {identity_id, speaking_time, onscreen_ratio, n_turns}}`. `onscreen_ratio`
    is the share of the speaker's talk time during which the linked identity is on screen — low
    values flag an off-screen/narrator voice.
    """
    by_identity: dict = {}
    for f in face_items:
        by_identity.setdefault(f["identity_id"], []).append((f["start"], f["end"]))
    by_speaker: dict = {}
    for t in turns:
        by_speaker.setdefault(t["speaker"], []).append((t["start"], t["end"]))

    result = {}
    for spk, spans in by_speaker.items():
        speaking = sum(e - s for s, e in spans)
        best_id, best_ov = None, 0.0
        for idn, fspans in by_identity.items():
            ov = sum(_overlap(s, e, fs, fe) for s, e in spans for fs, fe in fspans)
            if ov > best_ov:
                best_ov, best_id = ov, idn
        result[spk] = {
            "identity_id": best_id,
            "speaking_time": round(speaking, 3),
            "onscreen_ratio": round(best_ov / speaking, 3) if speaking > 0 else 0.0,
            "n_turns": len(spans),
        }
    return result


# --- persistence --------------------------------------------------------------------

def _active_items(db, media_id, stage):
    run = cache.active_run(db, media_id, stage)
    if not run:
        return []
    return (cache.get_output(db, run["id"]) or {}).get("items", [])


def build_fusion(db, media_id: int) -> dict:
    """Stamp tokens with scene_id + speaker_id and link speakers to the cast. Returns a summary.

    Degrades gracefully: stamps whatever upstream stages are available (scene / diarize / face).
    Requires the transcript document to exist (tokens are what we stamp).
    """
    doc = document.get_document(db, media_id)
    if doc is None:
        raise ValueError("no transcript document — build it first")
    tokens = doc["tokens"]
    words = [t for t in tokens if t["kind"] == "word"]

    scenes = _active_items(db, media_id, "scene")
    turns = _active_items(db, media_id, "diarize")
    faces = _active_items(db, media_id, "face")

    scene_map = assign_scenes_to_tokens(tokens, scenes)
    speaker_map = assign_speakers_to_tokens(words, turns)
    for t in tokens:
        db.execute("UPDATE tokens SET scene_id=?, speaker_id=? WHERE id=?",
                   (scene_map.get(t["id"]), speaker_map.get(t["id"]), t["id"]))

    corr = correlate_speakers_to_identities(turns, faces)
    prof = profile.get_profile(db, media_id) or {"characters": []}
    char_by_identity = {c["identity_key"]: c for c in prof["characters"]}

    db.execute("DELETE FROM speakers WHERE media_id=?", (media_id,))  # regenerate-forgets-edits
    for spk, info in sorted(corr.items()):
        ch = char_by_identity.get(info["identity_id"])
        db.execute(
            "INSERT INTO speakers(media_id, speaker_label, identity_key, character_id, "
            "character_label, speaking_time_s, n_turns, onscreen_ratio, created_at) "
            "VALUES(?,?,?,?,?,?,?,?,?)",
            (media_id, spk, info["identity_id"], ch["id"] if ch else None,
             ch["label"] if ch else None, info["speaking_time"], info["n_turns"],
             info["onscreen_ratio"], _now()),
        )

    return get_fusion(db, media_id)


def get_fusion(db, media_id: int):
    rows = db.execute(
        "SELECT * FROM speakers WHERE media_id=? ORDER BY speaking_time_s DESC", (media_id,)
    ).fetchall()
    doc = document.get_document(db, media_id)  # re-read so post-stamp counts are accurate
    n_scene = n_spk = 0
    if doc:
        n_scene = sum(1 for t in doc["tokens"] if t.get("scene_id") is not None)
        n_spk = sum(1 for t in doc["tokens"] if t["kind"] == "word" and t.get("speaker_id"))
    return {
        "media_id": media_id,
        "speakers": [dict(r) for r in rows],
        "tokens_with_scene": n_scene,
        "tokens_with_speaker": n_spk,
    }
