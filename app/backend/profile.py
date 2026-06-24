"""The character profiler — the cast list (roadmap §5, stage C5).

Built from the active `face` run the way `document.py` is built from the `align` run: it
aggregates face tracks by cast identity into an editable, queryable table — one character per
identity, each with a gender (confidence-weighted vote over its tracks), a presence timeline
(coalesced on-screen spans), total screen time, and a representative track for a thumbnail.

This is the data backbone of the owner's first-class inspect/correct review UI (the CVAT-style
screen comes later): rename a character, override a gender, merge two identities the clusterer
split, or reassign a single track to a different person. Speaking spans are stamped later by
Phase 4 audio↔video fusion (the `tokens.speaker_id` link); here we own presence only.

Pure aggregation (`aggregate_characters`) is unit-tested; the rest is SQLite persistence.
Rebuilding wipes manual edits (regenerate-forgets-edits, matching the document model).
"""
from __future__ import annotations

from datetime import datetime, timezone

from . import cache
from .engines.video_core import coalesce_spans, total_span, weighted_vote


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# --- pure aggregation ---------------------------------------------------------------

def aggregate_characters(face_items: list[dict]) -> list[dict]:
    """Group face tracks by `identity_id` into character records, ordered by screen time.

    Each record: `{identity_key, label, gender, gender_conf, review, n_tracks,
    screen_time_s, thumb_track_id, spans:[{start,end,shot_idx,source_track_id}]}`.
    `label` defaults to "Person N" by prominence (most on-screen first).
    """
    groups: dict = {}
    for it in face_items:
        groups.setdefault(it["identity_id"], []).append(it)

    records = []
    for identity, tracks in groups.items():
        spans = [{"start": t["start"], "end": t["end"], "shot_idx": t.get("shot_idx"),
                  "source_track_id": t.get("person_track_id") or t.get("id")}
                 for t in tracks]
        screen_time = total_span([(s["start"], s["end"]) for s in spans])
        gender, gconf = weighted_vote([(t.get("gender"), t.get("gender_conf", 1.0)) for t in tracks])
        longest = max(tracks, key=lambda t: (t["end"] - t["start"]))
        records.append({
            "identity_key": identity,
            "gender": gender or "unknown",
            "gender_conf": round(gconf, 4),
            "review": any(t.get("review") for t in tracks),
            "n_tracks": len(tracks),
            "screen_time_s": screen_time,
            "thumb_track_id": longest.get("id"),
            "spans": sorted(spans, key=lambda s: s["start"]),
        })

    records.sort(key=lambda r: r["screen_time_s"], reverse=True)
    for i, r in enumerate(records, start=1):
        r["label"] = f"Person {i}"
    return records


def presence_timeline(spans: list[dict]) -> list[tuple]:
    """Coalesced on-screen spans for one character (overlaps merged once)."""
    return coalesce_spans([(s["start_s"], s["end_s"]) for s in spans])


# --- persistence --------------------------------------------------------------------

def build_profile(db, media_id: int) -> int:
    """Materialize the cast list from the active face run. Returns the character count."""
    run = cache.active_run(db, media_id, "face")
    if not run:
        raise ValueError("no active face run — run the face stage first")
    out = cache.get_output(db, run["id"]) or {"items": []}
    records = aggregate_characters(out["items"])

    db.execute("DELETE FROM characters WHERE media_id=?", (media_id,))  # regenerate-forgets-edits
    for r in records:
        cur = db.execute(
            "INSERT INTO characters(media_id, source_run_id, identity_key, label, gender, "
            "gender_source, n_tracks, screen_time_s, thumb_track_id, review, created_at) "
            "VALUES(?,?,?,?,?, 'auto', ?,?,?,?,?)",
            (media_id, run["id"], r["identity_key"], r["label"], r["gender"],
             r["n_tracks"], r["screen_time_s"], r["thumb_track_id"], 1 if r["review"] else 0, _now()),
        )
        cid = cur.lastrowid
        for s in r["spans"]:
            db.execute(
                "INSERT INTO character_spans(character_id, start_s, end_s, shot_idx, source_track_id) "
                "VALUES(?,?,?,?,?)",
                (cid, s["start"], s["end"], s.get("shot_idx"), s.get("source_track_id")),
            )
    return len(records)


def _spans(db, character_id: int) -> list[dict]:
    rows = db.execute(
        "SELECT * FROM character_spans WHERE character_id=? ORDER BY start_s", (character_id,)
    ).fetchall()
    return [dict(r) for r in rows]


def get_profile(db, media_id: int):
    rows = db.execute(
        "SELECT * FROM characters WHERE media_id=? ORDER BY screen_time_s DESC, id", (media_id,)
    ).fetchall()
    if not rows:
        return None
    characters = []
    for r in rows:
        spans = _spans(db, r["id"])
        characters.append({**dict(r), "spans": spans,
                           "timeline": presence_timeline(spans)})
    return {"media_id": media_id, "characters": characters}


def _recompute(db, character_id: int) -> None:
    spans = _spans(db, character_id)
    db.execute(
        "UPDATE characters SET n_tracks=?, screen_time_s=? WHERE id=?",
        (len({s["source_track_id"] for s in spans}),
         total_span([(s["start_s"], s["end_s"]) for s in spans]), character_id),
    )


def set_label(db, character_id: int, label: str) -> None:
    db.execute("UPDATE characters SET label=?, edited=1 WHERE id=?", (label, character_id))


def set_gender(db, character_id: int, gender: str) -> None:
    db.execute(
        "UPDATE characters SET gender=?, gender_source='manual', edited=1 WHERE id=?",
        (gender, character_id),
    )


def merge_characters(db, keep_id: int, drop_id: int) -> None:
    """Fold `drop_id` into `keep_id` (the clusterer split one person in two)."""
    db.execute("UPDATE character_spans SET character_id=? WHERE character_id=?", (keep_id, drop_id))
    db.execute("UPDATE characters SET edited=1, review=0 WHERE id=?", (keep_id,))
    db.execute("DELETE FROM characters WHERE id=?", (drop_id,))
    _recompute(db, keep_id)


def reassign_track(db, source_track_id: str, target_character_id: int) -> None:
    """Move every span of a person/face track to another character (CVAT-style fix)."""
    affected = [r["character_id"] for r in db.execute(
        "SELECT DISTINCT character_id FROM character_spans WHERE source_track_id=?",
        (source_track_id,)).fetchall()]
    db.execute("UPDATE character_spans SET character_id=? WHERE source_track_id=?",
               (target_character_id, source_track_id))
    db.execute("UPDATE characters SET edited=1 WHERE id=?", (target_character_id,))
    for cid in set(affected) | {target_character_id}:
        _recompute(db, cid)
