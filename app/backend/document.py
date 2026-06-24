"""The editable unified word document — transcript == edit decision list (roadmap §4.1-4.3).

Materialized from an align run as an ordered list of `word` and synthetic `gap` tokens that
tile the timeline. Editing is non-destructive: it toggles `ignored` / clamps gaps / edits
text+timing, never the source media. Playback and export are the *same* walk: take the
contiguous non-ignored runs and coalesce their `[start,end]` source ranges — that list IS
the EDL (Descript's actual mechanism).

The pure helpers (`build_tokens`, `compute_edl`, `ignore_fillers`, `clamp_gaps`) hold the
logic and are unit tested; the rest is SQLite persistence.
"""
from __future__ import annotations

from datetime import datetime, timezone

from . import cache

DEFAULT_FILLERS = ["um", "umm", "uh", "uhh", "er", "ah", "like", "you know",
                   "i mean", "actually", "basically", "literally", "sort of", "kind of"]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# --- pure logic ---------------------------------------------------------------------

def build_tokens(words: list[dict], duration: float | None = None, min_gap: float = 0.02) -> list[dict]:
    """Interleave word tokens with synthetic gap tokens covering inter-word silence."""
    tokens: list[dict] = []
    idx = 0
    prev_end = 0.0
    for w in words:
        s, e = w.get("start"), w.get("end")
        if s is not None and prev_end is not None and s - prev_end >= min_gap:
            tokens.append({"idx": idx, "kind": "gap", "word": None,
                           "start_s": round(prev_end, 3), "end_s": round(s, 3),
                           "score": None, "segment_id": w.get("segment_id")})
            idx += 1
        tokens.append({"idx": idx, "kind": "word", "word": w.get("word"),
                       "start_s": s, "end_s": e, "score": w.get("score"),
                       "segment_id": w.get("segment_id")})
        idx += 1
        if e is not None:
            prev_end = e
    if duration and prev_end is not None and duration - prev_end >= min_gap:
        tokens.append({"idx": idx, "kind": "gap", "word": None,
                       "start_s": round(prev_end, 3), "end_s": round(duration, 3),
                       "score": None, "segment_id": None})
    return tokens


def compute_edl(tokens: list[dict]) -> list[tuple]:
    """Walk non-ignored tokens in order, coalescing contiguous source ranges → the EDL."""
    ranges: list[list] = []
    for t in sorted(tokens, key=lambda x: x["idx"]):
        if t.get("ignored"):
            continue
        s, e = t.get("start_s"), t.get("end_s")
        if s is None or e is None or e <= s:
            continue
        if ranges and s <= ranges[-1][1] + 1e-6:
            ranges[-1][1] = max(ranges[-1][1], e)
        else:
            ranges.append([s, e])
    return [(round(s, 3), round(e, 3)) for s, e in ranges]


def _norm(word: str) -> str:
    return (word or "").lower().strip(" .,!?;:'\"")


def ignore_fillers(tokens: list[dict], fillers: list[str]) -> int:
    """Mark filler words ignored in place. Returns how many were matched."""
    fset = {_norm(w) for w in fillers}
    n = 0
    for t in tokens:
        if t.get("kind") == "word" and _norm(t.get("word")) in fset:
            t["ignored"] = 1
            t["edited"] = 1
            n += 1
    return n


def clamp_gaps(tokens: list[dict], max_gap: float) -> int:
    """Shorten gap tokens longer than max_gap (Descript 'shorten word gaps'). In place."""
    n = 0
    for t in tokens:
        if t.get("kind") == "gap" and t.get("start_s") is not None and t.get("end_s") is not None:
            if t["end_s"] - t["start_s"] > max_gap:
                t["end_s"] = round(t["start_s"] + max_gap, 3)
                t["edited"] = 1
                n += 1
    return n


# --- persistence --------------------------------------------------------------------

def _doc_id(db, media_id: int):
    row = db.execute("SELECT id FROM documents WHERE media_id=?", (media_id,)).fetchone()
    return row["id"] if row else None


def _duration(db, media_id: int):
    row = db.execute("SELECT duration FROM media WHERE id=?", (media_id,)).fetchone()
    if row and row["duration"]:
        return row["duration"]
    tr = cache.active_run(db, media_id, "transcribe")
    if tr:
        out = cache.get_output(db, tr["id"])
        if out and out.get("duration"):
            return out["duration"]
    return None


def build_document(db, media_id: int) -> int:
    run = cache.active_run(db, media_id, "align")
    if not run:
        raise ValueError("no active align run — run transcription + alignment first")
    out = cache.get_output(db, run["id"]) or {"items": []}
    tokens = build_tokens(out["items"], _duration(db, media_id))

    db.execute(
        "INSERT INTO documents(media_id, source_run_id, created_at) VALUES(?,?,?) "
        "ON CONFLICT(media_id) DO UPDATE SET source_run_id=excluded.source_run_id, created_at=excluded.created_at",
        (media_id, run["id"], _now()),
    )
    doc_id = _doc_id(db, media_id)
    db.execute("DELETE FROM tokens WHERE document_id=?", (doc_id,))
    for t in tokens:
        db.execute(
            "INSERT INTO tokens(document_id, idx, kind, word, start_s, end_s, score, segment_id) "
            "VALUES(?,?,?,?,?,?,?,?)",
            (doc_id, t["idx"], t["kind"], t["word"], t["start_s"], t["end_s"], t["score"], t["segment_id"]),
        )
    return doc_id


def get_document(db, media_id: int):
    doc = db.execute("SELECT * FROM documents WHERE media_id=?", (media_id,)).fetchone()
    if not doc:
        return None
    rows = db.execute("SELECT * FROM tokens WHERE document_id=? ORDER BY idx", (doc["id"],)).fetchall()
    tokens = [dict(r) for r in rows]
    return {"document": dict(doc), "tokens": tokens, "edl": compute_edl(tokens)}


def set_ignored(db, token_id: int, ignored: bool) -> None:
    db.execute("UPDATE tokens SET ignored=?, edited=1 WHERE id=?", (1 if ignored else 0, token_id))


def edit_token(db, token_id: int, fields: dict) -> None:
    allowed = {k: v for k, v in fields.items() if k in ("word", "start_s", "end_s")}
    if not allowed:
        return
    sets = ", ".join(f"{k}=?" for k in allowed) + ", edited=1"
    db.execute(f"UPDATE tokens SET {sets} WHERE id=?", (*allowed.values(), token_id))


def apply_fillers(db, media_id: int, fillers: list[str]) -> int:
    doc_id = _doc_id(db, media_id)
    if doc_id is None:
        raise ValueError("no document — build it first")
    fset = {_norm(w) for w in fillers}
    n = 0
    for r in db.execute("SELECT id, word FROM tokens WHERE document_id=? AND kind='word'", (doc_id,)).fetchall():
        if _norm(r["word"]) in fset:
            db.execute("UPDATE tokens SET ignored=1, edited=1 WHERE id=?", (r["id"],))
            n += 1
    return n


def apply_clamp_gaps(db, media_id: int, max_gap: float) -> int:
    doc_id = _doc_id(db, media_id)
    if doc_id is None:
        raise ValueError("no document — build it first")
    n = 0
    for r in db.execute(
        "SELECT id, start_s, end_s FROM tokens WHERE document_id=? AND kind='gap'", (doc_id,)
    ).fetchall():
        if r["start_s"] is not None and r["end_s"] is not None and r["end_s"] - r["start_s"] > max_gap:
            db.execute("UPDATE tokens SET end_s=?, edited=1 WHERE id=?", (round(r["start_s"] + max_gap, 3), r["id"]))
            n += 1
    return n


def document_edl(db, media_id: int) -> list[tuple]:
    doc_id = _doc_id(db, media_id)
    if doc_id is None:
        raise ValueError("no document — build it first")
    rows = db.execute("SELECT * FROM tokens WHERE document_id=? ORDER BY idx", (doc_id,)).fetchall()
    return compute_edl([dict(r) for r in rows])
