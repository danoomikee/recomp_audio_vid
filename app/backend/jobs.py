"""Background job worker + handler registry (Recomposer jobs.py model, simplified).

Lifecycle: queued -> running -> done/failed/cancelled. Handlers register via
`@handler(kind)`. `run_all(db)` drains the queue synchronously (used by tests and
single-shot runs); `start()` spawns a polling worker thread for the live app.
"""
from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timezone

from . import db as dbmod

HANDLERS: dict = {}


def handler(kind: str):
    def deco(fn):
        HANDLERS[kind] = fn
        return fn
    return deco


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class CancelledError(Exception):
    pass


class JobContext:
    def __init__(self, db, job_id: int):
        self.db = db
        self.job_id = job_id

    def report(self, detail: str | None = None, progress: float | None = None) -> None:
        sets, args = ["updated_at=?"], [_now()]
        if detail is not None:
            sets.append("detail=?"); args.append(detail)
        if progress is not None:
            sets.append("progress=?"); args.append(float(progress))
        args.append(self.job_id)
        self.db.execute(f"UPDATE jobs SET {', '.join(sets)} WHERE id=?", args)

    def check_cancel(self) -> None:
        row = self.db.execute("SELECT cancel_requested FROM jobs WHERE id=?", (self.job_id,)).fetchone()
        if row and row["cancel_requested"]:
            raise CancelledError()


def enqueue(db, kind: str, media_id=None, run_id=None, payload: dict | None = None, priority: int = 0) -> int:
    now = _now()
    cur = db.execute(
        "INSERT INTO jobs(kind, media_id, run_id, status, payload, priority, created_at, updated_at) "
        "VALUES(?,?,?,'queued',?,?,?,?)",
        (kind, media_id, run_id, json.dumps(payload or {}), priority, now, now),
    )
    return cur.lastrowid


def _claim_next(db):
    row = db.execute(
        "SELECT * FROM jobs WHERE status='queued' ORDER BY priority DESC, id ASC LIMIT 1"
    ).fetchone()
    if not row:
        return None
    db.execute("UPDATE jobs SET status='running', updated_at=? WHERE id=?", (_now(), row["id"]))
    return row


def _run_one(db, job) -> None:
    fn = HANDLERS.get(job["kind"])
    ctx = JobContext(db, job["id"])
    try:
        if fn is None:
            raise RuntimeError(f"no handler for job kind '{job['kind']}'")
        fn(ctx, db, job)
        db.execute("UPDATE jobs SET status='done', progress=1.0, updated_at=? WHERE id=?", (_now(), job["id"]))
    except CancelledError:
        db.execute("UPDATE jobs SET status='cancelled', updated_at=? WHERE id=?", (_now(), job["id"]))
    except Exception as exc:  # noqa: BLE001 - record failure, keep worker alive
        db.execute(
            "UPDATE jobs SET status='failed', error=?, updated_at=? WHERE id=?",
            (str(exc), _now(), job["id"]),
        )


def run_all(db) -> int:
    """Drain the queue synchronously. Returns the number of jobs processed."""
    count = 0
    while True:
        job = _claim_next(db)
        if not job:
            return count
        _run_one(db, job)
        count += 1


_worker: threading.Thread | None = None
_stop = threading.Event()


def _loop() -> None:
    db = dbmod.get_db()
    while not _stop.is_set():
        job = _claim_next(db)
        if job:
            _run_one(db, job)
        else:
            time.sleep(0.5)


def start() -> None:
    global _worker
    if _worker and _worker.is_alive():
        return
    _stop.clear()
    _worker = threading.Thread(target=_loop, name="ava-worker", daemon=True)
    _worker.start()


def stop() -> None:
    _stop.set()
