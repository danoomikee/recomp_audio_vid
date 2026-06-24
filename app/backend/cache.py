"""Stage runs, config-hash caching, provenance/overrides, and the 'stage' job handler.

This is the heart of the spine (roadmap §3.2/§3.3):
  - run a stage with a chosen engine + config; identical (engine, config, inputs)
    re-uses the cached run instead of recomputing;
  - the active run per (media, stage) is what downstream stages and the editor read;
  - manual edits are stored as overrides and layered on top for inspection;
  - regenerating a stage discards that stage's manual edits (regenerate-forgets-edits).
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

from . import jobs, registry, settings
from .engines.base import coerce


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# --- config normalization + hashing -------------------------------------------------

def normalize_config(stage: str, engine_id: str, config: dict | None) -> dict:
    engine = registry.get_engine(stage, engine_id)
    config = config or {}
    norm = {}
    for f in engine.config_schema():
        norm[f.key] = coerce(f, config.get(f.key))
    return dict(sorted(norm.items()))


def config_hash(engine_id: str, norm_config: dict, input_run_ids: list[int]) -> str:
    blob = json.dumps(
        {"engine": engine_id, "config": norm_config, "inputs": sorted(input_run_ids)},
        sort_keys=True,
    )
    return hashlib.sha256(blob.encode()).hexdigest()


# --- run + artifact storage ---------------------------------------------------------

def active_run(db, media_id: int, stage: str):
    return db.execute(
        "SELECT * FROM stage_runs WHERE media_id=? AND stage=? AND is_active=1",
        (media_id, stage),
    ).fetchone()


def get_output(db, run_id: int) -> dict | None:
    row = db.execute("SELECT data_json FROM artifacts WHERE run_id=?", (run_id,)).fetchone()
    return json.loads(row["data_json"]) if row else None


def gather_inputs(db, media_id: int, input_stages: list[str]):
    inputs, run_ids = {}, []
    for st in input_stages:
        run = active_run(db, media_id, st)
        if not run:
            raise ValueError(f"missing required input stage '{st}' (run it first)")
        out = get_output(db, run["id"])
        if out is None:
            raise ValueError(f"input stage '{st}' has no output yet")
        inputs[st] = out
        run_ids.append(run["id"])
    return inputs, run_ids


def set_active(db, run_id: int) -> None:
    run = db.execute("SELECT media_id, stage FROM stage_runs WHERE id=?", (run_id,)).fetchone()
    db.execute(
        "UPDATE stage_runs SET is_active=0 WHERE media_id=? AND stage=?",
        (run["media_id"], run["stage"]),
    )
    db.execute("UPDATE stage_runs SET is_active=1 WHERE id=?", (run_id,))


def request_run(db, media_id: int, stage: str, engine_id: str, config: dict | None, force: bool = False):
    """Resolve cache and either reuse an existing run or enqueue a job to compute one.

    Returns (run_id, status) where status is 'cached' or 'queued'.
    """
    engine = registry.get_engine(stage, engine_id)
    norm = normalize_config(stage, engine_id, config)
    _, input_run_ids = gather_inputs(db, media_id, list(getattr(engine, "inputs", [])))
    chash = config_hash(engine_id, norm, input_run_ids)

    existing = db.execute(
        "SELECT * FROM stage_runs WHERE media_id=? AND stage=? AND config_hash=?",
        (media_id, stage, chash),
    ).fetchone()
    if existing and existing["status"] == "done" and not force:
        set_active(db, existing["id"])
        return existing["id"], "cached"

    if existing:
        run_id = existing["id"]
        db.execute(
            "UPDATE stage_runs SET status='pending', engine=?, config_json=? WHERE id=?",
            (engine_id, json.dumps(norm), run_id),
        )
    else:
        cur = db.execute(
            "INSERT INTO stage_runs(media_id, stage, engine, config_json, config_hash, "
            "input_hash, status, created_at) VALUES(?,?,?,?,?,?, 'pending', ?)",
            (media_id, stage, engine_id, json.dumps(norm), chash,
             json.dumps(sorted(input_run_ids)), _now()),
        )
        run_id = cur.lastrowid

    jobs.enqueue(db, "stage", media_id=media_id, run_id=run_id, payload={"run_id": run_id})
    return run_id, "queued"


# --- overrides (provenance) ---------------------------------------------------------

def add_override(db, media_id: int, stage: str, entity_type: str, entity_key: str, field: str, value) -> None:
    db.execute(
        "INSERT INTO overrides(media_id, stage, entity_type, entity_key, field, value_json, "
        "source, created_at) VALUES(?,?,?,?,?,?, 'manual', ?) "
        "ON CONFLICT(media_id, stage, entity_type, entity_key, field) "
        "DO UPDATE SET value_json=excluded.value_json, created_at=excluded.created_at",
        (media_id, stage, entity_type, entity_key, field, json.dumps(value), _now()),
    )


def overrides_for(db, media_id: int, stage: str) -> list:
    rows = db.execute(
        "SELECT entity_key, field, value_json FROM overrides WHERE media_id=? AND stage=?",
        (media_id, stage),
    ).fetchall()
    return [{"entity_key": r["entity_key"], "field": r["field"], "value": json.loads(r["value_json"])} for r in rows]


def clear_overrides(db, media_id: int, stage: str) -> None:
    db.execute("DELETE FROM overrides WHERE media_id=? AND stage=?", (media_id, stage))


def apply_overrides(output: dict | None, overrides: list) -> dict | None:
    """Layer manual edits onto a machine output, tagging each item's `_source` per field."""
    if output is None:
        return None
    by_key: dict = {}
    for o in overrides:
        by_key.setdefault(o["entity_key"], {})[o["field"]] = o["value"]
    items = []
    for it in output.get("items", []):
        it = dict(it)
        src = {}
        for field, value in by_key.get(it.get("id"), {}).items():
            it[field] = value
            src[field] = "manual"
        it["_source"] = src
        items.append(it)
    return {**output, "items": items}


def inspected_output(db, run) -> dict | None:
    out = get_output(db, run["id"])
    overrides = overrides_for(db, run["media_id"], run["stage"])
    return apply_overrides(out, overrides)


# --- the job handler ----------------------------------------------------------------

@jobs.handler("stage")
def _run_stage_job(ctx, db, job) -> None:
    run = db.execute("SELECT * FROM stage_runs WHERE id=?", (job["run_id"],)).fetchone()
    if not run:
        raise RuntimeError(f"stage_run {job['run_id']} vanished")
    media = db.execute("SELECT * FROM media WHERE id=?", (run["media_id"],)).fetchone()
    engine = registry.get_engine(run["stage"], run["engine"])
    config = json.loads(run["config_json"])

    inputs, _ = gather_inputs(db, run["media_id"], list(getattr(engine, "inputs", [])))
    db.execute("UPDATE stage_runs SET status='running', error=NULL WHERE id=?", (run["id"],))
    # Engines read device/compute defaults from ctx.settings and the language registry
    # (and any other DB-backed config) from ctx.db.
    ctx.settings = settings.all_settings(db)
    try:
        output = engine.run(ctx, dict(media), config, inputs)
    except Exception as exc:
        db.execute("UPDATE stage_runs SET status='failed', error=? WHERE id=?", (str(exc), run["id"]))
        raise

    db.execute("DELETE FROM artifacts WHERE run_id=?", (run["id"],))
    db.execute(
        "INSERT INTO artifacts(run_id, kind, data_json) VALUES(?,?,?)",
        (run["id"], output.get("kind", run["stage"]), json.dumps(output)),
    )
    db.execute("UPDATE stage_runs SET status='done' WHERE id=?", (run["id"],))
    set_active(db, run["id"])
    # regenerate-forgets-edits: a fresh computation drops this stage's manual edits.
    clear_overrides(db, run["media_id"], run["stage"])
