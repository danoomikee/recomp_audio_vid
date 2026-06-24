"""FastAPI app — the Phase 0 spine API.

Surfaces the inspect / run / edit / regenerate loop the whole product is built on:
  - GET  /api/stages/schema                      what stages/engines/options exist
  - POST /api/media                              register a media item
  - POST /api/media/{id}/stages/{stage}/run      run (or regenerate) a stage
  - GET  /api/media/{id}/stages/{stage}          active run + inspected output
  - POST /api/runs/{run_id}/edit                 hand-correct an output item
"""
from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from . import cache, db as dbmod, document, export, jobs, langreg, registry, settings


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@asynccontextmanager
async def lifespan(app: FastAPI):
    dbmod.init_db()
    if not os.environ.get("AVA_NO_WORKER"):
        jobs.start()
    yield
    jobs.stop()


app = FastAPI(title="Audio-Visual Annotator", lifespan=lifespan)


# --- schema / settings --------------------------------------------------------------

@app.get("/api/health")
def health():
    return {"ok": True}


@app.get("/api/stages/schema")
def stages_schema():
    db = dbmod.get_db()
    return {
        "stages": registry.schema(),
        "settings": settings.all_settings(db),
        "align_models": langreg.list_models(db),
    }


# --- alignment language registry ----------------------------------------------------

class AlignModelBody(BaseModel):
    lang_code: str
    repo: str
    label: str | None = None


@app.get("/api/align-models")
def list_align_models():
    return langreg.list_models(dbmod.get_db())


@app.post("/api/align-models")
def add_align_model(body: AlignModelBody):
    db = dbmod.get_db()
    langreg.add_model(db, body.lang_code.strip(), body.repo.strip(), body.label)
    return langreg.list_models(db)


@app.delete("/api/align-models/{lang_code}")
def delete_align_model(lang_code: str):
    db = dbmod.get_db()
    langreg.remove_model(db, lang_code)
    return langreg.list_models(db)


@app.post("/api/align-models/{lang_code}/validate")
def validate_align_model(lang_code: str):
    """Load the model to confirm it's a working CTC checkpoint (downloads on first use)."""
    repo = langreg.get_repo(dbmod.get_db(), lang_code)
    if not repo:
        raise HTTPException(404, "no model registered for that language")
    ok, message = langreg.validate_repo(repo)
    return {"ok": ok, "message": message, "repo": repo}


class SettingsBody(BaseModel):
    updates: dict


@app.get("/api/settings")
def get_settings():
    return settings.all_settings(dbmod.get_db())


@app.post("/api/settings")
def set_settings(body: SettingsBody):
    return settings.set_many(dbmod.get_db(), body.updates)


# --- media --------------------------------------------------------------------------

class MediaBody(BaseModel):
    path: str
    title: str | None = None
    duration: float | None = None
    fps: float | None = None
    width: int | None = None
    height: int | None = None


def _media_dict(row) -> dict:
    return dict(row)


@app.post("/api/media")
def add_media(body: MediaBody):
    db = dbmod.get_db()
    cur = db.execute(
        "INSERT INTO media(path, title, duration, fps, width, height, status, created_at) "
        "VALUES(?,?,?,?,?,?, 'new', ?)",
        (body.path, body.title or body.path, body.duration, body.fps, body.width, body.height, _now()),
    )
    row = db.execute("SELECT * FROM media WHERE id=?", (cur.lastrowid,)).fetchone()
    return _media_dict(row)


@app.get("/api/media")
def list_media():
    db = dbmod.get_db()
    rows = db.execute("SELECT * FROM media ORDER BY id DESC").fetchall()
    return [_media_dict(r) for r in rows]


@app.get("/api/media/{media_id}")
def get_media(media_id: int):
    db = dbmod.get_db()
    row = db.execute("SELECT * FROM media WHERE id=?", (media_id,)).fetchone()
    if not row:
        raise HTTPException(404, "media not found")
    out = _media_dict(row)
    out["stages"] = {}
    for stage in registry.stages():
        run = cache.active_run(db, media_id, stage)
        out["stages"][stage] = _run_dict(run) if run else None
    return out


# --- stage runs ---------------------------------------------------------------------

class RunBody(BaseModel):
    engine: str
    config: dict | None = None
    force: bool = False


def _run_dict(run) -> dict:
    d = dict(run)
    d["config"] = json.loads(d.pop("config_json"))
    return d


@app.post("/api/media/{media_id}/stages/{stage}/run")
def run_stage(media_id: int, stage: str, body: RunBody):
    db = dbmod.get_db()
    if not db.execute("SELECT 1 FROM media WHERE id=?", (media_id,)).fetchone():
        raise HTTPException(404, "media not found")
    if body.engine not in registry.engines(stage):
        raise HTTPException(400, f"no engine '{body.engine}' for stage '{stage}'")
    try:
        run_id, status = cache.request_run(db, media_id, stage, body.engine, body.config, body.force)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    return {"run_id": run_id, "status": status}


@app.get("/api/media/{media_id}/stages/{stage}")
def get_stage(media_id: int, stage: str):
    db = dbmod.get_db()
    run = cache.active_run(db, media_id, stage)
    runs = db.execute(
        "SELECT * FROM stage_runs WHERE media_id=? AND stage=? ORDER BY id DESC",
        (media_id, stage),
    ).fetchall()
    return {
        "active_run": _run_dict(run) if run else None,
        "output": cache.inspected_output(db, run) if run else None,
        "runs": [_run_dict(r) for r in runs],
    }


@app.get("/api/runs/{run_id}")
def get_run(run_id: int):
    db = dbmod.get_db()
    run = db.execute("SELECT * FROM stage_runs WHERE id=?", (run_id,)).fetchone()
    if not run:
        raise HTTPException(404, "run not found")
    return {"run": _run_dict(run), "output": cache.inspected_output(db, run)}


class EditBody(BaseModel):
    entity_type: str
    entity_key: str
    field: str
    value: object


@app.post("/api/runs/{run_id}/edit")
def edit_run(run_id: int, body: EditBody):
    db = dbmod.get_db()
    run = db.execute("SELECT * FROM stage_runs WHERE id=?", (run_id,)).fetchone()
    if not run:
        raise HTTPException(404, "run not found")
    cache.add_override(db, run["media_id"], run["stage"], body.entity_type, body.entity_key, body.field, body.value)
    return {"run": _run_dict(run), "output": cache.inspected_output(db, run)}


# --- editor document (transcript == EDL) --------------------------------------------

class IgnoreBody(BaseModel):
    ignored: bool


class TokenEditBody(BaseModel):
    word: str | None = None
    start_s: float | None = None
    end_s: float | None = None


class FillerBody(BaseModel):
    words: list[str] | None = None


class ClampBody(BaseModel):
    max_gap_s: float = 0.3


def _require_doc(media_id: int):
    db = dbmod.get_db()
    doc = document.get_document(db, media_id)
    if doc is None:
        raise HTTPException(404, "no document — build it first")
    return db, doc


@app.post("/api/media/{media_id}/document/build")
def build_document(media_id: int):
    db = dbmod.get_db()
    try:
        document.build_document(db, media_id)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    return document.get_document(db, media_id)


@app.get("/api/media/{media_id}/document")
def get_document(media_id: int):
    _, doc = _require_doc(media_id)
    return doc


@app.get("/api/media/{media_id}/document/edl")
def get_edl(media_id: int):
    db, _ = _require_doc(media_id)
    return {"edl": document.document_edl(db, media_id)}


@app.post("/api/media/{media_id}/document/tokens/{token_id}/ignore")
def ignore_token(media_id: int, token_id: int, body: IgnoreBody):
    db, _ = _require_doc(media_id)
    document.set_ignored(db, token_id, body.ignored)
    return {"edl": document.document_edl(db, media_id)}


@app.patch("/api/media/{media_id}/document/tokens/{token_id}")
def patch_token(media_id: int, token_id: int, body: TokenEditBody):
    db, _ = _require_doc(media_id)
    document.edit_token(db, token_id, body.model_dump(exclude_none=True))
    return {"ok": True}


@app.post("/api/media/{media_id}/document/fillers")
def remove_fillers(media_id: int, body: FillerBody):
    db, _ = _require_doc(media_id)
    n = document.apply_fillers(db, media_id, body.words or document.DEFAULT_FILLERS)
    return {"ignored": n, "edl": document.document_edl(db, media_id)}


@app.post("/api/media/{media_id}/document/clamp-gaps")
def clamp_gaps(media_id: int, body: ClampBody):
    db, _ = _require_doc(media_id)
    n = document.apply_clamp_gaps(db, media_id, body.max_gap_s)
    return {"clamped": n, "edl": document.document_edl(db, media_id)}


class ExportBody(BaseModel):
    out_path: str | None = None


@app.post("/api/media/{media_id}/export")
def export_media(media_id: int, body: ExportBody):
    db, _ = _require_doc(media_id)
    job_id = jobs.enqueue(db, "export", media_id=media_id, payload={"out_path": body.out_path})
    return {"job_id": job_id}


# --- jobs ---------------------------------------------------------------------------

@app.get("/api/jobs")
def list_jobs():
    db = dbmod.get_db()
    rows = db.execute("SELECT * FROM jobs ORDER BY id DESC LIMIT 100").fetchall()
    return [dict(r) for r in rows]


@app.post("/api/jobs/run")
def drain_jobs():
    """Synchronously drain the queue. Convenience for tests / no-worker mode."""
    return {"processed": jobs.run_all(dbmod.get_db())}
