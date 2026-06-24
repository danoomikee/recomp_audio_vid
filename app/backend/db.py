"""SQLite connection, schema, and append-only migrations.

Mirrors Recomposer's db.py conventions: a thread-local connection, WAL mode, and a
`PRAGMA user_version`-tracked migration list. Phase 0 ships only the generic spine
tables (media, stage_runs, artifacts, overrides, jobs, app_settings). Per-stage typed
tables (segments, tokens, shots, characters, ...) are added later as append-only
migrations when each stage is built.
"""
from __future__ import annotations

import os
import sqlite3
import threading
from pathlib import Path

_local = threading.local()
_db_path = os.environ.get("AVA_DB", str(Path.cwd() / "ava.db"))

SCHEMA = """
CREATE TABLE IF NOT EXISTS media (
    id          INTEGER PRIMARY KEY,
    path        TEXT    NOT NULL,
    title       TEXT,
    duration    REAL,
    fps         REAL,
    width       INTEGER,
    height      INTEGER,
    status      TEXT    NOT NULL DEFAULT 'new',
    created_at  TEXT    NOT NULL
);

-- One row per (media, stage, config_hash). Multiple runs of a stage can coexist;
-- exactly one is is_active=1 per (media, stage).
CREATE TABLE IF NOT EXISTS stage_runs (
    id          INTEGER PRIMARY KEY,
    media_id    INTEGER NOT NULL REFERENCES media(id) ON DELETE CASCADE,
    stage       TEXT    NOT NULL,
    engine      TEXT    NOT NULL,
    config_json TEXT    NOT NULL,
    config_hash TEXT    NOT NULL,
    input_hash  TEXT,
    status      TEXT    NOT NULL DEFAULT 'pending',
    is_active   INTEGER NOT NULL DEFAULT 0,
    error       TEXT,
    created_at  TEXT    NOT NULL,
    UNIQUE(media_id, stage, config_hash)
);

-- Immutable machine output for a run, as a JSON payload of {kind, items:[...]}.
CREATE TABLE IF NOT EXISTS artifacts (
    id          INTEGER PRIMARY KEY,
    run_id      INTEGER NOT NULL REFERENCES stage_runs(id) ON DELETE CASCADE,
    kind        TEXT    NOT NULL,
    data_json   TEXT    NOT NULL
);

-- Manual edits layered on top of a stage's active output. Provenance only: on
-- regeneration of a stage these are cleared (regenerate-forgets-edits, by design).
CREATE TABLE IF NOT EXISTS overrides (
    id          INTEGER PRIMARY KEY,
    media_id    INTEGER NOT NULL REFERENCES media(id) ON DELETE CASCADE,
    stage       TEXT    NOT NULL,
    entity_type TEXT    NOT NULL,
    entity_key  TEXT    NOT NULL,
    field       TEXT    NOT NULL,
    value_json  TEXT    NOT NULL,
    source      TEXT    NOT NULL DEFAULT 'manual',
    created_at  TEXT    NOT NULL,
    UNIQUE(media_id, stage, entity_type, entity_key, field)
);

CREATE TABLE IF NOT EXISTS jobs (
    id               INTEGER PRIMARY KEY,
    kind             TEXT    NOT NULL,
    media_id         INTEGER,
    run_id           INTEGER,
    status           TEXT    NOT NULL DEFAULT 'queued',
    detail           TEXT,
    progress         REAL    NOT NULL DEFAULT 0,
    payload          TEXT,
    error            TEXT,
    priority         INTEGER NOT NULL DEFAULT 0,
    cancel_requested INTEGER NOT NULL DEFAULT 0,
    created_at       TEXT    NOT NULL,
    updated_at       TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS app_settings (
    key        TEXT PRIMARY KEY,
    value      TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_runs_media_stage ON stage_runs(media_id, stage);
CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status, priority, id);
"""

def _m1_align_models(db) -> None:
    """Phase 1: editable per-language wav2vec2 alignment-model registry."""
    db.executescript(
        """
        CREATE TABLE IF NOT EXISTS align_models (
            lang_code  TEXT PRIMARY KEY,
            hf_repo_id TEXT NOT NULL,
            label      TEXT,
            source     TEXT NOT NULL DEFAULT 'user',
            created_at TEXT NOT NULL
        );
        """
    )
    from . import langreg
    langreg.seed(db)


def _m2_documents(db) -> None:
    """Phase 2: the editable unified word document (transcript == EDL).

    Materialized from an align run as an ordered list of word + synthetic gap tokens.
    Editing toggles `ignored` / adjusts timing; it never touches source media. `scene_id`
    and `speaker_id` are reserved for Phase 3/4 fusion.
    """
    db.executescript(
        """
        CREATE TABLE IF NOT EXISTS documents (
            id            INTEGER PRIMARY KEY,
            media_id      INTEGER NOT NULL REFERENCES media(id) ON DELETE CASCADE,
            source_run_id INTEGER,
            created_at    TEXT NOT NULL,
            UNIQUE(media_id)
        );
        CREATE TABLE IF NOT EXISTS tokens (
            id          INTEGER PRIMARY KEY,
            document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
            idx         INTEGER NOT NULL,
            kind        TEXT    NOT NULL,          -- 'word' | 'gap'
            word        TEXT,
            start_s     REAL,
            end_s       REAL,
            score       REAL,
            segment_id  TEXT,
            speaker_id  TEXT,
            scene_id    INTEGER,
            ignored     INTEGER NOT NULL DEFAULT 0,
            edited      INTEGER NOT NULL DEFAULT 0
        );
        CREATE INDEX IF NOT EXISTS idx_tokens_doc ON tokens(document_id, idx);
        """
    )


def _m3_characters(db) -> None:
    """Phase 3: the character profiler — the editable, queryable cast list.

    Built from the active `face` run (like `documents` is built from `align`): one row per
    cast identity, with a per-track presence span table. Editing label/gender/assignment is
    non-destructive at the media level but, like the document, a rebuild (regenerate) starts
    fresh (regenerate-forgets-edits). `scene_id` on a span is reserved for Phase 4 fusion.
    """
    db.executescript(
        """
        CREATE TABLE IF NOT EXISTS characters (
            id            INTEGER PRIMARY KEY,
            media_id      INTEGER NOT NULL REFERENCES media(id) ON DELETE CASCADE,
            source_run_id INTEGER,
            identity_key  TEXT    NOT NULL,        -- cluster id from the face stage
            label         TEXT,                    -- editable display name
            gender        TEXT,                    -- 'male' | 'female' | 'unknown'
            gender_source TEXT    NOT NULL DEFAULT 'auto',   -- 'auto' | 'manual'
            n_tracks      INTEGER NOT NULL DEFAULT 0,
            screen_time_s REAL    NOT NULL DEFAULT 0,
            thumb_track_id TEXT,
            review        INTEGER NOT NULL DEFAULT 0,
            edited        INTEGER NOT NULL DEFAULT 0,
            created_at    TEXT    NOT NULL,
            UNIQUE(media_id, identity_key)
        );
        CREATE TABLE IF NOT EXISTS character_spans (
            id             INTEGER PRIMARY KEY,
            character_id   INTEGER NOT NULL REFERENCES characters(id) ON DELETE CASCADE,
            start_s        REAL    NOT NULL,
            end_s          REAL    NOT NULL,
            shot_idx       INTEGER,
            scene_id       INTEGER,
            source_track_id TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_char_media ON characters(media_id);
        CREATE INDEX IF NOT EXISTS idx_span_char ON character_spans(character_id);
        """
    )


def _m4_speakers(db) -> None:
    """Phase 4: audio↔video fusion — diarization speakers linked to the visual cast.

    `build_fusion` stamps each token's `speaker_id` (diarization label) and `scene_id` (which
    scene covers it), then correlates each speaker with the face identity most on-screen while
    they talk. This table holds that link + speaking stats; a low `onscreen_ratio` flags an
    off-screen / narrator speaker. Rebuilt fresh on each fusion run (regenerate-forgets-edits).
    """
    db.executescript(
        """
        CREATE TABLE IF NOT EXISTS speakers (
            id              INTEGER PRIMARY KEY,
            media_id        INTEGER NOT NULL REFERENCES media(id) ON DELETE CASCADE,
            speaker_label   TEXT    NOT NULL,        -- diarization label, e.g. SPEAKER_00
            identity_key    TEXT,                    -- linked face identity (id-N) or NULL
            character_id    INTEGER,                 -- linked characters.id (optional)
            character_label TEXT,                    -- display name at fusion time
            speaking_time_s REAL    NOT NULL DEFAULT 0,
            n_turns         INTEGER NOT NULL DEFAULT 0,
            onscreen_ratio  REAL    NOT NULL DEFAULT 0,   -- speaking time linked face is on screen
            created_at      TEXT    NOT NULL,
            UNIQUE(media_id, speaker_label)
        );
        CREATE INDEX IF NOT EXISTS idx_speakers_media ON speakers(media_id);
        """
    )


# Append-only. Each entry is (version, sql_or_callable).
MIGRATIONS: list = [
    (1, _m1_align_models),
    (2, _m2_documents),
    (3, _m3_characters),
    (4, _m4_speakers),
]


def configure(path: str) -> None:
    """Point the connection at a different DB file (used by tests). Resets any
    connection cached on the current thread."""
    global _db_path
    _db_path = path
    conn = getattr(_local, "conn", None)
    if conn is not None:
        conn.close()
        _local.conn = None


def get_db() -> sqlite3.Connection:
    conn = getattr(_local, "conn", None)
    # Reopen if another thread reconfigured the path (keeps per-test temp DBs isolated
    # even when worker threads cache a connection from a previous test).
    if conn is not None and getattr(_local, "path", None) != _db_path:
        conn.close()
        conn = None
    if conn is None:
        conn = sqlite3.connect(_db_path, timeout=30, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.isolation_level = None  # autocommit; keeps cross-thread WAL reads simple
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        _local.conn = conn
        _local.path = _db_path
    return conn


def init_db() -> None:
    db = get_db()
    db.executescript(SCHEMA)
    version = db.execute("PRAGMA user_version").fetchone()[0]
    for ver, mig in MIGRATIONS:
        if ver <= version:
            continue
        if callable(mig):
            mig(db)
        else:
            db.executescript(mig)
        db.execute(f"PRAGMA user_version = {ver}")
        version = ver
