"""Key-value app settings with env/default fallback (Recomposer settings.py pattern).

Phase 0 carries the cross-cutting device/compute defaults that every engine reads
(CPU-default, not CPU-only — see roadmap §2.6 / §3.4).
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone

# key -> (default, env_var)
SCHEMA: dict[str, tuple] = {
    "device": ("cpu", "AVA_DEVICE"),            # cpu | cuda | auto
    "compute_type": ("int8", "AVA_COMPUTE"),    # int8 | int8_float16 | float16 | float32
    "remote_offload": (False, None),            # send heavy stages to a remote worker
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def get(db, key: str):
    default, env = SCHEMA.get(key, (None, None))
    row = db.execute("SELECT value FROM app_settings WHERE key=?", (key,)).fetchone()
    if row is not None:
        return json.loads(row["value"])
    if env and os.environ.get(env) is not None:
        return os.environ[env]
    return default


def all_settings(db) -> dict:
    return {key: get(db, key) for key in SCHEMA}


def set_many(db, updates: dict) -> dict:
    for key, value in updates.items():
        db.execute(
            "INSERT INTO app_settings(key, value, updated_at) VALUES(?,?,?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
            (key, json.dumps(value), _now()),
        )
    return all_settings(db)
