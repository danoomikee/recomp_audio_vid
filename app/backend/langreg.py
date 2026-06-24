"""Editable language -> HF wav2vec2 model registry for forced alignment.

Implements the brief's third, user-editable registry layered on whisperX's built-in
language maps (roadmap §3.2 / brief §3.2). Ships a starter set including Amharic, which
neither of whisperX's built-in dicts cover. Users can paste any Hugging Face CTC repo id
from the UI; `validate_repo` exposes whisperX's own load-time failure as a friendly check.
"""
from __future__ import annotations

from datetime import datetime, timezone

# lang_code -> (hf_repo_id, label). Seeded once via migration _m1.
DEFAULT_MODELS: dict[str, tuple[str, str]] = {
    "en": ("facebook/wav2vec2-base-960h", "English (base 960h)"),
    "es": ("jonatasgrosman/wav2vec2-large-xlsr-53-spanish", "Spanish (xlsr-53)"),
    "fr": ("jonatasgrosman/wav2vec2-large-xlsr-53-french", "French (xlsr-53)"),
    "de": ("jonatasgrosman/wav2vec2-large-xlsr-53-german", "German (xlsr-53)"),
    "it": ("jonatasgrosman/wav2vec2-large-xlsr-53-italian", "Italian (xlsr-53)"),
    "ar": ("jonatasgrosman/wav2vec2-large-xlsr-53-arabic", "Arabic (xlsr-53)"),
    # The gap the owner flagged — verified working CTC model (26% WER / 7% CER).
    "am": ("agkphysics/wav2vec2-large-xlsr-53-amharic", "Amharic (xlsr-53)"),
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def seed(db) -> None:
    for lang, (repo, label) in DEFAULT_MODELS.items():
        db.execute(
            "INSERT OR IGNORE INTO align_models(lang_code, hf_repo_id, label, source, created_at) "
            "VALUES(?,?,?, 'builtin', ?)",
            (lang, repo, label, _now()),
        )


def list_models(db) -> list[dict]:
    return [dict(r) for r in db.execute("SELECT * FROM align_models ORDER BY lang_code").fetchall()]


def get_repo(db, lang_code: str) -> str | None:
    row = db.execute("SELECT hf_repo_id FROM align_models WHERE lang_code=?", (lang_code,)).fetchone()
    return row["hf_repo_id"] if row else None


def add_model(db, lang_code: str, repo: str, label: str | None = None) -> str:
    db.execute(
        "INSERT INTO align_models(lang_code, hf_repo_id, label, source, created_at) "
        "VALUES(?,?,?, 'user', ?) "
        "ON CONFLICT(lang_code) DO UPDATE SET hf_repo_id=excluded.hf_repo_id, "
        "label=excluded.label, source='user'",
        (lang_code, repo, label or lang_code, _now()),
    )
    return repo


def remove_model(db, lang_code: str) -> None:
    db.execute("DELETE FROM align_models WHERE lang_code=?", (lang_code,))


def validate_repo(repo: str) -> tuple[bool, str]:
    """Try to load processor + CTC model (downloads on first use). Same try/except
    whisperX's load_align_model uses internally — surfaced as a friendly result."""
    try:
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

        Wav2Vec2Processor.from_pretrained(repo)
        Wav2Vec2ForCTC.from_pretrained(repo)
        return True, "ok"
    except Exception as exc:  # noqa: BLE001 - report any load failure to the UI
        return False, str(exc)
