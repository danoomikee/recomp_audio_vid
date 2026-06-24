"""Live smoke test for the Phase 1 audio pipeline on a REAL media file.

Drives the actual stage/job machinery with the real engines (faster-whisper + the
extracted whisperX CTC aligner), so it validates the full loop end to end — including
model download, CPU inference, and word-level timestamps. Needs network on first run to
fetch the models.

Usage (from the repo root):

    python app/scripts/smoke_audio.py "D:/path/to/clip.mp4"
    python app/scripts/smoke_audio.py clip.mp4 --model tiny           # fastest plumbing check
    python app/scripts/smoke_audio.py amharic.wav --language am       # exercise the Amharic aligner

Tips:
  - Start with --model tiny (whisper ~75 MB) to validate plumbing before a bigger model.
  - English alignment uses facebook/wav2vec2-base-960h (~360 MB); the xlsr models
    (es/fr/de/it/ar/am) are ~1.2 GB each and download once, then cache.
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `backend` importable
os.environ["AVA_NO_WORKER"] = "1"  # we drain the queue synchronously here

from backend import cache, db as dbmod, jobs  # noqa: E402


def _run_stage(db, media_id, stage, engine, config):
    run_id, status = cache.request_run(db, media_id, stage, engine, config, force=True)
    print(f"  {stage}: {status} (run {run_id})")
    jobs.run_all(db)
    run = db.execute("SELECT status, error FROM stage_runs WHERE id=?", (run_id,)).fetchone()
    if run["status"] != "done":
        print(f"  !! {stage} {run['status']}: {run['error']}")
        sys.exit(1)
    return cache.get_output(db, run_id)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("media", help="path to an audio/video file")
    ap.add_argument("--model", default="base", help="whisper model (tiny/base/small/...)")
    ap.add_argument("--language", default="", help="force language code (blank = auto)")
    ap.add_argument("--align-model", default="", help="override HF aligner repo id")
    ap.add_argument("--max-words", type=int, default=25)
    args = ap.parse_args()

    if not Path(args.media).exists():
        sys.exit(f"file not found: {args.media}")

    dbmod.configure(os.path.join(tempfile.mkdtemp(), "smoke.db"))
    dbmod.init_db()
    db = dbmod.get_db()
    media_id = db.execute(
        "INSERT INTO media(path, status, created_at) VALUES(?, 'new', datetime('now'))",
        (args.media,),
    ).lastrowid

    print("Transcribing (faster-whisper)...")
    segs = _run_stage(db, media_id, "transcribe", "faster-whisper",
                      {"model": args.model, "language": args.language})
    print(f"  -> {len(segs['items'])} segments, language={segs.get('language')}")
    for s in segs["items"][:3]:
        print(f"     [{s['start']:.2f}-{s['end']:.2f}] {s['text']!r}")

    print("Aligning (whisperX CTC)...")
    toks = _run_stage(db, media_id, "align", "whisperx-ctc",
                      {"language": args.language, "model_repo": args.align_model})
    print(f"  -> {len(toks['items'])} word tokens, aligner={toks.get('model_repo')}")
    for t in toks["items"][:args.max_words]:
        print(f"     [{t['start']}-{t['end']}] {t['word']!r}  (score {t['score']})")

    print("\nOK — full audio MVP loop ran on real models.")


if __name__ == "__main__":
    main()
