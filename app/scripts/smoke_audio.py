"""Live smoke test for the Phase 1 audio pipeline on a REAL media file.

Runs the full WhisperX-faithful chain on the actual stage/job machinery:

    vad (Silero, merge to <=30s)  ->  transcribe (faster-whisper, per chunk)  ->  align (CTC)

or, with --subtitle, skips VAD+Whisper and aligns a manual transcript:

    subtitle-import (.srt/.vtt)  ->  align (CTC)

Usage (from the repo root):

    python app/scripts/smoke_audio.py "D:/clip.mp4" --model tiny           # fastest plumbing check
    python app/scripts/smoke_audio.py "D:/clip.mp4" --model base
    python app/scripts/smoke_audio.py "D:/amharic.wav" --subtitle am.srt --language am

Prints total counts AND the first + last items of each stage so coverage is unambiguous.
First run downloads models.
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
    print(f"  {stage} [{engine}]: {status} (run {run_id})")
    jobs.run_all(db)
    run = db.execute("SELECT status, error FROM stage_runs WHERE id=?", (run_id,)).fetchone()
    if run["status"] != "done":
        print(f"  !! {stage} {run['status']}: {run['error']}")
        sys.exit(1)
    return cache.get_output(db, run_id)


def _show(label, items, fmt, head=3, tail=1):
    print(f"  -> {len(items)} {label}")
    for it in items[:head]:
        print("     " + fmt(it))
    if len(items) > head + tail:
        print(f"     ... ({len(items) - head - tail} more) ...")
    for it in items[max(head, len(items) - tail):]:
        print("     " + fmt(it))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("media", help="path to an audio/video file")
    ap.add_argument("--model", default="base", help="whisper model (tiny/base/small/...)")
    ap.add_argument("--language", default="", help="force language code (blank = auto)")
    ap.add_argument("--subtitle", default="", help="path to .srt/.vtt to align instead of transcribing")
    ap.add_argument("--align-model", default="", help="override HF aligner repo id")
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

    if args.subtitle:
        print("Importing subtitles...")
        segs = _run_stage(db, media_id, "transcribe", "subtitle-import",
                          {"subtitle_path": args.subtitle, "language": args.language})
    else:
        print("VAD (Silero, merge to <=30s)...")
        chunks = _run_stage(db, media_id, "vad", "silero-vad", {})
        _show("chunks", chunks["items"], lambda c: f"[{c['start']:.2f}-{c['end']:.2f}]  ({len(c['regions'])} regions)")
        print("Transcribing (faster-whisper, per chunk)...")
        segs = _run_stage(db, media_id, "transcribe", "faster-whisper",
                          {"model": args.model, "language": args.language})

    _show("segments", segs["items"], lambda s: f"[{s['start']:.2f}-{s['end']:.2f}] {s['text']!r}")
    print(f"     language = {segs.get('language')}")

    print("Aligning (whisperX CTC)...")
    toks = _run_stage(db, media_id, "align", "whisperx-ctc",
                      {"language": args.language, "model_repo": args.align_model})
    _show("word tokens", toks["items"], lambda t: f"[{t['start']}-{t['end']}] {t['word']!r} (score {t['score']})",
          head=12, tail=2)

    print("\nOK — full audio pipeline ran on real models.")


if __name__ == "__main__":
    main()
