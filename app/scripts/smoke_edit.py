"""Live demo of the Phase 2 editor core on a REAL media file (the Descript mechanism).

Runs the full chain, then edits the transcript non-destructively and exports a shorter clip:

    vad -> transcribe -> align -> build document
        -> remove filler words (um/uh/like/...)
        -> shorten gaps longer than --max-gap
        -> drop any words passed via --drop
    -> ffmpeg export the surviving EDL

Usage (from the repo root):

    python app/scripts/smoke_edit.py "D:/clip.mp4" --model base
    python app/scripts/smoke_edit.py "D:/clip.mp4" --max-gap 0.25 --drop love exist
    python app/scripts/smoke_edit.py "D:/song.mp3" --subtitle lyrics.srt --language am

Prints the EDL (kept source ranges) and total kept duration before/after editing, then the
exported file path + its real duration via ffprobe.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["AVA_NO_WORKER"] = "1"

from backend import cache, db as dbmod, document, export, jobs  # noqa: E402


def _stage(db, mid, stage, engine, config):
    rid, _ = cache.request_run(db, mid, stage, engine, config, force=True)
    jobs.run_all(db)
    run = db.execute("SELECT status, error FROM stage_runs WHERE id=?", (rid,)).fetchone()
    if run["status"] != "done":
        sys.exit(f"  !! {stage} {run['status']}: {run['error']}")


def _kept(edl):
    return round(sum(e - s for s, e in edl), 2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("media")
    ap.add_argument("--model", default="base")
    ap.add_argument("--language", default="")
    ap.add_argument("--subtitle", default="")
    ap.add_argument("--max-gap", type=float, default=0.3)
    ap.add_argument("--drop", nargs="*", default=[])
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    if not Path(args.media).exists():
        sys.exit(f"file not found: {args.media}")

    dbmod.configure(os.path.join(tempfile.mkdtemp(), "edit.db"))
    dbmod.init_db()
    db = dbmod.get_db()
    mid = db.execute("INSERT INTO media(path, status, created_at) VALUES(?, 'new', datetime('now'))",
                     (args.media,)).lastrowid

    if args.subtitle:
        print("subtitle-import -> align ...")
        _stage(db, mid, "transcribe", "subtitle-import", {"subtitle_path": args.subtitle, "language": args.language})
    else:
        print("vad -> transcribe -> align ...")
        _stage(db, mid, "vad", "silero-vad", {})
        _stage(db, mid, "transcribe", "faster-whisper", {"model": args.model, "language": args.language})
    _stage(db, mid, "align", "whisperx-ctc", {"language": args.language})

    document.build_document(db, mid)
    doc = document.get_document(db, mid)
    n_words = sum(1 for t in doc["tokens"] if t["kind"] == "word")
    before = doc["edl"]
    print(f"document: {n_words} words, {len(doc['tokens'])} tokens")
    print(f"EDL before edits: {len(before)} ranges, {_kept(before)}s kept")

    n_fill = document.apply_fillers(db, mid, document.DEFAULT_FILLERS)
    n_gap = document.apply_clamp_gaps(db, mid, args.max_gap)
    n_drop = 0
    if args.drop:
        drop = {w.lower() for w in args.drop}
        for t in document.get_document(db, mid)["tokens"]:
            if t["kind"] == "word" and (t["word"] or "").lower().strip(" .,!?;:'\"") in drop:
                document.set_ignored(db, t["id"], True)
                n_drop += 1
    print(f"edits: {n_fill} fillers ignored, {n_gap} gaps shortened, {n_drop} dropped words")

    after = document.document_edl(db, mid)
    print(f"EDL after edits:  {len(after)} ranges, {_kept(after)}s kept "
          f"(removed {round(_kept(before) - _kept(after), 2)}s)")

    out = args.out or str(Path(tempfile.gettempdir()) / f"edit_out_{mid}.mp4")
    print("exporting ...")
    out = export.run_export(db, mid, out, report=lambda d, p: print(f"  {d}"))
    dur = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                          "-of", "csv=p=0", out], capture_output=True, text=True).stdout.strip()
    print(f"\nOK — exported {out}  (duration {dur}s)")


if __name__ == "__main__":
    main()
