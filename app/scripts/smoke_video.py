"""Live smoke test for the Phase 3 video pipeline on a REAL video file.

Currently covers the first stage — shot detection (the cuts between continuous takes):

    shot (PySceneDetect content/adaptive, downscaled for CPU)

Usage (from the repo root):

    python app/scripts/smoke_video.py "D:/clip.mp4"
    python app/scripts/smoke_video.py "D:/clip.mp4" --detector adaptive --threshold 3
    python app/scripts/smoke_video.py "D:/clip.mp4" --min-shot 1.0 --downscale 2

Prints total shot count + the first/last shots with timing so coverage is unambiguous.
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


def _show(label, items, fmt, head=4, tail=2):
    print(f"  -> {len(items)} {label}")
    for it in items[:head]:
        print("     " + fmt(it))
    if len(items) > head + tail:
        print(f"     ... ({len(items) - head - tail} more) ...")
    for it in items[max(head, len(items) - tail):]:
        print("     " + fmt(it))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("media", help="path to a video file")
    ap.add_argument("--detector", default="content", choices=["content", "adaptive"])
    ap.add_argument("--threshold", type=float, default=27.0)
    ap.add_argument("--min-shot", type=float, default=0.6, help="min shot length (s)")
    ap.add_argument("--downscale", type=int, default=0, help="0 = auto")
    ap.add_argument("--frame-skip", type=int, default=0)
    args = ap.parse_args()

    if not Path(args.media).exists():
        sys.exit(f"file not found: {args.media}")

    dbmod.configure(os.path.join(tempfile.mkdtemp(), "smoke_video.db"))
    dbmod.init_db()
    db = dbmod.get_db()
    media_id = db.execute(
        "INSERT INTO media(path, status, created_at) VALUES(?, 'new', datetime('now'))",
        (args.media,),
    ).lastrowid

    print(f"Detecting shots ({args.detector})...")
    shots = _run_stage(db, media_id, "shot", "pyscenedetect", {
        "detector": args.detector,
        "threshold": args.threshold,
        "min_scene_len_s": args.min_shot,
        "downscale": args.downscale,
        "frame_skip": args.frame_skip,
    })
    _show("shots", shots["items"],
          lambda s: f"shot {s['idx']:>3}: [{s['start']:.2f}-{s['end']:.2f}]  ({s['end'] - s['start']:.2f}s)")
    print(f"     duration = {shots.get('duration')}s, fps = {shots.get('fps')}")

    print("\nOK — shot detection ran on real video.")


if __name__ == "__main__":
    main()
