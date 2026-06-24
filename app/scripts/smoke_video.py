"""Live smoke test for the Phase 3 video pipeline on a REAL video file.

Runs the whole video chain on the actual stage/job machinery, skipping any stage whose
model isn't installed (YOLO / InsightFace download on first use):

    shot (PySceneDetect) -> scene (HSV histogram grouping)
                         -> person (YOLO11n+ByteTrack) -> face (InsightFace buffalo_l)
                         -> character profile (the cast list)

Usage (from the repo root):

    python app/scripts/smoke_video.py "D:/clip.mp4"
    python app/scripts/smoke_video.py "D:/clip.mp4" --detector adaptive --threshold 3
    python app/scripts/smoke_video.py "D:/clip.mp4" --sample-fps 3 --shot-only

Prints per-stage counts + first/last items so coverage is unambiguous, then the cast list.
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `backend` importable
os.environ["AVA_NO_WORKER"] = "1"  # we drain the queue synchronously here

from backend import cache, db as dbmod, jobs, profile, registry  # noqa: E402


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
    ap.add_argument("--sample-fps", type=float, default=4.0, help="person/face sample rate")
    ap.add_argument("--scene-engine", default="auto",
                    choices=["auto", "scene-clip", "scene-places365", "scene-histogram"],
                    help="auto = clip > places365 > histogram (by availability)")
    ap.add_argument("--grouping", default="osg", choices=["osg", "centroid"],
                    help="scene grouping algorithm")
    ap.add_argument("--num-scenes", type=int, default=0, help="OSG: force scene count (0=auto)")
    ap.add_argument("--shot-only", action="store_true", help="stop after shot detection")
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
    if args.shot_only:
        print("\nOK — shot detection ran on real video.")
        return

    # Pick a scene descriptor. auto = best available: CLIP (semantic) > Places365 (place
    # features) > HSV histogram (zero-download fallback).
    if args.scene_engine == "auto":
        scene_engine = next(
            (e for e in ("scene-clip", "scene-places365", "scene-histogram")
             if registry.get_engine("scene", e).available()), "scene-histogram")
    else:
        scene_engine = args.scene_engine
    print(f"Grouping shots into scenes ({scene_engine}, grouping={args.grouping})...")
    scenes = _run_stage(db, media_id, "scene", scene_engine,
                        {"grouping": args.grouping, "num_scenes": args.num_scenes})
    _show("scenes", scenes["items"],
          lambda s: f"scene {s['idx']}: [{s['start']:.2f}-{s['end']:.2f}]  shots {s['shots']}")
    if scene_engine == "scene-histogram":
        print("  (tip: `pip install open_clip_torch` (CLIP) or torchvision (Places365) "
              "for semantic scene grouping)")

    if registry.get_engine("person", "yolo-bytetrack").available():
        print("Detecting + tracking people (YOLO11n + ByteTrack)...")
        persons = _run_stage(db, media_id, "person", "yolo-bytetrack", {"sample_fps": args.sample_fps})
        _show("person tracks", persons["items"],
              lambda p: f"{p['id']}: shot {p['shot_idx']} [{p['start']:.2f}-{p['end']:.2f}] ({p['n']} frames)")
    else:
        print("  (skip person: `pip install ultralytics` to enable)")
        return

    if registry.get_engine("face", "insightface-buffalo").available():
        print("Recognizing faces + clustering cast (InsightFace buffalo_l)...")
        faces = _run_stage(db, media_id, "face", "insightface-buffalo", {})
        _show("face tracks", faces["items"],
              lambda f: f"{f['id']}: {f['identity_id']} {f['gender']} (conf {f['gender_conf']}){' [REVIEW]' if f['review'] else ''}")
        print(f"     identities = {[i['identity_id'] for i in faces['identities']]}")

        profile.build_profile(db, media_id)
        prof = profile.get_profile(db, media_id)
        print(f"\nCast list ({len(prof['characters'])}):")
        for c in prof["characters"]:
            print(f"  {c['label']}: {c['gender']} | {c['screen_time_s']}s on screen | "
                  f"{c['n_tracks']} tracks{' | REVIEW' if c['review'] else ''}")
    else:
        print("  (skip face: `pip install insightface onnxruntime` to enable)")

    print("\nOK — video pipeline ran on real video.")


if __name__ == "__main__":
    main()
