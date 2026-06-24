"""Export the editable document to media via ffmpeg (roadmap D2).

Walks the document's EDL (contiguous non-ignored source ranges) and cuts+concatenates them
into a single output with a frame-accurate `trim`/`concat` filter graph — re-encoding so cuts
land exactly on word boundaries, not just keyframes. Scene-cut-aware splitting (§4.3) is added
in Phase 3 once the video pipeline produces scene boundaries.

`build_ffmpeg_cmd` is a pure function (unit tested without invoking ffmpeg).
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

from . import document, jobs

EXPORT_DIR = Path(os.environ.get("AVA_EXPORT_DIR", Path.cwd() / "exports"))


def ffprobe_has_video(path: str) -> bool:
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v",
             "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(path)],
            capture_output=True, text=True, timeout=30,
        )
        return "video" in out.stdout
    except Exception:  # noqa: BLE001 - missing/odd file -> treat as audio-only
        return False


def build_ffmpeg_cmd(input_path: str, ranges: list, out_path: str, has_video: bool) -> list:
    """Build a frame-accurate trim+concat ffmpeg command for the given EDL ranges."""
    if not ranges:
        raise ValueError("empty EDL — nothing to export")
    parts, concat_in = [], []
    for i, (s, e) in enumerate(ranges):
        if has_video:
            parts.append(f"[0:v]trim=start={s}:end={e},setpts=PTS-STARTPTS[v{i}]")
            parts.append(f"[0:a]atrim=start={s}:end={e},asetpts=PTS-STARTPTS[a{i}]")
            concat_in.append(f"[v{i}][a{i}]")
        else:
            parts.append(f"[0:a]atrim=start={s}:end={e},asetpts=PTS-STARTPTS[a{i}]")
            concat_in.append(f"[a{i}]")
    n = len(ranges)
    if has_video:
        filt = ";".join(parts) + f";{''.join(concat_in)}concat=n={n}:v=1:a=1[v][a]"
        maps = ["-map", "[v]", "-map", "[a]"]
    else:
        filt = ";".join(parts) + f";{''.join(concat_in)}concat=n={n}:v=0:a=1[a]"
        maps = ["-map", "[a]"]
    return ["ffmpeg", "-y", "-i", str(input_path), "-filter_complex", filt, *maps, str(out_path)]


def run_export(db, media_id: int, out_path: str | None = None, report=None) -> str:
    media = db.execute("SELECT * FROM media WHERE id=?", (media_id,)).fetchone()
    if not media:
        raise ValueError("media not found")
    ranges = document.document_edl(db, media_id)
    if not ranges:
        raise ValueError("EDL is empty — every token is ignored?")

    has_video = ffprobe_has_video(media["path"])
    if out_path is None:
        EXPORT_DIR.mkdir(parents=True, exist_ok=True)
        ext = "mp4" if has_video else "m4a"
        out_path = str(EXPORT_DIR / f"media{media_id}-{int(time.time())}.{ext}")

    if report:
        report(f"exporting {len(ranges)} clips ({'video' if has_video else 'audio'})", 0.1)
    proc = subprocess.run(build_ffmpeg_cmd(media["path"], ranges, out_path, has_video),
                          capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {proc.stderr[-800:]}")
    if report:
        report(f"exported -> {out_path}", 1.0)
    return out_path


@jobs.handler("export")
def _export_job(ctx, db, job) -> None:
    payload = json.loads(job["payload"] or "{}")
    out = run_export(db, job["media_id"], payload.get("out_path"), report=ctx.report)
    db.execute("UPDATE jobs SET detail=? WHERE id=?", (f"exported -> {out}", job["id"]))
