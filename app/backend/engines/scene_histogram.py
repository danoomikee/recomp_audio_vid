"""Scene grouping — the second box of the video pipeline (roadmap §5, stage C2).

PySceneDetect (the `shot` stage) finds *cuts*; this groups the resulting *shots* into
*scenes*. The owner's defining case: a podcast that keeps cutting between a camera on Mr X
and a camera on Mrs Y is ONE scene made of many shots — not a new scene per cut. So we link
shots whose visual setting *recurs* within a short temporal window and treat the whole
contiguous span they cover as one scene.

`group_shots_into_scenes` is the pure, tested algorithm (interval extension over a similarity
window — captures the A/B/A/B alternation because each A links forward to the next A within
the window, dragging the run forward). The default engine embeds each shot with an averaged
HSV colour histogram of a few sampled frames (OpenCV, no model download — a fixed-camera
setup yields a recurring background histogram, which is exactly what we cluster). CLIP /
Places365 embeddings can be swapped in later behind the same stage contract.
"""
from __future__ import annotations

import importlib.util

from .base import Field
from .video_core import cosine_similarity


def group_shots_into_scenes(embeddings, threshold: float = 0.6, lookback: int = 3):
    """Assign each shot to a contiguous scene by linking visually-recurring shots.

    Two shots link when their embeddings' cosine similarity ≥ `threshold` and they are at
    most `lookback` shots apart. A scene is the contiguous span reachable by chained links
    (so alternating A/B/A/B camera angles collapse to one scene). Deterministic; returns a
    list `scene_of[i]` of 0-based scene ids in temporal order.
    """
    n = len(embeddings)
    scene_of = [0] * n
    i = 0
    scene = 0
    while i < n:
        reach = i
        j = i
        while j <= reach:
            hi = min(n, j + 1 + lookback)
            for k in range(j + 1, hi):
                if cosine_similarity(embeddings[j], embeddings[k]) >= threshold:
                    reach = max(reach, k)
            j += 1
        for x in range(i, reach + 1):
            scene_of[x] = scene
        scene += 1
        i = reach + 1
    return scene_of


def scenes_from_assignment(shots, scene_of):
    """Turn per-shot scene ids into scene items spanning their shots' time range."""
    scenes: dict = {}
    for sh, sid in zip(shots, scene_of):
        sc = scenes.setdefault(sid, {"shots": [], "start": sh["start"], "end": sh["end"]})
        sc["shots"].append(sh["idx"])
        sc["start"] = min(sc["start"], sh["start"])
        sc["end"] = max(sc["end"], sh["end"])
    items = []
    for new_idx, sid in enumerate(sorted(scenes)):
        sc = scenes[sid]
        items.append({"id": f"scene-{new_idx}", "type": "scene", "idx": new_idx,
                      "start": round(sc["start"], 3), "end": round(sc["end"], 3),
                      "shots": sc["shots"], "n_shots": len(sc["shots"])})
    return items


class SceneHistogram:
    id = "scene-histogram"
    stage = "scene"
    label = "Scene grouping (HSV histogram)"
    inputs = ["shot"]

    def available(self) -> bool:
        return importlib.util.find_spec("cv2") is not None

    def config_schema(self) -> list[Field]:
        return [
            Field("samples_per_shot", "Frames sampled per shot", "int", 3, min=1, max=15,
                  help="More frames = steadier shot embedding, slower."),
            Field("threshold", "Similarity threshold", "float", 0.6, min=0.1, max=0.99,
                  help="Cosine similarity above which two shots are the same setting."),
            Field("lookback", "Link window (shots)", "int", 3, min=1, max=20,
                  help="How many shots ahead a recurring setup may reappear and still merge "
                       "(podcast back-and-forth needs ≥2)."),
            Field("hist_bins", "Histogram bins/channel", "int", 8, min=4, max=32),
            Field("downscale_to", "Downscale longest side (px)", "int", 320, min=64, max=1280),
        ]

    def _shot_embedding(self, cap, cv2, np, shot, n_samples, bins, downscale_to, fps):
        import numpy as _np  # noqa: F401  (np passed in for clarity)
        times = _sample_times(shot["start"], shot["end"], n_samples)
        hists = []
        for t in times:
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            frame = _downscale(frame, cv2, downscale_to)
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1, 2], None, [bins, bins, bins],
                                [0, 180, 0, 256, 0, 256])
            hists.append(hist.flatten())
        if not hists:
            return [0.0]
        mean = np.mean(hists, axis=0)
        s = float(mean.sum())
        return (mean / s).tolist() if s > 0 else mean.tolist()

    def run(self, ctx, media: dict, config: dict, inputs: dict) -> dict:
        import cv2
        import numpy as np

        shots = inputs["shot"]["items"]
        duration = inputs["shot"].get("duration")
        n_samples = int(config.get("samples_per_shot", 3))
        bins = int(config.get("hist_bins", 8))
        downscale_to = int(config.get("downscale_to", 320))
        threshold = float(config.get("threshold", 0.6))
        lookback = int(config.get("lookback", 3))

        cap = cv2.VideoCapture(media["path"])
        if not cap.isOpened():
            raise RuntimeError(f"could not open video: {media['path']}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        try:
            embeddings = []
            for i, sh in enumerate(shots):
                ctx.check_cancel()
                ctx.report(f"embedding shot {i + 1}/{len(shots)}", (i + 1) / max(1, len(shots)))
                embeddings.append(
                    self._shot_embedding(cap, cv2, np, sh, n_samples, bins, downscale_to, fps))
        finally:
            cap.release()

        scene_of = group_shots_into_scenes(embeddings, threshold, lookback)
        items = scenes_from_assignment(shots, scene_of)
        ctx.report(f"{len(items)} scenes from {len(shots)} shots", 1.0)
        return {"kind": "scenes", "items": items, "duration": duration}


def _sample_times(start, end, n):
    if n <= 1 or end <= start:
        return [(start + end) / 2.0]
    step = (end - start) / (n + 1)
    return [start + step * (k + 1) for k in range(n)]


def _downscale(frame, cv2, longest):
    h, w = frame.shape[:2]
    m = max(h, w)
    if m <= longest:
        return frame
    scale = longest / m
    return cv2.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale))),
                      interpolation=cv2.INTER_AREA)


def builtin_engines() -> list:
    return [SceneHistogram()]
