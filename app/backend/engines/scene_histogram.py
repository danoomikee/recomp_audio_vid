"""Scene grouping — HSV-histogram engine (roadmap §5, stage C2).

A cheap, zero-download scene grouper: each shot is embedded by an averaged HSV colour
histogram of a few sampled frames, then the shared grouping algorithm (`osg` by default)
merges visually-consistent consecutive shots into scenes.

**This is the fallback engine.** Colour histograms are a weak "place" descriptor — different
locations with similar palettes look alike, and a clearly different (e.g. much darker) scene
can still score above threshold — so on diverse real footage `scene-clip` (semantic CLIP
embeddings) is the recommended default. Kept here as a no-dependency option behind the same
stage contract (the owner wants every engine selectable as a UI knob).
"""
from __future__ import annotations

import importlib.util

from .base import Field
from .video_core import assign_scenes, sample_times, scene_grouping_fields, scenes_from_assignment


class SceneHistogram:
    id = "scene-histogram"
    stage = "scene"
    label = "Scene grouping (HSV histogram — fallback)"
    inputs = ["shot"]

    def available(self) -> bool:
        return importlib.util.find_spec("cv2") is not None

    def config_schema(self) -> list[Field]:
        return [
            Field("samples_per_shot", "Frames sampled per shot", "int", 3, min=1, max=15,
                  help="More frames = steadier shot embedding, slower."),
            Field("threshold", "Similarity threshold", "float", 0.7, min=0.1, max=0.99,
                  help="Centroid grouping only: cosine similarity above which a shot joins the "
                       "current scene. Histograms run high, so this sits above the CLIP default."),
            Field("hist_bins", "Histogram bins/channel", "int", 8, min=4, max=32),
            Field("downscale_to", "Downscale longest side (px)", "int", 320, min=64, max=1280),
            *scene_grouping_fields(),
        ]

    def _shot_embedding(self, cap, cv2, np, shot, n_samples, bins, downscale_to):
        hists = []
        for t in sample_times(shot["start"], shot["end"], n_samples):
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
        threshold = float(config.get("threshold", 0.7))

        cap = cv2.VideoCapture(media["path"])
        if not cap.isOpened():
            raise RuntimeError(f"could not open video: {media['path']}")
        try:
            embeddings = []
            for i, sh in enumerate(shots):
                ctx.check_cancel()
                ctx.report(f"embedding shot {i + 1}/{len(shots)}", (i + 1) / max(1, len(shots)))
                embeddings.append(
                    self._shot_embedding(cap, cv2, np, sh, n_samples, bins, downscale_to))
        finally:
            cap.release()

        scene_of = assign_scenes(
            embeddings, grouping=str(config.get("grouping", "osg")), threshold=threshold,
            num_scenes=int(config.get("num_scenes", 0)),
            penalty=float(config.get("osg_penalty", 0.3)))
        items = scenes_from_assignment(shots, scene_of)
        ctx.report(f"{len(items)} scenes from {len(shots)} shots", 1.0)
        return {"kind": "scenes", "items": items, "duration": duration}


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
