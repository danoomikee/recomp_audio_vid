"""Shot detection — the first box of the video pipeline (roadmap §5, stage C1).

A *shot* is an uninterrupted run of frames between two hard cuts (one continuous take of
one camera). PySceneDetect's `ContentDetector` flags a cut when the frame-to-frame content
delta (hue+sat+lum) crosses a threshold; `AdaptiveDetector` compares each delta to a rolling
window, which is more robust to fast motion / lighting swings at the cost of speed.

This emits *shots only*. Grouping shots into *scenes* (a podcast cutting back and forth
between two cameras is ONE scene, many shots) is a separate downstream stage (C2) that reads
this stage's output — keeping the two levels the owner asked for cleanly decoupled.

CPU levers (this runs on a low-spec laptop): `downscale` shrinks each frame before diffing
(auto by default — PySceneDetect picks a factor from resolution); `frame_skip` analyses every
Nth frame (content detector only — it corrupts the adaptive window, so it's ignored there).
Both trade a little boundary precision for speed; downscale is nearly free, frame_skip less so.

License: PySceneDetect is BSD-3-Clause.
"""
from __future__ import annotations

import importlib.util

from .base import Field


class PySceneDetectShots:
    id = "pyscenedetect"
    stage = "shot"
    label = "PySceneDetect (content / adaptive)"
    inputs: list = []

    def available(self) -> bool:
        return importlib.util.find_spec("scenedetect") is not None

    def config_schema(self) -> list[Field]:
        return [
            Field("detector", "Detector", "enum", "content", options=["content", "adaptive"],
                  help="content = fixed delta threshold (fast); adaptive = rolling-window "
                       "compare (robust to motion/lighting, slower)."),
            Field("threshold", "Threshold", "float", 27.0, min=1.0, max=255.0,
                  help="Cut sensitivity. Content detector ~27 (lower = more cuts); for the "
                       "adaptive detector use a much smaller value (~3)."),
            Field("min_scene_len_s", "Min shot length (s)", "float", 0.6, min=0.0, max=30.0,
                  help="Shots shorter than this are merged into the neighbour (debounces "
                       "flashes/quick flickers)."),
            Field("downscale", "Downscale factor", "int", 0, min=0, max=16,
                  help="Shrink frames before diffing. 0 = auto (chosen from resolution). "
                       "Higher = faster, slightly less precise boundaries."),
            Field("frame_skip", "Frame skip", "int", 0, min=0, max=10,
                  help="Analyse every Nth+1 frame (content detector only; ignored for "
                       "adaptive). >0 speeds detection but coarsens cut timing."),
        ]

    def run(self, ctx, media: dict, config: dict, inputs: dict) -> dict:
        from scenedetect import SceneManager, open_video
        from scenedetect.detectors import AdaptiveDetector, ContentDetector

        path = media["path"]
        ctx.report("opening video", 0.05)
        video = open_video(path)
        fps = float(video.frame_rate)
        duration = round(video.duration.seconds, 3)

        detector_name = str(config.get("detector", "content"))
        threshold = float(config.get("threshold", 27.0))
        min_len_s = float(config.get("min_scene_len_s", 0.6))
        min_frames = max(1, round(min_len_s * fps))
        downscale = int(config.get("downscale", 0))
        frame_skip = int(config.get("frame_skip", 0))

        if detector_name == "adaptive":
            detector = AdaptiveDetector(adaptive_threshold=threshold, min_scene_len=min_frames)
            frame_skip = 0  # frame_skip corrupts the adaptive rolling window
        else:
            detector = ContentDetector(threshold=threshold, min_scene_len=min_frames)

        sm = SceneManager()
        sm.add_detector(detector)
        if downscale > 0:
            sm.auto_downscale = False
            sm.downscale = downscale
        else:
            sm.auto_downscale = True

        ctx.check_cancel()
        ctx.report(f"detecting shots ({detector_name})", 0.2)
        sm.detect_scenes(video, frame_skip=frame_skip, show_progress=False)
        scenes = sm.get_scene_list()  # list of (start, end) FrameTimecode pairs

        if not scenes:
            # No cut found → the whole clip is one shot.
            items = [{"id": "shot-0", "type": "shot", "idx": 0,
                      "start": 0.0, "end": duration,
                      "start_frame": 0, "end_frame": int(round(duration * fps))}]
        else:
            items = [
                {"id": f"shot-{i}", "type": "shot", "idx": i,
                 "start": round(start.seconds, 3), "end": round(end.seconds, 3),
                 "start_frame": start.frame_num, "end_frame": end.frame_num}
                for i, (start, end) in enumerate(scenes)
            ]

        ctx.report(f"{len(items)} shots", 1.0)
        return {"kind": "shots", "items": items, "duration": duration, "fps": round(fps, 3)}


def builtin_engines() -> list:
    return [PySceneDetectShots()]
