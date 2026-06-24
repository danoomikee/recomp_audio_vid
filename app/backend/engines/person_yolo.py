"""Person detection + tracking — video pipeline stage C3 (roadmap §5).

YOLO11n detects people per frame; ByteTrack links them across frames into tracks. We sample
a few frames per second (not every frame — this runs on a low-spec laptop) and decode frames
ourselves with OpenCV so each detection carries an exact timestamp; ultralytics just does the
detect+track on each frame. Raw tracker ids are then split at shot boundaries by the tested
`split_tracks_by_shot` (a tracker id that survives a cut is two different shots' worth of
person, and stitching identity across cuts is the face stage's job).

A *person track* = one person's body box over one shot. It feeds the face stage (where to
look for a face), the character profiler (presence spans), and later vertical reframing.

Licence: Ultralytics YOLO11 is AGPL-3.0 — fine for personal / non-distributed use (swap to
YOLOX / YOLO-NAS if you ever distribute). Model weight `yolo11n.pt` downloads on first run.
"""
from __future__ import annotations

import importlib.util

from .base import Field
from .video_core import split_tracks_by_shot

PERSON_CLASS = 0  # COCO 'person'


class PersonYOLO:
    id = "yolo-bytetrack"
    stage = "person"
    label = "YOLO11n + ByteTrack"
    inputs = ["shot"]

    def available(self) -> bool:
        return (importlib.util.find_spec("ultralytics") is not None
                and importlib.util.find_spec("cv2") is not None)

    def config_schema(self) -> list[Field]:
        return [
            Field("model", "Detector weights", "str", "yolo11n.pt",
                  help="Ultralytics weights id/path (n=nano, fastest on CPU)."),
            Field("sample_fps", "Sample rate (fps)", "float", 4.0, min=0.5, max=30.0,
                  help="Frames analysed per second. 3–5 is plenty for tracking and keeps CPU low."),
            Field("conf", "Confidence threshold", "float", 0.3, min=0.05, max=0.9),
            Field("imgsz", "Inference size (px)", "int", 640, min=160, max=1280,
                  help="Frames are resized to this for inference. Lower = faster."),
            Field("min_track_frames", "Min frames per track", "int", 2, min=1, max=30,
                  help="Drop blink tracks seen in fewer sampled frames than this."),
            Field("tracker", "Tracker", "enum", "bytetrack.yaml",
                  options=["bytetrack.yaml", "botsort.yaml"]),
        ]

    def run(self, ctx, media: dict, config: dict, inputs: dict) -> dict:
        import cv2
        from ultralytics import YOLO

        shots = inputs["shot"]["items"]
        duration = inputs["shot"].get("duration")
        model_id = str(config.get("model", "yolo11n.pt"))
        sample_fps = float(config.get("sample_fps", 4.0))
        conf = float(config.get("conf", 0.3))
        imgsz = int(config.get("imgsz", 640))
        tracker = str(config.get("tracker", "bytetrack.yaml"))
        min_track_frames = int(config.get("min_track_frames", 2))

        device = (ctx.settings or {}).get("device", "cpu")
        ctx.report(f"loading {model_id}", 0.02)
        model = YOLO(model_id)

        cap = cv2.VideoCapture(media["path"])
        if not cap.isOpened():
            raise RuntimeError(f"could not open video: {media['path']}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        step = max(1, round(fps / sample_fps))

        detections: list[dict] = []
        idx = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if idx % step == 0:
                    t = idx / fps
                    res = model.track(frame, persist=True, classes=[PERSON_CLASS], conf=conf,
                                      imgsz=imgsz, tracker=tracker, device=device,
                                      verbose=False)[0]
                    detections.extend(_results_to_dets(res, t))
                    if total:
                        ctx.report(f"frame {idx}/{total}", min(0.98, idx / total))
                        ctx.check_cancel()
                idx += 1
        finally:
            cap.release()

        tracks = split_tracks_by_shot(detections, shots)
        tracks = [t for t in tracks if t["n"] >= min_track_frames]
        items = []
        for t in tracks:
            t["id"] = f"person-{t['shot_idx']}-{t['track_id']}"
            t["type"] = "person_track"
            items.append(t)
        ctx.report(f"{len(items)} person tracks", 1.0)
        return {"kind": "person_tracks", "items": items, "duration": duration, "fps": round(fps, 3)}


def _results_to_dets(res, t):
    """Flatten one ultralytics Results frame into [{t, track_id, box, conf}] (tracked only)."""
    out = []
    boxes = getattr(res, "boxes", None)
    if boxes is None or boxes.id is None:
        return out
    ids = boxes.id.int().tolist()
    xyxy = boxes.xyxy.tolist()
    confs = boxes.conf.tolist()
    for tid, box, c in zip(ids, xyxy, confs):
        out.append({"t": t, "track_id": int(tid),
                    "box": [round(float(v), 2) for v in box], "conf": float(c)})
    return out


def builtin_engines() -> list:
    return [PersonYOLO()]
