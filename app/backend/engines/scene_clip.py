"""Scene grouping — CLIP-embedding engine (roadmap §5, stage C2). **Recommended default.**

Each shot is embedded by mean-pooling CLIP image features over a few sampled frames, then the
shared grouping algorithm (`osg` by default, `centroid` optional) merges consecutive shots
that share a setting.

Why CLIP over the HSV-histogram fallback: CLIP encodes *semantic* scene content, so two camera
angles of the same room (a podcast back-and-forth) land close together while genuinely
different places (a war street vs. an indoor phone call) land far apart — the exact
discrimination colour histograms can't make. Validated need: on a real clip an obvious dark
"different scene" still merged under HSV; CLIP separates it.

Runs on CPU (ViT-B-32 ≈ 340 MB, downloads once via open_clip). `pip install open_clip_torch`.
Licence: open_clip is MIT; OpenAI CLIP weights are MIT.
"""
from __future__ import annotations

import importlib.util

from .base import Field
from .video_core import assign_scenes, sample_times, scene_grouping_fields, scenes_from_assignment


class SceneCLIP:
    id = "scene-clip"
    stage = "scene"
    label = "Scene grouping (CLIP embedding)"
    inputs = ["shot"]

    def available(self) -> bool:
        return (importlib.util.find_spec("open_clip") is not None
                and importlib.util.find_spec("cv2") is not None)

    def config_schema(self) -> list[Field]:
        return [
            Field("model", "CLIP model", "str", "ViT-B-32",
                  help="open_clip architecture name."),
            Field("pretrained", "Pretrained weights", "str", "openai",
                  help="open_clip pretrained tag (e.g. openai, laion2b_s34b_b79k)."),
            Field("samples_per_shot", "Frames sampled per shot", "int", 3, min=1, max=15),
            Field("threshold", "Similarity threshold", "float", 0.8, min=0.1, max=0.99,
                  help="Centroid grouping only: cosine similarity (CLIP space) above which a "
                       "shot joins the current scene."),
            *scene_grouping_fields(),
        ]

    def run(self, ctx, media: dict, config: dict, inputs: dict) -> dict:
        import cv2
        import open_clip
        import torch
        from PIL import Image

        shots = inputs["shot"]["items"]
        duration = inputs["shot"].get("duration")
        model_name = str(config.get("model", "ViT-B-32"))
        pretrained = str(config.get("pretrained", "openai"))
        n_samples = int(config.get("samples_per_shot", 3))
        device = (ctx.settings or {}).get("device", "cpu")

        ctx.report(f"loading CLIP {model_name}/{pretrained}", 0.02)
        model, _, preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, device=device)
        model.eval()

        cap = cv2.VideoCapture(media["path"])
        if not cap.isOpened():
            raise RuntimeError(f"could not open video: {media['path']}")
        try:
            embeddings = []
            for i, sh in enumerate(shots):
                ctx.check_cancel()
                ctx.report(f"embedding shot {i + 1}/{len(shots)}", (i + 1) / max(1, len(shots)))
                embeddings.append(
                    self._shot_embedding(cap, cv2, torch, Image, model, preprocess, sh,
                                         n_samples, device))
        finally:
            cap.release()

        scene_of = assign_scenes(
            embeddings, grouping=str(config.get("grouping", "osg")),
            threshold=float(config.get("threshold", 0.8)),
            num_scenes=int(config.get("num_scenes", 0)),
            penalty=float(config.get("osg_penalty", 0.3)))
        items = scenes_from_assignment(shots, scene_of)
        ctx.report(f"{len(items)} scenes from {len(shots)} shots", 1.0)
        return {"kind": "scenes", "items": items, "duration": duration}

    def _shot_embedding(self, cap, cv2, torch, Image, model, preprocess, shot, n_samples, device):
        tensors = []
        for t in sample_times(shot["start"], shot["end"], n_samples):
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            tensors.append(preprocess(Image.fromarray(rgb)))
        if not tensors:
            return [0.0]
        batch = torch.stack(tensors).to(device)
        with torch.no_grad():
            feats = model.encode_image(batch)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            mean = feats.mean(dim=0)
            mean = mean / mean.norm()
        return mean.cpu().tolist()


def builtin_engines() -> list:
    return [SceneCLIP()]
