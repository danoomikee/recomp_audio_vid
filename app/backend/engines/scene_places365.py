"""Scene grouping — Places365 "place" features (roadmap §5, stage C2).

The dedicated *background/place* descriptor from the scene-segmentation literature: a ResNet
trained on Places365 (Zhou et al.) to recognise locations ("battlefield, bedroom, street, …").
Its penultimate 512-d features encode *where* a shot is, independent of the people in front of
the camera — exactly the "background context" signal for scene boundaries, and the `place`
stream of LGSS (Rao et al., CVPR 2020). More targeted at location than CLIP's general
semantics; smaller too (ResNet18 ≈ 45 MB).

Shots are embedded by mean-pooling these features over a few sampled frames, then grouped with
the shared algorithm (`osg` by default). CPU-friendly. Needs torchvision; the Places365
checkpoint downloads once from the (overridable) `weights_url`.

Licence: Places365 models are released under CC BY (MIT-compatible for use).
"""
from __future__ import annotations

import importlib.util

from .base import Field
from .video_core import assign_scenes, sample_times, scene_grouping_fields, scenes_from_assignment

DEFAULT_WEIGHTS = "http://places2.csail.mit.edu/models_places365/resnet18_places365.pth.tar"


class ScenePlaces365:
    id = "scene-places365"
    stage = "scene"
    label = "Scene grouping (Places365 place features)"
    inputs = ["shot"]

    def available(self) -> bool:
        return (importlib.util.find_spec("torchvision") is not None
                and importlib.util.find_spec("cv2") is not None)

    def config_schema(self) -> list[Field]:
        return [
            Field("arch", "Backbone", "enum", "resnet18", options=["resnet18", "resnet50"]),
            Field("weights_url", "Places365 weights URL", "str", DEFAULT_WEIGHTS,
                  help="Checkpoint downloaded + cached on first use (resnet18 ≈ 45MB)."),
            Field("samples_per_shot", "Frames sampled per shot", "int", 3, min=1, max=15),
            Field("threshold", "Similarity threshold", "float", 0.6, min=0.1, max=0.99,
                  help="Centroid grouping only: cosine similarity (place-feature space)."),
            *scene_grouping_fields(),
        ]

    def run(self, ctx, media: dict, config: dict, inputs: dict) -> dict:
        import cv2
        import torch
        from PIL import Image

        shots = inputs["shot"]["items"]
        duration = inputs["shot"].get("duration")
        n_samples = int(config.get("samples_per_shot", 3))
        device = (ctx.settings or {}).get("device", "cpu")

        ctx.report("loading Places365 backbone", 0.02)
        model, preprocess = self._load(config, torch, device)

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
            threshold=float(config.get("threshold", 0.6)),
            num_scenes=int(config.get("num_scenes", 0)),
            penalty=float(config.get("osg_penalty", 0.3)))
        items = scenes_from_assignment(shots, scene_of)
        ctx.report(f"{len(items)} scenes from {len(shots)} shots", 1.0)
        return {"kind": "scenes", "items": items, "duration": duration}

    def _load(self, config, torch, device):
        import torchvision.transforms as T
        from torchvision import models

        arch = str(config.get("arch", "resnet18"))
        url = str(config.get("weights_url", DEFAULT_WEIGHTS))
        model = getattr(models, arch)(num_classes=365)
        ckpt = torch.hub.load_state_dict_from_url(url, map_location="cpu", progress=True)
        state = {k.replace("module.", ""): v for k, v in ckpt["state_dict"].items()}
        model.load_state_dict(state)
        model.fc = torch.nn.Identity()  # expose the penultimate 512-d place features
        model.eval().to(device)
        preprocess = T.Compose([
            T.Resize(256), T.CenterCrop(224), T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        return model, preprocess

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
            feats = model(batch)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            mean = feats.mean(dim=0)
            mean = mean / mean.norm()
        return mean.cpu().tolist()


def builtin_engines() -> list:
    return [ScenePlaces365()]
