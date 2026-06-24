"""Face recognition + cast clustering — video pipeline stage C4 (roadmap §5).

For each *person track* (from C3) we sample a few frames, run InsightFace `buffalo_l`
(detection + 512-d ArcFace embedding + gender/age head, ONNX/CPU) and attach the face that
best sits inside the person's body box. A track is summarised by its mean embedding, a
confidence-weighted gender vote, and mean age. Finally all tracks are clustered by cosine
similarity into *cast identities* — the same person across different shots/scenes — with a
near-threshold review flag so the owner can confirm the ambiguous merges.

Pure, tested helpers (no model, no decode): `pick_face_for_person`, `summarize_track`.
Cast clustering reuses `video_core.cluster_embeddings`.

Licence: InsightFace `buffalo_l` is released for non-commercial research use — fine for the
owner's personal/non-distributed use. Models download on first run.
"""
from __future__ import annotations

import importlib.util

from .base import Field
from .video_core import cluster_embeddings, contains_ratio, l2_normalize, weighted_vote


def pick_face_for_person(faces, person_box, min_contain: float = 0.5):
    """Return the face most enclosed by `person_box` (≥ `min_contain`), else None.

    `faces`: list of dicts with at least `box`; ties broken by `det_score`.
    """
    best, best_key = None, (min_contain, 0.0)
    for f in faces:
        ratio = contains_ratio(f["box"], person_box)
        key = (ratio, f.get("det_score", 0.0))
        if ratio >= min_contain and key > best_key:
            best, best_key = f, key
    return best


def summarize_track(face_samples):
    """Reduce a track's per-frame face hits to one summary.

    `face_samples`: [{embedding, gender, age, det_score}]. Returns None if empty, else
    `{embedding (mean, L2-normalized), gender, gender_conf, age, n_faces}`.
    """
    if not face_samples:
        return None
    dim = len(face_samples[0]["embedding"])
    acc = [0.0] * dim
    for f in face_samples:
        for i, x in enumerate(f["embedding"]):
            acc[i] += x
    embedding = l2_normalize([a / len(face_samples) for a in acc])

    gender, gender_conf = weighted_vote(
        [(f.get("gender"), f.get("det_score", 1.0)) for f in face_samples])
    ages = [f["age"] for f in face_samples if f.get("age") is not None]
    age = round(sum(ages) / len(ages), 1) if ages else None
    return {"embedding": embedding, "gender": gender,
            "gender_conf": round(gender_conf, 4), "age": age, "n_faces": len(face_samples)}


class FaceInsightFace:
    id = "insightface-buffalo"
    stage = "face"
    label = "InsightFace buffalo_l (embedding + gender)"
    inputs = ["person", "shot"]

    def available(self) -> bool:
        return importlib.util.find_spec("insightface") is not None

    def config_schema(self) -> list[Field]:
        return [
            Field("model", "Model pack", "str", "buffalo_l",
                  help="InsightFace pack (buffalo_l has the gender/age head)."),
            Field("det_size", "Detector size (px)", "int", 640, min=160, max=1024),
            Field("samples_per_track", "Frames sampled per track", "int", 5, min=1, max=30),
            Field("min_contain", "Min face-in-body overlap", "float", 0.5, min=0.1, max=1.0,
                  help="Fraction of the face box that must sit inside the person box to attach."),
            Field("cluster_threshold", "Same-identity similarity", "float", 0.5, min=0.1, max=0.95,
                  help="Cosine similarity above which two tracks are the same person."),
            Field("review_margin", "Review margin", "float", 0.05, min=0.0, max=0.3,
                  help="Merges within this margin of the threshold are flagged for review."),
        ]

    def run(self, ctx, media: dict, config: dict, inputs: dict) -> dict:
        import cv2

        person_tracks = inputs["person"]["items"]
        duration = inputs["person"].get("duration")
        det_size = int(config.get("det_size", 640))
        n_samples = int(config.get("samples_per_track", 5))
        min_contain = float(config.get("min_contain", 0.5))
        threshold = float(config.get("cluster_threshold", 0.5))
        review_margin = float(config.get("review_margin", 0.05))

        app = self._load(config, det_size)
        cap = cv2.VideoCapture(media["path"])
        if not cap.isOpened():
            raise RuntimeError(f"could not open video: {media['path']}")

        summaries: list[dict] = []
        try:
            for ti, track in enumerate(person_tracks):
                ctx.check_cancel()
                ctx.report(f"faces in track {ti + 1}/{len(person_tracks)}",
                           (ti + 1) / max(1, len(person_tracks)))
                samples = _pick_frames(track["frames"], n_samples)
                hits = []
                for fr in samples:
                    cap.set(cv2.CAP_PROP_POS_MSEC, fr["t"] * 1000.0)
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        continue
                    faces = [_face_dict(f) for f in app.get(frame)]
                    chosen = pick_face_for_person(faces, fr["box"], min_contain)
                    if chosen:
                        hits.append(chosen)
                summary = summarize_track(hits)
                if summary:
                    summary["track"] = track
                    summaries.append(summary)
        finally:
            cap.release()

        # cluster track mean-embeddings into cast identities
        labels, review = cluster_embeddings(
            [s["embedding"] for s in summaries], threshold, review_margin) if summaries else ([], [])

        items, identities = [], {}
        for s, label, rflag in zip(summaries, labels, review):
            tr = s["track"]
            identity_id = f"id-{label}"
            items.append({
                "id": f"face-{tr['id']}", "type": "face_track",
                "person_track_id": tr["id"], "shot_idx": tr["shot_idx"],
                "start": tr["start"], "end": tr["end"], "box": tr["box"],
                "identity_id": identity_id, "gender": s["gender"],
                "gender_conf": s["gender_conf"], "age": s["age"],
                "n_faces": s["n_faces"], "review": bool(rflag),
                "embedding": [round(x, 5) for x in s["embedding"]],
            })
            idn = identities.setdefault(identity_id, {"identity_id": identity_id, "n_tracks": 0,
                                                      "genders": [], "review": False})
            idn["n_tracks"] += 1
            idn["genders"].append((s["gender"], s["gender_conf"]))
            idn["review"] = idn["review"] or bool(rflag)

        identity_list = []
        for idn in identities.values():
            gender, gconf = weighted_vote(idn["genders"])
            identity_list.append({"identity_id": idn["identity_id"], "n_tracks": idn["n_tracks"],
                                  "gender": gender, "gender_conf": round(gconf, 4),
                                  "review": idn["review"]})

        ctx.report(f"{len(items)} face tracks, {len(identity_list)} identities", 1.0)
        return {"kind": "face_tracks", "items": items,
                "identities": identity_list, "duration": duration}

    def _load(self, config, det_size):
        from insightface.app import FaceAnalysis
        app = FaceAnalysis(name=str(config.get("model", "buffalo_l")),
                           providers=["CPUExecutionProvider"])
        app.prepare(ctx_id=-1, det_size=(det_size, det_size))
        return app


def _gender_label(face) -> str | None:
    sex = getattr(face, "sex", None)
    if sex in ("M", "F"):
        return "male" if sex == "M" else "female"
    g = getattr(face, "gender", None)
    if g is None:
        return None
    return "male" if int(g) == 1 else "female"


def _face_dict(face) -> dict:
    emb = getattr(face, "normed_embedding", None)
    emb = emb if emb is not None else getattr(face, "embedding")
    return {"box": [round(float(v), 2) for v in face.bbox],
            "embedding": [float(x) for x in emb],
            "gender": _gender_label(face),
            "age": (int(face.age) if getattr(face, "age", None) is not None else None),
            "det_score": float(getattr(face, "det_score", 1.0))}


def _pick_frames(frames, n):
    if not frames or n >= len(frames):
        return frames
    step = len(frames) / n
    return [frames[min(len(frames) - 1, int(k * step))] for k in range(n)]


def builtin_engines() -> list:
    return [FaceInsightFace()]
