"""Pure helpers shared by the video pipeline (scene / person / face).

No heavy deps — just math over plain lists — so the algorithmic core of each video stage
is unit-testable without decoding a frame or loading a model (mirrors `alignment_core.py`
for the audio side). Boxes are `[x1, y1, x2, y2]` in pixels; embeddings are plain float
lists; spans are `(start_s, end_s)` tuples.

Holds the bits that are easy to get subtly wrong and that we want pinned by tests:
  - IoU / containment geometry (track ↔ face association),
  - cosine similarity + greedy embedding clustering (cast identification),
  - confidence-weighted voting (per-track gender),
  - span coalescing + total presence time (character timelines),
  - splitting tracker output at shot boundaries (identity must not cross a cut).
"""
from __future__ import annotations

import math

from .base import Field


# --- geometry -----------------------------------------------------------------------

def box_area(b) -> float:
    w = max(0.0, b[2] - b[0])
    h = max(0.0, b[3] - b[1])
    return w * h


def intersection_area(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def iou(a, b) -> float:
    inter = intersection_area(a, b)
    if inter <= 0.0:
        return 0.0
    union = box_area(a) + box_area(b) - inter
    return inter / union if union > 0 else 0.0


def contains_ratio(inner, outer) -> float:
    """Fraction of `inner`'s area that falls inside `outer` (1.0 = fully contained).

    Used to attach a detected face to the person track whose body box best encloses it.
    """
    area = box_area(inner)
    if area <= 0.0:
        return 0.0
    return intersection_area(inner, outer) / area


# --- embeddings ---------------------------------------------------------------------

def l2_normalize(v) -> list[float]:
    norm = math.sqrt(sum(x * x for x in v))
    if norm == 0.0:
        return [0.0] * len(v)
    return [x / norm for x in v]


def cosine_similarity(a, b) -> float:
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / (na * nb)


def cluster_embeddings(embeddings, threshold: float = 0.5, review_margin: float = 0.05):
    """Greedy single-pass clustering of embeddings into identities.

    For each embedding (in order) we compare to every existing cluster centroid:
      - best similarity ≥ threshold              → join that cluster,
      - threshold > best ≥ threshold-review_margin → join, but flag for human review,
      - otherwise                                 → start a new cluster.
    Centroids are running means (re-normalized). Deterministic given input order.

    Returns `(labels, review_flags)`: `labels[i]` is the 0-based cluster id of embedding i
    (in order of first appearance); `review_flags[i]` is True when the assignment was within
    `review_margin` of the threshold (a near-miss the owner should eyeball).
    """
    centroids: list[list[float]] = []
    sums: list[list[float]] = []
    counts: list[int] = []
    labels: list[int] = []
    review_flags: list[bool] = []

    for emb in embeddings:
        best_sim, best = -1.0, -1
        for ci, c in enumerate(centroids):
            sim = cosine_similarity(emb, c)
            if sim > best_sim:
                best_sim, best = sim, ci
        if best >= 0 and best_sim >= threshold - review_margin:
            labels.append(best)
            review_flags.append(best_sim < threshold)
            sums[best] = [s + e for s, e in zip(sums[best], emb)]
            counts[best] += 1
            centroids[best] = l2_normalize([s / counts[best] for s in sums[best]])
        else:
            labels.append(len(centroids))
            review_flags.append(False)
            centroids.append(l2_normalize(list(emb)))
            sums.append(list(emb))
            counts.append(1)
    return labels, review_flags


# --- voting -------------------------------------------------------------------------

def weighted_vote(items):
    """`items` = [(label, weight), ...] → (winning_label, confidence in [0,1]).

    Confidence is the winner's share of total weight. Returns (None, 0.0) when empty.
    Used to settle a track's gender from its per-frame predictions weighted by det score.
    """
    totals: dict = {}
    total = 0.0
    for label, weight in items:
        if label is None:
            continue
        totals[label] = totals.get(label, 0.0) + weight
        total += weight
    if not totals or total <= 0.0:
        return None, 0.0
    label = max(totals, key=lambda k: totals[k])
    return label, totals[label] / total


# --- spans --------------------------------------------------------------------------

def coalesce_spans(spans, max_gap: float = 0.0):
    """Merge overlapping / near-adjacent `(start, end)` spans. Gaps ≤ `max_gap` are bridged.

    Returns a new sorted list of disjoint spans. Inputs need not be sorted.
    """
    cleaned = [(float(s), float(e)) for s, e in spans if e > s]
    if not cleaned:
        return []
    cleaned.sort()
    merged = [list(cleaned[0])]
    for s, e in cleaned[1:]:
        if s <= merged[-1][1] + max_gap:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [(round(s, 3), round(e, 3)) for s, e in merged]


def total_span(spans) -> float:
    """Total covered duration after coalescing (no double-counting overlaps)."""
    return round(sum(e - s for s, e in coalesce_spans(spans)), 3)


# --- shot -> scene grouping ---------------------------------------------------------

def sample_times(start, end, n):
    """`n` evenly interior-spaced sample timestamps within [start, end)."""
    if n <= 1 or end <= start:
        return [(start + end) / 2.0]
    step = (end - start) / (n + 1)
    return [start + step * (k + 1) for k in range(n)]


def group_shots_into_scenes(embeddings, threshold: float = 0.6):
    """Assign each shot to a contiguous scene by *centroid-linkage* clustering.

    A shot joins the current scene when its cosine similarity to the scene's running mean
    embedding (centroid) is ≥ `threshold`; otherwise it opens a new scene. Scenes are
    contiguous spans of consecutive shots by construction, and the comparison is against the
    *whole scene so far* (not just the previous shot) — so it does NOT chain the way a
    single-linkage window does (which collapsed real footage into one scene). With a semantic
    embedding (CLIP) this merges same-place shots — e.g. a podcast cutting between two cameras
    in one room — and splits genuinely different places. Returns `scene_of[i]` (0-based ids).
    """
    if not embeddings:
        return []
    scene_of = [0]
    centroid_sum = list(embeddings[0])
    count = 1
    scene = 0
    for emb in embeddings[1:]:
        centroid = [c / count for c in centroid_sum]
        if cosine_similarity(emb, centroid) >= threshold:
            centroid_sum = [s + x for s, x in zip(centroid_sum, emb)]
            count += 1
        else:
            scene += 1
            centroid_sum = list(emb)
            count = 1
        scene_of.append(scene)
    return scene_of


def optimal_sequential_grouping(embeddings, num_scenes: int = 0, penalty: float = 0.3):
    """Globally-optimal contiguous shot→scene grouping by dynamic programming (OSG).

    After Rotman, Porat & Ashour (IEEE ISM 2016): rather than greedily linking shots, find the
    partition into contiguous scenes that minimises total within-scene distortion. Each scene's
    cost is its centroid distortion `Σ_i (1 − cos(emb_i, centroid))`; with L2-normalized
    embeddings this equals `blocklen − ‖Σ emb‖`, computed in O(1) from prefix sums — so the DP
    is O(n²·d). Globally optimal and contiguous, so it cannot chain the whole video into one
    scene the way greedy linkage can.

    `num_scenes>0` fixes the scene count (classic OSG DP[k][i]); otherwise the number of scenes
    is chosen automatically by a per-scene `penalty` (higher → fewer scenes), a more intuitive
    knob than a cosine threshold. Returns `scene_of[i]` (0-based ids).
    """
    n = len(embeddings)
    if n == 0:
        return []
    if n == 1:
        return [0]
    embs = [l2_normalize(e) for e in embeddings]
    d = len(embs[0])
    prefix = [[0.0] * d]
    for e in embs:
        prefix.append([prefix[-1][k] + e[k] for k in range(d)])

    def block_cost(a, b):  # inclusive [a, b]: blocklen − ‖Σ emb‖
        seglen = b - a + 1
        norm = math.sqrt(sum((prefix[b + 1][k] - prefix[a][k]) ** 2 for k in range(d)))
        return seglen - norm

    if num_scenes and num_scenes > 0:
        bounds = _osg_fixed_k(block_cost, n, min(int(num_scenes), n))
    else:
        bounds = _osg_penalized(block_cost, n, penalty)
    scene_of = [0] * n
    for sid, (a, b) in enumerate(bounds):
        for x in range(a, b + 1):
            scene_of[x] = sid
    return scene_of


def _osg_penalized(block_cost, n, penalty):
    inf = float("inf")
    dp = [inf] * (n + 1)
    prev = [-1] * (n + 1)
    dp[0] = 0.0
    for i in range(1, n + 1):
        for j in range(i):
            c = dp[j] + block_cost(j, i - 1) + penalty
            if c < dp[i]:
                dp[i], prev[i] = c, j
    return _backtrack(prev, n)


def _osg_fixed_k(block_cost, n, k):
    inf = float("inf")
    dp = [[inf] * (n + 1) for _ in range(k + 1)]
    prev = [[-1] * (n + 1) for _ in range(k + 1)]
    dp[0][0] = 0.0
    for kk in range(1, k + 1):
        for i in range(kk, n + 1):
            for j in range(kk - 1, i):
                if dp[kk - 1][j] == inf:
                    continue
                c = dp[kk - 1][j] + block_cost(j, i - 1)
                if c < dp[kk][i]:
                    dp[kk][i], prev[kk][i] = c, j
    bounds = []
    i, kk = n, k
    while kk > 0:
        j = prev[kk][i]
        bounds.append((j, i - 1))
        i, kk = j, kk - 1
    bounds.reverse()
    return bounds


def _backtrack(prev, n):
    bounds = []
    i = n
    while i > 0:
        j = prev[i]
        bounds.append((j, i - 1))
        i = j
    bounds.reverse()
    return bounds


def scene_grouping_fields() -> list:
    """Config fields shared by every scene engine (the grouping algorithm + its knobs)."""
    return [
        Field("grouping", "Grouping algorithm", "enum", "osg", options=["osg", "centroid"],
              help="osg = globally-optimal dynamic programming (recommended); "
                   "centroid = fast greedy single-pass."),
        Field("num_scenes", "Number of scenes", "int", 0, min=0, max=500,
              help="OSG only. 0 = auto (chosen by penalty); set >0 to force a scene count."),
        Field("osg_penalty", "OSG penalty", "float", 0.3, min=0.0, max=10.0,
              help="OSG auto mode. Min distortion reduction to justify a new scene; "
                   "higher = fewer, coarser scenes. Lower it if scenes are under-split."),
    ]


def assign_scenes(embeddings, grouping: str = "osg", threshold: float = 0.6,
                  num_scenes: int = 0, penalty: float = 0.3):
    """Dispatch to the chosen grouping algorithm (shared by all scene engines)."""
    if grouping == "centroid":
        return group_shots_into_scenes(embeddings, threshold)
    return optimal_sequential_grouping(embeddings, num_scenes, penalty)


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


# --- tracker output → shot-bounded tracks -------------------------------------------

def split_tracks_by_shot(detections, shots):
    """Group per-frame detections into tracks, splitting at shot boundaries.

    `detections`: list of `{"t", "track_id", "box", "conf"}` (one per detected instance
    per sampled frame). `shots`: list of `{"idx","start","end"}`. A raw tracker id that
    survives across a cut is split into separate tracks per shot — identity across a cut is
    the face stage's job, not the tracker's.

    Returns tracks: `[{"track_id", "shot_idx", "start", "end", "n", "box" (mean),
    "frames":[{"t","box","conf"}...]}]`, ordered by (shot_idx, start).
    """
    def shot_of(t):
        for sh in shots:
            if sh["start"] <= t < sh["end"]:
                return sh["idx"]
        # tail frame exactly at duration → last shot
        return shots[-1]["idx"] if shots else 0

    groups: dict = {}
    for d in detections:
        key = (shot_of(d["t"]), d["track_id"])
        groups.setdefault(key, []).append(d)

    tracks = []
    for (shot_idx, track_id), dets in groups.items():
        dets.sort(key=lambda d: d["t"])
        n = len(dets)
        mean_box = [round(sum(d["box"][i] for d in dets) / n, 2) for i in range(4)]
        tracks.append({
            "track_id": track_id,
            "shot_idx": shot_idx,
            "start": round(dets[0]["t"], 3),
            "end": round(dets[-1]["t"], 3),
            "n": n,
            "box": mean_box,
            "frames": [{"t": round(d["t"], 3), "box": d["box"], "conf": round(d.get("conf", 1.0), 4)}
                       for d in dets],
        })
    tracks.sort(key=lambda tr: (tr["shot_idx"], tr["start"]))
    return tracks
