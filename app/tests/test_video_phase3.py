"""Phase 3 video-pipeline tests:
  - the `shot` stage is registered with the right engines + (empty) inputs,
  - the fake shot engine runs through the spine (run -> drain -> inspect) and caches,
  - a real PySceneDetect roundtrip on an ffmpeg-generated clip with one hard cut
    (gated on both ffmpeg and scenedetect being available).
"""
from __future__ import annotations

import importlib.util
import shutil
import subprocess

import pytest

_HAS_FFMPEG = shutil.which("ffmpeg") is not None
_HAS_SCENEDETECT = importlib.util.find_spec("scenedetect") is not None


# --- registry / schema --------------------------------------------------------------

def test_shot_stage_registered(client):
    stages = client.get("/api/stages/schema").json()["stages"]
    assert "shot" in stages
    engs = stages["shot"]["engines"]
    assert "pyscenedetect" in engs and "fake-shots" in engs
    assert engs["pyscenedetect"]["inputs"] == []          # first box, no upstream
    assert engs["fake-shots"]["inputs"] == []
    keys = {f["key"] for f in engs["pyscenedetect"]["config"]}
    assert {"detector", "threshold", "min_scene_len_s", "downscale", "frame_skip"} <= keys


# --- fake shot engine through the spine ---------------------------------------------

def _run_shots(client, engine, config, duration=10.0):
    mid = client.post("/api/media", json={"path": "/x.mp4", "duration": duration}).json()["id"]
    client.post(f"/api/media/{mid}/stages/shot/run", json={"engine": engine, "config": config})
    client.post("/api/jobs/run")
    return mid, client.get(f"/api/media/{mid}/stages/shot").json()


def test_fake_shots_even_split_and_contract(client):
    _, res = _run_shots(client, "fake-shots", {"shot_len": 4.0}, duration=10.0)
    out = res["output"]
    assert out["kind"] == "shots" and out["duration"] == 10.0
    items = out["items"]
    # 10s / 4s -> shots [0-4], [4-8], [8-10]
    assert [(s["start"], s["end"]) for s in items] == [(0.0, 4.0), (4.0, 8.0), (8.0, 10.0)]
    assert all(s["type"] == "shot" and s["id"] == f"shot-{s['idx']}" for s in items)
    # tiling: contiguous, covers the whole duration
    assert items[0]["start"] == 0.0 and items[-1]["end"] == 10.0


def test_shot_run_is_cached(client):
    mid, _ = _run_shots(client, "fake-shots", {"shot_len": 5.0}, duration=10.0)
    # identical config -> cached (no recompute)
    r = client.post(f"/api/media/{mid}/stages/shot/run",
                    json={"engine": "fake-shots", "config": {"shot_len": 5.0}}).json()
    assert r["status"] == "cached"


# --- real PySceneDetect roundtrip (gated) -------------------------------------------

@pytest.mark.skipif(not (_HAS_FFMPEG and _HAS_SCENEDETECT),
                    reason="needs ffmpeg + scenedetect")
def test_pyscenedetect_finds_hard_cut(client, tmp_path):
    # 2s clip: 1s solid black then 1s solid white -> exactly one hard cut at ~1.0s.
    src = tmp_path / "cut.mp4"
    subprocess.run(
        ["ffmpeg", "-y",
         "-f", "lavfi", "-i", "color=c=black:s=320x240:d=1:r=10",
         "-f", "lavfi", "-i", "color=c=white:s=320x240:d=1:r=10",
         "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[v]",
         "-map", "[v]", "-pix_fmt", "yuv420p", str(src)],
        capture_output=True, check=True)

    mid = client.post("/api/media", json={"path": str(src)}).json()["id"]
    r = client.post(f"/api/media/{mid}/stages/shot/run",
                    json={"engine": "pyscenedetect",
                          "config": {"detector": "content", "threshold": 27.0,
                                     "min_scene_len_s": 0.3}})
    assert r.status_code == 200, r.text
    client.post("/api/jobs/run")

    res = client.get(f"/api/media/{mid}/stages/shot").json()
    assert res["active_run"]["status"] == "done", res["active_run"]
    items = res["output"]["items"]
    assert len(items) >= 2                          # the cut was found
    assert abs(items[0]["end"] - 1.0) < 0.3         # boundary near the black->white switch
    assert items[0]["start"] == 0.0                 # first shot starts at 0
    assert abs(items[-1]["end"] - 2.0) < 0.3        # last shot ends at clip duration


@pytest.mark.skipif(not (_HAS_FFMPEG and _HAS_SCENEDETECT),
                    reason="needs ffmpeg + scenedetect")
def test_scene_histogram_splits_distinct_settings(client, tmp_path):
    # black -> white -> black: 3 visually distinct, mutually-dissimilar shots. Centroid-linkage
    # must NOT collapse them (the bug we fixed) -> three separate scenes. (Non-adjacent blacks
    # can't merge: a scene is a CONTIGUOUS span of shots.)
    src = tmp_path / "bwb.mp4"
    subprocess.run(
        ["ffmpeg", "-y",
         "-f", "lavfi", "-i", "color=c=black:s=320x240:d=1:r=10",
         "-f", "lavfi", "-i", "color=c=white:s=320x240:d=1:r=10",
         "-f", "lavfi", "-i", "color=c=black:s=320x240:d=1:r=10",
         "-filter_complex", "[0:v][1:v][2:v]concat=n=3:v=1:a=0[v]",
         "-map", "[v]", "-pix_fmt", "yuv420p", str(src)],
        capture_output=True, check=True)

    mid = client.post("/api/media", json={"path": str(src)}).json()["id"]
    client.post(f"/api/media/{mid}/stages/shot/run",
                json={"engine": "pyscenedetect",
                      "config": {"detector": "content", "threshold": 27.0, "min_scene_len_s": 0.3}})
    client.post("/api/jobs/run")
    shots = client.get(f"/api/media/{mid}/stages/shot").json()["output"]["items"]
    assert len(shots) == 3, [(s["start"], s["end"]) for s in shots]

    r = client.post(f"/api/media/{mid}/stages/scene/run",
                    json={"engine": "scene-histogram",
                          "config": {"threshold": 0.7, "samples_per_shot": 2}})
    assert r.status_code == 200, r.text
    client.post("/api/jobs/run")
    res = client.get(f"/api/media/{mid}/stages/scene").json()
    assert res["active_run"]["status"] == "done", res["active_run"]
    scenes = res["output"]["items"]
    assert len(scenes) == 3                          # distinct settings -> not collapsed
    assert [s["shots"] for s in scenes] == [[0], [1], [2]]
