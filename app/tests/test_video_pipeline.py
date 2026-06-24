"""Phase 3 video pipeline — scene grouping, face helpers, the character profiler, and a
full fake-engine run through the whole chain (shot -> scene -> person -> face -> profile).

Pure logic is tested directly; the spine/profiler is exercised end-to-end via the fake
engines (no models, no frame decode) over a synthetic two-person "podcast".
"""
from __future__ import annotations

import pytest

from backend import profile
from backend.engines import face_insightface as fi
from backend.engines import scene_histogram as sh


# --- C2: scene grouping (pure) ------------------------------------------------------

def test_group_shots_podcast_abab_is_one_scene():
    A, B, C = [1, 0, 0], [0, 1, 0], [0, 0, 1]
    # A/B/A/B back-and-forth (one conversation) then a different setting C/C
    scene_of = sh.group_shots_into_scenes([A, B, A, B, C, C], threshold=0.6, lookback=3)
    assert scene_of == [0, 0, 0, 0, 1, 1]


def test_group_shots_single_and_unrelated():
    assert sh.group_shots_into_scenes([[1, 0]], threshold=0.6, lookback=3) == [0]
    # two dissimilar adjacent shots -> two scenes
    assert sh.group_shots_into_scenes([[1, 0], [0, 1]], threshold=0.6, lookback=3) == [0, 1]


def test_group_shots_respects_lookback_window():
    A, X = [1, 0], [0, 1]
    # A ... A separated by 3 unrelated shots; lookback=2 can't bridge -> separate scenes
    seq = [A, X, X, X, A]
    out = sh.group_shots_into_scenes(seq, threshold=0.6, lookback=2)
    assert out[0] == 0 and out[4] != 0


def test_scenes_from_assignment_spans_shots():
    shots = [{"idx": 0, "start": 0.0, "end": 2.0}, {"idx": 1, "start": 2.0, "end": 4.0},
             {"idx": 2, "start": 4.0, "end": 6.0}]
    items = sh.scenes_from_assignment(shots, [0, 0, 1])
    assert [(s["start"], s["end"], s["shots"]) for s in items] == [
        (0.0, 4.0, [0, 1]), (4.0, 6.0, [2])]
    assert items[0]["n_shots"] == 2


# --- C4: face helpers (pure) --------------------------------------------------------

def test_pick_face_for_person_chooses_best_contained():
    person = [0, 0, 100, 200]
    inside = {"box": [10, 10, 30, 40], "det_score": 0.9}
    mostly_out = {"box": [90, 10, 140, 40], "det_score": 0.99}   # half outside
    assert fi.pick_face_for_person([mostly_out, inside], person, min_contain=0.5) is inside
    # nothing sufficiently contained -> None
    assert fi.pick_face_for_person([mostly_out], person, min_contain=0.9) is None


def test_pick_face_tie_breaks_on_det_score():
    person = [0, 0, 100, 100]
    a = {"box": [0, 0, 20, 20], "det_score": 0.6}
    b = {"box": [0, 0, 20, 20], "det_score": 0.95}   # same containment, higher score
    assert fi.pick_face_for_person([a, b], person, min_contain=0.5) is b


def test_summarize_track_means_and_gender_vote():
    samples = [
        {"embedding": [1.0, 0.0], "gender": "male", "age": 30, "det_score": 0.9},
        {"embedding": [1.0, 0.0], "gender": "male", "age": 40, "det_score": 0.8},
        {"embedding": [0.0, 1.0], "gender": "female", "age": 20, "det_score": 0.2},
    ]
    s = fi.summarize_track(samples)
    assert s["gender"] == "male"                      # outvoted by weighted score
    assert s["age"] == 30.0
    assert s["n_faces"] == 3
    assert s["embedding"] == pytest.approx([0.8944, 0.4472], abs=1e-3)  # L2-normalized mean
    assert fi.summarize_track([]) is None


# --- C5: profiler aggregation (pure) ------------------------------------------------

def _face(identity, gender, start, end, shot_idx, tid, review=False):
    return {"id": f"face-{tid}", "person_track_id": tid, "identity_id": identity,
            "gender": gender, "gender_conf": 1.0, "start": start, "end": end,
            "shot_idx": shot_idx, "review": review}


def test_aggregate_characters_orders_by_screen_time_and_labels():
    items = [
        _face("id-0", "female", 0, 2, 0, "p0"),
        _face("id-0", "female", 4, 6, 2, "p2"),   # id-0 total 4s, 2 tracks
        _face("id-1", "male", 2, 3, 1, "p1"),      # id-1 total 1s, 1 track
    ]
    chars = profile.aggregate_characters(items)
    assert [c["label"] for c in chars] == ["Person 1", "Person 2"]
    assert chars[0]["identity_key"] == "id-0" and chars[0]["gender"] == "female"
    assert chars[0]["screen_time_s"] == 4.0 and chars[0]["n_tracks"] == 2
    assert chars[1]["identity_key"] == "id-1" and chars[1]["screen_time_s"] == 1.0


def test_presence_timeline_coalesces():
    spans = [{"start_s": 0.0, "end_s": 2.0}, {"start_s": 1.5, "end_s": 3.0},
             {"start_s": 5.0, "end_s": 6.0}]
    assert profile.presence_timeline(spans) == [(0.0, 3.0), (5.0, 6.0)]


# --- registry ------------------------------------------------------------------------

def test_video_stages_registered(client):
    stages = client.get("/api/stages/schema").json()["stages"]
    for stage in ("scene", "person", "face"):
        assert stage in stages
    assert stages["scene"]["engines"]["scene-histogram"]["inputs"] == ["shot"]
    assert stages["person"]["engines"]["yolo-bytetrack"]["inputs"] == ["shot"]
    assert stages["face"]["engines"]["insightface-buffalo"]["inputs"] == ["person", "shot"]
    # availability is a bool regardless of whether the heavy model is installed
    assert isinstance(stages["face"]["engines"]["insightface-buffalo"]["available"], bool)


# --- full fake pipeline + profiler through the API ----------------------------------

def _stage(client, mid, stage, engine, config=None):
    r = client.post(f"/api/media/{mid}/stages/{stage}/run",
                    json={"engine": engine, "config": config or {}})
    assert r.status_code == 200, r.text
    client.post("/api/jobs/run")
    run = client.get(f"/api/media/{mid}/stages/{stage}").json()["active_run"]
    assert run["status"] == "done", run


def _run_full_pipeline(client, duration=12.0):
    mid = client.post("/api/media", json={"path": "/x.mp4", "duration": duration}).json()["id"]
    _stage(client, mid, "shot", "fake-shots", {"shot_len": 3.0})       # 4 shots
    _stage(client, mid, "scene", "fake-scenes", {"shots_per_scene": 2})
    _stage(client, mid, "person", "fake-person")                      # alternating speaker
    _stage(client, mid, "face", "fake-face")                          # 2-person cast
    return mid


def test_full_video_pipeline_builds_two_person_cast(client):
    mid = _run_full_pipeline(client)
    prof = client.post(f"/api/media/{mid}/profile/build").json()
    chars = prof["characters"]
    assert len(chars) == 2
    assert {c["gender"] for c in chars} == {"female", "male"}
    for c in chars:
        assert c["n_tracks"] == 2 and c["screen_time_s"] == 6.0   # two of the four 3s shots
    female = next(c for c in chars if c["gender"] == "female")
    assert female["timeline"] == [[0.0, 3.0], [6.0, 9.0]]         # even shots (JSON: lists)


def test_profile_edits_label_and_gender(client):
    mid = _run_full_pipeline(client)
    client.post(f"/api/media/{mid}/profile/build")
    prof = client.get(f"/api/media/{mid}/profile").json()
    cid = prof["characters"][0]["id"]

    relabeled = client.patch(f"/api/media/{mid}/profile/characters/{cid}/label",
                             json={"label": "Host"}).json()
    target = next(c for c in relabeled["characters"] if c["id"] == cid)
    assert target["label"] == "Host" and target["edited"] == 1

    gendered = client.patch(f"/api/media/{mid}/profile/characters/{cid}/gender",
                            json={"gender": "unknown"}).json()
    target = next(c for c in gendered["characters"] if c["id"] == cid)
    assert target["gender"] == "unknown" and target["gender_source"] == "manual"


def test_profile_merge_combines_identities(client):
    mid = _run_full_pipeline(client)
    client.post(f"/api/media/{mid}/profile/build")
    prof = client.get(f"/api/media/{mid}/profile").json()
    keep, drop = prof["characters"][0]["id"], prof["characters"][1]["id"]

    merged = client.post(f"/api/media/{mid}/profile/characters/{keep}/merge",
                         json={"drop_id": drop}).json()
    assert len(merged["characters"]) == 1
    only = merged["characters"][0]
    assert only["n_tracks"] == 4 and only["screen_time_s"] == 12.0   # whole timeline now
    assert only["timeline"] == [[0.0, 12.0]]


def test_profile_rebuild_forgets_edits(client):
    mid = _run_full_pipeline(client)
    client.post(f"/api/media/{mid}/profile/build")
    prof = client.get(f"/api/media/{mid}/profile").json()
    cid = prof["characters"][0]["id"]
    client.patch(f"/api/media/{mid}/profile/characters/{cid}/label", json={"label": "Host"})

    rebuilt = client.post(f"/api/media/{mid}/profile/build").json()  # regenerate-forgets-edits
    assert all(c["label"].startswith("Person ") for c in rebuilt["characters"])
