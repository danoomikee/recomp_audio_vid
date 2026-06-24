"""Phase 4 fusion tests: the pure token-stamping / speaker-cast correlation logic, and a full
fake-pipeline run that stamps the transcript with speaker + scene and links speakers to cast."""
from __future__ import annotations

from backend import fusion


# --- pure logic ---------------------------------------------------------------------

def test_assign_speakers_max_overlap():
    words = [{"id": 1, "start_s": 0.0, "end_s": 1.0}, {"id": 2, "start_s": 2.5, "end_s": 3.5}]
    turns = [{"speaker": "A", "start": 0.0, "end": 2.0}, {"speaker": "B", "start": 2.0, "end": 4.0}]
    assert fusion.assign_speakers_to_tokens(words, turns) == {1: "A", 2: "B"}
    # a word with no overlapping turn is left unassigned
    assert fusion.assign_speakers_to_tokens([{"id": 9, "start_s": 10, "end_s": 11}], turns) == {}


def test_assign_scenes_by_midpoint_and_tail():
    scenes = [{"idx": 0, "start": 0.0, "end": 5.0}, {"idx": 1, "start": 5.0, "end": 10.0}]
    toks = [{"id": 1, "start_s": 1, "end_s": 2}, {"id": 2, "start_s": 6, "end_s": 7}]
    assert fusion.assign_scenes_to_tokens(toks, scenes) == {1: 0, 2: 1}
    # a token at/after the last scene end clamps to the last scene
    assert fusion.assign_scenes_to_tokens([{"id": 3, "start_s": 9.5, "end_s": 10.5}], scenes) == {3: 1}


def test_correlate_speakers_to_identities():
    turns = [{"speaker": "A", "start": 0, "end": 3}, {"speaker": "B", "start": 3, "end": 6}]
    faces = [{"identity_id": "id-0", "start": 0, "end": 3}, {"identity_id": "id-1", "start": 3, "end": 6}]
    c = fusion.correlate_speakers_to_identities(turns, faces)
    assert c["A"]["identity_id"] == "id-0" and c["A"]["onscreen_ratio"] == 1.0
    assert c["A"]["speaking_time"] == 3.0 and c["A"]["n_turns"] == 1
    assert c["B"]["identity_id"] == "id-1"


def test_correlate_offscreen_speaker_has_no_identity():
    c = fusion.correlate_speakers_to_identities(
        [{"speaker": "C", "start": 0, "end": 4}], [{"identity_id": "id-9", "start": 10, "end": 12}])
    assert c["C"]["identity_id"] is None and c["C"]["onscreen_ratio"] == 0.0


# --- full fake pipeline -> fusion ---------------------------------------------------

def _stage(client, mid, stage, engine, config=None):
    r = client.post(f"/api/media/{mid}/stages/{stage}/run", json={"engine": engine, "config": config or {}})
    assert r.status_code == 200, r.text
    client.post("/api/jobs/run")
    run = client.get(f"/api/media/{mid}/stages/{stage}").json()["active_run"]
    assert run["status"] == "done", run


def test_fusion_stamps_tokens_and_links_speakers(client):
    mid = client.post("/api/media", json={"path": "/x.mp4", "duration": 12.0}).json()["id"]
    # video side
    _stage(client, mid, "shot", "fake-shots", {"shot_len": 3.0})       # 4 shots, 3s each
    _stage(client, mid, "scene", "fake-scenes", {"shots_per_scene": 2})  # scene0=shots0-1, scene1=2-3
    _stage(client, mid, "person", "fake-person")
    _stage(client, mid, "face", "fake-face")                            # even shots id-0, odd id-1
    # audio side
    _stage(client, mid, "transcribe", "fake-asr")
    _stage(client, mid, "align", "fake-aligner")
    client.post(f"/api/media/{mid}/document/build")
    _stage(client, mid, "diarize", "fake-diarize", {"turn_len": 3.0})   # SPK_00 [0-3][6-9], SPK_01 [3-6][9-12]
    client.post(f"/api/media/{mid}/profile/build")

    fus = client.post(f"/api/media/{mid}/fusion/build").json()
    spk = {s["speaker_label"]: s for s in fus["speakers"]}
    assert set(spk) == {"SPEAKER_00", "SPEAKER_01"}
    # SPEAKER_00 talks over the even shots -> identity id-0; fully on screen
    assert spk["SPEAKER_00"]["identity_key"] == "id-0"
    assert spk["SPEAKER_01"]["identity_key"] == "id-1"
    assert spk["SPEAKER_00"]["onscreen_ratio"] == 1.0
    assert spk["SPEAKER_00"]["character_label"]  # linked to a cast character
    assert fus["tokens_with_speaker"] > 0 and fus["tokens_with_scene"] > 0

    # tokens are now stamped: the first word is in scene 0, spoken by SPEAKER_00
    doc = client.get(f"/api/media/{mid}/document").json()
    words = [t for t in doc["tokens"] if t["kind"] == "word"]
    assert words[0]["speaker_id"] == "SPEAKER_00"
    assert words[0]["scene_id"] == 0


def test_fusion_requires_document(client):
    mid = client.post("/api/media", json={"path": "/x.mp4", "duration": 6.0}).json()["id"]
    assert client.post(f"/api/media/{mid}/fusion/build").status_code == 400
