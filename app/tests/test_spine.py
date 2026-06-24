"""End-to-end tests for the Phase 0 spine: registry -> run -> cached run -> inspect ->
edit -> regenerate-forgets-edits, plus the transcribe->align input dependency."""
from __future__ import annotations


def _add_media(client, duration=24.0):
    r = client.post("/api/media", json={"path": "/x/clip.mp4", "duration": duration})
    assert r.status_code == 200
    return r.json()["id"]


def _run(client, mid, stage, engine, config=None, force=False):
    r = client.post(f"/api/media/{mid}/stages/{stage}/run",
                    json={"engine": engine, "config": config or {}, "force": force})
    assert r.status_code == 200, r.text
    info = r.json()
    client.post("/api/jobs/run")  # drain the queue synchronously
    return info


def _stage(client, mid, stage):
    return client.get(f"/api/media/{mid}/stages/{stage}").json()


def test_schema_exposes_stages_engines_and_settings(client):
    body = client.get("/api/stages/schema").json()
    stages = body["stages"]
    assert "transcribe" in stages and "align" in stages
    assert {"fake-asr", "fake-asr-2"} <= set(stages["transcribe"]["engines"])
    assert stages["align"]["engines"]["fake-aligner"]["inputs"] == ["transcribe"]
    # config fields are present for the Stage Inspector to render
    keys = {f["key"] for f in stages["transcribe"]["engines"]["fake-asr"]["config"]}
    assert {"max_segment_len", "language"} <= keys
    assert body["settings"]["device"] == "cpu"
    assert body["settings"]["compute_type"] == "int8"


def test_transcribe_then_align_chain(client):
    mid = _add_media(client, duration=24.0)

    _run(client, mid, "transcribe", "fake-asr")
    segs = _stage(client, mid, "transcribe")["output"]["items"]
    assert [s["id"] for s in segs] == ["seg-0", "seg-1", "seg-2"]

    _run(client, mid, "align", "fake-aligner")
    toks = _stage(client, mid, "align")["output"]["items"]
    assert len(toks) == 9  # 3 segments x 3 words
    assert toks[0]["id"] == "seg-0-tok-0"
    assert toks[0]["segment_id"] == "seg-0"
    assert toks[0]["word"] == "word0_0"


def test_cache_reuse_returns_same_run(client):
    mid = _add_media(client)
    first = _run(client, mid, "transcribe", "fake-asr")
    assert first["status"] == "queued"
    second = _run(client, mid, "transcribe", "fake-asr")  # identical config
    assert second["status"] == "cached"
    assert second["run_id"] == first["run_id"]


def test_engine_swap_changes_output(client):
    mid = _add_media(client, duration=8.0)
    _run(client, mid, "transcribe", "fake-asr")
    assert _stage(client, mid, "transcribe")["output"]["items"][0]["text"].split() == \
        ["word0_0", "word0_1", "word0_2"]
    _run(client, mid, "transcribe", "fake-asr-2")  # 5 words/segment
    seg0 = _stage(client, mid, "transcribe")["output"]["items"][0]
    assert len(seg0["text"].split()) == 5
    assert seg0["_source"] == {}  # machine output, nothing overridden


def test_align_requires_transcribe(client):
    mid = _add_media(client)
    r = client.post(f"/api/media/{mid}/stages/align/run",
                    json={"engine": "fake-aligner", "config": {}})
    assert r.status_code == 400
    assert "transcribe" in r.text


def test_edit_records_provenance(client):
    mid = _add_media(client, duration=8.0)
    _run(client, mid, "transcribe", "fake-asr")
    align = _run(client, mid, "align", "fake-aligner")
    run_id = align["run_id"]

    r = client.post(f"/api/runs/{run_id}/edit", json={
        "entity_type": "token", "entity_key": "seg-0-tok-0", "field": "word", "value": "EDITED"})
    assert r.status_code == 200
    edited = next(t for t in r.json()["output"]["items"] if t["id"] == "seg-0-tok-0")
    assert edited["word"] == "EDITED"
    assert edited["_source"] == {"word": "manual"}


def test_regenerate_forgets_edits(client):
    mid = _add_media(client, duration=8.0)
    _run(client, mid, "transcribe", "fake-asr")
    align = _run(client, mid, "align", "fake-aligner")
    client.post(f"/api/runs/{align['run_id']}/edit", json={
        "entity_type": "token", "entity_key": "seg-0-tok-0", "field": "word", "value": "EDITED"})

    # Regenerate the same stage -> manual edits are discarded by design.
    _run(client, mid, "align", "fake-aligner", force=True)
    tok = next(t for t in _stage(client, mid, "align")["output"]["items"] if t["id"] == "seg-0-tok-0")
    assert tok["word"] == "word0_0"
    assert tok["_source"] == {}


def test_regenerating_transcribe_invalidates_align_cache(client):
    mid = _add_media(client, duration=8.0)
    _run(client, mid, "transcribe", "fake-asr")
    align_a = _run(client, mid, "align", "fake-aligner")
    # New transcribe active run (different engine) changes align's input hash...
    _run(client, mid, "transcribe", "fake-asr-2")
    align_b = _run(client, mid, "align", "fake-aligner")  # same align config, new inputs
    assert align_b["status"] == "queued"
    assert align_b["run_id"] != align_a["run_id"]


def test_settings_roundtrip(client):
    r = client.post("/api/settings", json={"updates": {"device": "cuda", "compute_type": "float16"}})
    assert r.status_code == 200
    body = r.json()
    assert body["device"] == "cuda"
    assert body["compute_type"] == "float16"
