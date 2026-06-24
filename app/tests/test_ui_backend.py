"""Backend endpoints that back the web UI: media file streaming, single-job fetch,
and static serving of the frontend shell."""
from __future__ import annotations


def test_media_file_streams(client, tmp_path):
    f = tmp_path / "clip.mp4"
    f.write_bytes(b"\x00\x01\x02hello")
    mid = client.post("/api/media", json={"path": str(f)}).json()["id"]
    r = client.get(f"/api/media/{mid}/file")
    assert r.status_code == 200
    assert r.content == b"\x00\x01\x02hello"


def test_media_file_404_when_missing_on_disk(client):
    mid = client.post("/api/media", json={"path": "/no/such/file.mp4"}).json()["id"]
    assert client.get(f"/api/media/{mid}/file").status_code == 404


def test_get_single_job(client):
    mid = client.post("/api/media", json={"path": "/x.wav", "duration": 4}).json()["id"]
    client.post(f"/api/media/{mid}/stages/transcribe/run", json={"engine": "fake-asr", "config": {}})
    jobs = client.get("/api/jobs").json()
    assert jobs, "a stage job should have been enqueued"
    jid = jobs[0]["id"]
    j = client.get(f"/api/jobs/{jid}").json()
    assert j["id"] == jid and j["kind"] == "stage"
    assert client.get("/api/jobs/999999").status_code == 404


def test_frontend_shell_served(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "Audio-Visual Annotator" in r.text
    assert "unpkg.com" not in r.text
    assert "/vendor/react.production.min.js" in r.text
    assert "/vendor/react-dom.production.min.js" in r.text
    assert "/vendor/babel.min.js" in r.text
    ui = client.get("/ui.jsx")
    assert ui.status_code == 200
    assert "sidebar-resizer" in ui.text
    assert "ava.sidebarWidth" in ui.text
    assert client.get("/vendor/react.production.min.js").status_code == 200
    assert client.get("/vendor/react-dom.production.min.js").status_code == 200
    assert client.get("/vendor/babel.min.js").status_code == 200
