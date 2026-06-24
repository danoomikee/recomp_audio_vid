"""Phase 2 editor-core tests:
  - pure document logic (build tokens+gaps, EDL coalescing, fillers, gap clamp),
  - the ffmpeg command builder,
  - the full document flow over the fake transcribe->align pipeline,
  - a real ffmpeg export round-trip (gated on ffmpeg being installed).
"""
from __future__ import annotations

import shutil
import subprocess

import pytest

from backend import db as dbmod
from backend import document, export


# --- pure document logic ------------------------------------------------------------

def test_build_tokens_inserts_gaps():
    words = [
        {"word": "a", "start": 0.0, "end": 1.0, "score": 0.9, "segment_id": "seg-0"},
        {"word": "b", "start": 2.0, "end": 3.0, "score": 0.9, "segment_id": "seg-0"},  # 1s gap before
    ]
    toks = document.build_tokens(words, duration=4.0)
    kinds = [(t["kind"], t["start_s"], t["end_s"]) for t in toks]
    assert kinds == [
        ("word", 0.0, 1.0),
        ("gap", 1.0, 2.0),
        ("word", 2.0, 3.0),
        ("gap", 3.0, 4.0),   # trailing gap to duration
    ]


def test_compute_edl_coalesces_and_drops_ignored():
    toks = [
        {"idx": 0, "kind": "word", "start_s": 0.0, "end_s": 1.0, "ignored": 0},
        {"idx": 1, "kind": "gap", "start_s": 1.0, "end_s": 2.0, "ignored": 0},
        {"idx": 2, "kind": "word", "start_s": 2.0, "end_s": 3.0, "ignored": 1},  # cut
        {"idx": 3, "kind": "word", "start_s": 3.0, "end_s": 4.0, "ignored": 0},
    ]
    # [0-1]+[1-2] coalesce; [2-3] dropped; [3-4] kept
    assert document.compute_edl(toks) == [(0.0, 2.0), (3.0, 4.0)]


def test_ignore_fillers_and_clamp_gaps():
    toks = [
        {"kind": "word", "word": "Um,", "ignored": 0},
        {"kind": "word", "word": "hello", "ignored": 0},
        {"kind": "gap", "start_s": 5.0, "end_s": 7.0},  # 2s gap
    ]
    assert document.ignore_fillers(toks, document.DEFAULT_FILLERS) == 1
    assert toks[0]["ignored"] == 1 and toks[1]["ignored"] == 0
    assert document.clamp_gaps(toks, max_gap=0.3) == 1
    assert toks[2]["end_s"] == 5.3


# --- ffmpeg command builder ---------------------------------------------------------

def test_build_ffmpeg_cmd_audio_only():
    cmd = export.build_ffmpeg_cmd("in.wav", [(0.0, 1.0), (2.0, 3.0)], "out.m4a", has_video=False)
    joined = " ".join(cmd)
    assert "atrim=start=0.0:end=1.0" in joined
    assert "concat=n=2:v=0:a=1[a]" in joined
    assert "[0:v]" not in joined  # audio-only graph


def test_build_ffmpeg_cmd_video():
    cmd = export.build_ffmpeg_cmd("in.mp4", [(0.0, 1.0)], "out.mp4", has_video=True)
    joined = " ".join(cmd)
    assert "[0:v]trim=start=0.0:end=1.0" in joined
    assert "concat=n=1:v=1:a=1[v][a]" in joined


def test_build_ffmpeg_cmd_empty_raises():
    with pytest.raises(ValueError):
        export.build_ffmpeg_cmd("in.wav", [], "out.m4a", has_video=False)


# --- full document flow over the fake pipeline --------------------------------------

def _build_doc(client, duration=8.0):
    mid = client.post("/api/media", json={"path": "/x.wav", "duration": duration}).json()["id"]
    client.post(f"/api/media/{mid}/stages/transcribe/run", json={"engine": "fake-asr", "config": {}})
    client.post("/api/jobs/run")
    client.post(f"/api/media/{mid}/stages/align/run", json={"engine": "fake-aligner", "config": {}})
    client.post("/api/jobs/run")
    doc = client.post(f"/api/media/{mid}/document/build").json()
    return mid, doc


def test_document_build_and_ignore_changes_edl(client):
    mid, doc = _build_doc(client)
    words = [t for t in doc["tokens"] if t["kind"] == "word"]
    assert [w["word"] for w in words] == ["word0_0", "word0_1", "word0_2"]
    assert doc["edl"] == [[0.0, 8.0]]  # contiguous -> single range (JSON: lists)

    middle = next(t for t in doc["tokens"] if t["word"] == "word0_1")
    edl = client.post(f"/api/media/{mid}/document/tokens/{middle['id']}/ignore",
                      json={"ignored": True}).json()["edl"]
    assert edl == [[0.0, 2.667], [5.333, 8.0]]  # gap opens where the word was cut


def test_filler_removal_via_edit(client):
    mid, doc = _build_doc(client)
    first = next(t for t in doc["tokens"] if t["word"] == "word0_0")
    client.patch(f"/api/media/{mid}/document/tokens/{first['id']}", json={"word": "um"})
    res = client.post(f"/api/media/{mid}/document/fillers", json={}).json()
    assert res["ignored"] == 1


# --- real ffmpeg export round-trip (gated) ------------------------------------------

@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_export_audio_roundtrip(client, tmp_path):
    src = tmp_path / "src.wav"
    subprocess.run(["ffmpeg", "-y", "-f", "lavfi", "-i", "sine=frequency=440:duration=4",
                    "-ar", "16000", str(src)], capture_output=True)
    mid = client.post("/api/media", json={"path": str(src), "duration": 4}).json()["id"]

    # hand-build a document keeping [0-1] and [2-3] (drops the middle and tail second)
    db = dbmod.get_db()
    db.execute("INSERT INTO documents(media_id, source_run_id, created_at) VALUES(?,?,datetime('now'))", (mid, None))
    doc_id = db.execute("SELECT id FROM documents WHERE media_id=?", (mid,)).fetchone()["id"]
    db.execute("INSERT INTO tokens(document_id, idx, kind, word, start_s, end_s) VALUES(?,0,'word','a',0,1)", (doc_id,))
    db.execute("INSERT INTO tokens(document_id, idx, kind, word, start_s, end_s) VALUES(?,1,'word','b',2,3)", (doc_id,))

    out = tmp_path / "out.m4a"
    r = client.post(f"/api/media/{mid}/export", json={"out_path": str(out)})
    assert r.status_code == 200
    client.post("/api/jobs/run")

    assert out.exists() and out.stat().st_size > 0
    dur = float(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(out)],
        capture_output=True, text=True).stdout.strip())
    assert 1.5 < dur < 2.6  # two 1-second clips concatenated
