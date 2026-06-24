"""Phase 1 audio tests that need no model downloads:
  - the extracted whisperX CTC forced-alignment DP on a synthetic emission,
  - the pure char-clean / word-grouping / interpolation logic of the aligner,
  - VAD merge_chunks, the subtitle parser, and the subtitle-import path,
  - real engines registered with correct per-engine inputs, and the language registry API.
"""
from __future__ import annotations

import torch

from backend.engines import align_whisperx as ax
from backend.engines import alignment_core as ac
from backend.engines.vad_silero import merge_chunks
from backend.subtitles import parse_subtitles


# --- extracted CTC core -------------------------------------------------------------

def _emission(frames_to_class, num_classes=3):
    logits = torch.full((len(frames_to_class), num_classes), -5.0)
    for t, cls in enumerate(frames_to_class):
        logits[t, cls] = 5.0
        logits[t, 0] = 0.0  # blank moderately likely
    return torch.log_softmax(logits, dim=-1)


def test_ctc_alignment_orders_tokens_in_time():
    emission = _emission([1, 1, 1, 2, 2, 2])  # 'a' then 'b'
    tokens = [1, 2]
    trellis = ac.get_trellis(emission, tokens, blank_id=0)
    path = ac.backtrack(trellis, emission, tokens, blank_id=0)
    assert path is not None
    segs = ac.merge_repeats(path, ["a", "b"])
    assert [s.label for s in segs] == ["a", "b"]
    a = next(s for s in segs if s.label == "a")
    b = next(s for s in segs if s.label == "b")
    assert a.start < b.start


def test_interpolate_nans():
    assert ac.interpolate_nans([1.0, None, 3.0], "linear") == [1.0, 2.0, 3.0]
    assert ac.interpolate_nans([None, 2.0, None], "nearest") == [2.0, 2.0, 2.0]
    assert ac.interpolate_nans([1.0, None, 3.0], "ignore") == [1.0, None, 3.0]


# --- aligner pure logic -------------------------------------------------------------

def test_clean_chars_keeps_vocab_and_separator():
    vocab = {"a": 1, "b": 2, "c": 3, "d": 4, "|": 5, "[pad]": 0}
    clean, cdx = ax._clean_chars("ab cd", vocab, no_spaces=False)
    assert clean == ["a", "b", "|", "c", "d"]
    assert cdx == [0, 1, 2, 3, 4]


def test_assign_words_maps_chars_to_word_timings():
    segs = [ac.Segment("a", 0, 2, 0.9), ac.Segment("b", 2, 4, 0.9),
            ac.Segment("|", 4, 5, 0.5),
            ac.Segment("c", 5, 7, 0.9), ac.Segment("d", 7, 9, 0.9)]
    out = ax._assign_words("ab cd", segs, [0, 1, 2, 3, 4], ratio=0.1, t1=1.0,
                           no_spaces=False, interpolate_method="nearest")
    assert out[0]["word"] == "ab" and out[0]["start"] == 1.0 and out[0]["end"] == 1.4
    assert out[1]["word"] == "cd" and out[1]["start"] == 1.5 and out[1]["end"] == 1.9


# --- VAD merge_chunks (whisperX algorithm) ------------------------------------------

def test_merge_chunks_groups_to_chunk_size():
    regions = [(0, 10), (11, 18), (19, 35), (36, 40)]
    merged = merge_chunks(regions, chunk_size=30)
    assert [(m["start"], m["end"]) for m in merged] == [(0, 18), (19, 40)]


def test_merge_chunks_empty():
    assert merge_chunks([], chunk_size=30) == []


# --- subtitle parsing + import path -------------------------------------------------

def test_parse_srt_and_vtt():
    srt = "1\n00:00:01,000 --> 00:00:02,500\nHello world\n\n2\n00:00:03,000 --> 00:00:04,000\nSecond"
    items = parse_subtitles(srt)
    assert len(items) == 2
    assert items[0]["start"] == 1.0 and items[0]["end"] == 2.5 and items[0]["text"] == "Hello world"

    vtt = "WEBVTT\n\n00:00:01.000 --> 00:00:02.000\nHi there"
    v = parse_subtitles(vtt)
    assert len(v) == 1 and v[0]["text"] == "Hi there"


def test_subtitle_import_through_pipeline(client, tmp_path):
    srt = tmp_path / "cues.srt"
    srt.write_text("1\n00:00:00,000 --> 00:00:01,000\nHello\n\n2\n00:00:01,000 --> 00:00:02,000\nWorld",
                   encoding="utf-8")
    mid = client.post("/api/media", json={"path": "/x.wav", "duration": 5}).json()["id"]
    r = client.post(f"/api/media/{mid}/stages/transcribe/run",
                    json={"engine": "subtitle-import",
                          "config": {"subtitle_path": str(srt), "language": "am"}})
    assert r.status_code == 200, r.text
    client.post("/api/jobs/run")
    out = client.get(f"/api/media/{mid}/stages/transcribe").json()["output"]
    assert [s["text"] for s in out["items"]] == ["Hello", "World"]
    assert out["language"] == "am"


# --- registry + language registry API ----------------------------------------------

def test_pipeline_engines_and_inputs(client):
    stages = client.get("/api/stages/schema").json()["stages"]
    assert "vad" in stages and "silero-vad" in stages["vad"]["engines"]
    tx = stages["transcribe"]["engines"]
    assert tx["faster-whisper"]["inputs"] == ["vad"]           # WhisperX pipeline order
    assert tx["subtitle-import"]["inputs"] == []               # manual transcript, no VAD
    assert stages["align"]["engines"]["whisperx-ctc"]["inputs"] == ["transcribe"]
    assert tx["faster-whisper"]["available"] is True
    # the VAD space-between threshold lives on the VAD stage now
    vkeys = {f["key"] for f in stages["vad"]["engines"]["silero-vad"]["config"]}
    assert {"min_silence_ms", "chunk_size"} <= vkeys


def test_language_registry_seeds_amharic(client):
    by_lang = {m["lang_code"]: m for m in client.get("/api/align-models").json()}
    assert by_lang["am"]["hf_repo_id"] == "agkphysics/wav2vec2-large-xlsr-53-amharic"
    assert by_lang["am"]["source"] == "builtin"


def test_language_registry_add_and_remove(client):
    added = client.post("/api/align-models", json={
        "lang_code": "xx", "repo": "some/wav2vec2-xx", "label": "Test"}).json()
    assert any(m["lang_code"] == "xx" and m["source"] == "user" for m in added)
    after = client.delete("/api/align-models/xx").json()
    assert all(m["lang_code"] != "xx" for m in after)
