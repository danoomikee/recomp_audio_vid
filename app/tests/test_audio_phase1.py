"""Phase 1 audio tests that need no model downloads:
  - the extracted CTC forced-alignment DP on a synthetic emission,
  - the pure tokenize/word-grouping logic of the aligner,
  - real engines registered + advertised, and the editable language registry API.
"""
from __future__ import annotations

import torch

from backend.engines import alignment_core as ac
from backend.engines import align_whisperx as ax


# --- extracted CTC core -------------------------------------------------------------

def _emission(frames_to_class, num_classes=3):
    """Build a [T, C] log-prob emission that strongly favors one class per frame."""
    logits = torch.full((len(frames_to_class), num_classes), -5.0)
    for t, cls in enumerate(frames_to_class):
        logits[t, cls] = 5.0
        logits[t, 0] = 0.0  # blank moderately likely
    return torch.log_softmax(logits, dim=-1)


def test_ctc_alignment_orders_tokens_in_time():
    # classes: 0=blank, 1='a', 2='b'; first half says 'a', second half says 'b'
    emission = _emission([1, 1, 1, 2, 2, 2])
    tokens = [1, 2]
    trellis = ac.get_trellis(emission, tokens, blank_id=0)
    path = ac.backtrack(trellis, emission, tokens, blank_id=0)
    segs = ac.merge_repeats(path, ["a", "b"])

    labels = [s.label for s in segs]
    assert labels == ["a", "b"]
    a = next(s for s in segs if s.label == "a")
    b = next(s for s in segs if s.label == "b")
    assert a.start < b.start
    assert a.end <= b.start + 1  # 'a' resolves before 'b' begins


def test_merge_words_splits_on_separator():
    segs = [
        ac.Segment("a", 0, 2, 0.9), ac.Segment("b", 2, 4, 0.9),
        ac.Segment("|", 4, 5, 0.5),
        ac.Segment("c", 5, 7, 0.9), ac.Segment("d", 7, 9, 0.9),
    ]
    words = ac.merge_words(segs, separator="|")
    assert [w.label for w in words] == ["ab", "cd"]


# --- aligner pure logic -------------------------------------------------------------

def test_tokenize_maps_chars_and_word_index():
    vocab = {"a": 1, "b": 2, "c": 3, "d": 4, "|": 5, "[pad]": 0}
    words, chars, char_ids, word_idx = ax._tokenize("ab cd", vocab)
    assert words == ["ab", "cd"]
    assert chars == ["a", "b", "|", "c", "d"]
    assert char_ids == [1, 2, 5, 3, 4]
    assert word_idx == [0, 0, -1, 1, 1]


def test_group_words_maps_frames_to_seconds():
    char_segs = [
        ac.Segment("a", 0, 2, 0.9), ac.Segment("b", 2, 4, 0.9),
        ac.Segment("|", 4, 5, 0.5),
        ac.Segment("c", 5, 7, 0.9), ac.Segment("d", 7, 9, 0.9),
    ]
    word_idx = [0, 0, -1, 1, 1]
    out = ax._group_words(char_segs, word_idx, ["ab", "cd"], ratio=0.1, seg_start=1.0)
    assert out[0]["word"] == "ab"
    assert out[0]["start"] == 1.0 and out[0]["end"] == 1.4
    assert out[1]["word"] == "cd"
    assert out[1]["start"] == 1.5 and out[1]["end"] == 1.9


def test_group_words_interpolates_unaligned_word():
    char_segs = [ac.Segment("a", 0, 2, 0.9)]
    out = ax._group_words(char_segs, [0], ["a", "lost"], ratio=0.1, seg_start=0.0)
    assert out[1]["word"] == "lost"
    assert out[1]["start"] == out[1]["end"] == out[0]["end"]  # point at previous end


# --- registry + language registry API ----------------------------------------------

def test_real_engines_registered_and_available(client):
    schema = client.get("/api/stages/schema").json()
    tx = schema["stages"]["transcribe"]["engines"]
    al = schema["stages"]["align"]["engines"]
    assert "faster-whisper" in tx and "fake-asr" in tx
    assert "whisperx-ctc" in al
    # deps are installed in this environment, so the real engines advertise available
    assert tx["faster-whisper"]["available"] is True
    assert al["whisperx-ctc"]["available"] is True
    # the VAD space-between threshold knob is exposed on transcription
    keys = {f["key"] for f in tx["faster-whisper"]["config"]}
    assert "min_silence_ms" in keys


def test_language_registry_seeds_amharic(client):
    models = client.get("/api/align-models").json()
    by_lang = {m["lang_code"]: m for m in models}
    assert by_lang["am"]["hf_repo_id"] == "agkphysics/wav2vec2-large-xlsr-53-amharic"
    assert by_lang["am"]["source"] == "builtin"


def test_language_registry_add_and_remove(client):
    added = client.post("/api/align-models", json={
        "lang_code": "xx", "repo": "some/wav2vec2-xx", "label": "Test"}).json()
    assert any(m["lang_code"] == "xx" and m["source"] == "user" for m in added)

    after = client.delete("/api/align-models/xx").json()
    assert all(m["lang_code"] != "xx" for m in after)
