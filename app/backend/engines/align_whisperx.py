"""Level 2 alignment — whisperX-style CTC forced alignment, CPU-friendly.

Wraps the extracted DP core (`alignment_core`) with a wav2vec2 CTC model resolved from
the editable language registry (`langreg`). Uses the HF `transformers` path (no
torchaudio dependency) and decodes audio via faster-whisper's bundled `av` backend, so it
runs on exactly the deps Phase 1 ships. Per-word timestamps are the default output and the
granularity the editor's data model is built on.

Module-level helpers `_tokenize` / `_group_words` carry the non-model logic and are unit
tested without any download; the model forward pass is the only part needing a checkpoint.
"""
from __future__ import annotations

import importlib.util

from . import alignment_core as ac
from .base import Field

SAMPLE_RATE = 16000
_ALIGN: dict = {}


def _tokenize(text: str, vocab: dict):
    """Map transcript text -> (words, chars, char_ids, word_idx).

    `word_idx[i]` is the word each char belongs to (-1 for the word separator). Chars not
    in the model vocab are dropped (whisperX does the same).
    """
    words = text.split()
    sep = "|" if "|" in vocab else (" " if " " in vocab else None)
    chars: list[str] = []
    char_ids: list[int] = []
    word_idx: list[int] = []
    for wi, word in enumerate(words):
        if chars and sep is not None:  # separator between words
            chars.append(sep)
            char_ids.append(vocab[sep])
            word_idx.append(-1)
        for ch in word:
            key = ch.lower()
            if key in vocab:
                chars.append(key)
                char_ids.append(vocab[key])
                word_idx.append(wi)
    return words, chars, char_ids, word_idx


def _even_split(seg: dict, words: list[str]) -> list[dict]:
    if not words:
        return []
    span = (seg["end"] - seg["start"]) / len(words)
    return [
        {"word": w, "start": round(seg["start"] + i * span, 3),
         "end": round(seg["start"] + (i + 1) * span, 3), "score": 0.0}
        for i, w in enumerate(words)
    ]


def _group_words(char_segs, word_idx, words, ratio, seg_start, interpolate_method="nearest"):
    """Fold per-char alignment segments back into per-word timestamps (frames -> seconds)."""
    spans: dict[int, list] = {wi: [] for wi in range(len(words))}
    for cseg, wi in zip(char_segs, word_idx):
        if wi >= 0:
            spans[wi].append(cseg)

    out: list[dict] = []
    last_end = seg_start
    for wi, word in enumerate(words):
        segs = spans[wi]
        if segs:
            start = seg_start + min(s.start for s in segs) * ratio
            end = seg_start + max(s.end for s in segs) * ratio
            score = sum(s.score for s in segs) / len(segs)
            out.append({"word": word, "start": round(start, 3), "end": round(end, 3),
                        "score": round(float(score), 3)})
            last_end = end
        elif interpolate_method == "ignore":
            out.append({"word": word, "start": None, "end": None, "score": 0.0})
        else:  # nearest/linear fallback: a point at the previous word's end
            out.append({"word": word, "start": round(last_end, 3), "end": round(last_end, 3), "score": 0.0})
    return out


def _align_segment(seg, audio, proc, model, vocab, blank_id, device, interpolate_method):
    import torch

    text = (seg.get("text") or "").strip()
    if not text:
        return []
    words, chars, char_ids, word_idx = _tokenize(text, vocab)
    s = int(seg["start"] * SAMPLE_RATE)
    e = int(seg["end"] * SAMPLE_RATE)
    clip = audio[s:e]
    if not chars or len(clip) < int(SAMPLE_RATE * 0.04):
        return _even_split(seg, words)

    iv = proc(clip, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_values.to(device)
    with torch.inference_mode():
        logits = model(iv).logits[0]
    emission = torch.log_softmax(logits, dim=-1).cpu()
    if emission.size(0) < len(char_ids):  # audio too short to host all tokens
        return _even_split(seg, words)

    trellis = ac.get_trellis(emission, char_ids, blank_id)
    path = ac.backtrack(trellis, emission, char_ids, blank_id)
    char_segs = ac.merge_repeats(path, chars)
    if len(char_segs) != len(char_ids):
        return _even_split(seg, words)

    ratio = (len(clip) / SAMPLE_RATE) / emission.size(0)
    return _group_words(char_segs, word_idx, words, ratio, seg["start"], interpolate_method)


class WhisperXAligner:
    id = "whisperx-ctc"
    stage = "align"
    label = "whisperX CTC forced alignment"
    inputs = ["transcribe"]

    def available(self) -> bool:
        return all(importlib.util.find_spec(m) for m in ("torch", "transformers", "faster_whisper"))

    def config_schema(self) -> list[Field]:
        return [
            Field("language", "Language (blank = from transcription)", "str", ""),
            Field("model_repo", "HF model override (blank = registry)", "str", ""),
            Field("interpolate_method", "Interpolate method", "enum", "nearest",
                  options=["nearest", "linear", "ignore"],
                  help="How to time words that had no alignable characters."),
            Field("device", "Device (blank = app default)", "enum", "", options=["", "cpu", "cuda"]),
        ]

    def _load(self, repo: str, device: str):
        key = (repo, device)
        if key not in _ALIGN:
            from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
            proc = Wav2Vec2Processor.from_pretrained(repo)
            model = Wav2Vec2ForCTC.from_pretrained(repo).to(device).eval()
            _ALIGN[key] = (proc, model)
        return _ALIGN[key]

    def run(self, ctx, media: dict, config: dict, inputs: dict) -> dict:
        import numpy as np
        from faster_whisper.audio import decode_audio

        from .. import langreg

        settings = getattr(ctx, "settings", {}) or {}
        device = config.get("device") or settings.get("device", "cpu")
        if device == "auto":
            device = "cpu"

        seg_out = inputs["transcribe"]
        language = config.get("language") or seg_out.get("language") or "en"

        repo = config.get("model_repo") or langreg.get_repo(ctx.db, language)
        if not repo:
            raise ValueError(
                f"no alignment model registered for language '{language}' — "
                "add one in the language registry"
            )

        ctx.report(f"loading aligner {repo} ({device})", 0.0)
        proc, model = self._load(repo, device)
        vocab = {k.lower(): v for k, v in proc.tokenizer.get_vocab().items()}
        blank_id = proc.tokenizer.pad_token_id
        if blank_id is None:
            blank_id = vocab.get("[pad]", vocab.get("<pad>", 0))

        audio = np.asarray(decode_audio(media["path"], sampling_rate=SAMPLE_RATE), dtype=np.float32)
        method = config.get("interpolate_method", "nearest")

        segs = seg_out["items"]
        tokens_out: list[dict] = []
        for si, seg in enumerate(segs):
            ctx.check_cancel()
            ctx.report(f"aligning segment {si + 1}/{len(segs)}", si / max(1, len(segs)))
            words = _align_segment(seg, audio, proc, model, vocab, blank_id, device, method)
            for wi, w in enumerate(words):
                tokens_out.append({
                    "id": f"{seg['id']}-tok-{wi}",
                    "type": "token",
                    "word": w["word"],
                    "start": w["start"],
                    "end": w["end"],
                    "score": w["score"],
                    "segment_id": seg["id"],
                    "is_gap": False,
                })

        return {"kind": "tokens", "items": tokens_out, "language": language, "model_repo": repo}


def builtin_engines() -> list:
    return [WhisperXAligner()]
