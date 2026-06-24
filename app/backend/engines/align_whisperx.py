"""Level 2 alignment — faithful port of whisperX `align()`, CPU-friendly.

Mirrors whisperX's per-segment alignment (BSD-2-Clause, C. Max Bain): clean the
transcript to characters in the model vocab, add a wildcard emission column for unknown
characters (digits/symbols/foreign script) instead of dropping them, run the extracted CTC
DP (`alignment_core`), assign per-character timestamps, fold them into word timestamps, and
interpolate words that had no alignable characters. We omit whisperX's NLTK sentence
sub-splitting and pandas usage (our data model keeps the VAD chunk as the segment and only
needs word timings) to stay dependency-light on low-spec hardware.

Uses the HF `transformers` path (no torchaudio) with models from the editable language
registry, and decodes audio via faster-whisper's bundled `av` backend.

The pure helpers `_clean_chars` / `_assign_words` carry the non-model logic and are unit
tested without any download.
"""
from __future__ import annotations

import importlib.util

from . import alignment_core as ac
from .base import Field

SAMPLE_RATE = 16000
LANGUAGES_WITHOUT_SPACES = ["ja", "zh"]
_ALIGN: dict = {}


def _clean_chars(text: str, dictionary: dict, no_spaces: bool):
    """whisperX char preprocessing: lowercase, space->'|', trim leading/trailing
    whitespace, keep vocab chars, keep unknown non-space chars as wildcards."""
    num_leading = len(text) - len(text.lstrip())
    num_trailing = len(text) - len(text.rstrip())
    clean_char, clean_cdx = [], []
    for cdx, char in enumerate(text):
        char_ = char.lower()
        if not no_spaces:
            char_ = char_.replace(" ", "|")
        if cdx < num_leading:
            continue
        if cdx > len(text) - num_trailing - 1:
            continue
        if char_ in dictionary:
            clean_char.append(char_)
            clean_cdx.append(cdx)
        elif char_ not in (" ", "|"):
            clean_char.append(char_)  # unknown -> wildcard
            clean_cdx.append(cdx)
    return clean_char, clean_cdx


def _even_split(text: str, t1: float, t2: float, no_spaces: bool):
    words = list(text) if no_spaces else text.split()
    words = [w for w in words if w.strip()]
    if not words:
        return []
    span = (t2 - t1) / len(words)
    return [{"word": w, "start": round(t1 + i * span, 3), "end": round(t1 + (i + 1) * span, 3), "score": 0.0}
            for i, w in enumerate(words)]


def _assign_words(text, char_segments, clean_cdx, ratio, t1, no_spaces, interpolate_method):
    """Map per-character alignment segments back to per-word timestamps (whisperX logic)."""
    cdx_to_pos = {cdx: i for i, cdx in enumerate(clean_cdx)}
    char_arr = []
    word_idx = 0
    for cdx, char in enumerate(text):
        start = end = score = None
        if cdx in cdx_to_pos:
            cs = char_segments[cdx_to_pos[cdx]]
            start = round(cs.start * ratio + t1, 3)
            end = round(cs.end * ratio + t1, 3)
            score = round(cs.score, 3)
        char_arr.append({"char": char, "start": start, "end": end, "score": score, "word_idx": word_idx})
        if no_spaces:
            word_idx += 1
        elif cdx == len(text) - 1 or text[cdx + 1] == " ":
            word_idx += 1

    words = []
    for widx in sorted({c["word_idx"] for c in char_arr}):
        wchars = [c for c in char_arr if c["word_idx"] == widx]
        word_text = "".join(c["char"] for c in wchars).strip()
        if not word_text:
            continue
        timed = [c for c in wchars if c["char"] != " "]
        starts = [c["start"] for c in timed if c["start"] is not None]
        ends = [c["end"] for c in timed if c["end"] is not None]
        scores = [c["score"] for c in timed if c["score"] is not None]
        words.append({
            "word": word_text,
            "start": min(starts) if starts else None,
            "end": max(ends) if ends else None,
            "score": round(sum(scores) / len(scores), 3) if scores else 0.0,
        })

    fixed_starts = ac.interpolate_nans([w["start"] for w in words], interpolate_method)
    fixed_ends = ac.interpolate_nans([w["end"] for w in words], interpolate_method)
    for i, w in enumerate(words):
        if w["start"] is None and fixed_starts[i] is not None:
            w["start"] = round(fixed_starts[i], 3)
        if w["end"] is None and fixed_ends[i] is not None:
            w["end"] = round(fixed_ends[i], 3)
    return words


def _align_segment(seg, audio, proc, model, dictionary, blank_id, device, no_spaces, interpolate_method):
    import numpy as np
    import torch

    text = seg.get("text") or ""
    t1, t2 = seg["start"], seg["end"]
    clean_char, clean_cdx = _clean_chars(text, dictionary, no_spaces)
    if not clean_char:
        return []

    f1, f2 = int(t1 * SAMPLE_RATE), int(t2 * SAMPLE_RATE)
    clip = audio[f1:f2]
    if clip.shape[-1] < 400:  # wav2vec2 minimum input length
        clip = np.pad(clip, (0, 400 - clip.shape[-1]))

    iv = proc(clip, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_values.to(device)
    with torch.inference_mode():
        emission = torch.log_softmax(model(iv).logits, dim=-1)[0].cpu().detach()

    text_clean = "".join(clean_char)
    if any(c not in dictionary for c in text_clean):  # wildcard column for unknown chars
        non_blank = torch.ones(emission.size(1), dtype=torch.bool)
        non_blank[blank_id] = False
        wildcard_col = emission[:, non_blank].max(dim=1).values
        emission = torch.cat([emission, wildcard_col.unsqueeze(1)], dim=1)
        wildcard_id = emission.size(1) - 1
        tokens = [dictionary.get(c, wildcard_id) for c in text_clean]
    else:
        tokens = [dictionary[c] for c in text_clean]

    if emission.size(0) < len(tokens):
        return _even_split(text, t1, t2, no_spaces)

    trellis = ac.get_trellis(emission, tokens, blank_id)
    path = ac.backtrack(trellis, emission, tokens, blank_id)
    if path is None:
        return _even_split(text, t1, t2, no_spaces)

    char_segments = ac.merge_repeats(path, text_clean)
    ratio = (t2 - t1) / (trellis.size(0) - 1)
    return _assign_words(text, char_segments, clean_cdx, ratio, t1, no_spaces, interpolate_method)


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
                f"no alignment model registered for language '{language}' — add one in the language registry"
            )

        ctx.report(f"loading aligner {repo} ({device})", 0.0)
        proc, model = self._load(repo, device)
        dictionary = {char.lower(): code for char, code in proc.tokenizer.get_vocab().items()}
        blank_id = 0
        for char, code in dictionary.items():
            if char in ("[pad]", "<pad>"):
                blank_id = code
        no_spaces = language in LANGUAGES_WITHOUT_SPACES

        audio = np.asarray(decode_audio(media["path"], sampling_rate=SAMPLE_RATE), dtype=np.float32)
        max_dur = len(audio) / SAMPLE_RATE
        method = config.get("interpolate_method", "nearest")

        segs = seg_out["items"]
        tokens_out: list[dict] = []
        for si, seg in enumerate(segs):
            ctx.check_cancel()
            ctx.report(f"aligning segment {si + 1}/{len(segs)}", si / max(1, len(segs)))
            if seg["start"] >= max_dur:
                continue
            words = _align_segment(seg, audio, proc, model, dictionary, blank_id, device, no_spaces, method)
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
