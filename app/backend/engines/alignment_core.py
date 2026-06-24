"""Self-contained CTC forced-alignment core, extracted from whisperX `alignment.py`.

These are the three functions the brief calls out (`get_trellis` / `backtrack` /
`merge_repeats`, plus `merge_words`) — the canonical PyTorch forced-alignment DP that
whisperX itself uses, with no dependency on the rest of whisperX. Pinned to the original
torchaudio-tutorial implementation (the form whisperX reverted to after PR #986).

Pure DP over an emission matrix; `torch` is imported lazily so importing this module is
cheap and the rest of the app works without torch installed.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Point:
    token_index: int
    time_index: int
    score: float


@dataclass
class Segment:
    label: str
    start: int
    end: int
    score: float

    @property
    def length(self) -> int:
        return self.end - self.start


def get_trellis(emission, tokens, blank_id: int = 0):
    """Forward pass: build the alignment probability trellis.

    `emission` is [num_frames, num_classes] log-probs; `tokens` is the transcript's
    token-id sequence.
    """
    import torch

    num_frame = emission.size(0)
    num_tokens = len(tokens)

    trellis = torch.zeros((num_frame, num_tokens))
    trellis[1:, 0] = torch.cumsum(emission[1:, blank_id], 0)
    trellis[0, 1:] = -float("inf")
    trellis[-num_tokens + 1:, 0] = float("inf")

    for t in range(num_frame - 1):
        trellis[t + 1, 1:] = torch.maximum(
            # stay at the same token (emit blank)
            trellis[t, 1:] + emission[t, blank_id],
            # advance to the next token
            trellis[t, :-1] + emission[t, tokens[1:]],
        )
    return trellis


def backtrack(trellis, emission, tokens, blank_id: int = 0):
    """Find the most likely path through the trellis."""
    t, j = trellis.size(0) - 1, trellis.size(1) - 1
    path = [Point(j, t, emission[t, blank_id].exp().item())]
    while j > 0:
        assert t > 0
        p_stay = emission[t - 1, blank_id]
        p_change = emission[t - 1, tokens[j]]

        stayed = trellis[t - 1, j] + p_stay
        changed = trellis[t - 1, j - 1] + p_change

        t -= 1
        if changed > stayed:
            j -= 1

        prob = (p_change if changed > stayed else p_stay).exp().item()
        path.append(Point(j, t, prob))

    while t > 0:
        path.append(Point(j, t - 1, emission[t - 1, blank_id].exp().item()))
        t -= 1

    return path[::-1]


def merge_repeats(path, transcript):
    """Collapse consecutive same-token path points into per-character segments."""
    i1, i2 = 0, 0
    segments = []
    while i1 < len(path):
        while i2 < len(path) and path[i1].token_index == path[i2].token_index:
            i2 += 1
        score = sum(path[k].score for k in range(i1, i2)) / (i2 - i1)
        segments.append(Segment(transcript[path[i1].token_index], path[i1].time_index, path[i2 - 1].time_index + 1, score))
        i1 = i2
    return segments


def merge_words(segments, separator: str = "|"):
    """Group per-character segments into per-word segments at separator boundaries."""
    words = []
    i1, i2 = 0, 0
    while i1 < len(segments):
        if i2 >= len(segments) or segments[i2].label == separator:
            if i1 != i2:
                segs = segments[i1:i2]
                word = "".join(s.label for s in segs)
                length = sum(s.length for s in segs) or 1
                score = sum(s.score * s.length for s in segs) / length
                words.append(Segment(word, segments[i1].start, segments[i2 - 1].end, score))
            i1 = i2 + 1
            i2 = i1
        else:
            i2 += 1
    return words
