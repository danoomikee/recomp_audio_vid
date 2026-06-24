"""Meticulous unit tests for the pure video-pipeline core (engines/video_core.py).

These pin the geometry, clustering, voting, span, and track-splitting logic that the
scene/person/face/character stages all build on — no models, no frame decode.
"""
from __future__ import annotations

import math

import pytest

from backend.engines import video_core as vc


# --- geometry -----------------------------------------------------------------------

def test_iou_basic_and_disjoint():
    assert vc.iou([0, 0, 2, 2], [0, 0, 2, 2]) == 1.0           # identical
    assert vc.iou([0, 0, 2, 2], [10, 10, 12, 12]) == 0.0       # disjoint
    # half-overlap: A=[0,0,2,2], B=[1,0,3,2] -> inter=2, union=6
    assert vc.iou([0, 0, 2, 2], [1, 0, 3, 2]) == pytest.approx(2 / 6)


def test_box_area_clamps_negative():
    assert vc.box_area([2, 2, 0, 0]) == 0.0                    # inverted -> 0, not negative
    assert vc.box_area([0, 0, 3, 4]) == 12.0


def test_contains_ratio_face_in_body():
    body = [0, 0, 10, 20]
    face = [2, 1, 4, 3]                                        # fully inside body
    assert vc.contains_ratio(face, body) == 1.0
    half_out = [9, 1, 11, 3]                                   # half outside in x
    assert vc.contains_ratio(half_out, body) == pytest.approx(0.5)
    assert vc.contains_ratio([0, 0, 0, 0], body) == 0.0       # degenerate inner


# --- embeddings ---------------------------------------------------------------------

def test_cosine_similarity():
    assert vc.cosine_similarity([1, 0], [1, 0]) == pytest.approx(1.0)
    assert vc.cosine_similarity([1, 0], [0, 1]) == pytest.approx(0.0)
    assert vc.cosine_similarity([1, 0], [-1, 0]) == pytest.approx(-1.0)
    assert vc.cosine_similarity([0, 0], [1, 1]) == 0.0        # zero vector guarded


def test_l2_normalize():
    out = vc.l2_normalize([3.0, 4.0])
    assert out == pytest.approx([0.6, 0.8])
    assert vc.l2_normalize([0.0, 0.0]) == [0.0, 0.0]


def test_cluster_embeddings_two_identities():
    # two tight groups around orthogonal axes + a near-duplicate
    embs = [[1, 0], [0.99, 0.01], [0, 1], [0.98, 0.02]]
    labels, review = vc.cluster_embeddings(embs, threshold=0.8)
    assert labels == [0, 0, 1, 0]                             # 0,1,3 = identity A; 2 = identity B
    assert not any(review)                                    # all comfortably above threshold


def test_cluster_embeddings_review_flag_near_threshold():
    a = [1.0, 0.0]
    # cos(a, b) ~ 0.78 -> below threshold 0.8 but within review_margin 0.05
    b = [math.cos(0.68), math.sin(0.68)]                      # ~0.778 similarity
    labels, review = vc.cluster_embeddings([a, b], threshold=0.8, review_margin=0.05)
    assert labels == [0, 0]                                   # joined despite near miss
    assert review == [False, True]                            # second flagged for review


def test_cluster_embeddings_each_its_own():
    embs = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    labels, _ = vc.cluster_embeddings(embs, threshold=0.5)
    assert labels == [0, 1, 2]


# --- voting -------------------------------------------------------------------------

def test_weighted_vote_majority_and_confidence():
    label, conf = vc.weighted_vote([("male", 0.9), ("male", 0.8), ("female", 0.2)])
    assert label == "male"
    assert conf == pytest.approx(1.7 / 1.9)


def test_weighted_vote_empty_and_none_filtered():
    assert vc.weighted_vote([]) == (None, 0.0)
    assert vc.weighted_vote([(None, 1.0)]) == (None, 0.0)


# --- spans --------------------------------------------------------------------------

def test_coalesce_spans_merges_overlap_and_bridges_gap():
    assert vc.coalesce_spans([(0, 1), (0.5, 2), (5, 6)]) == [(0.0, 2.0), (5.0, 6.0)]
    # small gap bridged when max_gap allows
    assert vc.coalesce_spans([(0, 1), (1.2, 2)], max_gap=0.3) == [(0.0, 2.0)]
    assert vc.coalesce_spans([(0, 1), (1.2, 2)], max_gap=0.0) == [(0.0, 1.0), (1.2, 2.0)]


def test_coalesce_drops_empty_and_sorts():
    assert vc.coalesce_spans([(3, 4), (3, 3), (1, 2)]) == [(1.0, 2.0), (3.0, 4.0)]


def test_total_span_no_double_count():
    assert vc.total_span([(0, 2), (1, 3)]) == 3.0             # overlap counted once


# --- shot -> scene grouping (centroid-linkage) --------------------------------------

def test_sample_times_interior_even_spacing():
    assert vc.sample_times(0.0, 4.0, 3) == [1.0, 2.0, 3.0]
    assert vc.sample_times(0.0, 4.0, 1) == [2.0]              # single -> midpoint


def test_group_shots_merges_similar_splits_different():
    A1, A2, A3 = [1.0, 0.1], [0.95, 0.15], [0.9, 0.2]         # same place, mutually similar
    B = [0.0, 1.0]                                            # clearly different place
    assert vc.group_shots_into_scenes([A1, A2, A3, B], threshold=0.8) == [0, 0, 0, 1]


def test_group_shots_podcast_same_room_is_one_scene():
    # two camera angles of ONE room are SIMILAR (not orthogonal) -> a single scene
    X, Y = [1.0, 0.8], [0.8, 1.0]
    assert vc.group_shots_into_scenes([X, Y, X, Y], threshold=0.8) == [0, 0, 0, 0]


def test_group_shots_does_not_chain():
    # a long run of mutually-DISSIMILAR shots must NOT collapse into one scene
    embs = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0]]
    assert vc.group_shots_into_scenes(embs, threshold=0.6) == [0, 1, 2, 3]


def test_group_shots_single_and_empty():
    assert vc.group_shots_into_scenes([[1, 0]], threshold=0.6) == [0]
    assert vc.group_shots_into_scenes([], threshold=0.6) == []


def test_scenes_from_assignment_spans_shots():
    shots = [{"idx": 0, "start": 0.0, "end": 2.0}, {"idx": 1, "start": 2.0, "end": 4.0},
             {"idx": 2, "start": 4.0, "end": 6.0}]
    items = vc.scenes_from_assignment(shots, [0, 0, 1])
    assert [(s["start"], s["end"], s["shots"]) for s in items] == [
        (0.0, 4.0, [0, 1]), (4.0, 6.0, [2])]
    assert items[0]["n_shots"] == 2


# --- Optimal Sequential Grouping (DP) -----------------------------------------------

def test_osg_finds_two_clean_groups():
    A, B = [1.0, 0.0], [0.0, 1.0]
    out = vc.optimal_sequential_grouping([A, A, A, B, B], penalty=0.5)
    assert out == [0, 0, 0, 1, 1]                              # globally optimal split at A/B


def test_osg_penalty_controls_granularity():
    A, B = [1.0, 0.0], [0.0, 1.0]
    seq = [A, A, A, B, B]
    # huge penalty -> one scene; tiny penalty -> split
    assert vc.optimal_sequential_grouping(seq, penalty=10.0) == [0, 0, 0, 0, 0]
    assert vc.optimal_sequential_grouping(seq, penalty=0.1) == [0, 0, 0, 1, 1]


def test_osg_does_not_chain_distinct_shots():
    embs = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0]]
    assert vc.optimal_sequential_grouping(embs, penalty=0.3) == [0, 1, 2, 3]


def test_osg_fixed_num_scenes():
    A, B = [1.0, 0.0], [0.0, 1.0]
    out = vc.optimal_sequential_grouping([A, A, A, B, B], num_scenes=2)
    assert out == [0, 0, 0, 1, 1]                              # forced 2 scenes, optimal boundary
    assert len(set(vc.optimal_sequential_grouping([A, A, A, B, B], num_scenes=3))) == 3


def test_osg_single_and_empty():
    assert vc.optimal_sequential_grouping([[1, 0]]) == [0]
    assert vc.optimal_sequential_grouping([]) == []


def test_assign_scenes_dispatch():
    A, B = [1.0, 0.0], [0.0, 1.0]
    seq = [A, A, B]
    assert vc.assign_scenes(seq, grouping="osg", penalty=0.1) == [0, 0, 1]
    assert vc.assign_scenes(seq, grouping="centroid", threshold=0.5) == [0, 0, 1]


# --- tracker output -> shot-bounded tracks ------------------------------------------

def _det(t, tid, box, conf=0.9):
    return {"t": t, "track_id": tid, "box": box, "conf": conf}


def test_split_tracks_by_shot_splits_at_cut():
    shots = [{"idx": 0, "start": 0.0, "end": 2.0}, {"idx": 1, "start": 2.0, "end": 4.0}]
    # track id 7 appears in BOTH shots -> must become two tracks
    dets = [
        _det(0.0, 7, [0, 0, 10, 20]),
        _det(1.0, 7, [2, 0, 12, 20]),
        _det(2.5, 7, [0, 0, 10, 20]),   # same raw id, after the cut
        _det(0.5, 9, [50, 0, 60, 20]),  # a second person in shot 0
    ]
    tracks = vc.split_tracks_by_shot(dets, shots)
    # ordered by (shot_idx, start): shot0 id7, shot0 id9, shot1 id7
    keyed = [(t["shot_idx"], t["track_id"], t["n"], t["start"], t["end"]) for t in tracks]
    assert keyed == [(0, 7, 2, 0.0, 1.0), (0, 9, 1, 0.5, 0.5), (1, 7, 1, 2.5, 2.5)]
    # mean box of shot0/id7 = average of the two boxes
    shot0_id7 = next(t for t in tracks if t["shot_idx"] == 0 and t["track_id"] == 7)
    assert shot0_id7["box"] == [1.0, 0.0, 11.0, 20.0]


def test_split_tracks_tail_frame_assigned_to_last_shot():
    shots = [{"idx": 0, "start": 0.0, "end": 2.0}]
    tracks = vc.split_tracks_by_shot([_det(2.0, 1, [0, 0, 1, 1])], shots)  # t == duration
    assert tracks[0]["shot_idx"] == 0
