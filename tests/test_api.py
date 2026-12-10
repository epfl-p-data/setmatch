"""``resolve`` end to end: the rounds with a stub judge, the
convergence rule, intermediate budgets, single-source runs, hard
constraints, and the result object."""
from __future__ import annotations

import os
import subprocess
import sys
import warnings
from pathlib import Path

import pandas as pd
import pytest
from helpers import stack, toy_frames, two_anchor_frames, with_coauthor

from setmatch import resolve
from setmatch.api import ResolveResult
from setmatch.errors import ValidationError
from setmatch.inference import pair_probabilities_agree as _converged
from setmatch.model.inputs import REQUIRED_PAIR_COLUMNS
from setmatch.verdicts import (
    Answer,
)


def _single_input():
    # u1 and u2 share a name and a co-author (z): a duplicate candidate.
    pubs = pd.DataFrame({"publication_id": ["P1", "P2", "P3"]})
    auths = pd.DataFrame(
        {
            "publication_id": ["P1", "P2", "P3"],
            "profile_id": ["u1", "u2", "u3"],
            "name": ["Xavier Y", "Xavier Y", "Zed W"],
        }
    )
    return pubs, with_coauthor(auths, ["P1", "P2"])


class _StubJudge:
    """Judge driven by a verdict table (simulates a perfect/wrong LLM)."""

    def __init__(self, verdicts):
        self.verdicts = {(a, b): v for (a, b), v in verdicts.items()}
        self.calls = []

    def decide(self, pair):
        self.calls.append((pair.profile_1, pair.profile_2))
        key1, key2 = pair.profile_1.id, pair.profile_2.id
        v = self.verdicts.get((key1, key2))
        if v is None:
            v = self.verdicts.get((key2, key1))
        if v is None:
            return None
        return Answer(same_person=v, raw="stub")


def _loop_data():
    # a1~a2 is a false duplicate merge (different people, one name, two of
    # the three authors of P1 — the third is what they have in common
    # besides the name); x1~y1 a true cross match the model leaves
    # undecided (1x2 anchor: y1 shares x1's given name, y2 its surname).
    pubs_a = pd.DataFrame({
        "publication_id": ["P1", "P2", "P3"],
        "doi": ["10.1/x", "10.1/y", "10.1/z"],
    })
    auths_a = pd.DataFrame({
        "publication_id": ["P1", "P1", "P2", "P1", "P3"],
        "profile_id": ["a1", "a2", "x1", "c1", "c1"],
        # a1/a2: two different people sharing one name on one paper — the
        # colliding-names trap.  The identical spelling is what makes the
        # pair an edge (co-occurrence alone does not create
        # edges).
        "name": ["Rubin, Thomas", "Rubin, Thomas", "Zhou, Wei", "Quux Corge", "Quux Corge"],
    })
    pubs_b = pd.DataFrame({
        "publication_id": ["Q1", "Q2"],
        "doi": ["10.1/x", "10.1/y"],
    })
    auths_b = pd.DataFrame({
        "publication_id": ["Q1", "Q2", "Q2"],
        "profile_id": ["y1", "y1", "y2"],
        "name": ["Wei Robin", "Wei Robin", "W. Zhou"],
    })
    return pubs_a, auths_a, pubs_b, auths_b


def test_version_metadata_available():
    import setmatch

    assert setmatch.__version__


def test_within_source_must_link_pair_resolved_by_membership():
    """A must-link pair between two same-source profiles is a within-source
    constraint: resolved by its source columns, no phantom profile,
    co-blocked."""
    pubs_a = pd.DataFrame({"publication_id": ["P1"], "doi": ["10.1/x"]})
    auths_a = pd.DataFrame({"publication_id": ["P1", "P1"], "profile_id": ["x1", "x2"]})
    pubs_b = pd.DataFrame({"publication_id": ["Q1"], "doi": ["10.1/y"]})
    auths_b = pd.DataFrame({"publication_id": ["Q1"], "profile_id": ["y1"]})
    must_link = pd.DataFrame({
        "profile_id_1": ["x1"], "source_1": ["a"],
        "profile_id_2": ["x2"], "source_2": ["a"],
    })
    out = resolve(*stack(pubs_a, auths_a, pubs_b, auths_b), must_link=must_link, seed=1,
                  max_rounds=1)
    # Exactly the three real profiles; no phantom.
    assert set(out.block_probabilities["profile_id"]) == {"x1", "x2", "y1"}
    # x1 and x2 are forced into one block.
    partition = out.partition
    assert partition[partition["profile_id"].isin(["x1", "x2"])]["block_id"].nunique() == 1


def test_partition_point_estimate_respects_cannot_link():
    """The partition point estimate is the posterior's own
    partition, not a threshold readout.  Both legs of the x1–y1–x2 star
    sit above the 0.4 threshold, yet the cannot-link pair (x1, x2) stays
    separated — threshold-and-connect would have transitively merged it
    into a zero-probability state.  The point estimate is also coherent
    with the block marginals: every of its blocks is a row there."""
    out = resolve(
        *stack(
            pd.DataFrame({"publication_id": ["P1", "P2"], "doi": ["10.1/x", "10.1/y"]}),
            pd.DataFrame({"publication_id": ["P1", "P2"], "profile_id": ["x1", "x2"]}),
            pd.DataFrame({"publication_id": ["Q1", "Q2"], "doi": ["10.1/x", "10.1/y"]}),
            pd.DataFrame({"publication_id": ["Q1", "Q2"], "profile_id": ["y1", "y1"]}),
        ),
        cannot_link=pd.DataFrame({
            "profile_id_1": ["x1"], "source_1": ["a"],
            "profile_id_2": ["x2"], "source_2": ["a"],
        }),
        max_rounds=1,
        decision_threshold=0.4,
        seed=1,
    )
    # Premise: both star legs sit at or above the 0.4 threshold, so a
    # threshold-and-connect readout would have merged all three profiles.
    legs = out.pair_probabilities
    y1_legs = legs[(legs["profile_id_1"] == "y1") | (legs["profile_id_2"] == "y1")]
    assert len(y1_legs) == 2 and (y1_legs["probability"] >= 0.4).all()
    # The cannot-link pair stays separated; every profile appears once.
    blocks = dict(zip(out.partition["profile_id"], out.partition["block_id"]))
    assert sorted(blocks) == ["x1", "x2", "y1"]
    assert blocks["x1"] != blocks["x2"]
    # Coherence: each partition block is a block of the marginals frame.
    block_sets = {
        frozenset(zip(g["source"], g["profile_id"]))
        for _, g in out.block_probabilities.groupby("block_rank")
    }
    partition_sets = {
        frozenset(zip(g["source"], g["profile_id"]))
        for _, g in out.partition.groupby("block_id")
    }
    assert partition_sets <= block_sets


def test_verdict_hard_conflicts_dropped_and_warned_once():
    """Verdicts disagreeing with hard constraints are dropped when they
    are added: one warning per pair at resolve entry, none from the
    overlay rounds; the hard constraint wins."""
    knm = pd.DataFrame({
        "profile_id_1": ["a1"], "source_1": ["a"],
        "profile_id_2": ["b1"], "source_2": ["b"],
    })
    knx = pd.DataFrame({
        "profile_id_1": ["a2"], "source_1": ["a"],
        "profile_id_2": ["b2"], "source_2": ["b"],
    })
    ver = pd.DataFrame({
        "profile_id_1": ["a1", "a1", "a2"], "source_1": ["a", "a", "a"],
        "profile_id_2": ["b1", "b1", "b2"], "source_2": ["b", "b", "b"],
        "verdict": ["no", "no", "yes"], "reliability": [0.9, 0.8, 0.9],
    })
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = resolve(
            *stack(*two_anchor_frames()), verdicts=ver, must_link=knm,
            cannot_link=knx, seed=1, max_rounds=1,
        )
    # One warning per conflicting pair (the duplicate "no" is deduped);
    # the dropped verdicts are gone from the log.
    assert len(w) == 2
    assert out.verdicts.empty
    probs = out.pair_probabilities
    is_a1_b1 = (probs["profile_id_1"] == "a1") & (probs["profile_id_2"] == "b1")
    p1 = float(probs[is_a1_b1]["probability"].iloc[0])
    assert p1 == 1.0  # must-link wins
    assert not ((probs["profile_id_1"] == "a2") & (probs["profile_id_2"] == "b2")).any()


def test_an_answer_leaves_the_components_it_does_not_touch_as_they_are():
    pubs_a, auths_a, pubs_b, auths_b = _loop_data()
    frames = stack(pubs_a, auths_a, pubs_b, auths_b)
    settings = dict(judge_batch_size=6, max_rounds=3, uncertain_p=0.1, seed=42)
    plain = resolve(*frames, seed=42)
    judged = resolve(*frames, judge=_StubJudge({("a1", "a2"): False}), **settings)

    def probability(out, a, b):
        pairs = out.pair_probabilities
        ends = pairs[["profile_id_1", "profile_id_2"]].apply(frozenset, axis=1)
        row = pairs[ends == {a, b}]
        return float(row["probability"].iloc[0])

    # The one answer is about a1 and a2: the pairs of the other component
    # are what they were without a judge, to the bit; the asked pair has
    # moved.
    assert probability(judged, "x1", "y1") == probability(plain, "x1", "y1")
    assert probability(judged, "x1", "y2") == probability(plain, "x1", "y2")
    assert probability(judged, "a1", "a2") < probability(plain, "a1", "a2")


class _AgreeingJudge:
    """Answers what the posterior already leans to: no answer is a
    surprise."""

    def __init__(self):
        self.asked = []

    def decide(self, candidate):
        self.asked.append(candidate.pair)
        return Answer(same_person=candidate.probability >= 0.5, raw="stub")


def test_rounds_go_on_until_nothing_is_left_to_ask():
    """The rounds do not stop because the last answers changed little —
    that says nothing about the pairs not yet asked.  They stop when no
    candidate is left: every pair still worth asking at the end has been
    asked, each once."""
    # The toy, with a name per profile so the judge can be asked: a word
    # of its own, and one they all share — without it no two of them
    # could be one person, and there would be nobody to ask about.
    words = iter(
        "alder birch cedar dogwood elm fir ginkgo hazel ivy juniper kapok larch "
        "maple".split()
    )
    publications, authorships = toy_frames()
    name_of = {
        key: f"{next(words)} tree"
        for key in sorted(set(zip(authorships["source"], authorships["profile_id"])))
    }
    authorships = authorships.assign(
        name=[name_of[key] for key in zip(authorships["source"], authorships["profile_id"])]
    )
    judge = _AgreeingJudge()
    out = resolve(
        publications, authorships, judge=judge, judge_batch_size=4, max_rounds=50,
        seed=42,
    )
    assert 2 < out.rounds < 50  # ran out of candidates, not of rounds
    assert len(judge.asked) == len(set(judge.asked)) == len(out.verdicts)
    decided = {
        frozenset([(r.source_1, r.profile_id_1), (r.source_2, r.profile_id_2)])
        for r in out.verdicts.itertuples()
    }
    for r in out.pair_probabilities.itertuples():
        if r.probability > 0.15:
            pair = frozenset([(r.source_1, r.profile_id_1), (r.source_2, r.profile_id_2)])
            assert pair in decided, r


def test_a_few_answers_undo_a_same_surname_block():
    """Twelve profiles sharing a surname and a co-author start as one
    person.  A judge that says "different" to every pair it is shown
    teaches the model that the surname is no evidence, and the block
    comes apart on a handful of answers — not one per pair.  With the
    assumption made immovable, each answer cuts its own pair only and
    the block stands."""
    n = 12
    ids = [f"u{i:02d}" for i in range(n)]
    frames = stack(
        pd.DataFrame({"publication_id": [f"P{i}" for i in ids]}),
        with_coauthor(pd.DataFrame({
            "publication_id": [f"P{i}" for i in ids],
            "profile_id": ids,
            "name": [f"Chen, {chr(ord('A') + i)}." for i in range(n)],
        })),
    )

    class _AlwaysDifferent:
        def __init__(self):
            self.asked = 0

        def decide(self, candidate):
            self.asked += 1
            return Answer(same_person=False, raw="stub")

    def largest_block(out):
        return int(out.partition.groupby("block_id").size().max())

    settings = dict(judge_batch_size=2, max_rounds=6, seed=7)
    learning = _AlwaysDifferent()
    out = resolve(*frames, judge=learning, **settings)
    assert largest_block(out) <= 2
    assert learning.asked <= 10 < n * (n - 1) // 2
    assert out.pair_probabilities["probability"].max() < 0.5

    stubborn = _AlwaysDifferent()
    out = resolve(*frames, judge=stubborn, name_reliability_strength=1e9, **settings)
    assert largest_block(out) >= n - 2


def test_unreachable_judge_stops_the_run():
    """A judge that cannot be reached raises, and the run stops with that
    error: ending it normally would pass off a posterior the judge never
    weighed in on as a finished result."""

    class _Unreachable:
        def decide(self, candidate):
            raise ConnectionError("endpoint down")

    pubs_a, auths_a, pubs_b, auths_b = _loop_data()
    with pytest.raises(ConnectionError, match="endpoint down"):
        resolve(
            *stack(pubs_a, auths_a, pubs_b, auths_b),
            judge=_Unreachable(),
            max_rounds=3,
            seed=42,
        )


def test_stats_count_the_chains_that_reached_their_cap():
    """A chain stops when its pair probabilities stop moving; one that
    reaches the cap of moves first is counted as unsettled."""
    # Two same-name groups of six, one per source, joined by one matched
    # publication whose two authors share one word of two: a single
    # sampled component, and a link the chain keeps making and breaking.
    def source(prefix, pub_prefix, name):
        ids = range(1, 7)
        pubs = pd.DataFrame({
            "publication_id": [f"{pub_prefix}{i}" for i in ids],
            "doi": ["10.1/x"] + [f"10.1/{pub_prefix}{i}" for i in ids][1:],
        })
        auths = pd.DataFrame({
            "publication_id": [f"{pub_prefix}{i}" for i in ids],
            "profile_id": [f"{prefix}{i}" for i in ids],
            "name": [name] * 6,
        })
        return pubs, auths

    frames = stack(*source("a", "P", "Ann One"), *source("b", "Q", "Bee One"))
    # At zero tolerance no two stretches of a moving chain agree.
    capped = resolve(*frames, max_rounds=1, seed=7, convergence_tol=0.0)
    assert capped.stats.unsettled_components == 1
    # Exactly-enumerated components are never unsettled.
    exact = resolve(*frames, max_rounds=1, seed=7, exact_max_nodes=12)
    assert exact.stats.unsettled_components == 0


def test_single_dataset_blocks_frame():
    """Omitting the b frames runs the same pipeline over one source; the
    singleton reading is the size-1 block entries."""
    pubs, auths = _single_input()
    out = resolve(*stack(pubs, auths), max_rounds=1, seed=42)
    pairs = out.pair_probabilities
    dup = pairs[(pairs["profile_id_1"] == "u1") & (pairs["profile_id_2"] == "u2")]
    assert len(dup) == 1
    p_dup = float(dup["probability"].iloc[0])
    assert p_dup >= 0.5
    grp = out.block_probabilities.groupby("block_rank")
    by_members = dict(
        zip(grp["profile_id"].apply(frozenset), grp["probability"].first())
    )
    assert set(by_members) == {
        frozenset({"u1"}),
        frozenset({"u2"}),
        frozenset({"u1", "u2"}),
        frozenset({"u3"}),
        frozenset({"z"}),
    }
    assert by_members[frozenset({"u1", "u2"})] == pytest.approx(p_dup)
    assert by_members[frozenset({"u1"})] == pytest.approx(1.0 - p_dup)
    assert by_members[frozenset({"u2"})] == pytest.approx(1.0 - p_dup)
    assert by_members[frozenset({"u3"})] == 1.0


def test_single_source_result_does_not_depend_on_its_label():
    """One source is a duplicate search: the same data resolves the same
    under either label, and no profiles at all raises."""
    pubs, auths = _single_input()
    empty_pubs = pd.DataFrame(columns=["publication_id"])
    empty_auths = pd.DataFrame(columns=["publication_id", "profile_id"])
    a_only = resolve(*stack(pubs, auths), max_rounds=1, seed=42)
    b_only = resolve(
        *stack(empty_pubs, empty_auths, pubs, auths), max_rounds=1, seed=42
    )
    assert sorted(a_only.pair_probabilities["probability"]) == sorted(
        b_only.pair_probabilities["probability"]
    )
    assert sorted(a_only.block_probabilities["probability"]) == sorted(
        b_only.block_probabilities["probability"]
    )
    assert set(a_only.block_probabilities["source"]) == {"a"}
    assert set(b_only.block_probabilities["source"]) == {"b"}
    with pytest.raises(ValidationError):
        resolve(*stack(empty_pubs, empty_auths))


def test_convergence_crossing_is_not_converged():
    """One edge flipping 0.9 -> 0.1 among 10,000 unchanged edges: the
    primary rule catches it (the old MSE rule did not)."""
    old = {("a", f"x{i}"): 0.9 for i in range(10_000)}
    old[("a", "flip")] = 0.9
    new = dict(old)
    new[("a", "flip")] = 0.1
    assert not _converged(new, old, decision_threshold=0.5, convergence_tol=0.05)


def test_convergence_secondary_catches_within_side_drift():
    old = {("a", "x"): 0.55, ("b", "y"): 0.1}
    new = {("a", "x"): 0.75, ("b", "y"): 0.1}
    assert not _converged(new, old, 0.5, 0.05)


def test_convergence_new_edge_above_threshold_is_crossing():
    old = {("a", "x"): 0.9}
    new = {("a", "x"): 0.9, ("a", "b2"): 0.8}
    assert not _converged(new, old, 0.5, 0.05)


def test_convergence_disappearing_edge_is_crossing():
    old = {("a", "x"): 0.9, ("a", "gone"): 0.6}
    new = {("a", "x"): 0.9}
    assert not _converged(new, old, 0.5, 0.05)


def test_convergence_threshold_jitter_never_converges():
    """0.51 -> 0.49 flips sides each round: documented to run to
    max_rounds."""
    a = {("a", "x"): 0.51}
    b = {("a", "x"): 0.49}
    assert not _converged(b, a, 0.5, 0.05)
    assert not _converged(a, b, 0.5, 0.05)


def test_convergence_first_iteration_never_converges():
    assert not _converged({}, None, 0.5, 0.05)


def test_convergence_drift_floor_ignores_tiny_edges():
    old = {("a", "x"): 0.04, ("b", "y"): 0.9}
    new = {("a", "x"): 0.0, ("b", "y"): 0.9}
    assert _converged(new, old, 0.5, 0.05)


def test_convergence_drift_tolerance_boundary_is_inclusive():
    assert _converged({("a", "x"): 0.05}, {("a", "x"): 0.0}, 0.5, 0.05)
    assert not _converged({("a", "x"): 0.0501}, {("a", "x"): 0.0}, 0.5, 0.05)


def test_convergence_small_drift_converges():
    old = {("a", "x"): 0.9, ("b", "y"): 0.1, ("a", "z"): 0.58}
    new = {("a", "x"): 0.93, ("b", "y"): 0.12, ("a", "z"): 0.56}
    assert _converged(new, old, 0.5, 0.05)


def test_rounds_split_false_merge_and_merge_miss(monkeypatch):
    pubs_a, auths_a, pubs_b, auths_b = _loop_data()
    judge = _StubJudge({
        ("a1", "a2"): False,  # false duplicate -> different
        ("x1", "y1"): True,   # undecided cross pair -> same
    })
    out = resolve(
        *stack(pubs_a, auths_a, pubs_b, auths_b),
        judge=judge,
        # Six askable pairs compete for the batch (the confident decoys
        # sit in criterion (a) and a1~a2 ranks last in criterion (b)); the
        # scenario needs both target pairs asked.
        judge_batch_size=6,
        max_rounds=3,
        # Under the partition posterior the miss sits at ~0.117 (the
        # x1~y2 name prior dominates), below the default uncertain_p=0.15
        # band, so the loop would never ask the judge about it.
        uncertain_p=0.1,
        seed=42,
    )
    table = out.pair_probabilities
    dup = table[((table["profile_id_1"] == "a1") & (table["profile_id_2"] == "a2"))
                | ((table["profile_id_1"] == "a2") & (table["profile_id_2"] == "a1"))]
    cross = table[((table["profile_id_1"] == "x1") & (table["profile_id_2"] == "y1"))
                  | ((table["profile_id_1"] == "y1") & (table["profile_id_2"] == "x1"))]
    if len(dup):
        assert float(dup["probability"].max()) < 0.5
    assert len(cross) and float(cross["probability"].max()) >= 0.5
    suspect_keys = {
        tuple(sorted((s.profile_id_1, s.profile_id_2))) for s in out.review_pairs.itertuples()
    }
    # Verified pairs are resolved, not suspicious.
    assert tuple(sorted(("a1", "a2"))) not in suspect_keys
    assert tuple(sorted(("x1", "y1"))) not in suspect_keys
    assert len(out.verdicts) == 2


def test_judge_without_an_answer_is_asked_once_per_pair():
    """A judge that is there but has no answer for a pair (an empty or
    unparseable reply) gives no verdict, and the pair is not asked again:
    the rounds end when every candidate has been put to it once."""
    pubs_a, auths_a, pubs_b, auths_b = _loop_data()
    judge = _StubJudge({})  # no answer for any pair
    out = resolve(
        *stack(pubs_a, auths_a, pubs_b, auths_b),
        judge=judge,
        judge_batch_size=5,
        max_rounds=3,
        seed=42,
    )
    assert len(out.verdicts) == 0
    assert judge.calls and len(judge.calls) == len(set(judge.calls))
    assert out.rounds == 2  # one batch asks them all; then none is left


def test_hard_pairs_never_asked_or_listed():
    """Human labels are settled by definition: a must_link pair is never
    sent to the judge (at P = 1.0 with low name overlap it used to satisfy
    selection criterion (a) every run) and never reappears in
    review_pairs — that is what makes the run → review → label → re-run
    loop terminate."""
    pubs_a, auths_a, pubs_b, auths_b = _loop_data()
    labels = pd.DataFrame({
        "profile_id_1": ["x1"], "source_1": ["a"],
        "profile_id_2": ["y1"], "source_2": ["b"],
    })
    judge = _StubJudge({("a1", "a2"): False})
    out = resolve(
        *stack(pubs_a, auths_a, pubs_b, auths_b),
        must_link=labels,
        judge=judge,
        judge_batch_size=5,
        max_rounds=3,
        seed=42,
    )
    asked_ids = {(p1.id, p2.id) for p1, p2 in judge.calls}
    assert ("x1", "y1") not in asked_ids
    suspect_ids = {
        tuple(sorted((s.profile_id_1, s.profile_id_2))) for s in out.review_pairs.itertuples()
    }
    assert tuple(sorted(("x1", "y1"))) not in suspect_ids


def test_resolve_accepts_verdicts():
    ver = pd.DataFrame({
        "profile_id_1": ["a1"], "source_1": ["a"],
        "profile_id_2": ["b1"], "source_2": ["b"],
        "verdict": ["yes"], "reliability": [0.95],
    })
    pubs_a = pd.DataFrame({"publication_id": ["P1"], "doi": ["10.1/x"]})
    auths_a = pd.DataFrame({"publication_id": ["P1"], "profile_id": ["a1"], "name": ["A One"]})
    pubs_b = pd.DataFrame({"publication_id": ["Q1"], "doi": ["10.1/x"]})
    auths_b = pd.DataFrame({"publication_id": ["Q1"], "profile_id": ["b1"], "name": ["B One"]})
    out = resolve(*stack(pubs_a, auths_a, pubs_b, auths_b), verdicts=ver, seed=1,
                  max_rounds=1)
    pairs = out.pair_probabilities
    row = pairs[(pairs["profile_id_1"] == "a1") & (pairs["profile_id_2"] == "b1")]
    assert len(row) and float(row["probability"].iloc[0]) >= 0.5


def test_isolated_profile_in_blocks_and_clusters():
    pubs_a = pd.DataFrame({"publication_id": ["P1", "P2"], "doi": ["10.1/x", None]})
    auths_a = pd.DataFrame({"publication_id": ["P1", "P2"], "profile_id": ["a1", "lonely"]})
    pubs_b = pd.DataFrame({"publication_id": ["Q1"], "doi": ["10.1/x"]})
    auths_b = pd.DataFrame({"publication_id": ["Q1"], "profile_id": ["b1"]})
    out = resolve(*stack(pubs_a, auths_a, pubs_b, auths_b), seed=1, max_rounds=1)
    row = out.block_probabilities[out.block_probabilities["profile_id"] == "lonely"]
    assert len(row) == 1
    assert row["source"].iloc[0] == "a"
    assert float(row["probability"].iloc[0]) == pytest.approx(1.0)
    assert not (out.pair_probabilities["profile_id_1"] == "lonely").any()
    assert not (out.pair_probabilities["profile_id_2"] == "lonely").any()
    assert len(out.partition[out.partition["profile_id"] == "lonely"]) == 1


def test_resolve_rejects_out_of_range_settings_and_unknown_names():
    """The flat keywords go through the same validation, and a misspelt
    setting is a TypeError — there is no catch-all."""
    pubs_a, auths_a, pubs_b, auths_b = _loop_data()
    with pytest.raises(ValueError, match="match_reliability"):
        resolve(*stack(pubs_a, auths_a, pubs_b, auths_b), match_reliability=1.0)
    with pytest.raises(TypeError):
        resolve(*stack(pubs_a, auths_a, pubs_b, auths_b), mcmc_sample=10)


def test_plain_run_with_loop_budget_stops_after_one_pass():
    """judge=None is a plain run regardless of max_rounds: one pipeline
    pass, no verdicts, empty review/disagreement machinery."""
    pubs_a, auths_a, pubs_b, auths_b = _loop_data()
    out = resolve(
        *stack(pubs_a, auths_a, pubs_b, auths_b),
        max_rounds=3,
        seed=42,
    )
    assert out.rounds == 1
    assert len(out.verdicts) == 0


def test_resolve_result_frames_and_to_csv_round_trip(tmp_path):
    pubs_a, auths_a, pubs_b, auths_b = _loop_data()
    out = resolve(*stack(pubs_a, auths_a, pubs_b, auths_b), seed=42, max_rounds=1)
    assert isinstance(out, ResolveResult)
    assert set(out.frames()) == {
        "pair_probabilities", "block_probabilities", "partition",
        "verdicts", "review_pairs", "review_publications",
        "review_unlinked_authors", "review_distinct",
    }
    out.to_csv(tmp_path / "res")
    for name, frame in out.frames().items():
        back = pd.read_csv(tmp_path / "res" / f"{name}.csv")
        assert list(back.columns) == list(frame.columns)
        assert len(back) == len(frame)


def test_pair_output_rows_are_valid_constraint_rows(tmp_path):
    """One pair schema in and out: the pair frames carry the four columns
    the constraint inputs require, so their rows — here after a CSV round
    trip, as in the run → review → label → re-run loop — can be passed
    back as must_link or cannot_link unchanged."""
    pubs, auths = _single_input()
    out = resolve(*stack(pubs, auths), max_rounds=1, seed=42)
    for frame in (out.pair_probabilities, out.review_pairs, out.verdicts):
        assert REQUIRED_PAIR_COLUMNS <= set(frame.columns)
    assert len(out.pair_probabilities) == 1  # the u1 ~ u2 name edge

    out.to_csv(tmp_path)
    labels = pd.read_csv(tmp_path / "pair_probabilities.csv")
    together = resolve(*stack(pubs, auths), must_link=labels, max_rounds=1, seed=42)
    assert list(together.pair_probabilities["probability"]) == [1.0]
    apart = resolve(*stack(pubs, auths), cannot_link=labels, max_rounds=1, seed=42)
    assert apart.pair_probabilities.empty


def test_three_sources_with_free_labels_link_transitively():
    """Any number of sources, under any labels.  Two sources that share
    no publication are still reconciled through a third: i1 ~ o1 by one
    matched paper, o1 ~ s1 by another, so all three end in one block
    although nothing matches archive with scopus directly."""
    publications = pd.DataFrame({
        "publication_id": ["X", "X", "Y", "Y"],
        "source": ["archive", "openalex", "openalex", "scopus"],
        "doi": ["10.1/x", "10.1/x", "10.1/y", "10.1/y"],
    })
    authorships = pd.DataFrame({
        "publication_id": ["X", "X", "Y", "Y"],
        "source": ["archive", "openalex", "openalex", "scopus"],
        "profile_id": ["i1", "o1", "o1", "s1"],
    })
    out = resolve(publications, authorships, max_rounds=1, seed=1)

    # One block holding the three profiles, one per source.
    blocks = out.partition.groupby("block_id")
    assert [sorted(zip(g["source"], g["profile_id"])) for _, g in blocks] == [
        [("archive", "i1"), ("openalex", "o1"), ("scopus", "s1")]
    ]
    # Edges exist only where a publication was matched: the archive ~
    # scopus pair is a non-edge, co-blocked by transitivity alone.
    pairs = out.pair_probabilities
    assert sorted(zip(pairs["source_1"], pairs["source_2"])) == [
        ("archive", "openalex"), ("openalex", "scopus"),
    ]
    assert (pairs["probability"] > 0.9).all()


_DIGEST_SCRIPT = """
import hashlib
from helpers import chained_frames
from setmatch import resolve

out = resolve(*chained_frames(), max_rounds=1, seed=7, mcmc_max_moves_per_profile=400)
digest = hashlib.sha256()
for name, frame in out.frames().items():
    digest.update(name.encode())
    digest.update(frame.to_csv(index=False).encode())
print(digest.hexdigest())
"""


def test_output_is_the_same_in_every_process():
    """A seed fixes the output whatever process computes it.  Python
    orders a set of strings (or of the ``Ref``s and ``Pair``s built on
    them) differently in every process, so anything that feeds a chain's
    random draws from such an order gives a different chain per process —
    invisible within one process, and to a test that only compares
    workers of one parent.  Two fresh interpreters with different hash
    seeds must agree on a sampled component.  The input is one on which
    reading a profile's neighbours from an unordered set gave a different
    output for every hash seed."""
    tests_dir = Path(__file__).parent

    def digest(hash_seed: str) -> str:
        env = {
            **os.environ,
            "PYTHONHASHSEED": hash_seed,
            "PYTHONPATH": os.pathsep.join([str(tests_dir), str(tests_dir.parent)]),
        }
        done = subprocess.run(
            [sys.executable, "-c", _DIGEST_SCRIPT],
            env=env, capture_output=True, text=True, check=True,
        )
        return done.stdout.strip()

    assert digest("1") == digest("2")


def test_workers_change_the_run_time_only():
    """Sampling components in worker processes gives bit-identical output:
    components are independent and each chain's stream comes from the
    seed and the component, not from where or in what order it runs."""
    # Two same-name groups of 12 profiles: two components, both sampled.
    n = 12
    pubs = pd.DataFrame({"publication_id": [f"P{i}" for i in range(2 * n)]})
    auths = pd.DataFrame({
        "publication_id": [f"P{i}" for i in range(2 * n)],
        "profile_id": [f"u{i}" for i in range(2 * n)],
        "name": ["Ann One"] * n + ["Bob Two"] * n,
    })
    settings = dict(max_rounds=1, seed=7, mcmc_max_moves_per_profile=200)
    one = resolve(*stack(pubs, auths), **settings)
    two = resolve(*stack(pubs, auths), workers=2, **settings)
    for name, frame in one.frames().items():
        pd.testing.assert_frame_equal(frame, two.frames()[name])

    with pytest.raises(ValueError, match="workers"):
        resolve(*stack(pubs, auths), workers=0)


def test_distinct_profiles_are_kept_apart_and_listed_for_review():
    """a1 and a2, one name on one paper, are told to be different people:
    they end in different blocks without anybody being asked, and the
    pair is in ``review_distinct`` — the data would have linked them."""
    pubs_a, auths_a, pubs_b, auths_b = _loop_data()
    distinct = pd.DataFrame({"profile_id": ["a1", "a2", "x1"], "source": ["a", "a", "a"]})
    out = resolve(*stack(pubs_a, auths_a, pubs_b, auths_b), distinct=distinct, seed=0)

    block_of = dict(zip(out.partition["profile_id"], out.partition["block_id"]))
    assert block_of["a1"] != block_of["a2"]
    pairs = set(zip(out.pair_probabilities["profile_id_1"], out.pair_probabilities["profile_id_2"]))
    assert ("a1", "a2") not in pairs and ("a2", "a1") not in pairs
    # x1 "Zhou, Wei" resembles neither: only the namesakes are listed.
    listed = out.review_distinct[["profile_id_1", "profile_id_2", "name_overlap"]]
    assert listed.values.tolist() == [["a1", "a2", 1.0]]


def test_the_chains_live_through_the_run(monkeypatch):
    """With a judge, sampling is one run with stops: the engines are
    built once, the chains run a short stretch before each batch, the
    answers reach them as changes of weight, and at the end they run
    until they are done."""
    import setmatch.api as api

    events = []

    class Recording(api.InferenceRun):
        def __init__(self, *arguments):
            events.append("built")
            super().__init__(*arguments)

        def advance(self, moves_per_profile=None):
            events.append(("advance", moves_per_profile))
            super().advance(moves_per_profile)

        def add_weights(self, changes):
            events.append(("weights", len(changes) > 0))
            super().add_weights(changes)

    monkeypatch.setattr(api, "InferenceRun", Recording)
    pubs_a, auths_a, pubs_b, auths_b = _loop_data()
    out = resolve(
        *stack(pubs_a, auths_a, pubs_b, auths_b),
        judge=_StubJudge({("a1", "a2"): False}),
        judge_batch_size=6,
        max_rounds=3,
        uncertain_p=0.1,
        exact_max_nodes=0,  # sampled, so there are chains to go on
        mcmc_moves_per_profile_between_asks=40,
        seed=42,
    )
    assert len(out.verdicts) == 1
    assert events.count("built") == 1
    assert events[1:3] == [("advance", 40), ("weights", True)]  # stretch, batch, answer
    assert events[-1] == ("advance", None)  # nothing left to ask: to the end
    assert all(moves == 40 for kind, moves in events[1:-1] if kind == "advance")

    # A plain run: built, and run to the end.
    events.clear()
    resolve(*stack(pubs_a, auths_a, pubs_b, auths_b), seed=42)
    assert events == ["built", ("advance", None)]
