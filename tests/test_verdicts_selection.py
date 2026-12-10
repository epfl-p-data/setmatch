"""Candidate selection: which pairs the judge is asked about."""
from __future__ import annotations

from setmatch.config import (
    VerdictConfig,
)
from setmatch.model import (
    NameIndex,
)
from setmatch.types import Pair, Ref
from setmatch.verdicts import (
    select_candidates,
)
from setmatch.verdicts.selection import _inside_big_blocks


def test_selection_catches_confident_different_name_pairs():
    probs = {
        Pair.of(Ref("a", "x1"), Ref("b", "y1")): 1.0,
        Pair.of(Ref("a", "x2"), Ref("b", "y2")): 0.95,
        Pair.of(Ref("a", "x3"), Ref("b", "y3")): 0.5,
    }
    names = {
        Ref("a", "x1"): ["Larsen, Nova"], Ref("a", "x2"): ["Smith, John"],
        Ref("a", "x3"): ["Doe, Jane"],
        Ref("b", "y1"): ["Larsen, Pia"], Ref("b", "y2"): ["Smith, Kate"],
        Ref("b", "y3"): ["Doe, John"],
    }
    idf = {"larsen": 1.0, "nova": 3.0, "pia": 3.0,
           "smith": 1.0, "john": 3.0, "kate": 3.0, "doe": 2.0, "jane": 2.0}
    picked = select_candidates(
        probs, NameIndex(names, idf), VerdictConfig(judge_batch_size=5)
    )
    keys = [p.pair for p in picked]
    assert Pair.of(Ref("a", "x1"), Ref("b", "y1")) in keys  # confident + different names
    # high p, low overlap (smith only shared)
    assert Pair.of(Ref("a", "x2"), Ref("b", "y2")) in keys
    assert Pair.of(Ref("a", "x3"), Ref("b", "y3")) in keys  # undecided band


def test_selection_respects_k_and_exclude():
    probs = {
        Pair.of(Ref("a", f"x{i}"), Ref("b", f"y{i}")): 1.0 for i in range(5)
    }
    names = {
        **{Ref("a", f"x{i}"): [f"Aa {i}"] for i in range(5)},
        **{Ref("b", f"y{i}"): [f"Bb {i}"] for i in range(5)},
    }
    picked = select_candidates(
        probs, NameIndex(names, {}), VerdictConfig(judge_batch_size=2)
    )
    assert len(picked) == 2
    excluded = {Pair.of(Ref("a", "x0"), Ref("b", "y0"))}
    picked2 = select_candidates(probs, NameIndex(names, {}), exclude=excluded)
    assert Pair.of(Ref("a", "x0"), Ref("b", "y0")) not in [p.pair for p in picked2]


def _same_surname_block(n):
    """n profiles with one and the same name, all merged with
    confidence: every pair at 0.99 and nothing in the names to set any
    two apart, so no pair is "confident with clearly different names"."""
    refs = [Ref("a", f"c{i}") for i in range(n)]
    names = {ref: ["Chen, A."] for ref in refs}
    probs = {Pair.of(u, v): 0.99 for i, u in enumerate(refs) for v in refs[i + 1:]}
    return refs, names, probs


def test_selection_mixes_the_reasons_to_ask():
    """A batch takes from each reason in turn.  Ranked as one list, the
    pairs inside a confident same-surname block came after every
    undecided pair — the model is surest of them — and were never
    reached."""
    refs, names, probs = _same_surname_block(4)
    undecided = [Pair.of(Ref("a", f"u{i}"), Ref("b", f"v{i}")) for i in range(6)]
    for i, pair in enumerate(undecided):
        probs[pair] = 0.5 + 0.01 * i
        names[pair.p], names[pair.q] = [f"Unwin, Pat{i}"], [f"Unwin, Pat{i}"]
    idf = {"chen": 1.0, "unwin": 1.0}
    config = VerdictConfig(judge_batch_size=4)

    # Without the partition there is no block to question, and the pairs
    # nearest the boundary fill the batch.
    plain = select_candidates(probs, NameIndex(names, idf), config)
    assert [c.pair for c in plain] == undecided[:4]

    mixed = select_candidates(
        probs, NameIndex(names, idf), config, partition=[frozenset(refs)]
    )
    inside = [c.pair for c in mixed if c.pair.p in refs and c.pair.q in refs]
    assert len(inside) == 2  # every other turn; the rest are undecided pairs
    assert [c.pair for c in mixed if c.pair in undecided] == undecided[:2]
    assert len({c.pair for c in mixed}) == 4


def test_selection_spreads_block_questions_over_the_blocks():
    """One pair per big block and per turn, largest block first — a batch
    is not spent on one block while the others wait.  A block of two is
    just a pair: not big."""
    big, names, probs = _same_surname_block(4)
    small = [Ref("b", f"d{i}") for i in range(3)]
    couple = [Ref("b", "e0"), Ref("b", "e1")]
    for group, surname in ((small, "Dai"), (couple, "Eng")):
        for ref in group:
            names[ref] = [f"{surname}, A."]
        for i, u in enumerate(group):
            for v in group[i + 1:]:
                probs[Pair.of(u, v)] = 0.99
    partition = [frozenset(couple), frozenset(small), frozenset(big)]
    candidates = select_candidates(
        probs, NameIndex(names, {}), VerdictConfig(judge_batch_size=len(probs))
    )
    queue = _inside_big_blocks(candidates, partition)

    def block(candidate):
        return "big" if candidate.profile_1 in big else "small"

    assert all(c.profile_1 not in couple for c in queue)
    # 6 pairs in the block of four, 3 in the block of three.
    assert [block(c) for c in queue] == ["big", "small"] * 3 + ["big"] * 3


def test_block_questions_follow_what_each_block_has_had_per_member():
    """The next question goes to the block that has had the fewest per
    member, the larger on a tie: a block already asked about waits, and
    a block's share of the questions grows with its size."""
    big, names, probs = _same_surname_block(6)   # 15 pairs
    small = [Ref("b", f"d{i}") for i in range(3)]  # 3 pairs
    for ref in small:
        names[ref] = ["Dai, A."]
    for i, u in enumerate(small):
        for v in small[i + 1:]:
            probs[Pair.of(u, v)] = 0.99
    partition = [frozenset(big), frozenset(small)]
    index = NameIndex(names, {})
    candidates = select_candidates(probs, index, VerdictConfig(judge_batch_size=len(probs)))

    def blocks_of(queue):
        return ["big" if c.profile_1 in big else "small" for c in queue]

    # Twice the members, twice the questions: 6 and 3 profiles.
    fresh = blocks_of(_inside_big_blocks(candidates, partition))
    assert fresh[:9] == ["big", "small", "big", "big", "small", "big", "big", "small", "big"]

    # The big block has had two questions already (2 per 6 members): the
    # small one goes first; then both stand at one per three members and
    # the larger goes.
    had = [Pair.of(big[0], big[1]), Pair.of(big[0], big[2])]
    left = [c for c in candidates if c.pair not in had]
    assert blocks_of(_inside_big_blocks(left, partition, had))[:3] == ["small", "big", "small"]


def test_confident_pair_with_clashing_initials_is_asked_first():
    """The name overlap ignores initials: "Hugo Moreau" and "Gaspard
    Moreau" overlap like one name, and a confident pair of them used
    to wait behind every undecided pair.  Clashing initials now count as
    clearly different names.  Agreeing or partly matching ones do not."""
    names = {
        Ref("a", "h"): ["Hugo Moreau"], Ref("a", "g"): ["Gaspard Moreau"],
        Ref("a", "c1"): ["Cheng, H."], Ref("a", "c2"): ["Cheng, H. L."],
        Ref("a", "m1"): ["Molinari, J.-F."], Ref("a", "m2"): ["Jean-François Molinari"],
        Ref("a", "u1"): ["Unwin, Pat"], Ref("a", "u2"): ["Unwin, Pat"],
    }
    clash = Pair.of(Ref("a", "h"), Ref("a", "g"))
    partial = Pair.of(Ref("a", "c1"), Ref("a", "c2"))
    agree = Pair.of(Ref("a", "m1"), Ref("a", "m2"))
    undecided = Pair.of(Ref("a", "u1"), Ref("a", "u2"))
    probs = {clash: 0.99, partial: 0.99, agree: 0.99, undecided: 0.5}
    # Rare surnames: every pair here overlaps well above 0.5.
    idf = {"moreau": 5.0, "molinari": 5.0, "cheng": 5.0}
    picked = select_candidates(probs, NameIndex(names, idf), VerdictConfig(judge_batch_size=4))
    assert [c.initials for c in picked if c.pair == clash] == ["clash"]
    assert picked[0].pair == clash and picked[0].name_overlap > 0.5
    # The others are asked through the undecided queue, nearest 0.5 first.
    assert picked[1].pair == undecided
    assert {picked[2].pair, picked[3].pair} == {partial, agree}


def test_selection_skips_unnamed_pairs():
    probs = {Pair.of(Ref("a", "x1"), Ref("b", "y1")): 1.0}
    picked = select_candidates(probs, NameIndex({}))
    assert picked == []
