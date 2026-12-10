"""Evidence: which cross pairs of a publication match become edges, and
the structural base that counts the competitors among them."""
from __future__ import annotations

import math

import pandas as pd
import pytest
from helpers import stack

from setmatch.config import ModelConfig
from setmatch.model import MatchFactor, NameIndex, build_partition_model, prepare_inputs
from setmatch.model.evidence import (
    compute_priors,
    plausible_pairs,
)
from setmatch.types import Pair, Ref


def _named(source: str, *names: str) -> dict[Ref, list[str]]:
    """Profiles ``<source>0``, ``<source>1``, ... with one name each."""
    return {Ref(source, f"{source}{i}"): [name] for i, name in enumerate(names)}


# A small match: two authors with a name counterpart, one without on each side.
_SMALL_A = _named("a", "Ann Baker", "Bob Cole", "Zed Quill")
_SMALL_B = _named("b", "A. Baker", "B. Cole", "Yan Xu")
ANN, BOB, ZED = _SMALL_A
BAKER, COLE, YAN = _SMALL_B


def test_plausible_pairs_are_the_name_overlaps():
    """Name-overlapping cross pairs are edges, and nothing else is: an
    author with no name counterpart gets no edge, however small the
    match, and the two authors who have one are not linked to each
    other's."""
    names = NameIndex({**_SMALL_A, **_SMALL_B})
    kept = plausible_pairs(set(_SMALL_A), set(_SMALL_B), names)
    assert kept == {Pair.of(ANN, BAKER), Pair.of(BOB, COLE)}
    assert not any(ZED in pair or YAN in pair for pair in kept)


def test_a_word_one_letter_apart_is_compatible_but_no_edge():
    """A long word with one letter changed or missing keeps two profiles
    compatible — it may be a misspelling — but it is no shared word: no
    edge, no overlap.  Two letters, or a short word, are not even that."""
    side_a = _named(
        "a", "Bertollini, C.", "Denisenko, I.", "Zappetti, A.", "Wang, Li", "Ann Baker"
    )
    side_b = _named(
        "b", "Bertolini, Cristiano", "Y. Denysenko", "Zapeti, Alba", "M. Wong", "A. Baker"
    )
    names = NameIndex({**side_a, **side_b})
    refs_a, refs_b = list(side_a), list(side_b)
    compatible = [names.compatible(a, b) for a, b in zip(refs_a, refs_b)]
    assert compatible == [True, True, False, False, True]
    assert plausible_pairs(set(side_a), set(side_b), names) == {Pair.of(refs_a[4], refs_b[4])}
    assert names.overlap(refs_a[0], refs_b[0]) == 0.0
    assert not names.compatible(refs_a[0], refs_b[1])


def test_plausible_pairs_in_a_large_match_are_name_overlaps_only():
    """In a long author list too, an author with no name counterpart gets
    no edge from the match, and the edge count stays linear in the author
    lists, not their product."""
    n = 11
    side_a = _named("a", *(f"Given Surname{chr(97 + i) * 3}" for i in range(n)), "Zed Quill")
    side_b = _named("b", *(f"G. Surname{chr(97 + i) * 3}" for i in range(n)))
    kept = plausible_pairs(set(side_a), set(side_b), NameIndex({**side_a, **side_b}))
    refs_a, refs_b = list(side_a), list(side_b)
    assert kept == {Pair.of(refs_a[i], refs_b[i]) for i in range(n)}  # n, not n * (n + 1)
    assert not any(refs_a[-1] in pair for pair in kept)               # Zed Quill: no edge


def test_structural_base_counts_the_competitors_among_the_edges():
    """The base of a pair is logit(min(1/d, 1/2)), d the larger number of
    counterparts its two endpoints keep in the match — not the size of the
    author lists."""
    side_a = _named("a", "Ann Baker", "Al Baker", "Abe Baker", "Bob Cole", "Cy Dunn", "Cal Dunn")
    side_b = _named("b", "A. Baker", "B. Cole", "C. Dunn")
    names = NameIndex({**side_a, **side_b})
    factor = MatchFactor(
        Ref("a", "P"), Ref("b", "Q"), set(side_a), set(side_b), 0.95, "doi_exact",
        plausible=plausible_pairs(set(side_a), set(side_b), names),
    )
    base, _lift = compute_priors(factor.edges(), [factor], names, set(), ModelConfig())
    (ann, al, abe, bob, cy, cal), (baker, cole, dunn) = list(side_a), list(side_b)
    # Three Bakers for one "A. Baker": each pair is one of three.
    for one in (ann, al, abe):
        assert base[Pair.of(one, baker)] == pytest.approx(math.log(1 / 2))  # logit(1/3)
    # Two Dunns for one: a coin toss, the neutral base.  Bob has no competitor: neutral too.
    assert base[Pair.of(cy, dunn)] == base[Pair.of(cal, dunn)] == pytest.approx(0.0)
    assert base[Pair.of(bob, cole)] == pytest.approx(0.0)


def test_coauthorship_no_longer_chains_people_into_one_component():
    """Two matched papers sharing an author.  With every cross pair an
    edge, Bob's two papers linked all six profiles into one component;
    with name-overlapping pairs, each person's two profiles form their
    own component."""
    pubs = pd.DataFrame({"publication_id": ["P1", "P2"], "doi": ["10.1/x", "10.1/y"]})
    auths_a = pd.DataFrame({
        "publication_id": ["P1", "P1", "P2", "P2"],
        "profile_id": ["ann", "bob", "bob", "cy"],
        "name": ["Ann Baker", "Bob Cole", "Bob Cole", "Cy Dunn"],
    })
    auths_b = pd.DataFrame({
        "publication_id": ["P1", "P1", "P2", "P2"],
        "profile_id": ["ann", "bob", "bob", "cy"],
        "name": ["A. Baker", "B. Cole", "B. Cole", "C. Dunn"],
    })
    model = build_partition_model(prepare_inputs(*stack(pubs, auths_a, pubs, auths_b)))
    assert model.edges == {
        Pair.of(Ref("a", person), Ref("b", person)) for person in ("ann", "bob", "cy")
    }
    assert sorted(len(c.nodes) for c in model.components()) == [2, 2, 2]
