"""Prepared per-component terms shared by both inference engines.

:class:`FactorTerm` owns the factor energy — the partial-satisfaction
formula lives once, on the term.  :func:`_prepare_component` turns a
model component into the integer-indexed :class:`_ComponentData` both
engines consume, which owns the full partition energy and the
index-to-ref block conversion.
"""

from __future__ import annotations

from collections import defaultdict
from typing import NamedTuple

from setmatch.model import PartitionModel
from setmatch.model.names import words_compatible
from setmatch.types import Ref, logit


def _pair(i: int, j: int) -> tuple[int, int]:
    """Canonical integer-index pair: the smaller index first."""
    return (i, j) if i < j else (j, i)


class FactorTerm(NamedTuple):
    """A publication factor term of the energy.

    ``a`` / ``b`` are the component-local indices of the two author sets
    — those of the match's authors that are in this component —
    ``logit_r`` the log-odds of the factor reliability and ``size`` the
    size of the smaller author set of the whole match.  The term's
    energy contribution is ``-logit_r`` times the partial-satisfaction
    score (the authors of ``a`` co-blocked with some member of the other
    side, over ``size``): satisfied factors pull their two sides
    together, and energy follows the physics convention — lower is more
    likely (P ∝ exp(-E)).
    """

    a: tuple[int, ...]
    b: tuple[int, ...]
    logit_r: float
    size: int

    def energy(self, block_of) -> float:
        """Energy of the factor under the ``block_of`` mapping."""
        bset = {block_of[j] for j in self.b}
        satisfied = sum(block_of[i] in bset for i in self.a) / self.size
        return -self.logit_r * satisfied


class FactorCounts:
    """The factor terms of a component, kept counted while a state moves.

    Reading a factor from the state costs as much as its publication is
    large, and a sampler reads factors at every move.  So each factor
    keeps how many authors of each side every block holds, and how many
    authors of ``a`` are with someone of the other side (``satisfied``,
    what its energy is made of).  :meth:`move` updates them when a profile
    changes block, at a cost that follows the number of factors the
    profile is in, and the reads cost no more.

    ``factors_of[k]`` lists the factors profile k is in, by index.
    """

    def __init__(self, factors: list[FactorTerm], block_of) -> None:
        self.factors = factors
        self.factors_of: list[list[int]] = [[] for _ in block_of]
        # Per profile, its factors again, each with the side it is on.
        self._sides: list[list[tuple[int, bool]]] = [[] for _ in block_of]
        self._count_a: list[dict[int, int]] = []
        self._count_b: list[dict[int, int]] = []
        self.satisfied: list[int] = []
        for f_idx, term in enumerate(factors):
            count_a: dict[int, int] = defaultdict(int)
            count_b: dict[int, int] = defaultdict(int)
            for i in term.a:
                self.factors_of[i].append(f_idx)
                self._sides[i].append((f_idx, True))
                count_a[block_of[i]] += 1
            for j in term.b:
                self.factors_of[j].append(f_idx)
                self._sides[j].append((f_idx, False))
                count_b[block_of[j]] += 1
            self._count_a.append(dict(count_a))
            self._count_b.append(dict(count_b))
            self.satisfied.append(
                sum(count for label, count in count_a.items() if label in count_b)
            )

    def move(self, k: int, old: int, new: int) -> None:
        """Profile k leaves block ``old`` for block ``new``."""
        if old == new:
            return
        satisfied = self.satisfied
        for f_idx, on_a in self._sides[k]:
            count_a = self._count_a[f_idx]
            count_b = self._count_b[f_idx]
            if on_a:
                left = count_a[old] - 1
                if left:
                    count_a[old] = left
                else:
                    del count_a[old]
                count_a[new] = count_a.get(new, 0) + 1
                satisfied[f_idx] += (new in count_b) - (old in count_b)
            else:
                # The last of its side to leave a block leaves the other
                # side's authors there unmatched; the first to arrive
                # matches those it finds.
                left = count_b[old] - 1
                if left:
                    count_b[old] = left
                else:
                    del count_b[old]
                    satisfied[f_idx] -= count_a.get(old, 0)
                there = count_b.get(new, 0)
                count_b[new] = there + 1
                if not there:
                    satisfied[f_idx] += count_a.get(new, 0)

    def energy(self, f_idx: int) -> float:
        """Energy of one factor in the current state
        (:meth:`FactorTerm.energy`)."""
        term = self.factors[f_idx]
        return -term.logit_r * (self.satisfied[f_idx] / term.size)

    def worth(self, k: int, here: int, label: int) -> float:
        """What being in block ``label`` is worth to profile k, as energy
        over all its factors, the others staying where they are: the
        energy with k there, minus the energy with k in a block of its
        own.  ``here`` is the block k is counted in."""
        total = 0.0
        for f_idx, on_a in self._sides[k]:
            term = self.factors[f_idx]
            count_b = self._count_b[f_idx]
            if on_a:
                # k is matched once it is with someone of the other side.
                if label in count_b:
                    total -= term.logit_r / term.size
            elif count_b.get(label, 0) == (label == here):
                # k is of the other side, and the only one of it there:
                # it matches the authors of ``a`` in the block.
                matched = self._count_a[f_idx].get(label, 0)
                if matched:
                    total -= term.logit_r / term.size * matched
        return total


class _ComponentData(NamedTuple):
    """Prepared terms for one connected component, shared by both engines.

    Profiles are component-local integer indices (``node_list`` order).
    ``pair_terms`` are ``(i, j, w)``: one additive log-odds per weighted
    pair, applied when the two profiles are co-blocked.  Priors,
    co-occurrence and verdicts are pre-summed in ``pair_logit`` by the
    model builder, so no evidence kind is visible here; a factor with
    one author a side is added in too, and ``factors`` holds the others.  Must-link pairs
    carry no weight (constant on the support, reported at 1.0) and
    cannot-link pairs are not edges.  ``adj`` is the support: edges plus
    must-link pairs.  ``words`` is each profile's name words, by index
    (``None``: every pair is compatible), and ``distinct`` the profiles
    known to be all different people — see :meth:`compatible`.
    """

    node_list: list[Ref]
    node_index: dict[Ref, int]
    factors: list[FactorTerm]
    pair_terms: list[tuple[int, int, float]]
    must_link: set[tuple[int, int]]
    cannot_link: set[tuple[int, int]]
    adj: dict[int, set[int]]
    words: list[frozenset[str]] | None = None
    distinct: frozenset[int] = frozenset()

    def compatible(self, i: int, j: int) -> bool:
        """Whether profiles i and j may share a block: not two distinct
        profiles, and an edge or a must-link joins them or their names
        have something in common
        (:class:`setmatch.model.PartitionModel`)."""
        if i in self.distinct and j in self.distinct:
            return i == j
        if self.words is None or j in self.adj.get(i, ()):
            return True
        return words_compatible(self.words[i], self.words[j])

    def energy(self, block_of) -> float:
        """Energy of the partition ``block_of`` (profile index -> block
        id): every factor term, minus the weight of every co-blocked
        pair.  The one full-energy formula both engines score with."""
        total = 0.0
        for term in self.factors:
            total += term.energy(block_of)
        for u, v, w in self.pair_terms:
            if block_of[u] == block_of[v]:
                total -= w
        return total

    def blocks(self, block_of) -> list[frozenset[Ref]]:
        """The blocks of ``block_of`` as profile-ref sets, ordered by
        each block's smallest profile index."""
        members: dict[int, list[Ref]] = defaultdict(list)
        for ref, block in zip(self.node_list, block_of):
            members[block].append(ref)
        return [frozenset(refs) for refs in members.values()]


def _prepare_component(model: PartitionModel) -> _ComponentData:
    """Index one component's terms for the exact and MCMC engines."""
    node_list = sorted(model.nodes)
    node_index = {n: i for i, n in enumerate(node_list)}

    def index_pairs(pairs) -> set[tuple[int, int]]:
        return {_pair(node_index[e.p], node_index[e.q]) for e in pairs}

    must_link = index_pairs(model.must_link)
    cannot_link = index_pairs(model.cannot_link)
    weights = {
        _pair(node_index[e.p], node_index[e.q]): w for e, w in model.pair_logit.items()
    }
    factors = []
    for f in model.factors:
        a = tuple(node_index[u] for u in f.authors_1)
        b = tuple(node_index[v] for v in f.authors_2)
        if len(a) == 1 == len(b):
            # One author a side — most pieces of a match are: "grouped
            # with someone of the other side" can only mean "grouped with
            # that one", which is a weight on the pair.
            pair = _pair(a[0], b[0])
            weights[pair] = weights.get(pair, 0.0) + logit(f.reliability) / f.size
        else:
            factors.append(FactorTerm(a, b, logit(f.reliability), f.size))
    pair_terms = [(u, v, w) for (u, v), w in sorted(weights.items())]

    adj: dict[int, set[int]] = defaultdict(set)
    for p, q in model.edges:
        i, j = node_index[p], node_index[q]
        adj[i].add(j)
        adj[j].add(i)
    for i, j in must_link:
        adj[i].add(j)
        adj[j].add(i)

    words = None if model.words is None else [model.words[n] for n in node_list]
    distinct = frozenset(node_index[n] for n in model.distinct)
    return _ComponentData(
        node_list, node_index, factors, pair_terms, must_link, cannot_link, adj, words, distinct
    )
