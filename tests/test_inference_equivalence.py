"""Brute-force equivalence harness for the posterior over partitions.

The harness gate for the partition sampler (AGENTS.md, "Split-merge
sampler").  The posterior is over partitions of the profiles directly.

Semantics this harness pins down (the spec any sampler must satisfy):

- **Support.**  Partitions of the component's nodes such that every block
  induces a connected subgraph of the graph (``edges |
  must_link``) — plus: every must-link pair co-blocked, no cannot-link
  pair co-blocked (even transitively).
- **Energy.**  ``E(pi) = sum_f [log(1 - r_f) + s_f(pi) logit r_f]`` + one
  log-odds per co-blocked *edge* (name priors attract) + one
  signed weight per co-blocked *evidence* pair (co-occurrence units and
  LLM "different" verdicts repel, LLM "same" verdicts attract).
  Factor terms are unchanged; every pair is counted **once** per co-block.
  Must-link priors are constant on the support and drop out.

The reference here is deliberately independent of ``setmatch.inference``:
own enumeration, own energy.  It is anchored in three ways: hand-derived
closed forms for tiny cases; exact agreement with ``reference``'s
subgraph brute force on forest-shaped graphs (there the
subgraph-to-partition map is an energy-preserving bijection, so the two
posteriors coincide); and the shared-surname toy reproducing hand-derived
energies.

Sampler equivalence is asserted via :func:`assert_marginals_match` across
seeds.  The subject is the merge-split partition sampler
(``_ComponentSampler``, run per component with its own seed-derived RNG),
which must match the exact posterior everywhere the harness probes: forests,
disjoint edges, redundant wirings (cycles, cliques), verdict variants, the
shared-surname toy, and the colliding-names mixing trap.  The production exact engine
(``exact_posterior`` via ``infer_posterior``) is
cross-checked against this reference as well.
"""
from __future__ import annotations

import math
from collections import defaultdict

import pytest
from reference import (
    Pieces,
    block_connected,
    build_pair_logit,
    evidence_units,
    exact_partition_marginals,
    logit,
)
from reference import (
    brute_force_marginals as brute_force_subgraph_marginals,
)
from reference import (
    make_graph as make_test_llm_graph,
)

from setmatch.config import InferenceConfig
from setmatch.inference import Posterior, infer_posterior
from setmatch.inference.exact import exact_posterior
from setmatch.model import MatchFactor, PartitionModel
from setmatch.types import Pair, Ref

TOL = 0.02

# The harness's default chain length, in moves per profile.  Every chain
# runs exactly that long (earliest stop = cap): the gate measures the
# sampler at a fixed length, not its stopping rule.
DEFAULT_MOVES_PER_PROFILE = 25_600


def assert_marginals_match(
    built,
    tol: float = TOL,
    seeds=(1, 2, 3),
    sampler_factory=None,
    moves_per_profile: int = DEFAULT_MOVES_PER_PROFILE,
):
    """Equivalence gate: sampler marginals vs the exact partition posterior.

    Pair co-block marginals and singleton probabilities (the size-1 block
    entries) — the engines' full contract.  The default
    sampler is the production dispatcher at ``exact_max_nodes=0`` (MCMC
    everywhere) with the seed-derived per-component RNG; ``sampler_factory``
    overrides it (the harness self-check injects a rigged one).
    """
    graph, pieces = built
    exact = exact_partition_marginals(pieces)
    config = InferenceConfig(
        exact_max_nodes=0,
        mcmc_max_moves_per_profile=moves_per_profile,
        mcmc_min_moves_per_profile=moves_per_profile,
    )
    for seed in seeds:
        if sampler_factory is None:
            posterior = infer_posterior(graph, config, seed=seed)
        else:
            posterior = sampler_factory(seed).infer(graph)
        for e, p in exact["co_block"].items():
            got = posterior.pair_probability(e)
            assert abs(got - p) < tol, f"seed={seed} {e}: sampler={got:.4f} exact={p:.4f}"
        for u, p in exact["singleton"].items():
            got = posterior.blocks.get(frozenset({u}), 0.0)
            assert abs(got - p) < tol, f"seed={seed} singleton {u}: sampler={got:.4f} exact={p:.4f}"
        for e in pieces.must_link:
            assert posterior.pair_probability(e) == pytest.approx(1.0), \
                f"seed={seed} must-link pair {e} not 1.0"


# ---------------------------------------------------------------------------
# Graph builders (each returns (PartitionModel, Pieces))
# ---------------------------------------------------------------------------
def _factor(pid, qa, authors_1, authors_2) -> MatchFactor:
    return MatchFactor(pid, qa, authors_1, authors_2, 0.95, "doi_exact")


def make_disjoint_graph(llm_non_edges=None, llm_edges=None, must_link=(), cannot_link=()):
    """Three isolated single-edge components.

    On such graphs every partition fiber of the subgraph sampler is a
    singleton, so the legacy (edge-subspace) and partition posteriors
    coincide exactly.
    """
    pairs = [
        (Ref("a", "a1"), Ref("b", "b1")),
        (Ref("a", "a2"), Ref("b", "b2")),
        (Ref("a", "a3"), Ref("b", "b3")),
    ]
    nodes = {p for pair in pairs for p in pair}
    edges = {Pair.of(p, q) for p, q in pairs}
    edges -= {Pair.of(p, q) for p, q in cannot_link}
    prios = {
        Pair.of(Ref("a", "a1"), Ref("b", "b1")): 0.9,
        Pair.of(Ref("a", "a2"), Ref("b", "b2")): 0.7,
        Pair.of(Ref("a", "a3"), Ref("b", "b3")): 0.5,
    }
    prios = {e: p for e, p in prios.items() if e in edges}
    factors = [_factor(f"P{k}", f"Q{k}", {p}, {q}) for k, (p, q) in enumerate(pairs, 1)]
    must_link = {Pair.of(p, q) for p, q in must_link}
    cannot_link = {Pair.of(p, q) for p, q in cannot_link}
    coocc: dict[Pair, int] = {}
    graph = PartitionModel(
        nodes=frozenset(nodes),
        edges=frozenset(edges),
        pair_logit=build_pair_logit(edges, prios, coocc, llm_edges, llm_non_edges, must_link),
        factors=tuple(factors),
        must_link=frozenset(must_link),
        cannot_link=frozenset(cannot_link),
    )
    pieces = Pieces(nodes, edges, prios, factors, evidence_units(llm_non_edges, llm_edges),
                    must_link, cannot_link, coocc)
    return graph, pieces


def make_forest_graph(llm_non_edges=None, llm_edges=None, must_link=(), cannot_link=()):
    """Tree-shaped graph (a1-b1, a1-a2, a2-b2, a2-b3).

    On forests the subgraph-to-partition map is an energy-preserving
    bijection, so the legacy and partition posteriors coincide: the legacy
    sampler must already match the exact partition posterior here.
    """
    a1, a2 = Ref("a", "a1"), Ref("a", "a2")
    b1, b2, b3 = Ref("b", "b1"), Ref("b", "b2"), Ref("b", "b3")
    nodes = {a1, a2, b1, b2, b3}
    edges = {Pair.of(a1, b1), Pair.of(a1, a2),
             Pair.of(a2, b2), Pair.of(a2, b3)}
    edges -= {Pair.of(p, q) for p, q in cannot_link}
    prios = {
        Pair.of(a1, b1): 0.9,
        Pair.of(a1, a2): 0.6,
        Pair.of(a2, b2): 0.5,
        Pair.of(a2, b3): 0.4,
    }
    prios = {e: p for e, p in prios.items() if e in edges}
    factors = [_factor("P1", "Q1", {a1}, {b1}), _factor("P2", "Q2", {a2}, {b2, b3})]
    must_link = {Pair.of(p, q) for p, q in must_link}
    cannot_link = {Pair.of(p, q) for p, q in cannot_link}
    coocc = {Pair.of(a1, a2): 1}
    graph = PartitionModel(
        nodes=frozenset(nodes),
        edges=frozenset(edges),
        pair_logit=build_pair_logit(edges, prios, coocc, llm_edges, llm_non_edges, must_link),
        factors=tuple(factors),
        must_link=frozenset(must_link),
        cannot_link=frozenset(cannot_link),
    )
    pieces = Pieces(nodes, edges, prios, factors, evidence_units(llm_non_edges, llm_edges),
                    must_link, cannot_link, coocc)
    return graph, pieces


def make_clique_graph():
    """Redundant 4-clique, uniform prior, no verdicts.

    Every wiring of the class is redundant; the spanning-subgraph posterior
    re-counts the pair log-odds per on-edge instead of once per co-block.
    """
    x1, x2 = Ref("a", "x1"), Ref("a", "x2")
    y1, y2 = Ref("b", "y1"), Ref("b", "y2")
    nodes = {x1, x2, y1, y2}
    edges = {Pair.of(p, q) for p, q in
             [(x1, x2), (x1, y1), (x1, y2), (x2, y1), (x2, y2), (y1, y2)]}
    prios = {e: 0.7 for e in edges}
    factors = [_factor("P1", "Q1", {x1, x2}, {y1, y2})]
    graph = PartitionModel(
        nodes=frozenset(nodes),
        edges=frozenset(edges),
        pair_logit=build_pair_logit(edges, prios, {}, {}, {}),
        factors=tuple(factors),
        must_link=frozenset(),
        cannot_link=frozenset(),
    )
    pieces = Pieces(nodes, edges, prios, factors, [], set(), set(), {})
    return graph, pieces


def make_shared_surname_graph():
    """Redundant wiring where "different" verdicts must overcome the priors.

    Two people who share a surname — "Nova Larsen" and "Elin Larsen" — are
    recorded once per database under the same spellings, so the true pairs
    are a1~b1 and a2~b2.  Edges: the full cross bipartite
    (4-cycle) plus the within-A diagonal; every pair sharing "larsen" gets
    prior 0.9, the name-identical true pairs 0.99.  "Different" verdicts
    (0.95) sit on the two wrong cross pairs and the within-A diagonal, plus
    one on the within-B pair (a non-edge); one
    shared-publication unit sits on the within-A pair.

    Because every pair log-odds is counted once per co-block, the
    verdict-dominated split wins the posterior (split > 0.9, merged <
    0.01); a sampler that re-counts priors per on-edge would stay merged.
    """
    a1, a2 = Ref("a", "nova"), Ref("a", "elin")
    b1, b2 = Ref("b", "nova"), Ref("b", "elin")
    nodes = {a1, a2, b1, b2}
    edges = {Pair.of(a1, b1), Pair.of(a2, b2),
             Pair.of(a1, b2), Pair.of(a2, b1),
             Pair.of(a1, a2)}
    prios = {
        Pair.of(a1, b1): 0.99,
        Pair.of(a2, b2): 0.99,
        Pair.of(a1, b2): 0.9,
        Pair.of(a2, b1): 0.9,
        Pair.of(a1, a2): 0.9,
    }
    factors = [_factor("P1", "Q1", {a1, a2}, {b1, b2})]
    llm_non = {
        Pair.of(a1, b2): 0.95,
        Pair.of(a2, b1): 0.95,
        Pair.of(a1, a2): 0.95,
        Pair.of(b1, b2): 0.95,  # a non-edge
    }
    coocc = {Pair.of(a1, a2): 1}
    graph = PartitionModel(
        nodes=frozenset(nodes),
        edges=frozenset(edges),
        pair_logit=build_pair_logit(edges, prios, coocc, {}, llm_non),
        factors=tuple(factors),
        must_link=frozenset(),
        cannot_link=frozenset(),
    )
    pieces = Pieces(nodes, edges, prios, factors, evidence_units(llm_non, {}),
                    set(), set(), coocc)
    return graph, pieces


def make_collision_graph(coocc_count: int = 4):
    """Mixing trap at unit scale: three same-name people on both sides.

    a1..a3 / b1..b3 are three *different* people sharing one name; every
    cross and within-source pair is name-identical (prior 0.99), so the
    graph is a redundant 6-clique of high-prior edges.
    Co-occurrence (``coocc_count`` shared papers per within-source pair)
    makes any merged class strongly penalised, so the exact posterior
    splits into three same-name pairs (~15 log-odds below the merged
    state).  Leaving the merged state requires ~12 coordinated single-edge
    cuts, each accepted with ~1% — an edge-flip chain is trapped in the
    merged state; the merge-split move set escapes it.
    """
    a = {i: Ref("a", f"a{i}") for i in (1, 2, 3)}
    b = {i: Ref("b", f"b{i}") for i in (1, 2, 3)}
    nodes = set(a.values()) | set(b.values())
    cross = [(a[i], b[j]) for i in (1, 2, 3) for j in (1, 2, 3)]
    within_a = [(a[1], a[2]), (a[2], a[3]), (a[1], a[3])]
    within_b = [(b[1], b[2]), (b[2], b[3]), (b[1], b[3])]
    edges = {Pair.of(p, q) for p, q in cross + within_a + within_b}
    prios = {e: 0.99 for e in edges}
    factors = [_factor("P1", "Q1", set(a.values()), set(b.values()))]
    coocc = {Pair.of(p, q): coocc_count for p, q in within_a + within_b}
    graph = PartitionModel(
        nodes=frozenset(nodes),
        edges=frozenset(edges),
        pair_logit=build_pair_logit(edges, prios, coocc),
        factors=tuple(factors),
        must_link=frozenset(),
        cannot_link=frozenset(),
    )
    pieces = Pieces(nodes, edges, prios, factors, [], set(), set(), coocc)
    return graph, pieces


# ---------------------------------------------------------------------------
# Subject under test
# ---------------------------------------------------------------------------
# The merge-split sampler runs through the production dispatcher at
# exact_max_nodes=0, with one seed-derived RNG stream per component.


# ---------------------------------------------------------------------------
# Reference validation (green today, permanent)
# ---------------------------------------------------------------------------
def test_single_pair_hand_case():
    """One isolated edge, prior p, no factor: marginal is exactly p.

    (With a factor the split state also pays log(1 - r), so the clean
    convention-pinning case has no factors.)
    """
    built = make_disjoint_graph()
    _, pieces = built
    # Keep only the a1/b1 pair, with no factor, by pruning the pieces.
    keep = {Ref("a", "a1"), Ref("b", "b1")}
    pieces = pieces._replace(
        nodes={n for n in pieces.nodes if n in keep},
        edges={e for e in pieces.edges if e.p in keep and e.q in keep},
        factors=[],
    )
    exact = exact_partition_marginals(pieces)
    e = Pair.of(Ref("a", "a1"), Ref("b", "b1"))
    assert exact["co_block"][e] == pytest.approx(0.9, abs=1e-10)
    assert exact["singleton"][Ref("a", "a1")] == pytest.approx(0.1, abs=1e-10)
    assert exact["partitions"][frozenset({frozenset(keep)})] == pytest.approx(0.9, abs=1e-10)


def test_reference_matches_subgraph_brute_force_on_forests():
    """Forests: subgraph<->partition is an energy-preserving bijection."""
    for built in (
        make_forest_graph(),
        make_forest_graph(llm_non_edges={Pair.of(Ref("a", "a2"), Ref("b", "b3")): 0.95},
                          llm_edges={Pair.of(Ref("a", "a2"), Ref("b", "b2")): 0.9}),
        make_forest_graph(must_link={(Ref("a", "a1"), Ref("b", "b1"))}),
        make_forest_graph(cannot_link={(Ref("a", "a2"), Ref("b", "b3"))}),
    ):
        _, pieces = built
        old = brute_force_subgraph_marginals(
            pieces.nodes, pieces.edges, pieces.edge_priors, pieces.factors,
            pieces.evidence_units, pieces.must_link, pieces.coocc,
        )
        new = exact_partition_marginals(pieces)
        for e, p in old.items():
            msg = f"{e}: subgraph={p} partition={new['co_block'][e]}"
            assert abs(p - new["co_block"][e]) < 1e-9, msg


def test_reference_matches_subgraph_brute_force_on_disjoint_edges():
    built_off = make_disjoint_graph()
    built_on = make_disjoint_graph(llm_non_edges={Pair.of(Ref("a", "a2"), Ref("b", "b2")): 0.9})
    for built in (built_off, built_on):
        _, pieces = built
        old = brute_force_subgraph_marginals(
            pieces.nodes, pieces.edges, pieces.edge_priors, pieces.factors,
            pieces.evidence_units, pieces.must_link, pieces.coocc,
        )
        new = exact_partition_marginals(pieces)
        for e, p in old.items():
            assert abs(p - new["co_block"][e]) < 1e-9


def test_shared_surname_matches_hand_derived_energies():
    """The shared-surname toy matches the hand-derived energies.

    merged: 2 logit(0.99) + 3 logit(0.9) [priors] + log(0.05) + logit(0.95)
            [factor, fully satisfied] - 4 logit(0.95) [verdicts] - logit(0.95)
            [co-occurrence]
    split:  2 logit(0.99) + log(0.05) + logit(0.95)  [verdicts lifted]
    """
    _, pieces = make_shared_surname_graph()
    exact = exact_partition_marginals(pieces)
    lo99, lo9, lo95 = logit(0.99), logit(0.9), logit(0.95)
    e_merged = 2 * lo99 + 3 * lo9 + math.log(0.05) + lo95 - 4 * lo95 - lo95
    e_split = 2 * lo99 + math.log(0.05) + lo95

    a1, a2 = Ref("a", "nova"), Ref("a", "elin")
    b1, b2 = Ref("b", "nova"), Ref("b", "elin")
    merged_pi = frozenset({frozenset(pieces.nodes)})
    split_pi = frozenset({frozenset({a1, b1}), frozenset({a2, b2})})

    gap = math.log(exact["partitions"][split_pi] / exact["partitions"][merged_pi])
    assert gap == pytest.approx(e_split - e_merged, abs=1e-9)
    # The correct split dominates the merged state by ~8 log-odds.
    assert exact["partitions"][split_pi] > 0.9
    assert exact["partitions"][merged_pi] < 0.01
    # Verdict-carrying pairs are never co-blocked in the posterior mode.
    for e in (Pair.of(a1, b2), Pair.of(a2, b1), Pair.of(a1, a2)):
        assert exact["co_block"][e] < 0.01, f"{e}: {exact['co_block'][e]}"
    # The true name-identical pairs stay merged.
    assert exact["co_block"][Pair.of(a1, b1)] > 0.95
    assert exact["co_block"][Pair.of(a2, b2)] > 0.95
    # The within-B pair is a non-edge: energy only, no marginal.
    assert Pair.of(b1, b2) not in exact["co_block"]


def test_support_excludes_disconnected_blocks():
    _, pieces = make_shared_surname_graph()
    exact = exact_partition_marginals(pieces)
    cand_adj: dict[Ref, set[Ref]] = defaultdict(set)
    for p, q in pieces.edges | pieces.must_link:
        cand_adj[p].add(q)
        cand_adj[q].add(p)
    for pi in exact["partitions"]:
        for block in pi:
            assert block_connected(block, cand_adj), f"unsupported block {block}"


def test_cannot_link_pair_never_co_blocked_even_transitively():
    """A declared non-edge pair must stay separated in every supported
    partition — including when the two profiles are only co-blocked
    transitively, through a third profile."""
    _, pieces = make_forest_graph(cannot_link={(Ref("b", "b1"), Ref("b", "b2"))})
    exact = exact_partition_marginals(pieces)
    assert Pair.of(Ref("b", "b1"), Ref("b", "b2")) not in exact["co_block"]
    for pi in exact["partitions"]:
        block_of = {}
        for bi, block in enumerate(pi):
            for u in block:
                block_of[u] = bi
        assert block_of[Ref("b", "b1")] != block_of[Ref("b", "b2")]


def test_must_link_pair_forces_co_block():
    _, pieces = make_disjoint_graph(must_link={(Ref("a", "a1"), Ref("b", "b1"))})
    exact = exact_partition_marginals(pieces)
    for pi in exact["partitions"]:
        block_of = {}
        for bi, block in enumerate(pi):
            for u in block:
                block_of[u] = bi
        assert block_of[Ref("a", "a1")] == block_of[Ref("b", "b1")]


# ---------------------------------------------------------------------------
# Falsification power of the harness itself
# ---------------------------------------------------------------------------
class _AllMergedSampler:
    """A deliberately wrong sampler: everything merged."""

    def infer(self, graph):
        return Posterior({frozenset(graph.nodes): 1.0})


def test_harness_falsifies_rigged_sampler():
    built = make_disjoint_graph()
    with pytest.raises(AssertionError):
        assert_marginals_match(
            built, seeds=(1,), sampler_factory=lambda seed: _AllMergedSampler()
        )


# ---------------------------------------------------------------------------
# Sampler equivalence: the merge-split partition sampler
# ---------------------------------------------------------------------------
def test_sampler_matches_on_forest():
    assert_marginals_match(make_forest_graph())


def test_sampler_matches_on_forest_with_verdicts():
    assert_marginals_match(
        make_forest_graph(llm_non_edges={Pair.of(Ref("a", "a2"), Ref("b", "b3")): 0.95},
                          llm_edges={Pair.of(Ref("a", "a2"), Ref("b", "b2")): 0.9}),
    )


def test_sampler_matches_on_disjoint_edges():
    assert_marginals_match(make_disjoint_graph())


def test_sampler_matches_on_disjoint_edges_with_verdicts():
    assert_marginals_match(
        make_disjoint_graph(llm_non_edges={Pair.of(Ref("a", "a2"), Ref("b", "b2")): 0.9}),
    )


def test_sampler_matches_on_shared_surname():
    """The shared-surname toy: the merge-split move set crosses the
    merged/split ridge directly, so the sampler matches the exact posterior
    (a single-edge-flip chain needed ~20k proposals per edge to get there
    by luck)."""
    assert_marginals_match(make_shared_surname_graph())


def test_sampler_matches_on_forest_with_known_constraints():
    """Must-link and cannot-link pairs bind the sampler as hard
    constraints (step-3 gate: never co-blocked on the closure)."""
    assert_marginals_match(
        make_forest_graph(must_link={(Ref("a", "a1"), Ref("b", "b1"))},
                          cannot_link={(Ref("a", "a2"), Ref("b", "b3"))}),
    )


def test_production_exact_engine_matches_reference():
    """The production exact engine agrees with the harness reference: pair
    marginals, singleton probabilities, and the block-marginal distribution
    (the reference partition map collapsed onto blocks)."""
    for built in (
        make_forest_graph(),
        make_forest_graph(must_link={(Ref("a", "a1"), Ref("b", "b1"))},
                          cannot_link={(Ref("a", "a2"), Ref("b", "b3"))}),
        make_disjoint_graph(),
        make_clique_graph(),
        make_shared_surname_graph(),
        make_collision_graph(),
    ):
        graph, pieces = built
        posterior = infer_posterior(
            graph, InferenceConfig(exact_max_nodes=99)
        )
        exact = exact_partition_marginals(pieces)
        for e, p in exact["co_block"].items():
            got = posterior.pair_probability(e)
            assert abs(got - p) < 1e-9, f"{e}: engine={got} ref={p}"
        for u, p in exact["singleton"].items():
            got = posterior.blocks.get(frozenset({u}), 0.0)
            assert abs(got - p) < 1e-9, f"{u}: engine={got} ref={p}"
        ref_blocks: dict[frozenset, float] = defaultdict(float)
        for pi, w in exact["partitions"].items():
            for block in pi:
                ref_blocks[block] += w
        assert set(posterior.blocks) == set(ref_blocks)
        for block, p in ref_blocks.items():
            got = posterior.blocks.get(block)
            assert got is not None and abs(got - p) < 1e-9, f"block {block}: engine={got} ref={p}"
        for e in pieces.must_link:
            assert posterior.pair_probability(e) == pytest.approx(1.0)
        # The point partition: a partition of every node, each of
        # its blocks a row of the marginals, and the reference's
        # max-probability supported partition (ties may pick either argmax).
        point = posterior.point_partition
        assert point is not None
        assert {u for block in point for u in block} == set(pieces.nodes)
        for block in point:
            assert posterior.blocks.get(block, 0.0) > 0.0
        assert exact["partitions"][point] == pytest.approx(
            max(exact["partitions"].values())
        )


def test_exact_point_partition_respects_cannot_link():
    """The threshold-readout failure mode, at the engine: both legs of the a1–a2–a3
    path sit above 0.4 while (a1, a3) is a cannot-link — a 0.4-threshold
    readout would transitively merge a1 with a3 (a zero-probability
    state); the point partition cannot."""
    a1, a2, a3 = Ref("a", "a1"), Ref("a", "a2"), Ref("a", "a3")
    e12 = Pair.of(a1, a2)
    e23 = Pair.of(a2, a3)
    graph = PartitionModel(
        nodes=frozenset({a1, a2, a3}),
        edges=frozenset({e12, e23}),
        pair_logit={e12: 2.0, e23: 2.0},
        factors=(),
        must_link=frozenset(),
        cannot_link=frozenset({Pair.of(a1, a3)}),
    )
    posterior = exact_posterior(graph)
    # Premise: both pair marginals above the 0.4 threshold.
    assert posterior.pair_probability(e12) > 0.4
    assert posterior.pair_probability(e23) > 0.4
    # The point partition keeps the cannot-link pair separated, and is a
    # max-probability supported partition of the reference enumeration.
    point = posterior.point_partition
    assert point is not None
    block_of = {u: block for block in point for u in block}
    assert block_of[a1] != block_of[a3]
    p = 1.0 / (1.0 + math.exp(-2.0))
    pieces = Pieces(
        {a1, a2, a3}, {e12, e23}, {e12: p, e23: p}, [], [], set(),
        {Pair.of(a1, a3)}, {},
    )
    exact = exact_partition_marginals(pieces)
    assert exact["partitions"][point] == pytest.approx(
        max(exact["partitions"].values())
    )


def test_mcmc_point_partition_is_supported_and_coherent():
    """MCMC: the point partition is the lowest-energy visited state,
    tidied by moves that keep it supported: it covers every node, every
    block is connected, and must-link pairs stay co-blocked in it.  (A
    block need not be a row of the marginals: the tidy-up can form one
    the chain never visited as such.)"""
    graph, pieces = make_test_llm_graph(must_link_pairs=(("a1", "b1"),))
    posterior = infer_posterior(
        graph,
        InferenceConfig(mcmc_max_moves_per_profile=800, exact_max_nodes=0),
        seed=11,
    )
    point = posterior.point_partition
    assert point is not None
    assert {u for block in point for u in block} == set(graph.nodes)
    adj: dict[Ref, set[Ref]] = defaultdict(set)
    for e in graph.edges | graph.must_link:
        adj[e.p].add(e.q)
        adj[e.q].add(e.p)
    for block in point:
        assert block_connected(block, adj)
    block_of = {u: block for block in point for u in block}
    for e in pieces.must_link:
        assert block_of[e.p] == block_of[e.q]


# ---------------------------------------------------------------------------
# Redundant wirings and the mixing trap
# ---------------------------------------------------------------------------
def test_sampler_matches_on_redundant_cycle():
    assert_marginals_match(make_test_llm_graph())


def test_sampler_matches_on_redundant_cycle_with_verdict():
    assert_marginals_match(
        make_test_llm_graph(
            llm_non_edges={Pair.of(Ref("a", "a2"), Ref("b", "b3")): 0.95}),
    )


def test_sampler_matches_on_clique():
    assert_marginals_match(make_clique_graph())


def test_sampler_mixes_on_colliding_names():
    """Mixing trap at unit scale: three same-name people on both sides with
    every pair name-identical, so the merged state is a deep local mode the
    legacy edge-flip chain never left (marginals 1.0000) while the exact
    posterior splits into same-name pairs.  The split-merge move set escapes
    it; the tolerance is relaxed (0.08 vs 0.02) because this gate targets
    trap-escape, not precision — pair-to-pair moves go through a merge
    accepted with ~exp(-5.1), so the chain needs ~400k moves to settle."""
    assert_marginals_match(
        make_collision_graph(),
        tol=0.08,
        moves_per_profile=102_400,
    )
