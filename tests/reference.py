"""Shared reference machinery for the setmatch test suite.

Not a test module: the shared model builder and the two brute-force
references used by ``test_inference`` and ``test_inference_equivalence``
— the spanning-subgraph brute force (:func:`brute_force_marginals`) and the
independent enumeration over partitions (:func:`exact_partition_marginals`).
The enumeration reference is deliberately independent of
``setmatch.inference``: own enumeration, own energy, assembled from the raw
evidence ingredients rather than from the model's weights.
"""
from __future__ import annotations

import itertools
import math
from collections import defaultdict
from typing import NamedTuple

from setmatch.model import MatchFactor, PartitionModel
from setmatch.types import Pair, Ref


def logit(p: float) -> float:
    return math.log(p / (1 - p))


def build_pair_logit(
    edges,
    prios,
    coocc,
    llm_edges=None,
    llm_non_edges=None,
    must_link=frozenset(),
) -> dict[Pair, float]:
    """Pair weights for hand-built models: prior + co-occurrence + verdict
    log-odds, summed — the same assembly ``build_partition_model``
    performs.  Must-link pairs stay weightless (constraints, not weights);
    a weighted pair need not be an edge (verdict-only pairs)."""
    pair_logit: dict[Pair, float] = {}
    for e in edges:
        if e in must_link:
            continue
        pair_logit[e] = logit(prios[e])
    for e, count in (coocc or {}).items():
        if e in must_link:
            continue
        pair_logit[e] = pair_logit.get(e, 0.0) - count * logit(0.95)
    for e, r in (llm_non_edges or {}).items():
        pair_logit[e] = pair_logit.get(e, 0.0) - logit(r)
    for e, r in (llm_edges or {}).items():
        pair_logit[e] = pair_logit.get(e, 0.0) + logit(r)
    return pair_logit


def make_graph(llm_non_edges=None, llm_edges=None, coocc_count=1, must_link_pairs=()):
    nodes = {
        Ref("a", "a1"), Ref("a", "a2"), Ref("a", "a3"),
        Ref("b", "b1"), Ref("b", "b2"), Ref("b", "b3"),
    }
    edges = {
        Pair.of(Ref("a", "a1"), Ref("b", "b1")),
        Pair.of(Ref("a", "a2"), Ref("b", "b2")),
        Pair.of(Ref("a", "a2"), Ref("b", "b3")),
        Pair.of(Ref("a", "a3"), Ref("b", "b2")),
        Pair.of(Ref("a", "a1"), Ref("a", "a2")),
        Pair.of(Ref("b", "b1"), Ref("b", "b2")),
    }
    prios = {
        Pair.of(Ref("a", "a1"), Ref("b", "b1")): 0.99,
        Pair.of(Ref("a", "a2"), Ref("b", "b2")): 0.9,
        Pair.of(Ref("a", "a2"), Ref("b", "b3")): 0.4,
        Pair.of(Ref("a", "a3"), Ref("b", "b2")): 0.4,
        Pair.of(Ref("a", "a1"), Ref("a", "a2")): 0.6,
        Pair.of(Ref("b", "b1"), Ref("b", "b2")): 0.55,
    }
    factors = [
        MatchFactor(
            Ref("a", "P1"), Ref("b", "Q1"), {Ref("a", "a1")}, {Ref("b", "b1")}, 0.95, "doi_exact"
        ),
        MatchFactor(Ref("a", "P2"), Ref("b", "Q2"), {Ref("a", "a2"), Ref("a", "a3")},
                          {Ref("b", "b2"), Ref("b", "b3")}, 0.95, "doi_exact"),
    ]
    coocc = {Pair.of(Ref("a", "a2"), Ref("a", "a3")): coocc_count}
    must_link = {Pair.of(Ref("a", x), Ref("b", y)) for x, y in must_link_pairs}
    graph = PartitionModel(
        nodes=frozenset(nodes),
        edges=frozenset(edges),
        pair_logit=build_pair_logit(edges, prios, coocc, llm_edges, llm_non_edges, must_link),
        factors=tuple(factors),
        must_link=frozenset(must_link),
        cannot_link=frozenset(),
    )
    pieces = Pieces(
        nodes, edges, prios, factors,
        evidence_units(llm_non_edges, llm_edges),
        must_link, set(), coocc,
    )
    return graph, pieces


def brute_force_marginals(nodes, edges, edge_priors, factors, evidence_units, must_link, coocc):
    cands = sorted(edges - must_link)

    def closure(state):
        parent = {n: n for n in nodes}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for e in state | must_link:
            ra, rb = find(e[0]), find(e[1])
            if ra != rb:
                parent[rb] = ra
        return {n: find(n) for n in nodes}

    def ll(state):
        comp = closure(state)
        total = 0.0
        for f in factors:
            fa, fb = f.authors_1, f.authors_2
            bset = {comp[b] for b in fb}
            m = sum(1 for a in fa if comp[a] in bset)
            s = m / min(len(fa), len(fb))
            r = f.reliability
            total += math.log(1 - r) + s * math.log(r / (1 - r))
        for e in state:
            p = edge_priors[e]
            total += math.log(p / (1 - p))
        for (u, v), cnt in coocc.items():
            if comp[u] == comp[v]:
                total += cnt * -math.log(0.95 / 0.05)
        for (u, v), w in evidence_units:
            if comp[u] == comp[v]:
                total += w
        return total

    marg = {e: 0.0 for e in cands}
    Z = 0.0
    for r in range(len(cands) + 1):
        for sub in itertools.combinations(cands, r):
            sub = set(sub)
            w = math.exp(ll(sub))
            Z += w
            comp = closure(sub)
            for e in cands:
                if comp[e[0]] == comp[e[1]]:
                    marg[e] += w
    return {e: v / Z for e, v in marg.items()}


def evidence_units(llm_non_edges, llm_edges):
    units = [(e, -logit(r)) for e, r in (llm_non_edges or {}).items()]
    units += [(e, logit(r)) for e, r in (llm_edges or {}).items()]
    return units


# ---------------------------------------------------------------------------
# Independent enumeration reference: posterior over partitions
# ---------------------------------------------------------------------------
class Pieces(NamedTuple):
    """Raw inputs shared by both brute-force references."""

    nodes: set[Ref]
    edges: set[Pair]
    edge_priors: dict[Pair, float]
    factors: list[MatchFactor]
    evidence_units: list[tuple[Pair, float]]
    must_link: set[Pair]
    cannot_link: set[Pair]
    coocc: dict[Pair, int]


def enumerate_partitions(nodes) -> list[frozenset]:
    """All set partitions of ``nodes`` (restricted-growth enumeration)."""
    nodes = list(nodes)
    if not nodes:
        return [frozenset()]
    partitions: list[frozenset] = []

    def rec(i: int, blocks: list[list]) -> None:
        if i == len(nodes):
            partitions.append(frozenset(frozenset(b) for b in blocks))
            return
        x = nodes[i]
        for block in list(blocks):
            block.append(x)
            rec(i + 1, blocks)
            block.pop()
        blocks.append([x])
        rec(i + 1, blocks)
        blocks.pop()

    rec(1, [[nodes[0]]])
    return partitions


def block_connected(block, cand_adj) -> bool:
    """Whether ``block`` induces a connected subgraph of the graph."""
    block = set(block)
    start = next(iter(block))
    seen = {start}
    stack = [start]
    while stack:
        u = stack.pop()
        for v in cand_adj.get(u, ()):
            if v in block and v not in seen:
                seen.add(v)
                stack.append(v)
    return len(seen) == len(block)


def exact_partition_marginals(pieces: Pieces) -> dict[str, dict]:
    """Exact posterior over partitions under the agreed semantics.

    Support: every block connected in the graph; must-link pairs
    co-blocked; cannot-link pairs separated.  Returns co-block marginals for
    edges (must-link pairs excluded — constant on the support and
    reported at 1.0 by the samplers), singleton probabilities per node
    (block with exactly one profile, whatever its source),
    and the full partition -> probability map for mode/gap checks.
    """
    cand_adj: dict[str, set[str]] = defaultdict(set)
    for p, q in pieces.edges | pieces.must_link:
        cand_adj[p].add(q)
        cand_adj[q].add(p)

    node_list = sorted(pieces.nodes)

    supported = []
    for pi in enumerate_partitions(node_list):
        blocks = list(pi)
        block_of = {}
        for bi, block in enumerate(blocks):
            for u in block:
                block_of[u] = bi
        if not all(block_connected(b, cand_adj) for b in blocks):
            continue
        if any(block_of[u] == block_of[v] for u, v in pieces.cannot_link):
            continue
        if any(block_of[u] != block_of[v] for u, v in pieces.must_link):
            continue
        supported.append((blocks, block_of))

    pair_terms: list[tuple[str, str, float]] = []
    for e in sorted(pieces.edges - pieces.must_link):
        pair_terms.append((e[0], e[1], logit(pieces.edge_priors[e])))
    for (u, v), cnt in pieces.coocc.items():
        pair_terms.extend([(u, v, -logit(0.95))] * cnt)
    for (u, v), w in pieces.evidence_units:
        pair_terms.append((u, v, w))

    def energy(block_of: dict[str, int]) -> float:
        total = 0.0
        for f in pieces.factors:
            bset = {block_of[b] for b in f.authors_2}
            m = sum(1 for a in f.authors_1 if block_of[a] in bset)
            s = m / min(len(f.authors_1), len(f.authors_2))
            r = f.reliability
            total += math.log(1 - r) + s * math.log(r / (1 - r))
        for u, v, w in pair_terms:
            if block_of[u] == block_of[v]:
                total += w
        return total

    co_block = {e: 0.0 for e in sorted(pieces.edges - pieces.must_link)}
    singleton = {u: 0.0 for u in node_list}
    weighted = []
    Z = 0.0
    for blocks, block_of in supported:
        w = math.exp(energy(block_of))
        Z += w
        weighted.append((frozenset(blocks), w))
        for e in co_block:
            if block_of[e[0]] == block_of[e[1]]:
                co_block[e] += w
        for u in node_list:
            if len(blocks[block_of[u]]) == 1:
                singleton[u] += w

    return {
        "co_block": {e: v / Z for e, v in co_block.items()},
        "singleton": {u: v / Z for u, v in singleton.items()},
        "partitions": {pi: w / Z for pi, w in weighted},
    }
