"""Exact enumeration of a component's supported partitions.

For components with at most ``exact_max_nodes`` profiles, every partition
whose blocks induce connected subgraphs is enumerated, weighted by
``exp(-(E - E_min))``, and normalized into a :class:`Posterior`.
"""

from __future__ import annotations

import math
from collections import defaultdict

from setmatch.errors import InferenceError
from setmatch.model import PartitionModel
from setmatch.types import DisjointSet, Ref

from .posterior import Posterior
from .terms import _prepare_component


def _connected_subsets(root: int, allowed: set[int], adj) -> list[frozenset]:
    """Connected subsets of ``allowed`` containing ``root``, each once."""
    out: list[frozenset] = []
    cur = [root]
    in_cur = {root}

    def grow(forbidden: set[int]) -> None:
        out.append(frozenset(cur))
        neigh: set[int] = set()
        for u in cur:
            neigh |= adj[u]
        neigh &= allowed
        neigh -= in_cur
        neigh -= forbidden
        for v in sorted(neigh):
            in_cur.add(v)
            cur.append(v)
            grow(forbidden | {w for w in neigh if w < v})
            cur.pop()
            in_cur.discard(v)

    grow(set())
    return out


def _connected_partitions(items, adj):
    """Partitions of ``items`` into blocks inducing connected subgraphs."""
    items = sorted(items)

    def rec(remaining: list[int]):
        if not remaining:
            yield []
            return
        root = remaining[0]
        allowed = set(remaining)
        for subset in _connected_subsets(root, allowed, adj):
            remainder = sorted(allowed - subset)
            for parts in rec(remainder):
                yield [subset] + parts

    yield from rec(items)


def exact_posterior(model: PartitionModel) -> Posterior:
    """Exact posterior over partitions for a small component.

    Enumerates the supported partitions — every block connected in the
    graph and made of profiles compatible two by two, must-link pairs
    co-blocked, cannot-link pairs separated —
    normalizes their energies, and returns the block-marginal distribution
    P(B) plus the MAP partition (the minimum-energy supported partition);
    pair marginals derive from the blocks (must-link pairs read 1.0
    automatically).  The singleton reading is the size-1 entries.
    """
    data = _prepare_component(model)
    node_index = data.node_index
    n_nodes = len(data.node_list)

    # Must-link groups are atomic blocks of the enumeration.
    must_groups = DisjointSet(range(n_nodes))
    for i, j in data.must_link:
        must_groups.union(i, j)
    group_of = [must_groups.find(i) for i in range(n_nodes)]
    groups: dict[int, list[int]] = defaultdict(list)
    for i, g in enumerate(group_of):
        groups[g].append(i)
    group_items = sorted(groups)

    g_adj: dict[int, set[int]] = defaultdict(set)
    for p, q in model.edges:
        gi, gj = group_of[node_index[p]], group_of[node_index[q]]
        if gi != gj:
            g_adj[gi].add(gj)
            g_adj[gj].add(gi)
    group_cannot_link = {(group_of[u], group_of[v]) for u, v in data.cannot_link}
    # Two groups whose profiles are not compatible never share a block
    # either: an unwritten cannot-link.
    group_cannot_link |= {
        (gi, gj)
        for gi in group_items
        for gj in group_items
        if gi < gj
        and not all(data.compatible(u, v) for u in groups[gi] for v in groups[gj])
    }

    supported: list[tuple[list[int], float]] = []
    for gparts in _connected_partitions(group_items, g_adj):
        g_block = {}
        for bi, gset in enumerate(gparts):
            for g in gset:
                g_block[g] = bi
        if any(g_block[gu] == g_block[gv] for gu, gv in group_cannot_link):
            continue
        block_of = [0] * n_nodes
        for bi, gset in enumerate(gparts):
            for g in gset:
                for u in groups[g]:
                    block_of[u] = bi
        supported.append((block_of, data.energy(block_of)))

    if not supported:
        raise InferenceError("no supported partition for the component")

    # The MAP partition (minimum energy; ties break by enumeration order).
    # Each of its blocks appears in the marginals below.
    best_block_of, min_e = min(supported, key=lambda item: item[1])
    point_partition = frozenset(data.blocks(best_block_of))

    block_weights: dict[frozenset[Ref], float] = defaultdict(float)
    z = 0.0
    for block_of, energy in supported:
        # P ∝ exp(-E): shift by the minimum energy so the exponent ≤ 0.
        weight = math.exp(-(energy - min_e))
        z += weight
        for block in data.blocks(block_of):
            block_weights[block] += weight

    blocks = {block: w / z for block, w in block_weights.items()}
    return Posterior(blocks, point_partition=point_partition)
