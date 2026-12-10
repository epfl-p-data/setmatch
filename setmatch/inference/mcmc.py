"""Split-merge MCMC over partitions (large components).

One :class:`_ComponentSampler` per component, following Jain & Neal (2004);
the dispatcher (:mod:`setmatch.inference`) runs one sampler per component
and pools the :class:`Posterior` block marginals.
"""

from __future__ import annotations

import logging
import math
import random
import time
from collections import defaultdict
from collections.abc import Iterable, Mapping

from setmatch.model import PartitionModel
from setmatch.types import DisjointSet, Ref

from .posterior import Posterior, pair_probabilities_agree
from .terms import FactorCounts, _pair, _prepare_component

_log = logging.getLogger(__name__)


class _ComponentSampler:
    """Split-merge MCMC over the partitions of one connected component.

    Two kinds of move alternate: a Jain–Neal (2004) restricted-Gibbs
    split or merge of whole blocks, and one profile choosing its block
    again (:meth:`_try_reassign`).  State: ``block_of`` (profile -> block id) and
    ``members`` (block id -> profile set); blocks induce connected subgraphs
    of the graph and hold profiles compatible two by two, must-link pairs
    are permanent atoms and cannot-link pairs are never co-blocked.  Launch labels are always fresh
    (``next_label``, ``next_label + 1``) so they cannot collide with real
    block ids.

    During a move the launch state is written straight into ``block_of``
    for the profiles of the affected region, so every energy term reads a
    plain list; ``members`` keeps the chain state throughout, and a
    rejected move writes the region's old labels back.  Between moves the
    two always agree.

    The chain has no fixed length: it stops when its pair probabilities
    stop moving — no earlier than ``min_moves_per_profile``, no later
    than ``max_moves_per_profile`` (see :meth:`run`).

    The sampler lives as long as its component is worked on: the chain
    is run in stretches (:meth:`advance`), read at any point
    (:meth:`posterior`), and told of new evidence as changes of weight
    (:meth:`add_weights`), after which it goes on from the state it is
    in and counts afresh.
    """

    def __init__(
        self,
        model: PartitionModel,
        max_moves_per_profile: int,
        min_moves_per_profile: int,
        launch_scans: int,
        decision_threshold: float,
        convergence_tol: float,
        rng: random.Random,
    ):
        self.model = model
        self.max_moves_per_profile = max_moves_per_profile
        self.min_moves_per_profile = min_moves_per_profile
        self.launch_scans = launch_scans
        self.decision_threshold = decision_threshold
        self.convergence_tol = convergence_tol
        self.rng = rng

        data = _prepare_component(model)
        self.data = data
        self.node_list = data.node_list
        self.node_index = data.node_index
        self.n_nodes = len(data.node_list)
        self.factors = data.factors
        self.pair_terms = data.pair_terms
        self.must_link = data.must_link
        self.cannot_link = data.cannot_link
        self.adj = data.adj
        self._compat: dict[tuple[int, int], bool] = {}

        # The pair terms, indexed for the two ways the sampler reads them:
        # ``weighted[k]`` is every ``(other profile, weight)`` of profile k
        # (a Gibbs step), ``weighted_above[k]`` only those towards a higher
        # index, so a walk over a region meets each of its pairs once.
        # Both keep the order of ``pair_terms``: the order of a sum decides
        # its last bit, and the chain is reproducible to the bit.
        self.weighted: list[list[tuple[int, float]]] = [[] for _ in range(self.n_nodes)]
        self.weighted_above: list[list[tuple[int, float]]] = [
            [] for _ in range(self.n_nodes)
        ]
        # Where each pair's term is, for :meth:`add_weights`.
        self._term_at = {(u, v): at for at, (u, v, _) in enumerate(self.pair_terms)}
        for u, v, w in self.pair_terms:  # u < v
            self.weighted[u].append((v, w))
            self.weighted[v].append((u, w))
            self.weighted_above[u].append((v, w))
        # The pairs the weights speak against: where the tidy-up of the
        # reported partition looks for a block to part.
        self.negative: set[tuple[int, int]] = {
            (u, v) for u, v, w in self.pair_terms if w < 0.0
        }

        # What a single-profile move needs: each profile's unit — itself
        # and everything must-linked to it, which moves as one — its
        # cannot-link partners, and its neighbours in a fixed order (the
        # order of ``adj``'s sets depends on the process, and the order of
        # the options feeds the draw).
        self.neighbours: list[list[int]] = [
            sorted(self.adj[k]) if k in self.adj else [] for k in range(self.n_nodes)
        ]
        units = DisjointSet(range(self.n_nodes))
        for i, j in self.must_link:
            units.union(i, j)
        self.unit: list[tuple[int, ...]] = [()] * self.n_nodes
        for group in units.groups().values():
            for k in group:
                self.unit[k] = tuple(group)
        # Who a profile can be a seed with (see :meth:`advance`): its
        # neighbours, bar those must-linked to it, which no move parts
        # from it.
        self.partners: list[list[int]] = [
            [v for v in self.neighbours[k] if v not in self.unit[k]]
            for k in range(self.n_nodes)
        ]
        self.cannot: list[list[int]] = [[] for _ in range(self.n_nodes)]
        for u, v in sorted(self.cannot_link):
            self.cannot[u].append(v)
            self.cannot[v].append(u)

        # What the last accepted move changed, for the chain's records:
        # the change in energy, and every profile it relabelled with the
        # block it left.
        self._energy_change = 0.0
        self._relabelled: list[tuple[int, int]] = []

        self._init_state()
        self._begin_records(burn_in=True)

    def _set_state(self, blocks: Iterable[Iterable[int]]) -> None:
        """Begin in the state made of ``blocks`` (profile indices), which
        cover the component."""
        self.block_of = [-1] * self.n_nodes
        self.members: dict[int, set[int]] = {}
        for label, block in enumerate(sorted(blocks)):
            self.members[label] = set(block)
            for k in block:
                self.block_of[k] = label
        if -1 in self.block_of:
            raise ValueError("the start state does not cover the component")
        self.next_label = len(self.members)
        self.counts = FactorCounts(self.factors, self.block_of)
        self.node_to_factors = self.counts.factors_of

    def _init_state(self) -> None:
        """Warm start: must-link groups, plus edges the evidence
        speaks positively about — a pair weight above zero (prior,
        co-occurrence and verdicts already summed) — as long as the two
        groups an edge joins are compatible, and unless the whole would
        co-block a cannot-link pair, so the chain starts where the evidence
        points and burn-in travels less.  Weighted non-edges never start
        merged."""
        n_nodes = self.n_nodes
        base = DisjointSet(range(n_nodes))
        for i, j in self.must_link:
            base.union(i, j)
        warm = base.copy()
        # The groups as they grow, by root: an edge only joins two groups
        # whose profiles are all compatible, so the start is a state the
        # chain may be in.
        grown = {root: set(group) for root, group in base.groups().items()}
        for e in sorted(self.model.edges):
            i, j = self.node_index[e.p], self.node_index[e.q]
            if _pair(i, j) in self.must_link:
                continue
            if self.model.pair_logit[e] > 0.0:
                ri, rj = warm.find(i), warm.find(j)
                if ri != rj and self._blocks_compatible(grown[ri], grown[rj]):
                    warm.union(i, j)
                    grown[warm.find(i)] = grown.pop(ri) | grown.pop(rj)

        def blocks_ok(ds: DisjointSet[int]) -> bool:
            return all(ds.find(u) != ds.find(v) for u, v in self.cannot_link)

        chosen = warm if blocks_ok(warm) else base
        self._set_state(chosen.groups().values())

    def _move(self, k: int, label: int) -> None:
        """Put profile k in block ``label``: every write to the state
        once the chain runs, so the factor counts follow it."""
        self.counts.move(k, self.block_of[k], label)
        self.block_of[k] = label

    def _compatible(self, i: int, j: int) -> bool:
        """Whether profiles i and j may share a block
        (:meth:`_ComponentData.compatible`), remembered."""
        key = (i, j) if i < j else (j, i)
        known = self._compat.get(key)
        if known is None:
            known = self._compat[key] = self.data.compatible(i, j)
        return known

    def _blocks_compatible(self, block_a, block_b) -> bool:
        """Whether two blocks may be one: every profile of one compatible
        with every profile of the other.  (Inside a block they already
        are, so a part of a block needs no check.)"""
        if self.data.words is None and not self.data.distinct:
            return True
        return all(self._compatible(u, v) for u in block_a for v in block_b)

    def _connected_subset(self, nodes_subset: set[int]) -> bool:
        start = next(iter(nodes_subset))
        seen = {start}
        stack = [start]
        while stack:
            u = stack.pop()
            for v in self.adj[u]:
                if v in nodes_subset and v not in seen:
                    seen.add(v)
                    stack.append(v)
        return len(seen) == len(nodes_subset)

    def _connected_without(self, rest: set[int], unit: tuple[int, ...]) -> bool:
        """Whether ``rest`` is connected: a block once ``unit`` has left
        it.  The block was connected, so every profile of ``rest`` reaches
        a neighbour of the unit without passing through the unit; ``rest``
        is then connected exactly when those neighbours reach each other,
        and the walk stops once it has met them all."""
        adj = self.adj
        waiting = {v for u in unit for v in adj[u] if v in rest}
        if not waiting:
            return False
        start = waiting.pop()
        seen = {start}
        stack = [start]
        while stack and waiting:
            for v in adj[stack.pop()]:
                if v in rest and v not in seen:
                    seen.add(v)
                    waiting.discard(v)
                    stack.append(v)
        return not waiting

    def _region_energy(self, region: set[int]) -> float:
        """Energy of the terms touching ``region`` under ``block_of``, up
        to a constant that is the same for every labelling of the region.

        The region's profiles must carry labels no profile outside it has
        — true of every state a move scores: launch labels are fresh, and
        a block's own id belongs to its members alone.  A pair leaving the
        region is then never co-blocked and adds nothing, so only the
        pairs inside it are read, each once.
        """
        block_of = self.block_of
        total = 0.0
        if self.factors:
            touched: set[int] = set()
            for u in region:
                touched.update(self.node_to_factors[u])
            for f_idx in touched:
                total += self.counts.energy(f_idx)
        weighted_above = self.weighted_above
        for u in region:
            label = block_of[u]
            for v, w in weighted_above[u]:
                if block_of[v] == label:
                    total -= w
        return total

    def _two_way(self, k: int, l0: int, l1: int) -> tuple[int, int, float]:
        """The choice of profile k between l0 and l1, the rest of the launch
        state fixed: ``(likely, unlikely, gap)`` — the group of lower
        energy, the other one, and the energy between them (>= 0).
        The caller writes the group it picks.

        p(g) ∝ exp(-energy) over the terms touching k (the rest cancels),
        so with ``r = exp(-gap)`` the two probabilities are ``1 / (1 + r)``
        and ``r / (1 + r)``.  In logs both pay ``log(1 + r)`` and the
        unlikely one the gap on top: finite however large the gap, where
        the probability itself would underflow to 0.0.
        """
        block_of = self.block_of
        gap = 0.0  # energy with k in l1, minus energy with k in l0
        if self.node_to_factors[k]:
            here = block_of[k]
            gap += self.counts.worth(k, here, l1) - self.counts.worth(k, here, l0)
        # One walk over k's weighted pairs serves both groups: a pair
        # counts for the group its other end is in.
        for other, w in self.weighted[k]:
            label = block_of[other]
            if label == l0:
                gap += w
            elif label == l1:
                gap -= w
        return (l0, l1, gap) if gap >= 0.0 else (l1, l0, -gap)

    def _gibbs_scan(self, s_list: list[int], l0: int, l1: int) -> float:
        """One sampled restricted Gibbs scan; returns its log transition q."""
        self.rng.shuffle(s_list)
        q_log = 0.0
        for k in s_list:
            likely, unlikely, gap = self._two_way(k, l0, l1)
            r = math.exp(-gap)                      # p(unlikely) / p(likely)
            if self.rng.random() * (1.0 + r) < r:   # with probability r / (1 + r)
                self._move(k, unlikely)
                q_log -= gap
            else:
                self._move(k, likely)
            q_log -= math.log1p(r)
        return q_log

    def _launch(self, region: set[int], i: int, j: int
                ) -> tuple[list[int], list[int], int, int]:
        """Write a launch state for the affected region into ``block_of``:
        fresh labels, seeds i -> l0 / j -> l1, the rest at random, then
        ``launch_scans`` scans.

        Returns ``(order, s_list, l0, l1)``: ``order`` lists the region
        with the seeds first — the fixed order in which the caller reads
        the result back — and ``s_list`` the non-seed profiles, which the
        scans shuffle in place.
        """
        l0 = self.next_label
        l1 = self.next_label + 1
        self._move(i, l0)
        self._move(j, l1)
        s_list = [k for k in region if k != i and k != j]
        order = [i, j, *s_list]
        for k in s_list:
            self._move(k, l0 if self.rng.random() < 0.5 else l1)
        for _ in range(self.launch_scans):
            self._gibbs_scan(s_list, l0, l1)
        return order, s_list, l0, l1

    def _try_split(self, i: int, j: int, b: int) -> bool:
        """Propose splitting block b between i and j; True if accepted."""
        block_of = self.block_of
        region = self.members[b]
        order, s_list, l0, l1 = self._launch(region, i, j)
        q_log = self._gibbs_scan(s_list, l0, l1)

        g0 = {k for k in order if block_of[k] == l0}
        g1 = {k for k in order if block_of[k] == l1}
        # Off the support: a disconnected half, or a must-link pair split
        # (a profile's unit is in its block, so in the region with it).
        supported = (
            self._connected_subset(g0)
            and self._connected_subset(g1)
            and all(block_of[u] == block_of[k] for k in order for u in self.unit[k])
        )
        if not supported:
            for k in region:
                self._move(k, b)
            return False

        e_after = self._region_energy(region)
        for k in region:
            self._move(k, b)
        e_before = self._region_energy(region)
        # α = min{1, exp(-ΔE) / q}: the target is exp(-E) and the reverse
        # move's scan probability is 1.
        log_alpha = -(e_after - e_before) - q_log
        if log_alpha >= 0.0 or self.rng.random() < math.exp(log_alpha):
            for k in g0:
                self._move(k, l0)
            for k in g1:
                self._move(k, l1)
            self.members[l0] = g0
            self.members[l1] = g1
            del self.members[b]
            self.next_label += 2
            self._energy_change = e_after - e_before
            self._relabelled = [(k, b) for k in region]
            return True
        return False

    def _try_merge(self, i: int, j: int, bi: int, bj: int) -> bool:
        """Propose merging blocks bi and bj; True if accepted."""
        mem_i = self.members[bi]
        mem_j = self.members[bj]
        small, big = (mem_i, mem_j) if len(mem_i) <= len(mem_j) else (mem_j, mem_i)
        if not any(v in big for u in small for v in self.adj[u]):
            return False
        if any(v in big for u in small for v in self.cannot[u]):
            return False
        if not self._blocks_compatible(small, big):
            return False

        region = mem_i | mem_j
        _order, s_list, l0, l1 = self._launch(region, i, j)

        # Reverse probability: hypothetical final scan to the original
        # state (visited items take their original assignment).
        q_log = 0.0
        self.rng.shuffle(s_list)
        for k in s_list:
            likely, unlikely, gap = self._two_way(k, l0, l1)
            orig = l0 if k in mem_i else l1
            if orig == unlikely:
                q_log -= gap
            q_log -= math.log1p(math.exp(-gap))
            self._move(k, orig)

        # The region now holds the original partition under the launch
        # labels (mem_i -> l0, mem_j -> l1): the energy before the merge.
        e_before = self._region_energy(region)
        for k in region:
            self._move(k, l0)
        e_after = self._region_energy(region)
        # α = min{1, exp(-ΔE) · q}: the merge proposal is deterministic and
        # q is the reverse scan's probability.
        log_alpha = -(e_after - e_before) + q_log
        if log_alpha >= 0.0 or self.rng.random() < math.exp(log_alpha):
            self.members[l0] = region
            del self.members[bi]
            del self.members[bj]
            self.next_label += 2
            self._energy_change = e_after - e_before
            self._relabelled = [(k, bi) for k in mem_i] + [(k, bj) for k in mem_j]
            return True
        for k in mem_i:
            self._move(k, bi)
        for k in mem_j:
            self._move(k, bj)
        return False

    def _try_reassign(self, k: int, best_only: bool = False) -> bool:
        """Let profile k choose its block again, the rest held fixed;
        True if it moved.

        Its options are the block it is in, every other block it has an
        edge into, and a block of its own.  One is drawn with probability
        ∝ exp(-energy): a Gibbs step, exact and always accepted, because
        the options are the same whichever of them k currently sits in.
        This is the move split-merge lacks — one profile handed from a
        block to another without passing through a state it fits worse.

        The hard constraints shape the options.  k moves with everything
        must-linked to it (its unit).  If what it would leave behind is
        not connected, staying is the only option.  A block holding a
        cannot-link partner is not one, nor is a block holding a profile
        the unit is not compatible with.

        ``best_only`` takes the lowest-energy option instead of drawing
        one: not a move of the chain, but a step of :meth:`_tidy`.
        """
        block_of = self.block_of
        unit = self.unit[k]
        home = block_of[k]
        rest = self.members[home].difference(unit)
        if len(rest) > 1 and not self._connected_without(rest, unit):
            return False

        barred = {block_of[p] for u in unit for p in self.cannot[u]}
        # The options, by label, in a fixed order: home first (staying),
        # then the neighbouring blocks as the edges meet them, then a
        # block of its own — unless k already is one.
        options = [home]
        seen = {home}
        for u in unit:
            for v in self.neighbours[u]:
                label = block_of[v]
                if label not in seen and label not in barred:
                    seen.add(label)
                    if self._blocks_compatible(unit, self.members[label]):
                        options.append(label)
        alone = self.next_label
        if rest:
            options.append(alone)
        if len(options) == 1:
            return False

        # Energy of the terms touching the unit, per option.  Pair terms:
        # one walk gives every block's total at once.  Pairs inside the
        # unit are always co-blocked — constant, left out.
        support: dict[int, float] = defaultdict(float)
        single = len(unit) == 1
        for u in unit:
            for v, w in self.weighted[u]:
                if single or v not in unit:
                    support[block_of[v]] += w
        factor_ids: list[int] = []
        for u in unit:
            for f_idx in self.node_to_factors[u]:
                if f_idx not in factor_ids:
                    factor_ids.append(f_idx)
        energies = []
        if single:
            # One profile moving: the factor counts say what each group is
            # worth to it.
            for label in options:
                energy = -support[label] if label in support else 0.0
                if factor_ids:
                    energy += self.counts.worth(k, home, label)
                energies.append(energy)
        else:
            # A must-linked unit moving: the factors are read in full.
            for label in options:
                energy = -support[label] if label in support else 0.0
                if factor_ids:
                    for u in unit:
                        self._move(u, label)
                    for f_idx in factor_ids:
                        energy += self.counts.energy(f_idx)
                energies.append(energy)

        lowest = min(energies)
        if best_only:
            # Staying wins a tie, so the tidy-up only ever moves to a
            # strictly better state and must come to rest.
            stay = energies[0] <= lowest + _TIE
            chosen = home if stay else options[energies.index(lowest)]
        else:
            weights = [math.exp(lowest - energy) for energy in energies]
            draw = self.rng.random() * sum(weights)
            chosen = options[-1]
            for label, weight in zip(options, weights):
                draw -= weight
                if draw < 0.0:
                    chosen = label
                    break

        for u in unit:
            self._move(u, chosen)
        if chosen == home:
            return False
        if rest:
            self.members[home] = rest
        else:
            del self.members[home]
        if chosen == alone:
            self.members[alone] = set(unit)
            self.next_label += 1
        else:
            self.members[chosen].update(unit)
        self._energy_change = energies[options.index(chosen)] - energies[0]
        self._relabelled = [(u, home) for u in unit]
        return True

    def _tidy(self, state: tuple[int, ...]) -> tuple[int, ...]:
        """The state reached from ``state`` by letting each profile in
        turn move to the block it fits best, until none can improve.

        The best state a chain visits is the best of a random walk, not
        an optimum: in a component of hundreds of profiles it carries
        local leftovers — a profile sitting in a block the pair
        probabilities give it a few percent for, because the chain never
        happened to visit that same state with it set apart.  Each step
        here lowers the energy and keeps the state supported (the options
        are those of the single-profile move), so the result is a
        supported partition at least as good as the visited one, reached
        deterministically.  It works in ``block_of`` and ``members``: a
        caller with a chain to go on puts its state back after
        (:meth:`posterior`).

        One profile at a time cannot undo two groups stuck together by a
        link the weights speak against — each member is held by its own
        group — so every pass also tries to part each block along such
        links (:meth:`_split_along_negative_links`).
        """
        self.block_of = list(state)
        self.counts = FactorCounts(self.factors, self.block_of)
        members: dict[int, set[int]] = defaultdict(set)
        for k, label in enumerate(state):
            members[label].add(k)
        self.members = dict(members)
        for _ in range(_TIDY_MAX_PASSES):
            moved = False
            for k in range(self.n_nodes):
                moved = self._try_reassign(k, best_only=True) or moved
            moved = self._split_along_negative_links() or moved
            if not moved:
                break
        return tuple(self.block_of)

    def _split_along_negative_links(self) -> bool:
        """Part every block that is better off parted along the links
        its weights speak against; True if any was.

        Within a block, drop the edges whose weight is negative (a
        "different" verdict, a matched publication's leftover pair): if
        what remains falls into several groups, those groups are held
        together only by links the model scores against.  Making them
        blocks of their own is kept when it lowers the energy.  The
        groups are connected by the edges that remain, and a must-link
        pair has no weight, so it is never cut: the state stays
        supported.
        """
        parted = False
        for label in sorted(self.members):
            block = self.members[label]
            groups = self._groups_without_negative_links(block)
            if len(groups) < 2:
                continue
            before = self._region_energy(block)
            fresh = []
            for group in groups[1:]:  # the first group keeps the label
                fresh.append((self.next_label, group))
                for k in group:
                    self._move(k, self.next_label)
                self.next_label += 1
            if self._region_energy(block) < before - _TIE:
                self.members[label] = groups[0]
                self.members.update(fresh)
                parted = True
            else:
                for k in block:
                    self._move(k, label)
        return parted

    def _groups_without_negative_links(self, block: set[int]) -> list[set[int]]:
        """The connected groups of ``block`` once its negative-weight
        edges are dropped, ordered by smallest member."""
        groups: list[set[int]] = []
        seen: set[int] = set()
        for start in sorted(block):
            if start in seen:
                continue
            group = {start}
            stack = [start]
            while stack:
                u = stack.pop()
                for v in self.neighbours[u]:
                    if v in block and v not in group and _pair(u, v) not in self.negative:
                        group.add(v)
                        stack.append(v)
            seen |= group
            groups.append(group)
        return groups

    def _edge_probabilities(
        self, window: _Window, length: int
    ) -> dict[tuple[int, int], float]:
        """The pair probability of every edge over one window: the share
        of its moves the two profiles spent in one block."""
        moves: dict[tuple[int, int], int] = defaultdict(int)
        for block, count in window.counts.items():
            if len(block) < 2:
                continue
            for u in block:
                for v in self.adj[u]:
                    if u < v and v in block:
                        moves[(u, v)] += count
        return {pair: count / length for pair, count in moves.items()}

    def run(self) -> Posterior:
        """Run the chain until its pair probabilities stop moving, and
        return what it saw: :meth:`advance` to the end, then
        :meth:`posterior`."""
        self.advance()
        return self.posterior()

    def _begin_records(self, burn_in: bool) -> None:
        """Start counting afresh from the state the chain is in.

        The chain is read in consecutive windows, each twice as long as
        the one before.  It is done when two consecutive windows agree
        (:func:`pair_probabilities_agree`, ``settled``), or at the cap of
        ``max_moves_per_profile``; what it saw is those two windows
        pooled.  The first two windows end at ``min_moves_per_profile``,
        the earliest the chain can stop: a chain that has not moved yet
        is indistinguishable from one that has settled, and only length
        guards against that.

        ``burn_in``: the moves before the first window are discarded — a
        chain still travelling from its start state.  Not after a change
        of weights (:meth:`add_weights`): the chain is then where the
        old weights had it, close to where the new ones want it.
        """
        n = self.n_nodes
        self._cap = self.max_moves_per_profile * n
        self._end = max(min(self.min_moves_per_profile * n, self._cap) // 2, 1)
        self._start = self._end // 2 if burn_in else 0
        self._window = _Window()
        self._earlier: _Window | None = None
        self._earlier_start = self._start
        self._earlier_probabilities: dict[tuple[int, int], float] | None = None
        self.settled = False
        self.done = False
        # Every block of the current state, by label: its profiles and the
        # move it appeared at.
        self._alive = {label: (frozenset(mem), 0) for label, mem in self.members.items()}
        self._energy = self.data.energy(self.block_of)
        # Where the best state of the window differs from the current one:
        # profile -> the label it had there.
        self._since_best: dict[int, int] = {}
        self._moves = 0
        self._accepted = 0
        self._seconds = 0.0

    def advance(self, moves: int | None = None) -> None:
        """Run the chain on: ``moves`` more counted moves, or until it is
        done (``None``, and in any case).  Nothing happens once it is
        done.

        Every move is recorded, at a cost that follows what moved and
        not the size of the component.  An accepted move says which
        profiles it relabelled and by how much it changed the energy
        (rejected moves change nothing).  So a block is credited once,
        when it ends, with the moves it lasted; the energy is kept as a
        running sum; and the best state of a window is kept as the labels
        to put back into the current state (``since_best``).
        """
        if self.done:
            return
        n = self.n_nodes
        cap = self._cap
        start, end = self._start, self._end
        window = self._window
        move = self._moves
        stop_at = cap if moves is None else min(cap, max(move, start) + moves)
        block_of = self.block_of
        members = self.members
        alive = self._alive
        energy = self._energy
        since_best = self._since_best
        accepted_moves = self._accepted
        t0 = time.perf_counter() - self._seconds
        last_report = time.perf_counter()
        while True:
            # The two kinds of move alternate: a split or a merge of
            # whole blocks, then one profile choosing its block again.
            if move % _SPLIT_MERGE_EVERY == 0:
                # The seeds are a profile and one of its neighbours: two
                # profiles that could be one person, so the move is a
                # split of their block or a merge of two blocks that
                # touch.  (Any two profiles of a large component are
                # nearly always in blocks that do not, and the move was
                # then no move at all.)  The pair is drawn the same way
                # whatever the state, so the acceptance is unchanged.
                i = self.rng.randrange(n)
                partners = self.partners[i]
                if partners:
                    j = partners[self.rng.randrange(len(partners))]
                    bi = block_of[i]
                    bj = block_of[j]
                    if bi == bj:
                        accepted = self._try_split(i, j, bi)
                    else:
                        accepted = self._try_merge(i, j, bi, bj)
                else:
                    accepted = False
            else:
                accepted = self._try_reassign(self.rng.randrange(n))
            move += 1
            accepted_moves += accepted
            # A long chain says where it is once a minute (the clock is
            # read every few thousand moves, not at each).
            if move % _PROGRESS_CHECK == 0:
                now = time.perf_counter()
                if now - last_report >= _PROGRESS_SECONDS:
                    last_report = now
                    _log.info(
                        "mcmc component of %d profiles: %d of at most %d moves (%.1f%%), "
                        "%d accepted, %d blocks, %.0fs",
                        n, move, cap, 100.0 * move / cap, accepted_moves,
                        len(members), now - t0,
                    )

            # The state after move m counts for move m, and the window is
            # the moves start + 1 .. end.
            if accepted:
                # The state this move ends was part of the window if it
                # was there at move start + 1 or later.
                if move > start + 1 and energy < window.best_energy - _TIE:
                    window.best_energy = energy
                    since_best.clear()
                energy += self._energy_change
                changed: set[int] = set()
                for k, old in self._relabelled:
                    changed.add(old)
                    changed.add(block_of[k])
                    if window.best_energy < math.inf:
                        since_best.setdefault(k, old)
                for label in changed:
                    if label in alive:
                        block, born = alive.pop(label)
                        window.credit(block, move - max(born, start + 1))
                    if label in members:
                        alive[label] = (frozenset(members[label]), move)
            if move < end:
                if move >= stop_at:
                    break
                continue

            # The end of a window: close its records, then compare it with
            # the one before.
            for block, born in alive.values():
                window.credit(block, end + 1 - max(born, start + 1))
            if energy < window.best_energy - _TIE:
                window.best_energy = energy
                since_best.clear()
            best_state = list(block_of)
            for k, label in since_best.items():
                best_state[k] = label
            window.best_state = tuple(best_state)
            since_best.clear()
            probabilities = self._edge_probabilities(window, end - start)
            self.settled = pair_probabilities_agree(
                probabilities,
                self._earlier_probabilities,
                self.decision_threshold,
                self.convergence_tol,
            )
            _log.info(
                "mcmc component of %d profiles: %d moves (%.0fs)%s",
                n,
                move,
                time.perf_counter() - t0,
                ", settled" if self.settled else "",
            )
            if self.settled or end >= cap:
                self.done = True
                break
            self._earlier, self._earlier_start = window, start
            self._earlier_probabilities = probabilities
            window = _Window()
            start, end = end, min(2 * end, cap)
            if move >= stop_at:
                break

        self._start, self._end = start, end
        self._window = window
        self._moves = move
        self._energy = energy
        self._accepted = accepted_moves
        self._seconds = time.perf_counter() - t0

    def _window_so_far(self) -> _Window:
        """The window in progress as if it ended now, the chain's own
        records left as they are."""
        window, start, move = self._window, self._start, self._moves
        so_far = _Window()
        so_far.counts.update(window.counts)
        for block, born in self._alive.values():
            so_far.credit(block, move + 1 - max(born, start + 1))
        best_state = list(self.block_of)
        if self._energy < window.best_energy - _TIE:
            so_far.best_energy = self._energy
        else:
            so_far.best_energy = window.best_energy
            for k, label in self._since_best.items():
                best_state[k] = label
        so_far.best_state = tuple(best_state)
        return so_far

    def posterior(self) -> Posterior:
        """What the chain saw since it last began counting: the last two
        windows pooled — the one in progress taken as it stands, when the
        chain is not done.  The chain is left as it is, to go on."""
        if self._earlier is None and self._moves <= self._start:
            raise RuntimeError("the chain has counted no move yet: advance it first")
        window, start = (self._window if self.done else self._window_so_far()), self._start
        if self._earlier is not None:
            window = self._earlier.pooled_with(window)
            start = self._earlier_start

        # The share of the pooled moves each visited block existed for is
        # the estimate of P(B); pair marginals derive from the blocks
        # (must-link pairs read 1.0 automatically), and the singleton
        # reading is the size-1 entries (P(u is a singleton) is P({u})).
        node_list = self.node_list
        length = self._moves - start
        block_probabilities: dict[frozenset[Ref], float] = {
            frozenset(node_list[u] for u in block): count / length
            for block, count in window.counts.items()
        }
        # The tidy-up works in the chain's own state: put it back after.
        state = (self.block_of, self.members, self.next_label, self.counts)
        point_partition = frozenset(self.data.blocks(self._tidy(window.best_state)))
        self.block_of, self.members, self.next_label, self.counts = state
        return Posterior(
            block_probabilities,
            point_partition=point_partition,
            unsettled=0 if self.settled else 1,
        )

    def add_weights(self, changes: Mapping[tuple[int, int], float]) -> None:
        """New evidence: add ``changes[(u, v)]`` (``u < v``, profile
        indices) to the weight of each pair, in place, and begin counting
        afresh — what the chain saw so far was drawn under the old
        weights.  The chain itself goes on from the state it is in, which
        the new weights still allow (weights never forbid a state)."""
        for (u, v), change in changes.items():
            index = self._term_at.get((u, v))
            if index is None:
                weight = change
                self._term_at[(u, v)] = len(self.pair_terms)
                self.pair_terms.append((u, v, weight))
                self.weighted[u].append((v, weight))
                self.weighted[v].append((u, weight))
                self.weighted_above[u].append((v, weight))
            else:
                weight = self.pair_terms[index][2] + change
                self.pair_terms[index] = (u, v, weight)
                for terms, other in (
                    (self.weighted[u], v), (self.weighted[v], u), (self.weighted_above[u], v)
                ):
                    at = next(i for i, (k, _) in enumerate(terms) if k == other)
                    terms[at] = (other, weight)
            if weight < 0.0:
                self.negative.add((u, v))
            else:
                self.negative.discard((u, v))
        self._begin_records(burn_in=False)


# One move in this many is a split or a merge; the others let one profile
# choose its block again.
_SPLIT_MERGE_EVERY = 8

# How often a running chain looks at the clock (in moves), and how long it
# stays silent (in seconds).
_PROGRESS_CHECK = 4096
_PROGRESS_SECONDS = 60.0

# Energies closer than this are a tie, to the chain's best state and to the
# tidy-up, which runs at most this many passes over the profiles (every
# move strictly lowers the energy, so it ends on its own; the bound is a
# guard).
_TIE = 1e-9
_TIDY_MAX_PASSES = 100


class _Window:
    """What one stretch of a chain saw: how many moves each block existed
    for, and the lowest-energy state (the sampled MAP — first visited wins
    ties, so it is deterministic given the seed; the energy is a running
    sum, so a tie is two energies within ``_TIE``)."""

    __slots__ = ("counts", "best_energy", "best_state")

    def __init__(self) -> None:
        self.counts: dict[frozenset[int], int] = defaultdict(int)
        self.best_energy = math.inf
        self.best_state: tuple[int, ...] | None = None

    def credit(self, block: frozenset[int], moves: int) -> None:
        """Count a block that existed for ``moves`` moves of this window."""
        if moves > 0:
            self.counts[block] += moves

    def pooled_with(self, later: _Window) -> _Window:
        """This window and the one after it, as one."""
        pooled = _Window()
        for window in (self, later):
            for block, count in window.counts.items():
                pooled.counts[block] += count
            if window.best_energy < pooled.best_energy - _TIE:
                pooled.best_energy = window.best_energy
                pooled.best_state = window.best_state
        return pooled
