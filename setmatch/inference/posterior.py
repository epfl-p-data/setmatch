"""The posterior product: block marginals with pair marginals derived.

Both engines (:mod:`setmatch.inference.exact`, :mod:`setmatch.inference.mcmc`)
return one :class:`Posterior`; pair probabilities are derived from the
blocks, never accumulated separately.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Hashable, Iterable, Mapping

from setmatch.types import Pair, Ref

# Pairs below this probability are exempt from the drift rule: no output
# reads them, and sampling noise is proportionally largest there.  Nearly
# redundant at the default convergence_tol = 0.05 (two values both under
# 0.05 cannot differ by more), it bites only when convergence_tol is set
# tighter.
_DRIFT_FLOOR = 0.05


def pair_probabilities_agree(
    new: Mapping[Hashable, float],
    old: Mapping[Hashable, float] | None,
    decision_threshold: float,
    convergence_tol: float,
) -> bool:
    """Whether two estimates of the pair probabilities agree.

    The one notion of "it has stopped moving", used at both levels: two
    consecutive windows of a chain (when to stop sampling) and two
    consecutive rounds (when to stop asking).

    Two checks with complementary blind spots; both must hold.
    Primary: no pair crosses ``decision_threshold`` between the two
    (union of keys, missing counts as 0, so a new "yes"-created edge
    above the threshold counts as a crossing) — exact for what the output
    depends on, blind to within-side drift.  Secondary: the max absolute
    change over pairs with ``max(p_new, p_old) >= _DRIFT_FLOOR`` is at most
    ``convergence_tol`` — catches the drift the crossing rule cannot see.
    ``old=None`` (nothing to compare with yet) never agrees.
    """
    if old is None:
        return False
    for key in new.keys() | old.keys():
        p_new = new.get(key, 0.0)
        p_old = old.get(key, 0.0)
        if (p_new >= decision_threshold) != (p_old >= decision_threshold):
            return False
        if (
            max(p_new, p_old) >= _DRIFT_FLOOR
            and abs(p_new - p_old) > convergence_tol
        ):
            return False
    return True


@dataclass(frozen=True, slots=True)
class Posterior:
    """The posterior product: block marginals, pair marginals derived.

    ``blocks`` is P(B) per block.  The pair probability of a pair is
    ``P(u~v) = Σ P(B)`` over blocks B containing both endpoints (blocks of
    one partition are disjoint), so block probabilities and pair
    probabilities are two views of one object.  Must-link pairs read 1.0
    automatically — their endpoints are always co-blocked.

    ``point_partition`` is the engines' point estimate: the MAP partition
    per exactly-enumerated component (minimum energy); per MCMC component
    the lowest-energy partition the chain visited, tidied — each profile
    moved to the block it fits best until none can improve.  It is a
    joint summary — not derivable from the block marginals — so the
    engines report it alongside them, and it is supported by
    construction (connected blocks, must-link co-blocked, cannot-link
    separated).  A block of an enumerated component always appears in
    ``blocks``; one of a sampled component need not — the tidy-up can
    form a block the chain never visited as such.  ``None`` when no
    engine produced one (bare construction).

    MCMC posteriors cover the blocks their chains visited; a pair never
    co-blocked in any visited block reads 0.0.

    ``unsettled`` counts the sampled components whose chain reached its
    cap of moves before its pair probabilities stopped moving: their
    probabilities are rougher than the tolerance asks for.
    """

    blocks: Mapping[frozenset[Ref], float]
    point_partition: frozenset[frozenset[Ref]] | None = None
    unsettled: int = 0
    _by_profile: dict[Ref, list[tuple[frozenset[Ref], float]]] = field(
        init=False, repr=False, compare=False, default_factory=dict
    )

    def __post_init__(self) -> None:
        # Profile -> the (block, probability) entries it belongs to, so a
        # pair probability scans only the blocks holding its first endpoint.
        index: dict[Ref, list[tuple[frozenset[Ref], float]]] = defaultdict(list)
        for block, p in self.blocks.items():
            for ref in block:
                index[ref].append((block, p))
        object.__setattr__(self, "_by_profile", dict(index))

    def pair_probability(self, pair: Pair) -> float:
        """P the two profiles are co-blocked (a pair marginal).

        Never above 1: the sum of the blocks' probabilities can exceed it
        by a rounding error (1.0000000000000002), which is not reported.
        """
        return min(1.0, sum(
            p for block, p in self._by_profile.get(pair.p, ()) if pair.q in block
        ))

    def pair_probabilities(
        self, pairs: Iterable[Pair]
    ) -> dict[Pair, float]:
        """Pair marginals for a collection of pairs (a pair never
        co-blocked reads 0.0)."""
        return {pair: self.pair_probability(pair) for pair in pairs}


