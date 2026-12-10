"""Shared types for setmatch: composite references, grouping, log-odds.

A reference is the pair ``(source, id)``: the source — a free-form label
for the database a record comes from — plus the raw id string.  Refs sort
by source first, so a canonical pair orders its endpoints by source label,
then id.  :class:`DisjointSet`
is the one grouping primitive shared by the component decomposition, the
partition closure and the constraint checks.  :func:`logit` /
:func:`inv_logit` are the one probability<->log-odds pair every evidence
weight goes through.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Generic, NamedTuple, TypeVar

Source = str  # a free-form label; any number of sources
T = TypeVar("T")


def clamp01(x: float, eps: float = 1e-12) -> float:
    """Clamp into the open interval (eps, 1 - eps)."""
    return max(eps, min(1 - eps, x))


def logit(p: float) -> float:
    """Log-odds of a probability, clamped away from 0 and 1.

    The floor clamp (``eps = 1e-12``) for every probability entering a
    weight: name priors, structural match priors, reliabilities.  Match
    and verdict reliabilities are clamped tighter (``1e-9``) by their
    callers first.
    """
    p = clamp01(p)
    return math.log(p / (1.0 - p))


def inv_logit(x: float) -> float:
    """The probability of a log-odds (the logistic function)."""
    return 1.0 / (1.0 + math.exp(-x))


class Ref(NamedTuple):
    """A ``(source, id)`` reference to one profile (or publication).

    Identity is the tuple: two sources may use the same id string without
    collision.  ``str(ref)`` is the human-readable form (``a:P1``), used
    for logs and display keys.
    """

    source: Source
    id: str

    def __str__(self) -> str:
        return f"{self.source}:{self.id}"


class Pair(NamedTuple):
    """A canonical (sorted, undirected) pair of refs.

    Build only via :meth:`Pair.of`, which sorts its arguments, so every
    pair has exactly one representation.
    """

    p: Ref
    q: Ref

    @classmethod
    def of(cls, p: Ref, q: Ref) -> Pair:
        """Canonical representation of the undirected pair ``p``–``q``."""
        return cls(*sorted((p, q)))


def short_display_id(profile_id: str) -> str:
    """Readable fallback for a profile without a name: the id's last segment."""
    return profile_id.rsplit("/", 1)[-1]


class DisjointSet(Generic[T]):
    """Union-find over hashable items: group membership under unions.

    ``find`` returns the group's representative (stable for a given union
    sequence — the first root survives), ``union`` merges two groups, and
    containment/iteration cover the seeded items.  Grouping depends only
    on the union set, never on traversal order.
    """

    def __init__(self, items: Iterable[T] = ()) -> None:
        self._parent: dict[T, T] = {x: x for x in items}

    def __contains__(self, item: object) -> bool:
        return item in self._parent

    def copy(self) -> DisjointSet[T]:
        """An independent copy: further unions do not touch the original."""
        clone: DisjointSet[T] = DisjointSet()
        clone._parent = dict(self._parent)
        return clone

    def find(self, x: T) -> T:
        """Representative of ``x``'s group (path-halving compression)."""
        parent = self._parent
        if x not in parent:
            raise KeyError(x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(self, a: T, b: T) -> None:
        """Merge the groups holding ``a`` and ``b`` (no-op when equal)."""
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self._parent[rb] = ra

    def groups(self) -> dict[T, list[T]]:
        """Representative -> members, keyed in first-member insertion order."""
        out: dict[T, list[T]] = {}
        for x in self._parent:
            out.setdefault(self.find(x), []).append(x)
        return out
