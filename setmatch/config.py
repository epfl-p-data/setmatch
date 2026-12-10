"""The settings of a resolve() run, grouped by the part that reads them.

Internal: users pass these as flat keyword arguments to
:func:`setmatch.api.resolve`, which builds the four objects and hands
each part the one it needs.  The classes are the single home of the
defaults (``resolve``'s signature refers to them) and of the validation.

- :class:`ModelConfig` (:mod:`setmatch.model`) — *what distribution are
  we computing?*  Changing it changes the answer.
- :class:`InferenceConfig` (:mod:`setmatch.inference`) — *how precisely
  do we compute it?*  Changing it changes precision and cost, never the
  target.
- :class:`VerdictConfig` (:mod:`setmatch.verdicts`) — *which pairs do we
  ask the judge about?*  Changing it changes which evidence is gathered.
- :class:`ConvergenceConfig` (the rounds in :func:`setmatch.api.resolve`) — *when
  do we stop?*

This module imports nothing from the package, so every layer can use it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any, TypeVar

_C = TypeVar("_C", bound="_Config")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


class _Config:
    """Shared constructor of the config classes."""

    @classmethod
    def from_settings(cls: type[_C], settings: Mapping[str, Any]) -> _C:
        """Build the config from a mapping of setting name -> value,
        taking exactly this class's fields.

        ``resolve`` passes its own keyword arguments (``locals()``); the
        names line up by construction, since each keyword's default is
        written as ``<Config>.<field>``.
        """
        return cls(**{f.name: settings[f.name] for f in fields(cls)})


@dataclass(frozen=True)
class ModelConfig(_Config):
    """Priors, support and evidence reliabilities of the partition model.

    name_reliability:
        Reliability of the name evidence: the probability that two
        profiles with identical names are the same person, before any
        other evidence.  Partial token overlap moves it toward 0.5, and
        its log-odds are added to the structural base as the name lift.
        At 0.5 names carry no weight (pair priors come from match
        structure and the default sparsity prior only) — name similarity
        still creates within-source edges and drives candidate selection.
        It is where every kind of name match starts, not where it has to
        stay: see ``name_reliability_strength``.
    name_reliability_strength:
        How many judge answers the assumed ``name_reliability`` is worth.
        Pairs sharing the same words, with initials that relate the same
        way, are one kind of name evidence (every pair resting on "chen"
        with clashing initials), and the judge's answers on
        some of them are averaged with the assumption to give the
        reliability used for the rest: ``(strength * name_reliability +
        "same" answers) / (strength + answers)``.  It never goes below
        0.5 — a run of "different" answers makes a shared name count for
        nothing, never against.  Lower learns from fewer answers and is
        more exposed to a wrong one; very large keeps the assumption
        whatever the judge says.
    default_base_prior:
        Default prior for an edge with no publication match.
    name_edge_threshold:
        Minimum token-overlap score to create an edge between two
        same-source profiles from name similarity alone.
    match_reliability:
        Reliability of the publication-match evidence — the trust that
        the two publications of a match are the same work (DOI matches
        get this value; user rows fill their nulls with it).
    cooccurrence_reliability:
        Reliability of the negative co-occurrence evidence: two profiles
        of the same source that co-occur on a publication are treated as
        different people with this probability, one unit per shared
        paper.  Likelihood evidence that corrects name priors, not a
        prior.
    verdict_reliability:
        Weight the judge's verdicts enter the likelihood with.  A decided
        pair's summed verdict log-odds supersede its name lift — the
        judge saw the names, so stacking the two would double-count
        them — while its structural base, the publication factors and
        co-occurrence still apply.
    large_publication_authors:
        From this many authors on, a publication is a large one, and
        only some of its authors take part: those who also appear in a
        smaller publication, and those the caller names (in ``distinct``,
        ``must_link``, ``cannot_link`` or ``verdicts``).  The others —
        the members of a collaboration who sign nothing else — are left
        out of the run and of its results.  A paper with thousands of
        authors links each of them to every namesake on it, and a few
        hundred such papers tie tens of thousands of profiles into one
        component that takes hours to sample; who is left out is nobody
        the smaller publications know.  ``None`` keeps every author.
    """

    name_reliability: float = 0.99
    name_reliability_strength: float = 5.0
    default_base_prior: float = 0.3
    name_edge_threshold: float = 0.5
    match_reliability: float = 0.95
    cooccurrence_reliability: float = 0.95
    verdict_reliability: float = 0.95
    large_publication_authors: int | None = 300

    def __post_init__(self) -> None:
        limit = self.large_publication_authors
        _require(
            limit is None or limit >= 2,
            f"large_publication_authors must be None or >= 2; got {limit}",
        )
        # One reliability per evidence channel, all on the same scale: the
        # probability the evidence is right.  0.5 carries no weight.
        for name in (
            "name_reliability",
            "match_reliability",
            "cooccurrence_reliability",
            "verdict_reliability",
        ):
            value = getattr(self, name)
            _require(
                0.0 < value < 1.0,
                f"{name} must be strictly inside (0, 1); got {value}",
            )
        _require(
            self.name_reliability_strength >= 0.0,
            "name_reliability_strength must be >= 0; "
            f"got {self.name_reliability_strength}",
        )
        for name in ("default_base_prior", "name_edge_threshold"):
            value = getattr(self, name)
            _require(0.0 <= value <= 1.0, f"{name} must be in [0, 1]; got {value}")


@dataclass(frozen=True)
class InferenceConfig(_Config):
    """Budgets of the inference engines.

    mcmc_max_moves_per_profile:
        Cap on the length of a component's chain, in moves per profile of
        the component.  A chain stops as soon as its pair probabilities
        stop moving (the ``ConvergenceConfig`` test, applied to two
        consecutive stretches of the chain), so this is what a component
        costs at most, not what it costs: one with strong evidence stops
        long before.  A chain that reaches the cap is counted as
        unsettled.
    mcmc_min_moves_per_profile:
        The earliest a chain may stop, in moves per profile: its first
        comparison is made there.  It guards against the one thing the
        stopping test cannot see — a chain that has not moved yet looks
        like one that has settled — so raise it where profiles collide
        on a name and a first move is rare.  Above the cap, the cap
        applies; equal to it, every chain runs its full length.
    mcmc_moves_per_profile_between_asks:
        With a judge, how long the chains run between two batches of
        questions, in moves per profile: long enough to show what to ask
        next.  Each chain lives through the whole run — an answer
        changes its weights in place and it goes on from where it is —
        so this is not a budget: a component runs until it is done
        (the two settings above), counting from the last time its
        weights changed.
    mcmc_launch_scans:
        Restricted-Gibbs scans building the Jain–Neal launch state (more
        scans: better split proposals, slower moves).
    exact_max_nodes:
        Components with at most this many profiles are enumerated
        exactly; larger ones are sampled.  0 samples every component of
        two or more profiles (one-profile components are always exact).
    """

    mcmc_max_moves_per_profile: int = 800
    mcmc_min_moves_per_profile: int = 200
    mcmc_moves_per_profile_between_asks: int = 50
    mcmc_launch_scans: int = 1
    exact_max_nodes: int = 10

    def __post_init__(self) -> None:
        for name in (
            "mcmc_max_moves_per_profile",
            "mcmc_min_moves_per_profile",
            "mcmc_moves_per_profile_between_asks",
            "mcmc_launch_scans",
        ):
            value = getattr(self, name)
            _require(value >= 1, f"{name} must be >= 1; got {value}")
        _require(
            self.exact_max_nodes >= 0,
            f"exact_max_nodes must be >= 0; got {self.exact_max_nodes}",
        )


@dataclass(frozen=True)
class VerdictConfig(_Config):
    """Candidate selection: which pairs the judge is asked about.

    judge_batch_size:
        Candidates asked per round.
    confident_p:
        Pairs at/above this posterior are confident; with clearly
        different names they are asked first.
    uncertain_p:
        Pairs above this posterior (and below ``confident_p``) are asked
        second, nearest the decision boundary first.  Must be <=
        ``confident_p``.
    distinct_name_overlap:
        "Clearly different names" = token overlap at or below this.
        Also read by the review-pairs list.
    """

    judge_batch_size: int = 200
    confident_p: float = 0.9
    uncertain_p: float = 0.15
    distinct_name_overlap: float = 0.5

    def __post_init__(self) -> None:
        _require(
            self.judge_batch_size >= 1,
            f"judge_batch_size must be >= 1; got {self.judge_batch_size}",
        )
        _require(
            0.0 <= self.uncertain_p <= self.confident_p <= 1.0,
            f"uncertain_p ({self.uncertain_p}) must be <= confident_p "
            f"({self.confident_p}), both inside [0, 1]",
        )
        _require(
            0.0 <= self.distinct_name_overlap <= 1.0,
            f"distinct_name_overlap must be in [0, 1]; got {self.distinct_name_overlap}",
        )


@dataclass(frozen=True)
class ConvergenceConfig(_Config):
    """When to stop — the rounds, and each chain within a round.

    The rounds stop when no candidate is left to ask, or at
    ``max_rounds`` — not when the posterior stops
    moving: a batch of unsurprising answers says nothing about the pairs
    not yet asked.  A chain stops when two consecutive stretches of it
    agree: no pair crosses ``decision_threshold`` between them and none
    with real mass moved by more than ``convergence_tol``.

    max_rounds:
        Maximum number of rounds (infer, select candidates, ask the
        judge); 1 is a plain run.  Must be >= 1.  The last round only
        infers, so the judge is asked at most ``(max_rounds - 1) *
        judge_batch_size`` questions.
    decision_threshold:
        The primary stopping rule: no pair crosses this probability
        between the two estimates.  Also the threshold of the review
        lists.  (The partition point estimate is the posterior's own
        partition, not a threshold readout.)
    convergence_tol:
        Secondary stopping tolerance: the largest absolute change between
        the two estimates over pairs with real mass must stay at or below
        this.  It is also the precision a settled chain's probabilities
        are good to, roughly.
    """

    max_rounds: int = 6
    decision_threshold: float = 0.5
    convergence_tol: float = 0.05

    def __post_init__(self) -> None:
        _require(
            self.max_rounds >= 1,
            f"max_rounds must be >= 1; got {self.max_rounds}",
        )
        _require(
            0.0 <= self.decision_threshold <= 1.0,
            f"decision_threshold must be in [0, 1]; got {self.decision_threshold}",
        )
        _require(
            self.convergence_tol >= 0.0,
            f"convergence_tol must be >= 0; got {self.convergence_tol}",
        )
