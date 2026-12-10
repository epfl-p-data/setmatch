"""Evidence: what the validated input says about who is the same person.

Three kinds, each turned into the form the partition model
(:mod:`setmatch.model.partition`) consumes:

- **Publication matches** → :class:`MatchFactor`: two publications
  matched across sources say their author sets are the same people
  (:func:`match_factors`).  The cross pairs whose names overlap are
  its edges (:func:`plausible_pairs`).
- **Co-occurrence** → :class:`CooccurrenceIndex`: two same-source
  profiles on one publication are probably different people.  Negative
  evidence only — it never creates an edge.
- **Priors** → two log-odds channels per edge (:func:`compute_priors`):
  a structural base (publication-match size, else the default sparsity
  prior) and a name lift.

Name-similar pairs, the other source of edges, come from
:class:`setmatch.model.names.NameIndex`.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Container, Iterable, Iterator, Sequence, Set
from dataclasses import dataclass, replace

import pandas as pd

from setmatch.config import ModelConfig
from setmatch.model.inputs import ResolveInput
from setmatch.model.names import NameIndex
from setmatch.types import Pair, Ref, logit


@dataclass(frozen=True, slots=True)
class MatchFactor:
    """A matched publication pair with its two author sets: the evidence
    that the sets are the same group of people, at ``reliability``.

    The two publications come from two different sources; which is
    ``_1`` and which ``_2`` carries no meaning.  A factor is always
    pairwise: a publication present in k sources gives one factor per
    pair of its copies, k(k-1)/2 in all.  For k >= 3 those overlap — two
    of three agreeing links already imply the third — so such a
    publication is counted somewhat more than its information warrants.
    With two sources there is exactly one factor and no over-count.

    ``method`` is ``"doi_exact"`` for pipeline-found matches and
    ``"user_provided"`` for rows of ``ResolveInput.publication_matches``
    that do not carry their own method string.

    ``plausible`` is the subset of cross pairs that are edges
    (:func:`plausible_pairs`); ``None`` means every cross pair, which is
    what a hand-built factor gets.  The factor's energy does not depend
    on it — it scores the full author sets — only the support does.

    ``size`` is what the factor's score is divided by: the size of the
    smaller author set of the whole match.  It is computed when left
    out, and carried over by :meth:`piece`.
    """

    publication_1: Ref
    publication_2: Ref
    authors_1: set[Ref]
    authors_2: set[Ref]
    reliability: float
    method: str
    plausible: frozenset[Pair] | None = None
    size: int | None = None

    def __post_init__(self) -> None:
        if self.size is None:
            object.__setattr__(self, "size", min(len(self.authors_1), len(self.authors_2)))

    def piece(self, authors_1: set[Ref], authors_2: set[Ref]) -> MatchFactor:
        """The factor restricted to some of its authors: those of one component.

        The score counts, author by author, who is grouped with someone
        of the other side, and two profiles are only ever grouped inside
        a component: so the factor is the sum of its pieces, one per
        component holding authors of both sides, each keeping the whole
        match's ``size``.
        """
        if self.plausible is None:
            plausible = None
        else:
            plausible = frozenset(
                edge for edge in self.plausible
                if (edge.p in authors_1 or edge.p in authors_2)
                and (edge.q in authors_1 or edge.q in authors_2)
            )
        return replace(self, authors_1=authors_1, authors_2=authors_2, plausible=plausible)

    def edges(self) -> Set[Pair]:
        """The cross pairs of the two author sets that are edges."""
        if self.plausible is not None:
            return self.plausible
        return {Pair.of(u, v) for u in self.authors_1 for v in self.authors_2}


# In a match of at most this many authors a side, an author with no name
# keeps every cross pair (see plausible_pairs).
_NAMELESS_MAX_AUTHORS = 10


def plausible_pairs(
    authors_1: set[Ref], authors_2: set[Ref], names: NameIndex
) -> frozenset[Pair]:
    """The cross pairs of a match that could be the same person: its edges.

    A pair is plausible when the two names overlap (share an informative
    token in some spelling).  Making *every* cross pair an edge links
    each author to all the counterparts of their co-authors, which
    chains the whole co-authorship network into one component and gives a
    large-collaboration paper tens of thousands of edges; name overlap
    keeps the handful that can be true.

    An author whose name has no counterpart on the other side — a
    changed name, a transliteration, or a counterpart missing from a
    truncated list — gets no edge from the match, whatever its size: two
    profiles whose names have nothing in common are not taken to be one
    person, unless a must-link or a judge says so.  (Up to 2026-11 such
    an author kept every cross pair in a match of at most 10 authors a
    side; on the data those edges gave 7 wrong merges for 2 right ones,
    both a misspelling.)

    An author with *no name at all* is another matter: nothing says who
    they are not.  In a small match (at most ``_NAMELESS_MAX_AUTHORS``
    authors a side) such an author keeps every cross pair, so that the
    author sets alone can tell who is who; in a large one the list is too
    long for that, and they get no edge.
    """
    by_token: dict[str, list[Ref]] = defaultdict(list)
    for v in authors_2:
        for token in names.tokens(v):
            by_token[token].append(v)
    kept: set[Pair] = set()
    for u in authors_1:
        sharing = {v for token in names.tokens(u) for v in by_token.get(token, ())}
        for v in sharing:
            if names.overlap(u, v) > 0.0:
                kept.add(Pair.of(u, v))
    if max(len(authors_1), len(authors_2)) <= _NAMELESS_MAX_AUTHORS:
        for u in authors_1:
            if not names.tokens(u):
                kept.update(Pair.of(u, v) for v in authors_2)
        for v in authors_2:
            if not names.tokens(v):
                kept.update(Pair.of(u, v) for u in authors_1)
    return frozenset(kept)


def publication_author_sets(authorships: pd.DataFrame) -> dict[Ref, set[Ref]]:
    """Publication ref -> set of profile refs, from the authorships.

    Computed once and shared by :func:`match_factors` and
    :meth:`CooccurrenceIndex.from_author_sets`.
    """
    grouped = authorships.groupby(["source", "publication_id"])["profile_id"].apply(set)
    return {
        Ref(source, pub): {Ref(source, i) for i in profile_ids}
        for (source, pub), profile_ids in grouped.items()
    }


def _matched_publications(
    inputs: ResolveInput, match_reliability: float
) -> Iterator[tuple[Ref, Ref, float, str]]:
    """Yield ``(publication_1, publication_2, reliability, method)``.

    A non-empty ``inputs.publication_matches`` is used *instead of*
    DOI matching: a curated list asserts which publication pairs hold,
    and is not extended by DOI rows (its null reliabilities take
    ``match_reliability``).  Otherwise two publications match when they
    share a DOI and come from different sources — every such pair once,
    ordered by source label.  A DOI repeated within one source is not a
    match (duplicate publications inside a source are not modelled).
    """
    user = inputs.publication_matches
    if not user.empty:
        for pid_1, source_1, pid_2, source_2, rel, method in zip(
            user["publication_id_1"],
            user["source_1"],
            user["publication_id_2"],
            user["source_2"],
            user["reliability"],
            user["method"],
        ):
            yield (
                Ref(source_1, pid_1),
                Ref(source_2, pid_2),
                match_reliability if pd.isna(rel) else float(rel),
                "user_provided" if pd.isna(method) else str(method),
            )
        return
    with_doi = inputs.publications.dropna(subset=["doi"])
    merged = with_doi.merge(with_doi, on="doi", how="inner", suffixes=("_1", "_2"))
    merged = merged[merged["source_1"] < merged["source_2"]]
    for pid_1, source_1, pid_2, source_2 in zip(
        merged["publication_id_1"],
        merged["source_1"],
        merged["publication_id_2"],
        merged["source_2"],
    ):
        yield Ref(source_1, pid_1), Ref(source_2, pid_2), match_reliability, "doi_exact"


def match_factors(
    inputs: ResolveInput,
    pub_authors: dict[Ref, set[Ref]],
    match_reliability: float,
) -> list[MatchFactor]:
    """The publication-match factors, in match order.

    A match naming a publication without authorships carries no evidence
    and is skipped (``prepare_inputs`` has already warned about it).
    """
    factors: list[MatchFactor] = []
    for pub_1, pub_2, reliability, method in _matched_publications(
        inputs, match_reliability
    ):
        authors_1 = pub_authors.get(pub_1)
        authors_2 = pub_authors.get(pub_2)
        if authors_1 and authors_2:
            factors.append(
                MatchFactor(
                    pub_1,
                    pub_2,
                    authors_1,
                    authors_2,
                    reliability,
                    method,
                    plausible=plausible_pairs(authors_1, authors_2, inputs.names),
                )
            )
    return factors


@dataclass(frozen=True, slots=True)
class CooccurrenceIndex:
    """Shared-publication evidence, indexed for per-component weighting.

    Co-occurrence pairs are *not* edges — a shared paper is
    negative evidence that two same-source profiles are different people,
    applied when the pair is co-blocked.  A co-blocked pair always lies
    inside one component, so the weights only need to exist there: the
    index stores the two linear-size directions (publication → authors,
    profile → publications) and the per-component enumeration in
    :meth:`setmatch.model.partition.PartitionModel.components` looks the counts up,
    bounding the n²-per-paper cost by component size.  ``logit_r`` is the
    log-odds of the co-occurrence reliability; a pair sharing ``c``
    publications carries ``-c · logit_r``.
    """

    pub_authors: dict[Ref, set[Ref]]
    profile_pubs: dict[Ref, set[Ref]]
    logit_r: float

    @classmethod
    def from_author_sets(
        cls, pub_authors: dict[Ref, set[Ref]], cooccurrence_reliability: float
    ) -> CooccurrenceIndex:
        """Build the index by inverting the publication -> authors mapping."""
        profile_pubs: dict[Ref, set[Ref]] = defaultdict(set)
        for pub, authors in pub_authors.items():
            for author in authors:
                profile_pubs[author].add(pub)
        return cls(
            pub_authors=pub_authors,
            profile_pubs=dict(profile_pubs),
            logit_r=logit(cooccurrence_reliability),
        )

    def coauthors(self, profile: Ref) -> set[Ref]:
        """Every profile sharing a publication with ``profile``."""
        found: set[Ref] = set()
        for publication in self.profile_pubs.get(profile, ()):
            found |= self.pub_authors[publication]
        found.discard(profile)
        return found


class _SharedContext:
    """Whether two profiles have anything in common besides their names:
    a co-author, or a counterpart through a matched publication.

    Two profiles of one source that share only a name are two entries
    with nothing else to connect them, and on the data that is nearly
    always two people: of the name-only pairs with nothing in common the
    judge was asked about, one in nine was the same person, and by ORCID
    none was.  With a co-author in common it is three in four.
    """

    def __init__(self, factors: Sequence[MatchFactor], cooccurrence: CooccurrenceIndex):
        self._cooccurrence = cooccurrence
        self._counterparts: dict[Ref, set[Ref]] = defaultdict(set)
        for factor in factors:
            for edge in factor.edges():
                self._counterparts[edge.p].add(edge.q)
                self._counterparts[edge.q].add(edge.p)
        self._coauthors: dict[Ref, set[Ref]] = {}

    def _coauthors_of(self, profile: Ref) -> set[Ref]:
        if profile not in self._coauthors:
            self._coauthors[profile] = self._cooccurrence.coauthors(profile)
        return self._coauthors[profile]

    def __call__(self, pair: Pair) -> bool:
        counterparts = self._counterparts
        if (
            pair.p in counterparts
            and pair.q in counterparts
            and not counterparts[pair.p].isdisjoint(counterparts[pair.q])
        ):
            return True
        return not self._coauthors_of(pair.p).isdisjoint(self._coauthors_of(pair.q))


def compute_priors(
    edges: Iterable[Pair],
    factors: Sequence[MatchFactor],
    names: NameIndex,
    must_link: Container[Pair],
    config: ModelConfig,
    cooccurrence: CooccurrenceIndex | None = None,
) -> tuple[dict[Pair, float], dict[Pair, float]]:
    """The two prior channels per edge, as log-odds:
    ``(base_logit, name_lift)``.

    They are kept apart because they are different evidence.  The
    structural base is how many pairs compete inside a publication
    match.  An author with d counterparts among the match's edges
    corresponds to at most one of them, so one of its pairs is the true
    one with probability 1/d; a pair takes the larger d of its two
    endpoints — capped at 1/2, so the base is a penalty for competition
    and never a reward: how far the match is trusted is the factor's job
    (its reliability), and a pair with nothing competing has a neutral
    base.  (When every cross pair of an n-by-m match is an edge this is
    1/max(n, m).)  Multiple matches on one pair combine by multiplying
    odds.  A pair with no match takes the default sparsity prior
    instead.  The name lift is the token model's
    reading of the names (:func:`setmatch.model.names.overlap_to_lift`,
    scaled by ``config.name_reliability``), present only when the names
    share an informative token: zero overlap adds nothing, so the prior
    is continuous there.  With ``cooccurrence`` given, a pair that is an
    edge by its names alone — two profiles of one source, no matched
    publication between them — gets the lift only if the two share a
    co-author or a counterpart (:class:`_SharedContext`): otherwise it
    stays an edge at its base.  An undecided pair's prior is base + lift; a judge
    verdict supersedes the lift and keeps the base (see
    :meth:`setmatch.model.partition.PartitionBasis.with_verdicts`).  Must-link
    pairs stay weightless — a constraint, not a weight: they are
    co-blocked in every supported partition, so their term would be
    constant (and inside an MCMC launch state, which may violate
    constraints freely, it would corrupt the Gibbs proposal).
    """
    match_logit: dict[Pair, float] = defaultdict(float)
    for f in factors:
        factor_edges = f.edges()
        # Counterparts per author among this match's edges.
        degree = Counter(ref for edge in factor_edges for ref in edge)
        for edge in factor_edges:
            competitors = max(degree[edge.p], degree[edge.q])
            match_logit[edge] += logit(min(1.0 / competitors, 0.5))

    default_base = logit(config.default_base_prior)
    shares_context = _SharedContext(factors, cooccurrence) if cooccurrence else None
    base_logit: dict[Pair, float] = {}
    name_lift: dict[Pair, float] = {}
    for edge in edges:
        if edge in must_link:
            continue
        # ``.get`` with a default (not truthiness): a 2-v-2 match sums to
        # exactly 0.0 and must not read as "no match".
        base_logit[edge] = match_logit.get(edge, default_base)
        lift = names.lift(edge.p, edge.q, config.name_reliability)
        if lift is None:
            continue
        # A name alone is not evidence: a pair that is an edge only
        # because the names overlap gets their lift only when the two
        # profiles have something else in common.  The edge stays, at
        # its base, so a judge can still be asked and can still say
        # "same" — the name just does not merge the two on its own.
        if edge in match_logit or shares_context is None or shares_context(edge):
            name_lift[edge] = lift
    return base_logit, name_lift
