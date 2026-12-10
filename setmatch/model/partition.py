"""Partition model construction for setmatch.

The model represents a single "same person" relation over one pool of
profile refs (every source together, see :mod:`setmatch.model.inputs`).  A ref
is the ``(source, id)`` pair.  Every edge carries one additive
log-odds weight — priors and verdicts pre-summed in ``pair_logit``
(co-occurrence is merged per component at decomposition time) — so
inference only ever sees weights plus the support.  Priors combine a
size-dependent structural base for publication-match
pairs (1/max(n, m) per match; the default sparsity prior otherwise) with
an additive name-similarity lift (scaled by ``name_reliability``), both on
the log-odds scale.  The evidence itself is built in
:mod:`setmatch.model.evidence`.

The build is split for the resolve() loop: ``build_partition_basis``
computes everything round-invariant once (matching, co-occurrence, the
name index, priors via :func:`setmatch.model.evidence.compute_priors`,
constraints); ``PartitionBasis.with_verdicts`` overlays the growing
verdict log per round — a "yes" adds an edge and a weight, a "no" a
weight only — and returns the frozen ``PartitionModel``.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from dataclasses import replace as dataclass_replace
from itertools import combinations

from setmatch.config import ModelConfig
from setmatch.model.evidence import (
    CooccurrenceIndex,
    MatchFactor,
    compute_priors,
    match_factors,
    publication_author_sets,
)
from setmatch.model.inputs import ResolveInput, Verdict
from setmatch.model.names import NameKind, overlap_to_lift, spelling_keys, words_compatible
from setmatch.types import DisjointSet, Pair, Ref, clamp01, logit

_log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class PartitionModel:
    """The probabilistic model over one pool of profile refs.

    Nodes are ``(source, id)`` profile refs so that different sources can use
    the same string ids without collision.  ``edges`` is the support — the
    pairs whose connected subgraphs the partition space ranges
    over — while ``pair_logit`` holds the weights: one additive log-odds
    per pair (positive attracts merging).  Priors and verdicts are
    pre-summed here; co-occurrence is merged per component at
    decomposition time (its pairs are not edges, and a
    co-blocked pair always lies inside one component).  Every edge has a
    weight, but not every weighted pair is an edge: a "no" verdict on a
    non-edge scores the pair without making it an edge.
    Must-link pairs are co-blocked and cannot-link pairs never co-blocked;
    both are constraints, not weights.

    ``cooccurrence`` is the shared-publication evidence index; ``None``
    for hand-built models without co-occurrence data.

    ``words`` says who can be one person at all: each profile's name
    words (those of its whole must-link group, which is one person with
    all its names).  Two profiles are **compatible** when an edge links
    them or their words have something in common
    (:func:`setmatch.model.names.words_compatible`), and a block only
    ever holds profiles that are compatible two by two — a chain of
    edges does not bring "Y. Zhang" and "Julien Lambert" together,
    whatever lies between them.  ``None``, as in a hand-built model:
    every pair is compatible.

    ``distinct`` are profiles known to be all different people: no two
    of them are compatible, whatever their names, so a block holds at
    most one.  It is every pair of them made cannot-link, without the
    pairs being written out — and without joining components: two
    profiles that no chain of edges connects never share a block anyway.
    """

    nodes: frozenset[Ref]
    edges: frozenset[Pair]
    pair_logit: dict[Pair, float]
    factors: tuple[MatchFactor, ...]
    must_link: frozenset[Pair]
    cannot_link: frozenset[Pair]
    cooccurrence: CooccurrenceIndex | None = None
    words: Mapping[Ref, frozenset[str]] | None = None
    distinct: frozenset[Ref] = frozenset()

    def compatible(self, p: Ref, q: Ref) -> bool:
        """Whether the two profiles may share a block (see the class)."""
        if p in self.distinct and q in self.distinct:
            return p == q
        if self.words is None or Pair.of(p, q) in self.edges:
            return True
        return words_compatible(self.words[p], self.words[q])

    def components(self) -> list["PartitionModel"]:
        """Decompose the model into connected components.

        Two profiles are in the same component if they are linked by at
        least one edge or a hard constraint (a must-link or
        cannot-link pair) — a constraint couples two profiles even when no
        edge connects them, so the posterior over one component
        cannot be solved without it.  Cannot-link pairs are constraints,
        not edges, and are removed from the component's edge set.
        Each component's co-occurrence weights are merged into its
        ``pair_logit`` here: a cross-component pair is never
        co-blocked, so its term would be a constant.  A match factor is
        shared out among the components its authors fall into
        (:meth:`setmatch.model.evidence.MatchFactor.piece`).
        """
        # Seeded in sorted order, so components come out ordered by their
        # smallest profile.
        groups = DisjointSet(sorted(self.nodes))
        for pairs in (self.edges, self.must_link, self.cannot_link):
            for p, q in pairs:
                groups.union(p, q)

        # One pass per pair-keyed field, bucketed by component — never a
        # full scan per component (most components are single profiles).
        def bucket(pairs: Iterable[Pair]) -> dict[Ref, set[Pair]]:
            out: dict[Ref, set[Pair]] = defaultdict(set)
            for pair in pairs:
                root = groups.find(pair.p)
                if root == groups.find(pair.q):
                    out[root].add(pair)
            return out

        edges = bucket(self.edges - self.cannot_link)
        weighted = bucket(self.pair_logit)
        must_link = bucket(self.must_link)
        cannot_link = bucket(self.cannot_link)
        # A match's authors usually fall into several components (one per
        # author, when every name has its counterpart): each component
        # holding authors of both sides gets its piece of the factor.
        def by_component(authors: set[Ref]) -> dict[Ref, set[Ref]]:
            out: dict[Ref, set[Ref]] = defaultdict(set)
            for author in authors:
                out[groups.find(author)].add(author)
            return out

        factors: dict[Ref, list[MatchFactor]] = defaultdict(list)
        for f in self.factors:
            side_1, side_2 = by_component(f.authors_1), by_component(f.authors_2)
            for root in side_1.keys() & side_2.keys():
                factors[root].append(f.piece(side_1[root], side_2[root]))

        return [
            PartitionModel(
                nodes=frozenset(members),
                edges=frozenset(edges[root]),
                pair_logit={e: self.pair_logit[e] for e in weighted[root]},
                factors=tuple(factors[root]),
                must_link=frozenset(must_link[root]),
                cannot_link=frozenset(cannot_link[root]),
                cooccurrence=self.cooccurrence,
                words=None if self.words is None else {n: self.words[n] for n in members},
                distinct=self.distinct.intersection(members),
            )._with_cooccurrence()
            for root, members in groups.groups().items()
        ]

    def _with_cooccurrence(self) -> "PartitionModel":
        """Merge this component's co-occurrence weights into ``pair_logit``.

        Each publication contributes one unit to every pair of its
        authors inside the component that are compatible: two profiles
        that can never share a block (two ``distinct`` ones among them)
        need no weight against it, which in
        a large component is nearly all of them (the authors of a
        2,700-name paper are 3.6 million pairs, a few thousand of them
        namesakes).  Must-link pairs are co-blocked in every supported
        partition and cannot-link pairs in none — both terms would be
        constant, so both are skipped.

        The returned component no longer carries the index: its weights
        are in, so they cannot be merged a second time, and the component
        stays small to hand to a worker process.
        """
        if self.cooccurrence is None:
            return self
        members = self.nodes
        counts: dict[Pair, int] = defaultdict(int)
        publications = {
            pub for u in members for pub in self.cooccurrence.profile_pubs.get(u, ())
        }
        linked: dict[Ref, set[Ref]] = defaultdict(set)
        for e in self.edges:
            linked[e.p].add(e.q)
            linked[e.q].add(e.p)
        for pub in publications:
            authors = sorted(v for v in self.cooccurrence.pub_authors[pub] if v in members)
            for pair in self._compatible_pairs(authors, linked):
                if not (pair.p in self.distinct and pair.q in self.distinct):
                    counts[pair] += 1
        pair_logit = dict(self.pair_logit)
        for pair, count in counts.items():
            if pair in self.must_link or pair in self.cannot_link:
                continue
            pair_logit[pair] = (
                pair_logit.get(pair, 0.0) - count * self.cooccurrence.logit_r
            )
        return dataclass_replace(self, pair_logit=pair_logit, cooccurrence=None)

    def _compatible_pairs(
        self, profiles: list[Ref], linked: Mapping[Ref, set[Ref]]
    ) -> set[Pair]:
        """The compatible pairs among ``profiles``, without trying them all:
        only two profiles that share a word, or a spelling key of one, can
        have words in common; profiles without words and edges (``linked``:
        each profile's neighbours) are added."""
        if self.words is None:
            return {Pair.of(u, v) for u, v in combinations(profiles, 2)}
        words = self.words
        by_key: dict[str, list[Ref]] = defaultdict(list)
        wordless = []
        for u in profiles:
            if not words[u]:
                wordless.append(u)
            for word in words[u]:
                by_key[word].append(u)
                for key in spelling_keys(word):
                    by_key["~" + key].append(u)
        pairs: set[Pair] = set()
        for key, group in by_key.items():
            for u, v in combinations(group, 2):
                # A shared word settles it; a shared spelling key is only
                # where to look (and two words of one profile can share
                # one, which lists that profile twice).
                if u != v and (
                    not key.startswith("~") or words_compatible(words[u], words[v])
                ):
                    pairs.add(Pair.of(u, v))
        for u in wordless:
            pairs.update(Pair.of(u, v) for v in profiles if v != u)
        present = set(profiles)
        for u in profiles:
            pairs.update(Pair.of(u, v) for v in linked.get(u, ()) if v in present)
        return pairs

@dataclass(frozen=True, slots=True)
class PartitionBasis:
    """The round-invariant part of a partition model.

    Everything a rebuild would redo every round: publication
    matching, the co-occurrence index, name scoring, priors, hard
    constraints.  The prior is held as its two channels, both log-odds
    keyed by edge (must-link pairs carry neither):
    ``base_logit`` is the structural base — what is known before reading
    the names — and ``name_lift`` the token model's reading of the names
    (absent at zero overlap).  They stay apart because a judge verdict
    supersedes the lift and keeps the base.  ``name_evidence`` is what
    each lift rests on — the overlap and the kind of match (shared words,
    how the initials relate) — so that the judge's answers on one kind of name match can re-weigh
    the pairs of that kind it was not asked about
    (:meth:`learned_name_lifts`); ``name_reliability`` and its
    ``name_reliability_strength`` are where that starts from.
    ``default_base_logit`` is
    the base of a pair with no publication match, given to pairs a "yes"
    verdict makes edges.  ``nodes`` is the full authorship profile
    universe; isolated profiles form their own one-node components in
    :meth:`PartitionModel.components`.

    Built once per ``resolve()`` call; ``with_verdicts`` overlays the
    growing verdict log per round and returns the frozen model.
    """

    nodes: frozenset[Ref]
    edges: frozenset[Pair]
    base_logit: dict[Pair, float]
    name_lift: dict[Pair, float]
    default_base_logit: float
    factors: tuple[MatchFactor, ...]
    must_link: frozenset[Pair]
    cannot_link: frozenset[Pair]
    cooccurrence: CooccurrenceIndex
    name_evidence: dict[Pair, tuple[float, NameKind]]
    name_reliability: float
    name_reliability_strength: float
    words: dict[Ref, frozenset[str]]
    distinct: frozenset[Ref] = frozenset()
    distinct_links: frozenset[Pair] = frozenset()

    def learned_name_lifts(self, verdicts: Iterable[Verdict]) -> dict[Pair, float]:
        """The name lifts the judge's answers change, by edge.

        The lift assumes how much a name match is worth
        (``name_reliability``); the judge's answers measure it.  Pairs
        whose names share the same words, with initials that relate the
        same way, are one kind of evidence
        (:class:`~setmatch.model.names.NameKind` — every pair resting on
        "chen" with clashing initials is one kind, every pair resting on
        "chen" with agreeing initials another) — and the answers on
        those asked are averaged with the assumption, counted as
        ``name_reliability_strength`` answers, into the reliability of
        that kind::

            (strength * name_reliability + "same" answers) / (strength + answers)

        which re-weighs every pair of the kind.  Without this a verdict
        says something of its own pair only, and a block of fifty
        same-surname profiles takes a thousand questions to undo.

        One class of kinds shares its answers: the kinds whose initials
        clash.  Each word of a name would otherwise have to be unlearned
        with answers of its own, and there are thousands of words; but a
        shared word with clashing initials is the same weak evidence
        whatever the word.  So a clashing kind starts, not from the
        assumption, but from the assumption averaged with the answers on
        all the other clashing kinds — and a clashing kind nobody asked
        about gets that too.  Kinds whose initials agree, partly agree
        or cannot be compared share nothing: those are the same person
        under two spellings far more often, and stay at the assumption
        until asked about.

        The learned reliability stops at 0.5: a run of "different"
        answers makes sharing a name count for nothing, never against.
        The edges stay, so other evidence — a matched publication, a
        "same" verdict — still brings two such profiles together.  Asked
        pairs are in the result too, harmlessly: their verdict supersedes
        the lift.  No answers on a kind (nor, for a clashing one, on any
        clashing kind): its pairs are absent, and keep the lift of
        ``name_lift``.  An edge with no lift (a name alone,
        see :func:`setmatch.model.evidence.compute_priors`) is never in
        the result, though the answers on it count towards its kind.
        """
        answers: dict[NameKind, list[int]] = defaultdict(lambda: [0, 0])
        for v in verdicts:
            evidence = self.name_evidence.get(v.pair)
            if evidence is not None:
                tally = answers[evidence[1]]
                tally[0] += v.same_person
                tally[1] += 1
        if not answers:
            return {}

        strength, assumed = self.name_reliability_strength, self.name_reliability
        floor = min(assumed, 0.5)

        # Clashing initials are one thing whatever the words shared: what
        # the judge says of "Weinberg, D." ~ "Weinberg, E." speaks for
        # "Baumgartner, L." ~ "Baumgartner, C." too.  So a clashing kind
        # starts from what the answers on the other clashing kinds give —
        # itself the assumption averaged with those answers — where every
        # other kind starts from the assumption alone.
        clash_same = sum(same for kind, (same, _) in answers.items() if kind.initials == "clash")
        clash_asked = sum(asked for kind, (_, asked) in answers.items() if kind.initials == "clash")

        def start(kind: NameKind) -> float:
            if kind.initials != "clash":
                return assumed
            same, asked = answers.get(kind, (0, 0))  # its own answers count once, below
            return (strength * assumed + clash_same - same) / (strength + clash_asked - asked)

        reliability = {
            kind: max((strength * start(kind) + same) / (strength + asked), floor)
            for kind, (same, asked) in answers.items()
        }
        for kind in sorted(reliability, key=str):
            same, asked = answers[kind]
            _log.info(
                "name evidence %s: %d same of %d answers -> reliability %.2f (assumed %.2f)",
                kind, same, asked, reliability[kind], start(kind),
            )
        clash_unasked = max(start(NameKind(frozenset(), "clash")), floor)
        if clash_asked:
            _log.info(
                "name evidence, clashing initials: %d same of %d answers -> reliability %.2f "
                "for the kinds not asked about",
                clash_same, clash_asked, clash_unasked,
            )

        def learned(kind: NameKind) -> float | None:
            if kind in reliability:
                return reliability[kind]
            return clash_unasked if clash_asked and kind.initials == "clash" else None

        # Every name-matching edge informs its kind — the judge reads the
        # names only, so its answer on a pair with nothing else in common
        # is as good a sample as any — but only the edges that carry a
        # lift are re-weighed: a name alone has no weight to adjust.
        lifts = {}
        for edge, (overlap, kind) in self.name_evidence.items():
            if edge in self.name_lift and (known := learned(kind)) is not None:
                lifts[edge] = overlap_to_lift(overlap, known)
        return lifts

    def with_verdicts(
        self,
        verdicts: Iterable[Verdict] = (),
    ) -> PartitionModel:
        """Overlay the verdict log on the static model (cheap).

        A "yes" verdict adds the pair as an edge if missing (so
        the verdict is steerable) and rewards co-blocking its endpoints; a
        "no" verdict only scores the pair — it must not create an
        edge.  A pair's weight is one term per evidence channel: its
        structural base plus one reading of the names — the summed
        verdict log-odds when the pair is decided, the token model's name
        lift otherwise.  The judge saw the names, so its verdict
        supersedes the lift (stacking would double-count them); it did
        not see the structure, so the base stays.  A pair a "yes" makes an
        edge takes the default base; a "no" on a non-edge
        carries the verdict alone (non-edges have no prior).
        Publication factors and co-occurrence apply either way.

        Precondition: no verdict sits on a hard pair.  ``prepare_inputs``
        screens the input log once
        (:func:`setmatch.model.inputs.drop_hard_conflicts`) and the loop
        never asks about hard pairs; a weight on a must-link pair would
        corrupt the sampler's launch-state proposal.
        """
        verdicts = list(verdicts)
        verdict_weights: dict[Pair, float] = defaultdict(float)
        yes_edges: set[Pair] = set()
        for v in verdicts:
            sign = 1.0 if v.same_person else -1.0
            verdict_weights[v.pair] += sign * logit(clamp01(v.reliability, eps=1e-9))
            if v.same_person and v.pair not in self.edges:
                yes_edges.add(v.pair)

        # Undecided pairs: base + name lift — the lift the judge's
        # answers on that kind of name match give, where it has answered
        # any, the assumed one otherwise.  Co-occurrence is not in
        # pair_logit here — components() merges it per component, on top
        # of these weights.
        name_lift = {**self.name_lift, **self.learned_name_lifts(verdicts)}
        pair_logit = {
            edge: base + name_lift.get(edge, 0.0)
            for edge, base in self.base_logit.items()
        }
        # Decided pairs: base + verdicts.  A verdict-added edge was never
        # scored by the static pass (every factor pair is already an
        # edge), so its base is the default.
        for edge, w in verdict_weights.items():
            no_base = self.default_base_logit if edge in yes_edges else 0.0
            pair_logit[edge] = self.base_logit.get(edge, no_base) + w

        edges = frozenset(self.edges | yes_edges)

        return PartitionModel(
            nodes=self.nodes,
            edges=edges,
            pair_logit=pair_logit,
            factors=self.factors,
            must_link=self.must_link,
            cannot_link=self.cannot_link,
            cooccurrence=self.cooccurrence,
            words=self.words,
            distinct=self.distinct,
        )


def build_partition_basis(
    inputs: ResolveInput,
    config: ModelConfig = ModelConfig(),
) -> PartitionBasis:
    """Build the round-invariant basis of the partition model.

    Everything a per-round rebuild would redo: publication matching, the
    authorship groupbys, the co-occurrence index, the name inverted index
    and its scoring, and the two prior channels (computed by
    :func:`setmatch.model.evidence.compute_priors`).  The basis carries no
    verdicts and no co-occurrence (shared publications create no
    edges; their negative evidence is merged per component at
    decomposition time); the verdict overlay
    (:meth:`PartitionBasis.with_verdicts`) assembles the pair weights.
    """
    pub_authors = publication_author_sets(inputs.authorships)
    cooccurrence = CooccurrenceIndex.from_author_sets(
        pub_authors, config.cooccurrence_reliability
    )
    factors = match_factors(inputs, pub_authors, config.match_reliability)

    # The node universe: every authorship profile, whether or not it
    # carries an edge (isolated profiles become their own
    # one-node components in ``PartitionModel.components``).  Match
    # authors, named profiles and constraint endpoints all come from the
    # authorships, so nothing else can add a node.
    nodes = {
        Ref(source, profile_id)
        for source, profile_id in zip(
            inputs.authorships["source"], inputs.authorships["profile_id"]
        )
    }

    # Edges come from two places: every cross pair of a match factor, and
    # within-source name-similar pairs.
    edges: set[Pair] = {edge for factor in factors for edge in factor.edges()}

    # One name index for the whole pipeline, built once in prepare_inputs
    # (see ResolveInput) and shared with candidate selection.  Name
    # similarity creates within-source edges and drives candidate
    # selection whatever ``name_reliability`` is; that setting scales
    # only the prior weights.
    name_index = inputs.names
    edges |= name_index.similar_pairs(config.name_edge_threshold)

    # Hard constraints: must-link pairs are edges even without any other
    # evidence; cannot-link pairs never are.
    must_link = inputs.must_link
    cannot_link = inputs.cannot_link
    edges |= must_link
    edges -= cannot_link
    # Two distinct profiles are never one person: what would have linked
    # them is no edge, and is kept aside for the review list — the data
    # says they resemble each other, the caller says they differ.
    distinct = frozenset(inputs.distinct)
    distinct_links = frozenset(e for e in edges if e.p in distinct and e.q in distinct)
    edges -= distinct_links

    # The two prior channels (structural base, name lift) live with
    # the rest of the evidence in setmatch.model.evidence; see compute_priors for
    # the formulas and the must-link weightlessness.  Verdicts come per
    # round, and co-occurrence is negative likelihood evidence merged
    # into each component's weights by ``PartitionModel.components``.
    base_logit, name_lift = compute_priors(
        edges, factors, name_index, must_link, config, cooccurrence
    )

    return PartitionBasis(
        nodes=frozenset(nodes),
        edges=frozenset(edges),
        base_logit=base_logit,
        name_lift=name_lift,
        default_base_logit=logit(config.default_base_prior),
        factors=tuple(factors),
        must_link=frozenset(must_link),
        cannot_link=frozenset(cannot_link),
        cooccurrence=cooccurrence,
        # Every edge whose names overlap, with a lift or not (a name
        # alone gets none): its verdicts count towards its kind.
        name_evidence={
            edge: evidence
            for edge in base_logit
            if (evidence := name_index.match(edge.p, edge.q))[1] is not None
        },
        name_reliability=config.name_reliability,
        name_reliability_strength=config.name_reliability_strength,
        words=_group_words(nodes, must_link, name_index.tokens),
        distinct=distinct,
        distinct_links=distinct_links,
    )


def _group_words(nodes, must_link, words_of) -> dict[Ref, frozenset[str]]:
    """Each profile's name words — those of its whole must-link group: a
    must-link says the profiles are one person, who then has all their
    names (a person who changed name is compatible with both)."""
    groups = DisjointSet(sorted(nodes))
    for p, q in must_link:
        groups.union(p, q)
    words: dict[Ref, frozenset[str]] = {}
    for members in groups.groups().values():
        union = frozenset().union(*(words_of(m) for m in members))
        for m in members:
            words[m] = union
    return words


def build_partition_model(
    inputs: ResolveInput,
    config: ModelConfig = ModelConfig(),
    verdicts: Iterable[Verdict] = (),
) -> PartitionModel:
    """Build the partition model from validated inputs and a verdict frame.

    One-shot convenience — the basis (:func:`build_partition_basis`)
    overlaid with ``verdicts``.  A decided pair's name lift is superseded
    by the summed verdict log-odds (the structural base, co-occurrence
    and publication factors stay); several verdicts on one pair sum.
    ``resolve()`` keeps the basis and overlays per round instead.
    """
    return build_partition_basis(inputs, config).with_verdicts(verdicts)
