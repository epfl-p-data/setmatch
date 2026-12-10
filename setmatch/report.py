"""Output frames for setmatch, each built from the final posterior.

The results — pair probabilities, block probabilities, the resolved
partition, the verdict log — and the review lists a human works
through: still-strong profile pairs with clearly different names,
publication matches supported by no author match, and authors of a
matched publication whom the model could not link to anyone on the other
side.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping

import pandas as pd

from setmatch.inference import Posterior
from setmatch.model import NameIndex, PartitionModel, ResolveInput, Verdict
from setmatch.types import Pair, Ref

# The profile-pair columns shared by the pair frames: the four of the
# pair schema every input uses (profile_id_1, source_1, profile_id_2,
# source_2) plus display names — so a pair-frame row is a valid
# must_link / cannot_link row as it stands.  The same-person relation is
# symmetric, so position carries no meaning.
_PAIR_COLUMNS = [
    "profile_id_1", "source_1", "name_1", "profile_id_2", "source_2", "name_2",
]


def _pair_columns(pair: Pair, display: Callable[[Ref], str]) -> dict[str, str]:
    """The ``_PAIR_COLUMNS`` values of one pair."""
    return {
        "profile_id_1": pair.p.id,
        "source_1": pair.p.source,
        "name_1": display(pair.p),
        "profile_id_2": pair.q.id,
        "source_2": pair.q.source,
        "name_2": display(pair.q),
    }


def build_frames(
    model: PartitionModel,
    posterior: Posterior,
    inputs: ResolveInput,
    verdicts: Iterable[Verdict],
    decision_threshold: float,
    distinct_name_overlap: float,
    distinct_links: Iterable[Pair] = (),
) -> dict[str, pd.DataFrame]:
    """The output frames of a run, by name: the output step.

    Built from the final ``model`` and its ``posterior``, the validated
    ``inputs`` (names, hard pairs) and the verdict log.  The thresholds
    cut the review lists.  ``distinct_links`` are the pairs of distinct
    profiles the data would have linked
    (:class:`setmatch.model.PartitionBasis`).
    """
    probs = posterior.pair_probabilities(model.edges)
    # Display names: most frequent spelling per profile, short-id fallback
    # when a profile has no name.
    display = {ref: inputs.names.display(ref) for ref in model.nodes}
    return {
        "pair_probabilities": pair_probabilities_frame(model, probs, display),
        "block_probabilities": block_probabilities_frame(posterior.blocks, display),
        "partition": partition_frame(posterior.point_partition, display),
        "verdicts": verdicts_frame(verdicts),
        "review_pairs": review_pairs_frame(
            probs,
            inputs.names,
            decision_threshold,
            distinct_name_overlap,
            verdicts,
            hard_pairs=inputs.hard_pairs,
        ),
        "review_publications": review_publications_frame(
            model, probs, decision_threshold
        ),
        "review_unlinked_authors": review_unlinked_authors_frame(model, display),
        "review_distinct": review_distinct_frame(model, distinct_links, inputs.names),
    }


def pair_probabilities_frame(
    model: PartitionModel,
    pair_probabilities: Mapping[Pair, float],
    names: Mapping[Ref, str],
    probability_threshold: float = 1e-9,
) -> pd.DataFrame:
    """The pair-probabilities frame: one row per edge.

    Columns ``profile_id_1``, ``source_1``, ``profile_id_2``, ``source_2`` hold the profile
    ids and their sources, taken directly from the ``(source, id)`` refs;
    ``name_1``/``name_2`` are the display names from ``names`` (profile
    ref -> name).  ``supporting_publications`` formats the publication-match
    refs as display keys (``source:id|source:id``), read off the model's publication
    factors; hard must-link pairs report the ``__must_link__`` marker
    instead of a match.  Pairs at or below ``probability_threshold`` are
    dropped.
    """
    pubs_by_edge: dict[Pair, list[tuple[Ref, Ref]]] = defaultdict(list)
    for factor in model.factors:
        for edge in factor.edges():
            pubs_by_edge[edge].append(
                (factor.publication_1, factor.publication_2)
            )

    rows = []
    for edge, p in pair_probabilities.items():
        if p <= probability_threshold:
            continue
        pubs = [
            f"{pub_1}|{pub_2}"
            for pub_1, pub_2 in pubs_by_edge.get(edge, [])
        ]
        if edge in model.must_link:
            pubs.append("__must_link__")
        rows.append({
            **_pair_columns(edge, names.__getitem__),
            "probability": p,
            "supporting_publications": pubs,
        })

    df = pd.DataFrame(
        rows, columns=[*_PAIR_COLUMNS, "probability", "supporting_publications"]
    )
    return df.sort_values(
        ["probability", "profile_id_1", "profile_id_2"],
        ascending=[False, True, True],
    ).reset_index(drop=True)


def block_probabilities_frame(
    block_marginals: Mapping[frozenset[Ref], float],
    names: Mapping[Ref, str],
    min_probability: float = 1e-9,
) -> pd.DataFrame:
    """The block-probabilities frame: the unified product.

    One row per profile membership in a block with P > ``min_probability``,
    long format like the partition frame (``block_rank``, ``source``,
    ``profile_id``, display ``name``, with the block's ``probability``
    repeated per member);
    ``block_rank`` is the block's position by descending probability, then
    sorted members (0 = most probable) — a rank, not the partition frame's
    ``block_id`` label: the two numbers are unrelated and must not be
    joined.  Exactly-enumerated components report every block of every
    supported partition; MCMC components cannot be exhaustive (Bell
    numbers) and report the blocks their chains visited — an MC estimate of
    P(B) over a partial support.  The size-1 blocks are the per-profile
    singleton reading (a profile absent from them reads 0).
    """
    ordered = sorted(
        (item for item in block_marginals.items() if item[1] > min_probability),
        key=lambda item: (-item[1], sorted(item[0])),
    )
    rows = []
    for block_rank, (block, probability) in enumerate(ordered):
        for ref in sorted(block):
            rows.append({
                "block_rank": block_rank,
                "source": ref.source,
                "profile_id": ref.id,
                "name": names[ref],
                "probability": probability,
            })
    return pd.DataFrame(
        rows, columns=["block_rank", "source", "profile_id", "name", "probability"]
    )


def partition_frame(
    point_partition: frozenset[frozenset[Ref]],
    names: Mapping[Ref, str],
) -> pd.DataFrame:
    """The resolved partition: one row per profile with its block.

    The point estimate is the posterior's own partition
    (``Posterior.point_partition``): the MAP partition per
    exactly-enumerated component, the lowest-energy partition the MCMC
    chain visited, tidied, per sampled component.  Every block is
    supported —
    connected, must-link pairs co-blocked, cannot-link pairs separated —
    so the estimate cannot violate hard constraints (a threshold-and-connect
    readout could: A–B and B–C above threshold merge A–C transitively even
    when (A, C) is a cannot-link).  Its blocks are usually rows of the
    block-probabilities frame too, but not always: in a sampled
    component the visited state is tidied, which can form a block the
    chain never visited as such.  ``block_id`` is the block's position in
    sorted-member order; every profile appears exactly once.
    """
    ordered = sorted(point_partition, key=sorted)
    rows = []
    for block_id, members in enumerate(ordered):
        for ref in sorted(members):
            rows.append({
                "block_id": block_id,
                "source": ref.source,
                "profile_id": ref.id,
                "name": names[ref],
            })
    return pd.DataFrame(rows, columns=["block_id", "source", "profile_id", "name"])


def verdicts_frame(verdicts: Iterable[Verdict]) -> pd.DataFrame:
    """The verdict-log frame: one row per judge verdict, in log order.

    Columns ``profile_id_1``, ``source_1``, ``profile_id_2``,
    ``source_2``, ``verdict`` ("yes"/"no"), ``reliability`` — the schema
    of the ``verdicts`` input, so the frame round-trips through CSV into
    a later run.  Endpoints are in canonical pair order.
    """
    rows = [
        {
            "profile_id_1": v.pair.p.id,
            "source_1": v.pair.p.source,
            "profile_id_2": v.pair.q.id,
            "source_2": v.pair.q.source,
            "verdict": "yes" if v.same_person else "no",
            "reliability": v.reliability,
        }
        for v in verdicts
    ]
    return pd.DataFrame(rows, columns=[
        "profile_id_1",
        "source_1",
        "profile_id_2",
        "source_2",
        "verdict",
        "reliability",
    ])


def review_pairs_frame(
    pair_probabilities: Mapping[Pair, float],
    names: NameIndex,
    decision_threshold: float,
    distinct_name_overlap: float,
    verdicts: Iterable[Verdict] = (),
    hard_pairs: set[Pair] | None = None,
) -> pd.DataFrame:
    """The review-pairs list: pairs still at P >= ``decision_threshold``
    whose names clearly differ (token overlap <=
    ``distinct_name_overlap``).

    Profile pairs a human should check, most probable first.  Excluded,
    because they are settled: hard-constraint pairs (``hard_pairs`` —
    must-link or cannot-link; the user already labelled them, so
    re-listing them would defeat the run → review → label → re-run loop)
    and pairs the judge called the same person.  "Different" pairs that
    persist at high P are genuine model/judge disagreements and stay in
    the frame.  Pairs with an unnamed profile are skipped — there are no
    names to disagree.
    """
    settled = {v.pair for v in verdicts if v.same_person} | (hard_pairs or set())
    rows = []
    # Deterministic order: probability descending, then canonical pair.
    for pair, probability in sorted(
        pair_probabilities.items(), key=lambda kv: (-kv[1], kv[0])
    ):
        if probability < decision_threshold or pair in settled:
            continue
        if not names.variants(pair.p) or not names.variants(pair.q):
            continue
        name_overlap = names.overlap(pair.p, pair.q)
        if name_overlap > distinct_name_overlap:
            continue
        rows.append({
            **_pair_columns(pair, names.display),
            "probability": float(probability),
            "name_overlap": name_overlap,
        })
    return pd.DataFrame(rows, columns=[*_PAIR_COLUMNS, "probability", "name_overlap"])


def review_distinct_frame(
    model: PartitionModel, distinct_links: Iterable[Pair], names: NameIndex
) -> pd.DataFrame:
    """The review-distinct list: pairs of ``distinct`` profiles the data
    would have linked — by their names, or as authors of two matched
    publications.

    The run keeps them apart, as told; this is where the list of distinct
    profiles may be wrong (one person entered twice).  ``name_overlap``
    is how much the two names share, and ``shared_links`` the number of
    profiles linked to both, which the two then compete for: a person
    entered twice shows a full overlap and many of them.  Most alike
    first.
    """
    pairs = sorted(distinct_links)
    involved = {ref for pair in pairs for ref in pair}
    linked: dict[Ref, set[Ref]] = defaultdict(set)
    for p, q in model.edges:
        if p in involved:
            linked[p].add(q)
        if q in involved:
            linked[q].add(p)
    rows = [
        {
            **_pair_columns(pair, names.display),
            "name_overlap": names.overlap(pair.p, pair.q),
            "shared_links": len(linked[pair.p] & linked[pair.q]),
        }
        for pair in pairs
    ]
    rows.sort(key=lambda row: (-row["name_overlap"], -row["shared_links"]))
    return pd.DataFrame(rows, columns=[*_PAIR_COLUMNS, "name_overlap", "shared_links"])


def review_publications_frame(
    model: PartitionModel,
    pair_probabilities: Mapping[Pair, float],
    decision_threshold: float,
) -> pd.DataFrame:
    """The review-publications list: publications paired by a match but
    supported by no author match.

    A factor (matched publication pair) lands here when no author of one
    publication is strongly matched (P >= ``decision_threshold``) to any
    author of the other — a publication pair a human should check.
    (Duplicate blocks with several strong pairings are normal under the
    joint model and are not contradictions.)  The columns are the pair
    schema for publications — ``publication_id_1``, ``source_1``,
    ``publication_id_2``, ``source_2`` — plus ``method``, so the rows
    are valid ``publication_matches`` rows.
    """
    rows = []
    for factor in model.factors:
        supported = any(
            pair_probabilities.get(edge, 0.0) >= decision_threshold
            for edge in factor.edges()
        )
        if not supported:
            rows.append(
                {
                    "publication_id_1": factor.publication_1.id,
                    "source_1": factor.publication_1.source,
                    "publication_id_2": factor.publication_2.id,
                    "source_2": factor.publication_2.source,
                    "method": factor.method,
                }
            )
    return pd.DataFrame(rows, columns=[
        "publication_id_1",
        "source_1",
        "publication_id_2",
        "source_2",
        "method",
    ])


def review_unlinked_authors_frame(
    model: PartitionModel, names: Mapping[Ref, str]
) -> pd.DataFrame:
    """The review-unlinked-authors list: authors of a matched publication
    who got no edge to any author of its counterpart.

    This is the model's known blind spot, reported instead of hidden.  A
    match only makes edges of the cross pairs whose names overlap
    (:func:`setmatch.model.evidence.plausible_pairs`), so an author with
    no name counterpart gets none, whatever the size of the match:
    if that author does have a counterpart on the other side — under a
    changed or transliterated name — no evidence can bring the two
    together, and only a ``must_link`` can.  Most rows are harmless (the
    counterpart is simply absent, as on the long side of a truncated
    author list); the list is where to look when it is not.

    One row per author and match: the author (``profile_id``, ``source``,
    ``name``) and their publication (``publication_id``, same source),
    the publication it was matched to (``matched_publication_id``,
    ``matched_source``) and how many authors that one lists
    (``matched_authors``).

    Not covered: an author who does have a name counterpart, but the
    wrong one, is linked only to that one and is not listed here.
    """
    rows = []
    for factor in model.factors:
        linked = {ref for edge in factor.edges() for ref in edge}
        sides = (
            (factor.publication_1, factor.authors_1, factor.publication_2, factor.authors_2),
            (factor.publication_2, factor.authors_2, factor.publication_1, factor.authors_1),
        )
        for publication, authors, matched, matched_authors in sides:
            for ref in sorted(authors - linked):
                rows.append({
                    "profile_id": ref.id,
                    "source": ref.source,
                    "name": names[ref],
                    "publication_id": publication.id,
                    "matched_publication_id": matched.id,
                    "matched_source": matched.source,
                    "matched_authors": len(matched_authors),
                })
    return pd.DataFrame(rows, columns=[
        "profile_id",
        "source",
        "name",
        "publication_id",
        "matched_publication_id",
        "matched_source",
        "matched_authors",
    ])
