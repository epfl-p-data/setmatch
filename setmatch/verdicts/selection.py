"""Candidate selection: which pairs the judge is asked about.

Scores the pair posteriors into candidates (:func:`_scored_pairs`) and
picks the round's batch as a mix of the reasons to ask
(:func:`select_candidates`).
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from heapq import heapify, heappop, heappush
from itertools import zip_longest

from setmatch.config import VerdictConfig
from setmatch.model.names import NameIndex
from setmatch.types import Pair, Ref
from setmatch.verdicts.judge import Candidate


def _scored_pairs(
    pair_probabilities: Mapping[Pair, float], names: NameIndex
) -> Iterator[Candidate]:
    """Yield a Candidate for each pair with name data on both sides.

    Iteration is deterministic — probability descending, then canonical
    pair order — so selection tie-breaks do not follow the frozenset's
    hash-seed-dependent order.
    """
    ordered = sorted(
        pair_probabilities.items(), key=lambda kv: (-kv[1], kv[0])
    )
    for pair, probability in ordered:
        p1, p2 = pair.p, pair.q
        v1, v2 = names.variants(p1), names.variants(p2)
        if not v1 or not v2:
            continue
        overlap, kind = names.match(p1, p2)
        yield Candidate(
            profile_1=p1,
            profile_2=p2,
            probability=float(probability),
            name_variants_1=list(v1),
            name_variants_2=list(v2),
            name_overlap=overlap,
            initials=kind.initials if kind is not None else "none",
        )


# A block of the partition is "big" — a claim worth questioning for its
# size alone — from this many profiles on.  A block of two is just a
# pair, which the other two reasons already cover.
_BIG_BLOCK = 3


def _inside_big_blocks(
    candidates: Iterable[Candidate],
    partition: Iterable[frozenset[Ref]],
    asked: Iterable[Pair] = (),
) -> list[Candidate]:
    """The candidates lying inside a big block of ``partition``, in the
    order the blocks should be questioned.

    The next question always goes to the block that has had the fewest
    per member so far — the pairs of ``asked`` inside it, plus those
    already placed in this ordering — and to the larger block on a tie.
    So every block gets a first question before any gets a second, and a
    block's share grows with its size: a block of a hundred gets twenty
    for each one a block of five gets.  (Starting from the largest
    blocks every round left the middle-sized ones unasked for a whole
    run.)  Within a block the most doubtful pair goes first: clashing
    initials, then the names that resemble each other least, then the
    pair the posterior is least sure of.
    """
    blocks = sorted(
        (block for block in partition if len(block) >= _BIG_BLOCK),
        key=lambda block: (-len(block), min(block)),
    )
    block_of = {ref: i for i, block in enumerate(blocks) for ref in block}

    def inside(p: Ref, q: Ref) -> int | None:
        i = block_of.get(p)
        return i if i is not None and i == block_of.get(q) else None

    waiting: list[list[Candidate]] = [[] for _ in blocks]
    for candidate in candidates:
        i = inside(candidate.profile_1, candidate.profile_2)
        if i is not None:
            waiting[i].append(candidate)
    for members in waiting:
        # Reversed, so the most doubtful pair is popped first.
        members.sort(
            key=lambda c: (c.initials != "clash", c.name_overlap, c.probability, c.pair),
            reverse=True,
        )
    had = [0] * len(blocks)
    for pair in asked:
        i = inside(pair.p, pair.q)
        if i is not None:
            had[i] += 1

    # (questions per member, larger block first, block): the smallest is next.
    queue = [
        (had[i] / len(block), -len(block), i) for i, block in enumerate(blocks) if waiting[i]
    ]
    heapify(queue)
    ordered: list[Candidate] = []
    while queue:
        _, size, i = heappop(queue)
        ordered.append(waiting[i].pop())
        had[i] += 1
        if waiting[i]:
            heappush(queue, (had[i] / len(blocks[i]), size, i))
    return ordered


def select_candidates(
    pair_probabilities: Mapping[Pair, float],
    names: NameIndex,
    config: VerdictConfig = VerdictConfig(),
    exclude: set[Pair] | None = None,
    partition: Iterable[frozenset[Ref]] | None = None,
) -> list[Candidate]:
    """Select the candidates of one round: a mix of the reasons to ask.

    Each reason to doubt the posterior has its own queue, and the batch
    takes from them in turn, so that no reason starves the others (one
    list ranked by one score left the pairs the model is most sure of —
    and, inside same-surname blocks, most wrong about — for last):

    - **confident, names clearly differ**: P >= ``config.confident_p``
      with name overlap <= ``config.distinct_name_overlap`` or clashing
      initials — the overlap ignores initials, so "Hugo Moreau" and
      "Gaspard Moreau" overlap fully and only the clash tells them
      apart.  Most different names first (correct partial-name matches
      share more name mass and rank behind them);
    - **inside a big block** of ``partition`` (the posterior's point
      partition): a block of many profiles claims they are all one
      person, on evidence that is often a shared surname and nothing
      else.  The next question goes to the block that has had the
      fewest per member (:func:`_inside_big_blocks`);
    - **undecided**: everything else at or above ``config.uncertain_p``,
      nearest the decision boundary first.

    Pairs with no name data on either side are skipped (the judge cannot
    see them).  Settled pairs (``exclude``: hard constraints, already
    decided pairs, pairs the judge had no answer for) are never
    re-selected — a hard constraint is settled by definition, and
    re-asking either kind is wasted.  At most ``config.judge_batch_size``
    candidates are returned, each pair once; an exhausted queue gives its
    turns to the others.
    """
    exclude = exclude or set()
    confident: list[Candidate] = []
    undecided: list[Candidate] = []
    askable: list[Candidate] = []
    for candidate in _scored_pairs(pair_probabilities, names):
        if candidate.pair in exclude:
            continue
        askable.append(candidate)
        if candidate.probability >= config.confident_p and (
            candidate.name_overlap <= config.distinct_name_overlap
            or candidate.initials == "clash"
        ):
            confident.append(candidate)
        elif candidate.probability >= config.uncertain_p:
            undecided.append(candidate)

    confident.sort(key=lambda c: (c.name_overlap, -c.probability))
    undecided.sort(key=lambda c: abs(c.probability - 0.5))
    in_blocks = _inside_big_blocks(askable, partition or (), exclude)

    batch: list[Candidate] = []
    taken: set[Pair] = set()
    for turn in zip_longest(confident, in_blocks, undecided):
        for candidate in turn:
            if candidate is None or candidate.pair in taken:
                continue
            if len(batch) == config.judge_batch_size:
                return batch
            taken.add(candidate.pair)
            batch.append(candidate)
    return batch
