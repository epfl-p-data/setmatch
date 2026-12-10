"""The algorithm: resolve().

``resolve`` is the whole algorithm, top to bottom::

    init -> (mcmc -> candidates -> verdicts)^n -> output

It builds the model (:mod:`setmatch.model`); then, round after round,
infers the posterior (:mod:`setmatch.inference`), selects candidates and
asks the judge about them (:mod:`setmatch.verdicts`), and incorporates
the verdicts into the model; and finally builds the output frames
(:mod:`setmatch.report`).

It takes its settings as flat keyword arguments and groups them into the
internal config objects of :mod:`setmatch.config`, handing each part the
one it needs.  The judge is dependency-injected: ``judge=None`` is a
plain run, and any ``Judge`` implementation — the OpenAI-compatible one,
an in-process fake — can be passed.
"""

from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from dataclasses import dataclass, fields
from pathlib import Path

import pandas as pd

from setmatch import report
from setmatch.config import (
    ConvergenceConfig,
    InferenceConfig,
    ModelConfig,
    VerdictConfig,
)
from setmatch.inference import InferenceRun
from setmatch.model.inputs import prepare_inputs
from setmatch.model.partition import build_partition_basis
from setmatch.types import Pair
from setmatch.verdicts.judge import Judge, ask
from setmatch.verdicts.selection import select_candidates

_log = logging.getLogger(__name__)


@dataclass(slots=True)
class TimingStats:
    """Per-phase wall-clock seconds, accumulated across the rounds.

    ``model`` covers the per-round verdict overlay, ``inference`` every
    engine call, ``judge`` the asking; ``total`` is the whole run (initialisation and output frames
    included).
    """

    model_s: float = 0.0
    inference_s: float = 0.0
    judge_s: float = 0.0
    total_s: float = 0.0


@contextmanager
def timer(timing: TimingStats, phase: str):
    """Accumulate the block's wall-clock seconds into ``timing.phase``."""
    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        setattr(timing, phase, getattr(timing, phase) + elapsed)


@dataclass(frozen=True, slots=True)
class ResolveStats:
    """Typed run statistics: timing, and the
    number of sampled components of the reported posterior whose chain
    reached its cap of moves before its pair probabilities stopped
    moving (``unsettled_components``), and the number of profiles left
    out as authors of large publications who appear nowhere else
    (``left_out_profiles``, see ``large_publication_authors``)."""

    timing: TimingStats
    unsettled_components: int
    left_out_profiles: int = 0


@dataclass(slots=True)
class ResolveResult:
    """Outputs of one resolve() call.

    ``pair_probabilities`` is one row per edge with its posterior
    P(same person); ``block_probabilities`` the block marginals P(B) (every
    block for exactly-enumerated components, the visited blocks for MCMC
    components); ``partition`` the resolved point estimate — the posterior's
    own partition (MAP per enumerated component, lowest-energy visited and
    tidied per MCMC component), one row per profile with its block,
    constraint-respecting
    by construction; ``verdicts`` the judge verdict log (empty
    without LLM steps); ``review_pairs`` / ``review_publications`` /
    ``review_unlinked_authors`` the human-review lists — strong pairs
    whose names clearly differ, matches supported by no author match, and
    authors of a matched publication the model could not link to anyone
    on the other side (its known blind spot); ``review_distinct`` the
    pairs of ``distinct`` profiles the data would have linked — where the
    list of distinct profiles may be wrong; ``stats`` the typed timing
    statistics; ``rounds`` one more than the batches of questions asked.
    The pair/membership frames carry display ``name`` columns (most
    frequent spelling per profile, short-id fallback).
    """

    pair_probabilities: pd.DataFrame
    block_probabilities: pd.DataFrame
    partition: pd.DataFrame
    verdicts: pd.DataFrame
    review_pairs: pd.DataFrame
    review_publications: pd.DataFrame
    review_unlinked_authors: pd.DataFrame
    review_distinct: pd.DataFrame
    stats: ResolveStats
    rounds: int

    def frames(self) -> dict[str, pd.DataFrame]:
        """The output frames by name: every DataFrame field, in order."""
        values = ((f.name, getattr(self, f.name)) for f in fields(self))
        return {name: value for name, value in values if isinstance(value, pd.DataFrame)}

    def to_csv(self, out_dir: str | Path) -> None:
        """Write all frames as ``<name>.csv`` into ``out_dir`` (created if
        missing)."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        for name, frame in self.frames().items():
            frame.to_csv(out / f"{name}.csv", index=False)


def resolve(
    publications: pd.DataFrame,
    authorships: pd.DataFrame,
    *,
    must_link: pd.DataFrame | None = None,
    cannot_link: pd.DataFrame | None = None,
    distinct: pd.DataFrame | None = None,
    publication_matches: pd.DataFrame | None = None,
    verdicts: pd.DataFrame | None = None,
    judge: Judge | None = None,
    seed: int | None = None,
    workers: int = 1,
    # Model: what distribution is computed.
    name_reliability: float = ModelConfig.name_reliability,
    name_reliability_strength: float = ModelConfig.name_reliability_strength,
    default_base_prior: float = ModelConfig.default_base_prior,
    name_edge_threshold: float = ModelConfig.name_edge_threshold,
    match_reliability: float = ModelConfig.match_reliability,
    cooccurrence_reliability: float = ModelConfig.cooccurrence_reliability,
    verdict_reliability: float = ModelConfig.verdict_reliability,
    large_publication_authors: int | None = ModelConfig.large_publication_authors,
    # Inference: how precisely it is computed.
    mcmc_max_moves_per_profile: int = InferenceConfig.mcmc_max_moves_per_profile,
    mcmc_min_moves_per_profile: int = InferenceConfig.mcmc_min_moves_per_profile,
    mcmc_moves_per_profile_between_asks: int = InferenceConfig.mcmc_moves_per_profile_between_asks,
    mcmc_launch_scans: int = InferenceConfig.mcmc_launch_scans,
    exact_max_nodes: int = InferenceConfig.exact_max_nodes,
    # Verdicts: which pairs the judge is asked about.
    judge_batch_size: int = VerdictConfig.judge_batch_size,
    confident_p: float = VerdictConfig.confident_p,
    uncertain_p: float = VerdictConfig.uncertain_p,
    distinct_name_overlap: float = VerdictConfig.distinct_name_overlap,
    # Convergence: when the rounds, and each chain, stop.
    max_rounds: int = ConvergenceConfig.max_rounds,
    decision_threshold: float = ConvergenceConfig.decision_threshold,
    convergence_tol: float = ConvergenceConfig.convergence_tol,
) -> ResolveResult:
    """Resolve author profiles within and across publication sources.

    ``publications`` (columns ``publication_id``, ``source`` and
    optionally ``doi``) and ``authorships`` (``publication_id``,
    ``profile_id``, ``source`` and optionally ``name``) hold every source
    together, told apart by the ``source`` column.  The labels are yours
    and there can be any number: one source is a duplicate search, two or
    more are reconciled with each other as well.  Publications are
    matched across sources by DOI, or by the ``publication_matches``
    frame when one is given (``publication_id_1``, ``source_1``,
    ``publication_id_2``, ``source_2``).

    The algorithm is ``init -> (mcmc -> candidates -> verdicts)^n ->
    mcmc -> output``: build the model once; then sample the partitions,
    stopping now and then to select the candidates worth asking about,
    ask the ``judge``, and take its verdicts in as soft evidence; finally
    build the output frames.  The sampling is one run, and nothing is
    built again on the way: each component keeps its chain, an answer
    changes the weights of that chain in place, and it goes on from the
    state it is in.  What a chain saw before its weights changed was
    drawn under the old ones, so a component the answers touch counts
    afresh; one they leave alone keeps what it has, and is not run again
    once it has settled.  The chains stop every
    ``mcmc_moves_per_profile_between_asks`` for a batch of questions, as
    long as there is a candidate to ask and at most ``max_rounds - 1``
    times; then every component runs until it is done, so everything
    reported is sampled with every verdict in.  A pair is asked at most
    once, so the judge is asked at most
    ``(max_rounds - 1) * judge_batch_size`` questions.  A judge that
    cannot be reached stops the run with its own error — it does not end
    as if complete; answers the judge has cached are not asked again on
    the next run.  ``judge=None`` is a plain run: one round, nobody
    asked.

    ``workers`` is the number of processes that sample components in
    parallel (1, the default, stays in this process).  It changes the
    run time only: the components are independent and each chain's
    random stream is derived from ``seed`` and the component itself, so
    the result is bit-identical for any number of workers.  With more
    than one, call ``resolve`` from under ``if __name__ == "__main__":``
    in a script — worker processes import the calling module.

    Matches are pairwise.  A publication present in three or more
    sources therefore contributes one factor per pair of its copies,
    which counts it somewhat more than its information warrants; with
    one or two sources there is no such over-count.

    Hard constraints (``must_link`` / ``cannot_link``) are settled by
    definition and excluded from candidate selection and the review
    lists — that is what makes the run → review → label → re-run loop
    terminate.

    ``distinct`` (columns ``profile_id``, ``source``) lists profiles
    known to be all different people — the entries of a register that
    has one entry per person, say.  No two of them are ever grouped: it
    is a cannot-link between every two, without writing the pairs.  The
    register can be wrong, and the run does not correct it: the pairs of
    distinct profiles the data would have linked are listed in
    ``review_distinct``.

    The settings are keyword-only and fall into four groups; the
    classes in :mod:`setmatch.config` carry the full description of each
    and reject out-of-range values with ``ValueError``.

    Model — what distribution is computed:

    - ``name_reliability``: trust in identical names as evidence of the
      same person; scales the name lift on pair priors (0.5 = no lift).
    - ``name_reliability_strength``: how many judge answers that
      assumption is worth.  The judge's answers on pairs sharing the
      same words (every pair resting on "chen" alone) adjust the weight
      of that kind of name match for the pairs not asked — down to no
      weight, never to a weight against.
    - ``default_base_prior``: prior of an edge with no publication
      match.
    - ``name_edge_threshold``: minimum name similarity that creates an
      edge between two same-source profiles.
    - ``match_reliability`` / ``cooccurrence_reliability`` /
      ``verdict_reliability``: trust in a publication match, in a shared
      publication as evidence of different people, in a judge verdict.
    - ``large_publication_authors``: from this many authors on, a
      publication counts only for its authors who also appear in a
      smaller one, and for those you name (``distinct``, ``must_link``,
      ``cannot_link``, ``verdicts``); the others are left out of the run
      and of the results (``stats.left_out_profiles``).  ``None`` keeps
      everyone — and a few hundred collaboration papers can then take
      hours.

    Inference — how precisely it is computed:

    - ``exact_max_nodes``: components up to this many profiles are
      enumerated exactly; larger ones are sampled.
    - ``mcmc_max_moves_per_profile``: the most a sampled component may
      cost.  Its chain stops as soon as its pair probabilities stop
      moving (the convergence test below, on two consecutive stretches
      of the chain); one that reaches this cap first is counted in
      ``stats.unsettled_components``.
    - ``mcmc_min_moves_per_profile``: the earliest a chain may stop.  A
      chain that has not moved yet looks settled; this is the guard.
    - ``mcmc_moves_per_profile_between_asks``: how long the chains run
      between two batches of questions.
    - ``mcmc_launch_scans``: scans building each split proposal.

    Verdicts — which pairs the judge is asked about:

    - ``judge_batch_size``: candidates asked per round.
    - ``confident_p`` / ``uncertain_p`` / ``distinct_name_overlap``:
      which pairs are worth asking.

    Convergence — when the rounds, and each chain, stop:

    - ``max_rounds``: one more than the batches of questions the judge
      can be asked; 1 is a plain run.  With ``judge_batch_size`` it sets
      how many questions that is.
    - ``decision_threshold`` / ``convergence_tol``: when two consecutive
      stretches of a chain count as agreeing, which is when the chain
      stops; ``decision_threshold`` and ``distinct_name_overlap`` also
      cut the review lists.

    Returns a :class:`ResolveResult`: the output frames (described on
    the class), typed ``stats``, and ``rounds``.
    """
    settings = locals()  # the keyword arguments, by name
    model_config = ModelConfig.from_settings(settings)
    inference_config = InferenceConfig.from_settings(settings)
    verdict_config = VerdictConfig.from_settings(settings)
    convergence_config = ConvergenceConfig.from_settings(settings)

    timing = TimingStats()
    with timer(timing, "total_s"):
        # --- init: validate the inputs, build the model, start the engines.
        inputs = prepare_inputs(
            publications,
            authorships,
            must_link=must_link,
            cannot_link=cannot_link,
            publication_matches=publication_matches,
            verdicts=verdicts,
            distinct=distinct,
            large_publication_authors=large_publication_authors,
        )
        basis = build_partition_basis(inputs, model_config)
        verdict_log = list(inputs.verdicts)
        # Pairs never to ask (again): hard constraints are settled by
        # definition; decided pairs, and pairs the judge had no answer
        # for, would be wasted asks.
        asked: set[Pair] = inputs.hard_pairs | {v.pair for v in verdict_log}
        with timer(timing, "model_s"):
            model = basis.with_verdicts(verdict_log)

        # --- (mcmc -> candidates -> verdicts)^n -> mcmc
        batches_left = 0 if judge is None else max_rounds - 1
        round_number = 1
        with InferenceRun(model, inference_config, convergence_config, seed, workers) as run:
            while True:
                # mcmc: every chain that is not done goes on — as long as
                # it takes to see what to ask while there is somebody to
                # ask, to its end otherwise.
                asking = batches_left > 0
                with timer(timing, "inference_s"):
                    run.advance(mcmc_moves_per_profile_between_asks if asking else None)
                    posterior = run.posterior()
                if not asking:
                    break

                # candidates: the pairs worth asking about.  None left:
                # the chains run to their end.  (Not "the last answers
                # changed little": a batch of unsurprising answers says
                # nothing about the pairs not yet asked.)
                candidates = select_candidates(
                    posterior.pair_probabilities(model.edges),
                    inputs.names,
                    verdict_config,
                    exclude=asked,
                    partition=posterior.point_partition,
                )
                if not candidates:
                    batches_left = 0
                    continue
                asked |= {candidate.pair for candidate in candidates}
                batches_left -= 1
                round_number += 1

                # verdicts: ask the judge.  A judge that cannot be reached
                # raises: the run stops there instead of ending as if it
                # were complete.
                with timer(timing, "judge_s"):
                    answers = ask(judge, candidates, verdict_reliability)
                verdict_log += answers
                # An answer against what the chains held is one that
                # steers them; a batch of confirmations taught them
                # little.
                threshold = convergence_config.decision_threshold
                held = {c.pair: c.probability >= threshold for c in candidates}
                against = sum(v.same_person != held[v.pair] for v in answers)
                _log.info(
                    "batch %d: %d answers, %d against what the chains held (%.0f%%)",
                    round_number - 1, len(answers), against,
                    100.0 * against / max(len(answers), 1),
                )

                # The answers reach the chains as changes of weight: a
                # component they touch counts afresh, from where it is.
                with timer(timing, "model_s"):
                    updated = basis.with_verdicts(verdict_log)
                    if updated.edges != model.edges:
                        raise RuntimeError("an answer changed the edges: only asked edges are")
                    old = model.pair_logit
                    run.add_weights({
                        pair: weight - old.get(pair, 0.0)
                        for pair, weight in updated.pair_logit.items()
                        if weight != old.get(pair, 0.0)
                    })
                    model = updated

        # --- output
        frames = report.build_frames(
            model,
            posterior,
            inputs,
            verdict_log,
            convergence_config.decision_threshold,
            verdict_config.distinct_name_overlap,
            distinct_links=basis.distinct_links,
        )

    stats = ResolveStats(
        timing=timing,
        unsettled_components=posterior.unsettled,
        left_out_profiles=inputs.left_out_profiles,
    )
    return ResolveResult(**frames, stats=stats, rounds=round_number)
