"""Inference over partitions of the profiles.

The posterior is over partitions of a component's profiles into blocks,
each block inducing a connected subgraph of the graph (``edges``
plus the must-link pairs).  Must-link pairs are permanent atoms (merged,
never split) and cannot-link pairs are never co-blocked.  Components with
at most ``exact_max_nodes`` profiles are enumerated exactly
(:mod:`setmatch.inference.exact`); larger ones are sampled with the
Jain–Neal (2004) restricted-Gibbs split-merge construction
(:mod:`setmatch.inference.mcmc`), one :class:`_ComponentSampler` per
component with its own RNG stream.  Both engines return one
:class:`~setmatch.inference.posterior.Posterior` of block marginals with
pair marginals derived from them, plus the point partition (MAP per
enumerated component, lowest-energy visited state, tidied, per MCMC
component) —
the block marginals cannot recover it, so the engines report it.
"""

from __future__ import annotations

from setmatch.config import ConvergenceConfig, InferenceConfig
from setmatch.model import PartitionModel

from .posterior import Posterior, pair_probabilities_agree
from .run import InferenceRun

__all__ = [
    "InferenceRun",
    "Posterior",
    "infer_posterior",
    "pair_probabilities_agree",
]


def infer_posterior(
    model: PartitionModel,
    config: InferenceConfig = InferenceConfig(),
    seed: int | None = None,
    convergence: ConvergenceConfig = ConvergenceConfig(),
    workers: int = 1,
) -> Posterior:
    """Infer the posterior over partitions of the profiles: an
    :class:`InferenceRun` taken to its end in one go — every sampled
    component run until it is done.  See the class for the engines, the
    random streams and ``workers``."""
    with InferenceRun(model, config, convergence, seed, workers) as run:
        run.advance()
        return run.posterior()
