"""An inference run: the engines of a model, kept alive while evidence comes in.

:class:`InferenceRun` cuts the model into components once and gives each
its engine — an exact enumeration, or a sampler that lives as long as the
run.  The samplers are advanced in stretches, read at any point, and told
of new evidence as changes of weight; nothing is built again.  With
several workers the samplers live in worker processes, each process
keeping its own for the whole run.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

from setmatch.config import ConvergenceConfig, InferenceConfig
from setmatch.model import PartitionModel
from setmatch.types import Pair, Ref

from .exact import exact_posterior
from .identity import _component_fingerprint, _component_rng
from .mcmc import _ComponentSampler
from .posterior import Posterior
from .terms import _pair

_log = logging.getLogger(__name__)


class _Samplers:
    """The samplers one process holds, by component number."""

    def __init__(self) -> None:
        self.held: dict[int, _ComponentSampler] = {}

    def create(
        self,
        number: int,
        component: PartitionModel,
        config: InferenceConfig,
        convergence: ConvergenceConfig,
        seed: int | None,
        fingerprint: str,
    ) -> None:
        self.held[number] = _ComponentSampler(
            component,
            max_moves_per_profile=config.mcmc_max_moves_per_profile,
            min_moves_per_profile=config.mcmc_min_moves_per_profile,
            launch_scans=config.mcmc_launch_scans,
            decision_threshold=convergence.decision_threshold,
            convergence_tol=convergence.convergence_tol,
            rng=_component_rng(seed, fingerprint),
        )

    def advance(
        self, numbers: list[int], moves_per_profile: int | None
    ) -> dict[int, tuple[Posterior, bool]]:
        """Run each of the samplers on, and return what each has seen and
        whether it is done."""
        seen = {}
        for number in numbers:
            sampler = self.held[number]
            sampler.advance(
                None if moves_per_profile is None else moves_per_profile * sampler.n_nodes
            )
            seen[number] = (sampler.posterior(), sampler.done)
        return seen

    def add_weights(self, changes: Mapping[int, Mapping[Pair, float]]) -> None:
        for number, pairs in changes.items():
            sampler = self.held[number]
            index = sampler.node_index
            sampler.add_weights(
                {_pair(index[pair.p], index[pair.q]): change for pair, change in pairs.items()}
            )


# In a worker process: the samplers it keeps from one task to the next.
_HELD = _Samplers()


def _in_worker(method: str, *arguments):
    """Call a method of this worker process's samplers."""
    return getattr(_HELD, method)(*arguments)


def _worker_logging(level: int) -> None:
    """Set up logging in a worker process, at the level of the process
    that started it (messages go to its standard error)."""
    logging.basicConfig(level=level, format="%(asctime)s %(name)s %(message)s")


class InferenceRun:
    """The posterior of a model, computed by engines that stay alive.

    Each component is solved on its own: one with at most
    ``config.exact_max_nodes`` profiles is enumerated exactly; a larger
    one gets a :class:`_ComponentSampler`, which stops when its pair
    probabilities stop moving by the ``convergence`` test, or at the
    config's cap of moves.

    :meth:`advance` runs the samplers on, :meth:`posterior` reads what
    all the engines have, :meth:`add_weights` brings in new evidence.  A
    component whose weights change counts afresh from the state its
    chain is in; the others keep what they have, and a component that is
    done is not run again until its weights change.  ``done`` says that
    every component is.

    Each sampler draws from its own stream, derived from ``seed`` and
    the component (:func:`setmatch.inference.identity._component_rng`), so
    the result depends on neither the order of the components nor
    ``workers``, the number of processes the samplers are spread over (1
    keeps them in this process).  ``seed=None`` gives every component
    fresh entropy.

    Use it as a context manager, or call :meth:`close`: the worker
    processes end with it.
    """

    def __init__(
        self,
        model: PartitionModel,
        config: InferenceConfig = InferenceConfig(),
        convergence: ConvergenceConfig = ConvergenceConfig(),
        seed: int | None = None,
        workers: int = 1,
    ) -> None:
        if workers < 1:
            raise ValueError(f"workers must be >= 1; got {workers}")
        budget = (
            config.exact_max_nodes,
            config.mcmc_max_moves_per_profile,
            config.mcmc_min_moves_per_profile,
            config.mcmc_launch_scans,
            convergence.decision_threshold,
            convergence.convergence_tol,
        )
        self._components = model.components()
        self._where = {
            ref: number for number, c in enumerate(self._components) for ref in c.nodes
        }
        # A one-profile component has exactly one partition, and the
        # split-merge move needs two seed profiles — it is always
        # enumerated, whatever ``exact_max_nodes`` says.
        exact_up_to = max(config.exact_max_nodes, 1)
        sampled = sorted(
            (n for n, c in enumerate(self._components) if len(c.nodes) > exact_up_to),
            key=lambda n: (-len(self._components[n].nodes), n),
        )
        # Said before anything is sampled: a run that then hangs on one
        # component has at least told its size.
        _log.info(
            "%d components over %d profiles; %d to sample, the largest of %s profiles",
            len(self._components), len(model.nodes), len(sampled),
            [len(self._components[n].nodes) for n in sampled[:5]],
        )

        self._posteriors: list[Posterior | None] = [
            None if len(c.nodes) > exact_up_to else exact_posterior(c) for c in self._components
        ]
        self._done = [posterior is not None for posterior in self._posteriors]

        # The samplers: here, or spread over worker processes — the
        # largest first, each to the process with the least to do.  A
        # worker starts with no logging set up: it is given this
        # process's level, so that a long chain's progress lines are not
        # lost.
        self._local = _Samplers() if workers == 1 else None
        level = logging.getLogger("setmatch").getEffectiveLevel()
        self._processes = [] if workers == 1 else [
            ProcessPoolExecutor(max_workers=1, initializer=_worker_logging, initargs=(level,))
            for _ in range(min(workers, max(len(sampled), 1)))
        ]
        self._home: dict[int, int] = {}
        load = [0] * max(len(self._processes), 1)
        created = []
        for number in sampled:
            component = self._components[number]
            home = load.index(min(load))
            load[home] += len(component.nodes)
            self._home[number] = home
            created.append(self._call(
                home, "create", number, component, config, convergence, seed,
                _component_fingerprint(component, budget),
            ))
        self._wait(created)

    def _call(self, home: int, method: str, *arguments):
        """Call a method of the samplers of process ``home``: the result
        here, a future of it with worker processes."""
        if self._local is not None:
            return getattr(self._local, method)(*arguments)
        return self._processes[home].submit(_in_worker, method, *arguments)

    def _wait(self, results: list) -> list:
        """The results of :meth:`_call`, in order."""
        return results if self._local is not None else [r.result() for r in results]

    @property
    def done(self) -> bool:
        """Whether every component is: enumerated, settled, or at its cap."""
        return all(self._done)

    def advance(self, moves_per_profile: int | None = None) -> None:
        """Run every sampler that is not done: ``moves_per_profile`` more
        counted moves, or until it is done (``None``)."""
        by_home: dict[int, list[int]] = defaultdict(list)
        for number, home in self._home.items():
            if not self._done[number]:
                by_home[home].append(number)
        calls = [
            self._call(home, "advance", numbers, moves_per_profile)
            for home, numbers in by_home.items()
        ]
        for seen in self._wait(calls):
            for number, (posterior, done) in seen.items():
                self._posteriors[number] = posterior
                self._done[number] = done

    def add_weights(self, changes: Mapping[Pair, float]) -> None:
        """New evidence: add ``changes[pair]`` to the weight of each pair.

        A component with a changed pair starts counting afresh — an
        enumerated one is enumerated again, a sampler goes on from the
        state it is in and is no longer done.  A pair across two
        components is never grouped, so its weight changes nothing.
        """
        by_component: dict[int, dict[Pair, float]] = defaultdict(dict)
        for pair, change in changes.items():
            number = self._where[pair.p]
            if number == self._where[pair.q]:
                by_component[number][pair] = change
        by_home: dict[int, dict[int, dict[Pair, float]]] = defaultdict(dict)
        for number, pairs in by_component.items():
            if number in self._home:
                by_home[self._home[number]][number] = pairs
                self._done[number] = False
            else:
                component = self._components[number]
                weights = dict(component.pair_logit)
                for pair, change in pairs.items():
                    weights[pair] = weights.get(pair, 0.0) + change
                self._components[number] = replace(component, pair_logit=weights)
                self._posteriors[number] = exact_posterior(self._components[number])
        self._wait([
            self._call(home, "add_weights", numbers) for home, numbers in by_home.items()
        ])

    def posterior(self) -> Posterior:
        """What the engines have: the block marginals — every enumerated
        component's full distribution, every sampled component's visited
        blocks since its weights last changed — and the pooled point
        partition: the MAP partition per enumerated component, the
        lowest-energy visited state, tidied, per sampled one.  Every
        sampler must have been advanced at least once."""
        blocks: dict[frozenset[Ref], float] = {}
        point: set[frozenset[Ref]] = set()
        unsettled = 0
        for posterior in self._posteriors:
            if posterior is None:
                raise RuntimeError("a sampled component has not been advanced yet")
            unsettled += posterior.unsettled
            blocks.update(posterior.blocks)
            # Components partition the nodes, so their point blocks are
            # disjoint and pool into one partition over every profile.
            point.update(posterior.point_partition or ())
        return Posterior(
            blocks, point_partition=frozenset(point) if point else None, unsettled=unsettled
        )

    def close(self) -> None:
        for process in self._processes:
            process.shutdown()

    def __enter__(self) -> InferenceRun:
        return self

    def __exit__(self, *error) -> None:
        self.close()
