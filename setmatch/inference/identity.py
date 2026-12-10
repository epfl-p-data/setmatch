"""Component identity: the fingerprint of a component and its random stream.

The fingerprint is one canonical sha256 digest over everything a
component's posterior depends on (node set, support, pair weights,
factors, hard constraints, budget).  It names the component's MCMC
random stream, which makes a chain independent of the order of the
components and of the process it runs in.
"""

from __future__ import annotations

import hashlib
import json
import random

from setmatch.model import PartitionModel


def _component_fingerprint(component: PartitionModel, budget: tuple) -> str:
    """One sha256 digest of everything the component's posterior depends on.

    Node set, support, pair weights, factors, hard constraints, name
    words, budget — ``budget`` bundles the engine split
    (``exact_max_nodes``), the MCMC parameters and the stopping test.
    The serialization is canonical (sorted, ``repr`` floats via json),
    never ``hash()``: the digest names the MCMC random stream, so it
    must be stable across processes.
    """
    payload = json.dumps(
        [
            sorted(component.nodes),
            sorted(component.edges),
            sorted(component.pair_logit.items()),
            sorted(
                (
                    f.publication_1,
                    f.publication_2,
                    sorted(f.authors_1),
                    sorted(f.authors_2),
                    f.reliability,
                    f.method,
                    f.size,
                )
                for f in component.factors
            ),
            sorted(component.must_link),
            sorted(component.cannot_link),
            None if component.words is None
            else sorted((n, sorted(w)) for n, w in component.words.items()),
            sorted(component.distinct),
            list(budget),
        ],
        sort_keys=True,
        separators=(",", ":"),
        default=repr,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _component_rng(seed: int | None, fingerprint: str) -> random.Random:
    """One RNG stream per component: ``seed`` + component fingerprint.

    ``random.Random(str)`` seeds from a SHA-512 of the string, stable
    across processes and platforms, so the same ``(seed, component)`` pair
    always sees the same draws.  ``seed=None`` means fresh entropy per
    component.
    """
    if seed is None:
        return random.Random()
    return random.Random(f"{seed}:{fingerprint}")
