"""The model: everything built before the rounds, plus incorporating verdicts.

What is being inferred.  :mod:`~setmatch.model.inputs` validates the
frames into one pool of profile refs; :mod:`~setmatch.model.names`
indexes the names; :mod:`~setmatch.model.evidence` turns the input into
evidence (publication-match factors, the co-occurrence index, the prior
channels); :mod:`~setmatch.model.partition` assembles the round-invariant
:class:`PartitionBasis` and overlays the verdict log on it each round
(:meth:`PartitionBasis.with_verdicts`) to give the
:class:`PartitionModel` inference runs on.
"""

from setmatch.model.evidence import MatchFactor
from setmatch.model.inputs import ResolveInput, Verdict, prepare_inputs
from setmatch.model.names import NameIndex
from setmatch.model.partition import (
    PartitionBasis,
    PartitionModel,
    build_partition_basis,
    build_partition_model,
)

__all__ = [
    "MatchFactor",
    "NameIndex",
    "PartitionBasis",
    "PartitionModel",
    "ResolveInput",
    "Verdict",
    "build_partition_basis",
    "build_partition_model",
    "prepare_inputs",
]
