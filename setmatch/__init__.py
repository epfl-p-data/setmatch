"""setmatch: set-theoretic Bayesian author resolution within and across
publication sources, by random sampling (MCMC), with an optional LLM
judge."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

from setmatch.api import ResolveResult, resolve
from setmatch.errors import ConstraintError, ValidationError
from setmatch.verdicts import (
    Answer,
    Candidate,
    Judge,
    OpenAICompatibleJudge,
)

try:
    __version__ = version("setmatch")
except PackageNotFoundError:  # not installed (e.g. running from a checkout)
    __version__ = "0.0.0"

__all__ = [
    "resolve",
    "ResolveResult",
    "Candidate",
    "Answer",
    "Judge",
    "OpenAICompatibleJudge",
    "ValidationError",
    "ConstraintError",
]
