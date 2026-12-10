"""Verdicts: questioning the posterior — the second half of each round.

Not model evaluation against ground truth: this package picks the pairs
worth asking about (:mod:`~setmatch.verdicts.selection`) and asks a judge
whether each is the same person (:mod:`~setmatch.verdicts.judge` is the
protocol, :mod:`~setmatch.verdicts.llm` the OpenAI-compatible
implementation).  The answers go back into the model as soft evidence.
"""

from setmatch.verdicts.judge import Answer, Candidate, Judge, ask
from setmatch.verdicts.llm import OpenAICompatibleJudge
from setmatch.verdicts.selection import select_candidates

__all__ = [
    "Answer",
    "Candidate",
    "Judge",
    "OpenAICompatibleJudge",
    "ask",
    "select_candidates",
]
