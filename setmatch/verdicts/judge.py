"""The judge protocol: the question asked and the answer returned.

A judge is anything that can say whether the two profiles of a candidate
are the same person.  Each round, ``resolve`` (:mod:`setmatch.api`) selects the
candidates (:mod:`setmatch.verdicts.selection`), asks the judge, and
feeds the verdicts back into the model as soft evidence.  Verdicts are
evidence, not truth: they enter the likelihood with weight
``verdict_reliability`` and the model can override them with its own
evidence.  The OpenAI-compatible implementation lives in
:mod:`setmatch.verdicts.llm`; any object with a matching ``decide`` — an
in-process fake, a human prompt — works in its place.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Protocol

from setmatch.model.inputs import Verdict
from setmatch.types import Pair, Ref

_log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Candidate:
    """A pair selected to be sent to the judge: the question.

    Two profile refs plus what the judge and the selection need; the
    same-person question is symmetric (the prompt never reveals which
    database each profile came from), so there is no side convention.
    ``initials`` is how the two names' initials relate
    (:class:`setmatch.model.names.NameKind`: "agree", "partial", "clash",
    "none") — for the selection only: the name overlap ignores initials,
    so it is what tells "Hugo Moreau" from "Gaspard Moreau".
    """

    profile_1: Ref
    profile_2: Ref
    probability: float
    name_variants_1: list[str]
    name_variants_2: list[str]
    name_overlap: float
    initials: str = "none"

    @property
    def pair(self) -> Pair:
        return Pair.of(self.profile_1, self.profile_2)


@dataclass(frozen=True, slots=True)
class Answer:
    """A judge's answer to one candidate."""

    same_person: bool
    raw: str = ""


class Judge(Protocol):
    """Anything that can answer a candidate.

    A judge may say how many candidates it can be asked about at once
    with a ``parallel`` attribute (an int; 1 when absent): ``decide`` is
    then called from that many threads.
    """

    def decide(self, candidate: Candidate) -> Answer | None:
        ...


def ask(
    judge: Judge, candidates: Iterable[Candidate], reliability: float
) -> list[Verdict]:
    """Ask the judge about each candidate; return the verdicts it gave.

    Each answer becomes a :class:`~setmatch.model.inputs.Verdict` on the
    candidate's pair, stamped with ``reliability``, in candidate order.
    A candidate the judge has no answer for (``decide`` returned
    ``None``: an empty or unparseable reply) yields no verdict.  A judge
    that cannot be reached is a different matter: ``decide`` raises, and
    the error is left to stop the run.

    The judge is asked about ``judge.parallel`` candidates at once (one
    at a time when it does not say).
    """
    candidates = list(candidates)
    parallel = max(int(getattr(judge, "parallel", 1)), 1)
    with ThreadPoolExecutor(max_workers=parallel) as pool:
        # In candidate order, and the first error is raised here.
        answers = list(pool.map(judge.decide, candidates))
    verdicts: list[Verdict] = []
    for candidate, answer in zip(candidates, answers):
        if answer is None:
            continue
        verdicts.append(Verdict(candidate.pair, answer.same_person, reliability))
        _log.info(
            "[llm] %s ~ %s (p=%.3f, overlap=%.3f) -> %s",
            candidate.profile_1,
            candidate.profile_2,
            candidate.probability,
            candidate.name_overlap,
            "same" if answer.same_person else "different",
        )
    return verdicts
