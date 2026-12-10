"""The LLM judge: an OpenAI-compatible implementation of the protocol in
:mod:`setmatch.verdicts.judge`, with its prompt and response parsing.

The prompts are names-only: publication lists mislead exactly on the
within-source duplicate questions where the judge is needed most (disjoint
lists are the norm for split profiles), and the token-overlap prior already
encodes what names say about similarity.  Nothing here is tied to one
endpoint: the client, the model and the request options are the
caller's.
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Mapping
from concurrent.futures import Future
from pathlib import Path
from typing import Any

from setmatch.verdicts.judge import Answer, Candidate

_log = logging.getLogger(__name__)

Question = tuple[tuple[str, ...], tuple[str, ...]]


def question_key(names_1: list[str], names_2: list[str]) -> Question:
    """What identifies a question: the two lists of name variants, and nothing else.

    The judge only sees names, so its answer belongs to the two name lists:
    not to the model that gave it, not to the prompt's wording, not to the
    profile ids.  The order of the variants and of the two sides does not
    matter.  A profile that gains a spelling has a new list, hence a new
    question, and is asked about again.
    """
    first, second = sorted([tuple(sorted(set(names_1))), tuple(sorted(set(names_2)))])
    return first, second


class VerdictFile:
    """The judge's answers on disk, in a file meant to be read and corrected by hand.

    One JSON object per line, one line per question::

        {"names_1": ["Moreau, Hugo"], "names_2": ["Gaspard Moreau"],
         "same_person": false, "by": "human"}

    (shown on two lines here; in the file it is one).

    ``names_1`` / ``names_2`` are the question (see ``question_key``);
    ``same_person`` is the answer, ``null`` when the judge replied something
    that could not be read (its ``reply`` is then kept on the line);
    ``by`` says who answered — a model name, or whatever a person writes
    there.  Other fields are ignored.  When a question has several lines the
    last one wins, so a verdict is corrected by editing its line or by
    adding one.  A line that cannot be read is skipped with a warning.

    An answer is about two name lists: it applies to every pair of profiles
    that carry exactly those names.  To say that two given profiles are, or
    are not, one person whatever their names, use ``must_link`` /
    ``cannot_link``.

    ``path=None`` keeps the answers in memory only.
    """

    def __init__(self, path: str | Path | None) -> None:
        self.path = Path(path) if path else None
        self._answers: dict[Question, bool | None] = {}
        self._writing = threading.Lock()  # answers can come from several threads
        if self.path is None or not self.path.exists():
            return
        with open(self.path, encoding="utf-8") as lines:
            for number, line in enumerate(lines, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                    names_1, names_2 = record["names_1"], record["names_2"]
                    same_person = record["same_person"]
                    if not (_is_names(names_1) and _is_names(names_2)):
                        raise ValueError("names_1 and names_2 must be lists of strings")
                    if same_person is not None and not isinstance(same_person, bool):
                        raise ValueError("same_person must be true, false or null")
                except (ValueError, KeyError, TypeError) as error:
                    _log.warning("%s line %d ignored: %s", self.path, number, error)
                    continue
                self._answers[question_key(names_1, names_2)] = same_person

    def __len__(self) -> int:
        return len(self._answers)

    def __contains__(self, question: Question) -> bool:
        return question in self._answers

    def get(self, question: Question) -> bool | None:
        """The recorded answer; ``None`` for an unreadable reply (check ``in`` first)."""
        return self._answers[question]

    def put(
        self,
        names_1: list[str],
        names_2: list[str],
        same_person: bool | None,
        by: str,
        **notes: Any,
    ) -> None:
        """Record an answer; ``notes`` (an unreadable reply) are added to its line."""
        record = {
            "names_1": list(names_1),
            "names_2": list(names_2),
            "same_person": same_person,
            "by": by,
            **{name: value for name, value in notes.items() if value is not None},
        }
        with self._writing:
            self._answers[question_key(names_1, names_2)] = same_person
            if self.path is None:
                return
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as out:
                out.write(json.dumps(record, ensure_ascii=False) + "\n")


def _is_names(value: object) -> bool:
    return isinstance(value, list) and all(isinstance(name, str) for name in value)


def build_prompt(candidate: Candidate) -> str:
    """Build the names-only prompt for a candidate.

    The wording does not identify a question (see ``question_key``): it can
    be improved without losing the recorded answers.
    """

    def fmt(names: list[str]) -> str:
        return "\n".join(f'- "{n}"' for n in names) if names else "- (no name available)"

    return (
        "You are helping match author profiles between two publication "
        "databases.\n\n"
        "Profile 1 appears under the following name variants:\n"
        f"{fmt(candidate.name_variants_1)}\n\n"
        "Profile 2 appears under the following name variants:\n"
        f"{fmt(candidate.name_variants_2)}\n\n"
        "Question: are Profile 1 and Profile 2 the same person?\n\n"
        "Consider name spellings, transliterations, initials, name order, "
        "and cultural naming conventions. Answer with exactly one JSON "
        "object:\n"
        '{"same_person": true or false}\n'
    )


def parse_answer(raw: str) -> Answer | None:
    """Parse an LLM response into an ``Answer``; None if unparseable."""
    text = raw.strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end <= start:
            return None
        try:
            obj = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return None
    if not isinstance(obj, dict) or "same_person" not in obj:
        return None
    same = obj["same_person"]
    if not isinstance(same, bool):
        return None
    return Answer(same_person=same, raw=raw)


def _pair_label(candidate: Candidate) -> str:
    """Compact human-readable identification of a candidate's pair."""
    return (
        f"{candidate.profile_1} ({', '.join(candidate.name_variants_1)})"
        f" ~ {candidate.profile_2} ({', '.join(candidate.name_variants_2)})"
    )


def _is_usable(content: object) -> bool:
    """Whether a completion is a non-blank string; anything else is no answer."""
    return isinstance(content, str) and bool(content.strip())


class OpenAICompatibleJudge:
    """LLM judge backed by an OpenAI-compatible chat-completions endpoint.

    ``client`` is the caller's own ``openai.OpenAI`` (or any object with
    the same ``chat.completions.create``), so the endpoint, key, timeout
    and retry policy are theirs to set; ``model`` is the model name to
    request.  ``request_options`` are passed to every
    ``chat.completions.create`` call as keyword arguments —
    ``temperature``, ``top_p``, ``max_tokens``, ``extra_body`` for
    server-specific fields, anything the endpoint accepts; left empty,
    the server's defaults apply.  The class reads no environment variable:
    where the endpoint and its key come from is the caller's business.

    Answers are kept on disk at ``cache_path``, one line per question in
    a :class:`VerdictFile`: a question is the two lists of name variants,
    so repeated runs do not ask it again, and neither does a run with
    another model, other ``request_options`` or a reworded prompt.  The
    file is plain enough to correct a verdict by hand.

    ``parallel`` is the number of requests sent at once; set it to what
    the endpoint allows the key.
    """

    def __init__(
        self,
        client: Any,
        model: str,
        *,
        request_options: Mapping[str, Any] | None = None,
        cache_path: str | None = None,
        parallel: int = 5,
    ):
        if parallel < 1:
            raise ValueError("parallel must be at least 1")
        self.client = client
        self.model = model
        self.parallel = parallel
        self.request_options: dict[str, Any] = dict(request_options or {})
        self._verdicts = VerdictFile(cache_path)
        # The questions being asked right now, each with its coming answer.
        self._asking: dict[Question, Future[Answer | None]] = {}
        self._asking_lock = threading.Lock()

    def decide(self, candidate: Candidate) -> Answer | None:
        names_1, names_2 = candidate.name_variants_1, candidate.name_variants_2
        question = question_key(names_1, names_2)
        # Asked from several threads: a question is sent once.  Two pairs
        # of profiles can carry the same names; the second waits for the
        # answer to the first instead of asking again (and maybe hearing
        # the opposite).
        with self._asking_lock:
            if question in self._verdicts:
                same_person = self._verdicts.get(question)
                return None if same_person is None else Answer(same_person=same_person)
            asked = self._asking.get(question)
            if asked is None:
                mine: Future[Answer | None] = Future()
                self._asking[question] = mine
        if asked is not None:
            return asked.result()
        try:
            answer = self._ask(candidate)
        except BaseException as error:
            mine.set_exception(error)
            raise
        else:
            mine.set_result(answer)
            return answer
        finally:
            with self._asking_lock:
                del self._asking[question]

    def _ask(self, candidate: Candidate) -> Answer | None:
        """Send the question, and record the answer."""
        names_1, names_2 = candidate.name_variants_1, candidate.name_variants_2
        # A request that fails (endpoint down, bad key, timeout after the
        # client's own retries) is not caught: the run stops with the
        # client's error.  Ending it quietly would pass off a posterior
        # the judge never weighed in on as a finished one; the answers
        # so far are on disk, so the next run resumes from them.
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": build_prompt(candidate)}],
            **self.request_options,
        )
        content = resp.choices[0].message.content
        if not _is_usable(content):
            # None (empty completion, refusal) or blank: the judge is
            # there but has no answer for this pair.  Not recorded, so a
            # later run asks again.
            _log.warning("llm empty completion for %s; no verdict", _pair_label(candidate))
            return None
        answer = parse_answer(content)
        # A reply that cannot be read is recorded too, with its text: the
        # question is not asked again, and a person can fill the answer in.
        self._verdicts.put(
            names_1, names_2, answer.same_person if answer else None, by=self.model,
            reply=None if answer else content,
        )
        return answer
