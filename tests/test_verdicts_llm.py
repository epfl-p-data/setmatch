"""The LLM judge: prompt, answer parsing, and the OpenAI-compatible
client with stubbed HTTP (no live calls)."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from setmatch.types import Ref
from setmatch.verdicts import (
    Candidate,
    OpenAICompatibleJudge,
)
from setmatch.verdicts.llm import VerdictFile, build_prompt, parse_answer, question_key

MODEL = "test-model"


class _FakeClient:
    """Stands in for ``openai.OpenAI``: ``chat.completions.create`` records
    its keyword arguments and returns the next scripted message content."""

    def __init__(self, *contents):
        self.calls: list[dict] = []
        self._contents = iter(contents)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        message = SimpleNamespace(content=next(self._contents))
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def _candidate() -> Candidate:
    return Candidate(
        profile_1=Ref("a", "x"), profile_2=Ref("b", "y"), probability=1.0,
        name_variants_1=["A"], name_variants_2=["A"],
        name_overlap=1.0,
    )


def test_build_prompt_is_names_only():
    pair = Candidate(
        profile_1=Ref("a", "x"), profile_2=Ref("b", "y"), probability=1.0,
        name_variants_1=["Rubin, Thomas"], name_variants_2=["T. Robin"],
        name_overlap=0.0,
    )
    prompt = build_prompt(pair)
    assert "Rubin, Thomas" in prompt and "T. Robin" in prompt
    assert "same person" in prompt
    assert "doi" not in prompt.lower()


def test_parse_answer():
    v = parse_answer('{"same_person": true, "confidence": 0.8}')
    assert v is not None and v.same_person
    v = parse_answer('Sure! {"same_person": false, "confidence": 0.9} hope that helps')
    assert v is not None and not v.same_person
    assert parse_answer("I cannot answer that") is None
    assert parse_answer('{"same_person": "yes"}') is None


def test_openai_judge_uses_cache(tmp_path):
    client = _FakeClient('{"same_person": true, "confidence": 0.7}')
    cache = tmp_path / "cache.jsonl"
    judge = OpenAICompatibleJudge(client, MODEL, cache_path=str(cache))
    v1 = judge.decide(_candidate())
    v2 = judge.decide(_candidate())
    assert v1.same_person and v2.same_person and len(client.calls) == 1
    assert cache.exists()
    record = json.loads(cache.read_text(encoding="utf-8").splitlines()[0])
    assert record == {"names_1": ["A"], "names_2": ["A"], "same_person": True, "by": MODEL}


def test_cache_survives_model_options_and_wording(tmp_path, monkeypatch):
    """An answer belongs to the question (the two name lists): another
    model, other request options or a reworded prompt reuse it."""
    cache = str(tmp_path / "cache.jsonl")
    first = _FakeClient('{"same_person": true}')
    OpenAICompatibleJudge(first, "model-one", cache_path=cache).decide(_candidate())
    assert len(first.calls) == 1

    monkeypatch.setattr("setmatch.verdicts.llm.build_prompt", lambda candidate: "reworded")
    second = _FakeClient('{"same_person": false}')
    judge = OpenAICompatibleJudge(
        second, "model-two", request_options={"temperature": 0.9}, cache_path=cache
    )
    answer = judge.decide(_candidate())
    assert answer is not None and answer.same_person and second.calls == []


def test_question_key_is_the_two_name_lists():
    key = question_key(["Li, Wei", "W. Li"], ["Wei Li"])
    assert key == question_key(["W. Li", "Li, Wei"], ["Wei Li"])  # variant order
    assert key == question_key(["Wei Li"], ["Li, Wei", "W. Li"])  # the two sides
    assert key != question_key(["Li, Wei"], ["Wei Li"])            # a spelling fewer
    assert key != question_key(["Li, Wei", "W. Li", "Wei Li"], [])


def test_a_new_spelling_is_asked_again(tmp_path):
    client = _FakeClient('{"same_person": true}', '{"same_person": false}')
    judge = OpenAICompatibleJudge(client, MODEL, cache_path=str(tmp_path / "cache.jsonl"))
    judge.decide(_candidate())
    wider = _candidate()
    wider.name_variants_1.append("A. B.")
    answer = judge.decide(wider)
    assert len(client.calls) == 2 and answer is not None and not answer.same_person


def test_openai_judge_sends_model_and_request_options():
    """The request carries the model, the prompt, and exactly the caller's
    options — none by default, so the server's defaults apply."""
    plain = _FakeClient('{"same_person": true}')
    OpenAICompatibleJudge(plain, MODEL).decide(_candidate())
    assert set(plain.calls[0]) == {"model", "messages"}
    assert plain.calls[0]["model"] == MODEL
    assert plain.calls[0]["messages"][0]["content"] == build_prompt(_candidate())

    tuned = _FakeClient('{"same_person": true}')
    options = {"temperature": 0.2, "extra_body": {"top_k": 20}}
    OpenAICompatibleJudge(tuned, MODEL, request_options=options).decide(_candidate())
    assert tuned.calls[0]["temperature"] == 0.2
    assert tuned.calls[0]["extra_body"] == {"top_k": 20}


def test_openai_judge_lets_a_failed_request_raise(tmp_path):
    """A request that fails is not swallowed: the client's own error
    reaches the caller, so a run cannot end as if the judge had been
    asked.  Nothing is cached for it."""

    class _DownClient:
        def __init__(self):
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        def _create(self, **kwargs):
            raise ConnectionError("endpoint down")

    cache = tmp_path / "cache.jsonl"
    judge = OpenAICompatibleJudge(_DownClient(), MODEL, cache_path=str(cache))
    with pytest.raises(ConnectionError, match="endpoint down"):
        judge.decide(_candidate())
    assert not cache.exists() or cache.read_text(encoding="utf-8") == ""


def test_openai_judge_empty_content_is_no_answer(tmp_path):
    """A None/empty completion (refusal, truncation) is not cached: decide
    returns None and the pair is re-queried on the next call."""
    client = _FakeClient(None, '{"same_person": false}')
    cache = tmp_path / "cache.jsonl"
    judge = OpenAICompatibleJudge(client, MODEL, cache_path=str(cache))
    assert judge.decide(_candidate()) is None
    second = judge.decide(_candidate())
    assert second is not None and second.same_person is False
    assert len(cache.read_text(encoding="utf-8").splitlines()) == 1


def test_unreadable_reply_is_recorded_and_not_asked_again(tmp_path):
    """A reply that cannot be read is kept with its text: no answer, no
    second request, and a line a person can complete."""
    client = _FakeClient("probably the same, hard to say")
    cache = tmp_path / "cache.jsonl"
    judge = OpenAICompatibleJudge(client, MODEL, cache_path=str(cache))
    assert judge.decide(_candidate()) is None
    assert judge.decide(_candidate()) is None and len(client.calls) == 1
    record = json.loads(cache.read_text(encoding="utf-8"))
    assert record["same_person"] is None and record["reply"] == "probably the same, hard to say"


def test_verdict_file_can_be_corrected_by_hand(tmp_path):
    """Verdicts are lines of names and an answer: a person can add one, or
    overrule one by adding a line — the last line of a question wins."""
    cache = tmp_path / "cache.jsonl"
    client = _FakeClient('{"same_person": true}')
    OpenAICompatibleJudge(client, MODEL, cache_path=str(cache)).decide(_candidate())
    with open(cache, "a", encoding="utf-8") as out:
        out.write('{"names_1": ["A"], "names_2": ["A"], "same_person": false, "by": "human"}\n')
        out.write('{"names_1": ["Moreau, Hugo"], "names_2": ["Gaspard Moreau"], '
                  '"same_person": false, "by": "human", "why": "two brothers"}\n')
        out.write("not json at all\n")
        out.write('{"names_1": ["B"], "names_2": ["B"], "same_person": "yes"}\n')
    nobody = _FakeClient()
    judge = OpenAICompatibleJudge(nobody, "another-model", cache_path=str(cache))
    assert judge.decide(_candidate()).same_person is False  # the hand-written line overrules
    brothers = Candidate(
        profile_1=Ref("a", "1"), profile_2=Ref("a", "2"), probability=0.9,
        name_variants_1=["Gaspard Moreau"], name_variants_2=["Moreau, Hugo"], name_overlap=0.5,
    )
    assert judge.decide(brothers).same_person is False
    assert nobody.calls == []  # the two unreadable lines were skipped, nothing was asked


def test_verdict_file_without_a_path_stays_in_memory():
    verdicts = VerdictFile(None)
    verdicts.put(["A"], ["B"], True, by="x")
    assert question_key(["B"], ["A"]) in verdicts and len(verdicts) == 1


def test_the_judge_is_asked_about_several_candidates_at_once(tmp_path):
    """``ask`` sends ``judge.parallel`` requests at a time: four that each
    wait for the three others only get through together.  The verdicts
    come back in candidate order, and every answer is on disk."""
    import threading

    from setmatch.verdicts.judge import ask

    together = threading.Barrier(4, timeout=5)

    class _WaitingClient(_FakeClient):
        def _create(self, **kwargs):
            together.wait()
            number = int(kwargs["messages"][0]["content"].split('"Name')[1][0])
            reply = json.dumps({"same_person": number % 2 == 1})
            message = SimpleNamespace(content=reply)
            return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    candidates = [
        Candidate(
            profile_1=Ref("a", f"x{i}"), profile_2=Ref("b", f"y{i}"), probability=1.0,
            name_variants_1=[f"Name{i}"], name_variants_2=[f"Name{i}"], name_overlap=1.0,
        )
        for i in range(4)
    ]
    path = tmp_path / "verdicts.jsonl"
    judge = OpenAICompatibleJudge(_WaitingClient(), MODEL, cache_path=str(path), parallel=4)
    verdicts = ask(judge, candidates, 0.9)
    assert [v.pair for v in verdicts] == [c.pair for c in candidates]
    assert [v.same_person for v in verdicts] == [False, True, False, True]
    assert len(VerdictFile(path)) == 4
    with pytest.raises(ValueError):
        OpenAICompatibleJudge(_FakeClient(), MODEL, parallel=0)


def test_two_pairs_with_the_same_names_are_one_question_even_at_once(tmp_path):
    """Asked in parallel about two pairs of profiles carrying the same
    names (in either order), the judge sends one request and both get its
    answer."""
    import threading
    import time

    from setmatch.verdicts.judge import ask

    sent = []

    class _SlowClient(_FakeClient):
        def _create(self, **kwargs):
            sent.append(threading.current_thread().name)
            time.sleep(0.2)  # long enough for the other thread to arrive
            message = SimpleNamespace(content=json.dumps({"same_person": len(sent) == 1}))
            return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    def pair(i, names_1, names_2):
        return Candidate(
            profile_1=Ref("a", f"x{i}"), profile_2=Ref("b", f"y{i}"), probability=1.0,
            name_variants_1=names_1, name_variants_2=names_2, name_overlap=1.0,
        )

    candidates = [
        pair(0, ["J. Osmond"], ["J.P. Osmond"]),
        pair(1, ["J.P. Osmond"], ["J. Osmond"]),
    ]
    path = tmp_path / "verdicts.jsonl"
    judge = OpenAICompatibleJudge(_SlowClient(), MODEL, cache_path=str(path), parallel=2)
    verdicts = ask(judge, candidates, 0.9)
    assert len(sent) == 1
    assert [v.same_person for v in verdicts] == [True, True]
    assert len(path.read_text(encoding="utf-8").splitlines()) == 1

