"""The JSONL-backed keyed cache used by the LLM judge and the demo."""
from __future__ import annotations

import json

from setmatch.jsonl_cache import JsonlCache


def test_put_persists_and_a_new_cache_reads_it_back(tmp_path):
    path = tmp_path / "cache.jsonl"
    cache = JsonlCache(path, "url")
    assert len(cache) == 0 and "u1" not in cache and cache.get("u1") is None
    cache.put({"url": "u1", "data": {"n": 1}})
    assert "u1" in cache and cache.get("u1") == {"url": "u1", "data": {"n": 1}}

    reloaded = JsonlCache(path, "url")
    assert len(reloaded) == 1
    assert reloaded.get("u1") == {"url": "u1", "data": {"n": 1}}


def test_later_record_wins_for_the_same_key(tmp_path):
    path = tmp_path / "cache.jsonl"
    cache = JsonlCache(path, "k")
    cache.put({"k": "a", "v": 1})
    cache.put({"k": "a", "v": 2})
    assert cache.get("a") == {"k": "a", "v": 2}
    # Append-only: both lines are on disk, and a reload keeps the newer.
    assert len(path.read_text(encoding="utf-8").splitlines()) == 2
    assert JsonlCache(path, "k").get("a") == {"k": "a", "v": 2}


def test_corrupt_lines_and_keyless_records_are_skipped(tmp_path):
    path = tmp_path / "cache.jsonl"
    path.write_text(
        json.dumps({"k": "good", "v": 1}) + "\n"
        + '{"k": "truncated", "v":\n'          # a cut-off write
        + "\n"                                  # a blank line
        + json.dumps({"other": "no key"}) + "\n"
        + json.dumps(["not", "an", "object"]) + "\n",
        encoding="utf-8",
    )
    cache = JsonlCache(path, "k")
    assert len(cache) == 1 and cache.get("good") == {"k": "good", "v": 1}


def test_no_path_is_memory_only(tmp_path):
    cache = JsonlCache(None, "k")
    cache.put({"k": "a", "v": 1})
    assert cache.get("a") == {"k": "a", "v": 1}
    assert list(tmp_path.iterdir()) == []
