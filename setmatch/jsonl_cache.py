"""A keyed cache persisted as an append-only JSONL file.

One JSON object per line; each record is filed under the value of its
``key_field``.  The file is read once, when the cache is built, and every
``put`` appends one line — so a cache survives a crash mid-run and can be
inspected or edited by hand.  It is an optimisation, not data: a corrupt
line (a truncated write, a bad manual edit) is skipped with a warning and
costs one re-fetched item, not the run.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

_log = logging.getLogger(__name__)


class JsonlCache:
    """Records by key, backed by the JSONL file at ``path``.

    ``path=None`` keeps the cache in memory only.  When a key occurs on
    several lines the last one wins (the file is append-only, so later
    means newer); records without the key field are ignored.
    """

    def __init__(self, path: str | Path | None, key_field: str) -> None:
        self.path = Path(path) if path else None
        self.key_field = key_field
        self._records: dict[str, dict[str, Any]] = {}
        if self.path is not None and self.path.exists():
            with open(self.path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        _log.warning("jsonl cache %s: skipping a corrupt line", self.path)
                        continue
                    if isinstance(record, dict) and key_field in record:
                        self._records[record[key_field]] = record

    def get(self, key: str) -> dict[str, Any] | None:
        """The record filed under ``key``, or ``None``."""
        return self._records.get(key)

    def put(self, record: dict[str, Any]) -> None:
        """File ``record`` under its key and append it to the file."""
        self._records[record[self.key_field]] = record
        if self.path is not None:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def __contains__(self, key: object) -> bool:
        return key in self._records

    def __len__(self) -> int:
        return len(self._records)
