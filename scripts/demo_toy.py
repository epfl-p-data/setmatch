"""Toy example: iterative unfolding of author matches across two sources.

This demo also adds a duplicate-author scenario: author ``F`` of source
``a`` appears to correspond to two different author IDs of source ``b``,
``17`` and ``23``.
"""

from __future__ import annotations

from dataclasses import asdict

import pandas as pd

import setmatch as sm


def main() -> None:
    publications_a = pd.DataFrame(
        {
            "publication_id": ["P1", "P2", "P3", "P4", "P5", "P6", "P7"],
            "doi": ["10.1", "10.2", "10.3", "10.4", "10.5", "10.6", "10.7"],
        }
    )
    publications_b = pd.DataFrame(
        {
            "publication_id": ["Q1", "Q2", "Q3", "Q4", "Q5", "Q6", "Q7"],
            "doi": ["10.1", "10.2", "10.3", "10.4", "10.5", "10.6", "10.7"],
        }
    )

    authorships_a = pd.DataFrame(
        {
            "publication_id": [
                "P1", "P1", "P1",
                "P2", "P2",
                "P3", "P3",
                "P4", "P4",
                "P5", "P5", "P5",
                "P6", "P6",
                "P7", "P7",
            ],
            "profile_id": [
                "A", "B", "C",
                "A", "B",
                "C", "D",
                "A", "D",
                "B", "D", "E",
                "A", "F",
                "A", "F",
            ],
        }
    )
    authorships_b = pd.DataFrame(
        {
            "publication_id": [
                "Q1", "Q1", "Q1",
                "Q2", "Q2",
                "Q3", "Q3",
                "Q4", "Q4",
                "Q5", "Q5",
                "Q6", "Q6",
                "Q7", "Q7",
            ],
            "profile_id": [
                "1", "2", "3",
                "1", "3",
                "2", "4",
                "3", "4",
                "1", "4",
                "3", "17",
                "3", "23",
            ],
        }
    )

    # resolve takes every source in two long frames, told apart by a
    # ``source`` column; the labels are free.
    publications = pd.concat(
        [publications_a.assign(source="a"), publications_b.assign(source="b")],
        ignore_index=True,
    )
    authorships = pd.concat(
        [authorships_a.assign(source="a"), authorships_b.assign(source="b")],
        ignore_index=True,
    )

    out = sm.resolve(
        publications,
        authorships,
        match_reliability=0.95,
        max_rounds=1,
        seed=42,
    )

    print("=== Pair probabilities ===")
    print(out.pair_probabilities.to_string(index=False))
    print()
    print("=== Block probabilities ===")
    print(out.block_probabilities.to_string(index=False))
    print()
    print("=== Partition ===")
    print(out.partition.to_string(index=False))
    print()
    print("=== Stats ===")
    for key, value in asdict(out.stats).items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
