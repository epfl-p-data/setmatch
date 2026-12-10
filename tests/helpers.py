"""Small input builders shared by several test files."""
from __future__ import annotations

import pandas as pd

from setmatch.model import prepare_inputs


def stack(*frames: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-source frames -> the two long input frames of ``resolve``.

    ``frames`` alternates publications and authorships, one pair per
    source: ``stack(pubs_a, auths_a, pubs_b, auths_b)``.  The sources are
    labelled ``"a"``, ``"b"``, ``"c"``, ... in that order, so a fixture
    can describe each source on its own and the label stays positional.
    A source with no authorships is left out (its label is still
    consumed), unless every source is empty.
    """
    assert len(frames) % 2 == 0, "pass (publications, authorships) per source"
    labelled = [
        (frames[i].assign(source=label), frames[i + 1].assign(source=label))
        for label, i in zip("abcdefgh", range(0, len(frames), 2))
    ]
    kept = [(pubs, auths) for pubs, auths in labelled if not auths.empty] or labelled[:1]
    return (
        pd.concat([pubs for pubs, _ in kept], ignore_index=True),
        pd.concat([auths for _, auths in kept], ignore_index=True),
    )


def with_coauthor(
    authorships: pd.DataFrame,
    publication_ids=None,
    profile_id: str = "z",
    name: str = "Quux Corge",
) -> pd.DataFrame:
    """``authorships`` plus one more author on each of ``publication_ids``
    (default: every publication).

    Two profiles of one source that share a name and nothing else get no
    weight from the name; a co-author in common is the simplest thing to
    share.  Fixtures about something other than that rule use this to
    give their same-name profiles a context.
    """
    if publication_ids is None:
        publication_ids = list(dict.fromkeys(authorships["publication_id"]))
    extra = pd.DataFrame({
        "publication_id": list(publication_ids), "profile_id": profile_id, "name": name,
    })
    return pd.concat([authorships, extra], ignore_index=True)


def toy_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    """The input frames of ``scripts/demo_toy.py``: seven matched
    publications over six profiles a side, no names — who is who must
    come from the author sets alone, and the competing answers are
    different pairings of the same people.  One component, above the
    default ``exact_max_nodes``, so it is sampled."""

    def authorships(rows):
        return pd.DataFrame(rows, columns=["publication_id", "profile_id"])

    dois = [f"10.{i}" for i in range(1, 8)]
    return stack(
        pd.DataFrame({"publication_id": [f"P{i}" for i in range(1, 8)], "doi": dois}),
        authorships([
            ("P1", "A"), ("P1", "B"), ("P1", "C"), ("P2", "A"), ("P2", "B"),
            ("P3", "C"), ("P3", "D"), ("P4", "A"), ("P4", "D"),
            ("P5", "B"), ("P5", "D"), ("P5", "E"), ("P6", "A"), ("P6", "F"),
            ("P7", "A"), ("P7", "F"),
        ]),
        pd.DataFrame({"publication_id": [f"Q{i}" for i in range(1, 8)], "doi": dois}),
        authorships([
            ("Q1", "1"), ("Q1", "2"), ("Q1", "3"), ("Q2", "1"), ("Q2", "3"),
            ("Q3", "2"), ("Q3", "4"), ("Q4", "3"), ("Q4", "4"),
            ("Q5", "1"), ("Q5", "4"), ("Q6", "3"), ("Q6", "17"),
            ("Q7", "3"), ("Q7", "23"),
        ]),
    )


def chained_frames(n: int = 12, step: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A ring of ``n`` matched two-author publications, no names:
    publication i is by ``a_i``, ``a_{i+1}`` in one source and ``b_i``,
    ``b_{i+step}`` in the other.  One sparse sampled component in which a
    profile's few neighbours sit far apart in profile order — the shape
    where the order of a set of them depends on how it was built."""
    ids = range(n)
    rows_a = [(f"P{i:02d}", f"a{j % n:02d}") for i in ids for j in (i, i + 1)]
    rows_b = [(f"Q{i:02d}", f"b{j % n:02d}") for i in ids for j in (i, i + step)]
    dois = [f"10.{i}" for i in ids]
    columns = ["publication_id", "profile_id"]
    return stack(
        pd.DataFrame({"publication_id": [f"P{i:02d}" for i in ids], "doi": dois}),
        pd.DataFrame(rows_a, columns=columns),
        pd.DataFrame({"publication_id": [f"Q{i:02d}" for i in ids], "doi": dois}),
        pd.DataFrame(rows_b, columns=columns),
    )


def tiny_input(must_link=None, verdicts=None):
    return prepare_inputs(
        *stack(
            pd.DataFrame({"publication_id": ["P1"], "doi": ["10.1/x"]}),
            pd.DataFrame(
                {"publication_id": ["P1"], "profile_id": ["a1"], "name": ["A One"]}
            ),
            pd.DataFrame({"publication_id": ["Q1"], "doi": ["10.1/x"]}),
            pd.DataFrame(
                {"publication_id": ["Q1"], "profile_id": ["b1"], "name": ["B One"]}
            ),
        ),
        must_link=must_link,
        verdicts=verdicts,
    )


def tiny_input_no_match():
    """Like tiny_input but with distinct DOIs and disjoint names: no
    publication match and no name evidence, so a1~b1 is not an
    edge and carries no prior — a verdict's weight is readable off
    ``pair_logit`` exactly."""
    return prepare_inputs(
        *stack(
            pd.DataFrame({"publication_id": ["P1"], "doi": ["10.1/x"]}),
            pd.DataFrame(
                {"publication_id": ["P1"], "profile_id": ["a1"], "name": ["Ann One"]}
            ),
            pd.DataFrame({"publication_id": ["Q1"], "doi": ["10.1/y"]}),
            pd.DataFrame(
                {"publication_id": ["Q1"], "profile_id": ["b1"], "name": ["Bob Two"]}
            ),
        )
    )


def two_node_verdicts(verdicts, reliabilities):
    return pd.DataFrame({
        "profile_id_1": ["a1"] * len(verdicts), "source_1": ["a"] * len(verdicts),
        "profile_id_2": ["b1"] * len(verdicts), "source_2": ["b"] * len(verdicts),
        "verdict": verdicts, "reliability": reliabilities,
    })


def two_anchor_frames():
    """Per-source frames (pass through :func:`stack`): two disjoint 1x1
    DOI anchors, (a1, b1) and (a2, b2)."""
    return (
        pd.DataFrame({"publication_id": ["P1", "P2"], "doi": ["10.1/x", "10.1/y"]}),
        pd.DataFrame({
            "publication_id": ["P1", "P2"], "profile_id": ["a1", "a2"],
            "name": ["Ann One", "Bob Two"],
        }),
        pd.DataFrame({"publication_id": ["Q1", "Q2"], "doi": ["10.1/x", "10.1/y"]}),
        pd.DataFrame({
            "publication_id": ["Q1", "Q2"], "profile_id": ["b1", "b2"],
            "name": ["A. One", "B. Two"],
        }),
    )


def two_anchor_input():
    return prepare_inputs(*stack(*two_anchor_frames()))
