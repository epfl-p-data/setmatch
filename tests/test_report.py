"""The output frames built by ``setmatch.report``."""
from __future__ import annotations

import pandas as pd
from helpers import stack

from setmatch.model import NameIndex, build_partition_model, prepare_inputs
from setmatch.model.inputs import verdicts_from_frame
from setmatch.report import review_pairs_frame, review_unlinked_authors_frame
from setmatch.types import Pair, Ref


def _matched_paper(names_a: list[str], names_b: list[str]):
    """One paper present in sources a and b, with the given author names."""
    pubs = pd.DataFrame({"publication_id": ["P"], "doi": ["10.1/x"]})

    def authors(prefix: str, names: list[str]) -> pd.DataFrame:
        return pd.DataFrame({
            "publication_id": ["P"] * len(names),
            "profile_id": [f"{prefix}{i}" for i in range(len(names))],
            "name": names,
        })

    inputs = prepare_inputs(*stack(pubs, authors("a", names_a), pubs, authors("b", names_b)))
    model = build_partition_model(inputs)
    return model, {ref: inputs.names.display(ref) for ref in model.nodes}


def test_unlinked_authors_lists_the_blind_spot_of_a_match():
    """An author with no name counterpart gets no edge from a match; the
    frame names that author and the publication pair, so a person can
    check and add a must_link."""
    n = 11
    surnames = [f"Surname{chr(97 + i) * 3}" for i in range(n)]
    model, display = _matched_paper(
        [f"Given {s}" for s in surnames] + ["Zed Quill"],
        [f"G. {s}" for s in surnames],
    )
    frame = review_unlinked_authors_frame(model, display)
    assert frame.to_dict("records") == [{
        "profile_id": f"a{n}",
        "source": "a",
        "name": "Zed Quill",
        "publication_id": "P",
        "matched_publication_id": "P",
        "matched_source": "b",
        "matched_authors": n,
    }]


def test_unlinked_authors_covers_small_matches_too():
    """In a two-author match as in a long one: the two authors with no
    name counterpart are listed, one row each."""
    model, display = _matched_paper(["Ann Baker", "Zed Quill"], ["A. Baker", "Yan Xu"])
    frame = review_unlinked_authors_frame(model, display)
    assert sorted(frame["name"]) == ["Yan Xu", "Zed Quill"]
    assert list(frame.columns) == [
        "profile_id", "source", "name", "publication_id",
        "matched_publication_id", "matched_source", "matched_authors",
    ]


def test_review_pairs_exclude_hard_pairs_and_yes_verdicts():
    """The review list keeps genuine model/judge disagreements only: hard
    constraints (must_link | cannot_link) and "yes"-verdict pairs are
    settled; a "different" verdict under high P stays listed."""
    probs = {
        Pair.of(Ref("a", "x1"), Ref("b", "y1")): 0.99,  # hard-constraint pair
        Pair.of(Ref("a", "x2"), Ref("b", "y2")): 0.99,  # "no" verdict: stays listed
        Pair.of(Ref("a", "x3"), Ref("b", "y3")): 0.99,  # "yes" verdict: resolved
    }
    names = {
        Ref("a", "x1"): ["Alpha One"], Ref("a", "x2"): ["Beta Two"],
        Ref("a", "x3"): ["Gamma Three"],
        Ref("b", "y1"): ["Delta Four"], Ref("b", "y2"): ["Epsilon Five"],
        Ref("b", "y3"): ["Zeta Six"],
    }
    idf = {t: 3.0 for t in (
        "alpha", "one", "beta", "two", "gamma", "three",
        "delta", "four", "epsilon", "five", "zeta", "six",
    )}
    verdicts = pd.DataFrame({
        "profile_id_1": ["x2", "x3"], "source_1": ["a", "a"],
        "profile_id_2": ["y2", "y3"], "source_2": ["b", "b"],
        "verdict": ["no", "yes"], "reliability": [0.95, 0.95],
    })
    hard = {
        Pair.of(Ref("a", "x1"), Ref("b", "y1")),
        Pair.of(Ref("a", "x9"), Ref("b", "y9")),  # off-table cannot-link
    }
    review = review_pairs_frame(
        probs,
        NameIndex(names, idf),
        0.5,
        0.5,
        verdicts_from_frame(verdicts),
        hard_pairs=hard,
    )
    keys = {tuple(sorted((r.profile_id_1, r.profile_id_2))) for r in review.itertuples()}
    assert tuple(sorted(("x1", "y1"))) not in keys  # hard pair never listed
    assert tuple(sorted(("x2", "y2"))) in keys      # model/judge disagreement
    assert tuple(sorted(("x3", "y3"))) not in keys  # resolved by "yes"
