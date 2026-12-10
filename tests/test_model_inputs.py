"""Input validation: sources are checked, never inferred; DOIs are
normalised; verdict frames are validated and screened against the hard
constraints."""
from __future__ import annotations

import pandas as pd
import pytest
from helpers import stack, tiny_input, two_anchor_frames

from setmatch.errors import ConstraintError, ValidationError
from setmatch.model import build_partition_model
from setmatch.model.inputs import (
    normalize_doi,
    prepare_inputs,
    validate_constraint_pairs,
    validate_publications,
    validate_verdicts,
)
from setmatch.types import Pair, Ref


def _pairs(*rows) -> pd.DataFrame:
    return pd.DataFrame(
        list(rows), columns=["profile_id_1", "source_1", "profile_id_2", "source_2"]
    )


# The profiles of the run that the endpoint checks below resolve against.
_XY = {Ref("a", "x1"), Ref("b", "y1")}
_AB = {Ref("a", "a1"), Ref("b", "b1")}


def test_unknown_source_raises_and_names_the_known_ones():
    # A mistyped source ("A") is an error, never a guess.
    with pytest.raises(ValidationError, match=r"unknown source 'A' \(known: \['a', 'b'\]\)"):
        validate_constraint_pairs(
            _pairs(("x1", "A", "y1", "b")), _XY, "must_link"
        )


def test_declared_sources_resolve_by_existence():
    pairs = validate_constraint_pairs(
        _pairs(("x1", "a", "y1", "b")), _XY, "must_link"
    )
    assert pairs == {(("a", "x1"), ("b", "y1"))}


def test_wrong_id_on_declared_source_still_raises_existence_error():
    with pytest.raises(ValidationError, match="does not name a profile"):
        validate_constraint_pairs(
            _pairs(("zz", "a", "y1", "b")), _XY, "must_link"
        )


# ---------------------------------------------------------------------------
# DOI normalisation: in the library, so no caller pre-cleans
# ---------------------------------------------------------------------------
def test_normalize_doi_strips_resolver_prefixes_and_case():
    assert normalize_doi(" 10.1234/ABC.def ") == "10.1234/abc.def"
    assert normalize_doi("https://doi.org/10.1234/AbC") == "10.1234/abc"
    assert normalize_doi("http://doi.org/10.1234/x") == "10.1234/x"
    assert normalize_doi(None) is None


def test_validate_publications_normalises_dois():
    df = pd.DataFrame({
        "publication_id": ["p1", "p2"],
        "source": ["a", "a"],
        "doi": [" https://doi.org/10.1/X ", None],
    })
    out = validate_publications(df)
    assert out["doi"].iloc[0] == "10.1/x"
    assert pd.isna(out["doi"].iloc[1])


# ---------------------------------------------------------------------------
# Cross-frame id-mismatch warnings: one warning with a count
# ---------------------------------------------------------------------------
def test_prepare_inputs_warns_authorships_citing_unknown_publications():
    pubs = pd.DataFrame({"publication_id": ["p1"]})
    auths = pd.DataFrame({
        "publication_id": ["p1", "typo"],
        "profile_id": ["a1", "a2"],
        "name": ["A One", "B Two"],
    })
    with pytest.warns(UserWarning, match="authorships cite 1 publication id"):
        prepare_inputs(*stack(pubs, auths))


def test_input_frames_require_a_source_column():
    """The source is a column of the input frames, never inferred."""
    pubs = pd.DataFrame({"publication_id": ["p1"]})
    auths = pd.DataFrame({"publication_id": ["p1"], "profile_id": ["a1"]})
    with pytest.raises(ValidationError, match="publications is missing.*source"):
        prepare_inputs(pubs, auths.assign(source="a"))
    with pytest.raises(ValidationError, match="authorships is missing.*source"):
        prepare_inputs(pubs.assign(source="a"), auths)


def test_publication_match_within_one_source_is_rejected():
    pubs, auths = stack(
        pd.DataFrame({"publication_id": ["p1", "p2"]}),
        pd.DataFrame({"publication_id": ["p1", "p2"], "profile_id": ["a1", "a2"]}),
    )
    matches = pd.DataFrame({
        "publication_id_1": ["p1"], "source_1": ["a"],
        "publication_id_2": ["p2"], "source_2": ["a"],
    })
    with pytest.raises(ValidationError, match="two different sources"):
        prepare_inputs(pubs, auths, publication_matches=matches)


def test_prepare_inputs_warns_publication_matches_unknown_or_authorless():
    pubs = pd.DataFrame({
        "publication_id": ["p1", "p2"], "doi": ["10.1/a", "10.1/b"],
    })
    auths = pd.DataFrame({
        "publication_id": ["p1"], "profile_id": ["a1"], "name": ["A One"],
    })
    pubs_b = pd.DataFrame({"publication_id": ["q1"], "doi": ["10.1/a"]})
    auths_b = pd.DataFrame({
        "publication_id": ["q1"], "profile_id": ["b1"], "name": ["B One"],
    })
    matches = pd.DataFrame({
        # ok: both publications exist with authorships | unknown id | authorless p2
        "publication_id_1": ["p1", "nope", "p2"],
        "source_1": ["a", "a", "a"],
        "publication_id_2": ["q1", "q1", "q1"],
        "source_2": ["b", "b", "b"],
    })
    with pytest.warns(UserWarning, match="publication_matches has 2 row"):
        prepare_inputs(
            *stack(pubs, auths, pubs_b, auths_b), publication_matches=matches
        )


def test_hard_ground_truth_wins_conflicts():
    knm = pd.DataFrame({
        "profile_id_1": ["a1"], "source_1": ["a"],
        "profile_id_2": ["b1"], "source_2": ["b"],
    })
    ver = pd.DataFrame({
        "profile_id_1": ["a1"], "source_1": ["a"],
        "profile_id_2": ["b1"], "source_2": ["b"],
        "verdict": ["no"], "reliability": [0.95],
    })
    # prepare_inputs is the one screening point: the conflicting verdict is
    # dropped there, with a warning, and never reaches the overlay.
    with pytest.warns(UserWarning, match="conflicts with a must-link pair"):
        prepared = tiny_input(must_link=knm, verdicts=ver)
    assert prepared.verdicts == []
    g = build_partition_model(prepared, verdicts=prepared.verdicts)
    e = Pair.of(Ref("a", "a1"), Ref("b", "b1"))
    # Must-link pairs are constraints, not weights: no verdict trace.
    assert e in g.must_link and e not in g.pair_logit


def test_llm_decisions_validation():
    ok = pd.DataFrame({
        "profile_id_1": ["a1"], "source_1": ["a"],
        "profile_id_2": ["b1"], "source_2": ["b"],
        "verdict": ["yes"], "reliability": [0.9],
    })
    resolved = validate_verdicts(ok, _AB)
    assert len(resolved) == 1
    assert resolved["profile_id_1"].iloc[0] == "a1"
    assert resolved["source_1"].iloc[0] == "a"
    assert resolved["profile_id_2"].iloc[0] == "b1"
    assert resolved["source_2"].iloc[0] == "b"
    with pytest.raises(ValidationError):
        validate_verdicts(ok.assign(verdict="maybe"), _AB)
    with pytest.raises(ValidationError):
        validate_verdicts(ok.assign(reliability=1.0), _AB)
    with pytest.raises(ValidationError):
        validate_verdicts(ok.assign(reliability=0.0), _AB)
    # Each (source, id) endpoint must name an existing profile.
    with pytest.raises(ValidationError):
        validate_verdicts(ok.assign(profile_id_2="ghost"), _AB)
    with pytest.raises(ValidationError):
        validate_verdicts(ok.assign(source_1="b"), _AB)


def test_contradictory_constraints_raise_up_front():
    """A cannot-link pair inside a must-link group is rejected once, in
    ``prepare_inputs``, naming the two profiles — inference never sees
    contradictory constraints."""
    pubs_a, auths_a, pubs_b, auths_b = two_anchor_frames()
    pair = pd.DataFrame({
        "profile_id_1": ["a1"], "source_1": ["a"],
        "profile_id_2": ["b1"], "source_2": ["b"],
    })
    with pytest.raises(ConstraintError) as exc:
        prepare_inputs(
            *stack(pubs_a, auths_a, pubs_b, auths_b),
            must_link=pair, cannot_link=pair,
        )
    assert "a:a1" in str(exc.value) and "b:b1" in str(exc.value)


def _collaboration_frames():
    """Source a: paper BIG signed by p0..p5 (six authors), paper SMALL
    signed by p0 and q.  Source b: paper B signed by r alone."""
    authorships = pd.DataFrame({
        "source": ["a"] * 8 + ["b"],
        "publication_id": ["BIG"] * 6 + ["SMALL", "SMALL", "B"],
        "profile_id": ["p0", "p1", "p2", "p3", "p4", "p5", "p0", "q", "r"],
        "name": ["N0", "N1", "N2", "N3", "N4", "N5", "N0", "Q", "R"],
    })
    publications = pd.DataFrame({
        "source": ["a", "a", "b"], "publication_id": ["BIG", "SMALL", "B"],
    })
    return publications, authorships


def test_a_large_publication_counts_for_the_authors_known_elsewhere():
    """From ``large_publication_authors`` authors on, a publication keeps
    the authors who also sign a smaller one and those the caller names;
    the others are left out of the run, and counted."""
    publications, authorships = _collaboration_frames()
    everyone = prepare_inputs(publications, authorships)
    assert everyone.left_out_profiles == 0 and len(everyone.authorships) == 9

    distinct = pd.DataFrame({"profile_id": ["p3"], "source": ["a"]})
    must = pd.DataFrame({
        "profile_id_1": ["p4"], "source_1": ["a"], "profile_id_2": ["r"], "source_2": ["b"],
    })
    reduced = prepare_inputs(
        publications, authorships, must_link=must, distinct=distinct, large_publication_authors=6
    )
    kept = set(zip(reduced.authorships["publication_id"], reduced.authorships["profile_id"]))
    # p0 signs SMALL too, p3 is named as distinct, p4 in a must-link;
    # p1, p2 and p5 are nobody else's.
    assert kept == {
        ("BIG", "p0"), ("BIG", "p3"), ("BIG", "p4"), ("SMALL", "p0"), ("SMALL", "q"), ("B", "r"),
    }
    assert reduced.left_out_profiles == 3

    # One author short of the limit: not a large publication.
    under = prepare_inputs(publications, authorships, large_publication_authors=7)
    assert under.left_out_profiles == 0


def test_resolve_leaves_the_strangers_of_a_large_publication_out_of_the_results():
    from setmatch import resolve

    publications, authorships = _collaboration_frames()
    out = resolve(publications, authorships, large_publication_authors=6, seed=0)
    assert set(out.partition["profile_id"]) == {"p0", "q", "r"}
    assert out.stats.left_out_profiles == 5
    kept = resolve(publications, authorships, large_publication_authors=None, seed=0)
    assert len(kept.partition) == 8 and kept.stats.left_out_profiles == 0
    with pytest.raises(ValueError, match="large_publication_authors"):
        resolve(publications, authorships, large_publication_authors=1)
