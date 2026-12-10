"""Name normalization: accent folding, umlaut digraphs, and the plain fold.

Locks in the accent-folding fix: the previous implementation fired its
umlaut hack on any combining mark, turning e.g. Sánchez into "saenchez",
and left ł/ø unfolded.  Also covers the NameIndex: variant
ordering, the display fallback, within-source similar pairs, priors.
"""
from __future__ import annotations

import math
import unicodedata

import pandas as pd
import pytest

from setmatch.model.names import (
    _MAX_DF,
    NameIndex,
    NameKind,
    normalize_text,
    tokenize_name,
    weighted_overlap_from_tokens,
)
from setmatch.types import Pair, Ref, short_display_id


def test_normalize_strips_accents_without_digraphs():
    assert normalize_text("Sánchez") == "sanchez"
    assert normalize_text("Gómez") == "gomez"
    assert normalize_text("Dvořák") == "dvorak"
    assert normalize_text("Núñez") == "nunez"
    assert normalize_text("Naïve") == "naive"


def test_normalize_umlaut_digraphs_and_special_letters():
    assert normalize_text("Müller") == "mueller"
    assert normalize_text("Weiß") == "weiss"
    assert normalize_text("Bjørn") == "bjorn"
    assert normalize_text("Łukasz") == "lukasz"
    assert normalize_text("Œuvre") == "oeuvre"


def test_normalize_decomposed_input_equals_precomposed():
    nfd = unicodedata.normalize("NFD", "Müller")
    assert normalize_text(nfd) == normalize_text("Müller") == "mueller"


def test_tokenize_plain_names_unchanged():
    assert tokenize_name("Marie Dupont") == {"marie", "dupont"}
    assert tokenize_name("Ben-Akiva") == {"ben", "akiva"}
    assert tokenize_name("A. Müller") == {"mueller", "muller"}


def test_tokenize_emits_plain_fold_for_umlauts():
    assert tokenize_name("Müller") == {"mueller", "muller"}
    assert tokenize_name("Amalia Muller") == {"amalia", "muller"}


def test_plain_fold_bridges_digraph_and_dropped_umlaut_spellings():
    # "A. Müller" vs "Amalia Muller": the digraph fold alone shares no
    # token ({"mueller"} vs {"amalia", "muller"}); the plain fold does.
    overlap = weighted_overlap_from_tokens(
        tokenize_name("A. Müller"), tokenize_name("Amalia Muller"), {}
    )
    assert overlap > 0.0


# ---------------------------------------------------------------------------
# NameIndex
# ---------------------------------------------------------------------------
def _authorships(rows):
    return pd.DataFrame(rows, columns=["source", "profile_id", "name"])


def test_name_index_from_authorships_orders_most_frequent_first():
    auth = _authorships([
        ("a", "x1", "Dupont, M."),
        ("a", "x1", "Marie Dupont"),
        ("a", "x1", "Dupont, M."),  # 2x -> first
        ("a", "x2", "Zuber, C."),
        ("a", "x2", "Antille, C."),    # tie 1x: name ascending
    ])
    idx = NameIndex.from_authorships(auth)
    assert idx.variants(Ref("a", "x1")) == ["Dupont, M.", "Marie Dupont"]
    assert idx.variants(Ref("a", "x2")) == ["Antille, C.", "Zuber, C."]
    # tokens are the union over every variant (the discovery
    # channel); one-letter tokens dropped
    assert idx.tokens(Ref("a", "x1")) == frozenset({"dupont", "marie"})


def test_name_index_display_falls_back_to_short_id():
    auth = _authorships([("a", "x1", "Dupont, M.")])
    idx = NameIndex.from_authorships(auth)
    assert idx.display(Ref("a", "x1")) == "Dupont, M."
    assert idx.display(Ref("a", "unnamed")) == short_display_id("unnamed")


def test_name_index_similar_pairs_are_within_source_only():
    auth = _authorships([
        ("a", "x1", "Marie Dupont"),
        ("b", "y1", "Marie Dupont"),  # same name, other source
        ("a", "x2", "Marie Dupont"),  # same name, same source
        ("a", "x3", "Nova Larsen"),       # no shared token with x1
    ])
    idx = NameIndex.from_authorships(auth)
    pairs = idx.similar_pairs(threshold=0.5)
    assert Pair.of(Ref("a", "x1"), Ref("a", "x2")) in pairs
    assert Pair.of(Ref("a", "x1"), Ref("b", "y1")) not in pairs
    assert Pair.of(Ref("a", "x1"), Ref("a", "x3")) not in pairs


def test_name_index_similar_pairs_skip_tokens_over_df_cap():
    """A token shared by more than ``_MAX_DF`` profiles is skipped as a
    discovery channel: enumerating its posting list is quadratic
    and its IDF floor cannot carry a >= threshold overlap on its own."""
    auth = _authorships(
        [("a", f"p{i}", "Marie Claire") for i in range(_MAX_DF + 1)]
        + [("a", "z1", "Marie Dupont")]
    )
    idx = NameIndex.from_authorships(auth)
    # "marie" and "claire" are each shared by _MAX_DF + 1 profiles —
    # capped, so nothing is scored, identical names included.
    assert idx.similar_pairs(threshold=0.5) == set()


def test_name_index_similar_pairs_cap_keeps_tokens_at_cap():
    """The cap is inclusive: exactly ``_MAX_DF`` sharers still discover."""
    auth = _authorships(
        [("a", f"p{i}", "Marie Claire") for i in range(_MAX_DF)]
    )
    idx = NameIndex.from_authorships(auth)
    pairs = idx.similar_pairs(threshold=0.5)
    assert Pair.of(Ref("a", "p0"), Ref("a", "p1")) in pairs


def test_name_match_gives_the_kind_of_match():
    """What kind of name match a pair is: the words its names share and
    how their initials relate.  The overlap ignores initials — two Chens
    score the same whatever theirs are — so the kind is what tells the
    matching initials from the clashing ones."""
    names = [
        "Chen, G.", "Chen, H. Y.", "G. Chen", "Chen, H.", "Chen, Wei", "Wei Chen",
        "Papadakis, N.", "Papadakis, Nikolas", "Schröder, Rico", "Schroeder, R.",
        "Nova Larsen",
    ]
    idx = NameIndex.from_authorships(
        _authorships([("a", f"x{i}", name) for i, name in enumerate(names)])
    )
    ref = {name: Ref("a", f"x{i}") for i, name in enumerate(names)}

    def kind(name_1, name_2):
        return idx.match(ref[name_1], ref[name_2])[1]

    chen = frozenset({"chen"})
    assert kind("Chen, G.", "Chen, H. Y.") == NameKind(chen, "clash")
    assert kind("Chen, G.", "G. Chen") == NameKind(chen, "agree")
    assert kind("Chen, H.", "Chen, H. Y.") == NameKind(chen, "partial")
    # A full given name meets its initial; "Wei" on both sides is shared.
    assert kind("Chen, Wei", "Wei Chen") == NameKind(frozenset({"chen", "wei"}), "none")
    assert kind("Chen, Wei", "Chen, G.") == NameKind(chen, "clash")
    assert kind("Papadakis, N.", "Papadakis, Nikolas").initials == "agree"
    # The two spellings of an umlaut word are one word, not a stray letter.
    assert kind("Schröder, Rico", "Schroeder, R.").initials == "agree"

    x_g, x_hy = ref["Chen, G."], ref["Chen, H. Y."]
    assert idx.match(x_g, x_hy)[0] == idx.overlap(x_g, x_hy) == idx.overlap(x_g, ref["G. Chen"])
    assert idx.match(x_g, ref["Nova Larsen"]) == (0.0, None)


def test_name_index_lift_none_without_shared_tokens():
    auth = _authorships([
        ("a", "x1", "Marie Dupont"),
        ("a", "x2", "Marie Dupont"),
        ("a", "x3", "Nova Larsen"),
    ])
    idx = NameIndex.from_authorships(auth)
    lift = idx.lift(Ref("a", "x1"), Ref("a", "x2"), reliability=0.99)
    assert lift is not None and lift > 0.0
    assert idx.lift(Ref("a", "x1"), Ref("a", "x3"), reliability=0.99) is None


def test_name_lift_scales_with_reliability():
    """Identical names lift by logit(reliability); 0.5 carries no weight
    and below 0.5 similar names count against — the same scale as the
    other evidence reliabilities."""
    auth = _authorships([
        ("a", "x1", "Marie Dupont"),
        ("a", "x2", "Marie Dupont"),
    ])
    idx = NameIndex.from_authorships(auth)
    x1, x2 = Ref("a", "x1"), Ref("a", "x2")
    assert idx.lift(x1, x2, reliability=0.9) == pytest.approx(math.log(0.9 / 0.1))
    assert idx.lift(x1, x2, reliability=0.5) == pytest.approx(0.0)
    assert idx.lift(x1, x2, reliability=0.2) < 0.0


# ---------------------------------------------------------------------------
# Max similarity over all name variants
# ---------------------------------------------------------------------------
def test_similarity_max_meets_on_full_name_variants():
    """The motivating case: an initial-form primary meets a full-name
    profile only through the full-name secondary variant — the score
    reaches 1.0 where primary-vs-primary stayed deflated."""
    auth = _authorships([
        ("a", "x1", "Dupont, M."),
        ("a", "x1", "Marie Dupont"),
        ("a", "x2", "Marie Dupont"),
        ("a", "x3", "Nova Larsen"),
    ])
    idx = NameIndex.from_authorships(auth)
    assert idx.overlap(Ref("a", "x1"), Ref("a", "x2")) == 1.0
    assert idx.lift(Ref("a", "x1"), Ref("a", "x2"), reliability=0.99) == pytest.approx(
        math.log(0.99 / 0.01)
    )
    assert idx.overlap(Ref("a", "x1"), Ref("a", "x3")) == 0.0


def test_similarity_max_ignores_noisy_variant():
    """Max is taken per spelling pair: a variant with unrelated tokens
    neither deflates the best pair's score (a union denominator would)
    nor mixes into the intersection.  Both indexes share one injected IDF
    map so the comparison isolates the scoring, not the IDF derivation."""
    idf = {"smith": 2.0, "john": 1.0, "jack": 1.0, "gonzalez": 3.0, "maria": 3.0}
    idx = NameIndex({
        Ref("a", "x1"): ["Smith, John", "Gonzalez, Maria"],
        Ref("a", "x2"): ["Jack Smith"],
    }, dict(idf))
    clean = NameIndex({
        Ref("a", "x1"): ["Smith, John"],
        Ref("a", "x2"): ["Jack Smith"],
    }, dict(idf))
    assert clean.overlap(Ref("a", "x1"), Ref("a", "x2")) > 0.0
    assert idx.overlap(Ref("a", "x1"), Ref("a", "x2")) == (
        clean.overlap(Ref("a", "x1"), Ref("a", "x2"))
    )


def test_pair_discovery_through_secondary_variant():
    """Discovery indexes the union of tokens: a pair sharing a token only
    in a non-primary variant is found and scored at that variant pair."""
    auth = _authorships([
        ("a", "x1", "Dupont, Marie"),
        ("a", "x1", "Klaus Zimmermann"),  # shares nothing with the primary
        ("a", "x2", "Klaus Zimmermann"),
    ])
    idx = NameIndex.from_authorships(auth)
    pairs = idx.similar_pairs(threshold=0.5)
    assert Pair.of(Ref("a", "x1"), Ref("a", "x2")) in pairs
