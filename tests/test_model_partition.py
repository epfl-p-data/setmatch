"""The partition model: prior assembly (structural base + name lift),
co-occurrence weights, and the verdict overlay (``with_verdicts``)."""
from __future__ import annotations

import math

import pandas as pd
import pytest
from helpers import (
    stack,
    tiny_input,
    tiny_input_no_match,
    two_node_verdicts,
    with_coauthor,
)

from setmatch.config import (
    InferenceConfig,
    ModelConfig,
)
from setmatch.errors import ConstraintError, ValidationError
from setmatch.inference import infer_posterior
from setmatch.model import (
    MatchFactor,
    NameIndex,
    build_partition_basis,
    build_partition_model,
    prepare_inputs,
)
from setmatch.model.evidence import compute_priors
from setmatch.model.inputs import Verdict, verdicts_from_frame
from setmatch.model.names import NameKind, overlap_to_lift
from setmatch.types import Pair, Ref


def test_a_name_alone_is_an_edge_without_weight():
    """Two profiles of one source with the same name are an edge.  The
    name weighs in only if they have something else in common — a
    co-author, or a counterpart through a matched publication; otherwise
    the pair stays at its base: possible, askable, not merged on the
    name."""
    def basis(authorships, dois=(None, None)):
        return build_partition_basis(prepare_inputs(*stack(
            pd.DataFrame({"publication_id": ["P1", "P2"], "doi": list(dois)}), authorships,
            pd.DataFrame({"publication_id": ["Q1", "Q2"], "doi": ["10.1/x", "10.1/y"]}),
            pd.DataFrame({
                "publication_id": ["Q1", "Q2"], "profile_id": ["c", "c"],
                "name": ["C. Barnes", "C. Barnes"],
            }),
        )))

    two_barnes = pd.DataFrame({
        "publication_id": ["P1", "P2"], "profile_id": ["u1", "u2"],
        "name": ["Barnes, C.", "Barnes, M."],
    })
    pair = Pair.of(Ref("a", "u1"), Ref("a", "u2"))

    nothing = basis(two_barnes)
    assert pair in nothing.edges
    assert pair not in nothing.name_lift
    assert nothing.with_verdicts().pair_logit[pair] == pytest.approx(nothing.base_logit[pair])
    # It still has a kind, so a verdict on it informs the name — but
    # there is no lift of its own for the answers to adjust.
    assert nothing.name_evidence[pair][1] == NameKind(frozenset({"barnes"}), "clash")
    assert nothing.learned_name_lifts([Verdict(pair, False, 0.95)]) == {}

    coauthor = basis(with_coauthor(two_barnes))
    assert coauthor.name_lift[pair] > 0.0

    # Both papers matched to papers of the same profile in the other source.
    counterpart = basis(two_barnes, dois=("10.1/x", "10.1/y"))
    assert counterpart.name_lift[pair] > 0.0


def _surname_input():
    """One source: five profiles called Chen with different initials, two
    called Papadakis, a second spelling of the first Chen; one
    publication each, all with the same co-author."""
    names = [
        "Chen, A.", "Chen, B.", "Chen, C.", "Chen, D.", "Chen, E.",
        "Papadakis, N.", "Papadakis, Nikolas", "A. Chen",
    ]
    ids = [f"u{i}" for i in range(len(names))]
    return prepare_inputs(*stack(
        pd.DataFrame({"publication_id": [f"P{i}" for i in ids]}),
        with_coauthor(pd.DataFrame({
            "publication_id": [f"P{i}" for i in ids], "profile_id": ids, "name": names,
        })),
    ))


def _verdict(i, j, same):
    return Verdict(Pair.of(Ref("a", f"u{i}"), Ref("a", f"u{j}")), same, 0.95)


def test_answers_on_a_name_reweigh_the_pairs_not_asked():
    """The judge's answers on one kind of name match — the same shared
    words, initials relating the same way — set how much that kind is
    worth for the rest of its pairs: averaged with the assumed
    reliability, counted as ``name_reliability_strength`` answers."""
    basis = build_partition_basis(_surname_input())  # 0.99, worth 5 answers
    asked = Pair.of(Ref("a", "u0"), Ref("a", "u1"))
    unasked = Pair.of(Ref("a", "u3"), Ref("a", "u4"))
    other_name = Pair.of(Ref("a", "u5"), Ref("a", "u6"))
    same_initials = Pair.of(Ref("a", "u0"), Ref("a", "u7"))  # Chen, A. ~ A. Chen
    overlap, kind = basis.name_evidence[unasked]
    assert kind == NameKind(frozenset({"chen"}), "clash")
    assert basis.name_evidence[same_initials][1] == NameKind(frozenset({"chen"}), "agree")
    assert basis.learned_name_lifts([]) == {}

    one_no = [_verdict(0, 1, False)]
    learned = basis.learned_name_lifts(one_no)
    assert learned[unasked] == pytest.approx(
        overlap_to_lift(overlap, (5 * 0.99 + 0) / (5 + 1))
    )
    assert other_name not in learned  # "papadakis" has no answers
    # Nor have the Chens whose initials agree: "different" on clashing
    # initials says nothing of them.
    assert same_initials not in learned
    model = basis.with_verdicts(one_no)
    assert model.pair_logit[unasked] == pytest.approx(
        basis.base_logit[unasked] + learned[unasked]
    )
    # The asked pair keeps its verdict in place of any lift.
    assert model.pair_logit[asked] == pytest.approx(
        basis.base_logit[asked] - math.log(0.95 / 0.05)
    )
    # A "same" answer pulls the other way.
    mixed = basis.learned_name_lifts(one_no + [_verdict(0, 2, True)])
    assert mixed[unasked] == pytest.approx(
        overlap_to_lift(overlap, (5 * 0.99 + 1) / (5 + 2))
    )
    assert mixed[unasked] > learned[unasked]


def test_a_name_can_lose_its_weight_but_never_counts_against():
    """Enough "different" answers and sharing the name counts for
    nothing: the pairs not asked fall back on their base.  More of them
    change nothing further — the judge's answers withdraw an assumption,
    they do not turn a shared name into evidence of two people."""
    basis = build_partition_basis(_surname_input())
    unasked = Pair.of(Ref("a", "u3"), Ref("a", "u4"))
    five_no = [_verdict(0, j, False) for j in (1, 2, 3, 4)] + [_verdict(1, 2, False)]
    assert basis.learned_name_lifts(five_no)[unasked] == pytest.approx(0.0, abs=0.05)
    seven_no = five_no + [_verdict(1, 3, False), _verdict(1, 4, False)]
    model = basis.with_verdicts(seven_no)
    assert basis.learned_name_lifts(seven_no)[unasked] == 0.0
    assert model.pair_logit[unasked] == pytest.approx(basis.base_logit[unasked])
    assert unasked in model.edges  # the possibility stays
    # The same person under two spellings keeps the full weight of a match.
    same_initials = Pair.of(Ref("a", "u0"), Ref("a", "u7"))
    assert model.pair_logit[same_initials] == pytest.approx(
        basis.base_logit[same_initials] + basis.name_lift[same_initials]
    )

    # The assumption can be made immovable.
    stubborn = build_partition_basis(
        _surname_input(), ModelConfig(name_reliability_strength=1e9)
    )
    assert stubborn.learned_name_lifts(seven_no)[unasked] == pytest.approx(
        stubborn.name_lift[unasked]
    )


def test_answers_on_clashing_initials_speak_for_every_word():
    """Clashing initials are the same weak evidence whatever the word
    shared: the answers on the Chens set where the Diazes with clashing
    initials start, asked about or not.  The Diazes whose initials agree
    are left at the assumption."""
    names = ["Chen, A.", "Chen, B.", "Chen, C.", "Chen, D.", "Diaz, E.", "Diaz, F.", "E. Diaz"]
    ids = [f"u{i}" for i in range(len(names))]
    basis = build_partition_basis(prepare_inputs(*stack(
        pd.DataFrame({"publication_id": [f"P{i}" for i in ids]}),
        with_coauthor(pd.DataFrame({
            "publication_id": [f"P{i}" for i in ids], "profile_id": ids, "name": names,
        })),
    )))
    chens = Pair.of(Ref("a", "u2"), Ref("a", "u3"))
    diaz_clash = Pair.of(Ref("a", "u4"), Ref("a", "u5"))
    diaz_agree = Pair.of(Ref("a", "u4"), Ref("a", "u6"))
    assert basis.name_evidence[diaz_clash][1] == NameKind(frozenset({"diaz"}), "clash")
    assert basis.name_evidence[diaz_agree][1] == NameKind(frozenset({"diaz"}), "agree")

    four_no = [_verdict(0, 1, False), _verdict(0, 2, False), _verdict(0, 3, False),
               _verdict(1, 2, False)]
    learned = basis.learned_name_lifts(four_no)
    from_chens = (5 * 0.99 + 0) / (5 + 4)  # the assumption, and four "different"
    # The Chens, as before: their own answers, counted once.
    chen_overlap = basis.name_evidence[chens][0]
    assert learned[chens] == pytest.approx(overlap_to_lift(chen_overlap, from_chens))
    # The Diazes with clashing initials, never asked about: the same.
    overlap = basis.name_evidence[diaz_clash][0]
    assert learned[diaz_clash] == pytest.approx(overlap_to_lift(overlap, from_chens))
    assert learned[diaz_clash] < basis.name_lift[diaz_clash]
    # The Diazes whose initials agree keep the full weight of a match.
    assert diaz_agree not in learned

    # An answer on the Diazes is averaged with where they start.
    with_yes = basis.learned_name_lifts(four_no + [_verdict(4, 5, True)])
    assert with_yes[diaz_clash] == pytest.approx(
        overlap_to_lift(overlap, (5 * from_chens + 1) / (5 + 1))
    )
    # And never below "counts for nothing".
    many_no = four_no + [_verdict(1, 3, False), _verdict(2, 3, False)]
    assert basis.learned_name_lifts(many_no)[diaz_clash] == 0.0


def test_yes_verdict_on_non_edge_creates_the_edge():
    ver = pd.DataFrame({
        "profile_id_1": ["a1"], "source_1": ["a"],
        "profile_id_2": ["b1"], "source_2": ["b"],
        "verdict": ["yes"], "reliability": [0.95],
    })
    g = build_partition_model(
        tiny_input_no_match(), verdicts=verdicts_from_frame(ver)
    )
    e = Pair.of(Ref("a", "a1"), Ref("b", "b1"))
    # The verdict creates the edge: its weight is the default
    # structural base plus the verdict log-odds.
    assert e in g.edges
    assert g.pair_logit[e] == pytest.approx(
        math.log(0.3 / 0.7) + math.log(0.95 / 0.05)
    )


def test_prior_adds_name_term_to_structural_base():
    """logit(prior) = logit(structural) + logit(name term) — name
    evidence lifts the structural base instead of replacing it, and the
    basis keeps the two channels apart.  A 1-v-1 DOI match (nothing
    competes, so a neutral base) with shared name tokens."""
    pubs_a = pd.DataFrame({"publication_id": ["P1"], "doi": ["10.1/x"]})
    auths_a = pd.DataFrame(
        {"publication_id": ["P1"], "profile_id": ["a1"], "name": ["Zhou Wei"]}
    )
    pubs_b = pd.DataFrame({"publication_id": ["Q1"], "doi": ["10.1/x"]})
    auths_b = pd.DataFrame(
        {"publication_id": ["Q1"], "profile_id": ["b1"], "name": ["Z. Zhou"]}
    )
    prepared = prepare_inputs(*stack(pubs_a, auths_a, pubs_b, auths_b))
    basis = build_partition_basis(prepared)
    e = Pair.of(Ref("a", "a1"), Ref("b", "b1"))
    overlap = prepared.names.overlap(e.p, e.q)
    assert 0.0 < overlap < 1.0  # the fixture shares the token "zhou"
    # The lift formula, spelled out at the default name_reliability 0.99.
    name_p = 0.5 + (0.99 - 0.5) * overlap ** 0.25
    assert basis.base_logit[e] == pytest.approx(0.0)
    assert basis.name_lift[e] == pytest.approx(math.log(name_p / (1 - name_p)))
    assert basis.with_verdicts().pair_logit[e] == pytest.approx(
        basis.base_logit[e] + basis.name_lift[e]
    )


@pytest.mark.parametrize(
    ("n", "m", "expected"),
    [
        (1, 1, 0.0),                # nothing competes: neutral, not logit(r)
        (1, 2, 0.0),                # 1/max = 1/2
        (2, 2, 0.0),
        (3, 3, math.log(1 / 2)),    # logit(1/3)
        (2, 5, math.log(1 / 4)),    # logit(1/5)
    ],
)
def test_structural_base_penalises_competition_and_never_rewards(n, m, expected):
    """The base of a matched pair is logit(min(1/max(n, m), 1/2)): how
    many pairs compete inside the match.  It never exceeds neutral and
    does not depend on the match's reliability — trusting the match is
    the factor's job, so a 1-v-1 match is not counted twice."""
    authors_1 = {Ref("a", f"a{i}") for i in range(n)}
    authors_2 = {Ref("b", f"b{i}") for i in range(m)}
    for reliability in (0.95, 0.6):
        factor = MatchFactor(
            Ref("a", "P"), Ref("b", "Q"), authors_1, authors_2, reliability, "doi_exact"
        )
        base_logit, name_lift = compute_priors(
            factor.edges(), [factor], NameIndex({}), set(), ModelConfig()
        )
        assert name_lift == {}
        assert set(base_logit) == factor.edges()
        assert all(base == pytest.approx(expected) for base in base_logit.values())


def test_lone_one_to_one_match_gives_exactly_its_reliability():
    """A 1-v-1 match with no other evidence: the pair's probability is
    the match reliability, counted once (it used to enter twice, as base
    and as factor, giving 0.997 at 0.95)."""
    e = Pair.of(Ref("a", "a1"), Ref("b", "b1"))
    for reliability in (0.95, 0.8):
        config = ModelConfig(name_reliability=0.5, match_reliability=reliability)
        posterior = infer_posterior(build_partition_model(tiny_input(), config))
        assert posterior.pair_probability(e) == pytest.approx(reliability)


def test_prior_without_name_evidence_is_the_base_alone():
    """No name, no name term: a 2-v-2 match of authors without names
    links every cross pair, and its structural log-odds are exactly 0
    (1/max(2, 2) = 0.5).  A co-occurrence pair is not an edge — it
    carries no prior and no static weight; its negative evidence is
    merged per component."""
    pubs_a = pd.DataFrame({"publication_id": ["P1"], "doi": ["10.1/x"]})
    auths_a = pd.DataFrame({"publication_id": ["P1", "P1"], "profile_id": ["a1", "a2"]})
    pubs_b = pd.DataFrame({"publication_id": ["Q1"], "doi": ["10.1/x"]})
    auths_b = pd.DataFrame({"publication_id": ["Q1", "Q1"], "profile_id": ["b1", "b2"]})
    basis = build_partition_basis(prepare_inputs(*stack(pubs_a, auths_a, pubs_b, auths_b)))
    match = Pair.of(Ref("a", "a1"), Ref("b", "b1"))
    coauth = Pair.of(Ref("a", "a1"), Ref("a", "a2"))
    assert basis.base_logit[match] == pytest.approx(0.0)
    assert match not in basis.name_lift
    assert coauth not in basis.edges
    assert coauth not in basis.base_logit
    assert coauth not in basis.name_lift


def test_verdict_added_pair_drops_name_lift_keeps_base():
    """A 'yes' verdict creating an edge: the pair's weight is the
    default base plus the verdict log-odds, with no name lift even when
    the names share a token — the judge saw the names, so the lift must
    not be double-counted (the base + lift combination itself is pinned
    by the static-prior tests)."""
    pubs_a = pd.DataFrame({"publication_id": ["P1"], "doi": ["10.1/x"]})
    auths_a = pd.DataFrame(
        {"publication_id": ["P1"], "profile_id": ["a1"], "name": ["Ann Baker"]}
    )
    pubs_b = pd.DataFrame({"publication_id": ["Q1"], "doi": ["10.1/y"]})
    auths_b = pd.DataFrame(
        {"publication_id": ["Q1"], "profile_id": ["b1"], "name": ["Bob Baker"]}
    )
    prepared = prepare_inputs(*stack(pubs_a, auths_a, pubs_b, auths_b))
    basis = build_partition_basis(prepared)
    e = Pair.of(Ref("a", "a1"), Ref("b", "b1"))
    assert prepared.names.lift(e.p, e.q, 0.99) is not None  # shares "baker"
    # Name score 0.42 < 0.5: the pair is not a static edge.
    assert e not in basis.edges
    ver = pd.DataFrame({
        "profile_id_1": ["a1"], "source_1": ["a"],
        "profile_id_2": ["b1"], "source_2": ["b"],
        "verdict": ["yes"], "reliability": [0.95],
    })
    model = basis.with_verdicts(verdicts_from_frame(ver))
    assert e in model.edges
    assert model.pair_logit[e] == pytest.approx(
        math.log(0.3 / 0.7) + math.log(0.95 / 0.05)
    )


def test_cooccurrence_pair_is_not_an_edge():
    """Sharing a publication is negative evidence, not an
    edge — two co-authors with dissimilar names are separate one-node
    components and can never be merged (P = 0)."""
    pubs = pd.DataFrame({"publication_id": ["P1", "P2"]})
    auths = pd.DataFrame({
        "publication_id": ["P1", "P1", "P2", "P2"],
        "profile_id": ["a1", "a2", "a1", "a2"],
        "name": ["Ann One", "Bea Two", "Ann One", "Bea Two"],
    })
    basis = build_partition_basis(prepare_inputs(*stack(pubs, auths)))
    co = Pair.of(Ref("a", "a1"), Ref("a", "a2"))
    assert co not in basis.edges
    assert co not in basis.base_logit and co not in basis.name_lift
    out = infer_posterior(basis.with_verdicts())
    assert out.pair_probability(co) == 0.0


def test_cooccurrence_weights_merge_per_component():
    """Within one component the shared-paper evidence applies —
    two same-named co-authors on two shared papers carry the default base
    minus two co-occurrence units; the global pair_logit stays clean."""
    pubs = pd.DataFrame({"publication_id": ["P1", "P2"]})
    auths = pd.DataFrame({
        "publication_id": ["P1", "P1", "P2", "P2"],
        "profile_id": ["a1", "a2", "a1", "a2"],
        "name": ["Ann One", "Ann One", "Ann One", "Ann One"],
    })
    basis = build_partition_basis(
        prepare_inputs(*stack(pubs, auths)), ModelConfig(name_reliability=0.5)
    )
    co = Pair.of(Ref("a", "a1"), Ref("a", "a2"))
    assert co in basis.edges  # identical names: a name edge, not co-occurrence
    # Globally the edge carries its prior alone — no co-occurrence term.
    model = basis.with_verdicts()
    assert model.pair_logit[co] == pytest.approx(math.log(0.3 / 0.7))
    (component,) = model.components()
    expected = math.log(0.3 / 0.7) - 2 * math.log(0.95 / 0.05)
    assert component.pair_logit[co] == pytest.approx(expected, abs=1e-12)


def test_hard_constraints_skip_cooccurrence_weights():
    """A co-occurring pair that is also a hard constraint carries no
    co-occurrence weight: must-link pairs are co-blocked in every
    supported partition, cannot-link pairs in none — both terms would be
    constant."""
    pubs = pd.DataFrame({"publication_id": ["P1"]})
    auths = pd.DataFrame({
        "publication_id": ["P1", "P1"],
        "profile_id": ["a1", "a2"],
        "name": ["Ann One", "Bea Two"],
    })
    co = Pair.of(Ref("a", "a1"), Ref("a", "a2"))
    hard = pd.DataFrame({
        "profile_id_1": ["a1"], "source_1": ["a"],
        "profile_id_2": ["a2"], "source_2": ["a"],
    })
    must_component = (
        build_partition_basis(prepare_inputs(*stack(pubs, auths), must_link=hard))
        .with_verdicts()
        .components()[0]
    )
    assert co in must_component.edges and co not in must_component.pair_logit
    cannot_component = (
        build_partition_basis(prepare_inputs(*stack(pubs, auths), cannot_link=hard))
        .with_verdicts()
        .components()[0]
    )
    assert co not in cannot_component.edges
    assert co not in cannot_component.pair_logit


def test_verdicts_sum_log_odds():
    ver = two_node_verdicts(["no", "no"], [0.9, 0.8])
    g = build_partition_model(
        tiny_input_no_match(), verdicts=verdicts_from_frame(ver)
    )
    e = Pair.of(Ref("a", "a1"), Ref("b", "b1"))
    # Weight-only pair (a non-edge, no prior): the summed verdict
    # log-odds are readable exactly.
    assert g.pair_logit[e] == pytest.approx(
        -math.log(0.9 / 0.1) - math.log(0.8 / 0.2), abs=1e-12
    )


def test_no_verdict_cancels_an_equally_reliable_match():
    """1x1 anchor, no name lift: the pair's log-odds are structural base
    (neutral for 1-v-1) + publication factor + verdict.  A 'no' at 0.95
    against a match at 0.95 is an even split (p = 0.5) — the verdict is
    evidence on top of the structure, not a replacement."""
    ver = two_node_verdicts(["no"], [0.95])
    out = infer_posterior(
        build_partition_model(
            tiny_input(),
            ModelConfig(name_reliability=0.5),
            verdicts=verdicts_from_frame(ver),
        )
    )
    e = Pair.of(Ref("a", "a1"), Ref("b", "b1"))
    assert out.pair_probability(e) == pytest.approx(0.5)


def test_several_verdicts_sum_on_top_of_the_factor():
    """Two 'no' verdicts (0.9, 0.8): the repulsion sums on top of the
    factor (the 1-v-1 base is neutral)."""
    ver = two_node_verdicts(["no", "no"], [0.9, 0.8])
    out = infer_posterior(
        build_partition_model(
            tiny_input(),
            ModelConfig(name_reliability=0.5),
            verdicts=verdicts_from_frame(ver),
        )
    )
    e = Pair.of(Ref("a", "a1"), Ref("b", "b1"))
    log_odds = math.log(0.95 / 0.05) - math.log(0.9 / 0.1) - math.log(0.8 / 0.2)
    assert out.pair_probability(e) == pytest.approx(1 / (1 + math.exp(-log_odds)))


def test_yes_verdict_adds_missing_edge():
    ver = two_node_verdicts(["yes"], [0.9])
    g = build_partition_model(
        tiny_input_no_match(), verdicts=verdicts_from_frame(ver)
    )
    e = Pair.of(Ref("a", "a1"), Ref("b", "b1"))
    # The verdict creates the edge: default base + verdict.
    assert e in g.edges
    assert g.pair_logit[e] == pytest.approx(
        math.log(0.3 / 0.7) + math.log(0.9 / 0.1)
    )


def test_overlay_is_idempotent_and_basis_stays_clean():
    ver = two_node_verdicts(["no"], [0.9])
    basis = build_partition_basis(tiny_input_no_match())
    static_base = dict(basis.base_logit)
    static_lift = dict(basis.name_lift)
    static_edges = frozenset(basis.edges)
    m1 = basis.with_verdicts(verdicts_from_frame(ver))
    m2 = basis.with_verdicts(verdicts_from_frame(ver))
    assert m1.pair_logit == m2.pair_logit and m1.edges == m2.edges
    # The overlay copies: the basis is untouched by the verdicts.
    assert basis.base_logit == static_base
    assert basis.name_lift == static_lift
    assert basis.edges == static_edges


def test_must_link_stays_truthful_no_loop_pairs():
    """Isolated profiles are their own one-node components: no
    probability-1 self-pairs are seeded into ``must_link`` —
    it holds only user-provided pairs; a "yes" verdict still adds the
    edge."""
    g_plain = build_partition_model(tiny_input_no_match())
    yes = two_node_verdicts(["yes"], [0.9])
    g_yes = build_partition_model(
        tiny_input_no_match(), verdicts=verdicts_from_frame(yes)
    )
    a1, b1 = Ref("a", "a1"), Ref("b", "b1")
    # Both profiles are isolated without verdicts: no loops, no edges.
    assert not g_plain.must_link and not g_plain.edges
    assert all(e.p != e.q for e in g_yes.must_link)
    assert Pair.of(a1, b1) in g_yes.edges


def test_publication_in_three_sources_gives_three_pairwise_factors():
    """Pins the documented over-count.  One single-author paper present
    in three sources yields one factor per pair of its copies — three,
    where two links already imply the third.  With w = logit(0.95) every
    factor carries w (the 1-v-1 bases are neutral), so the fully merged
    block scores 3w (a spanning tree of the same evidence would score
    2w) and each two-plus-one split scores w."""
    one_paper = pd.DataFrame({"publication_id": ["P"], "doi": ["10.1/x"]})
    model = build_partition_model(prepare_inputs(*stack(
        one_paper, pd.DataFrame({"publication_id": ["P"], "profile_id": ["a1"]}),
        one_paper, pd.DataFrame({"publication_id": ["P"], "profile_id": ["b1"]}),
        one_paper, pd.DataFrame({"publication_id": ["P"], "profile_id": ["c1"]}),
    )))
    a1, b1, c1 = Ref("a", "a1"), Ref("b", "b1"), Ref("c", "c1")
    assert len(model.factors) == 3
    assert model.edges == {Pair.of(a1, b1), Pair.of(a1, c1), Pair.of(b1, c1)}

    w = math.log(0.95 / 0.05)
    merged = math.exp(3 * w)
    total = merged + 3 * math.exp(w) + 1.0
    posterior = infer_posterior(model)
    assert posterior.blocks[frozenset({a1, b1, c1})] == pytest.approx(merged / total)


def _two_author_match():
    """P ~ Q by DOI, two authors a side, each name with its counterpart:
    two components, {a1, b1} and {a2, b2}."""
    return prepare_inputs(*stack(
        pd.DataFrame({"publication_id": ["P"], "doi": ["10.1/x"]}),
        pd.DataFrame({
            "publication_id": ["P", "P"], "profile_id": ["a1", "a2"],
            "name": ["Ann One", "Bob Two"],
        }),
        pd.DataFrame({"publication_id": ["Q"], "doi": ["10.1/x"]}),
        pd.DataFrame({
            "publication_id": ["Q", "Q"], "profile_id": ["b1", "b2"],
            "name": ["Ann One", "Bob Two"],
        }),
    ))


def test_match_spread_over_components_weighs_in_each():
    """A match whose authors fall into several components is shared out
    among them: with two authors a side, each pair gets half the match's
    log-odds — where a lone 1-v-1 match gets all of it — and no name
    weight in the way (``name_reliability=0.5``)."""
    for reliability in (0.95, 0.8):
        config = ModelConfig(name_reliability=0.5, match_reliability=reliability)
        model = build_partition_model(_two_author_match(), config)
        components = [c for c in model.components() if len(c.nodes) == 2]
        assert len(components) == 2
        for component in components:
            (piece,) = component.factors
            assert len(piece.authors_1) == len(piece.authors_2) == 1 and piece.size == 2
        half = 1.0 / (1.0 + math.exp(-math.log(reliability / (1.0 - reliability)) / 2.0))
        posterior = infer_posterior(model)
        for a, b in (("a1", "b1"), ("a2", "b2")):
            pair = Pair.of(Ref("a", a), Ref("b", b))
            assert posterior.pair_probability(pair) == pytest.approx(half)


def test_factor_is_the_sum_of_its_pieces():
    """Whatever the grouping inside each component, the energy of a match
    scored on its whole author sets equals the sum of the energies of its
    pieces, one per component: nothing is lost by sharing it out, and
    nothing couples the components."""
    import random

    from setmatch.inference.terms import FactorTerm, _prepare_component

    # Five authors a side, every name with a counterpart (an author
    # without one would, in a paper this small, be linked to everybody).
    # The four Lees overlap each other: one component of four profiles,
    # three of two.
    names_a = ["Ann One", "Bob Two", "Lee, K.", "Lee, Kim", "Eve Five"]
    names_b = ["Ann One", "Bob Two", "K. Lee", "Kim Lee", "Eve Five"]
    inputs = prepare_inputs(*stack(
        pd.DataFrame({"publication_id": ["P"], "doi": ["10.1/x"]}),
        pd.DataFrame({"publication_id": ["P"] * 5,
                      "profile_id": [f"a{i}" for i in range(5)], "name": names_a}),
        pd.DataFrame({"publication_id": ["Q"], "doi": ["10.1/x"]}),
        pd.DataFrame({"publication_id": ["Q"] * 5,
                      "profile_id": [f"b{i}" for i in range(5)], "name": names_b}),
    ))
    model = build_partition_model(inputs)
    (factor,) = model.factors
    components = model.components()
    with_piece = [c for c in components if c.factors]
    assert len(with_piece) > 1 and factor.size == 5

    nodes = sorted(model.nodes)
    index = {ref: i for i, ref in enumerate(nodes)}
    whole = FactorTerm(
        tuple(index[u] for u in factor.authors_1), tuple(index[v] for v in factor.authors_2),
        2.0, factor.size,
    )
    rng = random.Random(0)
    for _ in range(200):
        # A random grouping inside each component; labels never shared
        # between components, as in any supported partition.
        block_of = [0] * len(nodes)
        total = 0.0
        for number, component in enumerate(components):
            data = _prepare_component(component)
            local = [rng.randrange(len(data.node_list)) for _ in data.node_list]
            for ref, label in zip(data.node_list, local):
                block_of[index[ref]] = (number, label)
            local_index = data.node_index
            total += sum(
                FactorTerm(
                    tuple(local_index[u] for u in piece.authors_1),
                    tuple(local_index[v] for v in piece.authors_2),
                    2.0, piece.size,
                ).energy(local)
                for piece in component.factors
            )
        assert total == pytest.approx(whole.energy(block_of))


def _chain_input(must_link=None, distinct=None):
    """b1 "Lee Park" is matched to a1 "Ann Lee" on one paper and to a2
    "Park Kim" on another: a chain a1 — b1 — a2 whose two ends have no
    name word in common.  a3 "Bo Lee" and a4 "Cy Stone" co-author a
    third paper with a1, matched to one by b1 and b2 "Stone Lee"."""
    return prepare_inputs(
        *stack(
            pd.DataFrame({
                "publication_id": ["P1", "P2", "P3"], "doi": ["10.1/x", "10.1/y", "10.1/z"],
            }),
            pd.DataFrame({
                "publication_id": ["P1", "P2", "P3", "P3", "P3"],
                "profile_id": ["a1", "a2", "a1", "a3", "a4"],
                "name": ["Ann Lee", "Park Kim", "Ann Lee", "Bo Lee", "Cy Stone"],
            }),
            pd.DataFrame({
                "publication_id": ["Q1", "Q2", "Q3"], "doi": ["10.1/x", "10.1/y", "10.1/z"],
            }),
            pd.DataFrame({
                "publication_id": ["Q1", "Q2", "Q3", "Q3"],
                "profile_id": ["b1", "b1", "b1", "b2"],
                "name": ["Lee Park", "Lee Park", "Lee Park", "Stone Lee"],
            }),
        ),
        must_link=must_link,
        distinct=distinct,
    )


def test_a_block_only_holds_compatible_profiles():
    """Two profiles whose names have nothing in common never share a
    block, whatever chain of edges runs between them — in the exact
    enumeration and in the sampler alike, which agree on the rest."""
    from dataclasses import replace

    from setmatch.config import InferenceConfig

    model = build_partition_model(_chain_input())
    a1, a2, a4, b1 = (Ref(s, i) for s, i in (("a", "a1"), ("a", "a2"), ("a", "a4"), ("b", "b1")))
    assert model.compatible(a1, b1) and model.compatible(a2, b1)
    assert not model.compatible(a1, a2) and not model.compatible(a2, a4)

    exact = infer_posterior(model, InferenceConfig(exact_max_nodes=len(model.nodes)))
    for block in exact.blocks:
        assert not {a1, a2} <= block and not {a2, a4} <= block
    assert exact.pair_probability(Pair.of(a1, a2)) == 0.0

    fixed = InferenceConfig(
        exact_max_nodes=0, mcmc_max_moves_per_profile=12_800, mcmc_min_moves_per_profile=12_800
    )
    sampled = infer_posterior(model, fixed, seed=5)
    for block in sampled.blocks:
        assert not {a1, a2} <= block and not {a2, a4} <= block
    for edge in model.edges:
        assert sampled.pair_probability(edge) == pytest.approx(
            exact.pair_probability(edge), abs=0.03
        )

    # Without the name words the chain is free to close: that block exists.
    free = infer_posterior(
        replace(model, words=None), InferenceConfig(exact_max_nodes=len(model.nodes))
    )
    assert any({a1, a2} <= block for block in free.blocks)


def test_coauthorship_weighs_only_between_compatible_profiles():
    """Co-authors are probably different people — a weight against
    grouping them, which only two profiles that could be grouped need:
    a1 and a3 (both Lee) get one, a4 (Stone) gets none with either."""
    model = build_partition_model(_chain_input())
    (component,) = [c for c in model.components() if len(c.nodes) > 1]
    a1, a3, a4 = (Ref("a", i) for i in ("a1", "a3", "a4"))
    assert component.pair_logit[Pair.of(a1, a3)] < 0.0
    assert Pair.of(a1, a4) not in component.pair_logit
    assert Pair.of(a3, a4) not in component.pair_logit


def test_a_profile_is_never_its_own_coauthor():
    """Two words of one name can be one letter apart ("Andrews Andrew"):
    the profile is still not paired with itself, so it carries no weight
    against staying where it is."""
    from dataclasses import replace

    x, y = Ref("a", "x"), Ref("a", "y")
    model = replace(
        build_partition_model(_chain_input()),
        words={x: frozenset({"andrews", "andrew"}), y: frozenset({"andrew", "lee"})},
    )
    assert model._compatible_pairs([x, y], {}) == {Pair.of(x, y)}


def test_must_link_group_is_one_person_with_all_its_names():
    """a2 "Park Kim" must-linked to a5 "Dana Roth" — a changed name: the
    two are one person, who is compatible with whoever shares a word with
    either name."""
    must = pd.DataFrame({
        "profile_id_1": ["a2"], "source_1": ["a"], "profile_id_2": ["a1"], "source_2": ["a"],
    })
    model = build_partition_model(_chain_input(must_link=must))
    a1, a2, a4, b1 = (Ref(s, i) for s, i in (("a", "a1"), ("a", "a2"), ("a", "a4"), ("b", "b1")))
    # Alone, a1 "Ann Lee" and a2 "Park Kim" were not compatible; as one
    # person they are, and b1 "Lee Park" is compatible with the pair.
    assert model.compatible(a1, a2) and model.compatible(a2, b1)
    assert not model.compatible(a2, a4) and not model.compatible(a1, a4)  # nothing of "Stone"
    posterior = infer_posterior(model)
    assert posterior.pair_probability(Pair.of(a1, a2)) == pytest.approx(1.0)
    assert any({a1, a2, b1} <= block for block in posterior.blocks)


def _profiles(*ids):
    return pd.DataFrame({"profile_id": list(ids), "source": ["a"] * len(ids)})


@pytest.mark.parametrize("exact_max_nodes", [10, 0])  # enumerated, then sampled
def test_distinct_profiles_never_share_a_block(exact_max_nodes):
    """a1 "Ann Lee" and a3 "Bo Lee" are told to be different people: no
    block holds both, in either engine, and b1 "Lee Park" — linked to
    both — goes with one of them at most.  Left free, the two can be
    grouped: they share a word, and b1 connects them."""
    a1, a3 = Ref("a", "a1"), Ref("a", "a3")
    assert build_partition_model(_chain_input()).compatible(a1, a3)
    model = build_partition_model(_chain_input(distinct=_profiles("a1", "a3")))
    assert not model.compatible(a1, a3)
    (component,) = [c for c in model.components() if len(c.nodes) > 1]
    assert Pair.of(a1, a3) not in component.pair_logit  # no weight needed against it
    posterior = infer_posterior(model, InferenceConfig(exact_max_nodes=exact_max_nodes), seed=0)
    assert not any({a1, a3} <= block for block in posterior.blocks)
    assert not any({a1, a3} <= block for block in posterior.point_partition)


def test_distinct_profiles_do_not_join_components():
    """Unlike a cannot-link pair, the list couples nothing: two profiles
    that no edge connects are in different components, listed or not."""
    listed = _profiles("a1", "a2", "a3", "a4")
    free = build_partition_basis(_chain_input()).with_verdicts()
    told = build_partition_basis(_chain_input(distinct=listed)).with_verdicts()
    assert len(told.components()) >= len(free.components())
    assert max(len(c.nodes) for c in told.components()) <= max(
        len(c.nodes) for c in free.components()
    )


def test_two_distinct_profiles_in_a_must_link_group_are_rejected():
    must = pd.DataFrame({
        "profile_id_1": ["a1"], "source_1": ["a"], "profile_id_2": ["a3"], "source_2": ["a"],
    })
    with pytest.raises(ConstraintError, match="distinct"):
        _chain_input(must_link=must, distinct=_profiles("a1", "a3"))
    with pytest.raises(ValidationError, match="distinct"):
        _chain_input(distinct=_profiles("a1", "nobody"))

