"""Inference: the sampler against the exact reference under verdict
weights, per-component random streams, the component cache, and the
block marginals.  The full equivalence gate is ``test_inference_equivalence``."""
from __future__ import annotations

import math
import random
from dataclasses import replace

import pandas as pd
import pytest
from helpers import (
    stack,
    toy_frames,
    two_anchor_input,
    with_coauthor,
)
from reference import exact_partition_marginals, make_graph

from setmatch.config import (
    ConvergenceConfig,
    InferenceConfig,
    ModelConfig,
)
from setmatch.inference import InferenceRun, infer_posterior
from setmatch.inference.mcmc import _ComponentSampler
from setmatch.model import (
    PartitionModel,
    build_partition_model,
    prepare_inputs,
)
from setmatch.model.inputs import verdicts_from_frame
from setmatch.report import block_probabilities_frame
from setmatch.types import Pair, Ref, logit

# Force the sampler on every component (exact_max_nodes=0), every chain
# at one fixed length (earliest stop = cap) large enough to compare
# against exact references.
_MCMC_ONLY = InferenceConfig(
    mcmc_max_moves_per_profile=25_600,
    mcmc_min_moves_per_profile=25_600,
    exact_max_nodes=0,
)


def _pair_weight_model(*weighted_edges):
    """A forest of independent 2-node components, one weighted edge each."""
    return PartitionModel(
        nodes=frozenset(r for e, _w in weighted_edges for r in e),
        edges=frozenset(e for e, _w in weighted_edges),
        pair_logit=dict(weighted_edges),
        factors=(),
        must_link=frozenset(),
        cannot_link=frozenset(),
    )


def _replace_input():
    # P1~Q1 is a 1x1 DOI anchor (a1-b1); the identical names give the
    # within-source name edges a1~a2 and b1~b2 (co-occurrence
    # alone does not couple co-authors into one component).
    return prepare_inputs(*stack(
        pd.DataFrame({
            "publication_id": ["P1", "P2"], "doi": ["10.1/x", "10.1/y"],
        }),
        pd.DataFrame({
            "publication_id": ["P1", "P2", "P2"],
            "profile_id": ["a1", "a1", "a2"],
            "name": ["Ann One", "Ann One", "Ann One"],
        }),
        pd.DataFrame({
            "publication_id": ["Q1", "Q2"], "doi": ["10.1/x", "10.1/z"],
        }),
        pd.DataFrame({
            "publication_id": ["Q1", "Q2", "Q2"],
            "profile_id": ["b1", "b1", "b2"],
            "name": ["Ann One", "Ann One", "Ann One"],
        }),
    ))


def _big_component_input():
    # 12 profiles in one component: 6 same-named a-profiles and 6 same-named
    # b-profiles (within-source name edges) plus one 1x1 DOI anchor — above
    # the default ``exact_max_nodes``, so the component takes the MCMC path.
    # Each source's six share a co-author, on every paper but the anchor's
    # (which stays 1x1) and on one more paper of the anchored profile.
    def source(prefix, pub_prefix, name, coauthor_name):
        own = [f"{pub_prefix}{i}" for i in range(1, 7)]
        extra = f"{pub_prefix}0"
        pubs = pd.DataFrame({
            "publication_id": [*own, extra],
            "doi": ["10.1/x"] + [f"10.1/{pub_prefix}{i}" for i in range(2, 7)] + [None],
        })
        auths = pd.DataFrame({
            "publication_id": [*own, extra],
            "profile_id": [f"{prefix}{i}" for i in range(1, 7)] + [f"{prefix}1"],
            "name": [name] * 7,
        })
        return pubs, with_coauthor(
            auths, [*own[1:], extra], profile_id=f"z{prefix}", name=coauthor_name
        )

    return prepare_inputs(*stack(
        *source("a", "P", "Ann One", "Quux Corge"), *source("b", "Q", "A. One", "Grault Garply"),
    ))


def test_llm_non_edge_direct_matches_partition_reference():
    graph, pieces = make_graph(
        llm_non_edges={Pair.of(Ref("a", "a2"), Ref("b", "b3")): 0.95}
    )
    exact = exact_partition_marginals(pieces)["co_block"]
    mcmc = infer_posterior(
        graph, _MCMC_ONLY, seed=7)
    e = Pair.of(Ref("a", "a2"), Ref("b", "b3"))
    assert abs(mcmc.pair_probability(e) - exact[e]) < 0.01


def test_llm_edge_direct_matches_partition_reference():
    graph, pieces = make_graph(
        llm_edges={Pair.of(Ref("a", "a3"), Ref("b", "b2")): 0.95}
    )
    exact = exact_partition_marginals(pieces)["co_block"]
    mcmc = infer_posterior(
        graph, _MCMC_ONLY, seed=7)
    e = Pair.of(Ref("a", "a3"), Ref("b", "b2"))
    assert abs(mcmc.pair_probability(e) - exact[e]) < 0.01


def test_llm_non_edge_transitive_only_matches_partition_reference():
    graph, pieces = make_graph(
        llm_non_edges={Pair.of(Ref("a", "a1"), Ref("b", "b3")): 0.95}
    )
    exact = exact_partition_marginals(pieces)["co_block"]
    mcmc = infer_posterior(
        graph, _MCMC_ONLY, seed=7)
    for e, v in exact.items():
        assert abs(mcmc.pair_probability(e) - v) < 0.02


def test_wrong_different_verdict_recovered_by_name_prior():
    graph, *_ = make_graph(llm_non_edges={Pair.of(Ref("a", "a1"), Ref("b", "b1")): 0.95})
    mcmc = infer_posterior(
        graph, _MCMC_ONLY, seed=7)
    e = Pair.of(Ref("a", "a1"), Ref("b", "b1"))
    assert mcmc.pair_probability(e) > 0.85


def test_wrong_same_verdict_recovered_by_cooccurrence():
    graph, *_ = make_graph(
        llm_edges={Pair.of(Ref("a", "a2"), Ref("a", "a3")): 0.95},
        coocc_count=2,
    )
    mcmc = infer_posterior(
        graph, _MCMC_ONLY, seed=7)
    e = Pair.of(Ref("a", "a2"), Ref("a", "a3"))
    assert mcmc.pair_probability(e) < 0.15


def test_llm_non_edge_pushes_pair_apart():
    e = Pair.of(Ref("b", "b1"), Ref("b", "b2"))
    graph_off, *_ = make_graph(llm_non_edges={e: 0.95})
    graph_on, *_ = make_graph()
    mcmc_off = infer_posterior(
        graph_off, _MCMC_ONLY, seed=7)
    mcmc_on = infer_posterior(
        graph_on, _MCMC_ONLY, seed=7)
    assert mcmc_on.pair_probability(e) > 0.5 > mcmc_off.pair_probability(e)


def test_component_posteriors_bit_identical_alone_or_with_neighbours():
    """Per-component RNG streams: a component's posterior is bit-identical
    whether it is inferred alone or alongside other components.  Under a
    shared stream the neighbours' draws would shift this component's."""
    e1 = Pair.of(Ref("a", "a1"), Ref("a", "a2"))
    e2 = Pair.of(Ref("b", "b1"), Ref("b", "b2"))
    budget = InferenceConfig(mcmc_max_moves_per_profile=1000, exact_max_nodes=0)
    both = infer_posterior(
        _pair_weight_model((e1, 2.0), (e2, 2.0)), budget, seed=7
    )
    alone_1 = infer_posterior(_pair_weight_model((e1, 2.0)), budget, seed=7)
    alone_2 = infer_posterior(_pair_weight_model((e2, 2.0)), budget, seed=7)
    assert both.pair_probability(e1) == alone_1.pair_probability(e1)
    assert both.pair_probability(e2) == alone_2.pair_probability(e2)
    assert both.pair_probability(e1) != both.pair_probability(e2)  # streams differ


def test_mcmc_matches_exact_with_verdicts():
    ver = pd.DataFrame({
        "profile_id_1": ["a1", "a1", "a1", "b1"],
        "source_1": ["a", "a", "a", "b"],
        "profile_id_2": ["b1", "b1", "a2", "b2"],
        "source_2": ["b", "b", "a", "b"],
        "verdict": ["yes", "yes", "no", "no"],
        "reliability": [0.9, 0.9, 0.8, 0.8],
    })
    g = build_partition_model(
        _replace_input(),
        ModelConfig(name_reliability=0.5),
        verdicts=verdicts_from_frame(ver),
    )
    exact = infer_posterior(g)
    mcmc = infer_posterior(g, _MCMC_ONLY, seed=7)
    assert exact.blocks
    for e in g.edges:
        assert abs(mcmc.pair_probability(e) - exact.pair_probability(e)) < 0.02


@pytest.mark.parametrize("exact_max_nodes", [10, 0])  # enumerated, then sampled
def test_a_run_keeps_what_new_evidence_does_not_touch(exact_max_nodes):
    """An :class:`InferenceRun` brings new evidence in as changes of
    weight: the component a change touches is worked on again — its pair
    moves — and the other keeps what it had, to the bit, without being
    run again."""
    config = InferenceConfig(exact_max_nodes=exact_max_nodes)
    e1 = Pair.of(Ref("a", "a1"), Ref("b", "b1"))
    e2 = Pair.of(Ref("a", "a2"), Ref("b", "b2"))
    with InferenceRun(build_partition_model(two_anchor_input()), config, seed=5) as run:
        run.advance()
        assert run.done
        before = run.posterior()
        run.add_weights({e1: -logit(0.95)})  # what a "no" verdict weighs
        assert run.done == (exact_max_nodes > 0)  # a sampler has to go on; an enumeration is redone
        run.advance()
        assert run.done
        after = run.posterior()
    assert after.pair_probability(e2) == before.pair_probability(e2)
    assert after.pair_probability(e1) < before.pair_probability(e1) - 0.05


def _sampler(component, moves_per_profile, seed=0):
    return _ComponentSampler(
        component, max_moves_per_profile=moves_per_profile,
        min_moves_per_profile=moves_per_profile, launch_scans=1,
        decision_threshold=0.5, convergence_tol=0.05, rng=random.Random(seed),
    )


def test_a_chain_run_in_stretches_and_read_on_the_way_is_the_same_chain():
    """Stopping a chain, reading it and going on changes nothing: run in
    stretches with a read at each stop, it ends where the chain run in
    one go ends, with the same counts."""
    g = build_partition_model(_big_component_input())
    (component,) = [c for c in g.components() if len(c.nodes) > 10]
    in_one_go = _sampler(component, 400).run()
    stopped = _sampler(component, 400)
    reads = 0
    while not stopped.done:
        stopped.advance(37 * stopped.n_nodes)
        stopped.posterior()
        reads += 1
    assert reads > 5
    assert stopped.posterior() == in_one_go


def test_a_chain_takes_new_weights_in_place(toy):
    """``add_weights`` changes the weights of a live chain: its energy is
    the full energy under the new weights, it counts afresh, and what it
    then sees is what a chain built on the new weights sees."""
    g, _ = toy
    (component,) = g.components()
    pair = min(component.edges)
    change = -3.0
    live = _sampler(component, 12_800)
    live.advance(200 * live.n_nodes)
    index = live.node_index
    live.add_weights({tuple(sorted((index[pair.p], index[pair.q]))): change})
    assert live._moves == 0 and not live.done
    assert live._energy == pytest.approx(live.data.energy(live.block_of))
    seen = live.run()

    weights = {**component.pair_logit, pair: component.pair_logit[pair] + change}
    fresh = _sampler(replace(component, pair_logit=weights), 12_800, seed=1).run()
    for e in component.edges:
        assert seen.pair_probability(e) == pytest.approx(fresh.pair_probability(e), abs=0.03)
    # A chain that counted nothing since has nothing to say yet.
    live.add_weights({})
    with pytest.raises(RuntimeError):
        live.posterior()


def test_blocks_frame_matches_edge_marginals():
    """For exactly-enumerated components the frames are queries over one
    block distribution: P(u ~ v) is the total probability of the blocks
    containing both."""
    graph, *_ = make_graph()
    posterior = infer_posterior(graph)
    for edge in graph.edges:
        p = posterior.pair_probability(edge)
        both = sum(q for b, q in posterior.blocks.items() if edge.p in b and edge.q in b)
        assert both == pytest.approx(p), f"{edge}"
    names = {ref: str(ref) for block in posterior.blocks for ref in block}
    frame = block_probabilities_frame(posterior.blocks, names)
    per_block = frame.groupby("block_rank")["probability"].first()
    assert per_block.is_monotonic_decreasing


def test_mcmc_reports_observed_blocks():
    """MCMC cannot be exhaustive (Bell numbers) but estimates every block
    its chain visits: a component that stays merged reports one block
    with all profiles at its visit frequency."""
    g = build_partition_model(_big_component_input())
    posterior = infer_posterior(g, seed=3)
    coauthors = {Ref("a", "za"), Ref("b", "zb")}  # components of their own
    merged = frozenset(g.nodes - coauthors)
    assert posterior.blocks[merged] >= 0.9
    assert all(
        p < 0.1 for b, p in posterior.blocks.items() if len(b) == 1 and not b & coauthors
    )


@pytest.fixture(scope="module")
def toy():
    """The toy model and its exact posterior, enumerated once."""
    g = build_partition_model(prepare_inputs(*toy_frames()))
    return g, infer_posterior(g, InferenceConfig(exact_max_nodes=len(g.nodes)))


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_chain_reaches_the_other_pairing(toy, seed):
    """The warm start pairs A with 1; the exact posterior prefers A with 3.
    Getting there means handing one profile from a block to another, which
    split and merge alone do only through a state the chain fits worse —
    it sat in the warm-start pairing (A–3 at 0.0) at this length and at
    several times it.  The single-profile move is what crosses.  A gate
    on reaching the right pairing, hence the loose tolerance."""
    g, exact = toy
    # Long enough for the gate not to hang on the draw: at 3,200 moves a
    # profile one seed in eight lands 0.15 to 0.2 off, at 12,800 none
    # is further than 0.08.
    length = InferenceConfig(
        mcmc_max_moves_per_profile=12_800, mcmc_min_moves_per_profile=12_800
    )
    sampled = infer_posterior(g, length, seed=seed)
    for e in g.edges:
        assert abs(sampled.pair_probability(e) - exact.pair_probability(e)) < 0.15, e


def test_tidy_only_improves_a_state_and_comes_to_rest(toy):
    """The reported partition is the best visited state after a tidy-up:
    each profile in turn moves to the block it fits best until none can
    improve.  From any supported state it ends on one at least as good,
    where a second tidy-up changes nothing — and never below the true
    optimum."""
    g, exact = toy
    (component,) = g.components()
    sampler = _ComponentSampler(
        component, max_moves_per_profile=1, min_moves_per_profile=1, launch_scans=1,
        decision_threshold=0.5, convergence_tol=0.05, rng=random.Random(0),
    )
    energy = sampler.data.energy
    index = sampler.node_index
    optimum = [0] * len(index)
    for label, block in enumerate(exact.point_partition):
        for ref in block:
            optimum[index[ref]] = label

    everyone_alone = tuple(range(len(index)))
    tidied = sampler._tidy(everyone_alone)
    assert energy(optimum) <= energy(tidied) < energy(everyone_alone)
    assert sampler._tidy(tidied) == tidied
    # The optimum is already at rest.
    assert energy(sampler._tidy(tuple(optimum))) == pytest.approx(energy(optimum))


def test_tidy_parts_two_groups_stuck_by_a_link_the_weights_oppose():
    """Two pairs that belong together, joined into one block by a single
    link the weights speak against.  No profile can leave on its own —
    each is held by its partner — so moving one at a time changes
    nothing; the tidy-up parts the block along that link."""
    a1, a2, b1, b2 = (Ref("a", i) for i in ("a1", "a2", "b1", "b2"))
    weights = {Pair.of(a1, a2): 3.0, Pair.of(b1, b2): 3.0, Pair.of(a2, b1): -3.0}
    model = PartitionModel(
        nodes=frozenset({a1, a2, b1, b2}), edges=frozenset(weights), pair_logit=weights,
        factors=(), must_link=frozenset(), cannot_link=frozenset(),
    )
    sampler = _ComponentSampler(
        model, max_moves_per_profile=1, min_moves_per_profile=1, launch_scans=1,
        decision_threshold=0.5, convergence_tol=0.05, rng=random.Random(0),
    )
    together = (0, 0, 0, 0)
    tidied = sampler._tidy(together)
    assert sampler.data.energy(tidied) < sampler.data.energy(together)
    assert set(sampler.data.blocks(tidied)) == {frozenset({a1, a2}), frozenset({b1, b2})}

    # A must-link across the two groups keeps them one block: it is not
    # a link to cut, whatever the weights say.
    tied = _ComponentSampler(
        replace(
            model,
            pair_logit={k: w for k, w in weights.items() if w > 0},
            must_link=frozenset({Pair.of(a2, b1)}),
        ),
        max_moves_per_profile=1, min_moves_per_profile=1, launch_scans=1,
        decision_threshold=0.5, convergence_tol=0.05, rng=random.Random(0),
    )
    assert len(set(tied._tidy(together))) == 1


def test_chain_stops_when_its_pair_probabilities_stop_moving():
    """A chain has no fixed length: it stops at the first comparison its
    two latest stretches pass, and says it settled; one that reaches its
    cap without passing says it did not."""
    # Names that count for little, so the chain keeps making and breaking
    # the links instead of sitting in one state.
    g = build_partition_model(_big_component_input(), ModelConfig(name_reliability=0.7))
    budget = InferenceConfig(mcmc_max_moves_per_profile=3200)
    # Any two stretches pass this test: the chain stops at the earliest.
    loose = ConvergenceConfig(convergence_tol=1.0, decision_threshold=0.0)
    early = infer_posterior(g, budget, seed=3, convergence=loose)
    assert early.unsettled == 0
    # No two stretches of a moving chain pass this one: it runs to the cap.
    strict = ConvergenceConfig(convergence_tol=0.0)
    capped = infer_posterior(g, budget, seed=3, convergence=strict)
    assert capped.unsettled == 1
    assert capped != early


def test_merge_scores_a_reverse_move_whose_probability_underflows():
    """Two blocks, {a, k} and {b}, where k belongs with b by a weight so
    large that the probability of k sitting with a, as it does, underflows
    to 0.0.  The merge's reverse move goes through that assignment: its
    log-probability is about -1000, not log(0), and the merge — which gains
    as much energy — is accepted."""
    a, k, b = (Ref("x", name) for name in ("a", "k", "b"))
    weights = {Pair.of(a, k): 0.1, Pair.of(k, b): 1000.0}
    model = PartitionModel(
        nodes=frozenset({a, k, b}), edges=frozenset(weights), pair_logit=weights,
        factors=(), must_link=frozenset(), cannot_link=frozenset(),
    )
    sampler = _ComponentSampler(
        model, max_moves_per_profile=1, min_moves_per_profile=1, launch_scans=1,
        decision_threshold=0.5, convergence_tol=0.05, rng=random.Random(0),
    )
    ia, ik, ib = (sampler.node_index[ref] for ref in (a, k, b))
    sampler.block_of[ia] = sampler.block_of[ik] = 0
    sampler.block_of[ib] = 1
    sampler.members = {0: {ia, ik}, 1: {ib}}
    sampler.next_label = 2

    assert sampler._try_merge(ia, ib, 0, 1) is True
    assert list(sampler.members.values()) == [{ia, ik, ib}]


def test_two_way_choice_follows_the_energy_gap():
    """k between a group holding a (weight 2) and one holding b (weight 0.5):
    the gap is 1.5, so k joins a with probability 1 / (1 + exp(-1.5)), and
    a scan reports the log of the probability of what it drew."""
    a, k, b = (Ref("x", name) for name in ("a", "k", "b"))
    weights = {Pair.of(a, k): 2.0, Pair.of(k, b): 0.5}
    model = PartitionModel(
        nodes=frozenset({a, k, b}), edges=frozenset(weights), pair_logit=weights,
        factors=(), must_link=frozenset(), cannot_link=frozenset(),
    )
    sampler = _ComponentSampler(
        model, max_moves_per_profile=1, min_moves_per_profile=1, launch_scans=1,
        decision_threshold=0.5, convergence_tol=0.05, rng=random.Random(1),
    )
    ia, ik, ib = (sampler.node_index[ref] for ref in (a, k, b))
    with_a, with_b = 10, 11
    sampler.block_of[ia], sampler.block_of[ib] = with_a, with_b
    likely, unlikely, gap = sampler._two_way(ik, with_a, with_b)
    assert (likely, unlikely) == (with_a, with_b) and gap == pytest.approx(1.5)
    assert sampler._two_way(ik, with_b, with_a)[:2] == (with_a, with_b)  # whatever the order asked

    p_likely = 1.0 / (1.0 + math.exp(-1.5))
    draws = 20_000
    joined_a = 0
    for _ in range(draws):
        q_log = sampler._gibbs_scan([ik], with_a, with_b)
        chose_a = sampler.block_of[ik] == with_a
        joined_a += chose_a
        assert math.exp(q_log) == pytest.approx(p_likely if chose_a else 1.0 - p_likely)
    assert joined_a / draws == pytest.approx(p_likely, abs=0.01)



def test_factor_counts_follow_the_state():
    """``FactorCounts`` keeps each factor counted while profiles move: its
    energy is the factor's own, read from the state, and what a block is
    worth to a profile is what the energy differs by between the profile
    being there and being in a block of its own."""
    from setmatch.inference.terms import FactorCounts, FactorTerm

    rng = random.Random(0)
    for _ in range(100):
        n_a, n_b = rng.randint(1, 5), rng.randint(1, 5)
        n = n_a + n_b
        # Two factors sharing profiles, the second with its sides swapped.
        factors = [
            FactorTerm(
                tuple(range(n_a)), tuple(range(n_a, n)), 2.0, min(n_a, n_b) + rng.randint(0, 3)
            ),
            FactorTerm(tuple(range(n_a, n)), tuple(range(n_a)), 1.5, n),
        ]
        labels = list(range(4))
        block_of = [rng.choice(labels) for _ in range(n)]
        counts = FactorCounts(factors, block_of)

        def energy() -> float:
            return sum(term.energy(block_of) for term in factors)

        for _ in range(30):
            k = rng.randrange(n)
            here = block_of[k]
            worth = {label: counts.worth(k, here, label) for label in [*labels, 99]}
            assert worth[99] == 0.0  # 99: a block of its own
            block_of[k] = 99
            alone = energy()
            for label in labels:
                block_of[k] = label
                assert worth[label] == pytest.approx(energy() - alone)
            block_of[k] = rng.choice(labels)
            counts.move(k, here, block_of[k])
            for f_idx, term in enumerate(factors):
                assert counts.energy(f_idx) == term.energy(block_of)
            assert counts.satisfied == FactorCounts(factors, block_of).satisfied


def test_one_to_one_factor_is_a_pair_weight():
    """A factor with one author a side enters a component as a weight on
    that pair, added to what the pair already weighs — the same energy
    as the factor term, in every state; a larger one stays a factor."""
    from setmatch.inference.terms import FactorTerm, _prepare_component
    from setmatch.model import MatchFactor
    from setmatch.types import logit

    a1, a2, b1, b2 = (Ref(s, i) for s, i in (("a", "a1"), ("a", "a2"), ("b", "b1"), ("b", "b2")))
    edges = {Pair.of(a1, b1): 0.3, Pair.of(a2, b2): -0.2, Pair.of(a1, b2): 0.1}
    single = MatchFactor(Ref("a", "P"), Ref("b", "Q"), {a1}, {b1}, 0.9, "doi_exact", size=4)
    larger = MatchFactor(Ref("a", "P2"), Ref("b", "Q2"), {a1, a2}, {b1, b2}, 0.8, "doi_exact")
    model = PartitionModel(
        nodes=frozenset({a1, a2, b1, b2}), edges=frozenset(edges), pair_logit=edges,
        factors=(single, larger), must_link=frozenset(), cannot_link=frozenset(),
    )
    data = _prepare_component(model)
    index = data.node_index
    (kept,) = data.factors  # the two-author factor only
    assert set(kept.a) == {index[a1], index[a2]} and set(kept.b) == {index[b1], index[b2]}
    weights = {(u, v): w for u, v, w in data.pair_terms}
    key = tuple(sorted((index[a1], index[b1])))
    assert weights[key] == pytest.approx(0.3 + logit(0.9) / 4)

    as_term = FactorTerm((index[a1],), (index[b1],), logit(0.9), 4)
    rng = random.Random(1)
    for _ in range(100):
        block_of = [rng.randrange(3) for _ in index]
        plain = sum(-w for (u, v), w in ((p, edges[e]) for e in edges for p in [
            tuple(sorted((index[e.p], index[e.q])))]) if block_of[u] == block_of[v])
        expected = plain + as_term.energy(block_of) + kept.energy(block_of)
        assert data.energy(block_of) == pytest.approx(expected)


def test_a_pair_probability_is_never_above_one():
    """Blocks whose probabilities add up to a hair above 1, by a rounding
    error, do not give a pair a probability above 1."""
    from setmatch.inference.posterior import Posterior
    from setmatch.types import Pair, Ref

    a, b, c = (Ref("s", name) for name in "abc")
    blocks = {frozenset({a, b}): 0.5, frozenset({a, b, c}): 0.5000000000000002}
    assert sum(blocks.values()) > 1.0
    posterior = Posterior(blocks)
    assert posterior.pair_probability(Pair.of(a, b)) == 1.0
    assert posterior.pair_probability(Pair.of(a, c)) == 0.5000000000000002
