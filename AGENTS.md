# AGENTS.md

Working notes for coding agents in this repo. The user-facing story is in
`README.md`. (CODE_REVIEW.md, CODE_REVIEW_CHECKLIST.md and IDEAS.md were
consolidated here and deleted on 2026-11-10.)

## What this is

`setmatch` resolves author profiles within and across publication
sources using set-theoretic constraints and Bayesian inference. The
posterior is over **partitions of the profiles** (the same-person
relation); within-source duplicates and cross-source matches are the same
kind of relation. The whole pipeline is source-agnostic — refs are
`Ref(source, id)`, and nothing branches on source except the
within-source edge rules and the output columns.

**Sources.** A source is a free-form label in a `source` column of the
two input frames (`publications`, `authorships`); any number of them.
One source is a duplicate search; two or more are also reconciled with
each other, and sources sharing no publication still link through a
third (blocks only need to be connected). Publication matches are always
between two publications of different sources, so a match factor is
pairwise. **Known over-count:** a publication present in k ≥ 3 sources
gives k(k−1)/2 factors where k−1 would carry the same information;
pinned by `test_publication_in_three_sources_gives_three_pairwise_factors`
and left as is until it matters (the principled fix is one k-way factor
per publication group). A DOI repeated within one source is not a match.

**Reliabilities.** One per evidence channel — `name_reliability`,
`match_reliability`, `cooccurrence_reliability`, `verdict_reliability` —
all the probability that the evidence is right, entering as log-odds:
0.5 carries no weight, below 0.5 counts against.

**Where edges come from.** Two places only. Within a source: name
overlap at or above `name_edge_threshold`. Across sources: the cross
pairs of a publication match *whose names overlap*
(`evidence.plausible_pairs`), not all n×m of them — measured on the
three-unit data, all-cross-pairs gave 179,906 edges and one component of
3,286 profiles (co-authorship chains every paper's counterparts
together, and dropping only the large papers still left ~1,900); name
overlap gives 7,139 edges and a largest component of 69. An author
with *no name at all* keeps all its cross pairs in a match of ≤ 10
authors a side, so the author sets alone can tell who is who (the toy
demo); an author whose name has no counterpart gets no edge, whatever
the size (see **Compatible profiles** below). The factor's energy
still scores the full author sets.
This restricts the support, so it is an assumption the model cannot
recover from in two cases: a true pair whose names share nothing; an
author whose only name counterpart is the wrong person. Accepted knowingly (the all-pairs model
was recoverable only on paper — its sampler did not move), and the
first case is reported, not hidden: the `review_unlinked_authors` frame
lists every author who got no edge from a match, for a human to check
and `must_link`. Design rule going forward: names may create edges;
no heuristic may remove a possibility, and speed must never be bought
with quality.

**Compatible profiles (2026-11-25).** Two profiles are compatible
when their names have something in common — a word in any spelling, or
two words of 5+ letters one letter apart — or when an edge joins them
(a must-link, a judge's "yes"); a profile with no name is compatible
with everybody. **A block only holds profiles compatible two by two**
(`PartitionModel.compatible`, `words`): a chain of edges no longer
brings two unrelated names together. Three consequences. (1) The
co-occurrence weights are only built between compatible co-authors —
the others can never share a block — which is 81× fewer in the
pipeline's giant component (25.9M → 318K). (2) The small-match
fallback for *named* authors is gone: on the 28 units its 428 edges
gave 7 wrong merges for 2 right ones. (3) A must-link group is one
person with all its names (`_group_words`), so a changed name is
handled by a must-link, not guessed. The one-letter tolerance is
for compatibility only: as a shared word it was tried and reverted —
of the 2,607 such word pairs on the 28 units most are two names
("michael"/"michel", "francesca"/"francesco", "zhang"/"zheng"), and
it cost precision. Components are unchanged by all this: they follow
edges, and every edge already joins two compatible profiles.

**A name alone is an edge without weight (2026-11-17).** A
within-source pair that is an edge only because the names overlap gets
its name lift only if the two profiles have something else in common:
a co-author, or a counterpart through a matched publication
(`evidence._SharedContext`, applied in `compute_priors`). Otherwise the
pair stays an edge at its base (0.3): possible, askable, not merged on
the name. Soft on purpose — dropping the edge would lose the stray
spelling of a real person ("Dupont Marie" ~ "Dupont, Marie") for
good. Measured on the 28 units: 2,321 of 5,216 name-only edges share
nothing; of those the judge called 11% the same person, and by ORCID 0
of 77 are; with a co-author in common it is 73% by the judge. The case
that prompted it: "Christophe Barnes" (at one university) and "M. Barnes"
(at another), no paper and no co-author in common, at 0.9996 — initials are
not words, so the two are the same name, overlap 1.0 — and never asked.
Answers on such pairs still count towards their kind (the judge reads
names only), though the pair has no lift of its own to adjust.

**Vocabulary.** A **pair** is any two profiles. An **edge** is a pair
the model allows to be co-blocked (a **non-edge** is one it does not).
A **candidate** is only ever a pair selected to be sent to the judge.

**State (2026-11).** Split-merge MCMC + exact enumeration; suite green
ruff clean. One `resolve()` entry point: `Posterior` is the
unified product (block marginals; pair marginals derive from them; the
point estimate is the posterior's own partition — a threshold-and-connect
readout could produce zero-probability states, this cannot). Settings
are flat keyword arguments of `resolve()`, grouped internally into
frozen `ModelConfig` (what distribution) / `InferenceConfig` (how
precisely) / `VerdictConfig` (what to ask) / `ConvergenceConfig` (when
to stop — the rounds, and each chain) in `config.py` — one per question
they answer, the single home
of defaults and validation, passed down as objects, not exported;
dependency-injected judge
(`judge=None` = plain run). **One run with stops (2026-11-26)**: the
engines of a model live as long as the run
(`inference/run.py`, `InferenceRun`): the model is cut into components
once, each sampled component keeps its `_ComponentSampler`, and nothing
is built again when answers come in. The loop is `advance` (every chain
that is not done runs `mcmc_moves_per_profile_between_asks` more) →
`posterior` (read, the chains left as they are) → select and ask →
`add_weights` (the answers as changes of pair weight, from the
difference of two `with_verdicts` overlays). Rules that make it correct:
(1) what a chain saw before its weights changed was drawn under the old
ones, so a component the changes touch **counts afresh** — from the
state it is in, with no burn-in; (2) a component they do not touch keeps
its counts, and one that is done (settled, or at its cap) is not run
again until its weights change; (3) when nobody is left to ask, every
component runs until it is done, so there is no special last stretch —
the end is the same rule applied to what the last answers touched.
Where a chain starts does not enter what it converges to (feeding the
*probabilities* of one round to the next as weights would count evidence
twice; a state does not), and the state stays supported: answers are
soft, and only asked edges are answered, so edges and components do not
change during a run (`resolve` raises if they would). One answer also
re-weighs every pair of its kind of name match
(`learned_name_lifts`), so "touched" is wider than "asked": the large
components are touched by nearly every batch. Adapting the old counts
to new weights by importance re-weighting was considered and left out:
it keeps the counts when the answers confirm the chain and loses them
when they contradict it (50–67% of answers), and needs the states over
time. This replaces rounds that each built the model, the components
and the samplers again and paid the full budget from the warm start (45
minutes on a 50,000-profile component, to pick 200 questions), and the
per-component posterior cache that went with them.
The questions stop when no candidate is left to ask, or after
`max_rounds − 1` batches — never
because the last answers changed little (2026-11-17: a batch of ten
unsurprising "yes" ended a run with 1,030 pairs still uncertain); so
`(max_rounds − 1) × judge_batch_size` is the ask budget. Each batch
logs how many answers went against what the chains held (48–66% in each
of five batches of 200 on the pipeline's 2024–2026 data: the selection
finds errors, and 1,000 questions do not exhaust them). The judge is
asked in parallel (`judge.parallel`, 5 by default for
`OpenAICompatibleJudge`; `ask` uses threads, `VerdictFile` locks its
writes). A judge that
cannot be reached raises and the run stops (a quiet end would pass for
a finished result; the answers so far are cached); an empty or
unparseable reply is no answer for that pair, which is skipped and not
asked again in the run. A chain stops when two stretches of itself
agree (no pair crosses `decision_threshold`, drift ≤ `convergence_tol`).
A round's batch is a **mix of reasons to ask**, one queue each, taken in
turn (`select_candidates`): confident with clearly different names
(overlap ≤ `distinct_name_overlap`, or clashing initials — the overlap
ignores initials, so "Hugo Moreau" ~ "Gaspard Moreau" overlaps
like one name); inside a big block of the point partition (≥ 3
profiles; the next question goes to the block that has had the fewest
per member, the larger on a tie, so a block's share grows with its
size; within a block clashing initials, then least-alike names, then
the least-sure pair); undecided, nearest 0.5 first. (Until 2026-11-18
the block queue restarted from the largest blocks every round: with
~17 slots a round and ~290 blocks, a block of five went a whole run
unasked — the five Barnes profiles had no question at all.) One ranked list starved the
second kind: with 200 asks on the three units (2026-11-17) not one
landed inside the 51-profile Chen block, whose internal pairs sit at
0.8–1.0 and so ranked last — the pairs the model is surest of are the
ones it is most wrong about there (the judge says "different" to ~80%
of same-surname pairs it is shown). The name score cannot do this job:
initials carry no weight in it, so "Lee, K. S." ~ "Lee, W. C." scores
as identical names.
**Answers re-weigh names (2026-11-17).** `name_reliability` is where
every kind of name match starts, not where it stays. A kind
(`NameKind`, from `NameIndex.match`) is the words two names share plus
how their initials relate — agree ("C. H. Chen" ~ "Chen, C. H.", and
"N." ~ "Nikolas"), partial ("H. Cheng" ~ "H. L. Cheng"), clash
("Chen, G." ~ "Chen, H. Y."), none. Initials still carry no weight:
overlap, edges and the assumed lift ignore them, so nothing changes
before the judge answers and no pair is ruled out by its initials; the
relation only keeps the answers on clashing initials from speaking for
the agreeing ones (with words alone they did, and the matching Chens
were dissolved with the rest). The judge's
answers on the pairs of a kind give the reliability used for the rest:
`(strength·name_reliability + "same" answers) / (strength + answers)`,
`name_reliability_strength` = 5, floored at 0.5 — a name can lose its
weight, never count against, and no edge goes
(`PartitionBasis.learned_name_lifts`, applied in `with_verdicts`; an
asked pair's own verdict still supersedes its lift, so nothing is
counted twice). Why: a verdict used to speak for its own pair only, so
sixteen "different" on the 51-profile Chen block freed four profiles;
now twelve same-surname profiles come apart on four answers
(`test_a_few_answers_undo_a_same_surname_block`). Not the rejected
"posteriors as priors": what is fed back is the judge's answers, outside
evidence. Known weak points: the judge reads names only, so its
"different" on two Chens is itself a reading of initials; asked pairs
are picked for being doubtful, not at random; the strength is a guess.
The pair prior is a structural base plus a name lift (log-odds scale); a
decided pair's verdict *supersedes its name lift* and keeps the base;
co-occurrence is evidence-only (shared publications create no edges).

**Scoring.** The reference used so far is ORCID, never given to the
model: recall and precision over the profiles that have one, separately
between sources and within one, optionally keeping only the ORCIDs a
publisher supplied. It says nothing of profiles without an ORCID. Score
before and after any change to the model or the selection.

**Demos.** `scripts/demo_toy.py` runs on a handful of invented
publications. The demo on real data (one institution's units, two
sources, with its scoring and benchmark scripts) is not part of this
repository: it downloads from that institution's services and lives with
its pipeline. `must_link` / `cannot_link` frames inject labelled pairs as
hard constraints (the run → review → label → re-run loop).

## Architecture

The algorithm is `init → (mcmc → candidates → verdicts)^n → mcmc →
output`, and
`resolve()` in `api.py` is all of it, top to bottom. There is no
separate loop function on purpose: the repetition is the algorithm, not
a step of it. The three packages are what `resolve` calls.

```
setmatch/
├── api.py           # resolve(): flat settings → configs (from_settings(locals())),
│                    #   init, the rounds, output; ResolveResult
├── report.py        # output: build_frames → the *_frame builders
├── config.py        # ModelConfig, InferenceConfig, VerdictConfig,
│                    #   ConvergenceConfig (internal)
├── types.py         # Ref(source, id), canonical Pair (Pair.of), DisjointSet
├── errors.py        # ValidationError, ConstraintError
├── jsonl_cache.py   # JsonlCache: keyed cache on an append-only JSONL file
│                    #   (the judge's answers, the demo's downloads)
│
├── model/           # init: WHAT is inferred (+ incorporating verdicts each round)
│   ├── inputs.py    #   prepare_inputs + frame validators, Verdict, normalize_doi
│   ├── names.py     #   NameIndex: normalisation, tokens, IDF, priors, display names
│   ├── evidence.py  #   MatchFactor (match_factors), CooccurrenceIndex, compute_priors
│   └── partition.py #   PartitionBasis (+ with_verdicts overlay) → PartitionModel
├── inference/       # mcmc: the posterior (exact when small)
│   ├── run.py       #   InferenceRun: the engines of a model, alive for a run
│   ├── terms.py     #   a component's indexed energy terms
│   ├── exact.py  mcmc.py  posterior.py
│   └── identity.py  #   a component's fingerprint and its RNG stream
└── verdicts/        # candidates + verdicts: questioning the posterior
    ├── selection.py #   select_candidates
    ├── judge.py     #   Judge protocol, Candidate (question), Answer, ask()
    └── llm.py       #   OpenAICompatibleJudge(client, model, request_options)
                     #   prompt, parsing — nothing endpoint-specific, no env reading;
                     #   the model and its reasoning effort are the caller's choice
```

Dependency order: `types`/`errors`/`config` → `model/` → `inference/` →
`verdicts/` → `report` → `api`. `model/` knows nothing of inference,
`inference/` nothing of the judge; only `resolve` uses both. Its body:
`prepare_inputs` (validate + refs) → `build_partition_basis` →
`with_verdicts` → `InferenceRun` (per component — exact ≤10 profiles,
else a sampler; built once) → loop: `advance` → `posterior` →
`select_candidates` → `ask` → `add_weights` → `report.build_frames`. The body is kept to those steps on purpose:
bookkeeping belongs in the functions it calls.

## Core semantics

**Sample space.** Partitions whose every block induces a connected
subgraph of the **constraint graph** (edges ∪ must-link pairs).
Must-link co-blocked, cannot-link never co-blocked (even transitively)
are hard constraints; verdicts, priors, co-occurrence are soft and
revisable. Constraint consistency is checked once in `prepare_inputs`;
verdicts conflicting a hard pair are dropped with a warning there — the
one screening point, `with_verdicts` assumes it; hard pairs are excluded
from judge selection and review lists. Verdicts travel as
`Verdict(pair, same_person, reliability)` — a judge's `Answer` to a
`Candidate`, stamped with a reliability by `ask`; the frame form exists
only at the input (`verdicts_from_frame`) and output
(`report.verdicts_frame`) boundaries.

**Energy** (target density ∝ exp(−E), lower = more likely):
`E(π) = −[Σ_f s_f(π)·logit(r_f) + Σ_{co-blocked weighted pairs} w]`

- `s_f` = fraction of the smaller author set of factor f co-blocked with
  the other side (partial satisfaction); partition-independent
  `log(1−r_f)` terms are dropped.
- Pair terms: one additive log-odds per weighted pair — inference sees
  weights plus support (`edges`), never evidence kinds. Prior =
  structural base (summed match log-odds, `logit(min(1/d, 1/2))` per
  match, d = the larger number of counterparts the pair's two endpoints
  keep among that match's edges — how many pairs compete, a penalty and
  never a reward, so a pair with nothing competing is neutral and the
  match's reliability is counted once, in the factor; `logit(0.3)` with
  no match) + name lift
  (`logit(0.5 + (name_reliability − 0.5)·score^0.25)`, default
  `name_reliability` 0.99, when names share an informative token,
  nothing at zero overlap; score = max weighted overlap over all
  name-variant pairs).
- Verdicts: "same" attracts (+logit r), "different" repels. One term
  per evidence channel: a pair's weight is its structural base plus one
  reading of the names — the summed verdict log-odds when decided, the
  name lift otherwise. The verdict **supersedes the lift** (the judge
  saw the names; stacking would double-count) and **keeps the base**
  (the judge did not see the structure). `PartitionBasis` holds
  `base_logit` and `name_lift` apart for this. A "yes" on a non-edge
  still creates the edge (same-person-twice recovery) at the default
  base; a "no" on a non-edge carries the verdict alone.
- Co-occurrence is negative evidence, not edges: shared publications
  never create edges or nodes; their weights merge per component into
  `pair_logit` in `components()` — before fingerprinting, so the RNG
  streams cover them. Must-link (always co-blocked) and cannot-link
  (never) pairs skip the weight — it would be constant.
- Support ≠ weights: a weighted pair need not be an edge (co-occurrence
  pairs; a "different" verdict on a non-edge scores without making it
  an edge).
- Must-link pairs are constraints, not weights — absent from
  `pair_logit` entirely (a weight would corrupt the launch-state Gibbs
  proposal), reported at 1.0.

**Decomposition unit: the constraint graph.** `components()` couples
profiles through edges AND must-link AND cannot-link pairs — a
cannot-link pair couples components with no edge between them.

**Distinct profiles (2026-11-26).** `resolve(distinct=...)` lists
profiles known to be all different people (the pipeline's case: the
entries of a person register).  Two of them are never **compatible**,
so the rule of compatible profiles keeps them apart in both engines
with no mechanism of its own; an edge between two is dropped at the
build and kept in `PartitionBasis.distinct_links`, which the
`review_distinct` frame reports (name overlap, profiles linked to
both) — setmatch does not correct the list, it shows where it looks
wrong.  It is every pair made cannot-link without the n² pairs, and
unlike cannot-link pairs it does **not** join components: two profiles
no chain of edges connects never share a block, so there is nothing to
couple (joining would make one component of the whole list).  One list
only; several independent lists would need a group column — not built,
no use yet.

**`Posterior`.** `blocks` (block marginals), `pair_probability(e)` (Σ
P(B) over co-holding blocks; must-link reads 1.0), `point_partition`
(MAP per exact component; per MCMC chain the lowest-energy visited
state, **tidied** — `_tidy`: each profile in turn takes the block it
fits best, the options of the single-profile move, until none improves;
energy only goes down, the state stays supported, deterministic. Why:
the best of a random walk is not an optimum, and in a component of
hundreds of profiles it carried local leftovers that contradicted the
pair probabilities — on the 28 units, one profile sat in another
person's block at P = 0.05 while a 0.82 pair with a "yes" verdict
was apart. Replayed with the tidy-up: pairs ≤ 0.1 shown together
9 → 3, pairs ≥ 0.5 shown apart 10 → 7, of 12,197. A tidied block need
not be a row of the block marginals. Each pass also parts a block along
its negative-weight links when that lowers the energy
(`_split_along_negative_links`): one profile at a time cannot undo two
groups stuck together, each member being held by its own group —
one person's five spellings and another's four sat in one block through
a pair at 0.06 that the judge had called different. Replayed on the 28
units: pairs ≤ 0.1 shown together 11 → 3, pairs < 0.5 together
51 → 39, no pair ≥ 0.5 newly apart, ORCID recall unchanged).
Per component, block probabilities sum to the expected number of blocks,
not 1. Singleton P = P({u}); the partition frame carries the full
profile universe.

**Name similarity stays within a source.** Name-token overlap creates
edges only within a source; cross-source pairs come from
publication matches only (deliberate; a one-line change if ever needed).

**Schema rule.** Every frame with profile ids carries a source column,
always required. Unary: `profile_id` + `source`; pairs:
`profile_id_1`/`source_1`/`profile_id_2`/`source_2` — inputs and outputs
alike, so a row of `review_pairs` or `pair_probabilities` is a valid
`must_link` / `cannot_link` row as it stands. Publications follow the
same shape: `publication_id` + `source`, and `publication_id_1`/
`source_1`/`publication_id_2`/`source_2` for `publication_matches` (in)
and `review_publications` (out). Frame shapes live in the
`report.py`/`model/inputs.py` docstrings. `str(ref)` = `source:id`; `_1`
and `_2` are endpoint positions and carry no meaning. The tests label
their sources `a`, `b`, `c` through `helpers.stack`.

## Split-merge sampler (`inference/mcmc.py`)

Jain & Neal (2004) restricted-Gibbs split-merge, with our extensions:

- Seeds uniform and fixed per move; launch labels **fresh per move**
  (colliding with real block ids corrupts lookups).
- Constraints = zero target density: intermediate launch states may
  violate constraints; proposals off the support are rejected (the
  paper's "restricted" is the scan, not the partition space).
- Warm start: must-link groups, then positive-`pair_logit` pairs merged
  along real edges; biases the start state only, never the target.
- No CRP prior — the partition energy alone.
- No fixed chain length (`run`): the chain is read in windows of
  doubling length, the moves before the first discarded, and stops when
  two consecutive windows agree by `pair_probabilities_agree`
  (`decision_threshold`, `convergence_tol`), which is why
  `infer_posterior` takes the `ConvergenceConfig` too. The
  posterior is the two windows pooled. Bounds, in moves per profile:
  `mcmc_min_moves_per_profile` (first comparison) and
  `mcmc_max_moves_per_profile` (cap; reaching it counts the component in
  `Posterior.unsettled` → `stats.unsettled_components`). Every move is
  recorded (a rejected one lengthens the state's dwell), so there is no
  thinning and no burn-in setting. Tests that gate the sampler set
  min = max, a fixed length — as do the stretches between two batches
  of questions (see *One run with stops*).
- **A move costs what it touches, not the size of the component.**
  An accepted move reports the profiles it relabelled and its change in
  energy; `run` credits a block with the moves it lasted when it ends,
  keeps the energy as a running sum, and keeps a window's best state as
  the labels to put back into the current one. The factors are kept
  counted (`FactorCounts`, `terms.py`: per factor and block, the authors
  of each side, and how many are matched); every write to the state goes
  through `_move` so the counts follow. Never write `block_of` directly
  once the chain runs.
- Three operations, alternating split-or-merge / single profile:
  split a block, merge two, and **move one profile to another block**
  (`_try_reassign`; a block of its own counts as one). The third is a
  Gibbs step — stay, join a block it has an edge into, or stand alone,
  drawn ∝ exp(−E), always accepted. Exact because the options are the
  same from whichever of them the profile sits in: it moves with its
  must-link unit, only stays if what it leaves behind would be
  disconnected, and never joins a block holding a cannot-link partner.
  Why it exists: split-merge alone hands a profile over only through a
  state it fits worse. On the toy demo (12 profiles, pairings of the
  same people competing) the chain sat in the warm-start pairing at any
  affordable length — A–1 at 0.81–0.94 where the exact posterior puts
  A–3 at 0.63; with the move it is within 0.05–0.15 of exact at the
  default cap (`test_chain_reaches_the_other_pairing`). What is left
  there is ordinary sampling noise — the worst error halves when the
  chain gets four times longer (mean over ten seeds: 0.15 at 800 moves
  per profile, 0.05–0.07 at 3,200, 0.04 at 12,800) — so it is a matter
  of length, not of a missing move.
- Anything that feeds the random draw must not iterate a set built
  from `Ref`s or `Pair`s (their hash order differs per process): the
  move reads `neighbours` (sorted), not `adj`. Guarded by
  `test_output_is_the_same_in_every_process` (two interpreters, two
  hash seeds, `helpers.chained_frames` — an input on which the bug
  showed; the toy and the same-name cliques hide it, because their
  neighbour sets iterate in one order however they are built).
- Parallel: `resolve(workers=N)` spreads the samplers over N worker
  processes for the run (`InferenceRun`; exact components stay
  in-process). A sampler must stay where it is from one stop to the
  next, so each process is a one-worker pool that keeps its samplers in
  a module global (`run._HELD`); the largest components are placed
  first, each in the process with the least to do. Bit-identical for
  any N by design — the per-component stream above is what makes it
  so. A component drops its
  co-occurrence index once the weights are merged, so it is small to
  send. Worker processes re-import the main module (spawn), so the
  caller needs a real script file with a `__main__` guard; running from
  standard input breaks the pool. One chain cannot be split: the largest
  sampled component is the floor on the run time.
- Speed, with results bit-identical for a given seed: the launch state
  is written into `block_of` during a move (plain list reads; a
  rejected move writes the old labels back; `members` holds the chain
  state throughout), and a state is scored and turned into blocks once,
  then only counted while rejected moves leave it unchanged (`dwell`).
  A Gibbs step walks a profile's weighted pairs once for both groups
  (`weighted`), and a region's energy reads only the pairs inside it,
  each once (`weighted_above`) — a pair leaving the region is never
  co-blocked, because the region's labels are its own. The region sum
  runs in region order, not in a fixed order of terms: same output on
  everything measured, but a change there can move a sum's last bit.
  When touching the sampler, check bit-identity on fixed seeds before
  and after — set iteration order feeds the random stream, so how a
  member set is built matters (`order` in `_launch`).
- RNG: per-component stream from seed + fingerprint (sha256 over a
  canonical serialization — never `hash()`), so a component's chain
  is independent of the order of the components and of the process it
  runs in. A chain lives through the run: with a judge, a component's
  result depends on the seed, the component and the answers that
  reached it, in their order; a component no answer touches is what a
  plain run gives, to the bit. Reading a chain (`posterior`) draws
  nothing and puts its state back, so how often it is read changes
  nothing.

## Rejected designs (do not re-litigate)

- Posteriors fed back as next-round priors (drifts to saturation).
- Nudging probabilities directly (a state is a configuration;
  probabilities are output frequencies).
- Edge-subset sampling (a different model; parked).
- ~~Warm-starting chains from last round's state~~ — adopted
  2026-11-26 as *One run with stops* (above). The objection was that a
  component's posterior would depend on the rounds before it and not on
  `(seed, component)` alone; that is accepted (it depends on the
  answers, which is the point), and independence from the number of
  workers is kept.
- A swap move (two profiles in different blocks exchange places):
  built and measured on the toy 2026-11-17, no gain over giving its
  turn to the single-profile move at any length, removed.

## Invariants & gotchas

1. Decompose on the constraint graph, not on the edges alone.
2. The split's must-link check is restricted to the moved region.
3. Must-link groups can be mixed-source — derive composition from member
   sources, never from a per-side flag (there are no sides: any number of
   sources).
4. Co-occurrence is negative *likelihood* evidence, so likelihood
   evidence can correct name priors.
5. 1-node components always take the exact path (MCMC needs ≥2 profiles);
   isolated profiles report P({u}) = 1.0, no self-loop sentinel.
6. `pandas.astype(str)` turns NA into `"nan"` — null-guard first.
7. Colliding same-name people mix slowly — a mixing gate, not a
   precision gate.
8. Loop re-validation is idempotent: decision frames carry explicit
   source columns, refs rebuild deterministically.
9. A chain that has not moved looks settled: the stopping test compares
   two stretches of one chain, and two stretches of a stuck chain agree.
   `mcmc_min_moves_per_profile` is the only guard; `unsettled` counts
   chains that reached the cap, not chains that are wrong.

## Verification

```bash
./venv/bin/python -m pytest tests/ -q --tb=line   # ~2 min, run sparingly
./venv/bin/ruff check setmatch tests scripts
```

`tests/test_inference_equivalence.py` gates the sampler against an
independent exact reference (`tests/reference.py`) across seeds — must
pass before any data re-run. Batch edits; don't run the suite after
every change.

Test files mirror the package: `test_model_inputs`, `test_model_names`,
`test_model_evidence`, `test_model_partition`, `test_inference`, `test_inference_equivalence`,
`test_verdicts_selection`, `test_verdicts_llm`, `test_report`,
`test_config`, `test_jsonl_cache`, `test_api` (`resolve` end to end). `helpers.py` holds the
input builders shared by several files; `reference.py` the independent
exact reference. Almost all the run time is in the two inference files;
the rest runs in a few seconds.

## Next work (agreed, in order)

1. **Asymmetric verdict reliability — decided 2026-11-10, not
   implemented.** Judge-side: "same" reliability 0.8 < "different" 0.95
   (per-direction `Verdict.reliability`; frames round-trip it; cached
   verdicts adopt new values on re-read without re-asking). Rationale: a
   names-only "yes" mostly restates the name prior and its errors are
   one-sided on collisions; a "no" encodes discrimination (incompatible
   initials) the token model cannot represent. Watch: a weak "yes"
   lowers decided pairs whose name lift was stronger (lift tops out at
   logit 0.99, above any verdict — a calibration mismatch between the
   two readers of names); fallback if it bites: "a yes confirms but
   never undercuts the lift".
2. **Co-author-signature factor.** IDF-weighted co-author-set overlap as
   a log-odds lift (same shape as the name lift; `CooccurrenceIndex`
   already carries both directions) — the term that separates
   same-surname profiles with disjoint co-author pools, scaling without
   new asks.
3. **Informative-ask stopping rule.** `max_rounds` is the fallback,
   not the main stop: stop when `P(ask flips the pair) × P(verdict
   correct)` < tolerance, so structurally blind asks (identical names)
   stop keeping the loop alive. Composes with (1).

## Parked / open ideas

- Three model changes since the last full data run (LLM judge on), so
  earlier quality figures predate them: verdict semantics
  (2026-11-10: lift superseded, base kept); the structural base
  (2026-11-12: capped at neutral — a lone 1-v-1 match now gives its
  reliability, 0.95, where it gave 0.997); and a match's edges
  (2026-11-12: name-overlapping cross pairs only, base counted over
  them).

- Calibrate name-lift magnitude + verdict reliabilities (~40 decided
  pairs per run — thin); evaluate `default_base_prior=0.05` (config-only).
- Asymmetric publication factors: min-side normalization is too easy for
  huge-conference matches (48 vs 2 authors).
- One k-way factor per publication group, replacing the pairwise factors
  that over-count publications present in three or more sources.
- Cross-source name-only edges (see above).
- At ~50K publications/side (real target): name-pair blocking,
  component-size-aware reporting.  First contact with that scale on
  2026-11-24: the papers of large collaborations are what breaks it, not
  the number of publications. Time a plain run on fixed inputs before
  and after any change aimed at speed.
- LLM-side efficiency (if judge latency dominates): parallel requests,
  batched prompts, retry failed pairs, influence-scored asks.
- Fix `demo.py`'s `load_env` for inline `#` comments.

## Results so far (summary)

Measured on one institution's data, 2021–2026: two bibliographic sources, the institution's own repository (with staff identifiers on part of the authors) and OpenAlex. The dated log of the runs, with the cases, is kept with that institution's data and not here, since it names people.

- **Size and time.** 66,000 publications, 2.3 million authorships, 297,000 author profiles, of which 218,000 remain once the large publications are reduced (`large_publication_authors`, 300): about 36 minutes with 8 workers and 5,000 questions to the judge (40 stops of 125). The same data without that reduction held one component of 50,000 profiles that never settled, and a run took 2 to 3.5 hours.
- **A small benchmark** (three units, 3,600 profiles, plain run): 69 s with one worker at first, 20 s after the single-profile move, 13 s with 4 workers; the output is identical whatever the number of workers.
- **Between the two sources, the task proper.** Scored against ORCID, which the model never sees, on 28 units: recall 113 of 114, precision 113 of 119 (95%); with publisher-supplied ORCIDs only, 85 of 86 for both. Against a table of 432 links checked by hand, 97.5% were found without using it.
- **Within one source it is much weaker.** Two OpenAlex author IDs merged as one person: recall 42 of 70, precision 42 of 200 on the same run. Most such merges are authors of large collaborations who share a surname and an initial. The reference is itself noisy there (OpenAlex gives one ORCID to several profiles, and several to one person), so these figures are a lower bound, but the direction is not in doubt.
- **What the judge's answers taught.** Pairs that share a word and whose initials clash ("Chen, G." ~ "Chen, H. Y.") were merged with confidence and are almost never one person: the judge said "same" to 3% of 2,413 asked, against 78% for agreeing initials and 83% for names with nothing left to compare. Answers on clashing initials are therefore shared across all such pairs; the other classes are learned word by word. Known cost: a changed family name is a clash and needs a shared publication, a must-link or a "same" answer.
- **What the caller must supply.** Identifiers known to be distinct people (`distinct`) and known links (`must_link`, `cannot_link`) matter more than any tuning: a wrong identifier in the input pulls a stranger's profile in, and a profile that mixes several people in the source cannot be split by the model.
