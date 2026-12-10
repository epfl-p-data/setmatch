# setmatch

[![PyPI version](https://img.shields.io/pypi/v/setmatch.svg)](https://pypi.org/project/setmatch/)
![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Tests](https://github.com/epfl-p-data/setmatch/actions/workflows/tests.yml/badge.svg)](https://github.com/epfl-p-data/setmatch/actions/workflows/tests.yml)

**Which author profiles are the same person?** setmatch answers that for
publication data: within one source (duplicate profiles) and across
several (the same researcher in a repository, in OpenAlex, in Scopus…).

You give it publications and their authors, as two tables. It returns,
for every plausible pair of profiles, the probability that they are one
person, the resulting groups, and lists of cases worth a human look. It
works from what the data shows: who signs with whom, which publications
the sources share, and how the names relate. It needs no training data.
What you already know (these two are the same, these two are not, these
identifiers are all different people) can be given as constraints, and
an LLM can optionally be asked about the pairs that remain doubtful.

The method is Bayesian: the probabilities are those of a model over all
ways of grouping the profiles, computed exactly for small groups and by
random sampling (Markov chain Monte Carlo) for large ones.

## Install

```bash
pip install setmatch
```

Python 3.10 or later. It depends on numpy, pandas and the `openai`
client (used only if you ask a judge).

## A first example

Two sources describe the same three papers, each with its own author
identifiers. One paper is by a Marc Dupont, the others by a Marie Dupont.

```python
import pandas as pd
import setmatch as sm

# Two sources describing the same three papers, with their own author IDs.
publications = pd.DataFrame({
    "publication_id": ["r1", "r2", "r3", "o1", "o2", "o3"],
    "source":         ["repository"] * 3 + ["openalex"] * 3,
    "doi":            ["10.1/a", "10.1/b", "10.1/c"] * 2,
})
authorships = pd.DataFrame({
    "publication_id": ["r1", "r1", "r2", "r2", "r3", "o1", "o1", "o2", "o2", "o3"],
    "source":         ["repository"] * 5 + ["openalex"] * 5,
    "profile_id":     ["p1", "p2", "p1", "p3", "p4", "A1", "A2", "A1", "A3", "A4"],
    "name":           ["Dupont, Marie", "Larsen, Nova", "Dupont, M.", "Okafor, Chidi", "Dupont, Marc",
                       "Marie Dupont", "Nova Larsen", "M. Dupont", "C. Okafor", "Marc Dupont"],
})

out = sm.resolve(publications, authorships, seed=42)
print(out.partition.sort_values(["block_id", "source"]).to_string(index=False))
print()
print(out.pair_probabilities[["name_1", "name_2", "probability"]].round(3).to_string(index=False))
```

```
 block_id     source profile_id          name
        0   openalex         A1     M. Dupont
        0 repository         p1    Dupont, M.
        1   openalex         A2   Nova Larsen
        1 repository         p2  Larsen, Nova
        2   openalex         A3     C. Okafor
        2 repository         p3 Okafor, Chidi
        3   openalex         A4   Marc Dupont
        3 repository         p4  Dupont, Marc

     name_1        name_2  probability
  M. Dupont    Dupont, M.        0.999
Marc Dupont  Dupont, Marc        0.999
Nova Larsen  Larsen, Nova        0.998
  C. Okafor Okafor, Chidi        0.976
```

Each profile of one source is paired with its counterpart in the other,
and the two Duponts stay two people: they share a surname and an
initial, but no publication and no co-author.

## What you give it

```python
out = sm.resolve(
    publications,                # columns: publication_id, source [, doi]
    authorships,                 # columns: publication_id, profile_id, source [, name]
    must_link=df_same,           # optional: profile_id_1, source_1, profile_id_2, source_2
    cannot_link=df_different,    # optional, same columns
    distinct=df_register,        # optional: profile_id, source
    seed=42,
)
```

The two input frames hold every source together, told apart by the
`source` column.  The labels are yours (`"repository"`, `"openalex"`,
…) and there can be any number of sources: one is a duplicate search,
two or more are also reconciled with each other.  If your data is one
frame per source, stack it:

```python
publications = pd.concat([pubs_x.assign(source="x"), pubs_y.assign(source="y")])
authorships = pd.concat([auths_x.assign(source="x"), auths_y.assign(source="y")])
```

Publications are matched across sources by DOI, or by a
`publication_matches` frame when you pass one (`publication_id_1,
source_1, publication_id_2, source_2`, optionally `reliability` and
`method`).  Matches are pairwise: a publication present in three or more
sources contributes one factor per pair of its copies, which counts it
somewhat more than its information warrants.  With one or two sources
there is no such over-count.

### What you already know

Three optional tables carry certainties, which the model never revises:

- `must_link`: two profiles are one person.
- `cannot_link`: two profiles are not.
- `distinct`: a list of profiles known to be all different people, such
  as the entries of a staff register with one entry per person.

They matter more than any setting. A wrong identifier in the input pulls
a stranger's profile into a group, and a profile that already mixes
several people in the source cannot be split by the model.

`must_link` / `cannot_link` pairs are excluded from judge selection and
from `out.review_pairs` — they are settled by definition, which is what
makes the run → review → label → re-run loop terminate (label the pairs
you checked, pass the CSV back in, re-run).  Every pair frame, in and
out, uses the same four columns — `profile_id_1, source_1, profile_id_2,
source_2` — so rows of `review_pairs` or `pair_probabilities` are valid
`must_link` / `cannot_link` rows as they stand; the extra columns are
ignored.

Sources that share no publication are still reconciled through one they
both overlap with: a block only has to be connected, so a profile matched
to a second, which is matched to a third, can join all three.

### Settings

Every setting is a keyword argument of `resolve` with a default; they
fall into four groups — the model (priors, `name_edge_threshold`,
evidence reliabilities), the inference budget (`mcmc_*`,
`exact_max_nodes`), candidate selection (`judge_batch_size`,
`confident_p`, `uncertain_p`) and convergence (`max_rounds`,
`decision_threshold`, `convergence_tol`).  `help(sm.resolve)` lists them.

A sampled component has no fixed number of moves.  Its chain stops when
its pair probabilities stop moving — the convergence test of the rounds,
applied to two consecutive stretches of the chain — so a component with
strong evidence costs little.  `mcmc_max_moves_per_profile` caps what a
component may cost, and `out.stats.unsettled_components` counts the
chains that reached the cap first: their probabilities are rougher than
`convergence_tol`.  The test cannot tell a chain that has settled from
one that has not moved yet; `mcmc_min_moves_per_profile`, the earliest a
chain may stop, is the guard.

`workers=N` samples the components in N processes.  It changes the run
time only: the components are independent and each chain's random stream
is derived from `seed` and the component itself, so the output is
bit-identical for any number of workers.  A single large component still
runs on one core.  With `workers` above 1, call `resolve` from a script
file under `if __name__ == "__main__":`.

## What you get

| Attribute of the result | What it holds |
|---|---|
| `out.partition` | The resolved groups: one row per profile with its `block_id` |
| `out.pair_probabilities` | One row per plausible pair, with the probability that it is one person |
| `out.block_probabilities` | The probability of each group as a whole |
| `out.review_pairs` | Confident pairs whose names clearly disagree: check by hand |
| `out.review_publications` | Publications matched across sources with no author in common |
| `out.review_unlinked_authors` | Authors of a matched publication with no counterpart on the other side |
| `out.review_distinct` | Pairs of `distinct` profiles the data would have linked: one person entered twice shows up here |
| `out.verdicts` | The judge's answers, reusable as input |
| `out.stats` | Timings and what was left unsettled or out |

`out.to_csv(folder)` writes them all.

In detail:

`out.pair_probabilities` is one row per edge with columns
`profile_id_1, source_1, name_1, profile_id_2, source_2, name_2,
probability, supporting_publications` — the same-person relation is
symmetric, so position carries no meaning.  `out.block_probabilities` is the
block-marginal distribution, the unified product: one row per profile
membership (`block_rank, source, profile_id, name, probability`), the
probability that the group is a block of the true partition.
`P(u ~ v)` is the total probability of the blocks containing both; a
profile's singleton probability is its single-member block's entry.
Exactly-enumerated components report every block; MCMC components the
blocks their chains visited.  `out.partition` is the resolved point
estimate — the posterior's own partition (MAP per exactly-enumerated
component; per MCMC component the lowest-energy state the chain visited,
tidied by letting each profile move to the block it fits best until
none can improve), one row per profile with its block; every block is a
supported group (connected, must-link pairs together, cannot-link pairs
separated).  A block is usually a row of `block_probabilities` as well,
but the tidy-up can form one the chain never visited as such.
`out.verdicts` is the judge verdict log (round-trips as the `verdicts`
input).  `out.review_pairs` flags
strong pairs whose names clearly disagree — profile pairs to check by
hand — and `out.review_publications` flags publication pairs joined by a
publication match but supported by no author match — publications to check by
hand.  `out.review_unlinked_authors` is the model's known blind spot made
visible: authors of a matched publication who have no name counterpart
on the other side, and so no edge from that match.  If such an author does have a counterpart there under
a changed or transliterated name, no evidence can bring the two together
— only a `must_link` row can.  Most rows are harmless (the counterpart is
simply absent, as with a truncated author list).  `out.stats` is typed: per-phase timing (`out.stats.timing`),
and `unsettled_components`.  Name columns show the most
frequent spelling per profile (short id when a profile has no name).

## Asking a judge

The algorithm is `init → (mcmc → candidates → verdicts)^n → mcmc →
output`, and `resolve` is all of it.  With a judge, the sampling is one
run with stops, and nothing is built again on the way.  Each component
keeps its chain for the whole run.  Every
`mcmc_moves_per_profile_between_asks` the chains stop, the candidates
worth asking about are selected and sent to the judge ("are these two
profiles the same person?"), and the answers reach the chains as
changes of weight: a chain goes on from the state it is in.  What it saw
before was drawn under the old weights, so a component the answers
touch counts afresh; one they leave alone keeps what it has, and is not
run again once it has settled.  Where a chain starts does not change
what it converges to, so nothing is counted twice.  The chains stop for
questions as long as there is a candidate to ask, at most
`max_rounds - 1` times; then every component runs until it is done, so
everything reported is sampled with every verdict in.  A pair is asked
at most once, so the judge gets at most
`(max_rounds - 1) * judge_batch_size` questions: those two settings are
the ask budget.  The questions do
not stop because the last answers changed little; that says nothing
about the pairs not yet asked.  Each batch logs how many of its answers
went against what the chains held.  The judge is asked about several
pairs at once (the `parallel` argument of `OpenAICompatibleJudge`: set
it to what the endpoint allows your key).

A round's batch is a mix of the reasons to doubt the posterior, taken
in turn so that none starves the others: pairs it is confident about
although the names clearly differ (little overlap, or initials that
clash, as in "Hugo Moreau" and "Gaspard Moreau"); pairs inside a
big block of its current partition (three profiles or more claimed to
be one person — often on a shared surname alone), the next question
going to the block that has had the fewest per member, so that every
block is asked about and larger ones more; and undecided pairs, nearest
the decision boundary first.

```python
from openai import OpenAI

judge = sm.OpenAICompatibleJudge(
    OpenAI(base_url="https://my-endpoint/v1", api_key="..."),
    model="my-model",
    request_options={"temperature": 0.2},   # optional: passed to every request
    cache_path="llm_cache.jsonl",
)
out = sm.resolve(
    publications, authorships,
    judge=judge,                 # any Judge implementation works in its place
    max_rounds=6,
    judge_batch_size=200,
    seed=42,
)
```

The client is yours: any OpenAI-compatible endpoint, with your own
timeout and retry settings.  `request_options` go to every
chat-completions request (`temperature`, `top_p`, `max_tokens`,
`extra_body` for server-specific fields, …); left out, the server's
defaults apply.  The library reads no environment variable and no
`.env` file: where the endpoint and its key come from is the caller's
business, and the model
and its sampling options are arguments, chosen together.

An answer also says something of the pairs not asked.  Pairs whose names
share the same words, with initials that relate the same way (agreeing,
agreeing in part, clashing, or absent), are one kind of name match, and
the judge's answers on some pairs of a kind set how much that kind is
worth for the rest: the assumed `name_reliability` counts as
`name_reliability_strength` answers and the real ones are averaged in.
After a few "different" answers, sharing that name stops being a reason
to merge two profiles.  It never becomes a reason to separate them: a
matched publication or a "same" verdict still brings two of them
together.

A request that fails (endpoint down, bad key, a timeout after the
client's own retries) stops the run with the client's error: a run that
ended normally without its judge would look like a finished result.  An
empty or unparseable reply is different — the judge is there but has no
answer for that pair, which is skipped.

The judge's answers are kept on disk, one line per question, so
repeated runs do not ask again and a run stopped by a failed request
resumes from the answers already received.  A question is the two lists
of name variants the judge is shown, and nothing else: changing the
model, the `request_options` or the prompt's wording keeps the answers,
and a profile that gains a spelling is asked about again.  The file is
plain JSON lines, meant to be corrected by hand:

```json
{"names_1": ["Moreau, Hugo"], "names_2": ["Gaspard Moreau"], "same_person": false, "by": "human"}
```

`by` is the model that answered, or whatever a person writes there.
When a question has several lines the last one wins, so a verdict is
overruled by editing its line or adding one.  A line answers a question
about names and applies to every pair of profiles with exactly those
names; to settle two given profiles whatever their names, use
`must_link` / `cannot_link`.  Verdicts are
evidence, not truth: they enter the likelihood with weight
`verdict_reliability` and the model can override them with its own
evidence.  The library logs via `logging`
(`setmatch.inference.mcmc`, `setmatch.verdicts.judge`, …) — configure the
level in your CLI/notebook to follow the rounds.

## How it works

- Each matched publication produces a **set constraint** `{A, B, C} ↔ {1, 2, 3}`:
  the two author sets represent the same group of people, the individual
  mapping initially unknown.  The pairs that can be mapped to each other
  are the cross pairs whose names overlap (an author with no name at all,
  in a paper of up to 10 authors a side, can be mapped to anyone).
- Two profiles are **compatible** when their names have something in
  common — a word, or two long words one letter apart — or when an edge
  joins them (a must-link, a judge's "yes").  Only compatible profiles
  are ever one person: "Y. Zhang" and "Julien Lambert" are not,
  whatever chain of namesakes runs between them.  A must-link group is
  one person with all its names; a changed name with nothing in common
  with the old one needs a must-link.
- A global **same-person relation** over all profiles of all sources is
  inferred as a Bayesian posterior over partitions of the profiles.  Every
  block of a sampled partition must induce a connected subgraph over the
  edges and hold profiles that are compatible two by two; LLM verdicts enter the likelihood as soft evidence, and
  within-source co-occurrence (profiles sharing a publication) as negative
  evidence — a co-authored paper is a reason for two profiles to be
  different people, never an edge.
- **Priors** combine a size-dependent structural base for publication
  matches (the default sparsity prior otherwise) with a name-similarity
  lift from IDF-weighted token overlap (a `name` column) — scored as the
  best match over all name variants of each profile — added on the
  log-odds scale; the likelihood (shared publications, co-occurrence) is
  what corrects them.  A name alone does not merge two profiles: within
  a source, two profiles whose names match but who share no co-author
  and no counterpart in another source stay a possible pair, which the
  judge can be asked about, but the name adds no weight.
- **`must_link` / `cannot_link`** are hard constraints: probability 1 or 0,
  never revised by inference.  **`distinct`** (`profile_id, source`) is a
  list of profiles known to be all different people, such as the
  entries of a register with one entry per person: a `cannot_link`
  between every two, without writing the pairs.  The register can be
  wrong and the run does not correct it: `out.review_distinct` lists the
  pairs of distinct profiles the data would have linked, with how much
  their names share (`name_overlap`) and how many profiles are linked
  to both (`shared_links`) — one person entered twice shows up at the
  top.  Profiles with no edge at all are
  singleton components and appear in the block-probabilities frame at 1.0.
- **Large publications**: from `large_publication_authors` authors on,
  a publication counts only for its authors
  who also appear in a smaller one, and for those you name in `distinct`,
  `must_link`, `cannot_link` or `verdicts`.  The others, the members of
  a collaboration who sign nothing else, are left out of the run and of
  its results (`out.stats.left_out_profiles` counts them).  A paper with
  thousands of authors links each of them to every namesake on it, and a
  few hundred such papers tie tens of thousands of profiles into one
  component that takes hours to sample.  `None` keeps every author.
- The profiles fall into **components**: groups that no edge and no
  constraint connects to each other, so each can be worked out on its
  own.  A component of at most `exact_max_nodes` profiles is **enumerated
  exactly**:
  every way of grouping its profiles is scored.  A larger one is
  **sampled**: a chain of random moves — split a group in two, merge two
  groups (Jain–Neal 2004 split-merge), or move one profile to another
  group — visits the groupings in proportion to their probability, and
  the probability of a pair is the share of the chain's time it spent
  together.

## Terminology

| Concept | Name |
|---|---|
| A database | **source** — a label of your choice, in a `source` column; any number of them |
| The entity being resolved | **profile** — a `Ref(source, id)` |
| One row of authorship | **authorship** = (publication, profile) |
| A profile's id column | **`profile_id`** (pairs: `profile_id_1` / `profile_id_2` + sources) |
| Cross-source link via one publication | **publication match** |
| Any two profiles | **pair** |
| A pair the model allows to be one person | **edge** (otherwise a **non-edge**) |
| A pair selected to be sent to the judge | **candidate** |
| Hard same-person pair (human label) | **`must_link`** — probability 1, never revised |
| Hard different-person pair (human label) | **`cannot_link`** — probability 0, never revised |
| Profiles known to be all different people | **`distinct`** — no two ever grouped |
| Soft LLM answer | **verdict** ("yes"/"no" + reliability) |
| The thing that answers | **judge** (the LLM oracle; concrete class `OpenAICompatibleJudge`) |

## What to expect

Measured on one university's data (66,000 publications, 297,000 author
profiles, its repository against OpenAlex):

- **Between two sources it works well.** Scored against ORCID, which the
  model never sees: 113 of 114 known links found, 113 of the 119 it
  proposed correct.
- **Within one source it is much weaker.** Two profiles of the same
  source merged as one person were right about one time in five on that
  data; most were authors of large collaborations who share a surname
  and an initial. Treat within-source merges as suggestions.
- **Large collaborations are the hard case.** Papers with hundreds of
  authors tie everyone to every namesake; see `large_publication_authors`.
- **Time.** About 36 minutes for that data with 8 processes and 5,000
  questions to a judge.

## Development

```bash
git clone https://github.com/epfl-p-data/setmatch.git && cd setmatch
pip install -e ".[dev]"   # the library, with pytest and ruff
pytest tests/ -q        # test suite
ruff check setmatch tests scripts
```

Layout: `setmatch/` follows the algorithm — `api.py` holds `resolve`,
which is the algorithm; `model/` builds what is inferred (inputs, names,
evidence, the partition model); `inference/` computes the posterior
(exact or MCMC); `verdicts/` selects candidates and asks the judge;
`report.py` builds the output frames — plus `scripts/demo_toy.py`, a
run on a handful of invented publications, and `tests/`.

## Licence

MIT. See `LICENSE`.
