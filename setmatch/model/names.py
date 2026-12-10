"""Name normalization, token-overlap scoring, and the name index for setmatch."""

from __future__ import annotations

import math
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Mapping
from itertools import combinations
from typing import Iterable, NamedTuple

import pandas as pd

from setmatch.types import Pair, Ref, logit, short_display_id

# Tokens shared by more than this many profiles are skipped as pair-
# discovery channels: a posting list of size k costs O(k^2) pair
# enumerations, and with the IDF weight at its floor such a token cannot
# carry a >= threshold weighted overlap on its own.  Two profiles whose
# entire shared overlap is capped tokens are never scored.
_MAX_DF = 100

# Characters that do not decompose usefully under NFKD, folded before it:
# umlauts expand to the Germanic digraphs, sharp s and the ae/oe ligatures
# to their spelled-out forms, and letters without any decomposition
# (ø, ł, đ, ı) map to their ASCII base.
_FOLD = str.maketrans({
    "ä": "ae",
    "ö": "oe",
    "ü": "ue",
    "ß": "ss",
    "æ": "ae",
    "œ": "oe",
    "ø": "o",
    "ł": "l",
    "đ": "d",
    "ı": "i",
})
# The plain fold: umlauts drop the diacritic (müller -> muller), as many
# sources do; tokenize_name emits both spellings so they meet on overlap.
_FOLD_PLAIN = str.maketrans({
    "ä": "a",
    "ö": "o",
    "ü": "u",
    "ß": "ss",
    "æ": "ae",
    "œ": "oe",
    "ø": "o",
    "ł": "l",
    "đ": "d",
    "ı": "i",
})


def _normalize(text: str, fold: dict[str, str]) -> str:
    """Lower-case, fold the special letters, strip accents, keep letters.

    NFKC first recomposes decomposed input (a + combining diaeresis, as some
    sources emit it) into the precomposed form the fold table expects; the
    fold runs before NFKD so umlauts become digraphs (or drop the diacritic)
    instead of a base letter plus a combining mark that would be stripped.
    """
    text = unicodedata.normalize("NFKC", text.lower())
    text = unicodedata.normalize("NFKD", text.translate(fold))
    return "".join(
        c if c.isalpha() else " "
        for c in text
        if not unicodedata.combining(c)
    ).strip()


def normalize_text(text: str) -> str:
    """Normalize a name string for token comparison.

    The transformation is conservative:
    - lower-cased;
    - umlauts become digraphs (ö -> oe);
    - other accents are stripped;
    - non-letters become whitespace.
    """
    return _normalize(text, _FOLD)


def tokenize_name(name: str) -> set[str]:
    """Tokenize a normalized name, dropping one-letter tokens.

    Hyphenated names are split ("Ben-Akiva" -> {"ben", "akiva"}); the
    normalization step already maps hyphens to whitespace.  Umlaut names
    emit both spellings — the digraph fold (müller -> mueller) and the
    plain fold (müller -> muller) — so sources that drop umlauts without
    the "e" still overlap the digraph spellings.
    """
    tokens: set[str] = set()
    for fold in (_FOLD, _FOLD_PLAIN):
        tokens |= {tok for tok in _normalize(name, fold).split() if len(tok) >= 2}
    return tokens


# Two words of at least this many letters that are one letter apart — one
# letter changed, or one missing — may be one word misspelled:
# "bertollini" / "bertolini", "denisenko" / "denysenko".  Only *may*: most
# such pairs are two names ("michael" / "michel", "francesca" /
# "francesco", "zhang" / "zheng"), so this never counts as a shared word —
# it creates no edge and adds no weight.  It only keeps two profiles
# compatible (:meth:`NameIndex.compatible`).  Shorter words are left out:
# "wang" / "wong", "li" / "liu".
_NEAR_MIN_LENGTH = 5


def one_letter_apart(a: str, b: str) -> bool:
    """Whether two long words differ by one letter changed or missing."""
    if a == b or min(len(a), len(b)) < _NEAR_MIN_LENGTH or abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    short, long_ = (a, b) if len(a) < len(b) else (b, a)
    return any(long_[:i] + long_[i + 1:] == short for i in range(len(long_)))


def words_compatible(
    words_1: frozenset[str] | set[str], words_2: frozenset[str] | set[str]
) -> bool:
    """Whether two sets of name words have something in common: a word,
    or two long words one letter apart.  A side with no word at all (no
    name, or initials only) is compatible with anything: nothing says
    who it is not."""
    if not words_1 or not words_2 or not words_1.isdisjoint(words_2):
        return True
    return any(one_letter_apart(a, b) for a in words_1 for b in words_2)


def spelling_keys(word: str) -> set[str]:
    """A long word and its forms with one letter removed: two words one
    letter apart have at least one of these in common, so an index on
    them finds the pairs that :func:`one_letter_apart` then confirms.
    Empty for a short word."""
    if len(word) < _NEAR_MIN_LENGTH:
        return set()
    return {word} | {word[:i] + word[i + 1:] for i in range(len(word))}


def _words_and_initials(name: str) -> tuple[tuple[tuple[str, str], ...], frozenset[str]]:
    """A name's words — each as its two spellings (digraph fold, plain
    fold; the same string unless it has an umlaut) — and its initials,
    the one-letter tokens :func:`tokenize_name` drops."""
    primary = _normalize(name, _FOLD).split()
    plain = _normalize(name, _FOLD_PLAIN).split()
    words = tuple((a, b) for a, b in zip(primary, plain) if len(a) >= 2)
    return words, frozenset(tok for tok in primary if len(tok) == 1)


class NameKind(NamedTuple):
    """What kind of name match a pair is: the words the two names share,
    and how their initials relate.

    ``initials`` compares, for each name, its one-letter tokens together
    with the first letters of the words the other name does not share
    (so "N." meets "Nikolas"):

    - ``"agree"``: the same letters — "C. H. Chen" ~ "Chen, C. H.",
      "Papadakis, N." ~ "Papadakis, Nikolas";
    - ``"partial"``: one name's letters are among the other's —
      "H. Cheng" ~ "H. L. Cheng", which may or may not be one person;
    - ``"clash"``: each has a letter the other lacks — "Chen, G." ~
      "Chen, H. Y.";
    - ``"none"``: a name with nothing left to compare — "Dupont,
      Marie" ~ "Marie Dupont".

    It carries no weight of its own: the overlap, the edges and the
    assumed lift ignore initials entirely.  It only says which pairs are
    alike enough for the judge's answers on some to speak for the others
    (:meth:`setmatch.model.partition.PartitionBasis.learned_name_lifts`),
    so that what clashing initials are worth is measured, not ruled.
    """

    words: frozenset[str]
    initials: str

    def __str__(self) -> str:
        return f"{{{', '.join(sorted(self.words))}}}, initials {self.initials}"


def _initials_relation(letters_1: frozenset[str], letters_2: frozenset[str]) -> str:
    if not letters_1 or not letters_2:
        return "none"
    if letters_1 == letters_2:
        return "agree"
    if letters_1 < letters_2 or letters_2 < letters_1:
        return "partial"
    return "clash"


def _has_informative_tokens(tokens: set[str]) -> bool:
    """Require at least one token long enough to be discriminative."""
    return any(len(tok) >= 3 for tok in tokens)


# Shape of the lift for partial overlaps: overlap ** _LIFT_EXPONENT scales
# the distance of the name probability from 0.5.  At 0.25 a high-quality
# partial match (overlap 2/3) keeps about 90% of the full lift.
_LIFT_EXPONENT = 0.25


def overlap_to_lift(overlap: float, reliability: float) -> float:
    """The name lift of a positive token overlap, as log-odds.

    ``reliability`` is the probability that two profiles with identical
    names (overlap 1) are the same person; a partial overlap moves that
    probability toward 0.5 along ``overlap ** _LIFT_EXPONENT``, and the
    lift is its logit.  So 0.5 gives no lift at any overlap, and below
    0.5 similar names count against.  Callers only pass overlaps > 0 —
    zero overlap adds no term.
    """
    scale = min(overlap, 1.0) ** _LIFT_EXPONENT
    return logit(0.5 + (reliability - 0.5) * scale)


def token_idf_map(names: Iterable[str]) -> dict[str, float]:
    """Inverse document frequency per name token.

    Tokens shared by many profiles (common given names such as "Rico") get a
    low weight; rare tokens (surnames such as "Dupont") get a high weight.
    """
    df_count: Counter = Counter()
    n = 0
    for name in names:
        n += 1
        for token in tokenize_name(name):
            df_count[token] += 1
    if n == 0:
        return {}
    return {token: math.log((n + 1) / (count + 1)) + 1.0 for token, count in df_count.items()}


def weighted_overlap_from_tokens(
    tokens_1: set[str], tokens_2: set[str], idf: dict[str, float]
) -> float:
    """IDF-weighted token overlap between pre-tokenized names."""
    if not tokens_1 or not tokens_2:
        return 0.0
    if not (_has_informative_tokens(tokens_1) and _has_informative_tokens(tokens_2)):
        return 0.0
    intersection = tokens_1 & tokens_2
    if not intersection:
        return 0.0
    num = sum(idf.get(t, 1.0) for t in intersection)
    denom = max(
        sum(idf.get(t, 1.0) for t in tokens_1),
        sum(idf.get(t, 1.0) for t in tokens_2),
    )
    if denom <= 0.0:
        return 0.0
    return num / denom


class NameIndex:
    """Name variants, pre-tokenized tokens, and IDF over the profile pool.

    Variants are grouped once (most frequent first) and every variant is
    tokenized once per profile, so scoring a pair costs
    lookups only.  The IDF is derived from the most-common variants.

    ``idf`` is injectable for tests; by default it is computed with
    :func:`token_idf_map` over the most-common variants.
    """

    def __init__(
        self,
        variants: Mapping[Ref, list[str]],
        idf: dict[str, float] | None = None,
    ):
        self._variants: dict[Ref, list[str]] = {
            ref: list(v) for ref, v in variants.items()
        }
        # All variants are tokenized once per profile, not once per scored
        # pair: ``_variant_tokens`` scores, ``_tokens`` (the union over
        # every variant) discovers.
        self._variant_tokens: dict[Ref, tuple[frozenset[str], ...]] = {}
        # Aligned with ``_variant_tokens``: each variant's words and
        # initials, for the kind of a match (:meth:`match`).
        self._variant_parts: dict[
            Ref, tuple[tuple[tuple[tuple[str, str], ...], frozenset[str]], ...]
        ] = {}
        self._tokens: dict[Ref, frozenset[str]] = {}
        for ref, vs in self._variants.items():
            if not vs:
                continue
            per_variant = tuple(frozenset(tokenize_name(v)) for v in vs)
            self._variant_tokens[ref] = per_variant
            self._variant_parts[ref] = tuple(_words_and_initials(v) for v in vs)
            union: set[str] = set()
            for toks in per_variant:
                union |= toks
            self._tokens[ref] = frozenset(union)
        # IDF stays derived from the most-common variants: tokens seen only
        # in secondary variants miss the map and take its floor (1.0) in
        # :func:`weighted_overlap_from_tokens` — under-weighted, never over.
        self.idf: dict[str, float] = (
            token_idf_map([v[0] for v in self._variants.values() if v])
            if idf is None
            else idf
        )

    @classmethod
    def from_authorships(cls, authorships: pd.DataFrame) -> "NameIndex":
        """Build the index from the union authorships' ``name`` column.

        Profile ref -> name variants, most frequent first (ties: name
        ascending).  Profiles without any name are absent from the index.
        """
        df = authorships[["source", "profile_id", "name"]].dropna(subset=["name"])
        variants: dict[Ref, list[str]] = {}
        for (source, aid), names in df.groupby(["source", "profile_id"])["name"]:
            counts = names.value_counts()
            ordered = sorted(counts.index, key=lambda n: (-int(counts[n]), n))
            variants[Ref(source, aid)] = list(ordered)
        return cls(variants)

    def variants(self, ref: Ref) -> list[str]:
        """Name variants for ``ref``, most frequent first (empty if none)."""
        return self._variants.get(ref, [])

    def display(self, ref: Ref) -> str:
        """Display name: most frequent spelling, short-id fallback.

        The fallback keeps frames readable when a profile has no name at
        all (absent from the index or an empty variant list).
        """
        v = self._variants.get(ref)
        return v[0] if v else short_display_id(ref.id)

    def tokens(self, ref: Ref) -> frozenset[str]:
        """Union of the tokens of every variant (empty for unnamed
        profiles).

        This is the discovery channel: ``similar_pairs`` indexes on it,
        so a pair sharing a token in *any* spelling gets scored.  Scoring
        itself compares per-variant token sets — see :meth:`overlap`.
        """
        return self._tokens.get(ref, frozenset())

    def compatible(self, p: Ref, q: Ref) -> bool:
        """Whether the two names have something in common: a word, in any
        of their spellings, or two long words one letter apart.

        Two profiles whose names have nothing in common are not taken to
        be one person.  This is permissive on purpose — it rules a pair
        out, it is no evidence for it: the evidence is the overlap, which
        only counts words that are the same.  A profile with no name (or
        initials only) is compatible with everybody: nothing says who it
        is not.
        """
        return words_compatible(self.tokens(p), self.tokens(q))

    def overlap(self, p: Ref, q: Ref) -> float:
        """Max IDF-weighted token overlap over all variant pairs.

        The same person may be written in several ways; the best-matching
        spelling pair is the evidence.  A noisy or married-name variant
        therefore cannot deflate a match the primary spelling supports,
        and two initial-form variants can meet on their shared tokens.
        """
        best = 0.0
        for tokens_1 in self._variant_tokens.get(p, ()):
            for tokens_2 in self._variant_tokens.get(q, ()):
                score = weighted_overlap_from_tokens(tokens_1, tokens_2, self.idf)
                if score > best:
                    best = score
                    if best >= 1.0:
                        return best
        return best

    def match(self, p: Ref, q: Ref) -> tuple[float, NameKind | None]:
        """The pair's name evidence: its overlap (see :meth:`overlap`) and
        what kind of match the best-matching spellings make
        (:class:`NameKind`).  ``(0.0, None)`` when they share nothing.

        Two pairs of the same kind are the same evidence: "Chen, G." ~
        "Chen, H. Y." and "Chen, K." ~ "Chen, S. L." both rest on "chen"
        with clashing initials, so what a judge says of some says
        something of the others
        (:meth:`setmatch.model.partition.PartitionBasis.learned_name_lifts`).
        """
        best = 0.0
        at: tuple[int, int] | None = None
        for i, tokens_1 in enumerate(self._variant_tokens.get(p, ())):
            for j, tokens_2 in enumerate(self._variant_tokens.get(q, ())):
                score = weighted_overlap_from_tokens(tokens_1, tokens_2, self.idf)
                if score > best:
                    best, at = score, (i, j)
            if best >= 1.0:
                break
        if at is None:
            return 0.0, None
        i, j = at
        shared = self._variant_tokens[p][i] & self._variant_tokens[q][j]

        def letters(ref: Ref, variant: int) -> frozenset[str]:
            # The initials, and the first letter of every word the other
            # name does not share (in either of its spellings).
            words, initials = self._variant_parts[ref][variant]
            unshared = {
                primary[0] for primary, plain in words
                if primary not in shared and plain not in shared
            }
            return initials | unshared

        return best, NameKind(shared, _initials_relation(letters(p, i), letters(q, j)))

    def similar_pairs(self, threshold: float) -> set[Pair]:
        """Within-source pairs whose name overlap reaches ``threshold``.

        Generated from a ``(source, token)`` inverted index: only pairs
        sharing at least one token are scored, and cross-source pairs are
        never generated (cross-source edges come exclusively from
        publication matches).  Over-frequent tokens are skipped as
        discovery channels — see ``_MAX_DF``.
        """
        df_counts: Counter[str] = Counter()
        for toks in self._tokens.values():
            df_counts.update(toks)

        token_to_profiles: dict[tuple[str, str], list[Ref]] = defaultdict(list)
        for ref, toks in self._tokens.items():
            for tok in toks:
                if df_counts[tok] <= _MAX_DF:
                    token_to_profiles[(ref.source, tok)].append(ref)

        pairs: set[Pair] = set()
        seen_pairs: set[Pair] = set()
        for profiles in token_to_profiles.values():
            for p, q in combinations(sorted(profiles), 2):
                pair = Pair.of(p, q)
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)
                if self.overlap(p, q) >= threshold:
                    pairs.add(pair)
        return pairs

    def lift(self, p: Ref, q: Ref, reliability: float) -> float | None:
        """The pair's name lift: the log-odds its names add to the
        structural base of the prior (:func:`overlap_to_lift`).

        ``None`` when the names share no informative token — the caller
        adds no term in that case.
        """
        overlap = self.overlap(p, q)
        if overlap > 0.0:
            return overlap_to_lift(overlap, reliability)
        return None
