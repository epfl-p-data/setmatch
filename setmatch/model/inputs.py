"""Input data validation, resolution, and normalization for setmatch.

Every input frame names its source in a column — any number of sources,
under any labels — so identity is always the ``(source, id)`` pair and a
source is never inferred.  ``prepare_inputs`` is the single resolution
point: profiles and publications become ``(source, id)`` refs (see
:mod:`setmatch.types`) and constraint endpoints are resolved to profile
refs by an existence check.  Everything downstream works on one pool of
refs.
"""

from __future__ import annotations

import logging
import warnings
from collections.abc import Iterable
from dataclasses import dataclass, field

import pandas as pd

from setmatch.errors import ConstraintError, ValidationError
from setmatch.model.names import NameIndex
from setmatch.types import DisjointSet, Pair, Ref

_log = logging.getLogger(__name__)

REQUIRED_PUB_COLUMNS = {"publication_id", "source"}
REQUIRED_AUTH_COLUMNS = {"publication_id", "profile_id", "source"}
REQUIRED_PAIR_COLUMNS = {"profile_id_1", "source_1", "profile_id_2", "source_2"}
REQUIRED_PUB_MATCH_COLUMNS = {
    "publication_id_1", "source_1", "publication_id_2", "source_2",
}
REQUIRED_VERDICT_COLUMNS = {
    "profile_id_1",
    "source_1",
    "profile_id_2",
    "source_2",
    "verdict",
    "reliability",
}
VERDICT_VALUES = {"yes", "no"}


def _drop_null_rows(df: pd.DataFrame, columns: set[str]) -> pd.DataFrame:
    """Drop rows where any required column contains a null value."""
    return df.dropna(subset=list(columns)).reset_index(drop=True)


def _check_required_columns(df: pd.DataFrame, required: set[str], name: str) -> None:
    missing = required - set(df.columns)
    if missing:
        raise ValidationError(
            f"{name} is missing required columns: {sorted(missing)}"
        )


def normalize_doi(doi: object) -> str | None:
    """Normalise one DOI: strip whitespace, lower-case, drop resolver prefixes.

    ``https://doi.org/`` / ``http://doi.org/`` prefixes are removed so a
    DOI pasted as a resolver URL matches its bare form; ``None`` stays
    ``None``.  This is the one DOI cleaning every caller goes through —
    DOI matching is exact-string, so prefixes and case must not survive.
    """
    if doi is None:
        return None
    s = str(doi).strip().lower()
    for prefix in ("https://doi.org/", "http://doi.org/"):
        if s.startswith(prefix):
            s = s[len(prefix):]
    return s


def validate_publications(df: pd.DataFrame) -> pd.DataFrame:
    """Validate a publications DataFrame.

    Required columns: ``publication_id``, ``source``.  Optional column:
    ``doi``.  An empty frame is valid — ``prepare_inputs`` only requires
    at least one profile.  DOIs are normalised with
    :func:`normalize_doi` (strip, lower-case, resolver prefixes dropped).
    """
    _check_required_columns(df, REQUIRED_PUB_COLUMNS, "publications")
    df = df.copy()
    # Null-guard before any string conversion: on pandas <= 2.x,
    # astype(str) turns missing values into "nan"/"None" strings.
    df = _drop_null_rows(df, REQUIRED_PUB_COLUMNS)
    df["publication_id"] = df["publication_id"].astype(str)
    df["source"] = df["source"].astype(str)
    if "doi" in df.columns:
        doi = df["doi"].where(df["doi"].notna(), None)
        df["doi"] = doi.astype("string").map(normalize_doi, na_action="ignore")
        df.loc[df["doi"].isna() | df["doi"].eq(""), "doi"] = pd.NA
    else:
        df["doi"] = pd.NA
    return df


def validate_authorships(df: pd.DataFrame) -> pd.DataFrame:
    """Validate an authorships DataFrame.

    Required columns: ``publication_id``, ``profile_id``, ``source``.
    Optional column: ``name`` (added as all-null when absent).  Each row
    is one authorship; profile identity is the ``(source, profile_id)``
    pair, and grouping by ``["source", "publication_id"]`` gives each
    publication's authors.  Returns exactly the columns ``source``,
    ``publication_id``, ``profile_id``, ``name``.
    """
    _check_required_columns(df, REQUIRED_AUTH_COLUMNS, "authorships")
    df = df.copy()
    df = _drop_null_rows(df, REQUIRED_AUTH_COLUMNS)
    df["publication_id"] = df["publication_id"].astype(str)
    df["profile_id"] = df["profile_id"].astype(str)
    df["source"] = df["source"].astype(str)
    if "name" not in df.columns:
        df["name"] = pd.NA
    return df[["source", "publication_id", "profile_id", "name"]]


def _named_profiles(
    pair_frames: Iterable[pd.DataFrame | None], distinct: pd.DataFrame | None
) -> set[Ref]:
    """The profiles the caller names in its constraint and verdict frames,
    read before those frames are validated (a frame with a column missing
    names nobody here, and is rejected later)."""
    named: set[Ref] = set()
    for frame in pair_frames:
        if frame is not None and REQUIRED_PAIR_COLUMNS <= set(frame.columns):
            for side in ("1", "2"):
                ends = zip(frame[f"source_{side}"], frame[f"profile_id_{side}"])
                named.update(Ref(str(source), str(profile_id)) for source, profile_id in ends)
    if distinct is not None and {"profile_id", "source"} <= set(distinct.columns):
        named.update(
            Ref(str(source), str(profile_id))
            for source, profile_id in zip(distinct["source"], distinct["profile_id"])
        )
    return named


def large_publications_reduced(
    authorships: pd.DataFrame, limit: int | None, named: set[Ref]
) -> tuple[pd.DataFrame, int]:
    """The authorships without the authors of large publications who
    appear nowhere else, and how many profiles that leaves out.

    A publication is large from ``limit`` authors on.  Of its authors,
    those stay who also sign a smaller publication, and those in
    ``named``; the rows of the others are dropped, and with them the
    profiles, which only those rows knew.  ``limit=None`` keeps
    everything.  See ``ModelConfig.large_publication_authors``.
    """
    if limit is None or authorships.empty:
        return authorships, 0
    authors = authorships.groupby(["source", "publication_id"])["profile_id"].transform("nunique")
    large = authors >= limit
    if not large.any():
        return authorships, 0
    profile = list(zip(authorships["source"], authorships["profile_id"]))
    elsewhere = {key for key, in_large in zip(profile, large) if not in_large}
    elsewhere.update((ref.source, ref.id) for ref in named)
    kept = authorships[[not in_large or key in elsewhere for key, in_large in zip(profile, large)]]
    left_out = len(set(profile)) - len(set(zip(kept["source"], kept["profile_id"])))
    return kept, left_out


def _validate_id_pairs(
    df: pd.DataFrame | None, name: str, required: set[str] = REQUIRED_PAIR_COLUMNS
) -> pd.DataFrame:
    """Validate a pair frame (null-guarded, string ids and sources).

    Required columns default to ``profile_id_1``, ``source_1``,
    ``profile_id_2``, ``source_2`` — each endpoint is the ``(source, id)``
    pair; sources are required, never inferred.  ``validate_verdicts``
    passes the wider decisions schema so the endpoint casting stays in one
    place.
    """
    if df is None:
        return pd.DataFrame(
            columns=["profile_id_1", "source_1", "profile_id_2", "source_2"]
        )
    _check_required_columns(df, required, name)
    df = df.copy()
    df = _drop_null_rows(df, required)
    df["profile_id_1"] = df["profile_id_1"].astype(str)
    df["source_1"] = df["source_1"].astype(str)
    df["profile_id_2"] = df["profile_id_2"].astype(str)
    df["source_2"] = df["source_2"].astype(str)
    return df


def _resolve_pairs(df: pd.DataFrame, profiles: set[Ref], name: str) -> list[Pair]:
    """Resolve each row's endpoints to a canonical profile-ref pair.

    Each ``(source, id)`` endpoint must name a profile of the run
    (``profiles``): an existence check, never a guess.  A source that no
    profile has is reported as such, apart from a wrong id.
    """
    sources = {ref.source for ref in profiles}

    def resolve(source: str, profile_id: str) -> Ref:
        ref = Ref(source, profile_id)
        if ref not in profiles:
            if source not in sources:
                raise ValidationError(
                    f"{name}: unknown source {source!r} (known: {sorted(sources)})"
                )
            raise ValidationError(
                f"{name}: id {profile_id!r} does not name a profile "
                f"with source {source!r}"
            )
        return ref

    return [
        Pair.of(resolve(s1, p1), resolve(s2, p2))
        for p1, s1, p2, s2 in zip(
            df["profile_id_1"], df["source_1"],
            df["profile_id_2"], df["source_2"],
        )
    ]


def validate_constraint_pairs(
    df: pd.DataFrame | None, profiles: set[Ref], name: str
) -> set[Pair]:
    """Validate a hard-constraint frame into canonical profile-ref pairs.

    One validator for both kinds — ``must_link`` (forced to be the same
    person, probability 1) and ``cannot_link`` (forced to be different,
    probability 0); ``name`` is the frame's name in error messages.
    Sources are required; each endpoint is an existence check, so a pair
    may be cross-source or within-source.
    """
    frame = _validate_id_pairs(df, name)
    return set(_resolve_pairs(frame, profiles, name))


def validate_distinct(df: pd.DataFrame | None, profiles: set[Ref]) -> set[Ref]:
    """Validate the ``distinct`` frame into profile refs.

    Required columns: ``profile_id``, ``source``.  The profiles it lists
    are all different people (each row one of them); every one must name
    a profile of the run.
    """
    if df is None:
        return set()
    required = {"profile_id", "source"}
    _check_required_columns(df, required, "distinct")
    df = _drop_null_rows(df.copy(), required)
    refs = {
        Ref(source, profile_id)
        for source, profile_id in zip(df["source"].astype(str), df["profile_id"].astype(str))
    }
    unknown = sorted(refs - profiles)
    if unknown:
        raise ValidationError(
            f"distinct: {len(unknown)} row(s) do not name a profile of the run, "
            f"the first {unknown[0].id!r} with source {unknown[0].source!r}"
        )
    return refs


def _check_constraint_consistency(
    must_link: set[Pair], cannot_link: set[Pair], distinct: set[Ref] = frozenset()
) -> None:
    """Reject contradictory hard constraints once, up front.

    With every must-link pair unioned, a cannot-link pair whose endpoints
    share a group cannot be satisfied by any partition, and neither can
    two ``distinct`` profiles in one group.  Inference relies on this and
    never re-checks it.
    """
    groups = DisjointSet(ref for pair in must_link for ref in pair)
    for pair in must_link:
        groups.union(pair.p, pair.q)
    held: dict[Ref, Ref] = {}
    for ref in sorted(distinct):
        if ref in groups:
            other = held.setdefault(groups.find(ref), ref)
            if other != ref:
                raise ConstraintError(
                    "must-link pairs and the distinct profiles are contradictory: "
                    f"{other} and {ref} are distinct and lie inside one must-link group"
                )
    for pair in sorted(cannot_link):
        if (
            pair.p in groups
            and pair.q in groups
            and groups.find(pair.p) == groups.find(pair.q)
        ):
            raise ConstraintError(
                "must-link and cannot-link pairs are contradictory: "
                f"cannot-link pair {pair.p} ~ {pair.q} lies inside a "
                "must-link group"
            )


@dataclass(frozen=True, slots=True)
class Verdict:
    """One judge verdict on a profile pair, as the pipeline carries it.

    Soft evidence: ``same_person`` at ``reliability`` (strictly inside
    (0, 1)).  The frame form — ``profile_id_1``, ``source_1``,
    ``profile_id_2``, ``source_2``, ``verdict`` ("yes"/"no"),
    ``reliability`` — exists only at the boundaries: the ``verdicts``
    input (:func:`verdicts_from_frame`) and the ``verdicts`` output
    (:func:`setmatch.report.verdicts_frame`).
    """

    pair: Pair
    same_person: bool
    reliability: float


def verdicts_from_frame(verdicts: pd.DataFrame) -> list[Verdict]:
    """A validated verdict frame (:func:`validate_verdicts`) as
    :class:`Verdict` s, in row order.  Columns beyond those of the
    schema are not carried."""
    return [
        Verdict(
            Pair.of(Ref(s1, p1), Ref(s2, p2)), verdict == "yes", float(reliability)
        )
        for p1, s1, p2, s2, verdict, reliability in zip(
            verdicts["profile_id_1"],
            verdicts["source_1"],
            verdicts["profile_id_2"],
            verdicts["source_2"],
            verdicts["verdict"],
            verdicts["reliability"],
        )
    ]


def drop_hard_conflicts(
    verdicts: list[Verdict],
    must_link: set[Pair],
    cannot_link: set[Pair],
    distinct: set[Ref] = frozenset(),
) -> list[Verdict]:
    """Drop verdicts on hard-constraint pairs, warning once per conflict.

    Hard pairs are settled by definition, so a "no" against a must-link
    pair or a "yes" against a cannot-link pair is not evidence — it is
    dropped, with one warning per pair.  Two ``distinct`` profiles are a
    cannot-link pair that was not written out.  Verdicts that agree with their
    hard pair (or repeat) are redundant and dropped silently.  This is
    the one screening point: everything downstream assumes no verdict
    sits on a hard pair.
    """
    kept: list[Verdict] = []
    warned: set[Pair] = set()
    for record in verdicts:
        if record.pair in must_link:
            conflict, kind = not record.same_person, "must-link"
        elif record.pair in cannot_link:
            conflict, kind = record.same_person, "cannot-link"
        elif record.pair.p in distinct and record.pair.q in distinct:
            conflict, kind = record.same_person, "distinct"
        else:
            kept.append(record)
            continue
        if conflict and record.pair not in warned:
            verdict = "yes" if record.same_person else "no"
            warnings.warn(
                f"verdict '{verdict}' on {record.pair} conflicts with "
                f"a {kind} pair; the hard constraint wins and the verdict "
                "is ignored"
            )
            warned.add(record.pair)
    return kept


def validate_verdicts(df: pd.DataFrame | None, profiles: set[Ref]) -> pd.DataFrame:
    """Validate a verdict frame.

    Required columns: ``profile_id_1``, ``source_1``, ``profile_id_2``,
    ``source_2``, ``verdict``, ``reliability`` — a verdict is evidence, not
    truth: ``verdict`` must be "yes"/"no" and ``reliability`` strictly
    inside (0, 1) (hard decisions belong in ``must_link`` /
    ``cannot_link``).  Sources are required, so the frame
    round-trips through CSV.
    """
    if df is None:
        return pd.DataFrame(
            columns=[
                "profile_id_1",
                "source_1",
                "profile_id_2",
                "source_2",
                "verdict",
                "reliability",
            ]
        )
    _check_required_columns(df, REQUIRED_VERDICT_COLUMNS, "verdicts")
    df = _validate_id_pairs(df, "verdicts", required=REQUIRED_VERDICT_COLUMNS)
    df["verdict"] = df["verdict"].astype(str).str.strip().str.lower()
    bad_verdicts = ~df["verdict"].isin(VERDICT_VALUES)
    if bad_verdicts.any():
        raise ValidationError(
            f"verdicts verdict must be one of "
            f"{sorted(VERDICT_VALUES)}; got "
            f"{sorted(df.loc[bad_verdicts, 'verdict'].unique())}"
        )
    df["reliability"] = pd.to_numeric(df["reliability"], errors="coerce")
    if df["reliability"].isna().any():
        raise ValidationError(
            "verdicts contains non-numeric reliability values"
        )
    if ((df["reliability"] <= 0) | (df["reliability"] >= 1)).any():
        raise ValidationError(
            "verdicts reliability values must be strictly inside (0, 1)"
        )
    _resolve_pairs(df, profiles, "verdicts")
    return df.reset_index(drop=True)


def validate_publication_matches(df: pd.DataFrame | None) -> pd.DataFrame:
    """Validate user-provided publication matches.

    Required columns: ``publication_id_1``, ``source_1``,
    ``publication_id_2``, ``source_2`` — the pair schema, for
    publications.  Optional columns: ``reliability``, ``method``.  A
    match joins two publications of different sources; a within-source
    row is rejected (duplicate publications inside one source are not
    modelled).
    """
    if df is None:
        return pd.DataFrame(
            columns=[*sorted(REQUIRED_PUB_MATCH_COLUMNS), "reliability", "method"]
        )
    _check_required_columns(
        df, REQUIRED_PUB_MATCH_COLUMNS, "publication_matches"
    )
    df = df.copy()
    df = _drop_null_rows(df, REQUIRED_PUB_MATCH_COLUMNS)
    for column in sorted(REQUIRED_PUB_MATCH_COLUMNS):
        df[column] = df[column].astype(str)
    if (df["source_1"] == df["source_2"]).any():
        raise ValidationError(
            "publication_matches must join publications of two different "
            "sources; found a row with source_1 == source_2"
        )
    if "reliability" in df.columns:
        df["reliability"] = pd.to_numeric(df["reliability"], errors="coerce")
        if df["reliability"].isna().any():
            raise ValidationError("publication_matches contains non-numeric reliability values")
        if ((df["reliability"] < 0) | (df["reliability"] > 1)).any():
            raise ValidationError("publication_matches reliability values must be in [0, 1]")
    else:
        df["reliability"] = pd.NA
    if "method" not in df.columns:
        df["method"] = pd.NA
    return df


@dataclass(frozen=True, slots=True)
class ResolveInput:
    """Validated input for a resolve() run.

    ``publications`` and ``authorships`` are the validated frames, every
    source together, told apart by their ``source`` column;
    ``must_link`` / ``cannot_link`` are sets of canonical ``(source, id)``
    ref pairs (the hard constraints; ``hard_pairs`` is their union), and
    ``distinct`` the profiles known to be all different people.
    ``left_out_profiles`` counts the authors of large publications who
    appear nowhere else and are not in ``authorships`` any more
    (:func:`large_publications_reduced`).
    ``verdicts`` is the validated, hard-screened initial verdict log as
    :class:`Verdict` s (empty when none were passed) — the growing
    collection overlaid on the model per round starts here.  ``names`` is the
    :class:`~setmatch.model.names.NameIndex` over the authorships —
    variants, tokens, and IDF derived once here, so the model and
    candidate selection share one object.
    """

    publications: pd.DataFrame
    authorships: pd.DataFrame
    must_link: set[Pair]
    cannot_link: set[Pair]
    publication_matches: pd.DataFrame
    verdicts: list[Verdict]
    names: NameIndex
    distinct: set[Ref] = field(default_factory=set)
    left_out_profiles: int = 0

    @property
    def hard_pairs(self) -> set[Pair]:
        """Pairs settled by hard constraints: must-link ∪ cannot-link.

        Human labels are imposed rules, not evidence: these pairs are
        excluded from judge selection (re-asking is wasted) and from the
        review list (listing them would defeat the labelling loop).
        """
        return self.must_link | self.cannot_link


def _warn_frame_mismatches(
    publications: pd.DataFrame, authorships: pd.DataFrame, matches: pd.DataFrame
) -> None:
    """Warn once per kind when the frames disagree on publications.

    Cross-frame mismatches (typos, stale exports) silently drop
    evidence: authorships of an unknown publication never join a match,
    and a match row naming an unknown or authorless publication is skipped
    by the model builder.  A single warning with a count makes the mistake
    visible without changing behaviour.  Publications are compared as
    ``(source, publication_id)``.
    """
    known = set(zip(publications["source"], publications["publication_id"]))
    authored = set(zip(authorships["source"], authorships["publication_id"]))
    unknown = len(authored - known)
    if unknown:
        warnings.warn(
            f"authorships cite {unknown} publication id(s) absent from the "
            "publications frame; those publications cannot join any match"
        )
    usable = known & authored
    bad = sum(
        (s1, p1) not in usable or (s2, p2) not in usable
        for p1, s1, p2, s2 in zip(
            matches["publication_id_1"], matches["source_1"],
            matches["publication_id_2"], matches["source_2"],
        )
    )
    if bad:
        warnings.warn(
            f"publication_matches has {bad} row(s) whose publication is "
            "absent from the publications frame or has no authorships; "
            "the row is skipped"
        )


def prepare_inputs(
    publications: pd.DataFrame,
    authorships: pd.DataFrame,
    must_link: pd.DataFrame | None = None,
    cannot_link: pd.DataFrame | None = None,
    publication_matches: pd.DataFrame | None = None,
    verdicts: pd.DataFrame | None = None,
    distinct: pd.DataFrame | None = None,
    large_publication_authors: int | None = None,
) -> ResolveInput:
    """Validate all inputs and return a ``ResolveInput``.

    ``publications`` and ``authorships`` hold every source together,
    told apart by their required ``source`` column — one source for a
    duplicate search, two or more to reconcile across them; the labels
    are free.  Identity is the ``(source, id)`` tuple everywhere, so
    sources are never inferred and the constraint frames carry them too.
    No profile at all raises.  Contradictory
    hard constraints (a cannot-link pair, or two ``distinct`` profiles,
    inside a must-link group) raise ``ConstraintError``.  The
    ``verdicts`` frame is validated here too
    (schema, verdict values, endpoint existence) and screened against the
    hard constraints (disagreements dropped with one warning per pair):
    the returned ``verdicts`` are the starting verdict log.
    """
    publications = validate_publications(publications)
    authorships, left_out = large_publications_reduced(
        validate_authorships(authorships),
        large_publication_authors,
        _named_profiles((must_link, cannot_link, verdicts), distinct),
    )
    if left_out:
        _log.info(
            "publications of %d authors or more: %d profiles that appear nowhere else are left out",
            large_publication_authors, left_out,
        )
    if authorships.empty:
        raise ValidationError(
            "authorships is empty: at least one profile is required"
        )
    profiles = {
        Ref(source, profile_id)
        for source, profile_id in zip(authorships["source"], authorships["profile_id"])
    }
    names = NameIndex.from_authorships(authorships)
    must = validate_constraint_pairs(must_link, profiles, "must_link")
    cannot = validate_constraint_pairs(cannot_link, profiles, "cannot_link")
    different = validate_distinct(distinct, profiles)
    _check_constraint_consistency(must, cannot, different)
    screened = drop_hard_conflicts(
        verdicts_from_frame(validate_verdicts(verdicts, profiles)),
        must,
        cannot,
        different,
    )
    matches = validate_publication_matches(publication_matches)
    _warn_frame_mismatches(publications, authorships, matches)
    return ResolveInput(
        publications=publications,
        authorships=authorships,
        must_link=must,
        cannot_link=cannot,
        publication_matches=matches,
        verdicts=screened,
        names=names,
        distinct=different,
        left_out_profiles=left_out,
    )
