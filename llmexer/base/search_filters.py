"""The exclusion filters of `search filter`, as ``SearchFilter``s for ``_filter_search()``.

Every filter keeps the rows that pass it. A filter that needs a value a row does not have
(a year, a citation count, ...) removes that row, and its ``note`` reports how many there were.
"""

import re

import pandas as pd

from llmexer.base.search import _is_missing
from llmexer.base.search_changes import SearchFilter
from llmexer.exceptions import UnexpectedCLIParamsException

FILTER_OPTIONS = (
    "--language",
    "--source",
    "--doi",
    "--downloaded",
    "--min-citations",
    "--min-references",
    "--year-from",
    "--year-to",
    "--open-access",
    "--has-abstract",
    "--has-doi",
    "--keyword",
    "--exclude-keyword",
    "--only-source",
    "--extracted",
)

TRUE_VALUES = {"true", "1", "yes"}
FALSE_VALUES = {"false", "0", "no"}


def _column(df: pd.DataFrame, name: str) -> pd.Series:
    """The column, or an all-missing one when an older CSV does not have it."""
    if name not in df.columns:
        return pd.Series(None, index=df.index, dtype=object)
    return df[name]


def _numbers(df: pd.DataFrame, name: str) -> pd.Series:
    """The column as numbers; a blank or unreadable value is NaN."""
    return pd.to_numeric(_column(df, name), errors="coerce")


def _blank(df: pd.DataFrame, name: str) -> pd.Series:
    return _column(df, name).map(_is_missing).astype(bool)


def _flag(value) -> bool | None:
    """``True`` / ``False`` for yes-like / no-like values, ``None`` when unknown."""
    if _is_missing(value):
        return None
    text = str(value).strip().lower()
    if text in TRUE_VALUES:
        return True
    if text in FALSE_VALUES:
        return False
    return None


def _missing_note(is_missing, what: str):
    """A ``note`` that reports the rows removed because ``what`` is missing."""

    def note(df):
        unknown = int(is_missing(df).sum())
        if not unknown:
            return None
        return f"{unknown} row(s) had no {what} and were removed too."

    return note


def language_filter(language: str) -> SearchFilter:
    return SearchFilter(f"language={language}", {"language": language}, lambda df: df["language"] != language)


def source_filter(source: str) -> SearchFilter:
    return SearchFilter(f"source={source}", {"source": source}, lambda df: df["entry_source"] != source)


def doi_filter(doi: str) -> SearchFilter:
    return SearchFilter(f"doi={doi}", {"doi": doi}, lambda df: df["doi"] != doi)


def downloaded_filter() -> SearchFilter:
    def keep_mask(df):
        return df["pdf_downloaded"].astype(str).str.strip().str.lower().isin({"true", "1"})

    return SearchFilter("downloaded", {"downloaded": True}, keep_mask)


def min_count_filter(column: str, label: str, minimum: int, what: str) -> SearchFilter:
    """Keep rows whose ``column`` is at least ``minimum``, e.g. ``citationCount`` for ``min-citations``."""

    def keep_mask(df):
        return _numbers(df, column) >= minimum

    def is_missing(df):
        return _numbers(df, column).isna()

    criteria = {label.replace("-", "_"): minimum}
    return SearchFilter(f"{label}={minimum}", criteria, keep_mask, _missing_note(is_missing, what))


def year_filter(year_from: int | None, year_to: int | None) -> SearchFilter:
    if year_from is not None and year_to is not None and year_from > year_to:
        raise UnexpectedCLIParamsException(f"--year-from {year_from} is after --year-to {year_to}.")

    if year_from is not None and year_to is not None:
        description = f"year={year_from}-{year_to}"
    elif year_from is not None:
        description = f"year>={year_from}"
    else:
        description = f"year<={year_to}"
    criteria = {}
    if year_from is not None:
        criteria["year_from"] = year_from
    if year_to is not None:
        criteria["year_to"] = year_to

    def keep_mask(df):
        years = _numbers(df, "year")
        mask = years.notna()
        if year_from is not None:
            mask &= years >= year_from
        if year_to is not None:
            mask &= years <= year_to
        return mask

    def is_missing(df):
        return _numbers(df, "year").isna()

    return SearchFilter(description, criteria, keep_mask, _missing_note(is_missing, "year"))


def open_access_filter() -> SearchFilter:
    def keep_mask(df):
        return _column(df, "isOpenAccess").map(_flag).eq(True)

    def is_missing(df):
        return _column(df, "isOpenAccess").map(_flag).isna()

    return SearchFilter("open-access", {"open_access": True}, keep_mask, _missing_note(is_missing, "open-access flag"))


def has_value_filter(column: str, label: str) -> SearchFilter:
    """Keep rows whose ``column`` is not blank (``has-abstract``, ``has-doi``)."""
    return SearchFilter(label, {label.replace("-", "_"): True}, lambda df: ~_blank(df, column))


def _compile(option: str, pattern: str) -> re.Pattern:
    if not pattern.strip():
        raise UnexpectedCLIParamsException(f"{option} needs a non-empty pattern.")
    try:
        return re.compile(pattern, re.IGNORECASE)
    except re.error as e:
        raise UnexpectedCLIParamsException(f"{option} '{pattern}' is not a valid regular expression: {e}") from e


def _matches(df: pd.DataFrame, regex: re.Pattern) -> pd.Series:
    """Rows whose title or abstract matches ``regex``; a missing value counts as empty text."""
    text = _column(df, "title").fillna("").astype(str) + "\n" + _column(df, "abstract").fillna("").astype(str)
    return text.map(lambda value: regex.search(value) is not None).astype(bool)


def keyword_filter(pattern: str) -> SearchFilter:
    regex = _compile("--keyword", pattern)
    return SearchFilter(f"keyword={pattern}", {"keyword": pattern}, lambda df: _matches(df, regex))


def exclude_keyword_filter(pattern: str) -> SearchFilter:
    regex = _compile("--exclude-keyword", pattern)
    return SearchFilter(f"exclude-keyword={pattern}", {"exclude_keyword": pattern}, lambda df: ~_matches(df, regex))


def only_source_filter(sources: list[str]) -> SearchFilter:
    wanted = {source.strip().lower() for source in sources}

    def keep_mask(df):
        return _column(df, "entry_source").fillna("").astype(str).str.strip().str.lower().isin(wanted)

    return SearchFilter(f"only-source={','.join(sources)}", {"only_source": list(sources)}, keep_mask)


def extracted_filter() -> SearchFilter:
    def keep_mask(df):
        return ~_blank(df, "txt_filename") | ~_blank(df, "markdown_filename")

    return SearchFilter("extracted", {"extracted": True}, keep_mask)


def build_filters(
    *,
    language=None,
    source=None,
    doi=None,
    downloaded=False,
    min_citations=None,
    min_references=None,
    year_from=None,
    year_to=None,
    open_access=False,
    has_abstract=False,
    has_doi=False,
    keywords=None,
    exclude_keywords=None,
    only_sources=None,
    extracted=False,
) -> list[SearchFilter]:
    """The filters the options ask for, in the order they are applied.

    Patterns are checked here, so a bad one stops the command before any file is touched.
    """

    filters = []
    if language is not None:
        filters.append(language_filter(language))
    if source is not None:
        filters.append(source_filter(source))
    if doi is not None:
        filters.append(doi_filter(doi))
    if downloaded:
        filters.append(downloaded_filter())
    if min_citations is not None:
        filters.append(min_count_filter("citationCount", "min-citations", min_citations, "citation count"))
    if min_references is not None:
        filters.append(min_count_filter("referenceCount", "min-references", min_references, "reference count"))
    if year_from is not None or year_to is not None:
        filters.append(year_filter(year_from, year_to))
    if open_access:
        filters.append(open_access_filter())
    if has_abstract:
        filters.append(has_value_filter("abstract", "has-abstract"))
    if has_doi:
        filters.append(has_value_filter("doi", "has-doi"))
    for pattern in keywords or []:
        filters.append(keyword_filter(pattern))
    for pattern in exclude_keywords or []:
        filters.append(exclude_keyword_filter(pattern))
    if only_sources:
        filters.append(only_source_filter(list(only_sources)))
    if extracted:
        filters.append(extracted_filter())
    return filters
