"""Tests for the `search filter` builders (`base/search_filters.py`) and their options."""

import os
from unittest.mock import Mock

import pandas as pd
import pytest
import yaml
from typer.testing import CliRunner

from llmexer.base.search_changes import read_changes
from llmexer.base.search_filters import build_filters
from llmexer.cli import app
from llmexer.exceptions import UnexpectedCLIParamsException

runner = CliRunner()

PID = "20261129-filters"
SEARCH_ID = "s1"

PAPERS = pd.DataFrame(
    [
        {
            "search_engine_internal_id": "p0",
            "year": 2019,
            "title": "A survey of LLM screening",
            "abstract": "We review ...",
            "doi": "10.1/0",
            "isOpenAccess": True,
            "citationCount": 12,
            "referenceCount": 40,
            "entry_source": "Semantic Scholar",
            "txt_filename": "p0.txt",
            "markdown_filename": None,
        },
        {
            "search_engine_internal_id": "p1",
            "year": 2022,
            "title": "Erratum",
            "abstract": None,
            "doi": None,
            "isOpenAccess": False,
            "citationCount": 0,
            "referenceCount": 0,
            "entry_source": "OpenAlex",
            "txt_filename": None,
            "markdown_filename": None,
        },
        {
            "search_engine_internal_id": "p2",
            "year": 2024,
            "title": "GPT for abstract screening",
            "abstract": "Large language models classify abstracts.",
            "doi": "10.1/2",
            "isOpenAccess": "True",
            "citationCount": None,
            "referenceCount": None,
            "entry_source": "PubMed",
            "txt_filename": None,
            "markdown_filename": "p2.md",
        },
        {
            "search_engine_internal_id": "p3",
            "year": None,
            "title": "Sensor networks",
            "abstract": "Nothing about language models.",
            "doi": "10.1/3",
            "isOpenAccess": None,
            "citationCount": 3,
            "referenceCount": 7,
            "entry_source": "arXiv",
            "txt_filename": None,
            "markdown_filename": None,
        },
    ]
)


def _kept(**options):
    (search_filter,) = build_filters(**options)
    df = PAPERS.copy()
    return list(df[search_filter.keep_mask(df)]["search_engine_internal_id"])


def _note(**options):
    (search_filter,) = build_filters(**options)
    return search_filter.note(PAPERS.copy()) if search_filter.note else None


@pytest.mark.parametrize(
    "options, kept",
    [
        ({"min_citations": 1}, ["p0", "p3"]),
        ({"min_citations": 6}, ["p0"]),
        ({"min_references": 10}, ["p0"]),
        ({"year_from": 2020}, ["p1", "p2"]),
        ({"year_to": 2022}, ["p0", "p1"]),
        ({"year_from": 2020, "year_to": 2022}, ["p1"]),
        ({"open_access": True}, ["p0", "p2"]),
        ({"has_abstract": True}, ["p0", "p2", "p3"]),
        ({"has_doi": True}, ["p0", "p2", "p3"]),
        ({"keywords": ["llm|language model"]}, ["p0", "p2", "p3"]),
        ({"exclude_keywords": ["erratum|survey"]}, ["p2", "p3"]),
        ({"only_sources": ["pubmed", "arXiv"]}, ["p2", "p3"]),
        ({"extracted": True}, ["p0", "p2"]),
    ],
)
def test_each_filter_keeps_the_right_rows(options, kept):
    assert _kept(**options) == kept


def test_repeated_keywords_must_all_match():
    filters = build_filters(keywords=["screening", "gpt"])
    df = PAPERS.copy()
    for search_filter in filters:
        df = df[search_filter.keep_mask(df)]

    assert list(df["search_engine_internal_id"]) == ["p2"]


@pytest.mark.parametrize(
    "options, note",
    [
        ({"min_citations": 1}, "1 row(s) had no citation count"),
        ({"min_references": 1}, "1 row(s) had no reference count"),
        ({"year_from": 2000}, "1 row(s) had no year"),
        ({"open_access": True}, "1 row(s) had no open-access flag"),
        ({"has_doi": True}, None),
    ],
)
def test_missing_values_are_reported(options, note):
    result = _note(**options)
    if note is None:
        assert result is None
    else:
        assert result.startswith(note)


def test_descriptions_and_criteria():
    filters = build_filters(
        year_from=2020, year_to=2024, keywords=["llm"], only_sources=["PubMed", "arXiv"], has_abstract=True
    )

    assert [(f.description, f.criteria) for f in filters] == [
        ("year=2020-2024", {"year_from": 2020, "year_to": 2024}),
        ("has-abstract", {"has_abstract": True}),
        ("keyword=llm", {"keyword": "llm"}),
        ("only-source=PubMed,arXiv", {"only_source": ["PubMed", "arXiv"]}),
    ]
    assert build_filters(year_to=2020)[0].description == "year<=2020"


def test_a_column_missing_from_an_older_csv_removes_every_row():
    (search_filter,) = build_filters(min_references=1)
    df = PAPERS.drop(columns=["referenceCount"])

    assert not search_filter.keep_mask(df).any()
    assert search_filter.note(df).startswith("4 row(s)")


@pytest.mark.parametrize(
    "options, message",
    [
        ({"keywords": ["("]}, "not a valid regular expression"),
        ({"exclude_keywords": ["  "]}, "non-empty pattern"),
        ({"year_from": 2024, "year_to": 2020}, "is after --year-to"),
    ],
)
def test_bad_options_raise(options, message):
    with pytest.raises(UnexpectedCLIParamsException, match=message):
        build_filters(**options)


# ---------------------------------------------------------------------------
# Through the command
# ---------------------------------------------------------------------------


@pytest.fixture()
def project(tmp_path, monkeypatch):
    import llmexer.constants as constants

    monkeypatch.setattr(constants, "PROJECTS_PATH", str(tmp_path))
    monkeypatch.setattr("llmexer.cli.load_dotenv", Mock(return_value=True))
    monkeypatch.setenv("PROJECT_ID", PID)
    searches = tmp_path / PID / "searches"
    os.makedirs(searches)
    (searches / f"{SEARCH_ID}.yaml").write_text(
        yaml.dump({"query": "q", "year": "2020-2025", "onlyOpenAccess": False}), encoding="utf-8"
    )
    PAPERS.to_csv(searches / f"{SEARCH_ID}__results.csv", sep=";", index=False)
    return searches


def test_filters_chain_and_are_logged(project):
    result = runner.invoke(
        app, ["search", "filter", "--year-from", "2020", "--has-abstract", "--exclude-keyword", "erratum"]
    )

    assert result.exit_code == 0, result.output
    assert "1 row(s) had no year" in result.output
    df = pd.read_csv(project / f"{SEARCH_ID}__filtered.csv", sep=";")
    assert list(df["search_engine_internal_id"]) == ["p2"]
    logged = [(e["description"], e["rows_in"], e["rows_out"]) for e in read_changes(project)]
    assert logged == [("year>=2020", 4, 2), ("has-abstract", 2, 1), ("exclude-keyword=erratum", 1, 1)]


def test_a_bad_pattern_changes_nothing(project):
    result = runner.invoke(app, ["search", "filter", "--year-from", "2020", "--keyword", "("])

    assert isinstance(result.exception, UnexpectedCLIParamsException)
    assert not (project / f"{SEARCH_ID}__filtered.csv").exists()
    assert read_changes(project) == []


def test_no_criteria_lists_every_option(project):
    result = runner.invoke(app, ["search", "filter"])

    assert isinstance(result.exception, UnexpectedCLIParamsException)
    assert "--exclude-keyword" in str(result.exception) and "--extracted" in str(result.exception)
