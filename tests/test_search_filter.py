"""Tests for the `search filter` command."""

import os
from unittest.mock import Mock

import pandas as pd
import pytest
import yaml
from typer.testing import CliRunner

from llmexer.base.search_changes import read_changes
from llmexer.cli import app
from llmexer.exceptions import UnexpectedCLIParamsException

runner = CliRunner()


@pytest.fixture()
def projects_dir(tmp_path, monkeypatch):
    """Redirect PROJECTS_PATH to a temporary directory for each test."""
    import llmexer.constants as constants

    monkeypatch.setattr(constants, "PROJECTS_PATH", str(tmp_path))
    return tmp_path


@pytest.fixture()
def mock_no_dotenv(monkeypatch):
    """Mock load_dotenv to prevent loading from .env file."""
    mock_load = Mock(return_value=True)
    monkeypatch.setattr("llmexer.cli.load_dotenv", mock_load)
    return mock_load


@pytest.fixture()
def experiment_with_search(projects_dir, monkeypatch):
    """Create an experiment with a search YAML and a __results.csv."""
    pid = "20260409-test-filter"
    exp_path = projects_dir / pid
    searches_path = exp_path / "searches"
    os.makedirs(searches_path)
    monkeypatch.setenv("PROJECT_ID", pid)

    search_id = "20260409-aabbccdd"
    yaml_file = searches_path / f"{search_id}.yaml"
    yaml_file.write_text(
        yaml.dump({"query": "test query", "year": "2020-2025", "onlyOpenAccess": False}),
        encoding="utf-8",
    )

    df = pd.DataFrame(
        [
            {
                "search_engine_internal_id": "p1",
                "year": 2023,
                "title": "English Paper",
                "authors": "Alice",
                "abstract": "Abstract in English.",
                "isOpenAccess": True,
                "doi": "10.1/en1",
                "language": "en",
                "entry_source": "Semantic Scholar",
                "pdf_filename": "2023_English_Paper_10.1_en1.pdf",
                "pdf_downloaded": True,
            },
            {
                "search_engine_internal_id": "p2",
                "year": 2022,
                "title": "German Paper",
                "authors": "Bob",
                "abstract": "Zusammenfassung auf Deutsch.",
                "isOpenAccess": False,
                "doi": "10.1/de1",
                "language": "de",
                "entry_source": "Semantic Scholar",
                "pdf_filename": "2022_German_Paper_10.1_de1.pdf",
                "pdf_downloaded": False,
            },
            {
                "search_engine_internal_id": "p3",
                "year": 2021,
                "title": "Another English Paper",
                "authors": "Carol",
                "abstract": "More English content.",
                "isOpenAccess": True,
                "doi": "10.1/en2",
                "language": "en",
                "entry_source": "manually added",
                "pdf_filename": "2021_Another_English_Paper_10.1_en2.pdf",
                "pdf_downloaded": False,
            },
        ]
    )
    csv_path = searches_path / f"{search_id}__results.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8", sep=";")

    return pid, search_id, searches_path


def _invoke(pid, search_id, *extra):
    return runner.invoke(
        app,
        ["search", "filter", "--pid", pid, "--file", f"{search_id}.yaml", *extra],
    )


def test_filter_excludes_language(projects_dir, mock_no_dotenv, experiment_with_search):
    """--language de drops German rows (exclusion, not keep-matching)."""
    pid, search_id, searches_path = experiment_with_search

    result = _invoke(pid, search_id, "--language", "de")

    assert result.exit_code == 0, result.output
    df = pd.read_csv(searches_path / f"{search_id}__filtered.csv", sep=";")
    assert len(df) == 2
    assert "de" not in set(df["language"])


def test_filter_excludes_source(projects_dir, mock_no_dotenv, experiment_with_search):
    """--source drops rows whose entry_source equals the value."""
    pid, search_id, searches_path = experiment_with_search

    result = _invoke(pid, search_id, "--source", "manually added")

    assert result.exit_code == 0, result.output
    df = pd.read_csv(searches_path / f"{search_id}__filtered.csv", sep=";")
    assert len(df) == 2
    assert "manually added" not in set(df["entry_source"])


def test_filter_excludes_doi(projects_dir, mock_no_dotenv, experiment_with_search):
    """--doi drops the row with the exact DOI value."""
    pid, search_id, searches_path = experiment_with_search

    result = _invoke(pid, search_id, "--doi", "10.1/en1")

    assert result.exit_code == 0, result.output
    df = pd.read_csv(searches_path / f"{search_id}__filtered.csv", sep=";")
    assert len(df) == 2
    assert "10.1/en1" not in set(df["doi"])


def test_filter_excludes_not_downloaded(projects_dir, mock_no_dotenv, experiment_with_search):
    """--downloaded keeps only rows that are downloaded."""
    pid, search_id, searches_path = experiment_with_search

    result = _invoke(pid, search_id, "--downloaded")

    assert result.exit_code == 0, result.output
    df = pd.read_csv(searches_path / f"{search_id}__filtered.csv", sep=";")
    assert len(df) == 1
    assert df.iloc[0]["search_engine_internal_id"] == "p1"


def test_filter_chains_on_existing_filtered(projects_dir, mock_no_dotenv, experiment_with_search):
    """A second run reads the existing __filtered.csv (not the results) and rewrites it."""
    pid, search_id, searches_path = experiment_with_search

    # First filter: drop German → filtered has p1, p3.
    assert _invoke(pid, search_id, "--language", "de").exit_code == 0
    # Second filter: drop manually-added → must read the filtered file, leaving only p1.
    result = _invoke(pid, search_id, "--source", "manually added")

    assert result.exit_code == 0, result.output
    df = pd.read_csv(searches_path / f"{search_id}__filtered.csv", sep=";")
    assert len(df) == 1
    assert df.iloc[0]["search_engine_internal_id"] == "p1"


def test_filter_logs_applied(projects_dir, mock_no_dotenv, experiment_with_search):
    """Each applied filter appends an entry to searches/logs/search-changes.jsonl."""
    pid, search_id, searches_path = experiment_with_search

    assert _invoke(pid, search_id, "--language", "de").exit_code == 0

    entries = read_changes(searches_path)
    assert len(entries) == 1
    entry = entries[0]
    assert entry["command"] == "search filter"
    assert entry["action"] == "filter"
    assert entry["search_id"] == search_id
    assert entry["file"] == f"{search_id}__filtered.csv"
    assert entry["description"] == "language=de"
    assert entry["criteria"] == {"language": "de"}
    assert (entry["rows_in"], entry["rows_out"]) == (3, 2)
    assert len(entry["removed_dois"]) + entry["removed_without_doi"] == 1


def test_filter_no_criteria_raises(projects_dir, mock_no_dotenv, experiment_with_search):
    """Supplying no filter criterion raises UnexpectedCLIParamsException."""
    pid, search_id, _ = experiment_with_search

    result = _invoke(pid, search_id)
    assert result.exit_code != 0
    assert isinstance(result.exception, UnexpectedCLIParamsException)


def test_filter_no_file_raises(projects_dir, mock_no_dotenv, monkeypatch):
    """Omitting --file raises UnexpectedCLIParamsException."""
    os.makedirs(projects_dir / "test-exp")
    monkeypatch.setenv("PROJECT_ID", "test-exp")

    result = runner.invoke(app, ["search", "filter"])
    assert result.exit_code != 0
    assert isinstance(result.exception, UnexpectedCLIParamsException)


def test_filter_missing_source_warns(projects_dir, mock_no_dotenv, experiment_with_search):
    """When neither filtered nor results CSV exists, exits 0 with a warning."""
    pid, search_id, searches_path = experiment_with_search
    (searches_path / f"{search_id}__results.csv").unlink()

    result = _invoke(pid, search_id, "--language", "de")

    assert result.exit_code == 0
    assert "Warning" in result.output
    assert not (searches_path / f"{search_id}__filtered.csv").exists()


def test_filter_dry_run(projects_dir, mock_no_dotenv, experiment_with_search):
    """With --dry-run, no __filtered.csv and no log are written."""
    pid, search_id, searches_path = experiment_with_search

    result = runner.invoke(
        app,
        [
            "--dry-run",
            "search",
            "filter",
            "--pid",
            pid,
            "--file",
            f"{search_id}.yaml",
            "--language",
            "de",
        ],
    )

    assert result.exit_code == 0
    assert "Dry run" in result.output
    assert not (searches_path / f"{search_id}__filtered.csv").exists()
    assert not (searches_path / "logs" / "search-changes.jsonl").exists()


def _write_search(searches_path, search_id, rows):
    """Create a search YAML + __results.csv with the given rows."""
    (searches_path / f"{search_id}.yaml").write_text(
        yaml.dump({"query": "q", "year": "2020-2025", "onlyOpenAccess": False}),
        encoding="utf-8",
    )
    pd.DataFrame(rows).to_csv(
        searches_path / f"{search_id}__results.csv",
        index=False,
        sep=";",
        encoding="utf-8",
    )


def test_filter_all_searches_when_no_file(projects_dir, mock_no_dotenv, monkeypatch):
    """Without --file, the filter is applied to every search and each is logged."""
    pid = "20260409-test-all"
    searches_path = projects_dir / pid / "searches"
    os.makedirs(searches_path)
    monkeypatch.setenv("PROJECT_ID", pid)

    _write_search(
        searches_path,
        "20260101-aaaaaaaa",
        [
            {"doi": "10.1/a-en", "language": "en"},
            {"doi": "10.1/a-de", "language": "de"},
        ],
    )
    _write_search(
        searches_path,
        "20260102-bbbbbbbb",
        [
            {"doi": "10.1/b-de", "language": "de"},
            {"doi": "10.1/b-fr", "language": "fr"},
        ],
    )

    result = runner.invoke(app, ["search", "filter", "--pid", pid, "--language", "de"])
    assert result.exit_code == 0, result.output

    # Both searches get a filtered CSV with German rows removed.
    df_a = pd.read_csv(searches_path / "20260101-aaaaaaaa__filtered.csv", sep=";")
    df_b = pd.read_csv(searches_path / "20260102-bbbbbbbb__filtered.csv", sep=";")
    assert "de" not in set(df_a["language"])
    assert "de" not in set(df_b["language"])
    assert len(df_a) == 1 and len(df_b) == 1

    # Each search has its own entry in the shared log.
    logged = [(entry["file"], entry["description"]) for entry in read_changes(searches_path)]
    assert logged == [
        ("20260101-aaaaaaaa__filtered.csv", "language=de"),
        ("20260102-bbbbbbbb__filtered.csv", "language=de"),
    ]


def test_filter_no_searches_no_file(projects_dir, mock_no_dotenv, monkeypatch):
    """Without --file and no searches present, exits 0 with a message and writes nothing."""
    pid = "20260409-empty"
    searches_path = projects_dir / pid / "searches"
    os.makedirs(searches_path)
    monkeypatch.setenv("PROJECT_ID", pid)

    result = runner.invoke(app, ["search", "filter", "--pid", pid, "--language", "de"])
    assert result.exit_code == 0, result.output
    assert "No searches found." in result.output


def _write_citations(searches_path, search_id, counts):
    rows = []
    for index, count in enumerate(counts):
        rows.append(
            {
                "search_engine_internal_id": f"p{index}",
                "title": f"Paper {index}",
                "doi": f"10.1/{index}",
                "citationCount": count,
            }
        )
    pd.DataFrame(rows).to_csv(searches_path / f"{search_id}__results.csv", sep=";", index=False)


@pytest.mark.parametrize("minimum, kept", [(1, ["p1", "p2", "p3"]), (6, ["p3"])])
def test_filter_min_citations(projects_dir, mock_no_dotenv, experiment_with_search, minimum, kept):
    """--min-citations keeps papers cited at least N times and drops rows without a count."""
    pid, search_id, searches_path = experiment_with_search
    _write_citations(searches_path, search_id, [0, 1, 5, 6, None])

    result = _invoke(pid, search_id, "--min-citations", str(minimum))

    assert result.exit_code == 0, result.output
    assert "1 row(s) had no citation count" in result.output
    df = pd.read_csv(searches_path / f"{search_id}__filtered.csv", sep=";")
    assert list(df["search_engine_internal_id"]) == kept
    (entry,) = read_changes(searches_path)
    assert entry["description"] == f"min-citations={minimum}"
    assert entry["criteria"] == {"min_citations": minimum}
    assert entry["removed_dois"][-1] == "10.1/4"


def test_filter_min_citations_must_be_positive(projects_dir, mock_no_dotenv, experiment_with_search):
    pid, search_id, _ = experiment_with_search

    result = _invoke(pid, search_id, "--min-citations", "0")

    assert result.exit_code == 2
