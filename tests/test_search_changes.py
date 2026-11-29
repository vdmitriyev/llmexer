"""Tests for the search change log (`base/search_changes.py`) and `search log`."""

import json
import os
from unittest.mock import Mock

import pandas as pd
import pytest
import yaml
from rich.console import Console
from typer.testing import CliRunner

from llmexer.base.search import _PAPER_CSV_COLUMNS
from llmexer.base.search_changes import (
    CHANGES_LOG_FILENAME,
    LEGACY_LOG_FILENAME,
    append_change,
    read_changes,
    removed_dois,
)
from llmexer.cli import app
from llmexer.commands.search import _build_changes_table
from llmexer.exceptions import UnexpectedCLIParamsException

runner = CliRunner()

PID = "20261129-changes"
LEGACY_LINES = (
    "2026-11-24 10:00:00 search file: s1__filtered.csv; filter applied: language=de ; "
    "input rows: 4; output rows: 3\n"
    "not a filter line\n"
)


@pytest.fixture()
def project(tmp_path, monkeypatch):
    import llmexer.constants as constants

    monkeypatch.setattr(constants, "PROJECTS_PATH", str(tmp_path))
    monkeypatch.setattr("llmexer.cli.load_dotenv", Mock(return_value=True))
    monkeypatch.setenv("PROJECT_ID", PID)
    searches = tmp_path / PID / "searches"
    os.makedirs(searches / "logs")
    return tmp_path / PID


def _row(**values):
    row = {column: None for column in _PAPER_CSV_COLUMNS}
    row.update(values)
    return row


def _write_search(searches, search_id, rows, suffix="__results.csv"):
    (searches / f"{search_id}.yaml").write_text(
        yaml.dump({"query": "q", "year": "2020-2025", "onlyOpenAccess": False}), encoding="utf-8"
    )
    pd.DataFrame(rows, columns=_PAPER_CSV_COLUMNS).to_csv(searches / f"{search_id}{suffix}", sep=";", index=False)


def _entry(searches, **values):
    fields = dict(
        command="search filter", action="filter", search_id="s1", file="s1__filtered.csv", rows_in=2, rows_out=1
    )
    fields.update(values)
    return append_change(searches, **fields)


def test_removed_dois():
    before = pd.DataFrame({"doi": ["10.1/A", None, " 10.1/b ", "10.1/a"]})
    after = before.iloc[[2]]

    assert removed_dois(before, after) == (["10.1/a"], 1)


def test_append_writes_one_json_line(project):
    searches = project / "searches"
    _entry(searches, description="language=de", criteria={"language": "de"}, dois=["10.1/a"])
    _entry(searches, action="remove")

    lines = (searches / "logs" / CHANGES_LOG_FILENAME).read_bytes().split(b"\n")
    assert lines[-1] == b"" and b"\r" not in lines[0]
    first = json.loads(lines[0])
    assert first["schema"] == 1
    assert first["description"] == "language=de"
    assert first["criteria"] == {"language": "de"}
    assert first["removed_dois"] == ["10.1/a"]
    assert [entry["action"] for entry in read_changes(searches)] == ["filter", "remove"]


def test_legacy_log_is_converted_once(project):
    searches = project / "searches"
    legacy = searches / "logs" / LEGACY_LOG_FILENAME
    legacy.write_text(LEGACY_LINES, encoding="utf-8")

    _entry(searches)
    _entry(searches)

    assert not legacy.exists()
    assert (searches / "logs" / f"{LEGACY_LOG_FILENAME}.bak").read_text(encoding="utf-8") == LEGACY_LINES
    entries = read_changes(searches)
    assert len(entries) == 4
    converted, raw = entries[0], entries[1]
    assert converted["legacy"] is True
    assert converted["search_id"] == "s1"
    assert converted["description"] == "language=de"
    assert (converted["rows_in"], converted["rows_out"]) == (4, 3)
    assert converted["removed_dois"] is None
    assert raw == {"schema": 1, "legacy": True, "raw": "not a filter line"}
    assert "legacy" not in entries[2]


def test_filter_dry_run_writes_no_log(project):
    searches = project / "searches"
    _write_search(searches, "s1", [_row(doi="10.1/a", language="de"), _row(doi="10.1/b", language="en")])

    result = runner.invoke(app, ["--dry-run", "search", "filter", "--language", "de"])

    assert result.exit_code == 0, result.output
    assert not (searches / "logs" / CHANGES_LOG_FILENAME).exists()


def test_merge_is_logged(project):
    searches = project / "searches"
    _write_search(searches, "s1", [_row(doi="10.1/a"), _row(doi="10.1/b")])
    _write_search(searches, "s2", [_row(doi="10.1/b")])

    result = runner.invoke(app, ["search", "merge"])

    assert result.exit_code == 0, result.output
    (entry,) = read_changes(searches)
    assert entry["action"] == "merge"
    assert entry["command"] == "search merge"
    assert entry["search_id"] == PID
    assert entry["file"] == f"{PID}__merged_results.csv"
    assert (entry["rows_in"], entry["rows_out"]) == (3, 2)
    assert entry["details"] == {"searches": ["s1", "s2"]}


def test_sync_is_logged_only_when_something_changed(project):
    searches = project / "searches"
    os.makedirs(project / "papers")
    (project / "papers" / "a.pdf").write_bytes(b"%PDF")
    _write_search(searches, "s1", [_row(doi="10.1/a", pdf_filename="a.pdf", pdf_downloaded=False)])

    assert runner.invoke(app, ["search", "sync"]).exit_code == 0
    assert runner.invoke(app, ["search", "sync"]).exit_code == 0

    (entry,) = read_changes(searches)
    assert entry["action"] == "sync"
    assert entry["file"] == "s1__results.csv"
    assert entry["details"] == {"updated": 1, "added": 0}


def test_search_log_table_and_filters(project):
    searches = project / "searches"
    _entry(searches, description="language=de")
    _entry(searches, search_id="s2", file="s2__filtered.csv", action="remove", description="doi=10.1/x")

    result = runner.invoke(app, ["search", "log"])
    assert result.exit_code == 0, result.output
    assert "Search changes" in result.output

    console = Console(width=200, record=True)
    console.print(_build_changes_table(read_changes(searches)))
    table = console.export_text()
    assert "language=de" in table and "doi=10.1/x" in table and "2 → 1" in table

    result = runner.invoke(app, ["search", "log", "--file", "s2.yaml", "--json"])
    assert [json.loads(line)["description"] for line in result.output.splitlines()] == ["doi=10.1/x"]

    result = runner.invoke(app, ["search", "log", "--action", "filter", "--json"])
    assert [json.loads(line)["description"] for line in result.output.splitlines()] == ["language=de"]


def test_search_log_unknown_action(project):
    result = runner.invoke(app, ["search", "log", "--action", "drop"])

    assert isinstance(result.exception, UnexpectedCLIParamsException)


def test_search_log_without_entries(project):
    result = runner.invoke(app, ["search", "log"])

    assert result.exit_code == 0
    assert "No changes logged." in result.output


def test_search_log_reads_legacy_log_without_converting(project):
    legacy = project / "searches" / "logs" / LEGACY_LOG_FILENAME
    legacy.write_text(LEGACY_LINES, encoding="utf-8")

    result = runner.invoke(app, ["search", "log", "--json"])

    assert result.exit_code == 0, result.output
    assert json.loads(result.output.splitlines()[0])["description"] == "language=de"
    assert legacy.exists()
    assert not (project / "searches" / "logs" / CHANGES_LOG_FILENAME).exists()
