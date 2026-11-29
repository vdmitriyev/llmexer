"""Change log of the search CSVs: ``searches/logs/search-changes.jsonl``.

One JSON object per line, appended by every command that changes a search CSV
(``search run`` / ``filter`` / ``sync`` / ``merge``, ``papers remove`` / ``download``).
``base/analysis/prisma.py`` reads the file on its own, since it imports nothing from llmexer.
"""

import json
import os
import re
from datetime import datetime
from typing import Callable, NamedTuple

import pandas as pd

from llmexer.base.search import _normalize_text
from llmexer.common import ensure_directory_exists
from llmexer.constants import SEARCHES_LOGS_DIR
from llmexer.logger import get_logger
from llmexer.version import package_version

logger = get_logger(__name__)

CHANGES_LOG_FILENAME = "search-changes.jsonl"
LEGACY_LOG_FILENAME = "filters-applied.log"
LEGACY_BACKUP_SUFFIX = ".bak"
SCHEMA_VERSION = 1

ACTIONS = ("add", "filter", "remove", "sync", "merge")

_LEGACY_LINE_RE = re.compile(
    r"^(?P<timestamp>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) search file: (?P<file>\S+); "
    r"filter applied: (?P<description>.*?) ; input rows: (?P<rows_in>\d+); output rows: (?P<rows_out>\d+)$"
)
_FILTERED_SUFFIX = "__filtered.csv"


class SearchFilter(NamedTuple):
    """One exclusion filter: a readable label, the same as a dict, and the keep-mask builder.

    ``note``, when set, gets the rows before the filter and returns an extra line to print (or ``None``).
    """

    description: str
    criteria: dict
    keep_mask: Callable[[pd.DataFrame], pd.Series]
    note: Callable[[pd.DataFrame], str | None] | None = None


def changes_log_path(searches_path) -> str:
    return os.path.join(searches_path, SEARCHES_LOGS_DIR, CHANGES_LOG_FILENAME)


def legacy_log_path(searches_path) -> str:
    return os.path.join(searches_path, SEARCHES_LOGS_DIR, LEGACY_LOG_FILENAME)


def removed_dois(before: pd.DataFrame, after: pd.DataFrame) -> tuple[list[str], int]:
    """DOIs of the rows in ``before`` that are not in ``after``, and the number of those rows with no DOI.

    Filters keep the index, so the dropped rows are the index difference.
    """

    dropped = before.loc[before.index.difference(after.index)]
    if "doi" not in dropped.columns:
        return [], len(dropped)

    dois = []
    without_doi = 0
    for value in dropped["doi"]:
        doi = _normalize_text(value)
        if not doi:
            without_doi += 1
        elif doi not in dois:
            dois.append(doi)
    return dois, without_doi


def append_change(
    searches_path,
    *,
    command: str,
    action: str,
    search_id: str,
    file: str,
    rows_in: int,
    rows_out: int,
    description: str = "",
    criteria: dict | None = None,
    dois: list[str] | None = None,
    without_doi: int = 0,
    details: dict | None = None,
) -> dict:
    """Append one entry to the change log and return it. Converts an old ``filters-applied.log`` first."""

    ensure_directory_exists(os.path.join(searches_path, SEARCHES_LOGS_DIR))
    convert_legacy_log(searches_path)

    record = {
        "schema": SCHEMA_VERSION,
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "llmexer_version": package_version(),
        "command": command,
        "action": action,
        "search_id": search_id,
        "file": file,
        "description": description,
        "criteria": criteria or {},
        "rows_in": int(rows_in),
        "rows_out": int(rows_out),
        "removed_dois": dois or [],
        "removed_without_doi": int(without_doi),
        "details": details or {},
    }
    _append_lines(changes_log_path(searches_path), [record])
    return record


def append_merge_change(searches_path, *, command: str, pid: str, output_path, csv_paths, merged_df, run_columns):
    """Log one ``merge`` entry: the rows of every input CSV in, the unique publications out."""

    rows_in = 0
    for csv_path in csv_paths:
        rows_in += len(pd.read_csv(csv_path, sep=";"))
    return append_change(
        searches_path,
        command=command,
        action="merge",
        search_id=pid,
        file=os.path.basename(output_path),
        rows_in=rows_in,
        rows_out=len(merged_df),
        details={"searches": list(run_columns)},
    )


def read_changes(searches_path) -> list[dict]:
    """Every entry of the change log, oldest first; an old ``filters-applied.log`` is read in memory if there is no new log."""

    path = changes_log_path(searches_path)
    if not os.path.isfile(path):
        legacy_path = legacy_log_path(searches_path)
        if os.path.isfile(legacy_path):
            return parse_legacy_log(legacy_path)
        return []

    entries = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                entries.append(json.loads(line))
    return entries


def parse_legacy_log(path) -> list[dict]:
    """Entries of an old ``filters-applied.log``, in the new shape and marked ``legacy``."""

    entries = []
    with open(path, encoding="utf-8") as f:
        lines = f.read().splitlines()
    for line in lines:
        if not line.strip():
            continue
        match = _LEGACY_LINE_RE.match(line.strip())
        if match is None:
            entries.append({"schema": SCHEMA_VERSION, "legacy": True, "raw": line})
            continue
        file = match.group("file")
        search_id = file[: -len(_FILTERED_SUFFIX)] if file.endswith(_FILTERED_SUFFIX) else file
        timestamp = datetime.strptime(match.group("timestamp"), "%Y-%m-%d %H:%M:%S")
        entries.append(
            {
                "schema": SCHEMA_VERSION,
                "legacy": True,
                "timestamp": timestamp.isoformat(timespec="seconds"),
                "llmexer_version": None,
                "command": None,
                "action": "filter",
                "search_id": search_id,
                "file": file,
                "description": match.group("description"),
                "criteria": {},
                "rows_in": int(match.group("rows_in")),
                "rows_out": int(match.group("rows_out")),
                "removed_dois": None,
                "removed_without_doi": None,
                "details": {},
            }
        )
    return entries


def convert_legacy_log(searches_path) -> bool:
    """Move the entries of an old ``filters-applied.log`` into the change log and rename it to ``.bak``.

    Returns ``True`` when there was a file to convert.
    """

    legacy_path = legacy_log_path(searches_path)
    if not os.path.isfile(legacy_path):
        return False

    entries = parse_legacy_log(legacy_path)
    _append_lines(changes_log_path(searches_path), entries)
    backup_path = legacy_path + LEGACY_BACKUP_SUFFIX
    os.replace(legacy_path, backup_path)
    logger.info("Converted %d entries of '%s' into '%s'", len(entries), legacy_path, CHANGES_LOG_FILENAME)
    return True


def _append_lines(path, records: list[dict]) -> None:
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
