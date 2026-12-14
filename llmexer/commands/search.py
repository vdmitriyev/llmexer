"""Search group commands of the CLI interface."""

import json
import os
from datetime import datetime
from pathlib import Path

import pandas as pd
import typer
import yaml
from rich.markup import escape
from rich.table import Table

from llmexer.base.search import (
    _PAPER_CSV_COLUMNS,
    DEFAULT_OPEN_ACCESS_PARAM,
    DEFAULT_SEARCH_YEAR_PARAM,
    combine_new_records,
    gather_search_csvs,
    generate_search_id,
    merge_search_csvs,
    read_search_engines,
    read_search_params,
    read_search_queries,
    save_search_query,
    synf_df_runs_of_search_and_papers,
    write_records_to_csv,
    write_search_queries,
)
from llmexer.base.search_changes import (
    ACTIONS,
    append_change,
    append_merge_change,
    read_changes,
    removed_dois,
)
from llmexer.base.search_engines import (
    ENGINES,
    check_search_queries,
    convert_query,
    raw_file_suffixes,
    resolve_engines,
)
from llmexer.base.search_export import export_csv_to_html
from llmexer.base.search_filters import FILTER_OPTIONS, build_filters
from llmexer.base.search_query import describe_notation, detect_notation
from llmexer.common import (
    ensure_directory_exists,
    get_project_directory_path,
    get_proper_pid,
)
from llmexer.configs import console, cprint, settings
from llmexer.constants import PAPERS_DIR, SEARCHES_DIR, SEARCHES_LOGS_DIR
from llmexer.exceptions import (
    LLMExerException,
    SearchQueryNotationException,
    SearchResultsAlreadyExistException,
    UnexpectedCLIParamsException,
)
from llmexer.logger import get_logger

logger = get_logger()

app = typer.Typer(help="Search online digital libraries for papers and metadata.")


@app.callback(invoke_without_command=True)
def main(ctx: typer.Context) -> None:
    """Search online digital libraries for papers and metadata."""

    # Bare `llmexer search` lists what the project already searched, which is
    # the question it looks like. The help is still one `--help` away.
    if ctx.invoked_subcommand is None:
        list_searches(pid=None)


QUERY_HELP = "Query string for the search, in Semantic Scholar ('+ | -') or OpenAlex ('AND OR NOT') notation, not both"

# Default values
DEFAULT_QUERY_PARAM = (
    '("machine learning" | "statistical learning" | "data science") '
    '+ "computer science" + influence + ("use case" | "case study")'
)

# Suffixes for the project-wide merged files: `<pid>__merged_results.csv` and
# `<pid>__merged_filtered.csv`.
MERGED_RESULTS_SUFFIX = "__merged_results.csv"
MERGED_FILTERED_SUFFIX = "__merged_filtered.csv"

# Subdirectory (within `searches/`) holding the raw JSON search responses.
SEARCH_JSONS_DIR = "jsons"

# Shared audit log (within `searches/logs/`) recording every applied filter.

# Raw JSON responses live in the `jsons/` subdir; the download-failed CSV lives in the
# `logs/` subdir; the rest sit directly in `searches/`.
_SEARCH_DOWNLOAD_FAILED_SUFFIX = "__results_download_failed.csv"
# Records found per engine before duplicates were removed, for PRISMA (`analysis draw-prisma`).
_SEARCH_COUNTS_SUFFIX = "__counts.json"
_SEARCH_FILE_SUFFIXES = [
    ".yaml",
    "__results.csv",
    "__filtered.csv",
]


def _build_stats_grid(df):
    """Build the 2-column stats grid (Publications per Year + Open Access) for a dataframe."""
    year_counts = df["year"].dropna().astype(int).value_counts().sort_index(ascending=False)
    year_df = year_counts.rename("count").to_frame()
    year_df["pct"] = (year_df["count"] / year_df["count"].sum() * 100).round(1)
    table1 = Table(title="Papers by Year", expand=True)
    table1.add_column("Year", style="cyan", no_wrap=True, min_width=6)
    table1.add_column("Count", style="green", justify="right", min_width=5)
    table1.add_column("%", style="yellow", justify="right")
    for year, row in year_df.iterrows():
        table1.add_row(str(year), str(int(row["count"])), f"{row['pct']}%")

    total = len(df)

    def _pct(n):
        return f"{round(n / total * 100, 1)}%" if total else "0%"

    table2 = Table(title="Stats Breakdown", expand=True)
    table2.add_column("Stat", no_wrap=True)
    table2.add_column("Count", style="cyan", justify="right")
    table2.add_column("%", style="cyan", justify="right")

    table2.add_row(
        "[white]Total:[/white] [bold white]papers[/bold white]",
        str(total),
        "100%",
    )

    oa_true = int(df["isOpenAccess"].sum())
    table2.add_row(
        f"[white]Open Access:[/white] [magenta]True[/magenta]",
        f"[magenta]{oa_true}[/magenta]",
        f"[magenta]{_pct(oa_true)}[/magenta]",
    )

    if "entry_source" in df.columns:
        for src, cnt in df["entry_source"].fillna("").value_counts().items():
            table2.add_row(
                f"[white]Entry Source:[/white] [magenta]{src}[/magenta]",
                f"[magenta]{int(cnt)}[/magenta]",
                f"[magenta]{_pct(int(cnt))}[/magenta]",
            )

    for lang, cnt in df["language"].value_counts().items():
        table2.add_row(
            f"[white]Language:[/white] [magenta]{lang}[/magenta]",
            f"[magenta]{int(cnt)}[/magenta]",
            f"[magenta]{_pct(int(cnt))}[/magenta]",
        )

    if "pdf_downloaded" in df.columns:
        dl_existing = int(df["pdf_downloaded"].fillna(False).astype(bool).sum())
        dl_missing = total - dl_existing
        table2.add_row(
            "[white]PDF:[/white] [bold green]existing[/bold green]",
            f"[bold green]{dl_existing}[/bold green]",
            f"[bold green]{_pct(dl_existing)}[/bold green]",
        )
        table2.add_row(
            "[white]PDF:[/white] [bold red]missing[/bold red]",
            f"[bold red]{dl_missing}[/bold red]",
            f"[bold red]{_pct(dl_missing)}[/bold red]",
        )

    if "txt_filename" in df.columns:
        txt_existing = int(df["txt_filename"].fillna("").astype(str).str.strip().ne("").sum())
        txt_missing = total - txt_existing
        table2.add_row(
            "[white]TXT:[/white] [bold green]existing[/bold green]",
            f"[bold green]{txt_existing}[/bold green]",
            f"[bold green]{_pct(txt_existing)}[/bold green]",
        )
        table2.add_row(
            "[white]TXT:[/white] [bold red]missing[/bold red]",
            f"[bold red]{txt_missing}[/bold red]",
            f"[bold red]{_pct(txt_missing)}[/bold red]",
        )

    if "markdown_filename" in df.columns:
        md_existing = int(df["markdown_filename"].fillna("").astype(str).str.strip().ne("").sum())
        md_missing = total - md_existing
        table2.add_row(
            "[white]Markdown:[/white] [bold green]existing[/bold green]",
            f"[bold green]{md_existing}[/bold green]",
            f"[bold green]{_pct(md_existing)}[/bold green]",
        )
        table2.add_row(
            "[white]Markdown:[/white] [bold red]missing[/bold red]",
            f"[bold red]{md_missing}[/bold red]",
            f"[bold red]{_pct(md_missing)}[/bold red]",
        )

    layout = Table.grid(padding=(0, 2))
    layout.add_column(ratio=1)
    layout.add_column(ratio=1)
    layout.add_row(table1, table2)

    return layout


def print_search_header(pid, search_id, query, year, only_open_access):
    header = Table(show_header=False, box=None, padding=(0, 1))
    header.add_column(style="bold white", no_wrap=True)
    header.add_column()
    header.add_row("Project:", f"[bold yellow]{pid}[/bold yellow]")
    header.add_row("Search ID:", f"[bold yellow]{search_id}[/bold yellow]")
    header.add_row("Query:", f"[bold green]{query}[/bold green]")
    header.add_row("Notation:", f"[bold cyan]{describe_notation(query)}[/bold cyan]")
    header.add_row("Year:", f"[bold cyan]{year}[/bold cyan]")
    header.add_row("Only Open Access:", f"[bold magenta]{only_open_access}[/bold magenta]")
    console.print(header)


def _export_csv(csv_path, pid, rewrite, papers_path=None):
    """Render a single search CSV to an HTML file next to it. Returns True when written.

    Rows whose `pdf_filename` is a file in `papers_path` are highlighted as downloaded.
    """

    html_path = f"{os.path.splitext(csv_path)[0]}.html"

    if os.path.exists(html_path) and not rewrite:
        cprint(
            f"[bold yellow]Warning:[/bold yellow] '{Path(html_path).name}' already exists. "
            "Use --rewrite to overwrite."
        )
        return False

    if settings.dry_run:
        cprint(f"[bold yellow]Dry run:[/bold yellow] would write '{html_path}'")
        return False

    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    rows = export_csv_to_html(csv_path, html_path, pid, generated_at, papers_path=papers_path)

    cprint(f"File with export ([magenta]HTML[/magenta]) — {rows} rows:\n  {html_path}")
    return True


def _collect_export_csvs(file, csv_file, pid, experiment_path, searches_path):
    """Resolve ``--file`` / ``--csv-file`` into the list of search CSVs to export."""

    if csv_file is not None:
        csv_path = csv_file if os.path.isabs(csv_file) else os.path.join(searches_path, csv_file)
        if not os.path.exists(csv_path):
            raise LLMExerException(f"Search results CSV does not exist: '{csv_file}'")
        return [csv_path]

    if file is not None:
        search_id, query, year, only_open_access = read_search_params(
            f"{os.path.splitext(os.path.basename(file))[0]}.yaml", experiment_path
        )
        print_search_header(pid, search_id, query, year, only_open_access)
        csv_paths = [
            os.path.join(searches_path, f"{search_id}{suffix}") for suffix in ("__results.csv", "__filtered.csv")
        ]
        return [p for p in csv_paths if os.path.exists(p)]

    csv_paths = []
    for yaml_path in sorted(Path(searches_path).glob("*.yaml")):
        for suffix in ("__results.csv", "__filtered.csv"):
            candidate = os.path.join(searches_path, f"{yaml_path.stem}{suffix}")
            if os.path.exists(candidate):
                csv_paths.append(candidate)

    for suffix in (MERGED_RESULTS_SUFFIX, MERGED_FILTERED_SUFFIX):
        candidate = os.path.join(searches_path, f"{pid}{suffix}")
        if os.path.exists(candidate):
            csv_paths.append(candidate)

    return csv_paths


@app.command()
def create(
    query: str = typer.Option(
        DEFAULT_QUERY_PARAM,
        "--query",
        help=QUERY_HELP,
    ),
    pid: str = typer.Option(
        None,
        "--pid",
        help="Project ID to store the search config. If not provided, uses PROJECT_ID from .env.",
    ),
) -> None:
    """Create a new search configuration YAML file"""

    detect_notation(query)
    engines = resolve_engines()
    pid = get_proper_pid(pid)
    experiment_path = get_project_directory_path(pid)

    search_id, yaml_filename = save_search_query(
        experiment_path, query, DEFAULT_SEARCH_YEAR_PARAM, DEFAULT_OPEN_ACCESS_PARAM, engines
    )

    cprint(f"Created search config: [bold yellow]{yaml_filename}[/bold yellow]")
    cprint(f"Query: [bold green]{query}[/bold green]")
    cprint(f"Engines: [bold cyan]{', '.join(engines)}[/bold cyan]")


def _convert_for_engines(query: str, engines: list[str]) -> dict[str, tuple[str | None, str | None]]:
    """Engine key -> ``(converted string, None)``, or ``(None, reason)`` when it cannot be converted."""

    converted = {}
    for key in engines:
        try:
            converted[key] = (convert_query(query, key), None)
        except SearchQueryNotationException as e:
            converted[key] = (None, str(e))
    return converted


@app.command()
def convert(
    query: str = typer.Option(None, "--query", help=QUERY_HELP),
    file: str = typer.Option(None, "--file", help="Name of the YAML search file whose `query` is converted"),
    pid: str = typer.Option(
        None,
        "--pid",
        help="Project ID of the search file. If not provided, uses PROJECT_ID from .env.",
    ),
) -> None:
    """Convert a query into the syntax of each search engine

    With --query, prints the query converted for every engine. With --file,
    converts the file's `query` for the file's engines and writes the results into
    its `queries:`, where they can be edited; engines that already have their own
    string there keep it. Supports --dry-run.
    """

    if (query is None) == (file is None):
        raise UnexpectedCLIParamsException("Give exactly one of --query or --file.")

    if query is not None:
        detect_notation(query)
        engines = list(ENGINES)
        table = Table(title="Query per search engine", border_style="bright_blue", show_lines=True)
        table.add_column("Engine", style="bold cyan", no_wrap=True)
        table.add_column("Search string")
        for key, (converted, reason) in _convert_for_engines(query, engines).items():
            table.add_row(key, escape(converted) if converted is not None else f"[red]{escape(reason)}[/red]")
        console.print(table)
        return

    pid = get_proper_pid(pid)
    experiment_path = get_project_directory_path(pid)
    search_id, file_query, _, _ = read_search_params(file, experiment_path)
    if not file_query:
        raise LLMExerException(f"The search file '{file}' has no `query` to convert.")
    detect_notation(file_query)
    engines = resolve_engines(read_search_engines(file, experiment_path))
    existing = read_search_queries(file, experiment_path)
    check_search_queries(existing, engines)  # unknown engine names or non-string values stop here
    existing = {str(key).strip().lower(): value for key, value in (existing or {}).items()}

    queries: dict[str, str] = {}
    table = Table(title=f"Search '{search_id}': query per search engine", border_style="bright_blue", show_lines=True)
    table.add_column("Engine", style="bold cyan", no_wrap=True)
    table.add_column("Search string")
    table.add_column("In the file")
    for key, (converted, reason) in _convert_for_engines(file_query, engines).items():
        own = existing.get(key)
        if isinstance(own, str) and own.strip():
            queries[key] = own
            table.add_row(key, escape(own), "[yellow]kept: own string already in queries:[/yellow]")
        elif converted is None:
            table.add_row(key, f"[red]{escape(reason)}[/red]", "[red]not written[/red]")
        else:
            queries[key] = converted
            table.add_row(key, escape(converted), "[green]written[/green]")
    for key, value in existing.items():
        if key not in queries and isinstance(value, str) and value.strip():
            queries[key] = value  # an own string for an engine the search does not use: left as it is
    console.print(table)

    if settings.dry_run:
        cprint(f"[bold yellow]Dry run:[/bold yellow] would update `queries:` in '{file}'")
        return
    path = write_search_queries(file, experiment_path, queries)
    logger.info("search convert: wrote queries for %s into '%s'", ", ".join(queries) or "no engine", path)
    cprint(f"Updated `queries:` in: [bold yellow]{path}[/bold yellow]")
    cprint("Edit a string there to change what that engine is sent; `search run --file` uses it as written.")


@app.command(name="list")
def list_searches(
    pid: str = typer.Option(
        None,
        "--pid",
        help="Project ID. If not provided, uses PROJECT_ID from .env.",
    ),
) -> None:
    """List all search YAML files for a project"""
    from datetime import datetime, timezone

    pid = get_proper_pid(pid)
    experiment_path = get_project_directory_path(pid)
    searches_path = os.path.join(experiment_path, SEARCHES_DIR)

    if not os.path.isdir(searches_path):
        cprint("No searches found.")
        return

    yaml_files = sorted(Path(searches_path).glob("*.yaml"))
    if not yaml_files:
        cprint("No searches found.")
        return

    table = Table()
    table.add_column("#", justify="right", style="cyan", no_wrap=True)
    table.add_column("Search file", style="cyan", no_wrap=True)
    table.add_column("Query", style="white")
    table.add_column("Year", style="cyan", no_wrap=True)
    table.add_column("Created", style="cyan", no_wrap=True)
    table.add_column("Results", justify="center", no_wrap=True)

    for i, yaml_path in enumerate(yaml_files, start=1):
        search_id = yaml_path.stem
        with open(yaml_path, "r", encoding="utf-8") as f:
            params = yaml.safe_load(f)
        query = params.get("query", "")
        year = params.get("year", DEFAULT_SEARCH_YEAR_PARAM)
        ctime = datetime.fromtimestamp(yaml_path.stat().st_ctime, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        results_csv = os.path.join(searches_path, f"{search_id}__results.csv")
        results_display = "[bold green]Yes[/bold green]" if os.path.exists(results_csv) else "[dim]No[/dim]"
        table.add_row(str(i), yaml_path.name, query, year, ctime, results_display)

    console.print(table)
    latest_name = yaml_files[-1].name
    cprint("\nExample to view search stats:")
    cprint(f"[bold yellow]llmexer search stats --file {latest_name}[/bold yellow]")


def print_info_not_search_file(file, results_csv):
    cprint(f"\n[bold yellow]Warning![/bold yellow] Results file not found:\n[cyan]{results_csv}[/cyan]")
    cprint(f"\nRun search command first:")
    cprint(f"[bold yellow]search run --file {file}[/bold yellow]")


@app.command(name="rename")
def rename_search(
    old_id: str = typer.Option(
        ...,
        "--old-id",
        help="Current search ID (or full YAML filename) to rename.",
    ),
    new_id: str = typer.Option(
        ...,
        "--new-id",
        help="New search ID.",
    ),
    pid: str = typer.Option(
        None,
        "--pid",
        help="Project ID. If not provided, uses PROJECT_ID from .env.",
    ),
) -> None:
    """Rename a search and all its associated files"""

    # Strip .yaml extension if passed as full filename
    old_id = os.path.splitext(old_id)[0]
    new_id = os.path.splitext(new_id)[0]

    pid = get_proper_pid(pid)
    experiment_path = get_project_directory_path(pid)
    searches_path = os.path.join(experiment_path, SEARCHES_DIR)

    old_yaml = os.path.join(searches_path, f"{old_id}.yaml")
    new_yaml = os.path.join(searches_path, f"{new_id}.yaml")

    if not os.path.exists(old_yaml):
        raise LLMExerException(f"Search '{old_id}' does not exist.")

    if os.path.exists(new_yaml):
        raise LLMExerException(f"Search '{new_id}' already exists.")

    for suffix in _SEARCH_FILE_SUFFIXES:
        src = os.path.join(searches_path, f"{old_id}{suffix}")
        dst = os.path.join(searches_path, f"{new_id}{suffix}")
        if os.path.exists(src):
            os.rename(src, dst)

    # The raw JSON responses live in the `jsons/` subdirectory.
    jsons_path = os.path.join(searches_path, SEARCH_JSONS_DIR)
    for suffix in raw_file_suffixes():
        json_src = os.path.join(jsons_path, f"{old_id}{suffix}")
        if os.path.exists(json_src):
            os.rename(json_src, os.path.join(jsons_path, f"{new_id}{suffix}"))

    # The download-failed CSV lives in the `logs/` subdirectory.
    logs_path = os.path.join(searches_path, SEARCHES_LOGS_DIR)
    failed_src = os.path.join(logs_path, f"{old_id}{_SEARCH_DOWNLOAD_FAILED_SUFFIX}")
    failed_dst = os.path.join(logs_path, f"{new_id}{_SEARCH_DOWNLOAD_FAILED_SUFFIX}")
    if os.path.exists(failed_src):
        os.rename(failed_src, failed_dst)
    counts_src = os.path.join(logs_path, f"{old_id}{_SEARCH_COUNTS_SUFFIX}")
    if os.path.exists(counts_src):
        os.rename(counts_src, os.path.join(logs_path, f"{new_id}{_SEARCH_COUNTS_SUFFIX}"))

    cprint(f"Renamed search: [bold yellow]{old_id}[/bold yellow] → [bold yellow]{new_id}[/bold yellow]")


def _write_search_counts(jsons_path: str, search_id: str, counts: dict) -> None:
    """Keep the per-engine counts of one search run in ``logs/<id>__counts.json``."""

    logs_path = os.path.join(os.path.dirname(jsons_path), SEARCHES_LOGS_DIR)
    ensure_directory_exists(logs_path)
    with open(os.path.join(logs_path, f"{search_id}{_SEARCH_COUNTS_SUFFIX}"), "w", encoding="utf-8") as f:
        json.dump(counts, f, indent=2)


@app.command()
def run(
    query: str = typer.Option(
        None,
        "--query",
        help=QUERY_HELP,
    ),
    file: str = typer.Option(
        None,
        "--file",
        help="Name of the YAML file with search parameters",
    ),
    pid: str = typer.Option(
        None,
        "--pid",
        help="Project ID to be used to store search results. If not provided, uses PROJECT_ID from .env.",
    ),
    limit: int = typer.Option(
        None,
        "--limit",
        help="Maximum number of papers to retrieve (fetched in batches of 100)",
    ),
    batch: int = typer.Option(
        1000,
        "--batch",
        help="A number of papers to retrieve at once",
    ),
    rewrite: bool = typer.Option(
        False,
        "--rewrite",
        help="Overwrite existing result files if they already exist.",
    ),
) -> None:
    """Runs a new search and saves results"""

    if query is not None and file is not None:
        raise UnexpectedCLIParamsException("Only one can be set: query or file")

    pid = get_proper_pid(pid)
    experiment_path = get_project_directory_path(pid)

    own_queries: dict[str, str] = {}
    if query:
        detect_notation(query)
        year = DEFAULT_SEARCH_YEAR_PARAM
        only_open_access = DEFAULT_OPEN_ACCESS_PARAM
        engines = resolve_engines()
        search_id, yaml_filename = save_search_query(
            experiment_path, query, DEFAULT_SEARCH_YEAR_PARAM, DEFAULT_OPEN_ACCESS_PARAM, engines
        )
        cprint(f"Query saved to: [bold blue]{yaml_filename}[/bold blue]")
    if file:
        search_id, query, year, only_open_access = read_search_params(file, experiment_path, query)
        engines = resolve_engines(read_search_engines(file, experiment_path))
        own_queries, query_warnings = check_search_queries(read_search_queries(file, experiment_path), engines)
        for warning in query_warnings:
            logger.warning(warning)
            cprint(f"[bold yellow]Warning:[/bold yellow] {warning}")
        cprint(f"Loaded config from: [bold blue]{file}[/bold blue]")
    elif not query:
        raise LLMExerException("No query provided. Use --query or --file with a YAML file.")
    detect_notation(query)

    cprint(f"Limit: [bold blue]{limit}[/bold blue]")

    searches_path = os.path.join(experiment_path, SEARCHES_DIR)
    ensure_directory_exists(searches_path)
    jsons_path = os.path.join(searches_path, SEARCH_JSONS_DIR)
    ensure_directory_exists(jsons_path)

    csv_path = os.path.join(searches_path, f"{search_id}__results.csv")
    raw_paths = {key: os.path.join(jsons_path, f"{search_id}{ENGINES[key].raw_suffix}") for key in engines}

    if not rewrite:
        existing = [p for p in [*raw_paths.values(), csv_path] if os.path.exists(p)]
        if existing:
            raise SearchResultsAlreadyExistException(
                f"Result files already exist: {existing}. Use --rewrite to overwrite."
            )

    if settings.dry_run:
        cprint(f"[bold yellow]Dry run:[/bold yellow] engines {', '.join(engines)}")
        for path in [*raw_paths.values(), csv_path]:
            cprint(f"[bold yellow]Dry run:[/bold yellow] would write '{path}'")
        return

    print_search_header(pid, search_id, query, year, only_open_access)
    cprint(f"Engines: [bold cyan]{', '.join(engines)}[/bold cyan]")
    logger.info(
        "Search '%s' (project '%s'): query %r (%s notation), year %s, only open access %s, engines %s; "
        "own strings from queries: %s",
        search_id,
        pid,
        query,
        describe_notation(query),
        year,
        only_open_access,
        ", ".join(engines),
        ", ".join(own_queries) or "none",
    )

    records: list[dict] = []
    counts: dict = {}
    for index, key in enumerate(engines):
        engine_info = ENGINES[key]
        if engine_info.required_env and not os.getenv(engine_info.required_env):
            cprint(f"[yellow]{engine_info.label} skipped[/yellow] ({engine_info.required_env} not set)")
            found = []
        else:
            found = engine_info.runner(
                query,
                year,
                only_open_access,
                batch,
                limit,
                raw_paths[key],
                csv_path,
                cprint,
                custom_query=own_queries.get(key),
            )
        before = len(records)
        records = combine_new_records(records, found)
        added = len(records) - before
        counts[key] = len(found)
        # The first engine has nothing to duplicate; the key layout matches files written before 0.6.2.
        if index:
            counts[f"{key}_duplicates"] = len(found) - added
        write_records_to_csv(records, csv_path)
        append_change(
            searches_path,
            command="search run",
            action="add",
            search_id=search_id,
            file=Path(csv_path).name,
            rows_in=before,
            rows_out=len(records),
            description=engine_info.label,
            details={"engine": key, "found": len(found), "added": added},
        )
        if found or not engine_info.required_env or os.getenv(engine_info.required_env):
            cprint(f"[bold green]{engine_info.label}:[/bold green] {len(found)} found, {added} new added")
            cprint(f"File with {engine_info.label} raw responses ([magenta]JSON[/magenta]):\n  {raw_paths[key]}")

    _write_search_counts(jsons_path, search_id, counts)

    cprint(f"[bold green]Total retrieved:[/bold green] {len(records)} paper(s)")
    cprint(f"File with results ([magenta]CSV[/magenta]):\n  {csv_path}")


@app.command()
def merge(
    pid: str = typer.Option(
        None,
        "--pid",
        help="Project ID whose searches to merge. If not provided, uses PROJECT_ID from .env.",
    ),
    rewrite: bool = typer.Option(
        False,
        "--rewrite",
        help="Overwrite the merged file if it already exists.",
    ),
) -> None:
    """Merge a project's search results into two deduplicated CSVs.

    Produces ``<pid>__merged_results.csv`` from every ``*__results.csv`` and
    ``<pid>__merged_filtered.csv`` from every ``*__filtered.csv``. Publications are deduplicated
    by DOI (falling back to title). Each source search becomes a binary column named after its
    YAML file (the search id, without ``.yaml``), plus a ``duplicates_counter`` column holding
    the number of duplicate occurrences (one less than the number of searches each publication
    was found in).
    """

    pid = get_proper_pid(pid)
    experiment_path = get_project_directory_path(pid)
    searches_path = os.path.join(experiment_path, SEARCHES_DIR)

    results_csvs, filtered_csvs = gather_search_csvs(searches_path)
    if not results_csvs and not filtered_csvs:
        raise LLMExerException(f"No search result files found in '{searches_path}'. Run `search run` first.")

    # (source csvs, stem suffix to strip, output path, label)
    jobs = []
    if results_csvs:
        jobs.append(
            (
                results_csvs,
                "__results",
                os.path.join(searches_path, f"{pid}{MERGED_RESULTS_SUFFIX}"),
                "results",
            )
        )
    if filtered_csvs:
        jobs.append(
            (
                filtered_csvs,
                "__filtered",
                os.path.join(searches_path, f"{pid}{MERGED_FILTERED_SUFFIX}"),
                "filtered",
            )
        )

    existing = [out for _, _, out, _ in jobs if os.path.exists(out)]
    if existing and not rewrite:
        raise SearchResultsAlreadyExistException(
            f"Merged file(s) already exist: {existing}. Use --rewrite to overwrite."
        )

    ensure_directory_exists(searches_path)

    for csvs, stem_suffix, output_path, label in jobs:
        merged_df, run_columns = merge_search_csvs(csvs, stem_suffix)

        if settings.dry_run:
            cprint(f"[bold yellow]Dry run:[/bold yellow] would write '{output_path}'")
            cprint(
                f"[bold yellow]Dry run:[/bold yellow] {label}: {len(run_columns)} "
                f"search(es), {len(merged_df)} unique publication(s)"
            )
            continue

        merged_df.to_csv(output_path, index=False, encoding="utf-8", sep=";")
        append_merge_change(
            searches_path,
            command="search merge",
            pid=pid,
            output_path=output_path,
            csv_paths=csvs,
            merged_df=merged_df,
            run_columns=run_columns,
        )
        cprint(
            f"[bold green]Merged[/bold green] {len(run_columns)} {label} search(es) into "
            f"{len(merged_df)} unique publication(s)."
        )
        cprint(f"File with merged {label} ([magenta]CSV[/magenta]):\n  {output_path}")


@app.command()
def stats(
    file: str = typer.Option(
        None,
        "--file",
        help="Name of the YAML search file in searches/ (e.g. '20260401-abc123.yaml').",
    ),
    pid: str = typer.Option(
        None,
        "--pid",
        help="Project ID to look up results for. If not provided, uses PROJECT_ID from .env.",
    ),
) -> None:
    """Display statistics for a completed search result"""

    pid = get_proper_pid(pid)
    experiment_path = get_project_directory_path(pid)
    searches_path = os.path.join(experiment_path, SEARCHES_DIR)

    if file is None:
        merged_results_path = os.path.join(searches_path, f"{pid}{MERGED_RESULTS_SUFFIX}")
        merged_filtered_path = os.path.join(searches_path, f"{pid}{MERGED_FILTERED_SUFFIX}")
        merged_paths = [
            (merged_results_path, "Merged results"),
            (merged_filtered_path, "Merged filtered"),
        ]
        if not any(os.path.exists(p) for p, _ in merged_paths):
            raise UnexpectedCLIParamsException("--file is required (or run `search merge` first).")
        cprint(f"[bold]Project:[/bold] [cyan]{pid}[/cyan]")
        for merged_path, label in merged_paths:
            if not os.path.exists(merged_path):
                continue
            cprint()
            merged_df = pd.read_csv(merged_path, sep=";")
            cprint(f"[bold]{label}:[/bold] [yellow]{Path(merged_path).name}[/yellow] " f"({len(merged_df)} papers)")
            console.print(_build_stats_grid(merged_df))
        return

    search_id, query, year, only_open_access = read_search_params(file, experiment_path)
    print_search_header(pid, search_id, query, year, only_open_access)

    csv_path = os.path.join(searches_path, f"{search_id}__results.csv")

    if not os.path.exists(csv_path):
        print_info_not_search_file(file, csv_path)
        return

    cprint()
    df = pd.read_csv(csv_path, sep=";")
    tbl_original = _build_stats_grid(df)
    cprint(f"[bold]Results:[/bold] [yellow]{Path(csv_path).name}[/yellow] ({len(df)} papers)")
    console.print(tbl_original)

    filtered_path = os.path.join(searches_path, f"{search_id}__filtered.csv")
    tbl_filtered, filtered_df = None, []
    if os.path.exists(filtered_path):
        filtered_df = pd.read_csv(filtered_path, sep=";")
        tbl_filtered = _build_stats_grid(filtered_df)

    if tbl_filtered is not None:
        cprint()
        cprint(f"[bold]Filtered:[/bold] [green]{Path(filtered_path).name}[/green] ({len(filtered_df)} papers)")
        console.print(tbl_filtered)


def _filter_search(search_id, experiment_path, filters, command="search filter", action="filter"):
    """Apply the given exclusion ``filters`` (``SearchFilter``) to one search, rewriting its ``__filtered.csv``.

    Reads the existing ``__filtered.csv`` if present (so filters chain), otherwise the
    ``__results.csv``. Each applied filter is recorded in ``searches/logs/search-changes.jsonl``.
    """
    searches_path = os.path.join(experiment_path, SEARCHES_DIR)
    results_path = os.path.join(searches_path, f"{search_id}__results.csv")
    filtered_path = os.path.join(searches_path, f"{search_id}__filtered.csv")

    # Re-apply to the already-filtered file if it exists, else fall back to the results file.
    source_path = filtered_path if os.path.exists(filtered_path) else results_path
    if not os.path.exists(source_path):
        print_info_not_search_file(search_id, results_path)
        return

    df = pd.read_csv(source_path, sep=";")

    cprint(f"Source: [bold]{Path(source_path).name}[/bold]")

    current = df
    for search_filter in filters:
        before = current
        current = current[search_filter.keep_mask(current)]
        cprint(
            f"Excluded [bold cyan]{search_filter.description}[/bold cyan]: "
            f"[bold white]{len(before)}[/bold white] → [bold green]{len(current)}[/bold green]"
        )
        note = search_filter.note(before) if search_filter.note else None
        if note:
            cprint(f"  [yellow]{note}[/yellow]")
        if not settings.dry_run:
            dois, without_doi = removed_dois(before, current)
            append_change(
                searches_path,
                command=command,
                action=action,
                search_id=search_id,
                file=Path(filtered_path).name,
                rows_in=len(before),
                rows_out=len(current),
                description=search_filter.description,
                criteria=search_filter.criteria,
                dois=dois,
                without_doi=without_doi,
            )

    if not settings.dry_run:
        current.to_csv(filtered_path, index=False, encoding="utf-8", sep=";")
        logger.debug("Wrote filtered results to '%s'", filtered_path)
        cprint(f"Saved filtered results to: [bold]{Path(filtered_path).name}[/bold]\n")
    else:
        cprint(f"[bold yellow]Dry run:[/bold yellow] would write '{filtered_path}'")


@app.command(name="filter")
def filter_results(
    file: str = typer.Option(
        None,
        "--file",
        help="Name of the YAML search file in searches/ (e.g. '20260401-abc123.yaml'). If omitted, the filter is applied to every search in the project.",
    ),
    pid: str = typer.Option(
        None,
        "--pid",
        help="Project ID to look up results for. If not provided, uses PROJECT_ID from .env.",
    ),
    language: str = typer.Option(
        None,
        "--language",
        help="Exclude rows whose language equals this code (e.g. 'de').",
    ),
    source: str = typer.Option(
        None,
        "--source",
        help="Exclude rows whose entry_source equals this value (e.g. 'manually added').",
    ),
    doi: str = typer.Option(
        None,
        "--doi",
        help="Exclude rows whose doi equals this value.",
    ),
    downloaded: bool = typer.Option(
        False,
        "--downloaded",
        help="Exclude rows that are not downloaded (keep only downloaded papers).",
    ),
    min_citations: int = typer.Option(
        None,
        "--min-citations",
        min=1,
        help="Keep only papers cited at least this many times (1 = cited at all; 'more than 5' = 6). "
        "Rows without a citation count are removed: PubMed, arXiv and Zenodo do not report one.",
    ),
    min_references: int = typer.Option(
        None,
        "--min-references",
        min=1,
        help="Keep only papers with at least this many references (drops editorials and short items). "
        "Rows without a reference count are removed.",
    ),
    year_from: int = typer.Option(
        None,
        "--year-from",
        help="Keep only papers published in or after this year. Rows without a year are removed.",
    ),
    year_to: int = typer.Option(
        None,
        "--year-to",
        help="Keep only papers published in or before this year. Rows without a year are removed.",
    ),
    open_access: bool = typer.Option(
        False,
        "--open-access",
        help="Keep only open-access papers. Rows without an open-access flag are removed.",
    ),
    has_abstract: bool = typer.Option(
        False,
        "--has-abstract",
        help="Exclude rows without an abstract.",
    ),
    has_doi: bool = typer.Option(
        False,
        "--has-doi",
        help="Exclude rows without a DOI.",
    ),
    keyword: list[str] = typer.Option(
        None,
        "--keyword",
        help="Keep only papers whose title or abstract matches this regular expression (case-insensitive). "
        "Given more than once, every pattern must match; use 'a|b' for either.",
    ),
    exclude_keyword: list[str] = typer.Option(
        None,
        "--exclude-keyword",
        help="Exclude papers whose title or abstract matches this regular expression (case-insensitive). "
        "Can be given more than once.",
    ),
    only_source: list[str] = typer.Option(
        None,
        "--only-source",
        help="Keep only rows whose entry_source is one of these values (case-insensitive, e.g. 'PubMed'). "
        "Can be given more than once.",
    ),
    extracted: bool = typer.Option(
        False,
        "--extracted",
        help="Keep only papers with extracted text (a TXT or Markdown file).",
    ),
) -> None:
    """Exclude papers from searches by one or more criteria, rewriting ``__filtered.csv``.

    Reads the existing ``__filtered.csv`` if present (so filters chain), otherwise the
    ``__results.csv``. With ``--file`` a single search is filtered; without it, every search in the
    project is filtered. Each applied filter is recorded in ``searches/logs/search-changes.jsonl``.
    """

    filters = build_filters(
        language=language,
        source=source,
        doi=doi,
        downloaded=downloaded,
        min_citations=min_citations,
        min_references=min_references,
        year_from=year_from,
        year_to=year_to,
        open_access=open_access,
        has_abstract=has_abstract,
        has_doi=has_doi,
        keywords=keyword,
        exclude_keywords=exclude_keyword,
        only_sources=only_source,
        extracted=extracted,
    )
    if not filters:
        raise UnexpectedCLIParamsException(f"Provide at least one filter criterion: {', '.join(FILTER_OPTIONS)}.")

    pid = get_proper_pid(pid)
    experiment_path = get_project_directory_path(pid)
    searches_path = os.path.join(experiment_path, SEARCHES_DIR)

    if file is not None:
        search_ids = [read_search_params(file, experiment_path)[0]]
    else:
        search_ids = [p.stem for p in sorted(Path(searches_path).glob("*.yaml"))]
        if not search_ids:
            cprint("No searches found.")
            return

    for search_id in search_ids:
        _, query, year, only_open_access = read_search_params(f"{search_id}.yaml", experiment_path)
        print_search_header(pid, search_id, query, year, only_open_access)
        _filter_search(search_id, experiment_path, filters)


@app.command(name="log")
def show_log(
    file: str = typer.Option(
        None,
        "--file",
        help="YAML search config filename or bare search ID. If omitted, the changes of every search are shown.",
    ),
    pid: str = typer.Option(
        None,
        "--pid",
        help="Project ID. If not provided, uses PROJECT_ID from .env.",
    ),
    action: list[str] = typer.Option(
        None,
        "--action",
        help=f"Show only these actions ({', '.join(ACTIONS)}). Can be given more than once.",
    ),
    as_json: bool = typer.Option(
        False,
        "--json",
        help="Print the entries as JSON lines instead of a table.",
    ),
) -> None:
    """Show the changes made to the search CSVs, from ``searches/logs/search-changes.jsonl``.

    Read only: an old ``filters-applied.log`` is shown but not converted.
    """

    actions = list(action or [])
    unknown = [name for name in actions if name not in ACTIONS]
    if unknown:
        raise UnexpectedCLIParamsException(f"Unknown --action {unknown}. Use one of: {', '.join(ACTIONS)}.")

    pid = get_proper_pid(pid)
    experiment_path = get_project_directory_path(pid)
    searches_path = os.path.join(experiment_path, SEARCHES_DIR)

    entries = read_changes(searches_path)
    if file is not None:
        search_id = _search_id_from_file(file)
        entries = [entry for entry in entries if entry.get("search_id") == search_id]
    if actions:
        entries = [entry for entry in entries if entry.get("action") in actions]

    if not entries:
        cprint("No changes logged.")
        return

    if as_json:
        for entry in entries:
            print(json.dumps(entry, ensure_ascii=False))
        return

    console.print(_build_changes_table(entries))


def _build_changes_table(entries):
    table = Table(title="Search changes", border_style="bright_blue")
    table.add_column("Time", style="dim", no_wrap=True)
    table.add_column("Command")
    table.add_column("Action", style="bold cyan")
    table.add_column("File", style="yellow")
    table.add_column("Description")
    table.add_column("Rows", justify="right")
    table.add_column("Removed DOIs", justify="right")
    for entry in entries:
        if "raw" in entry:
            table.add_row("", "legacy", "", "", escape(entry["raw"]), "", "")
            continue
        command = entry.get("command") or ""
        if entry.get("legacy"):
            command = f"{command} (legacy)".strip()
        dois = entry.get("removed_dois")
        removed = "?" if dois is None else str(len(dois))
        rows = f"{entry.get('rows_in')} → {entry.get('rows_out')}"
        table.add_row(
            str(entry.get("timestamp") or "").replace("T", " ")[:16],
            command,
            entry.get("action") or "",
            entry.get("file") or "",
            escape(entry.get("description") or ""),
            rows,
            removed,
        )
    return table


def _search_id_from_file(name):
    """Return the bare search id for a search filename (strips extension + role suffix)."""
    stem = os.path.splitext(os.path.basename(name))[0]
    for suffix in ("__results", "__filtered"):
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


def _log_sync(searches_path, command, search_id, csv_path, rows_in, rows_out, updated, added):
    """Log a ``sync`` entry for one CSV, unless the sync changed nothing in it."""
    if not updated and not added:
        return
    append_change(
        searches_path,
        command=command,
        action="sync",
        search_id=search_id,
        file=Path(csv_path).name,
        rows_in=rows_in,
        rows_out=rows_out,
        details={"updated": updated, "added": added},
    )


def _sync_search(search_id, experiment_path, add_new_rows=True, command="search sync"):
    """Reconcile a search's ``__results.csv`` (and ``__filtered.csv``) against the papers/ folder.

    When ``add_new_rows`` is ``False`` only files listed in existing rows are checked; PDFs present
    in ``papers/`` but not already listed are not appended as new rows.
    """
    searches_path = os.path.join(experiment_path, SEARCHES_DIR)
    papers_path = os.path.join(experiment_path, PAPERS_DIR)
    results_csv = os.path.join(searches_path, f"{search_id}__results.csv")
    filtered_csv = os.path.join(searches_path, f"{search_id}__filtered.csv")

    if not os.path.exists(results_csv):
        return

    df = pd.read_csv(results_csv, sep=";")
    updated_df, updated_count, added_count = synf_df_runs_of_search_and_papers(
        df, papers_path, add_new_rows=add_new_rows
    )

    if not settings.dry_run:
        updated_df.to_csv(results_csv, index=False, encoding="utf-8", sep=";")
        logger.debug("Synced results CSV: '%s'", results_csv)
        _log_sync(searches_path, command, search_id, results_csv, len(df), len(updated_df), updated_count, added_count)
    else:
        cprint(f"[bold yellow]Dry run:[/bold yellow] would write '{results_csv}'")

    if os.path.exists(filtered_csv):
        filtered_df = pd.read_csv(filtered_csv, sep=";")
        updated_filtered_df, f_updated, f_added = synf_df_runs_of_search_and_papers(
            filtered_df, papers_path, add_new_rows=add_new_rows
        )
        if not settings.dry_run:
            updated_filtered_df.to_csv(filtered_csv, index=False, encoding="utf-8", sep=";")
            logger.debug("Synced filtered CSV: '%s'", filtered_csv)
            _log_sync(
                searches_path,
                command,
                search_id,
                filtered_csv,
                len(filtered_df),
                len(updated_filtered_df),
                f_updated,
                f_added,
            )
        else:
            cprint(f"[bold yellow]Dry run:[/bold yellow] would write '{filtered_csv}'")

    cprint(f"Rows updated: [bold cyan]{updated_count}[/bold cyan]")
    cprint(f"New rows added: [bold green]{added_count}[/bold green]")
    cprint("[bold]Sync complete.[/bold]")


@app.command()
def sync(
    file: str = typer.Option(
        None,
        "--file",
        help="Name of the YAML search file in searches/ (e.g. '20260401-abc123.yaml'). If omitted, every search in the project is synced.",
    ),
    pid: str = typer.Option(
        None,
        "--pid",
        help="Project ID. If not provided, uses PROJECT_ID from .env.",
    ),
    add_local_extra_pdfs: bool = typer.Option(
        False,
        "--add-local-extra-pdfs",
        help="Also append new rows for PDFs found in papers/ that are not already listed. "
        "By default only files listed in existing rows are checked. Only applies with --file; "
        "when syncing all searches it is not applied.",
    ),
) -> None:
    """Sync CSV result files against the papers/ folder of the project.

    With ``--file`` a single search is synced; without it, every search in the project is
    synced (in that case ``--add-local-extra-pdfs`` is not applied, so no new rows are added).
    """

    pid = get_proper_pid(pid)
    experiment_path = get_project_directory_path(pid)
    searches_path = os.path.join(experiment_path, SEARCHES_DIR)

    if file is not None:
        search_ids = [read_search_params(file, experiment_path)[0]]
        add_new_rows = add_local_extra_pdfs
    else:
        search_ids = [p.stem for p in sorted(Path(searches_path).glob("*.yaml"))]
        if not search_ids:
            cprint("No searches found.")
            return
        add_new_rows = False  # bulk sync never appends local extra PDFs

    for search_id in search_ids:
        _, query, year, only_open_access = read_search_params(f"{search_id}.yaml", experiment_path)
        print_search_header(pid, search_id, query, year, only_open_access)
        _sync_search(search_id, experiment_path, add_new_rows=add_new_rows)


@app.command()
def export(
    file: str = typer.Option(
        None,
        "--file",
        help="YAML search config filename or bare search ID. If omitted (and --csv-file is not "
        "used), every search in the project is exported.",
    ),
    csv_file: str = typer.Option(
        None,
        "--csv-file",
        help="Search results CSV filename inside searches/ (e.g. '20260401-bfdd863d__filtered.csv' "
        "or a merged CSV). Exports exactly that file.",
    ),
    pid: str = typer.Option(
        None,
        "--pid",
        help="Project ID to look up results for. If not provided, uses PROJECT_ID from .env.",
    ),
    rewrite: bool = typer.Option(
        False,
        "--rewrite",
        help="Overwrite existing HTML files if they already exist.",
    ),
) -> None:
    """Export search result CSVs as sortable, filterable HTML pages

    Each CSV is rendered next to itself with the same name and an ``.html`` extension. With
    ``--file`` a single search is exported (both ``__results.csv`` and ``__filtered.csv``
    when present); ``--csv-file`` exports one CSV directly, which is how merged files are
    exported. Without either, every search in the project is exported, plus the merged CSVs
    if they exist.
    """

    if file is not None and csv_file is not None:
        raise UnexpectedCLIParamsException("Only one can be set: file or csv-file")

    pid = get_proper_pid(pid)
    experiment_path = get_project_directory_path(pid)
    searches_path = os.path.join(experiment_path, SEARCHES_DIR)

    csv_paths = _collect_export_csvs(file, csv_file, pid, experiment_path, searches_path)

    if not csv_paths:
        if file is not None:
            print_info_not_search_file(file, os.path.join(searches_path, f"{file}__results.csv"))
        else:
            cprint("No searches found.")
        return

    papers_path = os.path.join(experiment_path, PAPERS_DIR)
    for csv_path in csv_paths:
        _export_csv(csv_path, pid, rewrite, papers_path)


@app.command(name="delete", hidden=True)
@app.command()
def remove(
    pid: str = typer.Option(
        None,
        "--pid",
        help="Project ID. If not provided, uses PROJECT_ID from .env.",
    ),
    doi: list[str] = typer.Option(None, "--doi", help="DOI of a paper to remove. Can be given more than once."),
    name: list[str] = typer.Option(
        None,
        "--name",
        help="Full file name of a paper in papers/ (e.g. '2024_Smith_Title_10.1_x.pdf'). Can be given more than once.",
    ),
    yes: bool = typer.Option(False, "--yes", "-y", help="Remove without asking for confirmation."),
) -> None:
    """Remove papers from the filtered search results and from papers/.

    Removes the paper's row from every <id>__filtered.csv (created from <id>__results.csv when missing) and from
    the merged filtered CSV. The <id>__results.csv files are never changed.

    Deletes the PDF and the TXT / Markdown extracted from it. Removed rows are logged in
    searches/logs/search-changes.jsonl, like `search filter`.
    Same as `papers remove`.
    """

    from llmexer.commands.papers import remove_papers

    remove_papers(pid, doi, name, yes, command="search remove")
