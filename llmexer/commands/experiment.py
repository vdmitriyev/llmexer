"""Experiment group commands of the CLI interface."""

import hashlib
import json
import math
import os
import random
import shutil
from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import typer
from jinja2 import BaseLoader, DebugUndefined, Environment
from rich.markup import escape
from rich.table import Table
from rich.text import Text

import llmexer.constants as _constants
from llmexer.base.dao import (
    COST_TABLE,
    DATAFIX_TABLE,
    ExperimentDAO,
    _clean_value,
    latest_db,
    list_db_files,
    next_db_filename,
    params_code_for,
    table_name_for,
    try_params_table_name_for,
    try_table_name_for,
)
from llmexer.base.datafix import fixed_value, needs_fix, rename_json_field
from llmexer.base.experiment import (
    _PARAM_COLUMNS,
    COMMON_PARAM_COLUMNS,
    CSV_JOIN_KEY_COLUMNS,
    DIR_PROMPTS,
    FILE_DATA,
    FILE_LLM_PARAMS,
    FILE_LLMS_FOR_EXPERIMENT,
    FILE_MAPPING,
    FILE_PROMPT_EXAMPLE,
    PARAMS_KEY_COLUMNS,
    PROVIDER_PARAM_COLUMNS,
    _get_generated_experiment_files,
    _is_experiment_initialized,
    read_prompt_example,
)
from llmexer.base.experiment_archive import compact_db_to_7z
from llmexer.base.experiment_export import (
    build_row_filter,
    build_try_command,
    export_db_to_html,
)
from llmexer.base.experiment_layout import (
    EXPERIMENTS_YAML,
    ExperimentPaths,
    Layout,
    Manifest,
    default_files,
    default_name,
    experiment_root,
    experiments_dir_name,
    legacy_folder_hint,
    list_sub_experiments,
    load_manifest,
    resolve_experiment,
    save_manifest,
    validate_name,
)
from llmexer.base.project import SortBy, format_created, project_row, scan_projects
from llmexer.common import (
    ensure_directory_exists,
    format_number_console_ui,
    get_project_directory_path,
    get_proper_pid,
    next_backup_name,
    safe_filename_part,
)
from llmexer.configs import console, cprint, settings
from llmexer.constants import PAPERS_DIR, SEARCHES_DIR
from llmexer.exceptions import (
    ExperimentLayoutException,
    LLMExerException,
    UnexpectedCLIParamsException,
)

app = typer.Typer(help="Manage LLM experiments.")


@app.callback(invoke_without_command=True)
def main(ctx: typer.Context) -> None:
    """Manage LLM experiments."""

    if ctx.invoked_subcommand is not None:
        return

    if not settings.project_id:
        cprint("No default project has been set.")
        return

    cprint(f"Current project: [bold yellow]{settings.project_id}[/bold yellow]")

    project_path = os.path.join(_constants.PROJECTS_PATH, settings.project_id)
    if not os.path.exists(project_path):
        cprint(f"[bold red]Project not found in {_constants.PROJECTS_PATH}[/bold red]")
        return

    sub_experiments = list_sub_experiments(project_path)
    hint = legacy_folder_hint(project_path)
    if hint:
        cprint(f"[bold yellow]Warning:[/bold yellow] {escape(hint)}")
        return
    if not sub_experiments:
        cprint(
            "No experiment set up yet. Run:\n"
            f"[bold yellow]llmexer experiment init --pid {settings.project_id}[/bold yellow]"
        )
        return

    if sub_experiments[0].name is None:
        _print_current_db(sub_experiments[0])
        return

    default = default_name(project_path)
    cprint("Experiments ([bold]*[/bold] = default, used when --exp is not given):")
    for paths in sub_experiments:
        marker = "*" if paths.name == default else " "
        db_path = latest_db(paths.work_dir)
        db_display = os.path.basename(db_path) if db_path else "[dim]no database yet[/dim]"
        cprint(f"  {marker} [bold yellow]{paths.name}[/bold yellow]: {db_display}")


def _print_current_db(paths: ExperimentPaths) -> None:
    """The newest database of a single-layout project, or how to create one."""

    db_path = latest_db(paths.work_dir)
    if db_path is None:
        cprint(
            "No experiment database yet. Run\n"
            f"[bold yellow]llmexer experiment generate --pid {paths.pid}[/bold yellow]"
        )
        return

    cprint(f"Current experiment database: [bold yellow]{os.path.basename(db_path)}[/bold yellow]")


EXP_OPTION_HELP = (
    "Sub-experiment to use in a project with several (see experiments.yaml). "
    "Defaults to the one marked as default there."
)


def _exp_option():
    return typer.Option(None, "--exp", help=EXP_OPTION_HELP)


def _experiment_paths(pid: str, exp: str | None) -> ExperimentPaths:
    """Resolve the (sub-)experiment and name it when the project has several."""

    paths = resolve_experiment(pid, exp)
    if paths.name is not None:
        cprint(f"Experiment: [bold yellow]{paths.label()}[/bold yellow]")
    return paths


def _key_part(value: Any) -> str:
    """Normalise one join-key cell: a missing value becomes ``""``, else stripped.

    ``pd.read_csv`` yields ``NaN`` for an empty cell and ``str(nan)`` is the
    string ``"nan"``, which would join against a profile literally named ``nan``
    and print ``nan`` in every warning. Collapse it to ``""`` instead.

    Args:
        value (Any): a raw CSV cell.

    Returns:
        str: the stripped value, or ``""`` when the cell is empty.
    """

    return "" if pd.isna(value) else str(value).strip()


def _join_key(provider: Any, model_name: Any, profile_name: Any) -> tuple[str, str, str]:
    """Identity key shared by ``llms-for-experiment.csv`` and ``llm-params.csv``.

    The join is on all THREE columns, so a model row matches exactly one profile
    row; running one model under two profiles means listing it twice in
    ``llms-for-experiment.csv``. Surrounding whitespace is stripped so a stray
    space in a CSV cell does not silently drop a model, but the comparison stays
    case-sensitive: model names are sent verbatim to the provider, where casing
    can be significant. An empty ``profile_name`` normalises to ``""`` and so
    matches nothing.

    Args:
        provider (Any): the ``provider`` cell.
        model_name (Any): the ``model_name`` cell.
        profile_name (Any): the ``profile_name`` cell.

    Returns:
        tuple[str, str, str]: ``(provider, model_name, profile_name)``, stripped.
    """

    return (_key_part(provider), _key_part(model_name), _key_part(profile_name))


def _row_join_key(row: Any) -> tuple[str, str, str]:
    """Build the join key from a CSV row of either file."""

    return _join_key(row["provider"], row["model_name"], row["profile_name"])


def _require_join_columns(df: pd.DataFrame, filename: str, pid: str, expected_header: str) -> None:
    """Fail fast when a CSV predates the three-column join key.

    Without this a ``llms-for-experiment.csv`` written before ``profile_name``
    existed would die with a bare ``KeyError`` deep inside the join.
    """

    missing = [column for column in CSV_JOIN_KEY_COLUMNS if column not in df.columns]
    if missing:
        raise LLMExerException(
            f"'{filename}' of project '{pid}' is missing required column(s): "
            f"{', '.join(missing)}. Expected header: '{expected_header}'. Models and profiles "
            f"are matched on {', '.join(CSV_JOIN_KEY_COLUMNS)}; list a model once per profile "
            "it should run under."
        )


def _check_unique_join_keys(df: pd.DataFrame, filename: str, pid: str) -> None:
    """Abort when the same (model_name, provider, profile_name) appears twice.

    The check runs on the NORMALISED key, not on the raw cells: ``duplicated()``
    would let ``' ollama '`` and ``'ollama'`` through, yet the join collapses
    them and the two rows would then fight over one parameter set.
    """

    counts = Counter(_row_join_key(row) for _, row in df.iterrows())
    duplicates = [key for key, count in counts.items() if count > 1]
    if not duplicates:
        return

    for provider, model_name, profile_name in duplicates:
        cprint(
            f"[bold red]Error:[/bold red] duplicated row in {filename}: "
            f"model_name='{model_name}', provider='{provider}', "
            f"profile_name='{profile_name}' (x{counts[(provider, model_name, profile_name)]})."
        )
    raise LLMExerException(
        f"'{filename}' of project '{pid}' has {len(duplicates)} duplicated row(s): the "
        "combination of 'model_name', 'provider' and 'profile_name' must be unique. "
        "Nothing was generated."
    )


def _find_db_files(experiment_subdir_path: str) -> list[str]:
    """List experiment SQLite databases (``experiment*.db``) in the subdir."""

    return list_db_files(experiment_subdir_path)


def _format_hms(seconds: float) -> str:
    """Format a duration in seconds as ``HH:MM:SS`` (hours not capped at 24)."""

    total = int(seconds or 0)
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def _resolve_experiment_db(
    pid: str, file: str, required: bool = True, exp: str | None = None
) -> tuple[str | None, ExperimentPaths]:
    """Resolve and validate a generated experiment database path for a project.

    Returns ``(db_path, paths)``. Databases live in ``paths.work_dir``: the
    ``experiments/`` folder, or the sub-experiment's folder. When ``file`` is omitted the
    newest ``experiment*.db`` (highest counter) is used. Raises
    ``LLMExerException`` if the project is not initialised or no database exists.

    ``required=False`` relaxes exactly one of those: a project with no database
    at all gives ``(None, paths)`` instead of raising. Only
    `experiment try` passes it - a try still runs without a database, it is
    simply not kept. A ``--file`` that does not exist still raises either way:
    naming a database and misspelling it is a typo, not a project without one.
    """

    paths = _experiment_paths(pid, exp)

    if file is None:
        db_path = latest_db(paths.work_dir)
        if db_path is None:
            if not required:
                return None, paths
            raise LLMExerException(
                f"No experiment database found for '{paths.label()}'. "
                f"Run `experiment generate --pid {pid}{paths.exp_flag()}` first."
            )
        return db_path, paths

    db_path = file if os.path.isabs(file) else os.path.join(paths.work_dir, file)

    if not os.path.exists(db_path):
        raise LLMExerException(f"Experiment database not found: '{db_path}'.")

    return db_path, paths


def _filter_pairs(provider: str, model_name: str, profile_name: str) -> list[tuple[str, str]]:
    """Return ``(label, value)`` for every filter given, in a fixed order.

    Model and profile are stripped: stored values are stripped by `generate`, so a
    stray space around a shell argument must not turn into a silent no-match. The
    provider is left as typed — the DAO matches it case-insensitively.
    """

    values = (
        ("provider", provider),
        ("model", model_name.strip() if model_name is not None else None),
        ("profile", profile_name.strip() if profile_name is not None else None),
    )
    return [(label, value) for label, value in values if value is not None]


def _describe_filters(pairs: list[tuple[str, str]]) -> list[str]:
    """Render filter pairs as ``["provider 'ollama'", ...]`` for the console."""

    return [f"{label} '{value}'" for label, value in pairs]


def _filter_values(pairs: list[tuple[str, str]]) -> dict:
    """Filter pairs as the keyword arguments ``ExperimentDAO.fetch_rows()`` takes."""

    by_label = dict(pairs)
    return {
        "provider": by_label.get("provider"),
        "model_name": by_label.get("model"),
        "profile_name": by_label.get("profile"),
    }


def _pattern_pairs(code: str, response: str) -> list[tuple[str, str]]:
    """Return ``(label, value)`` for the two export-only pattern filters.

    Kept apart from `_filter_pairs` because `run` takes neither: the export
    concatenates the two lists, so its call site shows which filters are its own.
    ``code`` is stripped like the other values; ``response`` is not, because
    leading or trailing whitespace is meaningful in a regular expression. An empty
    pattern is rejected rather than guessed at -- it means "nothing" for the glob
    and "everything" for the regex, and in practice it is an unset shell variable.
    """

    if code is not None:
        code = code.strip()
        if not code:
            raise UnexpectedCLIParamsException("--filter-code needs a pattern, e.g. --filter-code 'S12_*'.")
    if response is not None and not response:
        raise UnexpectedCLIParamsException("--filter-response needs a pattern, e.g. --filter-response 'relevant'.")

    values = (("code", code), ("response", response))
    return [(label, value) for label, value in values if value is not None]


def _pattern_values(pairs: list[tuple[str, str]]) -> dict:
    """Filter pairs as the keyword arguments ``build_row_filter()`` takes."""

    by_label = dict(pairs)
    return {
        "code_pattern": by_label.get("code"),
        "response_pattern": by_label.get("response"),
    }


def _export_html_path(db_path: str, pairs: list[tuple[str, str]]) -> str:
    """Return ``<db stem>[__<label>-<value>...].html`` next to the database.

    Each filter the export was narrowed by is appended to the name, so two
    filtered exports of one database never overwrite each other. A pattern loses
    its wildcards on the way (`safe_filename_part`), so ``S12_*`` and ``S12`` do
    share one name -- the `--rewrite` guard catches that rather than silently
    replacing the earlier page.
    """

    suffix = "".join(f"__{label}-{safe_filename_part(value)}" for label, value in pairs)
    return f"{os.path.splitext(db_path)[0]}{suffix}.html"


def _write_csv_with_backup(folder: str, filename: str, df: pd.DataFrame) -> tuple[str, str]:
    """Write ``df`` to ``folder/filename``, backing up any existing file first.

    The backup is named ``<stem>_backup_<YYYYMMDD>_<NN>.csv`` so repeated runs on
    the same day never overwrite each other.

    Returns ``(path, backup_name)`` where ``backup_name`` is ``""`` when no prior
    file existed.
    """

    path = os.path.join(folder, filename)
    backup_name = ""
    if os.path.exists(path):
        backup_name = next_backup_name(folder, os.path.splitext(filename)[0])
        shutil.copy2(path, os.path.join(folder, backup_name))
    df.to_csv(path, index=False, sep=";", encoding="utf-8")
    return path, backup_name


def _write_csv_at(path: str, df: pd.DataFrame) -> tuple[str, str]:
    """``_write_csv_with_backup`` for a full file path."""

    return _write_csv_with_backup(os.path.dirname(path), os.path.basename(path), df)


def _write_data_csv(paths: ExperimentPaths, df: pd.DataFrame) -> tuple[str, str]:
    """Write ``df`` to the experiment's ``data.csv``, backing up any existing file first.

    Returns ``(data_path, backup_name)`` where ``backup_name`` is ``""`` when no
    prior ``data.csv`` existed.
    """

    return _write_csv_at(paths.data, df)


def _format_year(value: Any) -> str:
    """Render a search result's publication year as a plain string.

    Pandas reads a year column with blanks as floats, so ``2023`` arrives as
    ``2023.0``. A missing year becomes an empty string.
    """

    if pd.isna(value):
        return ""
    text = str(value).strip()
    try:
        return str(int(float(text)))
    except ValueError:
        return text


def _resolve_prompt_ids(prompts_subdir: str, prompt: list[str] | None) -> list[str]:
    """Resolve ``--prompt`` values into existing prompt IDs from ``prompts/``.

    Each value may itself be a comma-separated list, and the ``.txt`` extension is
    optional: both ``prompt01`` and ``prompt01.txt`` resolve to the ID
    ``prompt01`` — the extension-less form ``experiment generate`` expects in
    ``mapping.csv``. Duplicates are dropped, keeping the order given.

    When no value is passed, every ``*.txt`` in ``prompts/`` is used, sorted by
    filename.

    Raises:
        LLMExerException: if a name escapes ``prompts/``, if any named prompt file
            is missing (all missing names are reported at once), or if no prompt
            templates exist at all.
    """

    names: list[str] = []
    for value in prompt or []:
        names.extend(part.strip() for part in str(value).split(","))
    names = [name for name in names if name]

    prompt_ids: list[str] = []

    if not names:
        prompt_ids = sorted(
            os.path.splitext(fname)[0] for fname in os.listdir(prompts_subdir) if fname.lower().endswith(".txt")
        )
        if not prompt_ids:
            raise LLMExerException(
                f"No prompt templates found in '{prompts_subdir}'. Add at least one '<name>.txt' file first."
            )
        return prompt_ids

    for name in names:
        if os.path.sep in name or (os.path.altsep and os.path.altsep in name) or ".." in name:
            raise LLMExerException(f"Invalid prompt name '{name}': it must be a file name inside 'prompts/'.")
        prompt_id = name[: -len(".txt")] if name.lower().endswith(".txt") else name
        if prompt_id not in prompt_ids:
            prompt_ids.append(prompt_id)

    missing = [
        f"{prompt_id}.txt"
        for prompt_id in prompt_ids
        if not os.path.exists(os.path.join(prompts_subdir, f"{prompt_id}.txt"))
    ]
    if missing:
        raise LLMExerException(f"Prompt file(s) not found in '{prompts_subdir}': {', '.join(missing)}.")

    return prompt_ids


_TEMPLATE_LLMS_CSV = (
    "provider;model_name;profile_name;notes\n"
    "ollama;phi4:14b;ollama-phi4-creative;local model\n"
    "litellm;gemma4:31b;litellm-gemma4-default;local model\n"
    "openrouter;google/gemini-3.8-flash;openrouter-gemini-default;via the OpenRouter gateway\n"
)

_TEMPLATE_DATA_CSV = (
    "ID;Title;Abstract\n"
    "D01;Sample Paper Title One;This is the abstract of the first sample paper.\n"
    "D02;Sample Paper Title Two;This is the abstract of the second sample paper.\n"
)

_TEMPLATE_MAPPING_CSV = "data_id;prompt_id\nD01;prompt01\nD02;prompt01\n"

_TEMPLATE_LLM_PARAMS_CSV = (
    "provider;model_name;profile_name;temperature;top_p;max_tokens;"
    "ollama_context_window;ollama_repeat_penalty;vllm_min_p;vllm_best_of;openai_seed;gemini_thinking_level;"
    "litellm_min_p;litellm_best_of;openrouter_provider_order;openrouter_reasoning_effort\n"
    "ollama;gemma4:31b;ollama-gemma4-default;0.7;1.0;512;4096;1.1;;;;;;;;\n"
    "ollama;phi4:14b;ollama-phi4-creative;1.2;0.95;512;4096;1.0;;;;;;;;\n"
    "openai;gpt-4o;openai-default;0.7;1.0;512;;;;;42;;;;;\n"
    "vllm;meta-llama/Llama-3-8b;vllm-default;0.7;0.9;512;;;0.05;1;;;;;;\n"
    "gemini;gemini-2.0-flash;gemini-default;0.7;1.0;512;;;;;;standard;;;;\n"
    "litellm;deepseek-ai/DeepSeek-V4-Flash-0731;litellm-minimax-m2-default;0.7;0.9;4096;;;;;;;0.05;1;;\n"
    "litellm;gemma4:31b;litellm-gemma4-default;0.7;0.9;512;;;;;;;;1;;\n"
    "openrouter;google/gemini-3.8-flash;openrouter-gemini-default;0.7;1.0;512;;;;;;;;;Google;low\n"
)


@dataclass(frozen=True)
class CustomInputs:
    """Files the user passed to copy into a (sub-)experiment instead of the templates."""

    data: str | None = None
    mapping: str | None = None
    llms: str | None = None


def _validate_custom_inputs(inputs: CustomInputs, pid: str) -> None:
    """Check custom input files before anything is copied, so a bad file creates nothing."""

    checks = [
        (inputs.data, FILE_DATA, ["ID"]),
        (inputs.mapping, FILE_MAPPING, ["data_id", "prompt_id"]),
        (inputs.llms, FILE_LLMS_FOR_EXPERIMENT, CSV_JOIN_KEY_COLUMNS),
    ]
    for source, label, required_columns in checks:
        if source is None:
            continue
        if not os.path.isfile(source):
            raise LLMExerException(f"File for {label} not found: '{source}'.")
        try:
            df = pd.read_csv(source, sep=";", encoding="utf-8")
        except (pd.errors.ParserError, UnicodeDecodeError, pd.errors.EmptyDataError) as e:
            raise LLMExerException(f"Could not read '{source}' as a ';'-separated UTF-8 CSV: {e}") from e
        missing = [column for column in required_columns if column not in df.columns]
        if missing:
            raise LLMExerException(
                f"'{source}' cannot be used as {label}: missing column(s) {', '.join(missing)} "
                "(the file must be ';'-separated)."
            )
        if label == FILE_LLMS_FOR_EXPERIMENT:
            _check_unique_join_keys(df, label, pid)


def _write_text(path: str, content: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


def _write_shared_files(root: str) -> None:
    """``llm-params.csv`` and ``prompts/prompt01.txt``: shared by every sub-experiment."""

    prompts_subdir = os.path.join(root, DIR_PROMPTS)
    ensure_directory_exists(root)
    ensure_directory_exists(prompts_subdir)
    _write_text(os.path.join(prompts_subdir, FILE_PROMPT_EXAMPLE), read_prompt_example())
    _write_text(os.path.join(root, FILE_LLM_PARAMS), _TEMPLATE_LLM_PARAMS_CSV)


def _write_sub_experiment_files(work_dir: str, inputs: CustomInputs) -> None:
    """``data.csv``, ``mapping.csv`` and ``llms-for-experiment.csv``: copied or from the templates."""

    ensure_directory_exists(work_dir)
    for source, filename, template in [
        (inputs.data, FILE_DATA, _TEMPLATE_DATA_CSV),
        (inputs.mapping, FILE_MAPPING, _TEMPLATE_MAPPING_CSV),
        (inputs.llms, FILE_LLMS_FOR_EXPERIMENT, _TEMPLATE_LLMS_CSV),
    ]:
        target = os.path.join(work_dir, filename)
        if source is None:
            _write_text(target, template)
        else:
            shutil.copyfile(source, target)


def _custom_input_options():
    return (
        typer.Option(None, "--data", help=f"CSV to copy in as {FILE_DATA} instead of the template."),
        typer.Option(None, "--mapping", help=f"CSV to copy in as {FILE_MAPPING} instead of the template."),
        typer.Option(None, "--llms", help=f"CSV to copy in as {FILE_LLMS_FOR_EXPERIMENT} instead of the template."),
    )


_DATA_OPTION, _MAPPING_OPTION, _LLMS_OPTION = _custom_input_options()


@app.command()
def init(
    pid: str = typer.Option(
        None,
        "--pid",
        help="Project ID to initialise. If not provided, uses PROJECT_ID from .env.",
    ),
    layout: Layout = typer.Option(
        Layout.single,
        "--layout",
        help="'single': one experiment in experiments/. 'multiple': named sub-experiments in "
        "experiments/<name>/ that share llm-params.csv and prompts/.",
    ),
    exp: list[str] = typer.Option(
        None,
        "--exp",
        help="Sub-experiment name (repeatable). Required for --layout multiple; the first becomes the default.",
    ),
    data: str = _DATA_OPTION,
    mapping: str = _MAPPING_OPTION,
    llms: str = _LLMS_OPTION,
) -> None:
    """Initialise a project with a standard folder structure and template files

    With ``--data`` / ``--mapping`` / ``--llms`` the given files are copied in
    instead of the templates (into every sub-experiment, for several ``--exp``).
    """

    pid = get_proper_pid(pid)
    project_path = get_project_directory_path(pid)
    names = _validate_params__init_layout(layout, exp)
    inputs = CustomInputs(data=data, mapping=mapping, llms=llms)
    _validate_custom_inputs(inputs, pid)

    root = experiment_root(project_path)
    if os.path.exists(root):
        raise LLMExerException(f"Project '{pid}' has already been initialised.")

    if settings.dry_run:
        targets = [root] if layout == Layout.single else [os.path.join(root, name) for name in names]
        cprint(f"[bold yellow]Dry run:[/bold yellow] would initialise {', '.join(targets)}")
        return

    _write_shared_files(root)
    if layout == Layout.single:
        _write_sub_experiment_files(root, inputs)
        cprint(f"Initialize project with standard configurations: [bold yellow]{pid}[/bold yellow]")
        return

    manifest = Manifest(default=names[0])
    for name in names:
        _write_sub_experiment_files(os.path.join(root, name), inputs)
        manifest.experiments[name] = default_files()
    save_manifest(root, manifest)

    cprint(
        f"Initialize project with standard configurations: [bold yellow]{pid}[/bold yellow] — "
        f"experiments: [bold yellow]{', '.join(names)}[/bold yellow] (default: {names[0]})"
    )


def _validate_params__init_layout(layout: Layout, exp: list[str] | None) -> list[str]:
    """``--exp`` is required (and must be unique, valid names) for multiple, rejected for single."""

    names = []
    for value in exp or []:
        names.extend(part.strip() for part in value.split(",") if part.strip())

    if layout == Layout.single:
        if names:
            raise UnexpectedCLIParamsException("--exp needs --layout multiple.")
        return []

    if not names:
        raise UnexpectedCLIParamsException("--layout multiple needs at least one --exp NAME.")
    duplicates = [name for name, count in Counter(names).items() if count > 1]
    if duplicates:
        raise UnexpectedCLIParamsException(f"Duplicate --exp name(s): {', '.join(duplicates)}.")
    for name in names:
        validate_name(name)
    return names


@app.command(name="copy-papers")
def copy_papers(
    pid: str = typer.Option(
        None,
        "--pid",
        help="Project ID. If not provided, uses PROJECT_ID from .env.",
    ),
    exp: str = _exp_option(),
) -> None:
    """Copy parsed papers (.md/.txt) from the project's papers/ folder into data.csv

    Each parsed paper becomes a row ``ID;filename;content`` with IDs ``P01``,
    ``P02``, … ordered alphabetically by filename. When a paper has both a ``.md``
    and a ``.txt`` the Markdown is preferred. An existing ``data.csv`` is backed
    up first.
    """

    pid = get_proper_pid(pid)
    paths = _experiment_paths(pid, exp)
    papers_path = os.path.join(get_project_directory_path(pid), PAPERS_DIR)

    if not os.path.isdir(papers_path):
        raise LLMExerException(f"No papers folder found for project '{pid}': '{papers_path}'.")

    # Group parsed files by stem, preferring .md over .txt.
    chosen: dict[str, str] = {}
    for fname in os.listdir(papers_path):
        stem, ext = os.path.splitext(fname)
        ext = ext.lower()
        if ext not in (".md", ".txt"):
            continue
        if stem not in chosen or (ext == ".md" and chosen[stem].endswith(".txt")):
            chosen[stem] = fname

    filenames = sorted(chosen.values())
    if not filenames:
        cprint(
            "[bold yellow]Warning:[/bold yellow] no parsed papers (.md/.txt) found in "
            f"'{papers_path}' — nothing to copy. Run `papers extract` first."
        )
        return

    rows = []
    for index, fname in enumerate(filenames, start=1):
        content = Path(papers_path, fname).read_text(encoding="utf-8")
        rows.append({"ID": f"P{index:02d}", "filename": fname, "content": content})

    df = pd.DataFrame(rows, columns=["ID", "filename", "content"])
    _, backup_name = _write_data_csv(paths, df)

    backup_note = f" (backed up previous {FILE_DATA} → {backup_name})" if backup_name else ""
    cprint(
        f"Copied [bold green]{len(rows)}[/bold green] paper(s) → "
        f"[bold yellow]{FILE_DATA}[/bold yellow]{backup_note}"
    )


@app.command(name="copy-search")
def copy_search(
    pid: str = typer.Option(
        None,
        "--pid",
        help="Project ID. If not provided, uses PROJECT_ID from .env.",
    ),
    exp: str = _exp_option(),
    file: str = typer.Option(
        ...,
        "--file",
        help="Search results CSV to copy from (absolute, or relative to the " "project's searches/ folder).",
    ),
) -> None:
    """Copy a search results file into data.csv

    Writes rows ``ID;Title;Abstract;year;doi;authors`` with IDs ``S01``, ``S02``,
    … preserving the source file's row order. An existing ``data.csv`` is backed
    up first.
    """

    pid = get_proper_pid(pid)
    paths = _experiment_paths(pid, exp)

    search_path = file if os.path.isabs(file) else os.path.join(get_project_directory_path(pid), SEARCHES_DIR, file)
    if not os.path.exists(search_path):
        raise LLMExerException(f"Search file not found: '{search_path}'.")

    search_df = pd.read_csv(search_path, sep=";", encoding="utf-8")
    required = ["title", "abstract", "year", "doi", "authors"]
    missing = [c for c in required if c not in search_df.columns]
    if missing:
        raise LLMExerException(f"Search file '{search_path}' is missing required column(s): " f"{', '.join(missing)}.")

    source = search_df[required].fillna("")
    df = pd.DataFrame(
        {
            "ID": [f"S{i:02d}" for i in range(1, len(source) + 1)],
            "Title": source["title"].values,
            "Abstract": source["abstract"].values,
            "year": [_format_year(value) for value in source["year"]],
            "doi": source["doi"].values,
            "authors": source["authors"].values,
        }
    )
    _, backup_name = _write_data_csv(paths, df)

    backup_note = f" (backed up previous {FILE_DATA} → {backup_name})" if backup_name else ""
    cprint(
        f"Copied [bold green]{len(df)}[/bold green] search result(s) → "
        f"[bold yellow]{FILE_DATA}[/bold yellow]{backup_note}"
    )


@app.command(name="map")
def map_data(
    pid: str = typer.Option(
        None,
        "--pid",
        help="Project ID. If not provided, uses PROJECT_ID from .env.",
    ),
    exp: str = _exp_option(),
    prompt: list[str] = typer.Option(
        None,
        "--prompt",
        help="Prompt file(s) from prompts/ to pair with every data row. Repeatable, and "
        "each value may itself be a comma-separated list. The '.txt' extension is "
        "optional. If omitted, every prompt in prompts/ is used.",
    ),
) -> None:
    """Build mapping.csv by pairing every row of data.csv with the selected prompt(s)

    Every data row is paired with every selected prompt (a cross join), written
    prompt by prompt: all data rows for the first prompt, then the second, and so
    on. An existing ``mapping.csv`` is backed up first.
    """

    pid = get_proper_pid(pid)
    paths = _experiment_paths(pid, exp)

    data_path = paths.data
    prompts_subdir = paths.prompts_dir

    for label, path in [(FILE_DATA, data_path), (f"{DIR_PROMPTS}/", prompts_subdir)]:
        if not os.path.exists(path):
            raise LLMExerException(f"Required file or directory not found for project '{pid}': {label}")

    data_df = pd.read_csv(data_path, sep=";", encoding="utf-8")
    if "ID" not in data_df.columns:
        raise LLMExerException(f"'{FILE_DATA}' of project '{pid}' is missing the required 'ID' column.")

    # Resolved before anything is written, so a typo leaves mapping.csv untouched.
    prompt_ids = _resolve_prompt_ids(prompts_subdir, prompt)

    data_ids = [str(value).strip() for value in data_df["ID"]]
    if not data_ids:
        cprint(
            f"[bold yellow]Warning:[/bold yellow] {FILE_DATA} has no rows — {FILE_MAPPING} left unchanged. "
            "Fill it in, or run `experiment copy-papers` / `experiment copy-search` first."
        )
        return

    rows = [{"data_id": data_id, "prompt_id": prompt_id} for prompt_id in prompt_ids for data_id in data_ids]
    df = pd.DataFrame(rows, columns=["data_id", "prompt_id"])

    mapping_path = paths.mapping
    if settings.dry_run:
        cprint(f"[bold yellow]Dry run:[/bold yellow] would write {len(rows)} row(s) to '{mapping_path}'")
        return

    _, backup_name = _write_csv_at(mapping_path, df)

    backup_note = f" (backed up previous {FILE_MAPPING} \u2192 {backup_name})" if backup_name else ""
    cprint(
        f"Mapped [bold green]{len(data_ids)}[/bold green] data row(s) \u00d7 "
        f"[bold green]{len(prompt_ids)}[/bold green] prompt(s) = "
        f"[bold green]{len(rows)}[/bold green] row(s) \u2192 "
        f"[bold yellow]{FILE_MAPPING}[/bold yellow]{backup_note}"
    )


def _load_experiment_inputs(
    pid: str, paths: ExperimentPaths
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    """Read and validate the four CSVs describing an experiment.

    Shared by ``generate`` (which turns them into a new database) and ``update``
    (which diffs them against an existing one), so both see the same inputs and
    fail on the same structural problems.

    Args:
        pid (str): project ID, used in the error messages.
        paths (ExperimentPaths): the (sub-)experiment's files.

    Returns:
        tuple: ``(models_df, data_df, mapping_df, params_df, prompts_subdir)``.
    """

    models_path = paths.llms
    data_path = paths.data
    mapping_path = paths.mapping
    llm_params_path = paths.llm_params
    prompts_subdir = paths.prompts_dir

    for label, path in [
        (FILE_LLMS_FOR_EXPERIMENT, models_path),
        (FILE_DATA, data_path),
        (FILE_MAPPING, mapping_path),
        (FILE_LLM_PARAMS, llm_params_path),
        (f"{DIR_PROMPTS}/", prompts_subdir),
    ]:
        if not os.path.exists(path):
            raise LLMExerException(f"Required file or directory not found for '{paths.label()}': {label}")

    models_df = pd.read_csv(models_path, sep=";", encoding="utf-8")
    data_df = pd.read_csv(data_path, sep=";", encoding="utf-8")
    mapping_df = pd.read_csv(mapping_path, sep=";", encoding="utf-8")
    params_df = pd.read_csv(llm_params_path, sep=";", encoding="utf-8")

    # Structural problems win over "the file is empty": a missing column or a
    # duplicated combination is reported before anything else happens.
    _require_join_columns(models_df, FILE_LLMS_FOR_EXPERIMENT, pid, "provider;model_name;profile_name;notes")
    _require_join_columns(params_df, FILE_LLM_PARAMS, pid, "provider;model_name;profile_name;temperature;...")
    _check_unique_join_keys(models_df, FILE_LLMS_FOR_EXPERIMENT, pid)
    _check_unique_join_keys(params_df, FILE_LLM_PARAMS, pid)

    return models_df, data_df, mapping_df, params_df, prompts_subdir


def _build_params_by_key(params_df: pd.DataFrame) -> dict:
    """Index ``llm-params.csv`` by its three-column join key.

    Profiles are matched to models on ALL THREE identity columns, so neither a
    profile written for another provider nor another profile of the same model
    can attach itself. Values are stripped but compared case-sensitively.
    Uniqueness was enforced by the caller, so there is exactly one row per key.
    """

    params_by_key: dict = {}
    for _, param_row in params_df.iterrows():
        key = _row_join_key(param_row)
        if not key[2]:
            # An unnamed profile would join a models row that is *also* blank,
            # which is never what the user meant. Reject it on both sides.
            cprint(
                f"[bold yellow]Warning:[/bold yellow] a row of {FILE_LLM_PARAMS} for model "
                f"'{key[1]}' has an empty 'profile_name' — ignored."
            )
            continue
        params_by_key[key] = param_row
    return params_by_key


def _report_unmatched_models(models_df: pd.DataFrame, params_by_key: dict) -> None:
    """Warn once per model row about an unknown provider or a missing profile."""

    # Surface unknown provider names now rather than at run time, where they
    # would otherwise create a table named after the typo. This is a warning,
    # not an error: a custom endpoint only needs PROVIDER_<UPPER>_URL to be set
    # by the time `run` executes. Local import keeps `generate` LLM-dep free.
    from llmexer.base.llm_provider import is_known_provider

    for _, model_row in models_df.iterrows():
        provider_name, model_name, profile_name = _row_join_key(model_row)
        if not is_known_provider(provider_name):
            cprint(
                f"[bold yellow]Warning:[/bold yellow] unknown provider "
                f"'{provider_name}' for model '{model_name}'. The "
                f"'provider' column of {FILE_LLMS_FOR_EXPERIMENT} takes a provider "
                "name (e.g. "
                "'litellm'), not a profile name (e.g. 'litellm-default') — a profile "
                "belongs in the 'profile_name' column. "
                "'experiment run' will fail unless PROVIDER_"
                f"{provider_name.upper()}_URL is set."
            )
        # Warned once per model here, rather than once per data row.
        if (provider_name, model_name, profile_name) not in params_by_key:
            empty_hint = (
                f" The 'profile_name' cell is empty; it must name a profile from {FILE_LLM_PARAMS}."
                if not profile_name
                else ""
            )
            cprint(
                f"[bold yellow]Warning:[/bold yellow] no profile in {FILE_LLM_PARAMS} "
                f"matches model '{model_name}' with provider "
                f"'{provider_name}' and profile '{profile_name}' — skipping. Profiles are "
                "matched on 'provider', 'model_name' and 'profile_name'." + empty_hint
            )


def _prompt_environment() -> Environment:
    """Build the Jinja2 environment prompt templates are rendered with.

    Autoescape stays off deliberately: these templates render LLM prompts, not
    HTML, and escaping would corrupt the text sent to the provider.
    ``DebugUndefined`` leaves an unknown placeholder verbatim instead of
    blanking it, so a typo in a template is visible in the rendered prompt.
    """

    return Environment(loader=BaseLoader(), undefined=DebugUndefined)


def _render_prompt(
    template_str: str,
    data_id: str,
    data_row: dict,
    env: Environment | None = None,
) -> tuple[str, str, str, str]:
    """Render one prompt template against one data row.

    Returns ``(rendered_prompt, prompt_hash, original_data, original_data_hash)``
    — the four reproducibility values every generated row carries. Shared by
    ``generate``/``update`` and ``try``, so a try can never be rendered or hashed
    differently from the row ``generate`` would have produced for it.

    Args:
        template_str (str): the raw Jinja2 template.
        data_id (str): the ``ID`` of the ``data.csv`` row.
        data_row (dict): that row's remaining columns.
        env (Environment | None): a shared Jinja2 environment; one is built when
            omitted (callers rendering many rows pass their own).
    """

    context = {k.lower(): v for k, v in data_row.items()}
    context["id"] = data_id

    original_data_dict = {"ID": data_id, **data_row}
    original_data_str = json.dumps(original_data_dict, ensure_ascii=False)
    original_data_hash = hashlib.sha256(original_data_str.encode("utf-8")).hexdigest()

    env = env or _prompt_environment()
    rendered_prompt = env.from_string(template_str).render(**context)
    prompt_hash = hashlib.sha256(rendered_prompt.encode("utf-8")).hexdigest()

    return rendered_prompt, prompt_hash, original_data_str, original_data_hash


def _combination_row(
    data_id: str,
    prompt_id: str,
    key: tuple[str, str, str],
    param_row: Any,
    rendered: tuple[str, str, str, str],
) -> dict:
    """Assemble one flat experiment row from a rendered prompt and a profile.

    ``key`` is the ``(provider, model_name, profile_name)`` join key. No ``ID``
    is assigned: ``generate`` numbers rows from 1, ``update`` continues the
    database's sequence and ``try`` lets SQLite assign one.
    """

    provider_name, model_name, profile_name = key
    rendered_prompt, prompt_hash, original_data_str, original_data_hash = rendered

    return {
        "code": f"{data_id}_{prompt_id}_{model_name}_{profile_name}",
        "data_id": data_id,
        "prompt_id": prompt_id,
        "prompt": rendered_prompt,
        "tokens_estimate": len(rendered_prompt) // 4,
        "original_data": original_data_str,
        "model_name": model_name,
        "provider_name": provider_name,
        "prompt_hash": prompt_hash,
        "original_data_hash": original_data_hash,
        **{k: param_row.get(k) for k in _PARAM_COLUMNS},
        # After the unpack: store the stripped profile so `code` and the params
        # table's primary key can never disagree.
        "profile_name": profile_name,
    }


def _build_generated_rows(
    models_df: pd.DataFrame,
    data_df: pd.DataFrame,
    mapping_df: pd.DataFrame,
    params_by_key: dict,
    prompts_subdir: str,
) -> list[dict]:
    """Render every (data row × prompt × model × parameters) combination.

    The returned dicts carry no ``ID``: ``generate`` numbers them from 1 while
    ``update`` continues the database's existing sequence.
    """

    data_lookup = data_df.set_index("ID").to_dict(orient="index")
    env = _prompt_environment()

    rows = []

    for _, mapping_row in mapping_df.iterrows():
        data_id = str(mapping_row["data_id"]).strip()
        prompt_id = str(mapping_row["prompt_id"]).strip()

        if data_id not in data_lookup:
            cprint(f"[bold yellow]Warning:[/bold yellow] data_id '{data_id}' not found in {FILE_DATA} — skipping.")
            continue

        prompt_file_path = os.path.join(prompts_subdir, f"{prompt_id}.txt")
        if not os.path.exists(prompt_file_path):
            cprint(f"[bold yellow]Warning:[/bold yellow] prompt file '{prompt_id}.txt' not found — skipping.")
            continue

        with open(prompt_file_path, "r", encoding="utf-8") as f:
            template_str = f.read()

        rendered = _render_prompt(template_str, data_id, data_lookup[data_id], env=env)

        for _, model_row in models_df.iterrows():
            key = _row_join_key(model_row)
            param_row = params_by_key.get(key)
            if param_row is None:
                continue  # already reported once per model row
            rows.append(_combination_row(data_id, prompt_id, key, param_row, rendered))

    return rows


def _sort_rows_by_model_order(rows: list[dict], models_df: pd.DataFrame) -> list[dict]:
    """Sort generated rows by model order from ``llms-for-experiment.csv``.

    The sort is stable, so the mapping order is preserved within a model.
    """

    model_order = [str(name).strip() for name in models_df["model_name"]]

    def _model_rank(row: dict) -> int:
        name = str(row["model_name"])
        return model_order.index(name) if name in model_order else len(model_order)

    rows.sort(key=_model_rank)
    return rows


def _params_equal(db_value: Any, csv_value: Any) -> bool:
    """Compare one stored parameter with the value now in ``llm-params.csv``.

    SQLite returns what it stored (an ``INTEGER`` ``4096``) while pandas may hand
    over the same cell as a float (``4096.0``), so numbers are compared as
    floats. An empty cell is ``NaN`` on the CSV side and ``NULL`` on the database
    side; both normalise to ``None`` and compare equal.
    """

    left = _clean_value(db_value)
    right = _clean_value(csv_value)
    if left is None or right is None:
        return left is None and right is None
    try:
        return math.isclose(float(left), float(right), rel_tol=1e-9, abs_tol=1e-12)
    except (TypeError, ValueError):
        return str(left).strip() == str(right).strip()


def _collect_param_drift(dao: ExperimentDAO, rows: list[dict]) -> list[dict]:
    """Find profiles whose parameters differ from the ones already stored.

    Only profiles the database already knows are compared: one it has never seen
    is new, not drifted, and is simply inserted. The compared columns come from
    the *reflected* params table, so a database written with a different set of
    provider parameters is compared on the columns it actually has.

    Returns:
        list[dict]: one entry per drifted profile, with ``provider``,
        ``model_name``, ``profile_name`` and ``changes`` — a list of
        ``(column, db_value, csv_value)`` triples.
    """

    params_tables = dao.params_tables()
    stored_by_provider: dict = {}
    drift: list[dict] = []
    seen: set = set()

    for row in rows:
        provider = str(row["provider_name"]).lower()
        params_table = params_tables.get(provider)
        if params_table is None:
            continue  # a provider new to this database: nothing to drift from

        code = params_code_for(row.get("model_name"), provider)
        profile = "" if row.get("profile_name") is None else str(row["profile_name"])
        key = (provider, code, profile)
        if key in seen:
            continue  # the same parameter set recurs on every row of the cross join
        seen.add(key)

        if provider not in stored_by_provider:
            stored_by_provider[provider] = {
                (stored_row["params_code"], stored_row["profile_name"]): stored_row
                for stored_row in dao.fetch_params_rows(provider)
            }
        stored = stored_by_provider[provider].get((code, profile))
        if stored is None:
            continue  # a new parameter set, inserted as it is

        changes = [
            (column, stored.get(column), row.get(column))
            for column in params_table.c.keys()
            if column not in PARAMS_KEY_COLUMNS and not _params_equal(stored.get(column), row.get(column))
        ]
        if changes:
            drift.append(
                {
                    "provider": provider,
                    "model_name": row.get("model_name"),
                    "profile_name": profile,
                    "changes": changes,
                }
            )
    return drift


def _report_param_drift(drift: list[dict], db_name: str) -> None:
    """Print every drifted profile, then abort — a stored profile is immutable.

    Rewriting the parameters of a profile the database already used would make
    rows generated before and after the change indistinguishable, so the changed
    parameters have to be published under a new ``profile_name`` instead.
    """

    for entry in drift:
        cprint(
            f"[bold red]Error:[/bold red] parameter drift for "
            f"{entry['provider']} / {entry['model_name']} / {entry['profile_name']}"
        )
        for column, db_value, csv_value in entry["changes"]:
            cprint(f"  {column}: db={db_value}  csv={csv_value}")

    raise LLMExerException(
        f"{len(drift)} profile(s) of {FILE_LLM_PARAMS} differ from the parameters stored in "
        f"'{db_name}'. Nothing was added: a stored parameter set is immutable, otherwise rows "
        "generated before and after the change would be indistinguishable. Give the changed "
        f"parameters a new 'profile_name' in {FILE_LLM_PARAMS} (e.g. 'ollama-default-v2'), point "
        f"the matching {FILE_LLMS_FOR_EXPERIMENT} row at it, then run `experiment update` again."
    )


def _report_changed_source_text(codes: list[str]) -> None:
    """Warn about stored rows whose prompt or data text has since changed."""

    preview = ", ".join(codes[:5])
    more = f" (and {len(codes) - 5} more)" if len(codes) > 5 else ""
    cprint(
        f"[bold yellow]Warning:[/bold yellow] {len(codes)} stored row(s) no longer match the current "
        f"prompt template or {FILE_DATA}: {preview}{more}. They are left untouched — run "
        "`experiment generate` for a fresh database if the new text belongs to the experiment."
    )


@app.command()
def generate(
    pid: str = typer.Option(
        None,
        "--pid",
        help="Project ID to generate prompts for. If not provided, uses PROJECT_ID from .env.",
    ),
    exp: str = _exp_option(),
) -> None:
    """Generate rendered prompts for all data-model combinations defined in the project"""

    pid = get_proper_pid(pid)
    paths = _experiment_paths(pid, exp)

    models_df, data_df, mapping_df, params_df, prompts_subdir = _load_experiment_inputs(pid, paths)

    if params_df.empty:
        cprint(f"[bold yellow]Warning:[/bold yellow] {FILE_LLM_PARAMS} is empty — no rows will be generated.")
        return

    params_by_key = _build_params_by_key(params_df)
    _report_unmatched_models(models_df, params_by_key)

    rows = _build_generated_rows(models_df, data_df, mapping_df, params_by_key, prompts_subdir)

    if not rows:
        cprint(
            f"[bold yellow]Warning:[/bold yellow] No rows were generated. "
            f"Check your {FILE_MAPPING} and {FILE_DATA}."
        )
        return

    # Sort by model order (stable -> preserves mapping order within a model),
    # then number IDs 1..N across the whole generation.
    rows = _sort_rows_by_model_order(rows, models_df)
    for new_id, row in enumerate(rows, start=1):
        row["ID"] = new_id

    output_filename = next_db_filename(paths.work_dir)
    output_path = os.path.join(paths.work_dir, output_filename)

    if settings.dry_run:
        cprint(f"[bold yellow]Dry run:[/bold yellow] would write {len(rows)} row(s) to '{output_path}'")
        return

    # Each provider gets its own pair of tables: experiment_<provider> for the
    # rows and params_<provider> for the parameter sets they point at.
    by_provider: dict = defaultdict(list)
    for row in rows:
        by_provider[str(row["provider_name"]).lower()].append(row)

    with ExperimentDAO(output_path, create=True) as dao:
        for provider, provider_rows in by_provider.items():
            dao.insert_rows(provider, provider_rows)

    cprint(
        f"Generated [bold green]{len(rows)}[/bold green] row(s) across "
        f"[bold green]{len(by_provider)}[/bold green] provider table(s) → "
        f"[bold yellow]{output_filename}[/bold yellow]"
    )


@app.command()
def update(
    pid: str = typer.Option(
        None,
        "--pid",
        help="Project ID. If not provided, uses PROJECT_ID from .env.",
    ),
    exp: str = _exp_option(),
    file: str = typer.Option(
        None,
        "--file",
        help="Path to a specific experiment_*.db to update in place. Defaults to the newest one.",
    ),
) -> None:
    """Updates an already generated database by adding new combinations from the input CSVs

    The input CSVs are re-read and cross-joined exactly as ``experiment generate``
    does, then compared with the database: combinations it does not hold yet are
    appended after the highest existing ID, while everything already stored —
    including collected results — is left untouched. Changed hyperparameters are
    never applied to a stored profile; they abort the update instead.
    """

    pid = get_proper_pid(pid)
    db_path, paths = _resolve_experiment_db(pid, file, exp=exp)
    db_name = os.path.basename(db_path)

    models_df, data_df, mapping_df, params_df, prompts_subdir = _load_experiment_inputs(pid, paths)

    if params_df.empty:
        cprint(f"[bold yellow]Warning:[/bold yellow] {FILE_LLM_PARAMS} is empty — nothing to add.")
        return

    params_by_key = _build_params_by_key(params_df)
    _report_unmatched_models(models_df, params_by_key)

    rows = _build_generated_rows(models_df, data_df, mapping_df, params_by_key, prompts_subdir)

    if not rows:
        cprint(
            f"[bold yellow]Warning:[/bold yellow] No combinations could be built. "
            f"Check your {FILE_MAPPING} and {FILE_DATA}."
        )
        return

    rows = _sort_rows_by_model_order(rows, models_df)

    # create=False reflects what the database already holds and keeps the
    # legacy-layout guard, which create=True would silently bypass.
    with ExperimentDAO(db_path) as dao:
        # Checked before anything is written: a changed profile aborts the whole
        # update, so the database can never end up half-updated.
        drift = _collect_param_drift(dao, rows)
        if drift:
            _report_param_drift(drift, db_name)

        stored_index = dao.fetch_row_index()

        new_rows = []
        changed_codes = []
        for row in rows:
            provider = str(row["provider_name"]).lower()
            stored = stored_index.get(provider, {}).get(str(row["code"]))
            if stored is None:
                new_rows.append(row)
            elif stored.get("prompt_hash") != row.get("prompt_hash") or stored.get("original_data_hash") != row.get(
                "original_data_hash"
            ):
                changed_codes.append(str(row["code"]))

        if changed_codes:
            _report_changed_source_text(changed_codes)

        if not new_rows:
            cprint(f"Nothing to add — [bold yellow]{db_name}[/bold yellow] is already up to date.")
            return

        if settings.dry_run:
            cprint(f"[bold yellow]Dry run:[/bold yellow] would add {len(new_rows)} row(s) to '{db_path}'")
            return

        # Continue the existing ID sequence: stored rows keep their IDs, and
        # with them the results `run` has already written against those IDs.
        first_id = dao.max_row_id() + 1
        for offset, row in enumerate(new_rows):
            row["ID"] = first_id + offset

        by_provider: dict = defaultdict(list)
        for row in new_rows:
            by_provider[str(row["provider_name"]).lower()].append(row)

        for provider, provider_rows in by_provider.items():
            dao.insert_rows(provider, provider_rows)

        cprint(
            f"Added [bold green]{len(new_rows)}[/bold green] row(s) across "
            f"[bold green]{len(by_provider)}[/bold green] provider table(s) → "
            f"[bold yellow]{db_name}[/bold yellow]"
        )


def _report_no_rows_to_run(active_filters: list[str], code: str | None) -> None:
    """Explain an empty row set for ``run``.

    A filter that matches nothing is a normal outcome and only warns, while a
    ``--code`` that matches nothing names a row that does not exist and raises.
    """

    if active_filters:
        cprint(
            f"[bold yellow]Warning:[/bold yellow] No rows found for " f"{', '.join(active_filters)} — nothing to run."
        )
        return
    if code is not None:
        raise LLMExerException(f"No experiment row found with code '{code}'.")
    cprint("[bold yellow]Warning:[/bold yellow] Experiment database is empty — " "nothing to run.")


def format_usd_console(amount: float) -> str:
    """Format a USD amount for the console.

    To the cent, which is the useful precision for a cap and a run total. An
    amount below a cent keeps four decimals instead: a single call costs a
    fraction of a cent, and rounding a real figure down to ``$0.00`` reads as
    "nothing was spent".
    """

    if 0 < amount < 0.01:
        return f"${amount:.4f}"
    return f"${amount:.2f}"


def _cost_entry(row: dict, provider: str, cost_usd: float) -> dict:
    """Build one ``cost_logs`` row for a call that reported a cost."""

    return {
        "table_name": table_name_for(provider),
        "row_id": row["ID"],
        "code": row.get("code"),
        "data_id": row.get("data_id"),
        "prompt_id": row.get("prompt_id"),
        "params_code": row.get("params_code"),
        "profile_name": row.get("profile_name"),
        "cost_usd": cost_usd,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }


def _report_budget_pause(budget, not_run: int) -> None:
    """Report a run stopped by the spending cap, if that is what happened.

    Says what was actually spent rather than the cap: a call's cost is only known
    once it has returned, so the total can exceed the cap by the calls that were
    already in flight. Silent when the cap was reached on the very last row, since
    nothing was then left to pause.
    """

    if not_run <= 0 or not budget.is_exhausted():
        return

    cprint(
        f"[bold yellow]Budget reached:[/bold yellow] spent {format_usd_console(budget.spent_usd)} "
        f"of the {format_usd_console(budget.limit_usd)} cap."
    )
    cprint(f"Paused with [bold yellow]{not_run}[/bold yellow] row(s) not run. " "Re-run the same command to continue.")


def _partition_rows_to_run(rows: list[dict], total_runs: int) -> tuple[list[dict], list[str]]:
    """Split fetched rows into the ones ``run`` still has to call, and their labels.

    Done on the calling thread, in row order, so the ``skipped`` lines keep coming
    out in order however the remaining rows are then executed. Under ``--dry-run``
    every pending row is reported as running and nothing is returned to execute.

    Returns:
        tuple[list[dict], list[str]]: the rows to run and their ``[i/N][code]``
            console prefixes, index-aligned.
    """

    pending: list[dict] = []
    prefixes: list[str] = []
    for index, row in enumerate(rows):
        current_run_info = f"[[green]{index+1}[/green]/[cyan]{total_runs}[/cyan]]"
        experiment_info = f"[[yellow]{row['code']}[/yellow]]"
        run_info_prefix = f"{current_run_info}{experiment_info}"

        # Skip rows that already completed successfully on an earlier run.
        if row.get("status") == "success":
            cprint(f"{run_info_prefix} [bold yellow]skipped[/bold yellow] (already success)")
            continue

        if settings.dry_run:
            cprint(f"{run_info_prefix} running")
            continue

        pending.append(row)
        prefixes.append(run_info_prefix)

    return pending, prefixes


@app.command()
def run(
    pid: str = typer.Option(
        None,
        "--pid",
        help="Project ID. If not provided, uses PROJECT_ID from .env.",
    ),
    exp: str = _exp_option(),
    file: str = typer.Option(
        None,
        "--file",
        help="Path to a specific experiment_*.db database. Defaults to the newest one. "
        "Results are written back into the same database.",
    ),
    filter_provider: str = typer.Option(
        None,
        "--filter-provider",
        help="Only run rows whose provider matches this value (case-insensitive). " "E.g. --filter-provider ollama",
    ),
    filter_model: str = typer.Option(
        None,
        "--filter-model",
        help="Only run rows whose model_name matches this value in full (case-sensitive). "
        "E.g. --filter-model gemma4:31b",
    ),
    filter_profile: str = typer.Option(
        None,
        "--filter-profile",
        help="Only run rows whose profile_name matches this value in full (case-sensitive). "
        "E.g. --filter-profile ollama-default",
    ),
    code: str = typer.Option(
        None,
        "--code",
        help="Run only a single combination by its `code` (or numeric ID) instead of all rows.",
    ),
    parallel_calls: int = typer.Option(
        1,
        "--parallel-calls",
        help="Maximum number of LLM calls to run at the same time, across all providers. "
        "Results are still written one at a time. Defaults to 1 (sequential). "
        "E.g. --parallel-calls 4",
    ),
) -> None:
    """Run rows from the generated experiment database and save results"""

    if parallel_calls < 1:
        raise UnexpectedCLIParamsException("--parallel-calls must be 1 or greater.")

    pid = get_proper_pid(pid)
    db_path, paths = _resolve_experiment_db(pid, file, exp=exp)

    pairs = _filter_pairs(filter_provider, filter_model, filter_profile)
    active_filters = _describe_filters(pairs)

    # Lazy import to keep openai optional
    try:
        import llmexer.base.llm_provider  # noqa: F401  (validates LLM deps importable)
        from llmexer.base.budget import SessionBudget, resolve_max_spend
        from llmexer.base.llm_manager import (
            build_response_payload,
            result_values,
            run_experiment_rows,
        )
    except ImportError as exc:
        raise LLMExerException(
            "Missing required packages for LLM calls. " "Install them with: pip install openai pydantic"
        ) from exc

    cprint(f"Using experiment database: [bold yellow]{os.path.basename(db_path)}[/bold yellow]")

    with ExperimentDAO(db_path) as dao:
        rows = dao.fetch_rows(id_experiment=code, **_filter_values(pairs))

        if not rows:
            _report_no_rows_to_run(active_filters, code)
            return

        responses_dir = paths.responses_dir
        if not settings.dry_run:
            ensure_directory_exists(responses_dir)
            cprint(f"JSON responses will be saved into: [bold yellow]{responses_dir}[/bold yellow]")

        if active_filters:
            cprint(f"Active filter(s): [bold yellow]{', '.join(active_filters)}[/bold yellow]")

        total_runs = len(rows)
        cprint(f"Total experiments to run: [bold green]{total_runs}[/bold green]")

        if parallel_calls > 1:
            cprint(f"Parallel LLM calls: [bold yellow]{parallel_calls}[/bold yellow]")

        # Spent only for as long as this command runs: the tally starts at zero
        # every time, and a paused run resumes with the full cap available again.
        budget = SessionBudget(limit_usd=resolve_max_spend())
        cprint(f"Spending cap for this run: [bold yellow]{format_usd_console(budget.limit_usd)}[/bold yellow]")

        pending, prefixes = _partition_rows_to_run(rows, total_runs)

        def on_start(position: int, _row: dict) -> None:
            cprint(f"{prefixes[position]} running")

        def persist(position: int, row: dict, experiment) -> None:
            """Write one row's result. Called under the runner's write lock."""

            provider = row.get("_provider") or str(row["provider_name"]).lower()
            json_payload = build_response_payload(experiment, provider)

            # Save individual JSON response (kept alongside the DB row). The row
            # ID is part of the name: two calls finishing in the same microsecond
            # would otherwise land on the same file.
            file_ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
            safe_model = str(row["model_name"]).replace("/", "-").replace(":", "-")
            json_name = f"{file_ts}_{row['ID']}_{safe_model}_{provider}.json"
            json_path = os.path.join(responses_dir, json_name)
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(json_payload, f, indent=2, ensure_ascii=False)

            dao.update_result(provider, row["ID"], result_values(experiment, provider))

            if experiment.cost_usd is not None:
                budget.add(experiment.cost_usd)
                dao.append_cost_log(_cost_entry(row, provider, experiment.cost_usd))

            status = experiment.status
            status_color = "green" if status == "success" else "red"
            run_status_info = f"[bold {status_color}]{status} [/bold {status_color}]"
            cprint(f"{prefixes[position]} finished {run_status_info}")

        ran = run_experiment_rows(
            pending,
            persist=persist,
            parallel_calls=parallel_calls,
            on_start=on_start,
            should_run=lambda _position, _row: not budget.is_exhausted(),
        )

        _report_budget_pause(budget, len(pending) - ran)

        if budget.spent_usd > 0:
            cprint(
                f"Spent [bold green]{format_usd_console(budget.spent_usd)}[/bold green] on this run; "
                f"every paid call is logged in [bold yellow]{COST_TABLE}[/bold yellow]."
            )

        if not settings.dry_run:
            cprint(
                f"Saved [bold green]{ran}[/bold green] result(s) → "
                f"[bold yellow]{os.path.basename(db_path)}[/bold yellow]"
            )


def _resolve_try_data_row(data_df: pd.DataFrame, data_id: str, pid: str) -> dict:
    """Look up one row of ``data.csv`` by its ``ID``.

    Raises:
        LLMExerException: if the file has no ``ID`` column, or if no row carries
            this ID -- the available IDs are named so the typo is obvious.
    """

    if "ID" not in data_df.columns:
        raise LLMExerException(f"'{FILE_DATA}' of project '{pid}' is missing the required 'ID' column.")

    lookup = {_key_part(key): value for key, value in data_df.set_index("ID").to_dict(orient="index").items()}
    if data_id in lookup:
        return lookup[data_id]

    known = list(lookup)
    preview = ", ".join(known[:10]) + (f" (and {len(known) - 10} more)" if len(known) > 10 else "")
    raise LLMExerException(
        f"No row with ID '{data_id}' in {FILE_DATA} of project '{pid}'."
        + (f" Available ID(s): {preview}." if known else f" {FILE_DATA} has no rows.")
    )


def _resolve_try_profile(params_df: pd.DataFrame, profile: str, model: str | None, provider: str | None) -> tuple:
    """Resolve a profile name to exactly one row of ``llm-params.csv``.

    A profile name alone is not an identity: ``llm-params.csv`` is keyed by
    ``(provider, model_name, profile_name)``, so the same profile name may cover
    several models. ``--model`` and ``--provider`` narrow the candidates; an
    ambiguous profile is reported with its candidates rather than guessed at.

    Returns:
        tuple: ``((provider, model_name, profile_name), param_row)``.
    """

    candidates = []
    for _, param_row in params_df.iterrows():
        key = _row_join_key(param_row)
        row_provider, row_model, row_profile = key
        if row_profile != profile:
            continue
        if model is not None and row_model != model:
            continue
        if provider is not None and row_provider != provider:
            continue
        candidates.append((key, param_row))

    if len(candidates) == 1:
        return candidates[0]

    if not candidates:
        known = sorted({_key_part(value) for value in params_df["profile_name"]} - {""})
        narrowed = [f"{label} '{value}'" for label, value in (("model", model), ("provider", provider)) if value]
        raise LLMExerException(
            f"No profile '{profile}'"
            + (f" with {' and '.join(narrowed)}" if narrowed else "")
            + f" in {FILE_LLM_PARAMS}. Profiles are matched in full and case-sensitively."
            + (f" Available profile(s): {', '.join(known)}." if known else "")
        )

    for (row_provider, row_model, _), _param_row in candidates:
        cprint(f"[bold red]Error:[/bold red] candidate: {row_provider} / {row_model}")
    raise LLMExerException(
        f"Profile '{profile}' matches {len(candidates)} rows of {FILE_LLM_PARAMS}. "
        "Narrow it with --model (and --provider if the same model is served by several providers)."
    )


def _print_try_header(model_name: str, provider: str, experiment: Any = None) -> None:
    """Print the ``model`` / ``provider`` / token-count header of a try.

    The prompt/completion split is shown next to the total: ``try`` is where a
    user tunes ``max_tokens``, so the number that moves is worth seeing on its
    own. A provider that reports no split prints ``-`` rather than a zero.
    """

    header = Table(show_header=False, box=None, padding=(0, 1))
    header.add_column(style="bold white", no_wrap=True)
    header.add_column()
    header.add_row("Model:", f"[bold blue]{model_name}[/bold blue]")
    header.add_row("Provider:", f"[bold blue]{provider}[/bold blue]")
    for label, value in (
        ("Prompt tokens:", getattr(experiment, "prompt_tokens", None)),
        ("Completion tokens:", getattr(experiment, "completion_tokens", None)),
        ("Total tokens:", getattr(experiment, "total_tokens", None)),
    ):
        header.add_row(label, f"[bold blue]{value if value is not None else '-'}[/bold blue]")
    console.print(header)


def _suggest_try_command(
    pid: str, data_df: pd.DataFrame, models_df: pd.DataFrame, prompts_subdir: str, exp_name: str | None = None
) -> str:
    """Build one `experiment try` invocation from random inputs of the project.

    The three choices come from the three files that describe an experiment: a
    data row from ``data.csv``, a model row from ``llms-for-experiment.csv``
    (which carries the provider and profile that go with it) and a template
    from ``prompts/``. No database is read - a suggestion is about what could be
    run, not about what has been.

    Raises:
        LLMExerException: if any of the three has nothing to choose from.
    """

    if "ID" not in data_df.columns:
        raise LLMExerException(f"'{FILE_DATA}' of project '{pid}' is missing the required 'ID' column.")

    data_ids = [_key_part(value) for value in data_df["ID"]]
    data_ids = [value for value in data_ids if value]
    if not data_ids:
        raise LLMExerException(f"'{FILE_DATA}' of project '{pid}' has no rows to suggest from.")

    if models_df.empty:
        raise LLMExerException(f"'{FILE_LLMS_FOR_EXPERIMENT}' of project '{pid}' has no rows to suggest from.")

    # Raises on an empty prompts/ folder, with the message `map` and `generate`
    # already use for it.
    prompt_ids = _resolve_prompt_ids(prompts_subdir, None)

    # Pseudo-random is the point here: this picks an example to look at, and
    # nothing depends on it being unguessable.
    data_id = random.choice(data_ids)  # nosec B311 - a suggestion, not a secret
    prompt_id = random.choice(prompt_ids)  # nosec B311 - a suggestion, not a secret
    model_row = models_df.iloc[random.randrange(len(models_df))]  # nosec B311 - a suggestion, not a secret

    provider_name, model_name, profile_name = _row_join_key(model_row)

    return build_try_command(
        {
            "data_id": data_id,
            "prompt_id": prompt_id,
            "model_name": model_name,
            "profile_name": profile_name,
            "_provider": provider_name,
        },
        pid,
        exp_name=exp_name,
    )


def _validate_params__try_names(prompt, profile, data_id) -> None:
    """The three names are required unless the run is only suggesting one.

    They cannot be Typer-required options any more: `--suggest` invents all
    three, so `experiment try --suggest` has to be a complete command line.
    """

    missing = [
        name for name, value in (("--prompt", prompt), ("--profile", profile), ("--data-id", data_id)) if value is None
    ]
    if missing:
        raise UnexpectedCLIParamsException(
            f"{', '.join(missing)} {'is' if len(missing) == 1 else 'are'} required. "
            "Run `experiment try --suggest` for a combination to start from."
        )


@app.command(name="try")
def try_one(
    pid: str = typer.Option(
        None,
        "--pid",
        help="Project ID. If not provided, uses PROJECT_ID from .env.",
    ),
    exp: str = _exp_option(),
    prompt: str = typer.Option(
        None,
        "--prompt",
        help="Prompt template from prompts/ to render (the '.txt' extension is optional).",
    ),
    profile: str = typer.Option(
        None,
        "--profile",
        help="Profile name from llm-params.csv, matched in full (case-sensitive).",
    ),
    data_id: str = typer.Option(
        None,
        "--data-id",
        help="ID of the data.csv row to render the prompt with.",
    ),
    model: str = typer.Option(
        None,
        "--model",
        help="Model name, needed only when one profile name covers several models.",
    ),
    provider: str = typer.Option(
        None,
        "--provider",
        help="Provider, needed only when one profile and model are served by several providers.",
    ),
    file: str = typer.Option(
        None,
        "--file",
        help="Experiment database to record the try in. Defaults to the newest one.",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        "-d",
        help="Only render and print the prompt; nothing is sent to the LLM provider.",
    ),
    suggest: bool = typer.Option(
        False,
        "--suggest",
        help="Print one randomly chosen `experiment try` command to copy, and run nothing.",
    ),
) -> None:
    """Performs a single experiment `try` run, where custom data x prompt x profile combination is tested once

    A try is `generate` and `run` for a single combination: the three names are
    validated first, the combination is then put together, executed against its
    provider, and then appended to the ``try_experiment_<provider>`` and
    ``try_param_<provider>`` tables of the database.

    ``--suggest`` prints one randomly chosen combination as a ready command and
    runs nothing, for when you want to see the shape of a try without picking
    the three names yourself.

    A project with no generated database is not an error here. The run is what
    matters, so it goes ahead after a warning; only the history is lost, and the
    per-call JSON still lands in ``responses/``. A ``--file`` naming a database
    that is not there does still abort.

    Under ``--dry-run`` (either as this option or as the global flag) the prompt
    is rendered and printed and nothing is called, written or appended.
    """

    pid = get_proper_pid(pid)
    db_path, paths = _resolve_experiment_db(pid, file, required=False, exp=exp)

    if suggest:
        # Ahead of the no-database warning: a suggestion stores nothing either
        # way, so the warning would be noise.
        models_df, data_df, _mapping_df, _params_df, prompts_subdir = _load_experiment_inputs(pid, paths)
        cprint("Suggesting a random experiment to try:")
        cprint(
            f"[bold yellow]{_suggest_try_command(pid, data_df, models_df, prompts_subdir, paths.name)}[/bold yellow]\n"
        )
        return

    _validate_params__try_names(prompt, profile, data_id)

    # Said before anything is rendered or sent, so the run is not kept waiting on
    # a provider before the user learns it will not be stored.
    if db_path is None:
        cprint(
            f"[bold yellow]Warning:[/bold yellow] No experiment database found for '{paths.label()}' — "
            f"this try will not be stored. Run `experiment generate --pid {pid}{paths.exp_flag()}` first to keep tries "
            "as history."
        )

    prompt = prompt.strip()
    profile = profile.strip()
    data_id = data_id.strip()
    model = model.strip() if model is not None else None
    provider = provider.strip() if provider is not None else None

    # Accepted both as `llmexer --dry-run experiment try` and as
    # `llmexer experiment try --dry-run`; neither spelling can switch the other off.
    dry_run = dry_run or settings.dry_run

    _models_df, data_df, _mapping_df, params_df, prompts_subdir = _load_experiment_inputs(pid, paths)

    # Everything is resolved before a single token is sent
    prompt_id = _resolve_prompt_ids(prompts_subdir, [prompt])[0]
    data_row = _resolve_try_data_row(data_df, data_id, pid)
    key, param_row = _resolve_try_profile(params_df, profile, model, provider)
    provider_name, model_name, _profile_name = key

    with open(os.path.join(prompts_subdir, f"{prompt_id}.txt"), "r", encoding="utf-8") as f:
        template_str = f.read()

    rendered = _render_prompt(template_str, data_id, data_row)
    row = _combination_row(data_id, prompt_id, key, param_row, rendered)

    if dry_run:
        destination = f"and append it to '{os.path.basename(db_path)}'" if db_path else "without storing it"
        _print_try_header(model_name, provider_name)
        cprint(
            f"[bold yellow]Dry run:[/bold yellow] would run [bold yellow]{row['code']}[/bold yellow] "
            f"{destination}. \n\nRendered prompt:\n"
        )
        cprint(f'[green]{row["prompt"]}[/green]')
        return

    # Lazy import to keep openai optional
    try:
        import llmexer.base.llm_provider  # noqa: F401  (validates LLM deps importable)
        from llmexer.base.llm_manager import (
            build_response_payload,
            result_values,
            run_experiment_row,
        )
    except ImportError as exc:
        raise LLMExerException(
            "Missing required packages for LLM calls. " "Install them with: pip install openai pydantic"
        ) from exc

    with ExitStack() as stack:
        # Opened before the call so a database this version cannot write to
        # aborts. There may be none to open: the run then happens all the same.
        dao = stack.enter_context(ExperimentDAO(db_path)) if db_path is not None else None

        cprint(f"Trying [bold yellow]{row['code']}[/bold yellow] against [bold yellow]{provider_name}[/bold yellow]")

        cprint("\nRendered prompt:\n")
        cprint(f"[italic yellow]{row['prompt']}[/italic yellow]\n")

        # Nothing is printed inside the status context: a live spinner and
        with console.status("[bold blue]Waiting for LLM provider to answer ...[/bold blue]", spinner="dots"):
            experiment = run_experiment_row(row)

        responses_dir = paths.responses_dir
        ensure_directory_exists(responses_dir)
        file_ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        safe_model = str(model_name).replace("/", "-").replace(":", "-")
        json_path = os.path.join(responses_dir, f"{file_ts}_{safe_model}_{provider_name}.json")

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(build_response_payload(experiment, provider_name), f, indent=2, ensure_ascii=False)

        try_id = None
        if dao is not None:
            try_id = dao.append_try_row(provider_name, {**row, **result_values(experiment, provider_name)})

    cprint("")
    _print_try_header(model_name, provider_name, experiment)

    if experiment.status == "success":
        cprint("\nResponse text:\n")
        cprint(f"[green]{experiment.response_text}[/green]")
    else:
        cprint(f"[bold red]{experiment.status}[/bold red]")

    if try_id is None:
        cprint(
            f"\nTry not stored. Project has no experiment database: '{pid}'.\n"
            f"Response saved as JSON to: [bold yellow]{os.path.basename(json_path)}[/bold yellow]"
        )
        return

    cprint(
        f"\nTry [bold green]{try_id}[/bold green] appended to "
        f"[bold yellow]{os.path.basename(db_path)}[/bold yellow] "
        f"({', '.join((try_table_name_for(provider_name), try_params_table_name_for(provider_name)))}); "
        f"response saved to [bold yellow]{os.path.basename(json_path)}[/bold yellow]"
    )


# What a fix run writes into ``datafix_logs.change_note``.
CHANGE_NOTE_REPAIRED_JSON = "repaired JSON"
CHANGE_NOTE_RENAMED_FIELD = "renamed field '{old}' -> '{new}'"


def _validate_params__rename_json_field(rename_field) -> tuple:
    """Validate ``--rename-json-field`` and return the pair, or ``(None, None)``.

    Typer hands both values or neither, so only their content is checked here.
    """

    old, new = rename_field if rename_field else (None, None)
    if old is None and new is None:
        return None, None

    old = (old or "").strip()
    new = (new or "").strip()

    if not old or not new:
        raise UnexpectedCLIParamsException("--rename-json-field takes two non-empty names: OLD NEW.")

    if old == new:
        raise UnexpectedCLIParamsException("--rename-json-field was given the same name twice.")

    return old, new


def _validate_params__fix_kind(ensure_json_format: bool, rename_old) -> None:
    """One fix per run: the command has to be told which one.

    Neither flag leaves nothing to do, and both together would be two different
    rewrites of the same cell.
    """

    if not ensure_json_format and not rename_old:
        raise UnexpectedCLIParamsException("Name the fix to run: --ensure-json-format, or --rename-json-field OLD NEW.")

    if ensure_json_format and rename_old:
        raise UnexpectedCLIParamsException(
            "--ensure-json-format and --rename-json-field are two different fixes; run one at a time."
        )


def _fix_candidate(row: dict, old_value, new_value: str, change_note: str) -> dict:
    """One proposed change, shaped for both the preview and ``datafix_logs``.

    ``change_note`` says which fix this is and is stored with the row. The
    underscore key is for this command only; ``append_datafix_log`` keeps the
    columns the table has and drops the rest.
    """

    provider = row.get("_provider") or str(row["provider_name"]).lower()

    return {
        "table_name": table_name_for(provider),
        "row_id": row["ID"],
        "code": row.get("code"),
        "params_code": row.get("params_code"),
        "profile_name": row.get("profile_name"),
        "old_value": old_value,
        "new_value": new_value,
        "change_note": change_note,
        "_provider": provider,
    }


def _repair_json_in_candidates(rows: list) -> tuple:
    """Rows whose answer should be JSON but carries a fence or prose around it.

    Returns ``(candidates, unfixable)`` - the second being the answers that hold
    no JSON to recover at all.
    """

    candidates = []
    unfixable = 0
    for row in rows:
        stored = row.get("response_text")
        if not needs_fix(stored):
            continue

        repaired = fixed_value(stored)
        if repaired is None:
            unfixable += 1
            continue

        candidates.append(_fix_candidate(row, stored, repaired, CHANGE_NOTE_REPAIRED_JSON))

    return candidates, unfixable


def _rename_json_fields_candidates(rows: list, old: str, new: str) -> tuple:
    """Rows whose answer JSON carries a top-level field under the old name.

    Returns ``(candidates, skips)``, the second counting why a row was passed
    over. An answer still wrapped in a fence is not JSON yet and is counted
    there: repair it first, then rename.
    """

    candidates = []
    skips: Counter = Counter()
    change_note = CHANGE_NOTE_RENAMED_FIELD.format(old=old, new=new)
    for row in rows:
        stored = row.get("response_text")
        renamed, skipped = rename_json_field(stored, old, new)
        if renamed is None:
            skips[skipped] += 1
            continue

        candidates.append(_fix_candidate(row, stored, renamed, change_note))

    return candidates, skips


def _print_fix_candidate(candidate: dict) -> None:
    """Print one proposed repair: what identifies the row, then old and new value."""

    header = Table(show_header=False, box=None, padding=(0, 1))
    header.add_column(style="bold white", no_wrap=True)
    header.add_column()
    for label, key in (
        ("id:", "id"),
        ("table_name:", "table_name"),
        ("row_id:", "row_id"),
        ("code:", "code"),
        ("params_code:", "params_code"),
        ("profile_name:", "profile_name"),
        ("change note:", "change_note"),
    ):
        header.add_row(label, f"[bold blue]{candidate[key]}[/bold blue]")
    console.print(header)

    cprint("\nOriginal:\n")
    cprint(f"[italic yellow]{candidate['old_value']}[/italic yellow]")
    cprint("\nFixed:\n")
    cprint(f"[green]{candidate['new_value']}[/green]\n")


@app.command(name="fix")
def fix(
    pid: str = typer.Option(
        None,
        "--pid",
        help="Project ID. If not provided, uses PROJECT_ID from .env.",
    ),
    exp: str = _exp_option(),
    file: str = typer.Option(
        None,
        "--file",
        help="Experiment database to repair. Defaults to the newest experiment_*.db.",
    ),
    ensure_json_format: bool = typer.Option(
        False,
        "--ensure-json-format",
        help="Repair answers that should hold JSON but carry a fence or extra prose around it.",
    ),
    rename_field: tuple[str, str] = typer.Option(
        (None, None),
        "--rename-json-field",
        help="Rename a top-level field of the answer JSON. Takes two values: OLD NEW.",
    ),
    test: int = typer.Option(
        1,
        "--test",
        help="How many proposed changes to print. 0 prints none. Ignored with --apply.",
    ),
    apply: bool = typer.Option(
        False,
        "--apply",
        help="Write the repaired answers to the database. Without it nothing is changed.",
    ),
) -> None:
    """Fix the stored answers: make them valid JSON, or rename a field in them

    Two fixes, one per run, and the run is told which one:

    ``--ensure-json-format`` repairs an answer that should hold JSON but does
    not. A model asked for JSON often answers with it inside a Markdown fence,
    or with a sentence before or after it, which makes the whole
    ``response_text`` cell unparseable; this extracts the JSON that is in there
    and writes it back.

    ``--rename-json-field OLD NEW`` renames a top-level field of that JSON, for
    a prompt whose wording changed after part of the experiment had already run.

    A database needing both takes two runs - repair first, because an answer
    still wrapped in a fence is not JSON to rename. Either way the old value,
    the new one and a note saying which fix it was land in ``datafix_logs``.

    Nothing is written unless ``--apply`` is passed; ``--test`` only decides how
    many of the proposed changes are printed while nothing is written. With
    ``--apply`` no examples are shown - the row count is reported and the fixes
    are applied.
    """

    if test < 0:
        raise UnexpectedCLIParamsException("--test must be 0 or greater.")

    rename_old, rename_new = _validate_params__rename_json_field(rename_field)
    _validate_params__fix_kind(ensure_json_format, rename_old)

    pid = get_proper_pid(pid)
    db_path, _ = _resolve_experiment_db(pid, file, exp=exp)
    db_name = os.path.basename(db_path)

    with ExperimentDAO(db_path) as dao:
        rows = dao.fetch_rows()
        next_id = dao.max_datafix_id() + 1

        # One kind of fix per run, named by the caller and already validated.
        candidates: list[dict] = []
        unfixable = 0
        rename_skips: Counter = Counter()

        if rename_old:
            candidates, rename_skips = _rename_json_fields_candidates(rows, rename_old, rename_new)
        else:
            candidates, unfixable = _repair_json_in_candidates(rows)

        for offset, candidate in enumerate(candidates):
            candidate["id"] = next_id + offset

        if not candidates:
            cprint(
                f"Nothing to fix in [bold yellow]{db_name}[/bold yellow] "
                f"([bold green]{len(rows)}[/bold green] row(s) checked, "
                f"[bold yellow]{unfixable}[/bold yellow] without any JSON to recover)."
            )
            return

        if settings.dry_run or not apply:
            # The examples are what this mode is for: nothing is written, so the
            # user reads the proposed changes and decides.
            for candidate in candidates[:test]:
                _print_fix_candidate(candidate)

            if settings.dry_run:
                cprint(
                    f"[bold yellow]Dry run:[/bold yellow] would update "
                    f"[bold green]{len(candidates)}[/bold green] row(s) in '{db_name}'"
                )
            else:
                cprint(
                    f"Nothing was written. Re-run with [bold yellow]--apply[/bold yellow] to fix "
                    f"[bold green]{len(candidates)}[/bold green] row(s) of "
                    f"[bold yellow]{db_name}[/bold yellow]."
                )
            _print_fix_summary(len(rows), len(candidates), unfixable, rename_skips if rename_old else None)
            return

        # No examples here: the decision is already made, so the run reports how
        # much work there is and then just does it.
        cprint(
            f"Fixing [bold green]{len(candidates)}[/bold green] row(s) of " f"[bold yellow]{db_name}[/bold yellow] ..."
        )

        created_at = datetime.now(timezone.utc).isoformat()
        total = len(candidates)
        # The spinner counts up instead of printing a line per row: the whole
        # run is one unit of work, and a long one is worth watching.
        with console.status(_fix_progress(0, total), spinner="dots") as status:
            for done, candidate in enumerate(candidates, start=1):
                dao.update_result(
                    candidate["_provider"], candidate["row_id"], {"response_text": candidate["new_value"]}
                )
                dao.append_datafix_log(
                    {**{k: v for k, v in candidate.items() if k != "_provider"}, "created_at": created_at}
                )
                status.update(_fix_progress(done, total))

        cprint(
            f"Fixed [bold green]{len(candidates)}[/bold green] row(s) of "
            f"[bold yellow]{db_name}[/bold yellow]; every change is logged in "
            f"[bold yellow]{DATAFIX_TABLE}[/bold yellow]."
        )
        _print_fix_summary(len(rows), len(candidates), unfixable, rename_skips if rename_old else None)


def _fix_progress(done: int, total: int) -> str:
    """Spinner text of a fix run: how many of the repairable rows are done."""

    return (
        "[bold blue] Applying fixes ... [/bold blue] "
        f"Repairable: [bold yellow] {total} [/bold yellow] "
        f"Fixed: [bold green] {done} [/bold green]"
    )


def _print_fix_summary(checked: int, changed: int, unfixable: int, rename_skips=None) -> None:
    """Print the counts behind a fix run.

    ``rename_skips`` tells the two kinds of run apart: ``None`` is a repair run,
    a Counter (however empty) is a rename run.
    """

    if rename_skips is None:
        cprint(
            f"Rows checked: [bold green]{checked}[/bold green]; "
            f"repairable: [bold green]{changed}[/bold green]; "
            f"without recoverable JSON: [bold yellow]{unfixable}[/bold yellow]."
        )
        return

    cprint(f"Rows checked: [bold green]{checked}[/bold green]; " f"fields renamed: [bold green]{changed}[/bold green].")
    for reason, count in sorted(rename_skips.items()):
        cprint(f"  not renamed - {reason}: [bold yellow]{count}[/bold yellow]")


@app.command()
def stats(
    pid: str = typer.Option(
        None,
        "--pid",
        help="Project ID. If not provided, uses PROJECT_ID from .env.",
    ),
    exp: str = _exp_option(),
    file: str = typer.Option(
        None,
        "--file",
        help="Experiment database to read stats from. Defaults to the single experiment_*.db.",
    ),
) -> None:
    """Show aggregate statistics for a project's experiment results

    Defaults to the single ``experiment_*.db`` produced by ``experiment
    generate``/``run``; pass ``--file`` to inspect a specific database instead.
    """

    pid = get_proper_pid(pid)
    if file is not None:
        db_path, paths = _resolve_experiment_db(pid, file, exp=exp)
    else:
        paths = _experiment_paths(pid, exp)
        db_files = _find_db_files(paths.work_dir)
        if not db_files:
            raise LLMExerException(
                f"No experiment database found for '{paths.label()}'. "
                f"Run `experiment generate --pid {pid}{paths.exp_flag()}` first."
            )
        if len(db_files) > 1:
            joined = ", ".join(db_files)
            raise LLMExerException(
                f"Multiple experiment databases found for '{paths.label()}': {joined}. " f"Pass --file to choose one."
            )
        db_path = os.path.join(paths.work_dir, db_files[0])

    with ExperimentDAO(db_path) as dao:
        data = dao.stats()

    summary = Table(title=f"Experiment stats — {pid}")
    summary.add_column("Metric", style="cyan")
    summary.add_column("Value", justify="right", style="green")
    for key in ("total", "finished", "running", "errors"):
        summary.add_row(key, str(data[key]))
    # Token counts run into the millions, so they are shortened for the console.
    summary.add_row("total_tokens", format_number_console_ui(data["total_tokens"]))

    el_total_costs_ = Text(format_usd_console(data["total_costs"]), style="bold yellow")

    summary.add_row("total_costs", el_total_costs_)
    console.print(summary)

    providers = data["providers"]
    if providers:
        table = Table(title="Providers")
        table.add_column("Provider", style="cyan")
        table.add_column("requests", justify="right", style="green")
        for name, count in providers.items():
            table.add_row(name, str(count))
        console.print(table)

    models = data["models"]
    if models:
        table = Table(title="Models")
        table.add_column("Model", style="cyan")
        # The same model served by two providers is two rows: name it on each.
        # ``no_wrap`` here and on the two HH:MM:SS columns keeps those fixed-width
        # values whole where an eighth column no longer fits an 80-column terminal
        # -- without it Rich ellipsises them to 'ollama…' / '00:00:…'. Everything
        # is shown in full from ~100 columns on.
        table.add_column("Provider", style="cyan", no_wrap=True)
        table.add_column("requests", justify="right", style="green")
        table.add_column("finished", justify="right", style="green")
        table.add_column("open", justify="right", style="green")
        table.add_column("time total", justify="right", style="green", no_wrap=True)
        table.add_column("average time", justify="right", style="green", no_wrap=True)
        table.add_column("tokens", justify="right", style="green")
        for agg in models:
            table.add_row(
                agg["model_name"],
                agg["provider"],
                str(agg["requests"]),
                str(agg["finished"]),
                str(agg["open"]),
                _format_hms(agg["elapsed_seconds"]),
                _format_hms(agg["avg_elapsed_seconds"]),
                format_number_console_ui(agg["tokens"]),
            )
        console.print(table)


@app.command()
def export(
    pid: str = typer.Option(
        None,
        "--pid",
        help="Project ID. If not provided, uses PROJECT_ID from .env.",
    ),
    exp: str = _exp_option(),
    file: str = typer.Option(
        None,
        "--file",
        help="Experiment database to export. Defaults to the newest experiment_*.db.",
    ),
    filter_provider: str = typer.Option(
        None,
        "--filter-provider",
        help="Only export rows whose provider matches this value (case-insensitive). " "E.g. --filter-provider ollama",
    ),
    filter_model: str = typer.Option(
        None,
        "--filter-model",
        help="Only export rows whose model_name matches this value in full (case-sensitive). "
        "E.g. --filter-model gemma4:31b",
    ),
    filter_profile: str = typer.Option(
        None,
        "--filter-profile",
        help="Only export rows whose profile_name matches this value in full (case-sensitive). "
        "E.g. --filter-profile ollama-default",
    ),
    filter_code: str = typer.Option(
        None,
        "--filter-code",
        help="Only export rows whose code matches this glob in full, case-insensitively. "
        "Wildcards are * , ? and a character class. A pattern without a wildcard has to "
        "equal the whole code, so use 'S12_*', not 'S12'. E.g. --filter-code 'S12_*'",
    ),
    filter_response: str = typer.Option(
        None,
        "--filter-response",
        help="Only export rows whose response_text matches this regular expression, "
        "case-insensitively and anywhere in the text. Rows that have not run carry no "
        "response and drop out. E.g. --filter-response 'relevant'",
    ),
    rewrite: bool = typer.Option(
        False,
        "--rewrite",
        help="Overwrite the HTML file if it already exists.",
    ),
) -> None:
    """Export a generated experiment database as a sortable, filterable HTML page

    The page is written next to the database with the same name and an ``.html``
    extension. Every generated row is exported, run or not: an unrun row simply
    carries an empty response and no status -- unless ``--filter-response`` drops
    it, which is the one filter an unrun row cannot satisfy.

    ``--filter-provider`` / ``--filter-model`` / ``--filter-profile`` narrow the
    page exactly as they narrow ``experiment run``. ``--filter-code`` and
    ``--filter-response`` belong to the export alone and match a pattern rather
    than one value: a glob over ``code`` (unlike ``run --code``, which takes one
    exact code) and a regular expression over ``response_text``. Each filter given
    is appended to the file name as ``__<label>-<value>``, so filtered exports of
    one database never overwrite each other.
    """

    pid = get_proper_pid(pid)
    db_path, paths = _resolve_experiment_db(pid, file, exp=exp)

    pairs = _filter_pairs(filter_provider, filter_model, filter_profile) + _pattern_pairs(filter_code, filter_response)
    active_filters = _describe_filters(pairs)
    html_path = _export_html_path(db_path, pairs)

    # Built before the --rewrite and dry-run guards, so an unparsable pattern is
    # reported instead of being hidden by an existing file or a dry run.
    row_filter = build_row_filter(**_pattern_values(pairs))

    if os.path.exists(html_path) and not rewrite:
        cprint(
            f"[bold yellow]Warning:[/bold yellow] '{Path(html_path).name}' already exists. "
            "Use --rewrite to overwrite."
        )
        return

    if settings.dry_run:
        cprint(f"[bold yellow]Dry run:[/bold yellow] would write '{html_path}'")
        return

    if active_filters:
        cprint(f"Active filter(s): [bold yellow]{', '.join(active_filters)}[/bold yellow]")

    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    rows = export_db_to_html(
        db_path,
        html_path,
        pid,
        generated_at,
        filters=", ".join(active_filters),
        row_filter=row_filter,
        exp_name=paths.name,
        **_filter_values(pairs),
    )

    if not rows and active_filters:
        cprint(
            f"[bold yellow]Warning:[/bold yellow] No rows matched {', '.join(active_filters)} — " "the page is empty."
        )

    cprint(f"File with export ([magenta]HTML[/magenta]) — {rows} rows:\n  {html_path}")


@app.command()
def compact(
    pid: str = typer.Option(
        None,
        "--pid",
        help="Project ID. If not provided, uses PROJECT_ID from .env.",
    ),
    exp: str = _exp_option(),
    file: str = typer.Option(
        None,
        "--file",
        help="Experiment database to compact. Defaults to the newest experiment_*.db.",
    ),
    rewrite: bool = typer.Option(
        False,
        "--rewrite",
        help="Overwrite the 7z file if it already exists.",
    ),
) -> None:
    """Compress a generated experiment database into a 7z archive

    The archive is written next to the database with the same name and a ``.7z``
    extension, and holds the database under its own file name. The database itself
    is left in place.
    """

    pid = get_proper_pid(pid)
    db_path, _ = _resolve_experiment_db(pid, file, exp=exp)

    archive_path = f"{os.path.splitext(db_path)[0]}.7z"

    if os.path.exists(archive_path) and not rewrite:
        cprint(
            f"[bold yellow]Warning:[/bold yellow] '{Path(archive_path).name}' already exists. "
            "Use --rewrite to overwrite."
        )
        return

    if settings.dry_run:
        cprint(f"[bold yellow]Dry run:[/bold yellow] would write '{archive_path}'")
        return

    with console.status(f"[bold blue]Compressing '{Path(db_path).name}' ...[/bold blue]", spinner="dots"):
        source_bytes, archive_bytes = compact_db_to_7z(db_path, archive_path)

    ratio = (archive_bytes / source_bytes * 100) if source_bytes else 100.0

    cprint(f"File with archive ([magenta]7z[/magenta]) — {ratio:.1f}% of the original:\n  {archive_path}")


def _read_view_csv(path: str, paths: ExperimentPaths) -> pd.DataFrame:
    """Read one experiment CSV for ``experiment view``, raising if it is missing."""

    if not os.path.exists(path):
        raise LLMExerException(f"Required file or directory not found for '{paths.label()}': {os.path.basename(path)}")

    # Read as text, so a whole number in a column with blanks is not shown as ``4096.0``.
    return pd.read_csv(path, sep=";", encoding="utf-8", dtype=str)


def _view_cell(value: Any) -> str:
    """Display text of one CSV cell: an empty cell becomes ``-``."""

    text = _key_part(value)
    return text if text else "-"


def _print_edit_hint(*file_paths: str) -> None:
    """Print the command that opens each of ``file_paths`` in an editor."""

    commands = []
    for file_path in file_paths:
        commands.append(f"[bold yellow]nano {file_path}[/bold yellow]")

    cprint("To edit use:\n" + "\n".join(commands) + "\n")


def _format_view_params(paths: ExperimentPaths) -> None:
    """Print ``llm-params.csv`` as one table per provider.

    Each table holds the join key, the parameters shared by every provider and
    the columns of that provider only. A column missing from the file is skipped.
    """

    params_df = _read_view_csv(paths.llm_params, paths)

    if params_df.empty or "provider" not in params_df.columns:
        cprint(f"[dim]{FILE_LLM_PARAMS} has no rows.[/dim]")
        _print_edit_hint(paths.llm_params)
        return

    provider_keys = params_df["provider"].map(lambda value: _key_part(value).lower())
    providers = list(dict.fromkeys(provider_keys))

    for provider in providers:
        provider_df = params_df[provider_keys == provider]
        provider_columns = PROVIDER_PARAM_COLUMNS.get(provider, [])
        wanted_columns = CSV_JOIN_KEY_COLUMNS + COMMON_PARAM_COLUMNS + provider_columns
        columns = [column for column in wanted_columns if column in provider_df.columns]

        table = Table(title=f"Provider: [bold cyan]{provider or '-'}[/bold cyan]", title_justify="left")
        for column in columns:
            if column in COMMON_PARAM_COLUMNS:
                style = "green"
            elif column in provider_columns:
                style = "yellow"
            else:
                style = "cyan"
            table.add_column(column, style=style)

        for _, row in provider_df.iterrows():
            cells = [_view_cell(row[column]) for column in columns]
            table.add_row(*cells)

        console.print(table)

    _print_edit_hint(paths.llm_params)


def _format_view_llms(paths: ExperimentPaths) -> None:
    """Print ``llms-for-experiment.csv`` as one table, columns in file order."""

    models_df = _read_view_csv(paths.llms, paths)

    if models_df.empty:
        cprint(f"[dim]{FILE_LLMS_FOR_EXPERIMENT} has no rows.[/dim]")
        _print_edit_hint(paths.llms)
        return

    table = Table(title=f"[bold cyan]{FILE_LLMS_FOR_EXPERIMENT}[/bold cyan]", title_justify="left")
    table.add_column("#", justify="right", style="dim", no_wrap=True)
    for column in models_df.columns:
        table.add_column(str(column), style="cyan" if column in CSV_JOIN_KEY_COLUMNS else "white")

    for i, (_, row) in enumerate(models_df.iterrows(), start=1):
        cells = [_view_cell(row[column]) for column in models_df.columns]
        table.add_row(str(i), *cells)

    console.print(table)
    _print_edit_hint(paths.llms)


def _format_view_data(paths: ExperimentPaths) -> None:
    """Print a summary of ``data.csv``, ``prompts/`` and ``mapping.csv``.

    Shows the number of unique data IDs, the number of prompt templates and,
    per prompt in ``mapping.csv``, how many unique data IDs are mapped to it.
    """

    data_df = _read_view_csv(paths.data, paths)
    mapping_df = _read_view_csv(paths.mapping, paths)

    data_ids = data_df["ID"].map(_key_part) if "ID" in data_df.columns else pd.Series(dtype=str)
    unique_data_ids = data_ids[data_ids != ""].nunique()

    prompts_subdir = paths.prompts_dir
    prompt_files = []
    if os.path.isdir(prompts_subdir):
        prompt_files = [fname for fname in os.listdir(prompts_subdir) if fname.lower().endswith(".txt")]

    table = Table(title="[bold cyan]Experiment data[/bold cyan]", title_justify="left")
    table.add_column("Item")
    table.add_column("Count", justify="right", style="bold green")
    table.add_row(f"Unique IDs in [bold cyan]{FILE_DATA}[/bold cyan]", str(unique_data_ids))
    table.add_row(f"Prompts in [bold cyan]{DIR_PROMPTS}/[/bold cyan]", str(len(prompt_files)))

    has_mapping_columns = {"data_id", "prompt_id"}.issubset(mapping_df.columns)
    if has_mapping_columns and not mapping_df.empty:
        mapped_prompt_ids = mapping_df["prompt_id"].map(_key_part)
        mapped_data_ids = mapping_df["data_id"].map(_key_part)
        table.add_section()
        for prompt_id in dict.fromkeys(mapped_prompt_ids):
            mapped_count = mapped_data_ids[mapped_prompt_ids == prompt_id].nunique()
            table.add_row(f"Mapping: [bold cyan]{escape(prompt_id) or '-'}[/bold cyan]", str(mapped_count))
    else:
        table.add_row(f"Mapping in [bold cyan]{FILE_MAPPING}[/bold cyan]", "[dim]-[/dim]")

    console.print(table)
    _print_edit_hint(paths.data, paths.mapping)


@app.command(name="show", hidden=True)
@app.command(name="view")
def view(
    pid: str = typer.Option(
        None,
        "--pid",
        help="Project ID. If not provided, uses PROJECT_ID from .env.",
    ),
    exp: str = _exp_option(),
    params: bool = typer.Option(
        False, "--params", help=f"Show {FILE_LLM_PARAMS}, one table per provider (the default)."
    ),
    llms: bool = typer.Option(False, "--llms", help=f"Show {FILE_LLMS_FOR_EXPERIMENT}."),
    data: bool = typer.Option(
        False, "--data", help="Show the number of data IDs, prompts and mapped data IDs per prompt."
    ),
) -> None:
    """Show the experiment setup files as tables (alias: show)"""

    pid = get_proper_pid(pid)
    paths = _experiment_paths(pid, exp)

    if not (params or llms or data):
        params = True

    if params:
        _format_view_params(paths)
    if llms:
        _format_view_llms(paths)
    if data:
        _format_view_data(paths)


@app.command()
def add(
    name: str = typer.Argument(..., help="Name of the new sub-experiment (its folder in experiments/)."),
    pid: str = typer.Option(
        None,
        "--pid",
        help="Project ID. If not provided, uses PROJECT_ID from .env.",
    ),
    from_exp: str = typer.Option(
        None,
        "--from",
        help="Existing sub-experiment whose data, mapping and LLM list are copied as the starting point.",
    ),
    data: str = _DATA_OPTION,
    mapping: str = _MAPPING_OPTION,
    llms: str = _LLMS_OPTION,
    make_default: bool = typer.Option(False, "--default", help="Make the new sub-experiment the default."),
) -> None:
    """Add a sub-experiment to a project with several experiments

    Its data.csv, mapping.csv and llms-for-experiment.csv come from --data /
    --mapping / --llms, else from --from, else from the templates. It shares
    llm-params.csv and prompts/ with the other sub-experiments.
    """

    pid = get_proper_pid(pid)
    root = experiment_root(get_project_directory_path(pid))
    if not os.path.exists(root):
        raise LLMExerException(f"Project '{pid}' has not been initialised. Run `experiment init --pid {pid}` first.")

    manifest = load_manifest(root)
    if manifest is None:
        raise ExperimentLayoutException(
            f"Project '{pid}' uses the single layout. "
            f"Run `experiment convert --pid {pid} --exp <name>` first to name the existing experiment."
        )

    validate_name(name)
    work_dir = os.path.join(root, name)
    if name in manifest.experiments or os.path.exists(work_dir):
        raise ExperimentLayoutException(f"Experiment '{name}' already exists in project '{pid}'.")

    inputs = CustomInputs(data=data, mapping=mapping, llms=llms)
    if from_exp is not None:
        source = resolve_experiment(pid, from_exp)
        inputs = CustomInputs(
            data=data or source.data,
            mapping=mapping or source.mapping,
            llms=llms or source.llms,
        )
    _validate_custom_inputs(inputs, pid)

    if settings.dry_run:
        cprint(f"[bold yellow]Dry run:[/bold yellow] would create '{work_dir}'")
        return

    _write_sub_experiment_files(work_dir, inputs)
    manifest.experiments[name] = default_files()
    if make_default:
        manifest.default = name
    save_manifest(root, manifest)

    default_note = " (now the default)" if make_default else ""
    cprint(
        f"Added experiment [bold yellow]{name}[/bold yellow] to project [bold yellow]{pid}[/bold yellow]{default_note}"
    )
    cprint(f"Next: [bold yellow]llmexer experiment generate --pid {pid} --exp {name}[/bold yellow]")


def _convert_moves(root: str) -> list[str]:
    """Entries of a single-layout ``experiments/`` that belong to the experiment, not to the shared part."""

    shared_prefix = os.path.splitext(FILE_LLM_PARAMS)[0] + "_backup_"
    moves = []
    for entry in sorted(os.listdir(root)):
        if entry in (FILE_LLM_PARAMS, DIR_PROMPTS, EXPERIMENTS_YAML) or entry.startswith(shared_prefix):
            continue
        moves.append(entry)
    return moves


@app.command()
def convert(
    pid: str = typer.Option(
        None,
        "--pid",
        help="Project ID. If not provided, uses PROJECT_ID from .env.",
    ),
    exp: str = typer.Option(..., "--exp", help="Name for the existing experiment, e.g. 'abstracts'."),
) -> None:
    """Switch a single-experiment project to several sub-experiments

    Everything in experiments/ except llm-params.csv and prompts/ (data, mapping,
    LLM list, their backups, databases, exports and responses/) moves into
    experiments/<exp>/, and experiments.yaml is written with it as the default.
    """

    pid = get_proper_pid(pid)
    root = experiment_root(get_project_directory_path(pid))
    if not os.path.exists(root):
        raise LLMExerException(f"Project '{pid}' has not been initialised. Run `experiment init --pid {pid}` first.")
    if load_manifest(root) is not None:
        raise ExperimentLayoutException(f"Project '{pid}' already has several experiments ({EXPERIMENTS_YAML}).")

    validate_name(exp)
    work_dir = os.path.join(root, exp)
    if os.path.exists(work_dir):
        raise ExperimentLayoutException(f"'{work_dir}' already exists; choose another --exp name.")

    moves = _convert_moves(root)
    cprint(f"Moving into [bold yellow]{work_dir}[/bold yellow]:")
    for entry in moves:
        cprint(f"  {entry}")

    if settings.dry_run:
        cprint("[bold yellow]Dry run:[/bold yellow] nothing moved.")
        return

    ensure_directory_exists(work_dir)
    moved = []
    for entry in moves:
        try:
            shutil.move(os.path.join(root, entry), os.path.join(work_dir, entry))
        except OSError as e:
            remaining = [name for name in moves if name not in moved]
            raise LLMExerException(
                f"Could not move '{entry}': {e}. Moved so far: {', '.join(moved) or 'nothing'}. "
                f"Still in {root}: {', '.join(remaining)}. {EXPERIMENTS_YAML} was not written, "
                "so the project still uses the single layout."
            ) from e
        moved.append(entry)

    # Written last: until it exists, the project is still read as single.
    save_manifest(root, Manifest(default=exp, experiments={exp: default_files()}))
    cprint(f"Project [bold yellow]{pid}[/bold yellow] now has experiment [bold yellow]{exp}[/bold yellow] (default).")
    cprint(f"Add more with: [bold yellow]llmexer experiment add <name> --pid {pid} --from {exp}[/bold yellow]")


@app.command(name="list")
def list_experiments(
    sort_by: SortBy = typer.Option(
        SortBy.alpha,
        "--sort-by",
        help="Sort projects by 'alpha' (alphabetical) or 'date' (creation date).",
    ),
    desc: bool = typer.Option(False, "--desc", help="Sort in descending order."),
    pid: str = typer.Option(
        None,
        "--pid",
        help="Show only this project. If not provided, every project is listed.",
    ),
) -> None:
    """List all projects with their initialization state and generated experiments"""
    if pid is not None:
        get_project_directory_path(pid)
    entries = scan_projects(_constants.PROJECTS_PATH, sort_by, desc)
    if pid is not None:
        entries = [entry for entry in entries if entry.name == pid]
    if not entries:
        cprint("No projects found.")
        return

    table = Table()
    table.add_column("#", justify="right", style="cyan", no_wrap=True)
    table.add_column("Name", style="cyan")
    table.add_column("Created", style="cyan", no_wrap=True)
    table.add_column("Initialized", justify="center", style="red", no_wrap=True)
    table.add_column("Experiments", style="white")

    current_pid = settings.project_id
    hint_pid = pid or current_pid
    run_hint = "llmexer experiment run --file "
    row_number = 0
    for entry in entries:
        ctime = format_created(entry)
        is_current = bool(current_pid) and entry.name == current_pid
        sub_experiments = list_sub_experiments(entry.path)
        default = default_name(entry.path)

        if not sub_experiments:
            row_number += 1
            plain_cells = [entry.name, ctime, "No", "-"]
            display_cells = [entry.name, ctime, "[dim]No[/dim]", "[dim]-[/dim]"]
            table.add_row(*project_row(row_number, plain_cells, display_cells, is_current))
            continue

        for paths in sub_experiments:
            row_number += 1
            name = entry.name
            if paths.name is not None:
                name = f"{entry.name} / {paths.name}" + (" *" if paths.name == default else "")

            is_initialized = _is_experiment_initialized(paths)
            init_display = "[green]Yes[/green]" if is_initialized else "[dim]No[/dim]"

            generated_files = _get_generated_experiment_files(paths)
            files_display = "\n".join(generated_files) if generated_files else "[dim]-[/dim]"
            files_display_plain = "\n".join(generated_files) if generated_files else "-"

            plain_cells = [name, ctime, "Yes" if is_initialized else "No", files_display_plain]
            display_cells = [name, ctime, init_display, files_display]
            table.add_row(*project_row(row_number, plain_cells, display_cells, is_current))

            is_default_sub = paths.name is None or paths.name == default
            if entry.name == hint_pid and is_default_sub and generated_files:
                pid_flag = f" --pid {pid}" if pid is not None and pid != current_pid else ""
                run_hint = f"llmexer experiment run{pid_flag}{paths.exp_flag()} --file {generated_files[-1]}"

    console.print(table)
    legacy_projects = [entry.name for entry in entries if legacy_folder_hint(entry.path)]
    if legacy_projects:
        cprint(
            f"[bold yellow]Warning:[/bold yellow] still in the old '{_constants.LEGACY_EXPERIMENTS_DIR}/' folder "
            f"(shown as not initialised): {', '.join(legacy_projects)}. "
            f"Rename it to '{experiments_dir_name()}/', or set 'experiments_dir' in .llmexer/llmexer.ini."
        )
    if any(len(list_sub_experiments(entry.path)) > 1 for entry in entries):
        cprint("[dim]* = default sub-experiment, used when --exp is not given[/dim]")
    cprint("\nExample to run an experiment:")
    cprint(f"[bold yellow]{run_hint}[/bold yellow]")
