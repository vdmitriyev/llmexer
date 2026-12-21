=======
History
=======

0.6.6 (unreleased)
------------------

* ``papers extract --processor docling`` reads the request timeout from ``DOCLING_TIMEOUT`` (seconds, default ``300``), based on (`#20 <https://github.com/vdmitriyev/llmexer/pull/20>`_).

0.6.5 (2026-12-14)
------------------

* ``papers download`` takes ``--doi`` / ``--doi-file`` together with ``--search-file``: downloads only those rows, under the CSV's file names.
* Downloads that are not a PDF (HTML page, empty file) are not saved and count as failed.
* Fixed ``'None'`` in the "already exists" message of ``papers download``.
* ``search export`` shows the rows whose PDF is in ``papers/`` in green, with a legend.

0.6.4 (2026-11-29)
------------------

* The changes to search CSVs are logged as JSON lines in ``searches/logs/search-changes.jsonl``, which replaces ``filters-applied.log`` (converted on the next change).
* Add ``search log``: shows the changes as a table or as JSON (``--json``).
* New ``search filter`` options: ``--min-citations``, ``--min-references``, ``--year-from`` / ``--year-to``, ``--open-access``, ``--has-abstract``, ``--has-doi``, ``--keyword`` / ``--exclude-keyword`` (regex), ``--only-source`` and ``--extracted``.
* ``analysis draw-prisma`` splits the records removed by automation tools by filter.
* ``experiment list`` takes ``--pid`` to show one project only.
* Fixed the ``--file`` help of ``search stats``, ``filter`` and ``sync``: they need the YAML file name, not a bare search ID.

0.6.3 (2026-11-27)
-------------------

* Add ``papers remove`` and ``search remove``: delete a paper's files and drop it from the filtered search results (``--doi`` / ``--name``), with a log.
* Add ``papers find --missing``: lists the papers of a search CSV that are not in ``papers/`` (``--filename-only`` / ``--doi-only`` for a plain list).

0.6.2 (2026-11-25)
-------------------

* ``search run`` queries more engines: CORE (requires ``CORE_API_KEY``), Europe PMC, PubMed, arXiv and Zenodo.
* Zenodo is searched for publications only, without data management plans, deliverables, milestones and proposals.
* Optional keys for higher limits by some search engines: PubMed (``NCBI_API_KEY``) and Zenodo (``ZENODO_API_KEY``).
* Tool takes the engine list from the first of these places, and ignores the rest (are not combined):
  1. ``engines:`` option in the search file (YAML)
  2. ``LLMEXER_SEARCH_ENGINES`` option (shell or ``.env``)
  3. ``search_engines`` option in ``.llmexer/llmexer.ini``
  4. the default: ``semantic_scholar, openalex, core`` (OpenAlex and CORE are skipped without ``OPENALEX_API_KEY`` / ``CORE_API_KEY``)
* A search file can give an engine its own search string under ``queries:``, used as written.
  - With a ``query``: engines without an own string get ``query`` converted.
  - Without a ``query``: list only engines with an own string in ``engines:``; any other engine is sent no search terms.
* Add ``search convert``: shows a query in every engine's syntax (``--query``) or writes it into a search file's ``queries:`` (``--file``).
* Every search string sent to an engine is written to ``llmexer.log``.
* ``analysis draw-prisma`` counts the records of every engine.
* ``search rename`` now also moves the OpenAlex raw responses.
* ``MAX_OPEN_ALEX_RESPONSES`` is renamed to ``OPEN_ALEX_MAX_RESPONSES``.
* New request caps: ``CORE_MAX_RESPONSES`` and ``SEARCH_MAX_RESPONSES`` (Europe PMC, PubMed, arXiv, Zenodo).
* New dependency: ``defusedxml``.

0.6.1 (2026-11-24)
-------------------

* Add ``analysis draw-prisma`` (PRISMA 2020 flow diagram as SVG, numbers derived from searches and LLM screening answers, answer filters, saved settings, a per-paper decision file with manual decisions, editable overrides).
* Add ``analysis add-prisma`` (the same as a notebook).
* ``search run`` now keeps per-engine counts in ``searches/logs/<id>__counts.json``.
* `prisma` feature based on the (`#13 <https://github.com/vdmitriyev/llmexer/issues/13>`_).

0.6.0 (2026-11-24)
-------------------

* ``search create`` / ``search run`` accept a query in Semantic Scholar (``+ | -``) or OpenAlex (``AND OR NOT``) notation; each engine gets it translated. Mixing both is an error.
* Several experiments per project: ``experiment init --layout multiple --exp NAME`` gives each sub-experiment its own data, mapping, LLM list, databases and responses, sharing ``llm-params.csv`` and ``prompts/``. Every command takes ``--exp``. Add ``experiment add`` and ``experiment convert``; ``init`` / ``add`` accept ``--data`` / ``--mapping`` / ``--llms``. ``analysis init`` / ``add-agreement`` take ``--exp`` too.
* **Breaking:** a project's experiment folder is now ``experiments/`` (was ``experiment/``); rename old ones or set ``experiments_dir = experiment`` in ``llmexer.ini`` / ``LLMEXER_EXPERIMENTS_DIR``. A project with the old folder stops with the ``mv`` command for the rename; ``experiment list`` marks such projects.
* llmexer's own errors are shown as a short colored message instead of a traceback (kept in ``llmexer.log``; ``--verbose`` shows it).

0.5.1 (2026-11-24)
-------------------

* Keep the log and projects in one place: a ``.llmexer/llmexer.ini`` next to the virtualenv (or in the home folder) sets the base folder and the projects folder name. Overridable via ``LLMEXER_BASEDIR`` / ``LLMEXER_PROJECTS_DIR``. Add ``self paths``.

0.5.0 (2026-10-25)
-------------------

* Making a Zenodo release with citable DOI for the software package
* Add further metadata to the software package

0.4.9 (2026-10-25)
-------------------

* Bumping minimum version of some packages
* Improve documentation of the project
* Add ``papers list``: the files in the project's ``papers/`` folder (``--created`` adds their creation time). Takes ``--sort-by alpha|date|size`` and ``--desc``.
* Add ``papers show`` (aliases ``view``, ``table``): one row per paper with its file types, PDF/TXT/MD sizes and creation date; other files go in a separate table. Takes ``--sort-by alpha|date|size`` and ``--desc``.
* Add ``papers stats``: papers by year and PDF/TXT/Markdown coverage, like ``search stats``, plus file counts and sizes per type. Needs no search file.
* Extend ``self envs``: adds the provider, log level, base directory and limit variables, and a ``Default`` column.

0.4.8 (2026-09-26)
-------------------

* Add ``experiment view`` (alias ``show``): shows ``llm-params.csv`` per provider (``--params``, the default), ``llms-for-experiment.csv`` (``--llms``) and a summary of data, prompts and mapping (``--data``).

0.4.7 (2026-09-24)
-------------------

* Add the ``openrouter`` LLM provider, reaching the `OpenRouter <https://openrouter.ai/>`_ gateway over its OpenAI-compatible endpoint. Only ``PROVIDER_OPENROUTER_KEY`` is required; the URL defaults to ``https://openrouter.ai/api/v1``. Adds the ``openrouter_provider_order`` and ``openrouter_reasoning_effort`` hyperparameters in the ``experiment init`` templates.
* Add a spending cap to ``experiment run``: OpenRouter call costs are read from ``usage.cost``, logged to a new ``cost_logs`` table and counted against ``PROVIDER_OPENROUTER_MAX_SPEND`` (default 5.00 USD). Reaching it pauses the run gracefully, leaving the remaining rows pending. The tally is per run and resets when the command exits.
* Edit the ``litellm`` example profile of the ``experiment init`` template: ``deepseek-ai/DeepSeek-V4-Flash-0731`` replaces ``minimax-m2.7:229b``.
* Add a ``total_costs`` metric to ``experiment stats``: the sum of ``cost_logs.cost_usd``, shown as USD.
0.4.6 (2026-09-21)
-------------------

* **Breaking:** add ``data_id`` and ``prompt_id`` columns to every ``experiment_<provider>`` / ``try_experiment_<provider>`` table, written from ``mapping.csv`` by ``generate``, ``update`` and ``try``.
* An older database without the two columns is refused on open: re-run ``experiment generate``, or add and fill the columns in place manually using SQL (check ```migrations.md``` for details on the manual migration)
* **Breaking:** ``analysis add-agreement`` now scores Cohen's kappa per prompt and pairs profiles rather than provider/model/profile triples.
* Add ``intermediate_values_dir`` to ``pairwise_cohen_kappa``, writing the rows behind each kappa to one CSV per prompt
* Edit ``experiment try`` that no longer needs a generated database: it warns that the try will not be stored, then runs and saves the response file as usual. A ``--file`` naming a missing database still aborts.
* Add ``--suggest`` to ``experiment try``: prints one randomly chosen combination of ``data.csv``, ``prompts/`` and ``llms-for-experiment.csv`` as a ready command, and runs nothing.


0.4.5 (2026-09-20)
-------------------

* Add ``project list``: every project under ``.projects/`` with the parts it holds (search, experiment, analysis, papers) and its creation date. Takes ``--sort-by`` and ``--desc``.
* Edit ``project create`` that now also writes a ``README.md`` describing what the project holds and the ``llmexer`` version that created it.
* Edit ``project create`` that now takes its ``.gitignore`` and ``README.md`` from the bundled ``data/project/`` files instead of strings in the code.
* Add ``experiment fix`` that makes JSON responses from LLM more processing-friendly by repairing them. Logging every change to the new ``datafix_logs`` table. Writes only with ``--apply``.
* Add ``--ensure-json-format`` param to ``experiment fix``, fixes the format of the LLM response by removing prose and converting from markdown to JSON.
* Add ``--rename-json-field OLD NEW`` param to ``experiment fix``, renaming a top-level field of the answer JSON instead of repairing it.
* Edit ``experiment init`` that now takes its starter prompt from the bundled ``data/experiment/prompt01.txt`` instead of a string in the code. The example now asks for a JSON answer with yes/no fields.
* Add ``analysis add-agreement``: a notebook reporting Cohen's kappa between every pair of provider, model and profile, per yes/no field. It loads and flattens the experiment itself, so it runs without the other notebooks.
* Added a new dependency to ``analysis`` dependency group - ``scikit-learn``
* Edit ``search create`` that now defaults to a broader boolean query, written single-quoted on one line in the YAML.
* Edit ``project``, ``experiment`` and ``search`` that called on their own now answer instead of printing the help: the first two report what is currently set, ``search`` lists the searches.

0.4.4 (2026-09-15)
-------------------

* ``experiment export``: add ``--filter-code``, a case-insensitive glob matched against the whole ``code``, so ``S12_*`` selects every combination built from one data item.
* ``experiment export``: add ``--filter-response``, a case-insensitive regular expression searched anywhere in the answer. Rows that have not run carry no answer and drop out.

0.4.3 (2026-09-11)
-------------------

* ``experiment copy-search`` also copies the publication year, writing ``ID;Title;Abstract;year;doi;authors``. A search file without a ``year`` column is now rejected.
* ``experiment export`` takes ``run``'s ``--filter-provider`` / ``--filter-model`` / ``--filter-profile``. Each filter is appended to the HTML file name and named in the page header.
* ``project create`` now writes a ``.gitignore`` into the new project folder, keeping the generated files (e.g., databases, HTML, JSON responses, backups, etc.) out of version control.
* Add ``experiment compact``: packs an experiment database into a ``.7z`` archive of the same name next to it, leaving the database in place.
* Added a new dependency - ``py7zr``

0.4.2 (2026-09-09)
-------------------

* **Breaking:** the flattened answers exported by the experiment notebook now carry ``code``, ``model_name``, ``provider_name`` and ``profile_name`` ahead of the parsed values, so a row can be traced back to the combination that produced it. ``transform.flattened_only()`` adds them unconditionally; ``stats.value_counts_summary()`` leaves them out of the answer profile.
* Both analysis notebooks split their setup cell in three — folders, imports, then ``DB_FILE`` / ``SEARCHES`` alone with the prints, so the value a reader actually changes is easy to find.
* Add ``stats.answers_by_model()`` and ``plots.plot_answers_by_model()``: one answer column crosstabbed against provider and model, as a table and as a chart. Both are wired into ``analyse_experiment.ipynb`` — re-run ``analysis init --rewrite`` to pick them up.

0.4.1 (2026-09-09)
-------------------

* **Breaking:** experiment results drop ``usage_tokens`` for a ``prompt_tokens`` / ``completion_tokens`` / ``total_tokens`` split, the two new columns sitting before ``total_tokens``. The split is stored per row instead of being parsed back out of ``response_json``, and stays NULL when a provider does not report it. Opening a database written by an earlier version now aborts: either re-run ``experiment generate`` or convert it in place with ``scripts/migrate_usage_tokens.py``.
* **Breaking:** ``ProviderResponse`` carries ``prompt_tokens`` / ``completion_tokens`` / ``total_tokens`` in place of ``usage_tokens``, and ``CallerStats`` gains the same split next to its ``total_tokens``.
* Fix scripts used by the ``analysis`` CLI

0.4.0 (2026-09-09)
-------------------

* Add the ``analysis`` CLI category (aliases ``analyse`` / ``analyze``). ``analysis init`` scaffolds ``<project>/analysis/`` with two ready-to-run Jupyter notebooks — ``analyse_experiment.ipynb`` and ``analyse_searches.ipynb`` — and the ``transform`` / ``stats`` / ``plots`` modules they call. The notebooks hold no logic and import only those copies, never ``llmexer``, so the folder is self-contained; the answers parsed out of ``response_text`` are exported as CSV on their own and profiled (distinct values per column, plus a bar chart for the yes/no, countable and small-set ones), and the searches notebook analyses one search at a time. ``--rewrite`` restores the shipped versions, moving the replaced ones into ``analysis/.backup/`` first.
* ``llmexer.common``: add ``strip_code_fence`` (moved out of ``experiment_export``) and ``next_backup_name``, which now takes a ``suffix`` so non-CSV files can be backed up too.
* New optional ``analysis`` dependency group (``matplotlib``, ``seaborn``, ``ipykernel``, ``jupyterlab``); ``nbformat`` joins the runtime dependencies, so ``analysis init`` validates every notebook it writes.
* ``experiment try`` prints the prompt, completion and total token counts instead of a single ``Usage tokens`` row.

0.3.11 (2026-09-08)
-------------------

* ``experiment try``: ``--dry-run`` is now an option of the command itself (``-d``), next to the global flag.
* ``experiment try``: the rendered prompt is printed before the call, with a spinner while the provider answers.

0.3.10 (2026-09-04)
-------------------

* ``experiment stats``: the Models table gains a ``Provider`` column and is grouped by (model, provider), sorted by model then provider. A model served by several providers was previously merged into one row that belonged to neither.
* **Breaking:** ``ExperimentDAO.stats()`` now returns ``models`` as a list of per-(model, provider) aggregates carrying ``model_name`` and ``provider``, instead of a dict keyed by model name; ``providers`` and the totals are unchanged.
* Add `user-agent` name and version to the LLM calls
* Add ``experiment export``: render a generated experiment database as an HTML page next to it. Sortable columns, per-column filters, row counters, dark mode and a copy button on every cell. Exports ``provider``, ``model``, ``profile``, ``code``, ``response_text``, ``tokens``, ``status``, ``seconds``, ``timestamp`` and ``try`` for every row, run or not.

0.3.9 (2026-09-04)
-------------------

* ``experiment run``: add ``--parallel-calls`` to keep several LLM calls in flight at once, capped globally across providers. Results are still written one at a time. Defaults to ``1`` (sequential).

0.3.8 (2026-09-03)
-------------------

* Remove the legacy ``LLMRequestsMapper``: every provider now has its own class, sharing one call path through ``OpenAICompatibleProvider``.
* **Breaking:** a provider without a registered class is rejected up front, so custom ``PROVIDER_<NAME>_URL`` endpoints are no longer supported.
* ``experiment run``: ``openai``, ``vllm`` and ``gemini`` rows now record ``elapsed_seconds``, ``call_count`` and ``state``, and ``timestamp`` is UTC for every provider.
* ``experiment run``: a reply cut short at ``max_tokens`` is recorded as ``maxtokenreached`` on every provider, not just ``litellm``.
* Hyperparameters left blank in ``llm-params.csv`` are omitted from the request instead of sent as ``null``.

0.3.7 (2026-09-03)
-------------------

* **Breaking:** ``experiment run``: rename ``--id`` to ``--code``, matching the ``code`` column of the experiment table.
* Add ``experiment try``: render and run a single data row x prompt x profile combination and print the response, recording each try in the ``try_experiment_<provider>`` / ``try_param_<provider>`` tables.

0.3.6 (2026-09-02)
-------------------

* Add ``experiment update``: append combinations added to the input CSVs to an existing ``experiment_*.db``, keeping stored rows and their results.
* ``experiment run``: add ``--filter-model`` and ``--filter-profile``, matching the name in full and case-sensitively, next to the existing ``--filter-provider``.

0.3.5 (2026-09-02)
-------------------

* **Breaking:** ``experiment generate`` now stores hyperparameters in a separate ``params_<provider>`` table instead of repeating them on every experiment row. Databases from earlier versions must be regenerated.
* **Breaking:** ``llms-for-experiment.csv`` gains a ``profile_name`` column and is joined to ``llm-params.csv`` on ``provider``, ``model_name`` and ``profile_name``, which must be unique in each file. Existing projects must add the column.

0.3.4 (2026-09-01)
-------------------

* Add ``experiment map``: rebuild ``mapping.csv`` as the cross join of ``data.csv`` and the prompts selected with ``--prompt`` (all of ``prompts/`` when omitted), backing up any existing mapping first. Supports ``--dry-run``.
* ``experiment generate``: match ``llms-for-experiment.csv`` to ``llm-params.csv`` on **both** ``provider`` and ``model_name``. Previously only ``model_name`` was compared, so a profile written for another provider attached itself to a same-named model and its provider-specific parameters were silently dropped on insert. Values are stripped, compared case-sensitively.
* ``experiment generate``: warn when a model has no matching profile — that model is skipped and the remaining models still generate.

0.3.3 (2026-08-31)
-------------------

* Add the ``litellm`` LLM provider: vLLM models served behind a `LiteLLM <https://docs.litellm.ai/>`_ proxy, reached over the proxy's OpenAI-compatible endpoint. Configured with ``PROVIDER_LITELLM_URL`` and ``PROVIDER_LITELLM_KEY``; both are mandatory (the proxy always authenticates with an API token and has no sensible default URL), so ``experiment run`` aborts up front with a clear message instead of failing later with an opaque ``401``. Hyperparameters mirror the ``vllm`` ones: ``litellm_min_p`` and ``litellm_best_of``, alongside the common ``temperature`` / ``top_p`` / ``max_tokens``.
* Fix ``experiment init``: the ``openai`` and ``gemini`` example rows of ``llm-params.csv`` were each one field short, so ``openai_seed`` was parsed as ``vllm_best_of`` and ``gemini_thinking_level`` as ``openai_seed``.
* Keep provider API tokens out of ``ProviderAuth``'s ``repr``, so they are no longer printed by Typer's ``show_locals`` tracebacks or the log.
* **Breaking:** rename the experiment model roster ``llm-models.csv`` to ``llms-for-experiment.csv`` and reorder its columns to ``provider;model_name;notes`` (was ``name;provider;notes``). The model column is now called ``model_name`` in both input CSVs and in the generated tables, so ``experiment generate`` joins ``llms-for-experiment.csv`` and ``llm-params.csv`` on identically named columns. There is no fallback: existing projects must rename the file and reorder its columns, otherwise ``experiment generate`` reports the file as missing and ``experiment list`` reports the project as not initialised.

0.3.2 (2026-08-25)
-------------------

* Add ``search export``: render sanitized search result CSVs as HTML pages next to the CSV. Sortable columns, per-column filters, row counters, dark mode, clickable DOIs, copy buttons and ``more``/``less`` toggles. ``--file`` takes a search ID/YAML name, ``--csv-file`` a CSV filename.

0.3.1 (2026-08-16)
-------------------

* Fix working with path to files

0.3.0 (2026-08-16)
-------------------

* First publishing of the CLI as Package on PyPI

0.2.40 (2026-07-14)
-------------------

* ``search run``: cap the number of OpenAlex results processed per query (default ``5000``, overridable via the ``MAX_OPEN_ALEX_RESPONSES`` environment variable). When a query exceeds the cap, fetching stops at the cap and a message is printed explaining how to raise it.

0.2.39 (2026-07-14)
-------------------

* Tests: mock the OpenAlex API in ``test_search_pid`` and ``test_search_run_file`` so the search test suite runs offline and no longer hangs when ``OPENALEX_API_KEY`` is set.

0.2.38 (2026-07-09)
-------------------

* Add support of the OpenAlex as search engine.
* Impove CLI outputs during seach runs

0.2.37 (2026-07-06)
-------------------

* ``papers extract``: add ``--skip-if-md`` flag (pypdf only) — skips PDFs that already have a ``.md`` (markdown) extraction, so TXT is produced only for PDFs without markdown; skipped PDFs are reported under the ``Existing`` count

0.2.36 (2026-07-06)
-------------------

* ``search sync``: rename the ``--existing-only`` flag to ``--add-local-extra-pdfs`` and flip its default — sync now only updates rows already listed and does **not** append rows for unrelated PDFs in ``papers/`` unless ``--add-local-extra-pdfs`` is passed
* ``search sync``: ``--file`` is now optional. When omitted, every search in the project is synced (``--add-local-extra-pdfs`` is not applied in that mode, so no new rows are added)

0.2.35 (2026-07-06)
-------------------

* ``papers extract``: report four separate outcome counters instead of two — ``Extracted`` (green), ``Skipped`` (yellow, parsed but no text), ``Existing`` (blue, already extracted), and ``Error`` (red, extraction failed); per-file messages are colored to match

0.2.34 (2026-07-03)
-------------------

* ``search filter``: ``--file`` is now optional. When omitted, the given exclusion filters are applied to every search in the project (each search's ``__filtered.csv`` rewritten), and each applied filter for each search is recorded in ``searches/logs/filters-applied.log``

0.2.33 (2026-07-03)
-------------------

* ``search merge``: the merged CSVs (``<pid>__merged_results.csv`` / ``<pid>__merged_filtered.csv``) are now sorted by ``year`` descending (newest first) before being saved; rows with a missing/blank year are placed last

0.2.32 (2026-07-03)
-------------------

* ``search sync``: new ``--existing-only`` flag that checks only the files listed in existing rows and does not append new rows for PDFs found in ``papers/`` that are not already listed
* ``papers download --search-file``: the automatic post-download sync now runs in existing-only mode, so it updates ``pdf_downloaded`` for the downloaded rows without inventing new rows for unrelated PDFs sitting in ``papers/``

0.2.31 (2026-07-03)
-------------------

* ``papers download``: the ``Failed list saved to:`` message now shows the ``logs/`` subfolder location instead of just the bare filename
* ``papers download --search-file``: after all downloads finish, the search is automatically reconciled against the ``papers/`` folder (same as ``search sync`` — updates ``pdf_downloaded`` and picks up text/markdown companions and newly present PDFs), replacing the previous DOI-only ``pdf_downloaded`` update

0.2.30 (2026-07-03)
-------------------

* ``search filter`` reworked into a chainable **exclusion** filter: it reads the existing ``<id>__filtered.csv`` if present (else ``<id>__results.csv``) and rewrites ``<id>__filtered.csv``. Combinable criteria applied in order — ``--language`` / ``--source`` / ``--doi`` drop rows equal to the given value, ``--downloaded`` drops rows not yet downloaded. Was: a single keep-matching language filter
* Each applied filter is recorded to ``searches/logs/filters-applied.log`` (``<datetime> filter applied: <filter> ; input rows: <n>; output rows: <n>``)
* ``papers download`` now saves the ``<stem>_download_failed.csv`` into the ``searches/logs/`` subdirectory (was: directly in ``searches/``); ``search rename`` moves it accordingly

0.2.29 (2026-07-03)
-------------------

* Search files now use ``__`` as the delimiter between search id and role: ``<id>__results.csv``, ``<id>__filtered.csv``, ``<id>__results_raw.json`` (was single ``_``). Raw JSON responses are written to a ``searches/jsons/`` subdirectory. Affects ``search run`` / ``filter`` / ``sync`` / ``merge`` / ``list`` / ``rename``
* ``search merge``: ``duplicates_counter`` now holds the number of duplicate occurrences (one less than the number of searches a publication was found in; ``0`` for a single-search publication)

0.2.28 (2026-07-03)
-------------------

* Add ``search merge``: combine a project's search CSVs into two deduplicated files — ``<pid>__merged_results.csv`` (from ``*_results.csv``) and ``<pid>__merged_filtered.csv`` (from ``*_filtered.csv``). Publications are deduplicated by DOI (falling back to title). Each source search adds a ``0/1`` column named after its YAML id, plus a ``duplicates_counter`` column counting how many searches contained the publication. Guarded by ``--rewrite``; respects ``--dry-run``
* ``search stats``: when ``--file`` is omitted, fall back to the merged file(s) (``<pid>__merged_results.csv`` / ``<pid>__merged_filtered.csv``) if present

0.2.27 (2026-06-25)
-------------------

* ``experiment stats``: extend the per-model breakdown table with new columns — ``finished`` (successfully finished requests), ``open`` (pending/unrun requests), ``time total`` (elapsed time over the model's finished requests, formatted ``HH:MM:SS``), ``average time`` (mean elapsed per finished request, ``HH:MM:SS``), and ``tokens`` (summed over the model's finished requests); the request-count column (in both the Providers and Models tables) is renamed from ``Count`` to ``requests``
* ``ExperimentDAO.stats()`` now returns ``models`` as a per-model aggregate dict (``count`` / ``finished`` / ``open`` / ``tokens`` / ``elapsed_seconds``) instead of a flat name→count map; ``providers`` is unchanged

0.2.26 (2026-06-25)
-------------------

* ``experiment run`` now persists the **complete raw backend response** under a ``raw_response`` key in both the per-call ``experiment/responses/*.json`` files and the database ``response_json`` column, instead of only the response text and total token count; this captures all provider fields (e.g. ``finish_reason``, per-token ``usage``, and ollama extras such as ``eval_count`` / ``*_duration``)
* Applies to all providers: add ``serialize_response`` (``llmexer/base/llm_provider.py``) which dumps an OpenAI SDK response (``extra="allow"``, so provider-specific extras survive); ``LLMRunResult`` gains a ``raw`` field and ``Experiment`` gains a ``raw_response`` field carried into ``build_response_payload``

0.2.25 (2026-06-25)
-------------------

* Move the ``list`` command from the ``project`` group to the ``experiment`` group (now ``llmexer experiment list``); it still lists all projects with their initialization state and generated experiment databases, with ``--sort-by`` / ``--desc``
* ``experiment list`` now reports generated experiments as the SQLite databases (``experiment_*.db``) instead of the obsolete generated ``*.csv`` files; the listed databases are sorted, so the "example to run" hint points at the latest one
* ``README.md``: sync the ``experiment`` CLI group docs with the SQLite-backed workflow — ``generate`` writes ``experiment_<YYYYMMDD>_<NN>.db`` (one table per provider), ``run`` writes results back into that database in place (no separate ``*_results.csv``), and ``stats`` reports ``total`` / ``finished`` / ``running`` / ``errors``

0.2.24 (2026-06-25)
-------------------

* Reorder ``llm-params.csv`` identity columns so they lead with ``provider``, ``model_name``, ``profile_name`` (was ``profile_name``, ``model_name``, ``provider``)
* Rename the ``models.csv`` input config file to ``llm-models.csv`` (``experiment init`` template and ``experiment generate`` input)
* ``experiment init`` defaults: change the default model from ``llama3.3:latest`` to ``gemma4:31b`` and trim the ``llm-models.csv`` template to two models — ``gemma4:31b`` and ``phi4:14b``; the ``llm-params.csv`` example profiles now use ``gemma4:31b`` (``ollama-default``) and ``phi4:14b`` (``ollama-creative``)
* ``README.md``: describe the ``experiment generate`` cartesian product as ``data row × prompt × LLM models × LLM parameters``

0.2.23 (2026-06-25)
-------------------

* Add ``experiment copy-papers``: copy parsed papers (``.md``/``.txt``) from the project's ``papers/`` folder into ``experiment/data.csv`` as rows ``ID;filename;content`` with IDs ``P01``, ``P02``, … ordered alphabetically by filename (``.md`` preferred over ``.txt`` when both exist)
* Add ``experiment copy-search``: copy a search results CSV (``--file``, absolute or relative to ``searches/``) into ``experiment/data.csv`` as rows ``ID;Title;Abstract;doi;authors`` with IDs ``S01``, ``S02``, … preserving the source file's row order
* Both commands back up an existing ``data.csv`` to ``data_backup_<YYYYMMDD>_<NN>.csv`` before overwriting

0.2.22 (2026-06-25)
-------------------

* ``experiment run`` now skips rows already in the ``success`` state (no LLM call, result left untouched) and prints the skip to the console
* Rename ``CallerState.SUCCESS`` to ``CallerState.FINISHED`` (value ``"success"`` → ``"finished"``); the per-row ``state`` column now stores ``"finished"`` on success (the ``status`` column still uses ``"success"`` / ``"Error: …"``)
* ``experiment stats``: drop the ``pending`` metric and rename ``completed`` → ``finished``; metrics are now total, finished, running, errors, total_tokens (plus per-provider and per-model breakdowns)

0.2.21 (2026-06-25)
-------------------

* Refine the per-provider experiment-table schema introduced in 0.2.20: drop the duplicate ``param_model_name`` / ``param_provider`` columns, since ``model_name`` / ``provider_name`` already carry the model and provider
* Move the SHA-256 hash columns (``prompt_hash``, ``original_data_hash``) to the end of each provider table
* ``README.md``: add a hint that the generated experiment database (``experiment/experiment_*.db``) can be opened and edited with an external SQLite tool such as `DBeaver <https://dbeaver.io/>`_

0.2.20 (2026-06-24)
-------------------

* **Breaking:** store generated experiments and their results in a per-generation **SQLite database** (via SQLAlchemy) instead of CSV files; ``experiment generate`` now writes ``experiment/experiment_<YYYYMMDD>_<NN>.db`` (``<NN>`` is a zero-padded counter starting at ``01``). Input config (``models.csv``, ``data.csv``, ``mapping.csv``, ``llm-params.csv``, ``prompts/*.txt``) stays as CSV/text
* Use **one table per LLM provider** (e.g. ``experiment_ollama``, ``experiment_openai``), each holding only its own parameter columns plus the generated rows and their results (status, tokens, timestamps, and the call payload as ``response_json``)
* Add a data access layer ``llmexer/base/dao.py`` (``ExperimentDAO``) that isolates all database access; ``experiment run`` writes results back into the database in place and ``experiment stats`` aggregates across provider tables
* Add ``SQLAlchemy>=2.0.36`` as a dependency

0.2.19 (2026-06-24)
-------------------

* **Breaking:** rename the top-level container from "experiment" to "project". Artifacts now live under ``.projects/<PROJECT_ID>/`` (was ``.experiments/<EXPERIMENT_ID>/``); the CLI flag ``--eid`` becomes ``--pid`` and the env var ``EXPERIMENT_ID`` becomes ``PROJECT_ID`` across all commands
* Add a new ``project`` command group (alias ``proj``) that manages the project lifecycle — ``create``, ``list``, ``rename``, ``current`` — moved out of the ``experiment`` group
* The ``experiment`` group now contains the experiment setup & execution commands: ``init``, ``generate``, ``run``, ``stats`` (all operate on a project via ``--pid``)
* Rename internal symbols for consistency: ``EXPERIMENTS_PATH``→``PROJECTS_PATH``, ``get_proper_eid``→``get_proper_pid``, ``get_experiment_directory_path``→``get_project_directory_path`` (plus new ``get_experiment_subdir_path``), ``generate_experiment_id``→``generate_project_id``, ``settings.experiment_id``→``settings.project_id``, and exceptions ``Experiment{IDRequired,NotExists,AlreadyExists}Exception``→``Project{...}Exception``

0.2.18 (2026-06-14)
-------------------

* Consolidate experiment results into a single, stable file named after the generated input file: ``experiment run --file experiment_<NAME>.csv`` now writes ``experiment/experiment_<NAME>_results.csv`` next to it (no per-run timestamp) instead of a new ``experiment_<eid>_results_<TIMESTAMP>.csv`` on every run; each generated file therefore keeps just two CSVs — the original and its results (per-call JSON responses under ``experiment/responses/`` are unchanged)
* Persistence is owned by ``ExperimentsManager``: new ``results_path()`` (derives ``<stem>_results.csv`` from the loaded file, idempotent), ``merge_results(file)`` (copies result columns from an existing results file onto matching rows, keyed by ``ID``/``code``), and ``save_results(file)`` (writes the whole DataFrame to the single results file)
* ``experiment run`` now merges in place across runs: a ``--filter-provider`` or ``--id`` run updates only the rows it executed while preserving results from earlier runs, and always persists the full row set to the one results file
* Fix ``_get_generated_experiment_files`` so ``*_results.csv`` files are excluded from the ``experiment list`` "Experiments" column
* ``experiment stats`` auto-discovers the experiment's ``*_results.csv`` when ``--file`` is omitted (raising a clear error pointing to ``experiment run`` if none exists, or asking for ``--file`` when several exist); ``--file`` still overrides to inspect any CSV

0.2.17 (2026-06-14)
-------------------

* Add ``Experiment`` dataclass and ``ExperimentsManager`` mapper in ``llmexer/base/llm_manager.py``: ``Experiment`` represents a single generated-CSV combination (prompt, model, provider, params, plus result/provider-state fields) and serialises via ``to_json(file)`` (``indent=4``) and ``to_yaml(file)`` — both default to a filename derived from ``experiment_id`` when ``file`` is omitted; ``ExperimentsManager`` owns a generated ``experiment_*.csv`` as a pandas DataFrame with ``load(file)`` / ``unload(file)`` / ``sync(file)``, runs a single combination by id via ``run(id_experiment)`` (resolving the right provider and copying ``CallerState`` / ``CallerStats`` back into the row), and reports aggregate ``stats()`` (completed, running, errors, pending, total tokens, per-provider and per-model counts)
* Add ``experiment stats`` command: loads a generated ``experiment_*.csv`` (or a results CSV) and renders aggregate statistics as Rich tables (totals plus provider/model breakdowns)
* Add ``--id`` option to ``experiment run`` to execute only a single combination by its ``ID`` (or ``code``) instead of all rows; ``experiment run`` now delegates execution to ``ExperimentsManager``
* Refactor ``llmexer/base`` module layout: split the former ``llm.py`` into ``llm_core.py`` (the ``LLMRunResult`` result contract) and ``llm_provider.py`` (provider configuration ``URL_MAP`` / ``resolve_provider_config`` plus the ``LLMRequestsMapper`` and ``OllamaProvider`` implementations); the abstract ``LLMProviderBase`` and supporting types were renamed from ``provider.py`` to ``llm_provider.py``
* Add ``PyYAML`` as an explicit dependency (previously only transitive) to back ``Experiment.to_yaml``

0.2.16 (2026-05-10)
-------------------

* Add ``OllamaProvider`` in ``llmexer/base/llm.py`` as the first concrete ``LLMProviderBase`` implementation; translates CSV row parameters to ollama-specific OpenAI-compatible API calls (``num_ctx``, ``num_predict``, ``repeat_penalty`` via ``extra_body``), tracks per-call timing and cumulative stats, and manages lifecycle state transitions (``STARTED → RUNNING → SUCCESS/ERROR``); ``experiment run`` now routes ollama rows through ``OllamaProvider`` instead of ``LLMRequestsMapper``

0.2.15 (2026-05-10)
-------------------

* Add ``tokens_estimate`` column to ``experiment generate`` output: computed as ``len(rendered_prompt) // 4`` (1 token ≈ 4 characters); column appears between ``prompt`` and ``original_data`` in the 21-column output CSV
* Add ``LLMProviderBase`` abstract base class in ``llmexer/base/provider.py`` to define the shared contract for all future LLM provider implementations; introduces ``CallerState`` enum (``started``, ``running``, ``success``, ``error``), ``ProviderAuth`` (``api_key``, ``extra_headers``), ``ProviderRequest`` (``model``, ``prompt``, ``params``), ``ProviderResponse`` (``text``, ``usage_tokens``, ``raw``), and ``CallerStats`` (``call_count``, ``total_tokens``, ``elapsed_seconds``) dataclasses; base class exposes ``data``, ``session``, ``state``, ``stats``, ``auth``, and ``timeout`` fields plus three abstract methods: ``build_session()``, ``build_request()``, and ``execute()``

0.2.14 (2026-04-27)
-------------------

* Change the behaviour of the docling extraction - no it removes images from the mardown output


0.2.13 (2026-04-21)
-------------------

* Improve documentation in README.md
* Add an example how to run an experiment in CLI into the `experiment list` command

0.2.12 (2026-04-21)
-------------------
* Tiny refactor of the code by moving functions around for better readability

0.2.11 (2026-04-20)
-------------------

* Refactor: move utility functions from ``commands/papers.py`` to ``base/papers.py`` to separate CLI logic from reusable business logic
* Moved to ``base/papers.py``: ``extract_via_docling()``, ``download_pdf_from_url()``, ``resolve_unpaywall_pdf_url()``, ``get_first_author_last_name()``, ``make_structured_filename()``, ``PDFProcessor`` enum, ``DOCLING_TIMEOUT`` and ``UNPAYWALL_EMAIL`` constants
* Update ``commands/search.py`` to import ``get_first_author_last_name`` and ``make_structured_filename`` from ``base/papers.py``
* Add ``base/__init__.py`` to establish ``llmexer.base`` as a proper Python package

0.2.10 (2026-04-16)
-------------------

* Fix behaviour of creating folders when running the experiment

0.2.9 (2026-04-16)
-------------------

* Modify outputs of the `experiment run`, so it handles status updates better

0.2.8 (2026-04-16)
-------------------

* Normalise CLI command help text: all command docstrings now end with a period for consistency across ``search``, ``experiment``, ``papers``, and ``self`` command groups

0.2.7 (2026-04-16)
-------------------

* Add ``search rename`` command: renames a search ID and all its associated files (``<id>.yaml``, ``<id>_results.csv``, ``<id>_results_raw.json``, ``<id>_filtered.csv``, ``<id>_results_download_failed.csv``); accepts ``--old-id`` and ``--new-id``; raises ``LLMExerException`` if the source does not exist or the target already exists
* Add ``search list`` command: lists all YAML search configs in the experiment's ``searches/`` folder as a Rich table (columns: ``#``, ``Name``, ``Query``, ``Year``, ``Created``, ``Results``); prints a next-step hint below the table referencing the latest search file (e.g. ``llmexer search stats --file <latest>.yaml``)
* Improve ``search stats`` Stats Breakdown table colors: ``Count`` and ``%`` columns now inherit the color of their stat row (``bold green`` for ``existing``, ``bold red`` for ``missing``, ``magenta`` for Open Access / Entry Source / Language); default column color changed from fixed green/yellow to ``cyan``

0.2.6 (2026-04-16)
-------------------

* Enhance ``experiment list`` table styling: highlight the current experiment (when ``EXPERIMENT_ID`` is set) with bold yellow text and underline only on the counter (#); change ``Name`` and ``Created`` columns to cyan; rename ``Generated Files`` column to ``Experiments``; use space separator instead of comma for generated files list
* Fix test ``test_run_provider_key_falls_back_to_llm_api_key_env``: rename to ``test_run_provider_key_defaults_to_na_when_absent`` and update assertion to reflect the current implementation where ``api_key`` defaults to ``"na"`` when ``PROVIDER_<PROVIDER>_KEY`` is absent (the ``LLM_API_KEY`` fallback was removed)

0.2.5 (2026-04-15)
-------------------

* Remove ``papers rename`` stub command: the command had no implementation and is no longer exposed in the CLI, documentation, or tests

0.2.4 (2026-04-14)
-------------------

* Refactor: add ``cprint()`` utility function to ``configs.py``: always prints to the Rich console and additionally writes a plain-text entry to the log file when ``APP_LOG_LEVEL=DEBUG`` or ``--verbose`` is passed; accepts the same ``*args``/``**kwargs`` as ``console.print()`` plus an optional ``log_level`` parameter (default: ``"debug"``)
* Remove ``StreamHandler`` from the logger so that ``logger.*()`` calls write only to ``llmexer.log`` (no duplicate unformatted lines in the terminal)
* Replace all notification-style ``console.print()`` calls across ``experiment.py``, ``papers.py``, ``search.py``, ``self.py``, and ``cli.py`` with ``cprint()``; structural Rich ``Table`` and layout renders remain as ``console.print()``
* Fix ``test_experiment_generate.py``: update ``llm-params.csv`` fixtures in tests that used ``model-a``/``model-b``/``m`` model names to include matching param profile rows so the generate command produces output

0.2.3 (2026-04-13)
-------------------

* Fix mapping between LLM models and LLM params

0.2.2 (2026-04-13)
-------------------

* Add ``experiment run`` command: executes all prompt × LLM-parameter-profile combinations from ``experiment_YYYYMMDD-GUID.csv`` (produced by ``experiment generate``) and ``llm-params.csv``; writes a ``experiment_<ID>_results_<TIMESTAMP>.csv`` results file and one JSON response file per call under ``experiment/responses/``
* Extend ``experiment init`` to also create ``experiment/llm-params.csv`` with 12 columns (``profile_name``, ``model_name``, ``provider``, ``temperature``, ``top_p``, ``max_tokens``, ``context_window``, ``seed``, ``repeat_penalty``, ``min_p``, ``best_of``, ``thinking_level``) and five example profiles covering ``ollama``, ``openai``, ``vllm``, and ``gemini`` providers
* Results CSV columns are the union of the experiment CSV columns (``ID``, ``code``, ``prompt``, ``original_data``, ``model_name``, ``provider_name``, ``prompt_hash``, ``original_data_hash``), the params CSV columns (renamed ``param_model_name`` and ``param_provider`` to avoid collision), and four computed fields: ``response_text``, ``usage_tokens``, ``status``, ``timestamp``
* ``experiment run`` supports provider-specific parameter mapping via ``llmexer/llm.py``: ``ollama`` uses ``num_ctx``/``num_predict``/``repeat_penalty`` in ``extra_body``; ``vllm`` uses ``min_p``/``best_of``; ``gemini`` uses ``thinking_level``; ``openai`` uses ``max_completion_tokens``/``seed``; all providers share ``temperature`` and ``top_p``
* All LLM calls use the OpenAI Python SDK with provider-specific ``base_url`` values (``ollama``: ``localhost:11434/v1``, ``vllm``: ``localhost:8000/v1``, ``openai``: default, ``gemini``: Google endpoint); ``openai`` is a lazy optional dependency — a clear install hint is raised if absent
* ``experiment run`` supports ``--dry-run``, ``--file`` (override auto-detected prompt CSV), ``--output`` (override results file path), ``--filter-provider`` (only run rows for a specific provider)
* API key read from ``LLM_API_KEY`` or ``PROVIDER_<PROVIDER_UPPER>_KEY`` env vars; base URL overridable via ``PROVIDER_<PROVIDER_UPPER>_URL`` env vars (fall back to built-in defaults)
* Individual call failures are recorded as ``status="Error: ..."`` rows in the results CSV; the batch continues rather than aborting
* Extract LLM call logic into new ``llmexer/llm.py`` module (``LLMRunResult`` dataclass, ``LLMRequestsMapper`` class, ``URL_MAP``) to isolate the optional ``openai`` dependency from the rest of the CLI
* Rename provider-specific columns in ``llm-params.csv`` to carry an explicit provider prefix: ``context_window`` → ``ollama_context_window``, ``repeat_penalty`` → ``ollama_repeat_penalty``, ``seed`` → ``openai_seed``, ``min_p`` → ``vllm_min_p``, ``best_of`` → ``vllm_best_of``, ``thinking_level`` → ``gemini_thinking_level``; universal columns (``temperature``, ``top_p``, ``max_tokens``) unchanged
* Reorder ``llm-params.csv`` columns to group by provider: universal → ollama → vllm → openai → gemini
* ``experiment generate`` now performs the full cartesian product (data × prompts × models × parameter profiles) and embeds all 12 param columns directly into the output CSV, producing a self-contained 20-column file; ``experiment run`` no longer reads a separate ``llm-params.csv``
* ``code`` field extended to ``DATAID_PROMPTID_MODELNAME_PROFILENAME``

0.2.1 (2026-04-13)
-------------------

* Remove ``json_params`` column from ``experiment generate`` output; the ``notes`` field in ``models.csv`` is no longer parsed as JSON

0.2.0 (2026-04-10)
-------------------

* Add ``experiment init`` command: initialises an existing experiment with a standard folder structure (``experiment/``, ``experiment/prompts/``) and four template files — ``models.csv`` (name/provider/notes), ``data.csv`` (ID/Title/Abstract), ``mapping.csv`` (data_id/prompt_id), and ``prompts/prompt-01.txt`` (``{title}``/``{abstract}`` template)
* Raise ``LLMExerException`` when ``experiment init`` is called on an already-initialised experiment; raise ``ExperimentNotExistsException`` when the experiment folder does not exist
* Extract ``get_proper_eid()`` and ``get_experiment_directory_path()`` helpers into ``common.py`` to centralise ``--eid`` resolution and experiment-path validation across command modules
* Add ``experiment generate`` command: renders all (data row, prompt, model) combinations defined in ``experiment/`` into a single ``experiment_YYYYMMDD-GUID.csv`` output file; columns are ``ID``, ``code``, ``prompt``, ``original_data``, ``model_name``, ``provider_name``, ``prompt_hash``, ``original_data_hash``
* ``ID`` column is a 1-based integer counter; rows are sorted by model order as listed in ``models.csv`` (all data rows for the first model first, then all for the second, etc.)
* ``code`` field encodes the combination as ``DATAID_PROMPTID_MODELNAME`` for easy cross-referencing
* ``prompt_hash`` and ``original_data_hash`` are SHA-256 hex digests of the rendered prompt and the serialised original data row respectively
* ``experiment generate`` supports ``--dry-run``: prints the row count and output path without writing the file; skips missing ``data_id`` or prompt file entries with a warning instead of failing
* Switch prompt template syntax from Python single-brace ``{title}`` to Jinja2 double-brace ``{{title}}`` in ``experiment init`` scaffold and all template rendering
* Extend ``experiment init`` default ``models.csv`` template with four pre-filled models: ``llama3.3:latest``, ``phi4:14b``, ``gemma3:12b``, ``gemma3:27b`` (all provider ``ollama``)
* Extend ``experiment init`` default ``mapping.csv`` template with two example rows: ``D01;prompt01`` and ``D02;prompt01``


0.1.20 (2026-04-10)
-------------------

* Add a ``Total: papers`` row at the top of the ``Stats Breakdown`` table in ``search stats``, showing the total paper count and ``100%``
* Extract first-author last-name logic from ``search run`` into a standalone ``_get_first_author_last_name`` helper in ``papers.py``, co-located with ``_make_structured_filename``

0.1.19 (2026-04-10)
-------------------

* Extend ``Stats Breakdown`` table in ``search stats`` with three new sections: per-value ``Entry Source`` counts, ``TXT existing/missing`` counts, and ``Markdown existing/missing`` counts
* Rename ``Publications per Year`` table to ``Papers by Year``; narrow Year and Count columns using ``min_width`` instead of padded column name strings
* Stack results and filtered stats tables vertically (results on top, filtered below) instead of side by side; filtered section is omitted when no filtered CSV exists
* Change ``Downloaded`` rows in ``Stats Breakdown`` to ``PDF: existing/missing`` pattern, matching TXT and Markdown
* Add ``search sync`` command: reconciles ``<ID>_results.csv`` (and ``<ID>_filtered.csv`` if present) against the experiment's ``papers/`` folder
* Sync sets ``pdf_downloaded=True`` for rows whose ``pdf_filename`` is found in ``papers/``, fills ``txt_filename`` when a matching ``.txt`` file exists, and fills ``markdown_filename`` when a matching ``.md`` file exists
* Appends new rows for PDFs in ``papers/`` not listed in the CSV; new rows have ``entry_source="manually added"``, ``pdf_downloaded=True``, and ``txt_filename``/``markdown_filename`` set if the companion files exist; all other fields are left blank
* Respects ``--dry-run``: prints what would be written without modifying any files

0.1.18 (2026-04-10)
-------------------

* Rename ``desired_filename`` column to ``pdf_filename`` in search CSV output, papers download failed CSV, and all related code
* Rename ``downloaded`` column to ``pdf_downloaded`` in search CSV output, papers download failed CSV, and all related code
* Add ``entry_source``, ``txt_filename``, and ``markdown_filename`` columns to search CSV output; ``entry_source`` is set to ``Semantic Scholar`` at search time, the other two are left blank
* Print ``Query saved to: <yaml_filename>`` notification in ``search run`` when ``--query`` is passed, before the search begins

0.1.17 (2026-04-09)
-------------------

* Change ``_detect_language`` to detect title and abstract separately; returns ``"unclear"`` when they disagree, when text is missing, or when detection fails (replaces ``"unknown"``)
* Replace ``Open Access Breakdown`` table in ``search stats`` with a ``Stats Breakdown`` table combining: open access (True only), per-language counts, and downloaded (True only)
* Colour ``Stats Breakdown`` "Stat" column so label text is white and the parameter value (e.g. ``True``, ``en``, ``unclear``) is magenta

0.1.16 (2026-04-09)
-------------------

* Add ``desired_filename`` and ``downloaded`` columns to ``_results.csv``; ``desired_filename`` is pre-computed using ``_make_structured_filename`` at search time, ``downloaded`` is initialised to ``False``
* Rename ``s2_paper_id`` column to ``sem_scholar_paper_id``
* Request additional Semantic Scholar fields: ``referenceCount``, ``citationCount``, ``fieldsOfStudy``, ``citationStyles``, ``publicationTypes``; all five are stored in ``_results_raw.json``
* Fileds ``referenceCount`` and ``citationCount`` are added as CSV columns
* Update ``papers download --search-file`` to read ``desired_filename`` from the CSV instead of recomputing it, and to write ``downloaded=True`` back to ``_results.csv`` for each successfully downloaded paper
* Fix name collision: rename CLI command function ``filter`` to ``filter_results``
* Change ``_make_structured_filename`` output format from ``YEAR_TITLE_DOI.pdf`` to ``YEAR_AUTHOR_TITLE_DOI.pdf``. Title and DOI are lowercased (title is truncated to 60 characters)

0.1.15 (2026-04-09)
-------------------

* Add ``self user-agent`` command to print the HTTP User-Agent string used by llmexer for API requests (example: llmexer/<version> (python-request/<version>))

0.1.14 (2026-04-09)
-------------------

* Add ``self`` command group with two subcommands: ``self version`` (prints the current package version)
* ``self envs`` (displays llmexer-relevant environment variables as a Rich table)

0.1.13 (2026-04-09)
-------------------

* Add ``search filter`` command: filters ``<ID>_results.csv`` by ``--language`` (default: ``en``) and saves matching rows to ``<ID>_filtered.csv``; prints total, filtered-out, and remaining counts on separate lines
* Modify ``search stats`` to respect filtered CSV

0.1.12 (2026-04-09)
-------------------

* Add ``--rewrite`` flag to ``papers extract`` (default: ``False``) to force re-extraction of already-extracted files; without it, papers with an existing ``.txt`` or ``.md`` file are skipped
* Add ``language`` column to search CSV output, detected offline from title + abstract using ``langdetect`` (ISO code, e.g. ``en``; falls back to ``unknown`` when text is empty or detection fails)
* Rename all search-related files to use a consistent ``<ID>``-only naming scheme (no ``search_`` prefix): ``<ID>.yaml``, ``<ID>_results_raw.json``, ``<ID>_results.csv``
* Rename ``--force-overwrite`` to ``--rewrite`` in ``search run`` for consistency
* Rename failed-downloads CSV from ``<stem>_failed.csv`` to ``<stem>_download_failed.csv``; add ``desired_filename`` and ``downloaded`` (always ``False``) columns

0.1.11 (2026-04-08)
-------------------

* Add ``--processor`` option to ``papers extract`` with ``pypdf`` (default, saves ``.txt``) and ``docling`` (saves ``.md``) backends
* Add docling backend support: uploads PDFs to a remote docling-serve instance via HTTP Basic Auth; reads ``DOCLING_URL`` (default ``http://localhost:5001/``), ``DOCLING_USER``, and ``DOCLING_PASSWORD`` from ``.env``
* Add ``--docling-url``, ``--docling-user``, ``--docling-password`` options to ``papers extract`` to override ``.env`` values at runtime
* Add per-file spinner to ``papers extract`` to indicate progress during extraction

0.1.10 (2026-04-02)
-------------------

* Add ``papers download`` command with ``--doi`` (repeatable) and ``--email`` / ``UNPAYWALL_EMAIL`` env var support for Unpaywall API
* Add ``--search-file`` option to ``papers download`` to read DOIs from a search result CSV (``searches/<FILE>``) and download all papers by DOI via Unpaywall
* Rename downloaded PDFs from ``--search-file`` using structured ``YEAR_TITLE_DOI.pdf`` scheme
* Save a ``<search_file_stem>_download_failed.csv`` (columns: ``doi``, ``url``, ``title``, ``desired_filename``, ``downloaded``) next to the source CSV when any downloads fail or are skipped
* Extract ``_download_pdf_from_url`` helper (shared by ``add --url`` and ``download``) supporting both ``fallback_name`` and ``forced_name`` filename modes

0.1.9 (2026-04-02)
------------------

* Rename ``search new`` subcommand to ``search create`` for consistency

0.1.8 (2026-04-02)
------------------

* Add `stats` command to `search` category to display statistics for a completed search result CSV
* Add `year` field (publication year) as the first column in search result CSV and raw JSON output
* `stats` reads `<SEARCH_ID>_results.csv`, displays two tables side-by-side: publications per year (descending) and open access breakdown
* Both tables include a `%` column (percentage of total, rounded to 1 decimal) computed in pandas
* Extract `read_search_params()` helper to reuse YAML loading and `search_id` derivation across `run` and `stats`
* Replace plain `print_search_header()` prints with a borderless Rich table for cleaner aligned output
* Tables rendered side-by-side in an invisible Rich grid with equal widths (`expand=True`, `ratio=1`)

0.1.7 (2026-04-02)
------------------

* Implement Semantic Scholar bulk search API in `search run` using direct HTTP requests (replaces `semanticscholar` SDK)
* Add `--batch` parameter to `search run` to control the number of papers fetched per API request (default: 1000)
* Change `--limit` parameter default from 100 to unlimited (`None`)
* Add `--force-overwrite` flag to `search run` to allow overwriting existing result files
* Save raw API response as `<SEARCH_ID>_results_raw.json` and flattened results as `<SEARCH_ID>_results.csv` (semicolon-separated) in the experiment's `searches/` directory
* Raise `SearchResultsAlreadyExistException` if result files already exist and `--force-overwrite` is not set
* Add `SearchResultsAlreadyExistException` exception class
* Fix `search run --file` to correctly derive search ID from the YAML filename and support absolute file paths
* Fix tests for `search run`, `papers extract`, `search eid`, `search new`
* Remove dependency: `semanticscholar`

0.1.6 (2026-04-02)
------------------

* Add `extract` command to `papers` category to extract full text from PDFs and save as `.txt` and `.md` files
* Use `pypdf` (transitive dependency) for PDF text extraction
* Respect `--dry-run` flag; skip unreadable PDFs with a warning instead of failing
* Add `PaperExtractException` exception class
* Add tests for `papers extract` command

0.1.5 (2026-04-02)
------------------

* Add `add` command to `papers` category to add PDF papers to an experiment's `papers/` subdirectory
* Support `--file` parameter to copy a single PDF file
* Support `--directory` parameter to recursively copy all PDFs from a directory
* Support `--url` parameter to download a PDF from a URL
* Raise `UnexpectedCLIParamsException` if more than one input source is provided
* Raise `PaperAlreadyExistsException` if a PDF with the same name already exists
* Add `requests` as a dependency for URL downloading
* Fix tests

0.1.4 (2026-04-01)
------------------

* Update `search` and `papers` commands to use current experiment ID as default for `--eid` parameter
* Rename `search` command to `run` in the `search` category
* Add `new` command to `search` category to create search configuration YAML files
* Update `run` command to accept `--file` parameter for loading search parameters from YAML files
* Implement Semantic Scholar API integration for paper search
* Export search results to CSV with fields: DOI, TITLE, AUTHORS, ABSTRACT, IsOpenAccess, Year, PaperId

0.1.3 (2026-04-01)
------------------

* Add categories such as `papers` and `search` to the CLI interface
* Add `rename` command to rename existing experiments with validation
* Add `current` command to `experiment` category to display the current experiment ID
* Add `EXPERIMENT_ID` loading from `.env` file on startup
* Add further tests

0.1.2 (2026-03-30)
------------------

* Modify command that crates experiments, so it would accept custom ID
* Add command to `list` experiments
* Add tests

0.1.1 (2026-03-30)
------------------

* Add command to create experiment folder under ID


0.1.0 (2026-03-27)
------------------

* First release of the basic CLI on Github
