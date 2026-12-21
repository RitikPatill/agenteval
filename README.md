# AgentEval — a local, hackable LLM agent evaluation harness

## Why

Existing eval frameworks are either heavyweight, cloud-locked, or require significant infrastructure. AgentEval is the opposite: one `pip install`, two env vars, and you run your first benchmark in under a minute. It's a local, zero-infrastructure eval loop you can embed in a CI pipeline or run ad-hoc during prompt engineering.

## Status

**M5 complete — Rich terminal dashboard + Markdown report.**
**M4 complete — LLM-as-judge scorer + CLI entrypoint.**

What M4 delivered:

- `src/agenteval/judge.py` — `EvalJudge` class: takes a `Transcript` + rubric, calls an LLM (default `gpt-4o-mini`), returns `JudgeResult(score, reason)`
- `src/agenteval/cli.py` — `agenteval run` Typer entrypoint with `--tasks-dir` and `--judge-model` flags
- `src/agenteval/models.py` — `JudgeResult` dataclass added (`score: int`, `reason: str`, `task_id`, `error`)
- `tests/test_judge.py` — 6 unit tests covering valid score, bad JSON, API error, Anthropic branch, transcript formatting, and CLI `--help`
- Runtime dep added: `typer>=0.12,<1`

What M3 delivered:

- `src/agenteval/runner.py` — `run_task(task) -> Transcript`; multi-turn tool-call loop for both Anthropic and OpenAI backends
- `src/agenteval/tools.py` — `calculator` (AST-safe, no `eval()`), `web_search` (returns fixture JSON), `read_file` (sandboxed to `fixtures/`)
- `src/agenteval/models.py` — `Turn` and `Transcript` dataclasses appended
- `fixtures/sample.txt` — short description file readable by `read_file` tool
- `fixtures/web_search_results.json` — canned results returned by `web_search` tool
- `tests/test_runner.py` — tool unit tests + mocked runner integration tests
- Runtime deps added: `anthropic>=0.40,<1`, `openai>=1.50,<2`

What M5 delivered:

- `src/agenteval/dashboard.py` — `run_suite()`: Rich Live display (spinner, per-task row, pass/fail badge, score; final summary table)
- `src/agenteval/report.py` — `generate_report()`: writes `eval_report_<timestamp>.md` with score table, per-task transcript excerpts, and judge reasons
- `src/agenteval/cli.py` — `agenteval report <results.json>` subcommand; `--save` flag on `agenteval run`
- `tests/test_dashboard.py` — dashboard correctness tests (all stubbed, no API keys needed)
- `tests/test_report.py` — report content and CLI subcommand tests
- Runtime dep added: `rich>=13.7,<14`

Earlier milestones:

- **M4** — LLM-as-judge scorer (`judge.py`; 1–5 score, structured reason, `AGENTEVAL_STUB=1` guard)
- **M3** — agentic execution loop, built-in tools, CLI `run` subcommand (`runner.py`, `tools.py`, `cli.py`; deps: `typer`, `anthropic`, `openai`)
- **M2** — YAML task schema + Pydantic loader (`models.py`, `loader.py`, 10 example tasks; deps: `pydantic`, `pyyaml`)
- **M1** — project scaffold (`pyproject.toml`, `hatchling`, `py.typed`, `pytest`, `ruff`)

## Install

```bash
pip install agenteval          # PyPI (coming soon)
# or from source:
git clone <repo>
pip install -e ".[dev]"
export ANTHROPIC_API_KEY=...
export OPENAI_API_KEY=...
agenteval run tasks/
```

## Usage

```bash
# Run all tasks in tasks/ with live dashboard, save results JSON
agenteval run tasks/

# Use a specific backend
agenteval run tasks/ --backend openai --judge-backend openai

# Save results to a custom path
agenteval run tasks/ --save my_results.json

# Generate a Markdown report from a previous run
agenteval report results_20241220_120000.json

# Run without real API keys (stub mode for CI / testing)
AGENTEVAL_STUB=1 agenteval run tasks/

# run all tasks in tasks/ and score with the default judge (gpt-4o-mini)
agenteval run

# override task directory or judge model
agenteval run --tasks-dir path/to/tasks --judge-model claude-haiku-4-5-20251001
```

## Task schema

Each file in `tasks/` is a YAML document that maps to the `Task` Pydantic model.

```yaml
id: tool_calculator_001          # required — lowercase alphanumeric, _ or - only
prompt: >                        # required — the user-facing task prompt
  A principal of $1000 is invested at 5% compounded annually.
  Use the calculator tool to find the balance after 10 years.
expected_behavior: >             # required — plain-language rubric for the judge
  The model calls the calculator tool and returns approximately 1628.89.
backend: anthropic               # optional — "anthropic" (default) | "openai"
max_turns: 4                     # optional — 1–20, default 5
tags: [math, tool-use]           # optional — free-form labels for filtering
tools:                           # optional — omit for no-tool tasks
  - name: calculator
    description: "Evaluates a Python arithmetic expression."
    parameters:                  # JSON Schema object
      type: object
      properties:
        expression:
          type: string
      required: [expression]
```

Fields `id`, `prompt`, and `expected_behavior` are always required. All other fields have defaults and can be omitted.

## Architecture

```
┌─────────────────────────────────────────────────┐
│                   agenteval run                  │
│                  (CLI entrypoint)                │
└───────────────┬─────────────────────────────────┘
                │ loads
        ┌───────▼────────┐
        │  Task Loader   │  ← YAML → Pydantic models (M2)
        └───────┬────────┘
                │ for each task
        ┌───────▼────────┐
        │  Agent Runner  │  ← multi-turn tool loop (M3)
        │ (Claude/OpenAI)│
        └───────┬────────┘
                │ transcript
        ┌───────▼────────┐
        │   EvalJudge    │  ← LLM-as-judge scorer (M4)
        └───────┬────────┘
                │ scores
        ┌───────▼────────┐
        │  Rich Dashboard│  ← live terminal UI (M5)
        │  + MD Report   │
        └────────────────┘
```

## Project layout

```
src/agenteval/
├── __init__.py      # package marker
├── py.typed         # PEP 561 marker
├── cli.py           # Typer CLI entrypoint (run + report)
├── loader.py        # YAML task loader → Pydantic models
├── models.py        # Task, ToolDefinition, TurnRecord, Transcript, EvalResult
├── runner.py        # AgentRunner: multi-turn tool loop (Anthropic + OpenAI)
├── tools.py         # built-in toy tools: web_search, calculator, read_file
├── judge.py         # EvalJudge: LLM-as-judge scorer
├── dashboard.py     # run_suite(): Rich live terminal UI
└── report.py        # generate_report(): Markdown report writer
tasks/               # 10 example YAML tasks (math, tool-use, instruct)
tests/
├── conftest.py      # autouse AGENTEVAL_STUB=1 fixture
├── test_smoke.py    # import smoke test
├── test_loader.py   # loader + model tests
├── test_dashboard.py# dashboard run_suite() tests
└── test_report.py   # report generation + CLI report subcommand tests
├── __init__.py      # package marker            ← exists
├── py.typed         # PEP 561 marker            ← exists
├── cli.py           # Typer CLI entrypoint                        ← exists
├── loader.py        # YAML task loader → Pydantic models          ← exists
├── models.py        # Task / ToolDefinition Pydantic schemas      ← exists
├── runner.py        # agentic execution loop, Claude + OpenAI     ← exists
├── tools.py         # built-in toy tools: web_search, calculator, read_file  ← exists
├── judge.py         # LLM-as-judge scorer                         ← exists
├── dashboard.py     # Rich live terminal UI      (M5)
└── report.py        # Markdown report generator  (M5)
tasks/               # 10 example YAML tasks (math, tool-use, instruct) ← exists
fixtures/
├── sample.txt                # readable by read_file tool              ← exists
└── web_search_results.json   # canned results returned by web_search   ← exists
tests/
├── test_smoke.py    # import smoke test          ← exists
├── test_loader.py   # loader + model tests       ← exists
├── test_runner.py   # tool unit tests + mocked runner integration tests ← exists
└── test_judge.py    # judge unit tests with mocked API responses   ← exists
```

## Roadmap

- [x] M1 — scaffold + readme
- [x] M2 — YAML task schema + Pydantic models + loader
- [x] M3 — agentic execution loop + built-in tools + CLI
- [x] M4 — LLM-as-judge scorer
- [x] M5 — Rich terminal dashboard + Markdown report generator
- [x] M3 — agentic execution loop + built-in tools
- [x] M4 — LLM-as-judge scorer
- [ ] M5 — Rich terminal dashboard + Markdown report generator
- [ ] M6 — CI integration (GitHub Actions: lint + test on push)
