# AgentEval — a local, hackable LLM agent evaluation harness

## Why

Existing eval frameworks are either heavyweight, cloud-locked, or require significant infrastructure. AgentEval is the opposite: one `pip install`, two env vars, and you run your first benchmark in under a minute. It's a local, zero-infrastructure eval loop you can embed in a CI pipeline or run ad-hoc during prompt engineering.

## Status

**M1 complete — scaffold only. Nothing executes yet.**

What M1 delivered:

- `src/` layout with `hatchling` build backend (`pyproject.toml`, Python ≥ 3.11)
- Package stub: `src/agenteval/__init__.py` + `py.typed` (PEP 561 compliant)
- `tasks/` directory stub for YAML task definitions (populated in M6)
- `tests/` directory with import smoke test (`tests/test_smoke.py`)
- MIT license
- Dev tooling pinned: `pytest>=8.0`, `ruff>=0.4`

## Install

```bash
pip install agenteval          # PyPI (coming soon)
# or from source:
git clone <repo>
pip install -e ".[dev]"
export ANTHROPIC_API_KEY=...
export OPENAI_API_KEY=...
agenteval run tasks/example_suite.yaml
```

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

Files without a milestone annotation exist now. All others are planned stubs.

```
src/agenteval/
├── __init__.py      # package marker            ← exists
├── py.typed         # PEP 561 marker            ← exists
├── cli.py           # Typer CLI entrypoint       (M3)
├── loader.py        # YAML task loader → Pydantic models (M2)
├── models.py        # Task / RunResult / Score Pydantic schemas (M2)
├── runner.py        # agentic execution loop, Claude + OpenAI (M3)
├── tools.py         # built-in toy tools: web_search, calculator, read_file (M3)
├── judge.py         # LLM-as-judge scorer        (M4)
├── dashboard.py     # Rich live terminal UI      (M5)
└── report.py        # Markdown report generator  (M5)
tasks/               # YAML task suite definitions (populated M6) ← dir exists
tests/
└── test_smoke.py    # import smoke test          ← exists
```

## Roadmap

- [x] M1 — scaffold + readme
- [ ] M2 — YAML task schema + Pydantic models + loader
- [ ] M3 — agentic execution loop + built-in tools + CLI
- [ ] M4 — LLM-as-judge scorer
- [ ] M5 — Rich terminal dashboard + Markdown report generator
- [ ] M6 — example task suite (10 tasks) + CI integration
