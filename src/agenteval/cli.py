"""Typer CLI for AgentEval."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import typer

app = typer.Typer(help="AgentEval — local LLM eval harness")


@app.command()
def run(
    tasks_dir: Path = typer.Argument(..., help="Directory of YAML task files"),
    backend: str = typer.Option("anthropic", help="Agent backend: anthropic or openai"),
    judge_backend: str = typer.Option("anthropic", help="Judge backend: anthropic or openai"),
    save: Path = typer.Option(None, help="Write results JSON to this path"),
) -> None:
    """Run all tasks and show live dashboard."""
    from agenteval.dashboard import run_suite
    from agenteval.judge import EvalJudge
    from agenteval.loader import load_tasks
    from agenteval.runner import AgentRunner

    tasks = load_tasks(tasks_dir)
    # Override backend if specified
    for task in tasks:
        if backend:
            task.backend = backend  # type: ignore[assignment]

    judge = EvalJudge(backend=judge_backend)
    results = run_suite(tasks, AgentRunner, judge)

    # Serialise results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = save if save is not None else Path(f"results_{timestamp}.json")
    out_path.write_text(
        json.dumps([r.model_dump(mode="json") for r in results], indent=2),
        encoding="utf-8",
    )
    typer.echo(f"\nResults saved to {out_path}")


@app.command()
def report(
    results_file: Path = typer.Argument(..., help="JSON file from a previous run"),
    output: Path = typer.Option(None, help="Output .md path (default: eval_report_<timestamp>.md)"),
) -> None:
    """Generate a Markdown report from saved results."""
    from agenteval.models import EvalResult
    from agenteval.report import generate_report

    data = json.loads(results_file.read_text(encoding="utf-8"))
    results = [EvalResult.model_validate(d) for d in data]
    out_path = generate_report(results, output_path=output)
    typer.echo(f"Report written to {out_path}")
