from __future__ import annotations

from pathlib import Path

import typer

from agenteval.judge import EvalJudge
from agenteval.loader import load_tasks
from agenteval.runner import run_task

app = typer.Typer()


@app.command()
def run(
    tasks_dir: Path = typer.Option(Path("tasks"), help="Directory of YAML task files"),
    judge_model: str = typer.Option("gpt-4o-mini", help="Model used for LLM-as-judge scoring"),
) -> None:
    """Run all tasks and score with LLM-as-judge."""
    tasks = load_tasks(tasks_dir)
    judge = EvalJudge(judge_model=judge_model)
    for task in tasks:
        transcript = run_task(task)
        result = judge.judge(transcript, task.expected_behavior)
        typer.echo(f"{task.id}: {result.score}/5 — {result.reason}")
