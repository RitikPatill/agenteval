"""Rich live terminal dashboard for AgentEval."""
from __future__ import annotations

import time
from typing import TYPE_CHECKING

from rich.console import Console
from rich.layout import Layout
from rich.live import Live
from rich.progress import BarColumn, Progress, SpinnerColumn, TaskProgressColumn, TextColumn
from rich.table import Table
from rich.text import Text

from agenteval.models import EvalResult, Task, Transcript

if TYPE_CHECKING:
    from agenteval.judge import EvalJudge
    from agenteval.runner import AgentRunner


def _score_color(score: int) -> str:
    if score <= 2:
        return "red"
    if score == 3:
        return "yellow"
    return "green"


def _pass_badge(passed: bool) -> Text:
    if passed:
        return Text("PASS", style="bold green")
    return Text("FAIL", style="bold red")


def _make_results_table(results: list[EvalResult]) -> Table:
    table = Table(title="Task Results", show_lines=True)
    table.add_column("Task ID", style="cyan", no_wrap=True)
    table.add_column("Backend", style="dim")
    table.add_column("Tags", style="dim")
    table.add_column("Score", justify="center")
    table.add_column("Pass/Fail", justify="center")
    table.add_column("Reason")

    for r in results:
        color = _score_color(r.score)
        score_text = Text(str(r.score), style=f"bold {color}")
        reason_trunc = r.reason[:60] + "…" if len(r.reason) > 60 else r.reason
        table.add_row(
            r.task_id,
            r.backend,
            ", ".join(r.tags) if r.tags else "—",
            score_text,
            _pass_badge(r.passed),
            reason_trunc,
        )
    return table


def run_suite(
    tasks: list[Task],
    runner_cls: type[AgentRunner],
    judge: EvalJudge,
) -> list[EvalResult]:
    """Run all tasks through runner_cls + judge with a live Rich dashboard.

    Returns list of EvalResult, one per task.
    """
    results: list[EvalResult] = []
    console = Console()

    progress = Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
        transient=False,
    )
    overall = progress.add_task("[bold]Running tasks…", total=len(tasks))

    live_table = Table(title="Live Results", show_lines=True)
    live_table.add_column("Task ID", style="cyan", no_wrap=True)
    live_table.add_column("Backend", style="dim")
    live_table.add_column("Score", justify="center")
    live_table.add_column("Pass/Fail", justify="center")
    live_table.add_column("Reason")

    layout = Layout()
    layout.split_column(
        Layout(progress, name="progress", size=3),
        Layout(live_table, name="table"),
    )

    with Live(layout, console=console, refresh_per_second=10):
        for task in tasks:
            progress.update(overall, description=f"[bold]Running [cyan]{task.id}[/cyan]…")

            t0 = time.perf_counter()
            transcript: Transcript = runner_cls(task).run()
            score, reason = judge.score(transcript, task.expected_behavior)
            elapsed = time.perf_counter() - t0

            passed = score >= 3
            result = EvalResult(
                task_id=task.id,
                backend=task.backend,
                tags=task.tags,
                score=score,
                reason=reason,
                passed=passed,
                transcript=transcript,
                duration_seconds=elapsed,
            )
            results.append(result)

            color = _score_color(score)
            reason_trunc = reason[:60] + "…" if len(reason) > 60 else reason
            live_table.add_row(
                task.id,
                task.backend,
                Text(str(score), style=f"bold {color}"),
                _pass_badge(passed),
                reason_trunc,
            )

            progress.advance(overall)

        progress.update(overall, description="[bold green]All tasks complete.")

    # Print final summary table after Live closes
    total = len(results)
    passed_count = sum(1 for r in results if r.passed)
    mean_score = sum(r.score for r in results) / total if total else 0.0
    total_time = sum(r.duration_seconds for r in results)

    summary = Table(title="[bold]Evaluation Summary", show_header=True)
    summary.add_column("Metric", style="bold")
    summary.add_column("Value")
    summary.add_row("Tasks run", str(total))
    summary.add_row("Passed", f"{passed_count}/{total} ({100*passed_count//total if total else 0}%)")
    summary.add_row("Mean score", f"{mean_score:.2f}/5")
    summary.add_row("Total time", f"{total_time:.1f}s")
    console.print(summary)

    return results
