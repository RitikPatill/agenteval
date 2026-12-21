"""Markdown report generator for AgentEval."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from agenteval.models import EvalResult


def generate_report(
    results: list[EvalResult],
    output_path: Path | None = None,
) -> Path:
    """Write eval_report_<YYYYMMDD_HHMMSS>.md (or output_path if given).

    Returns the Path written.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if output_path is None:
        output_path = Path(f"eval_report_{timestamp}.md")

    total = len(results)
    passed_count = sum(1 for r in results if r.passed)
    mean_score = sum(r.score for r in results) / total if total else 0.0
    pass_pct = round(100 * passed_count / total) if total else 0

    lines: list[str] = []

    lines.append(f"# AgentEval Report — {timestamp}")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append("| Task | Score | Passed | Backend | Tags |")
    lines.append("|------|-------|--------|---------|------|")
    for r in results:
        tags_str = ", ".join(r.tags) if r.tags else "—"
        passed_str = "✓" if r.passed else "✗"
        lines.append(f"| {r.task_id} | {r.score}/5 | {passed_str} | {r.backend} | {tags_str} |")
    lines.append("")
    lines.append(f"Pass rate: {passed_count}/{total} ({pass_pct}%)  |  Mean score: {mean_score:.2f}")
    lines.append("")
    lines.append("## Results")
    lines.append("")

    for r in results:
        lines.append(f"### {r.task_id}")
        lines.append("")
        lines.append(f"**Score:** {r.score}/5 — {r.reason}")
        lines.append("")

        # Last 3 turns as transcript excerpt
        excerpt_turns = r.transcript.turns[-3:]
        if excerpt_turns:
            lines.append("**Transcript excerpt** (last 3 turns):")
            lines.append("")
            for turn in excerpt_turns:
                if turn.tool_name:
                    lines.append(f"> tool({turn.tool_name}): {turn.content}")
                else:
                    lines.append(f"> {turn.role}: {turn.content}")
            lines.append("")

    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path
