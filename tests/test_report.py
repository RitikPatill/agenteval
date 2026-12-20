"""Tests for report.generate_report() and the CLI report subcommand."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from agenteval.cli import app
from agenteval.models import EvalResult, Transcript, TurnRecord
from agenteval.report import generate_report


def _make_results(n: int = 2) -> list[EvalResult]:
    results = []
    for i in range(n):
        transcript = Transcript(
            task_id=f"task_{i:03d}",
            turns=[
                TurnRecord(role="user", content="Hello"),
                TurnRecord(role="assistant", content="Hi there!"),
                TurnRecord(role="assistant", content="The answer is 42."),
            ],
        )
        results.append(
            EvalResult(
                task_id=f"task_{i:03d}",
                backend="anthropic",
                tags=["math"],
                score=4,
                reason="Correct answer given.",
                passed=True,
                transcript=transcript,
                duration_seconds=0.5,
            )
        )
    return results


def test_report_file_created(tmp_path):
    """generate_report() writes a .md file."""
    results = _make_results()
    out = tmp_path / "report.md"
    path = generate_report(results, output_path=out)
    assert path.exists()
    assert path.suffix == ".md"


def test_report_contains_task_ids(tmp_path):
    """Each task_id appears in the report."""
    results = _make_results(3)
    out = tmp_path / "report.md"
    generate_report(results, output_path=out)
    content = out.read_text()
    for r in results:
        assert r.task_id in content


def test_report_contains_summary_table(tmp_path):
    """'## Summary' heading and score columns are present."""
    results = _make_results()
    out = tmp_path / "report.md"
    generate_report(results, output_path=out)
    content = out.read_text()
    assert "## Summary" in content
    assert "Score" in content
    assert "Pass rate" in content


def test_report_custom_output_path(tmp_path):
    """output_path parameter is respected."""
    results = _make_results()
    custom = tmp_path / "custom_output.md"
    returned = generate_report(results, output_path=custom)
    assert returned == custom
    assert custom.exists()


def test_report_default_path_uses_timestamp(tmp_path, monkeypatch):
    """When output_path is None, file is named eval_report_<timestamp>.md."""
    monkeypatch.chdir(tmp_path)
    results = _make_results(1)
    path = generate_report(results)
    assert path.name.startswith("eval_report_")
    assert path.name.endswith(".md")
    assert path.exists()


def test_cli_report_subcommand(tmp_path, monkeypatch):
    """CLI: agenteval report results.json writes a .md."""
    monkeypatch.chdir(tmp_path)
    results = _make_results(2)
    results_file = tmp_path / "results.json"
    results_file.write_text(
        json.dumps([r.model_dump(mode="json") for r in results]),
        encoding="utf-8",
    )

    runner = CliRunner()
    result = runner.invoke(app, ["report", str(results_file)])
    assert result.exit_code == 0, f"exit={result.exit_code}\n{result.output}\n{result.exception}"
    assert "Report written to" in result.output
