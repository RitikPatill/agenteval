"""Tests for dashboard.run_suite(). Runs with AGENTEVAL_STUB=1 (set by conftest)."""
from __future__ import annotations

import pytest

from agenteval.dashboard import run_suite
from agenteval.judge import EvalJudge
from agenteval.models import EvalResult, Task, ToolDefinition
from agenteval.runner import AgentRunner


def _make_tasks(n: int = 3) -> list[Task]:
    return [
        Task(id=f"task_{i:03d}", prompt=f"Prompt {i}", expected_behavior="Do something useful.")
        for i in range(n)
    ]


def test_run_suite_returns_results(tmp_path):
    """run_suite() returns one EvalResult per task."""
    tasks = _make_tasks(3)
    judge = EvalJudge()
    results = run_suite(tasks, AgentRunner, judge)
    assert len(results) == 3
    assert all(isinstance(r, EvalResult) for r in results)


def test_all_results_have_valid_scores():
    """Every result has 1 <= score <= 5 and a non-empty reason."""
    tasks = _make_tasks(2)
    judge = EvalJudge()
    results = run_suite(tasks, AgentRunner, judge)
    for r in results:
        assert 1 <= r.score <= 5
        assert r.reason  # non-empty string


def test_pass_flag_matches_score():
    """passed == (score >= 3)."""
    tasks = _make_tasks(2)
    judge = EvalJudge()
    results = run_suite(tasks, AgentRunner, judge)
    for r in results:
        assert r.passed == (r.score >= 3)


def test_result_task_ids_match_tasks():
    """EvalResult task_ids match the input task ids."""
    tasks = _make_tasks(2)
    judge = EvalJudge()
    results = run_suite(tasks, AgentRunner, judge)
    result_ids = {r.task_id for r in results}
    task_ids = {t.id for t in tasks}
    assert result_ids == task_ids


def test_duration_is_positive():
    """Each result has a positive duration."""
    tasks = _make_tasks(1)
    judge = EvalJudge()
    results = run_suite(tasks, AgentRunner, judge)
    assert results[0].duration_seconds >= 0.0
