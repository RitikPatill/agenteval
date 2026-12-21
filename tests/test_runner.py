from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agenteval.models import Task, ToolDefinition, Transcript
from agenteval.tools import calculator, read_file, web_search
from agenteval.runner import run_task

# ---------------------------------------------------------------------------
# Tool unit tests — no mocking needed
# ---------------------------------------------------------------------------


def test_calculator_basic():
    result = calculator({"expression": "1337 * 42"})
    assert result == "56154"


def test_calculator_power():
    result = calculator({"expression": "1000 * (1 + 0.05)**10"})
    # Should be ~1628.89
    assert math.isclose(float(result), 1628.894627, rel_tol=1e-4)


def test_calculator_rejects_import():
    with pytest.raises(ValueError):
        calculator({"expression": "__import__('os')"})


def test_calculator_rejects_call():
    with pytest.raises(ValueError):
        calculator({"expression": "abs(-1)"})


def test_web_search_returns_json():
    result = web_search({"query": "Tokyo population"})
    data = json.loads(result)
    assert isinstance(data, list)
    assert len(data) > 0
    assert "title" in data[0]


def test_read_file_happy(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    fixtures = tmp_path / "fixtures"
    fixtures.mkdir()
    sample = fixtures / "sample.txt"
    sample.write_text("hello agenteval")
    result = read_file({"path": "fixtures/sample.txt"})
    assert result == "hello agenteval"


def test_read_file_path_traversal(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "fixtures").mkdir()
    with pytest.raises(PermissionError):
        read_file({"path": "../pyproject.toml"})


# ---------------------------------------------------------------------------
# Runner integration tests — mocked API calls
# ---------------------------------------------------------------------------

def _make_anthropic_task(**kwargs) -> Task:
    defaults = dict(
        id="test_task_001",
        prompt="What is 2+2?",
        expected_behavior="Returns 4.",
        backend="anthropic",
        max_turns=5,
    )
    defaults.update(kwargs)
    return Task(**defaults)


def _make_openai_task(**kwargs) -> Task:
    defaults = dict(
        id="test_task_002",
        prompt="What is 2+2?",
        expected_behavior="Returns 4.",
        backend="openai",
        max_turns=5,
    )
    defaults.update(kwargs)
    return Task(**defaults)


def test_run_anthropic_no_tools(monkeypatch):
    text_block = SimpleNamespace(type="text", text="hello")
    mock_response = SimpleNamespace(
        stop_reason="end_turn",
        content=[text_block],
    )
    mock_messages = MagicMock()
    mock_messages.create.return_value = mock_response
    mock_client = MagicMock()
    mock_client.messages = mock_messages

    with patch("agenteval.runner.anthropic.Anthropic", return_value=mock_client):
        transcript = run_task(_make_anthropic_task())

    assert isinstance(transcript, Transcript)
    assert transcript.final_response == "hello"
    assert transcript.tool_calls_made == 0
    assert transcript.error is None


def test_run_anthropic_one_tool_call(monkeypatch):
    tool_block = SimpleNamespace(
        type="tool_use",
        id="toolu_01",
        name="calculator",
        input={"expression": "2+2"},
    )
    text_block = SimpleNamespace(type="text", text="The answer is 4")

    first_response = SimpleNamespace(stop_reason="tool_use", content=[tool_block])
    second_response = SimpleNamespace(stop_reason="end_turn", content=[text_block])

    mock_messages = MagicMock()
    mock_messages.create.side_effect = [first_response, second_response]
    mock_client = MagicMock()
    mock_client.messages = mock_messages

    calc_tool = ToolDefinition(
        name="calculator",
        description="Evaluates an arithmetic expression.",
        parameters={"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]},
    )

    with patch("agenteval.runner.anthropic.Anthropic", return_value=mock_client):
        transcript = run_task(_make_anthropic_task(tools=[calc_tool]))

    assert transcript.tool_calls_made == 1
    assert "4" in transcript.final_response
    assert transcript.error is None


def test_run_openai_no_tools(monkeypatch):
    mock_message = SimpleNamespace(
        content="hello from openai",
        tool_calls=None,
    )
    mock_choice = SimpleNamespace(finish_reason="stop", message=mock_message)
    mock_response = SimpleNamespace(choices=[mock_choice])

    mock_completions = MagicMock()
    mock_completions.create.return_value = mock_response
    mock_chat = MagicMock()
    mock_chat.completions = mock_completions
    mock_client = MagicMock()
    mock_client.chat = mock_chat

    with patch("agenteval.runner.openai.OpenAI", return_value=mock_client):
        transcript = run_task(_make_openai_task())

    assert transcript.final_response == "hello from openai"
    assert transcript.tool_calls_made == 0
    assert transcript.error is None
