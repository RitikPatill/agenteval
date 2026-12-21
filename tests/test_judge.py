from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from agenteval.judge import EvalJudge
from agenteval.models import JudgeResult, Transcript, Turn


def _make_transcript(turns=None) -> Transcript:
    t = Transcript(task_id="test_task", backend="openai")
    t.turns = turns or [
        Turn(role="user", content="What is 2+2?"),
        Turn(role="assistant", content="Let me calculate that."),
        Turn(role="tool_result", content="calculator({'expression': '2+2'}) -> 4"),
    ]
    t.final_response = "The answer is 4."
    return t


def _make_openai_response(content: str) -> MagicMock:
    msg = MagicMock()
    msg.content = content
    choice = MagicMock()
    choice.message = msg
    response = MagicMock()
    response.choices = [choice]
    return response


def _make_anthropic_response(text: str) -> MagicMock:
    block = MagicMock()
    block.text = text
    response = MagicMock()
    response.content = [block]
    return response


# ---------------------------------------------------------------------------
# test_judge_returns_valid_score
# ---------------------------------------------------------------------------

def test_judge_returns_valid_score():
    judge = EvalJudge(judge_model="gpt-4o-mini")
    transcript = _make_transcript()
    mock_response = _make_openai_response(json.dumps({"score": 4, "reason": "mostly correct"}))

    with patch("agenteval.judge.openai.OpenAI") as MockClient:
        MockClient.return_value.chat.completions.create.return_value = mock_response
        result = judge.judge(transcript, "Agent should use the calculator and return 4.")

    assert isinstance(result, JudgeResult)
    assert result.score == 4
    assert result.reason == "mostly correct"
    assert result.error is None
    assert result.task_id == "test_task"


# ---------------------------------------------------------------------------
# test_judge_score_clamped_on_bad_json
# ---------------------------------------------------------------------------

def test_judge_score_clamped_on_bad_json():
    judge = EvalJudge(judge_model="gpt-4o-mini")
    transcript = _make_transcript()
    mock_response = _make_openai_response("This is not valid JSON at all!!")

    with patch("agenteval.judge.openai.OpenAI") as MockClient:
        MockClient.return_value.chat.completions.create.return_value = mock_response
        result = judge.judge(transcript, "Some rubric")

    assert result.score == 1
    assert result.error is not None


# ---------------------------------------------------------------------------
# test_judge_api_error
# ---------------------------------------------------------------------------

def test_judge_api_error():
    judge = EvalJudge(judge_model="gpt-4o-mini")
    transcript = _make_transcript()

    with patch("agenteval.judge.openai.OpenAI") as MockClient:
        MockClient.return_value.chat.completions.create.side_effect = (
            openai_connection_error()
        )
        result = judge.judge(transcript, "Some rubric")

    assert result.score == 0
    assert result.error is not None


def openai_connection_error():
    import openai
    # APIConnectionError requires a request argument in newer openai versions
    try:
        return openai.APIConnectionError(request=MagicMock())
    except TypeError:
        return openai.APIConnectionError()


# ---------------------------------------------------------------------------
# test_judge_anthropic_model
# ---------------------------------------------------------------------------

def test_judge_anthropic_model():
    judge = EvalJudge(judge_model="claude-haiku-4-5-20251001")
    transcript = _make_transcript()
    mock_response = _make_anthropic_response(json.dumps({"score": 5, "reason": "perfect answer"}))

    with patch("agenteval.judge.anthropic.Anthropic") as MockClient:
        MockClient.return_value.messages.create.return_value = mock_response
        result = judge.judge(transcript, "Agent should answer correctly.")

    assert result.score == 5
    assert result.reason == "perfect answer"
    assert result.error is None


# ---------------------------------------------------------------------------
# test_format_transcript
# ---------------------------------------------------------------------------

def test_format_transcript():
    judge = EvalJudge()
    turns = [
        Turn(role="user", content="Hello"),
        Turn(role="assistant", content="Hi there"),
        Turn(role="tool_result", content="tool() -> result"),
    ]
    transcript = _make_transcript(turns=turns)
    output = judge._format_transcript(transcript)

    assert "USER: Hello" in output
    assert "ASSISTANT: Hi there" in output
    assert "TOOL_RESULT: tool() -> result" in output
    assert "FINAL_RESPONSE:" in output


# ---------------------------------------------------------------------------
# test_cli_run_invokable
# ---------------------------------------------------------------------------

def test_cli_run_invokable():
    from agenteval.cli import app

    runner = CliRunner()
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
