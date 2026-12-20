from __future__ import annotations

import json

import anthropic
import openai

from agenteval.models import Task, Transcript, Turn
from agenteval.tools import TOOL_REGISTRY

DEFAULT_ANTHROPIC_MODEL = "claude-haiku-4-5-20251001"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"


def _dispatch(tool_name: str, tool_input: dict) -> str:
    fn = TOOL_REGISTRY.get(tool_name)
    if fn is None:
        return f"Error: unknown tool {tool_name!r}"
    try:
        return fn(tool_input)
    except Exception as exc:
        return f"Error: {exc}"


def _run_anthropic(task: Task) -> Transcript:
    transcript = Transcript(task_id=task.id, backend="anthropic")

    tools = [
        {
            "name": t.name,
            "description": t.description,
            "input_schema": t.parameters,
        }
        for t in task.tools
    ]

    messages: list[dict] = [{"role": "user", "content": task.prompt}]
    transcript.turns.append(Turn(role="user", content=task.prompt))

    client = anthropic.Anthropic()

    try:
        for _ in range(task.max_turns):
            kwargs: dict = dict(
                model=DEFAULT_ANTHROPIC_MODEL,
                max_tokens=1024,
                messages=messages,
            )
            if tools:
                kwargs["tools"] = tools

            response = client.messages.create(**kwargs)

            # Serialise assistant turn
            assistant_content_str = " | ".join(
                (block.text if hasattr(block, "text") else f"[tool_use: {block.name}]")
                for block in response.content
            )
            transcript.turns.append(Turn(role="assistant", content=assistant_content_str))

            if response.stop_reason != "tool_use":
                # Extract text from final response
                for block in response.content:
                    if hasattr(block, "text"):
                        transcript.final_response = block.text
                        break
                break

            # Process tool calls
            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    result = _dispatch(block.name, block.input)
                    transcript.tool_calls_made += 1
                    transcript.turns.append(
                        Turn(role="tool_result", content=f"{block.name}({block.input}) -> {result}")
                    )
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result,
                    })

            # Append assistant message and tool results as a user message
            messages.append({"role": "assistant", "content": response.content})
            messages.append({"role": "user", "content": tool_results})

        # If loop exhausted without breaking, try to find last assistant text
        if not transcript.final_response:
            for turn in reversed(transcript.turns):
                if turn.role == "assistant" and not turn.content.startswith("[tool_use"):
                    transcript.final_response = turn.content
                    break

    except Exception as exc:
        transcript.error = str(exc)

    return transcript


def _run_openai(task: Task) -> Transcript:
    transcript = Transcript(task_id=task.id, backend="openai")

    tools = [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": t.parameters,
            },
        }
        for t in task.tools
    ]

    messages: list[dict] = [{"role": "user", "content": task.prompt}]
    transcript.turns.append(Turn(role="user", content=task.prompt))

    client = openai.OpenAI()

    try:
        for _ in range(task.max_turns):
            kwargs: dict = dict(
                model=DEFAULT_OPENAI_MODEL,
                messages=messages,
            )
            if tools:
                kwargs["tools"] = tools

            response = client.chat.completions.create(**kwargs)
            choice = response.choices[0]
            msg = choice.message

            # Serialise assistant turn
            assistant_text = msg.content or ""
            if msg.tool_calls:
                tool_names = ", ".join(tc.function.name for tc in msg.tool_calls)
                assistant_text = f"{assistant_text} [tool_calls: {tool_names}]".strip()
            transcript.turns.append(Turn(role="assistant", content=assistant_text))

            if choice.finish_reason == "stop":
                transcript.final_response = msg.content or ""
                break

            if choice.finish_reason == "tool_calls" and msg.tool_calls:
                # Append assistant message (must include tool_calls)
                messages.append(msg)

                for tc in msg.tool_calls:
                    result = _dispatch(tc.function.name, json.loads(tc.function.arguments))
                    transcript.tool_calls_made += 1
                    transcript.turns.append(
                        Turn(
                            role="tool_result",
                            content=f"{tc.function.name}({tc.function.arguments}) -> {result}",
                        )
                    )
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": result,
                    })

        # If loop exhausted without final_response, use last assistant text
        if not transcript.final_response:
            for turn in reversed(transcript.turns):
                if turn.role == "assistant":
                    transcript.final_response = turn.content
                    break

    except Exception as exc:
        transcript.error = str(exc)

    return transcript


def run_task(task: Task) -> Transcript:
    if task.backend == "anthropic":
        return _run_anthropic(task)
    elif task.backend == "openai":
        return _run_openai(task)
    else:
        raise ValueError(f"Unknown backend: {task.backend!r}")
