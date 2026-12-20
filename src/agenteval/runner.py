"""Agentic execution runner.

Stub implementation for M5: returns deterministic fixture transcripts when
AGENTEVAL_STUB=1. Full multi-turn tool loop is wired in M3.
"""
from __future__ import annotations

import os
import time

from agenteval.models import Task, Transcript, TurnRecord


class AgentRunner:
    def __init__(self, task: Task) -> None:
        self.task = task

    def run(self) -> Transcript:
        if os.getenv("AGENTEVAL_STUB"):
            return self._stub_transcript()
        return self._real_run()

    def _stub_transcript(self) -> Transcript:
        turns = [
            TurnRecord(role="user", content=self.task.prompt),
            TurnRecord(role="assistant", content="I'll help with that. Let me think..."),
            TurnRecord(role="assistant", content="Based on my analysis, the answer is 42."),
        ]
        # Add a tool turn if the task has tools
        if self.task.tools:
            tool = self.task.tools[0]
            turns.insert(2, TurnRecord(role="tool", content='{"result": "42"}', tool_name=tool.name))
        return Transcript(task_id=self.task.id, turns=turns)

    def _real_run(self) -> Transcript:
        if self.task.backend == "anthropic":
            return self._run_anthropic()
        return self._run_openai()

    def _run_anthropic(self) -> Transcript:
        import anthropic  # lazy import

        client = anthropic.Anthropic()
        turns: list[TurnRecord] = [TurnRecord(role="user", content=self.task.prompt)]

        messages: list[dict] = [{"role": "user", "content": self.task.prompt}]
        tools = [
            {
                "name": t.name,
                "description": t.description,
                "input_schema": t.parameters,
            }
            for t in self.task.tools
        ]

        from agenteval.tools import TOOL_REGISTRY

        for _ in range(self.task.max_turns):
            kwargs: dict = {"model": "claude-haiku-4-5-20251001", "max_tokens": 1024, "messages": messages}
            if tools:
                kwargs["tools"] = tools
            response = client.messages.create(**kwargs)

            assistant_text = ""
            tool_uses = []
            for block in response.content:
                if hasattr(block, "text"):
                    assistant_text += block.text
                elif block.type == "tool_use":
                    tool_uses.append(block)

            if assistant_text:
                turns.append(TurnRecord(role="assistant", content=assistant_text))
            messages.append({"role": "assistant", "content": response.content})

            if response.stop_reason != "tool_use" or not tool_uses:
                break

            tool_results = []
            for tu in tool_uses:
                fn = TOOL_REGISTRY.get(tu.name)
                if fn is None:
                    result_content = f"Unknown tool: {tu.name}"
                else:
                    try:
                        result_content = fn(tu.input)
                    except Exception as exc:
                        result_content = f"Error: {exc}"
                turns.append(TurnRecord(role="tool", content=result_content, tool_name=tu.name))
                tool_results.append({"type": "tool_result", "tool_use_id": tu.id, "content": result_content})

            messages.append({"role": "user", "content": tool_results})

        return Transcript(task_id=self.task.id, turns=turns)

    def _run_openai(self) -> Transcript:
        import openai  # lazy import

        client = openai.OpenAI()
        turns: list[TurnRecord] = [TurnRecord(role="user", content=self.task.prompt)]

        messages: list[dict] = [{"role": "user", "content": self.task.prompt}]
        tools = [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                },
            }
            for t in self.task.tools
        ]

        from agenteval.tools import TOOL_REGISTRY
        import json

        for _ in range(self.task.max_turns):
            kwargs: dict = {"model": "gpt-4o-mini", "messages": messages}
            if tools:
                kwargs["tools"] = tools
            response = client.chat.completions.create(**kwargs)
            msg = response.choices[0].message

            if msg.content:
                turns.append(TurnRecord(role="assistant", content=msg.content))

            messages.append(msg)

            if not msg.tool_calls:
                break

            tool_results = []
            for tc in msg.tool_calls:
                fn = TOOL_REGISTRY.get(tc.function.name)
                params = json.loads(tc.function.arguments)
                if fn is None:
                    result_content = f"Unknown tool: {tc.function.name}"
                else:
                    try:
                        result_content = fn(params)
                    except Exception as exc:
                        result_content = f"Error: {exc}"
                turns.append(TurnRecord(role="tool", content=result_content, tool_name=tc.function.name))
                tool_results.append({"role": "tool", "tool_call_id": tc.id, "content": result_content})

            messages.extend(tool_results)

        return Transcript(task_id=self.task.id, turns=turns)
