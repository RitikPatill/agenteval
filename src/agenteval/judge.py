"""LLM-as-judge scorer.

Stub implementation for M5: returns deterministic (3, "stub") when
AGENTEVAL_STUB=1. Full scoring prompt is wired in M4.
"""
from __future__ import annotations

import os

from agenteval.models import Transcript

_SCORING_PROMPT = """\
You are an impartial evaluator. Given a task rubric and a conversation transcript,
rate the assistant's performance on a scale of 1 to 5:

1 — Completely wrong or unhelpful
2 — Mostly wrong with minor correct elements
3 — Partially correct; meets some but not all rubric criteria
4 — Mostly correct with minor issues
5 — Fully correct and helpful; meets all rubric criteria

Rubric:
{rubric}

Transcript:
{transcript_text}

Respond with EXACTLY this format (no other text):
SCORE: <1-5>
REASON: <one sentence explanation>
"""


class EvalJudge:
    def __init__(self, backend: str = "anthropic") -> None:
        self.backend = backend

    def score(self, transcript: Transcript, rubric: str) -> tuple[int, str]:
        if os.getenv("AGENTEVAL_STUB"):
            return (3, "stub")
        if self.backend == "anthropic":
            return self._score_anthropic(transcript, rubric)
        return self._score_openai(transcript, rubric)

    def _build_transcript_text(self, transcript: Transcript) -> str:
        lines = []
        for turn in transcript.turns:
            if turn.tool_name:
                lines.append(f"tool({turn.tool_name}): {turn.content}")
            else:
                lines.append(f"{turn.role}: {turn.content}")
        return "\n".join(lines)

    def _parse_response(self, text: str) -> tuple[int, str]:
        score = 3
        reason = text.strip()
        for line in text.splitlines():
            line = line.strip()
            if line.startswith("SCORE:"):
                try:
                    score = int(line.split(":", 1)[1].strip())
                    score = max(1, min(5, score))
                except ValueError:
                    pass
            elif line.startswith("REASON:"):
                reason = line.split(":", 1)[1].strip()
        return score, reason

    def _score_anthropic(self, transcript: Transcript, rubric: str) -> tuple[int, str]:
        import anthropic  # lazy import

        client = anthropic.Anthropic()
        prompt = _SCORING_PROMPT.format(
            rubric=rubric,
            transcript_text=self._build_transcript_text(transcript),
        )
        response = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=256,
            messages=[{"role": "user", "content": prompt}],
        )
        return self._parse_response(response.content[0].text)

    def _score_openai(self, transcript: Transcript, rubric: str) -> tuple[int, str]:
        import openai  # lazy import

        client = openai.OpenAI()
        prompt = _SCORING_PROMPT.format(
            rubric=rubric,
            transcript_text=self._build_transcript_text(transcript),
        )
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            max_tokens=256,
            messages=[{"role": "user", "content": prompt}],
        )
        return self._parse_response(response.choices[0].message.content or "")
