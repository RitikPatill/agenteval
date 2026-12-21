from __future__ import annotations

import json

import anthropic
import openai

from agenteval.models import JudgeResult, Transcript

_SYSTEM_PROMPT = (
    "You are an impartial evaluator. Score the agent response 1-5 based on the rubric. "
    'Reply with ONLY valid JSON, no other text: {"score": <int 1-5>, "reason": "<one sentence>"}.'
)


class EvalJudge:
    def __init__(self, judge_model: str = "gpt-4o-mini") -> None:
        self.judge_model = judge_model

    def judge(self, transcript: Transcript, rubric: str) -> JudgeResult:
        transcript_text = self._format_transcript(transcript)
        user_prompt = self._build_prompt(transcript_text, rubric)
        try:
            if self.judge_model.startswith("claude-"):
                return self._call_anthropic(user_prompt, transcript.task_id)
            else:
                return self._call_openai(user_prompt, transcript.task_id)
        except Exception as exc:
            return JudgeResult(score=0, reason="", task_id=transcript.task_id, error=str(exc))

    def _call_openai(self, user_prompt: str, task_id: str) -> JudgeResult:
        client = openai.OpenAI()
        response = client.chat.completions.create(
            model=self.judge_model,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            response_format={"type": "json_object"},
        )
        text = response.choices[0].message.content or ""
        return self._parse_response(text, task_id)

    def _call_anthropic(self, user_prompt: str, task_id: str) -> JudgeResult:
        client = anthropic.Anthropic()
        full_prompt = (
            user_prompt + "\n\nRespond ONLY with the JSON object, no markdown fences."
        )
        response = client.messages.create(
            model=self.judge_model,
            max_tokens=256,
            system=_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": full_prompt}],
        )
        text = response.content[0].text
        return self._parse_response(text, task_id)

    def _format_transcript(self, transcript: Transcript) -> str:
        lines = [f"{t.role.upper()}: {t.content}" for t in transcript.turns]
        if transcript.final_response:
            lines.append(f"FINAL_RESPONSE: {transcript.final_response}")
        return "\n".join(lines)

    def _build_prompt(self, transcript_text: str, rubric: str) -> str:
        return (
            f"RUBRIC:\n{rubric}\n\n"
            f"TRANSCRIPT:\n{transcript_text}"
        )

    def _parse_response(self, text: str, task_id: str) -> JudgeResult:
        try:
            data = json.loads(text)
            score = int(data["score"])
            reason = str(data["reason"])
            return JudgeResult(score=score, reason=reason, task_id=task_id)
        except Exception as exc:
            return JudgeResult(score=1, reason="parse error", task_id=task_id, error=str(exc))
