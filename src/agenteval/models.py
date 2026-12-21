from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class ToolDefinition(BaseModel):
    name: str
    description: str
    # follows JSON Schema: {"type": "object", "properties": {...}, "required": [...]}
    parameters: dict[str, Any] = Field(default_factory=dict)


class Task(BaseModel):
    id: str                                         # unique slug, e.g. "math_add_001"
    prompt: str                                     # user-facing task prompt
    expected_behavior: str                          # rubric string for the judge
    backend: Literal["anthropic", "openai"] = "anthropic"
    max_turns: int = Field(default=5, ge=1, le=20)
    tools: list[ToolDefinition] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)   # e.g. ["math", "tool-use"]

    @model_validator(mode="after")
    def id_is_slug(self) -> "Task":
        if not re.fullmatch(r"[a-z0-9_-]+", self.id):
            raise ValueError("task id must be lowercase alphanumeric + _ or -")
        return self


from dataclasses import dataclass, field


@dataclass
class Turn:
    role: str      # "user" | "assistant" | "tool_result"
    content: str   # human-readable serialisation of this turn


@dataclass
class Transcript:
    task_id: str
    backend: str
    turns: list[Turn] = field(default_factory=list)
    final_response: str = ""
    tool_calls_made: int = 0
    error: str | None = None


@dataclass
class JudgeResult:
    score: int        # 1–5; 0 means evaluation machinery failed
    reason: str       # LLM explanation
    task_id: str = ""
    error: str | None = None
