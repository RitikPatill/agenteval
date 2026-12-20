from __future__ import annotations

import ast
import json
import operator
from pathlib import Path
from typing import Callable


# ---------------------------------------------------------------------------
# calculator
# ---------------------------------------------------------------------------

_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.FloorDiv: operator.floordiv,
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _eval_node(node: ast.expr) -> float:
    if isinstance(node, ast.Constant):
        if not isinstance(node.value, (int, float)):
            raise ValueError(f"Unsupported constant type: {type(node.value)}")
        return node.value
    if isinstance(node, ast.BinOp):
        op_type = type(node.op)
        if op_type not in _OPERATORS:
            raise ValueError(f"Unsupported operator: {op_type.__name__}")
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        return _OPERATORS[op_type](left, right)
    if isinstance(node, ast.UnaryOp):
        op_type = type(node.op)
        if op_type not in _OPERATORS:
            raise ValueError(f"Unsupported unary operator: {op_type.__name__}")
        return _OPERATORS[op_type](_eval_node(node.operand))
    raise ValueError(f"Unsupported AST node: {type(node).__name__}")


def calculator(params: dict) -> str:
    expression: str = params["expression"]
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid expression: {exc}") from exc
    result = _eval_node(tree.body)
    # Format: drop trailing zeros for clean output
    if isinstance(result, float) and result == int(result):
        return str(int(result))
    return str(round(result, 10)).rstrip("0").rstrip(".")


# ---------------------------------------------------------------------------
# web_search
# ---------------------------------------------------------------------------

_WEB_SEARCH_FALLBACK = json.dumps([
    {
        "title": "Tokyo - Wikipedia",
        "url": "https://en.wikipedia.org/wiki/Tokyo",
        "snippet": "Tokyo's population is approximately 13.96 million in the city proper.",
    },
    {
        "title": "London to New York distance",
        "url": "https://www.distancecalculator.net/from-london-to-new-york",
        "snippet": "The distance from London to New York is approximately 3,459 miles (5,570 km).",
    },
    {
        "title": "AgentEval project",
        "url": "https://github.com/example/agenteval",
        "snippet": "AgentEval is a local-first harness for evaluating LLM agents on custom task suites.",
    },
])


def web_search(params: dict) -> str:
    fixture_path = Path.cwd() / "fixtures" / "web_search_results.json"
    try:
        data = json.loads(fixture_path.read_text())
        return json.dumps(data)
    except (FileNotFoundError, json.JSONDecodeError):
        return _WEB_SEARCH_FALLBACK


# ---------------------------------------------------------------------------
# read_file
# ---------------------------------------------------------------------------

def read_file(params: dict) -> str:
    path: str = params["path"]
    sandbox = (Path.cwd() / "fixtures").resolve()
    target = (Path.cwd() / path).resolve()
    if sandbox != target and sandbox not in target.parents:
        raise PermissionError(f"Access denied: {path!r}")
    return target.read_text()


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

TOOL_REGISTRY: dict[str, Callable[[dict], str]] = {
    "calculator": calculator,
    "web_search": web_search,
    "read_file": read_file,
}
