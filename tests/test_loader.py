from pathlib import Path

import pytest

from agenteval.loader import load_task, load_tasks
from agenteval.models import Task

TASKS_DIR = Path(__file__).parent.parent / "tasks"


def test_load_all_example_tasks():
    tasks = load_tasks(TASKS_DIR)
    assert len(tasks) == 10
    for t in tasks:
        assert isinstance(t, Task)
        assert t.id and t.prompt and t.expected_behavior


def test_task_defaults():
    tasks = load_tasks(TASKS_DIR)
    no_tools = [t for t in tasks if not t.tools]
    assert all(t.max_turns >= 1 for t in no_tools)


def test_load_single_task(tmp_path):
    yaml_text = """
id: test_task_001
prompt: "Hello"
expected_behavior: "Says hello back."
"""
    f = tmp_path / "test_task_001.yaml"
    f.write_text(yaml_text)
    task = load_task(f)
    assert task.id == "test_task_001"
    assert task.backend == "anthropic"   # default
    assert task.max_turns == 5           # default


def test_invalid_id_raises(tmp_path):
    yaml_text = """
id: "BAD ID with spaces"
prompt: "x"
expected_behavior: "y"
"""
    f = tmp_path / "bad.yaml"
    f.write_text(yaml_text)
    with pytest.raises(Exception):
        load_task(f)


def test_missing_required_field_raises(tmp_path):
    yaml_text = "id: good_id\nprompt: missing expected_behavior\n"
    f = tmp_path / "incomplete.yaml"
    f.write_text(yaml_text)
    with pytest.raises(Exception):
        load_task(f)


def test_empty_directory_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_tasks(tmp_path)


def test_duplicate_id_raises(tmp_path):
    yaml_text = "id: dup_id\nprompt: x\nexpected_behavior: y\n"
    (tmp_path / "a.yaml").write_text(yaml_text)
    (tmp_path / "b.yaml").write_text(yaml_text)
    with pytest.raises(ValueError, match="duplicate task id"):
        load_tasks(tmp_path)


def test_nonexistent_directory_raises():
    with pytest.raises(FileNotFoundError):
        load_tasks(Path("/nonexistent/path/that/does/not/exist"))
