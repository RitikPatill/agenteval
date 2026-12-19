"""YAML task loader.

Convention: each .yaml filename should match its ``id`` field
(e.g. ``math_add_001.yaml`` → ``id: math_add_001``). This is not
enforced as a hard error so that ad-hoc task files stay flexible.
"""

from pathlib import Path

import yaml

from agenteval.models import Task


def load_task(path: Path) -> Task:
    """Parse and validate a single YAML file into a Task."""
    with path.open() as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a YAML mapping at top level")
    return Task.model_validate(data)


def load_tasks(directory: Path | str) -> list[Task]:
    """Load all *.yaml files from *directory*, sorted by filename.

    Raises
    ------
    FileNotFoundError
        If *directory* does not exist or contains no .yaml files.
    ValueError
        If two tasks share the same ``id``.
    """
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"tasks directory not found: {directory}")
    paths = sorted(directory.glob("*.yaml"))
    if not paths:
        raise FileNotFoundError(f"no .yaml files found in {directory}")
    tasks = [load_task(p) for p in paths]

    seen: set[str] = set()
    for t in tasks:
        if t.id in seen:
            raise ValueError(f"duplicate task id: {t.id}")
        seen.add(t.id)

    return tasks
