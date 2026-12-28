"""Small helpers for the JSON Lines files every command reads and writes."""

import json
from collections.abc import Iterable
from pathlib import Path


def read_jsonl(path: str | Path) -> list:
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def write_jsonl(path: str | Path, rows: Iterable) -> None:
    Path(path).write_text("".join(json.dumps(r) + "\n" for r in rows))


def load_keyed(path: str | Path) -> dict:
    """Records appended by a resumable job, keyed by their "key" field, so a rerun only does what is missing."""
    path = Path(path)
    if not path.exists():
        return {}
    return {tuple(r["key"]): r for r in read_jsonl(path)}
