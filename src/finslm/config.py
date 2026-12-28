"""Experiment settings live in YAML files under configs/. A file may name one parent (or a list of parents) with an
`extends:` key, given relative to the file itself; the parent is loaded first and the child's keys are merged over it,
recursing into nested mappings. Every other path inside a config is relative to the repository root."""

from pathlib import Path
from typing import Any

import yaml

EXTENDS = "extends"


def deep_merge(base: dict, override: dict) -> dict:
    """Returns a new mapping: keys of override win, nested mappings are merged rather than replaced."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path: str | Path, _seen: tuple[Path, ...] = ()) -> dict[str, Any]:
    path = Path(path).resolve()
    if path in _seen:
        chain = " -> ".join(str(p) for p in (*_seen, path))
        raise ValueError(f"config extends itself: {chain}")
    data = yaml.safe_load(path.read_text()) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a mapping at the top level")
    parents = data.pop(EXTENDS, None)
    if parents is None:
        return data
    merged: dict[str, Any] = {}
    for parent in [parents] if isinstance(parents, str) else parents:
        merged = deep_merge(merged, load_config(path.parent / parent, (*_seen, path)))
    return deep_merge(merged, data)
