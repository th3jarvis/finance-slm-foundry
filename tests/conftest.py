from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def repo_root(monkeypatch):
    """Config paths are relative to the repository root, as when the CLI runs."""
    monkeypatch.chdir(ROOT)
