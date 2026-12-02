"""Every test in this package writes to a temporary store, never the pool."""
from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def pm_root(tmp_path, monkeypatch):
    root = tmp_path / "paper_memory"
    root.mkdir()
    monkeypatch.setenv("PM_ROOT", str(root))
    return root
