"""Every test in this package writes to a temporary store, never the pool, and
sees no Slurm job of the shell running it."""
from __future__ import annotations

import os

import pytest


@pytest.fixture(autouse=True)
def pm_root(tmp_path, monkeypatch):
    # A test run inside a Slurm job (srun, sbatch) would otherwise hand that
    # job's id, restart count and end time to every hook and link; a test that
    # needs a job sets it.
    for k in [k for k in os.environ if k.startswith("SLURM_")]:
        monkeypatch.delenv(k)
    root = tmp_path / "paper_memory"
    root.mkdir()
    monkeypatch.setenv("PM_ROOT", str(root))
    return root
