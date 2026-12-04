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


class SlurmCalledInTest(RuntimeError):
    """A test reached the real Slurm through store.slurm_run."""


@pytest.fixture(autouse=True)
def _store_runs_no_slurm(monkeypatch):
    """The store's Slurm calls (squeue) all go through store.slurm_run (B4/B5
    round 15 item 4); a test that needs an answer stubs it or
    store._squeue_states. Anything else raises here, loudly: not an OSError,
    which _squeue_states would read as "squeue failed". Child processes (a
    real train_navigate) are not covered; their tests put a fake squeue on
    PATH."""
    from analysis.paper_memory import store

    def refuse(cmd, *args, **kwargs):
        raise SlurmCalledInTest(f"a test ran {list(cmd)} through store.slurm_run; stub "
                                "store.slurm_run or store._squeue_states")

    monkeypatch.setattr(store, "slurm_run", refuse)
