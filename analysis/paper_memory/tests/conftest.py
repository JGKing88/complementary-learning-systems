"""Every test in this package writes to a temporary store, never the pool, and
sees no Slurm job of the shell running it.

Two guards hold whatever a test does with its own ``monkeypatch``. On
2026-12-04 a draft of a watchdog test called ``monkeypatch.undo()``, which
also undid ``pm_root``'s PM_ROOT, and the rest of the test ran against the
real store: a pass wrote status/status.json and status/watchdog_state.json
there (the coordinator moved both to status/retired_b8_test_20261204T110319Z/),
and test_launcher's ``_writable_tmp`` teardown walked the real store and made
three complete T1 run directories user-writable (the coordinator made them
read-only again with store.make_readonly; they validate).

- ``_store_stays_temporary`` fails a test whose store root resolves outside
  its temporary directory, before any file there is touched.
- ``_slurm_stays_fake`` puts a stub in place of ``launcher.slurm_run`` that
  runs nothing and records the call, which fails the test at teardown. A
  test's fake Slurm goes on top of it, so ``monkeypatch.undo()`` lands on the
  stub, not on the real Slurm. (store.py calls squeue directly in one place,
  outside launcher.slurm_run; the stub does not cover that call.)

Each guard has its own MonkeyPatch, which a test's ``monkeypatch.undo()``
does not undo. Neither depends on ``monkeypatch``, and both sort before
``pm_root``, so both are set up before it and torn down after it and after
every fixture of a test module (``_writable_tmp`` included).
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from analysis.paper_memory import launcher, paths

_REAL_ROOT = paths.root


@pytest.fixture(autouse=True)
def _store_stays_temporary(tmp_path):
    """Wrap ``paths.root`` so a root outside ``tmp_path`` fails the test
    (``pytest.fail``, a BaseException that an ``except Exception`` cannot
    swallow). Every store path this process computes comes from
    ``paths.root()``, read at call time, and a subprocess a test starts
    inherits PM_ROOT after the launcher has read the run's records through
    it. The path is computed, never touched, so the failure comes before any
    write. Yields the list of roots it refused."""
    left: list[Path] = []

    def root() -> Path:
        r = _REAL_ROOT()
        if r != tmp_path and tmp_path not in r.parents:
            left.append(r)
            pytest.fail(f"the store resolved to {r}, outside this test's {tmp_path} (did the "
                        "test undo conftest's PM_ROOT?)", pytrace=True)
        return r

    guard = pytest.MonkeyPatch()
    guard.setattr(paths, "root", root)
    try:
        yield left
    finally:
        guard.undo()
    assert not left, f"the store resolved outside the test's directory: {left}"


class RefusedSlurm:
    """launcher.slurm_run while no test fake is in place: runs nothing,
    records the command and raises FileNotFoundError, as if Slurm were not
    installed."""

    def __init__(self):
        self.calls: list[list[str]] = []

    def __call__(self, cmd, input=None, timeout=120):
        self.calls.append([str(c) for c in cmd])
        raise FileNotFoundError(f"tests never run Slurm ({cmd[0]} refused by conftest)")


@pytest.fixture(autouse=True)
def _slurm_stays_fake():
    """Stub launcher.slurm_run for the whole test; fail at teardown if
    anything reached the stub. Yields the stub."""
    stub = RefusedSlurm()
    guard = pytest.MonkeyPatch()
    guard.setattr(launcher, "slurm_run", stub)
    try:
        yield stub
    finally:
        guard.undo()
    assert not stub.calls, f"commands reached Slurm with no test fake in place: {stub.calls}"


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
