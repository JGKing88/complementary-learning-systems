"""Where the results store lives (runbook §6).

The store's root is ``$CLS_RUNS/paper_memory`` (``cls_paths.runs_root()``),
that is ``/orcd/pool/003/jackking/cls_runs/paper_memory``. ``PM_ROOT``
overrides it, and tests set ``PM_ROOT`` to a temporary directory so that no
test writes to the real store.

Every module reads its paths from here, so the layout is written down once.
"""
from __future__ import annotations

import os
from pathlib import Path

from cls_paths import figures_dir as cls_figures_dir
from cls_paths import runs_root


class RealStoreUnderTest(RuntimeError):
    """A process under pytest asked for the store's root with no PM_ROOT."""


def root() -> Path:
    """The store's root, read at call time so a test can point it elsewhere.

    Under pytest (PYTEST_CURRENT_TEST is set, in the test process and in the
    children that inherit its environment) a missing PM_ROOT raises
    RealStoreUnderTest instead of falling back to the real store. The
    conftest sets PM_ROOT for every test, but a ``monkeypatch.undo()`` in a
    test undoes it too, and on 12-04 a teardown that then walked this root
    made the real store's complete run directories writable (B4/B5 round
    15 item 5). pytest itself never clears the variable, so the refusal
    holds whatever a test undoes."""
    env = os.environ.get("PM_ROOT")
    if env:
        return Path(env).expanduser()
    if os.environ.get("PYTEST_CURRENT_TEST"):
        raise RealStoreUnderTest(
            "PM_ROOT is not set inside a pytest run "
            f"({os.environ['PYTEST_CURRENT_TEST']}); the store's root would fall back to "
            f"the real store {runs_root() / 'paper_memory'}. Tests use a temporary store "
            "(conftest's pm_root); a monkeypatch.undo() also undoes its PM_ROOT")
    return runs_root() / "paper_memory"


def contract_dir() -> Path:
    return root() / "contract"


def streams_dir() -> Path:
    return root() / "streams"


def testsets_dir(stream: int) -> Path:
    return root() / "testsets" / f"s{stream}"


def grids_dir() -> Path:
    return root() / "grids"


def queue_dir() -> Path:
    return root() / "queue"


def runs_dir() -> Path:
    return root() / "runs"


def run_dir(run_id: str) -> Path:
    return runs_dir() / run_id


def index_dir() -> Path:
    return root() / "index"


def figures_dir() -> Path:
    """Figures go under the repo's figure root, not the store (cls_paths
    owns every output directory name)."""
    return cls_figures_dir() / "paper_memory"


def status_dir() -> Path:
    return root() / "status"


def xi_tables_dir() -> Path:
    return root() / "xi_tables"


def grid_tables_dir() -> Path:
    """Per-arena grid-code tables for the grid arm (B23), beside xi's."""
    return root() / "grid_tables"


def diagnostics_dir() -> Path:
    """Diagnostics that read store checkpoints and write nothing else in the
    store (B21's goal decoder writes under ``diagnostics/goal_decode``)."""
    return root() / "diagnostics"


def capacity_dir() -> Path:
    """T5's Hebbian capacity results (B19). They feed the keys experiment and
    the main Agent-HaSH section, not Figure 6."""
    return root() / "capacity"


def results_sync_dir() -> Path:
    """One record per ``pm results-sync`` (B20): time, commit, tree, file
    count, pushed or not. The only place in the store the sync writes."""
    return status_dir() / "results_sync"


def results_repo_dir() -> Path:
    """The bare git repository that holds the ``paper-memory-results`` branch,
    the nightly copy of the store's small files (runbook §6, B20).

    It sits beside the store, not in it, and takes the store's directory name,
    so each store has its own: the real store's is
    ``/orcd/pool/003/jackking/cls_runs/paper_memory_results.git``, on the pool
    because home has a file quota, and a scratch store under PM_ROOT gets a
    scratch repository next to it."""
    r = root()
    return r.parent / f"{r.name}_results.git"
