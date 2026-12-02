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


def root() -> Path:
    """The store's root, read at call time so a test can point it elsewhere."""
    env = os.environ.get("PM_ROOT")
    return Path(env).expanduser() if env else runs_root() / "paper_memory"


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


def capacity_dir() -> Path:
    """T5's Hebbian capacity results (B19). They feed the keys experiment and
    the main Agent-HaSH section, not Figure 6."""
    return root() / "capacity"
