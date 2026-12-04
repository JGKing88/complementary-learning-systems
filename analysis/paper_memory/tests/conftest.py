"""Every test in this package writes to a temporary store, never the pool, and
sees no Slurm job of the shell running it.

The guards below hold whatever a test does with its own ``monkeypatch``. On
2026-12-04 a draft of a watchdog test called ``monkeypatch.undo()``, which
also undid ``pm_root``'s PM_ROOT, and the rest of the test ran against the
real store: a pass wrote status/status.json and status/watchdog_state.json
there (the coordinator moved both to status/retired_b8_test_20261204T110319Z/),
and test_launcher's ``_writable_tmp`` teardown walked the real store and made
three complete T1 run directories user-writable (the coordinator made them
read-only again with store.make_readonly; they validate). At 14:44 a B4/B5
test's undo did the same to the store's 6 complete run directories through
test_store's teardown.

- ``_store_stays_temporary`` fails a test whose store root resolves outside
  its temporary directory, before any file there is touched. It also points
  CLS_RUNS (the environment variable, ``cls_paths.RUNS_ROOT`` and
  ``runs_root()``) at the temporary directory, so logs and the default
  store root stay there too, and fails a test whose runs root leaves it.
  Its one opt-out, ``@pytest.mark.reads_real_store("VAR")``, lets the slow
  xi parity test read a built store and the real runs root, and fails it
  at any write there.
- ``_slurm_stays_fake`` puts a stub in place of ``launcher.slurm_run`` that
  runs nothing and records the call, which fails the test at teardown. A
  test's fake Slurm goes on top of it, so ``monkeypatch.undo()`` lands on the
  stub, not on the real Slurm.
- ``_store_runs_no_slurm`` does the same for ``store.slurm_run``, the store's
  one Slurm call (B4/B5 round 15 item 4): it raises and records.

Each guard has its own MonkeyPatch, which a test's ``monkeypatch.undo()``
does not undo. None depends on ``monkeypatch``, and all sort before
``pm_root``, so all are set up before it and torn down after it and after
every fixture of a test module (``_writable_tmp`` included). paths.root()
also refuses the real store under pytest (``paths.RealStoreUnderTest``).
Tests still never call ``monkeypatch.undo()``; ``pytest.MonkeyPatch.context()``
ends a change inside a test.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

import cls_paths
from analysis.paper_memory import launcher, paths, store

_REAL_ROOT = paths.root
_REAL_RUNS_ROOT = cls_paths.runs_root


def _inside(p: Path, tmp_path: Path) -> bool:
    return p == tmp_path or tmp_path in p.parents


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "reads_real_store(var): the test reads, and never writes, the store "
        "whose root the environment variable var names and the real runs root "
        "(conftest's _store_stays_temporary)")


@pytest.fixture(autouse=True)
def _store_stays_temporary(tmp_path, request):
    """Wrap ``paths.root`` and ``runs_root`` so a root outside ``tmp_path``
    fails the test (``pytest.fail``, a BaseException that an ``except
    Exception`` cannot swallow), and point CLS_RUNS at ``tmp_path/cls_runs``.
    Every store path this process computes comes from ``paths.root()``, read
    at call time, and a subprocess a test starts inherits PM_ROOT and
    CLS_RUNS. The path is computed, never touched, so the failure comes
    before any write. Yields the list of roots it refused.

    The one opt-out is ``@pytest.mark.reads_real_store("VAR")``, for a test
    that checks files built in a real store (the slow xi parity test reads
    tables, streams and the scaffold's source run). Its store root may also
    lie under the directory the environment variable VAR names when the root
    is read, and its runs root is the real one, cls_paths.DEFAULT_RUNS_ROOT,
    whatever the shell exports. It writes nothing under either: the store's
    and xi_tables' writes and ``os.chmod`` fail the test for a path there
    (``_refuse_writes``)."""
    left: list[Path] = []
    mark = request.node.get_closest_marker("reads_real_store")
    runs = tmp_path / "cls_runs" if mark is None else cls_paths.DEFAULT_RUNS_ROOT

    def real() -> list[Path]:
        """The real roots a reads_real_store test reads: none for any other."""
        if mark is None:
            return []
        named = os.environ.get(mark.args[0])
        return [runs] + ([Path(named).expanduser()] if named else [])

    def check(r: Path, what: str) -> Path:
        if not any(_inside(Path(r), a) for a in [tmp_path, *real()]):
            left.append(Path(r))
            pytest.fail(f"the {what} resolved to {r}, outside this test's {tmp_path} (did "
                        "the test undo conftest's PM_ROOT or CLS_RUNS?)", pytrace=True)
        return r

    def root() -> Path:
        return check(_REAL_ROOT(), "store")

    def runs_root() -> Path:
        return check(_REAL_RUNS_ROOT(), "runs root (CLS_RUNS)")

    guard = pytest.MonkeyPatch()
    guard.setenv("CLS_RUNS", str(runs))
    guard.setattr(cls_paths, "RUNS_ROOT", runs)
    guard.setattr(cls_paths, "runs_root", runs_root)
    guard.setattr(paths, "runs_root", runs_root)
    guard.setattr(paths, "root", root)
    if mark is not None:
        _refuse_writes(guard, real)
    try:
        yield left
        if not any(_inside(Path(cls_paths.RUNS_ROOT), a) for a in [tmp_path, *real()]):
            left.append(Path(cls_paths.RUNS_ROOT))
    finally:
        guard.undo()
    assert not left, f"a root resolved outside the test's directory: {left}"


def _refuse_writes(guard: pytest.MonkeyPatch, real) -> None:
    """For a ``reads_real_store`` test: the store's writes (``store._atomic``,
    under every atomic_write_*, ``write_into_run``, ``link_log``,
    ``make_readonly``), xi_tables' ``write_atomic`` and ``os.chmod`` fail the
    test for a path under one of the roots ``real()`` returns, before they
    touch it."""
    from analysis.paper_memory import xi_tables

    def wrap(owner, name: str, where=lambda t: t):
        real_fn = getattr(owner, name)

        def refused(target, *args, **kwargs):
            p = where(target)
            if isinstance(p, (str, bytes, os.PathLike)):
                p = Path(os.path.abspath(os.fsdecode(p)))
                if any(_inside(p, r) for r in real()):
                    pytest.fail(f"a reads_real_store test called {name}({target}), a write "
                                f"under the real roots {real()}", pytrace=True)
            return real_fn(target, *args, **kwargs)

        guard.setattr(owner, name, refused)

    for name in ("_atomic", "make_readonly"):
        wrap(store, name)
    for name in ("write_into_run", "link_log"):           # their first argument is a run
        wrap(store, name, store.run_path)
    wrap(xi_tables, "write_atomic")
    wrap(os, "chmod")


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
def _store_runs_no_slurm():
    """The store's Slurm calls (squeue) all go through store.slurm_run (B4/B5
    round 15 item 4); a test that needs an answer stubs it or
    store._squeue_states. Anything else raises here, loudly: not an OSError,
    which _squeue_states would read as "squeue failed". The stub has its own
    MonkeyPatch, so a test's undo lands on it, and a call that something
    caught still fails the test at teardown. Child processes (a real
    train_navigate) are not covered; their tests put a fake squeue on PATH.
    Yields the list of commands refused."""
    refused: list[list[str]] = []

    def refuse(cmd, *args, **kwargs):
        refused.append([str(c) for c in cmd])
        raise SlurmCalledInTest(f"a test ran {list(cmd)} through store.slurm_run; stub "
                                "store.slurm_run or store._squeue_states")

    guard = pytest.MonkeyPatch()
    guard.setattr(store, "slurm_run", refuse)
    try:
        yield refused
    finally:
        guard.undo()
    assert not refused, f"commands reached store.slurm_run with no stub: {refused}"
