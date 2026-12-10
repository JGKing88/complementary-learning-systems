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
  xi parity test read a built store and the real runs root. An audit hook
  fails it at any write there through Python's I/O and os calls (an open
  for writing, a rename, unlink, rmdir, mkdir, link, chmod, utime or
  truncate). C extensions that write by themselves (torch.save's zip
  writer, sqlite3) raise no audit event, and child processes are not
  covered either.
- ``_slurm_stays_fake`` puts a stub in place of ``launcher.slurm_run`` that
  runs nothing and records the call, which fails the test at teardown. A
  test's fake Slurm goes on top of it, so ``monkeypatch.undo()`` lands on the
  stub, not on the real Slurm.
- ``_store_runs_no_slurm`` does the same for ``store.slurm_run``, the store's
  one Slurm call (B4/B5 round 15 item 4): it raises and records.
- The child Slurm covers child processes (the fake trainer under run_link,
  a protocol driver under a worker, a slow test's train_navigate), which
  the two stubs above do not reach (B7 round 19 item 9). ``pytest_configure``
  puts a directory first on the test process's PATH before any fixture of
  any scope runs or any test module is imported (round 19b item 8), so a
  module-scoped fixture's child and a child given an environment captured
  at import find it too. It holds a squeue that answers at once as Slurm
  does for a job it has forgotten, and the other Slurm commands, which run
  nothing and exit 1. Every call is logged. ``child_slurm`` (autouse) fails
  a test at teardown when a child ran any command but squeue during it, and
  ``pytest_sessionfinish`` fails the run when any such call is in the log
  (a module-scoped fixture's, say). A test that needs another answer puts
  its own commands before it on PATH (test_pm_run_dir does).

Each guard has its own MonkeyPatch, which a test's ``monkeypatch.undo()``
does not undo. None depends on ``monkeypatch``, and all sort before
``pm_root``, so all are set up before it and torn down after it and after
every fixture of a test module (``_writable_tmp`` included). paths.root()
also refuses the real store under pytest (``paths.RealStoreUnderTest``).
Tests still never call ``monkeypatch.undo()``; ``pytest.MonkeyPatch.context()``
ends a change inside a test.
"""
from __future__ import annotations

import contextlib
import os
import shutil
import tempfile
import threading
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
    _child_slurm_on()


# B7 round 19 item 9, round 19b item 8: the Slurm commands every child
# process of the test run finds first on PATH (the module docstring).
CHILD_SLURM = ("squeue", "sbatch", "scancel", "sacct", "scontrol", "srun", "salloc", "sinfo")
_CHILD_SLURM: dict = {}


def _child_slurm_on() -> None:
    """Write the child Slurm commands into a new directory and put it first
    on this process's PATH, once per test run. Each command logs one line,
    ``name<TAB>arguments<TAB>PYTEST_CURRENT_TEST`` (pytest sets that in
    setup, call and teardown, and a child inherits it)."""
    if _CHILD_SLURM:
        return
    d = Path(tempfile.mkdtemp(prefix="pm_child_slurm_"))
    log = d / "calls.log"
    log.touch()
    for name in CHILD_SLURM:
        say = ("slurm_load_jobs error: Invalid job id specified" if name == "squeue"
               else f"{name}: refused by conftest (a test's child runs no Slurm command)")
        cmd = d / name
        cmd.write_text("#!/bin/sh\n"
                       f'printf "%s\\t%s\\t%s\\n" "{name}" "$*" "$PYTEST_CURRENT_TEST" '
                       f'>> "{log}"\necho "{say}" >&2\nexit 1\n')
        cmd.chmod(0o755)
    _CHILD_SLURM.update(dir=d, log=log, path=os.environ.get("PATH", ""))
    os.environ["PATH"] = f"{d}{os.pathsep}{_CHILD_SLURM['path']}"


def _child_slurm_refused(lines: list[str]) -> list[str]:
    return [ln for ln in lines if ln.split("\t", 1)[0] != "squeue"]


def pytest_sessionfinish(session, exitstatus):
    """Fail the run when a child ran a Slurm command other than squeue at
    any point, a module-scoped fixture's child included."""
    log = _CHILD_SLURM.get("log")
    if log is None or not log.exists():
        return
    refused = _child_slurm_refused(log.read_text().splitlines())
    if refused:
        tr = session.config.pluginmanager.get_plugin("terminalreporter")
        if tr is not None:
            tr.write_line(f"conftest: child processes ran Slurm commands: {refused}", red=True)
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


def pytest_unconfigure(config):
    if _CHILD_SLURM:
        os.environ["PATH"] = _CHILD_SLURM["path"]
        shutil.rmtree(_CHILD_SLURM["dir"], ignore_errors=True)
        _CHILD_SLURM.clear()


@pytest.fixture(autouse=True)
def _store_stays_temporary(tmp_path, request):
    """Wrap ``paths.root`` and ``runs_root`` so a root outside ``tmp_path``
    fails the test (``pytest.fail``, a BaseException that an ``except
    Exception`` cannot swallow), and point CLS_RUNS at ``tmp_path/cls_runs``.
    Every store path this process computes comes from ``paths.root()``, read
    at call time, and a subprocess a test starts inherits PM_ROOT and
    CLS_RUNS. The path is computed, never touched, so the failure comes
    before any write.

    The one opt-out is ``@pytest.mark.reads_real_store("VAR")``, for a test
    that checks files built in a real store (the slow xi parity test reads
    tables, streams and the scaffold's source run). Its store root may also
    lie under the directory the environment variable VAR names when the root
    is read, and its runs root is the real one, cls_paths.DEFAULT_RUNS_ROOT,
    whatever the shell exports. Any write under either fails the test
    before it happens (``_refuse_writes``, an audit hook). Yields the roots
    it refused and the paths it refused writes to."""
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
        _refuse_writes(real, tmp_path, left)
    try:
        yield left
        if not any(_inside(Path(cls_paths.RUNS_ROOT), a) for a in [tmp_path, *real()]):
            left.append(Path(cls_paths.RUNS_ROOT))
    finally:
        _AUDIT["on"] = None
        guard.undo()
    assert not left, ("a root resolved outside the test's directory, or a reads_real_store "
                      f"test wrote under a real root: {left}")


# The write guard of a reads_real_store test is a Python audit hook
# (sys.addaudithook), so it sees the writes this process makes through
# Python's I/O and os calls, whichever Python function makes them. A C
# extension that writes by itself (torch.save's zip writer, sqlite3) raises
# no audit event. Python cannot remove an audit hook: conftest adds one at
# the first marked test, and it acts only while _AUDIT["on"] holds that
# test's roots. _BUSY marks a thread inside the hook's own check, per
# thread, so a write from another thread meanwhile is still checked.
# _WRITE_EVENTS maps each audit event that writes to the arguments that
# name a written path, each with the dir_fd argument that a relative path
# is read against.
_AUDIT: dict = {"on": None, "added": False}
_BUSY = threading.local()
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
_WRITE_EVENTS = {
    "os.rename": ((0, 2), (1, 3)),       # os.replace raises os.rename too
    "os.remove": ((0, 1),),              # os.unlink too
    "os.rmdir": ((0, 1),),
    "os.mkdir": ((0, 2),),
    "os.symlink": ((1, 2),),             # the link it makes, not its target
    "os.link": ((0, 2), (1, 3)),         # a hard link shares the file it links
    "os.chmod": ((0, 2),),
    "os.chown": ((0, 3),),
    "os.utime": ((0, 3),),
    "os.truncate": ((0, None),),
    "shutil.rmtree": ((0, 1),),
}


def _written(event: str, args: tuple) -> list[str]:
    """The absolute paths audit event ``event`` writes; [] for a read, a
    file descriptor or any other event."""
    if event == "open":
        path, mode, flags = (tuple(args) + (None, None, None))[:3]
        write = (isinstance(mode, str) and any(c in mode for c in "wax+")) or \
            (isinstance(flags, int) and bool(flags & _WRITE_FLAGS))
        spots = [(path, None)] if write else []
    else:
        spots = [(args[i], args[fd] if fd is not None and fd < len(args) else None)
                 for i, fd in _WRITE_EVENTS.get(event, ()) if i < len(args)]
    out = []
    for p, fd in spots:
        if not isinstance(p, (str, bytes, os.PathLike)):
            continue
        p = os.fsdecode(p)
        if not os.path.isabs(p) and isinstance(fd, int) and fd >= 0:
            try:
                p = os.path.join(os.readlink(f"/proc/self/fd/{fd}"), p)
            except OSError:
                pass
        if event == "os.mkdir" and os.path.isdir(p):
            continue                     # it fails with FileExistsError and changes nothing
        out.append(os.path.abspath(p))
    return out


def _real_write(p: str, real: list[Path], own: Path) -> str | None:
    """Where a write to ``p`` lands under one of the real roots, or None:
    by its path as given or with links resolved, the nearest root that
    holds it is a real one, not the test's own ``tmp_path``. A write to
    Python's bytecode cache goes through, as given and with links resolved
    (``__pycache__`` in both): the import system makes it, not the test."""
    if all("__pycache__" in Path(q).parts for q in (p, os.path.realpath(p))):
        return None
    roots = [(Path(form), kind) for kind, rs in (("own", [own]), ("real", real)) for r in rs
             for form in {os.path.abspath(r), os.path.realpath(r)}]
    for q in dict.fromkeys([p, os.path.realpath(p)]):
        hits = [(len(r.parts), kind) for r, kind in roots if _inside(Path(q), r)]
        if hits and max(hits)[1] == "real":
            return p if q == p else f"{p} -> {q}"
    return None


def _audit(event: str, args: tuple) -> None:
    on = _AUDIT["on"]
    if on is None or getattr(_BUSY, "on", False) or \
            (event != "open" and event not in _WRITE_EVENTS):
        return
    _BUSY.on = True
    try:
        real = on["real"]()
        hits = [(p, _real_write(p, real, on["own"])) for p in _written(event, args)]
        bad = [where for _p, where in hits if where]
    finally:
        _BUSY.on = False
    if bad:
        on["refused"].extend(Path(p) for p, where in hits if where)
        pytest.fail(f"a reads_real_store test tried {event} on {', '.join(bad)}, a write "
                    f"under the real roots {[str(r) for r in real]}", pytrace=True)


def _refuse_writes(real, own: Path, refused: list[Path]) -> None:
    """For a ``reads_real_store`` test: every write this process makes
    through Python's I/O and os calls under one of the roots ``real()``
    returns fails the test before it happens (``pytest.fail``, which an ``except OSError`` or ``except
    Exception`` cannot swallow), and the path goes in ``refused``, which
    fails the test at teardown even if something caught the failure. A
    write is an open for writing (open, os.open, an append), os.rename and
    os.replace, os.remove and os.unlink, os.rmdir, a mkdir that would create
    a directory, os.symlink, os.link, os.chmod, os.chown, os.utime,
    os.truncate and shutil.rmtree. Its own ``tmp_path`` stays writable.
    The hook does not see a C extension that writes by itself (torch.save's
    zip writer, sqlite3) or a child process."""
    if not _AUDIT["added"]:
        import sys
        sys.addaudithook(_audit)
        _AUDIT["added"] = True
    _AUDIT["on"] = {"real": real, "own": own, "refused": refused}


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
    # pm launch looks for a snapshot to reuse in CLS_CODE_ROOT (B7 round 21),
    # and snapshot_code.sh writes there: never the real code directory.
    monkeypatch.setenv("CLS_CODE_ROOT", str(tmp_path / "code"))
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
    caught still fails the test at teardown. Child processes are not
    covered here: ``child_slurm`` gives them a fake squeue on PATH, and a
    test with a real train_navigate puts its own first. Yields the list of
    commands refused."""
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


@contextlib.contextmanager
def child_slurm_check(log: Path):
    """AssertionError at the exit when a child process ran a Slurm command
    other than squeue between the entry and the exit (the log's lines added
    meanwhile)."""
    start = log.stat().st_size
    yield
    with log.open() as f:
        f.seek(start)
        refused = _child_slurm_refused(f.read().splitlines())
    assert not refused, f"a child process ran Slurm commands: {refused}"


@pytest.fixture(autouse=True)
def child_slurm():
    """B7 round 19 item 9: the child Slurm's log (the module docstring),
    whose directory holds the commands; a child that ran any Slurm command
    but squeue during the test fails it at teardown. The stubs of
    launcher.slurm_run and store.slurm_run hold in the test's own process
    only, so a child's store (TrainingHook.start asking squeue whether the
    previous link's job still runs) ran the cluster's squeue, and the
    cluster's answer and timing decided the test: a squeue that timed out
    twice left the old heartbeat live, and the start refused. A census of
    the whole suite at b5b20a6 (job 31695581) found three such calls, all
    squeue, from test_launcher's time-limit test and test_watchdog's
    hung-trainer test. Since round 19b the commands are on PATH from
    ``pytest_configure``, for the whole run; this fixture only checks."""
    log = _CHILD_SLURM["log"]
    with child_slurm_check(log):
        yield log
