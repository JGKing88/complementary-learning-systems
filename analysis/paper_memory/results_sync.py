"""The nightly copy of the store's small files to a git branch (runbook §6, B20).

    scripts/pm results-sync              # copy, commit and push
    scripts/pm results-sync --no-push    # copy and commit in the results repository only
    scripts/pm results-sync --dry-run    # print the files and the tree; write nothing
    scripts/pm results-sync --start [--dry-run] [--snapshot DIR]
                                         # start the nightly chain (once, by hand)
    scripts/pm results-sync --chain      # what each job of the chain runs
    scripts/pm results-sync --status     # the records read; exit 1 unless all is ok

The pool is not under git. This command copies the store's small files into
the tree of the branch ``paper-memory-results`` at
``results/paper_memory/<the same relative path>``, commits when that tree
changed, and pushes the branch, so the record of what ran and what it scored
is versioned. Large arrays and checkpoints stay on the pool.

**The copy set.** Relative to the store's root (``paths.root()``), exactly:

- ``runs/<run id>/manifest.json`` and ``runs/<run id>/summary.json``;
- ``index/runs.csv``;
- every file under ``grids/`` and under ``contract/``, ``contract/retired/``
  included;
- ``testsets/s<stream>/sha256.json``, the test-set hash lists;
- ``diagnostics/goal_decode/<training>@<label>/<sets>/summary.json`` and
  ``summary.md``, the goal decoder's summaries (B21);
- ``probes/<grid>/<axis>/<run>/run.json``, ``lifetime_ppo.jsonl`` and
  ``arena_hashes.jsonl``, the PPO grid's probe runs (B16): what each ran and
  the records ``ppo_grid.probe_center`` reads.

Heartbeats, records (``.npz``, the decoder's ``trials.npz`` included),
checkpoints, logs, the probes' ``world.json``, the queue, status files,
streams, xi tables, capacity results, the test sets and their provenance all
stay out.

**Guards.** The walk opens each directory and file relative to its parent's
descriptor with ``O_NOFOLLOW``, so it never follows a symlink. It refuses, by
name, a symlink anywhere the copy set reaches (a top-level directory such as
grids/, a run directory, a listed file, anything under grids/ or contract/),
a listed name that is not a regular file (a directory called manifest.json,
say), a file over ``MAX_FILE_BYTES``, an array or checkpoint suffix, a suffix
not in ``TEXT_SUFFIXES``, and a file holding a NUL byte. It adds up the bytes
as it reads and refuses at the file that takes the copy set over
``MAX_TOTAL_BYTES``, before it reads any further. A refusal commits nothing.
It leaves out, and lists, the temporary files of the store's atomic writes
(``.<name>.<...>.tmp``) and the entries of runs/ that are not directories. A
run's ``log`` symlink is never opened: the walk opens only the two listed
names in a run directory.

**Git.** The branch lives in its own bare repository,
``paths.results_repo_dir()``, beside the store on the pool. Every git call
names the directory it works on with ``--git-dir`` and runs inside it: the
results repository (under a temporary name while ``_create`` makes it), or,
for the bareness check, a local remote. No call runs in the caller's
directory. Every call runs with ``-c core.hooksPath=/dev/null``, so no hook
of the results repository runs (a local bare remote's own receive-side
hooks, such as post-receive, do run: git runs them in that repository), and
with git's system and global config switched off (``GIT_CONFIG_NOSYSTEM=1``,
``GIT_CONFIG_GLOBAL=/dev/null``), so no setting in /etc/gitconfig,
~/.gitconfig or $XDG_CONFIG_HOME/git/config applies: no url rewrite
(``insteadOf``, ``pushInsteadOf``), hook path, init template, object format
or signing rule. The results repository's own config may hold only the keys
it holds when the sync made it (``FRESH_CONFIG_KEYS``, listed by ``git
config --local --no-includes --list``); a repository with any other key
(``include.path``, ``url.*``, ``core.sshCommand``, ``core.hooksPath``) is
refused, naming the key, before the sync writes anything. The caller's
``GIT_*`` variables are removed except ``GIT_SSH``, ``GIT_SSH_COMMAND``,
``GIT_SSH_VARIANT`` and
``GIT_ASKPASS``, so no call can reach the repository, index, HEAD or stash
of the checkout the command runs from, and no ``git -c`` setting passed
through the environment (``GIT_CONFIG_COUNT``, ``GIT_CONFIG_PARAMETERS``)
applies. The repository is made with an empty template (``--template=``),
so it holds no hook. No call uses an index or a work tree. Python reads the
files and hashes every blob and tree in git's object format; ``git
hash-object -w`` writes each object the repository lacks, and the sync stops
if git's hash of any object differs from its own. Every file has mode
100644, so the tree depends only on the copied paths and bytes, and the same
store gives the same tree in any repository. When the branch tip already has
that tree the sync makes no commit. Otherwise ``git commit-tree`` makes one
on the tip, and ``git update-ref`` moves the branch only if the tip is still
the one the sync read. A lock file left by a killed sync stops the move, and
the error names the file for a person to remove. The branch is an orphan:
its first commit has no parent, and its tree holds only ``results/``.

**Push.** ``git push --porcelain <remote> REFSPEC``, where ``REFSPEC`` is the
fixed ``refs/heads/paper-memory-results:refs/heads/paper-memory-results``,
with ``-c protocol.allow=never`` and one transport allowed: ssh for the
origin, the local transport (``protocol.file.allow=always``) for a path.
No function takes a ref name, and ``_checked_refspec`` refuses any refspec
built from ``BRANCH`` that is not ``REFSPEC`` or does not push ``REF`` (the
ref the commits go to), and main or master outright. There is no ``+``, so
git never forces, and the code never adds ``--force``. A rejected push
(someone else moved the remote branch) is reported and recorded, never
retried and never forced. Every sync pushes the branch tip, so a sync killed
between its commit and its push leaves a commit that the next sync pushes.
The remote is ``PM_RESULTS_REMOTE`` if set, else the origin ``REMOTE``, and
only two kinds pass (``remote_url``): ``REMOTE`` exactly, from the real store
and never under pytest, and the absolute path of an existing bare repository
on this machine. Everything else is refused before any write. ``--no-push``
never contacts a remote.

**Records.** Every sync but a dry run writes one JSON record into
``paths.results_sync_dir()`` (``status/results_sync/`` in the store) by
atomic rename: start time (``time``) and finish time (``finished``),
outcome, commit, tree, file count, run count, the index's sha256, whether
the push went through, and the temporary directories that killed syncs left
beside the repository (``leftovers``, reported, never removed). A refused or
failed sync gets a record too, with the error, and so does a duplicate link
of the chain (outcome "duplicate"). A link's record also says what it did
about its successor. Nothing else in the store is written. After each sync
the results repository's loose objects go into its one pack, so it stays a
few files: the pool caps files as well as bytes. A write that the file
system refuses for its quota (EDQUOT, ENOSPC) fails with an error that says
so.

``latest_status()`` reads the records (``SyncStatus``: the latest sync's
outcome, whether it pushed, its finish time and error, when a push last
went through, whether that is over STALE_AFTER_S ago, the newest link's
successor, and whether all of it is in order), and ``--status`` prints it,
exiting 1 unless all is in order. ``alert()`` is the watchdog's check of
the same at every pass.

**The nightly chain.** ``--start`` submits a 1-CPU job named
``pm-results-sync`` on mit_normal, with a 10 minute limit, that begins at the
next 06:00 UTC and runs ``scripts/pm results-sync --chain`` from a code
snapshot (``scripts/snapshot_code.sh``, made after the queue check), so it
copies the real store to the origin. ``env -u`` in the job's command drops
``PM_ROOT``, ``CLS_RUNS``, ``PM_RESULTS_REMOTE`` and every ``GIT_*``,
``SSH_*``, ``PM_*`` and ``SBATCH_*`` variable the submitter had (sbatch
itself runs without ``SBATCH_*``, which it reads as options), and every link
logs to ``CHAIN_LOG``. The job first submits its successor from the same snapshot,
beginning at the next 06:00 UTC, and then syncs, so a failed night does not
end the chain. No link is submitted while another ``pm-results-sync`` job of
this user is pending. A link that finds one started with a lower job id does
not sync (outcome "duplicate") and submits the successor only if no link is
pending, both now and DUPLICATE_RECHECK_S later.
``scancel --name=pm-results-sync -u $USER`` stops the chain.
"""
from __future__ import annotations

import contextlib
import errno
import hashlib
import json
import os
import re
import shutil
import socket
import stat
import subprocess
import sys
import time
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from functools import cached_property
from pathlib import Path

import cls_paths

from . import launcher, paths, store, testsets

BRANCH = "paper-memory-results"
REF = "refs/heads/paper-memory-results"
REFSPEC = "refs/heads/paper-memory-results:refs/heads/paper-memory-results"
FORBIDDEN_BRANCHES = frozenset({"main", "master"})

# The prefix of every path in the branch's tree. It names a place inside git's
# tree, not a directory on disk.
TREE_PREFIX = "results/paper_memory"

REMOTE = "git@github.com:JGKing88/complementary-learning-systems.git"
REMOTE_ENV = "PM_RESULTS_REMOTE"

# Today runs.csv is 2 KB for 10 runs and a manifest about 15 KB, so 2,600 runs
# come to about 0.5 MB of index and 40 MB of manifests and summaries.
MAX_FILE_BYTES = 8 << 20
MAX_TOTAL_BYTES = 256 << 20
TEXT_SUFFIXES = frozenset({".json", ".jsonl", ".csv", ".sha256", ".yaml", ".yml", ".md",
                           ".txt"})
# The goal decoder's (B21) summaries, in diagnostics/goal_decode/<training>@<label>/<sets>/:
# goal_decode.SUMMARY and goal_decode.TABLE_MD, not its trials.npz. The names
# are written out here so the sync does not import the decoder (and torch).
GOAL_DECODE_DIR = "goal_decode"
GOAL_DECODE_FILES = ("summary.json", "summary.md")
# The PPO grid's probe runs (B16; ppo_grid.probe_dir), in probes/<grid>/<axis>/<run>/:
# each run's run.json, its records (lifetime_ppo.RECORD_NAME, which
# ppo_grid.probe_center reads) and its arena hashes, not its log, world.json
# or checkpoints.
PROBES_DIR = "probes"
PROBE_FILES = ("run.json", "lifetime_ppo.jsonl", "arena_hashes.jsonl")
ARRAY_SUFFIXES = frozenset({".npz", ".npy", ".pt", ".pth", ".ckpt", ".pkl", ".pickle",
                            ".h5", ".hdf5", ".safetensors", ".bin", ".gz", ".zip", ".tar"})

AUTHOR = ("pm results-sync", "pm-results-sync@invalid")
STORE_KEY = "pmresultssync.store"     # in the results repository's config
# Every key the results repository's own config holds when _create made it, as
# ``git config --local --list`` names them. _check refuses a repository whose
# config holds any other key (include.*, url.*, core.sshCommand, core.hooksPath).
FRESH_CONFIG_KEYS = frozenset({"core.repositoryformatversion", "core.filemode", "core.bare",
                               "core.logallrefupdates", STORE_KEY})
GIT_TIMEOUT_S = 120
PUSH_TIMEOUT_S = 600
ZERO_SHA = "0" * 40
_KEEP_GIT_ENV = frozenset({"GIT_SSH", "GIT_SSH_COMMAND", "GIT_SSH_VARIANT", "GIT_ASKPASS"})
# Options before every git command: no hook runs, from any directory.
_GIT_OPTS = ("-c", "core.hooksPath=/dev/null")
_STREAM_DIR = re.compile(r"^s(?:0|[1-9][0-9]*)$")
_DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
_FILE_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK

# The nightly chain (runbook §11): one job a night, each submitting the next.
CHAIN_NAME = "pm-results-sync"
CHAIN_PARTITION = "mit_normal"
CHAIN_TIME = "00:10:00"
CHAIN_CPUS = 1
CHAIN_MEM_GB = 2
CHAIN_HOUR_UTC = 6
# Every link writes here, the first one too, whatever CLS_RUNS the starter had:
# the logs directory's name (cls_paths.logs_dir) under the real runs root.
CHAIN_LOG = cls_paths.DEFAULT_RUNS_ROOT / cls_paths.logs_dir().name / "pm_results_sync_%j.out"
# Unset in the chain's job, so it copies the real store to the origin.
CHAIN_UNSET = ("PM_ROOT", "CLS_RUNS", REMOTE_ENV)
# Also unset in the chain's job: every variable of the submitting process
# with one of these prefixes (chain_command).
CHAIN_DROP_PREFIXES = ("GIT_", "SSH_", "PM_", "SBATCH_")
# A link in one of these states has started, so a link with a higher job id
# that sees it is a duplicate (_check_queue).
CHAIN_STARTED_STATES = frozenset({"CONFIGURING", "RUNNING"})
# A successor's squeue check is tried this many times, CHAIN_SQUEUE_WAIT_S apart.
CHAIN_SQUEUE_TRIES = 3
CHAIN_SQUEUE_WAIT_S = 20.0
# A duplicate link that finds no link pending reads the queue again after
# this long before it submits the successor itself: when both links began
# in one scheduling cycle, the lower-id one may be submitting its own.
DUPLICATE_RECHECK_S = 60.0
# --status, and the watchdog's check (alert), call the copy stale when no push
# went through for this long: one nightly slot plus margin.
STALE_AFTER_S = 30 * 3600.0
# A write that fails with one of these errnos, or a git call whose stderr says
# one of these, hit a full file system or its quota (bytes or files).
QUOTA_ERRNOS = frozenset({errno.EDQUOT, errno.ENOSPC})
QUOTA_TEXTS = ("Disk quota exceeded", "No space left on device")
QUOTA_NOTE = ("the file system is full or over its quota (the pool caps bytes and files); "
              "free space or files there, then run pm results-sync again")


class SyncError(Exception):
    """A sync that stopped before it finished; the message says why."""
    outcome = "failed"


class Refused(SyncError):
    """The copy set holds something the sync must not copy; names the file."""
    outcome = "refused"


class PushRefused(SyncError):
    """A push this code never makes: a ref other than REFSPEC, main or master,
    or the origin for a store that is not the real one."""
    outcome = "push refused"


class GitError(SyncError):
    """A git call failed, or git hashed an object differently from the sync."""
    outcome = "git failed"


class DuplicateLink(SyncError):
    """A link of the chain found another link running with a lower job id.
    That link is tonight's: this one does not sync, and records this
    outcome. ``pending`` lists the links pending meanwhile; when there are
    none, this link submits the successor before it exits (run_chain)."""
    outcome = "duplicate"

    def __init__(self, message: str, pending: list[str] | None = None):
        super().__init__(message)
        self.pending = list(pending or [])


# The outcome of the record ``--start`` writes when it has submitted the
# first link: not a sync, but the time the staleness clock starts from until
# a push goes through.
STARTED = "started"


class ChainPending(launcher.LaunchError):
    """Another link of the chain is pending, so nothing is submitted. For a
    link this is not a failure: the pending link continues the chain.
    ``jobs`` lists the pending links."""

    def __init__(self, message: str, jobs: list[str] | None = None):
        super().__init__(message)
        self.jobs = list(jobs or [])


def _quota(text: str) -> str:
    """``text``, with QUOTA_NOTE added when it shows a full file system or
    quota."""
    return f"{text}: {QUOTA_NOTE}" if any(q in text for q in QUOTA_TEXTS) else text


def _os_error(exc: OSError) -> str:
    """An OSError for a message, naming the quota when it is EDQUOT or
    ENOSPC."""
    text = f"{type(exc).__name__}: {exc}"
    return f"{text}: {QUOTA_NOTE}" if exc.errno in QUOTA_ERRNOS else text


# ---------------------------------------------------------------------------
# The copy set
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Item:
    """One file of the copy set: its path relative to the store's root, with
    "/" between parts, and its bytes."""
    rel: str
    data: bytes

    @property
    def path(self) -> str:
        """Its path in the branch's tree."""
        return f"{TREE_PREFIX}/{self.rel}"

    @cached_property
    def blob(self) -> str:
        return object_sha("blob", self.data)


@dataclass
class CopySet:
    root: Path
    items: list[Item]
    left_out: list[tuple[str, str]] = field(default_factory=list)

    @property
    def runs(self) -> int:
        """Run directories whose manifest is copied."""
        return sum(1 for it in self.items
                   if it.rel.startswith(f"{_rel(paths.runs_dir())}/")
                   and it.rel.endswith(f"/{store.MANIFEST}"))

    @property
    def bytes(self) -> int:
        return sum(len(it.data) for it in self.items)

    @property
    def index_sha256(self) -> str | None:
        want = _rel(store.index_path())
        return next((hashlib.sha256(it.data).hexdigest() for it in self.items
                     if it.rel == want), None)


def _rel(p: Path) -> str:
    """A store path relative to the store's root, "/" between parts."""
    return Path(p).relative_to(paths.root()).as_posix()


def _symlink(rel: str) -> Refused:
    return Refused(f"{rel} is a symlink; the sync never follows or copies one")


def _too_big(rel: str, size: int, cap: int) -> Refused:
    return Refused(f"{rel} is {size} bytes, over the per-file cap of {cap} bytes")


def _kind(dir_fd: int, name: str, rel: str) -> str | None:
    """"dir", "file" or "other" for entry ``name`` of directory ``dir_fd``,
    None if it does not exist. Refuses a symlink."""
    try:
        st = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
    except FileNotFoundError:
        return None
    if stat.S_ISLNK(st.st_mode):
        raise _symlink(rel)
    if stat.S_ISDIR(st.st_mode):
        return "dir"
    return "file" if stat.S_ISREG(st.st_mode) else "other"


@contextlib.contextmanager
def _subdir(dir_fd: int, name: str, rel: str):
    """The descriptor of directory ``name`` under ``dir_fd``. O_NOFOLLOW makes
    the open fail on a symlink, even one that replaced the directory after
    ``_kind`` looked."""
    try:
        fd = os.open(name, _DIR_FLAGS, dir_fd=dir_fd)
    except OSError as exc:
        # Linux gives ELOOP for a symlink under O_NOFOLLOW; with O_DIRECTORY
        # some kernels may answer ENOTDIR first, so look again.
        if exc.errno == errno.ELOOP or (exc.errno == errno.ENOTDIR and stat.S_ISLNK(
                os.stat(name, dir_fd=dir_fd, follow_symlinks=False).st_mode)):
            raise _symlink(rel) from exc
        raise
    try:
        yield fd
    finally:
        os.close(fd)


@contextlib.contextmanager
def _maybe_dir(dir_fd: int, name: str, rel: str | None = None):
    """``_subdir`` for a directory the copy set starts from (a top-level one
    such as grids/, or diagnostics/goal_decode/), or None if the store has
    none (a new store has no grids/ yet). ``name`` is one part: a path of
    several would let the kernel follow a symlink in its middle. ``rel``
    names it in errors (default ``name``)."""
    if "/" in name:
        raise ValueError(f"{name} is not a single directory name")
    rel = rel or name
    kind = _kind(dir_fd, name, rel)
    if kind is None:
        yield None
        return
    if kind != "dir":
        raise Refused(f"{rel} is not a directory")
    with _subdir(dir_fd, name, rel) as fd:
        yield fd


def _is_temp(name: str) -> bool:
    """The store writes every file under a temporary name ``.<name>.<...>.tmp``
    and renames it; one left behind by a killed writer is half written."""
    return name.startswith(".") and name.endswith(".tmp")


def _check_suffix(rel: str) -> None:
    suffix = Path(rel).suffix.lower()
    if suffix in ARRAY_SUFFIXES:
        raise Refused(f"{rel} is an array or checkpoint file ({suffix}); those stay on "
                      "the pool")
    if suffix not in TEXT_SUFFIXES:
        raise Refused(f"{rel} has the suffix {suffix or '(none)'}, not one of the text "
                      f"suffixes {sorted(TEXT_SUFFIXES)}")


def _read(dir_fd: int, name: str, rel: str, max_file: int) -> Item:
    """File ``name`` of directory ``dir_fd`` as an Item, after the checks."""
    _check_suffix(rel)
    try:
        fd = os.open(name, _FILE_FLAGS, dir_fd=dir_fd)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise _symlink(rel) from exc
        raise SyncError(f"{rel} cannot be read: {exc}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise Refused(f"{rel} is not a regular file")
        if st.st_size > max_file:
            raise _too_big(rel, st.st_size, max_file)
        chunks, n = [], 0
        while chunk := os.read(fd, 1 << 20):
            chunks.append(chunk)
            n += len(chunk)
            if n > max_file:                     # it grew while being read
                raise _too_big(rel, n, max_file)
    finally:
        os.close(fd)
    data = b"".join(chunks)
    if b"\0" in data:
        raise Refused(f"{rel} holds a NUL byte, so it is not a text file")
    return Item(rel, data)


def _listed_file(dir_fd: int, name: str, rel: str, max_file: int) -> Item | None:
    """A file the copy set names (a manifest, a summary, the index, a hash
    list), or None if the store has none. A directory or anything else under
    that name is refused, not skipped: a skip would drop the run's manifest
    from the copy without a word."""
    kind = _kind(dir_fd, name, rel)
    if kind is None:
        return None
    if kind != "file":
        raise Refused(f"{rel} is not a regular file")
    return _read(dir_fd, name, rel, max_file)


class _Gathered:
    """The copy set as the walk reads it. Each file's bytes count toward
    the total cap as soon as the file is read, so the walk stops at the file
    that passes the cap and reads nothing after it."""

    def __init__(self, max_total: int):
        self.items: list[Item] = []
        self.left_out: list[tuple[str, str]] = []
        self.total = 0
        self.max_total = max_total

    def add(self, it: Item | None) -> None:
        if it is None:
            return
        self.total += len(it.data)
        if self.total > self.max_total:
            raise Refused(f"the copy set passes the total cap of {self.max_total} bytes at "
                          f"{it.rel} ({self.total} bytes so far)")
        self.items.append(it)


def _whole_dir(dir_fd: int, rel: str, got: _Gathered, max_file: int) -> None:
    """Every file under a directory, at any depth (grids/, contract/)."""
    for name in sorted(os.listdir(dir_fd)):
        r = f"{rel}/{name}"
        kind = _kind(dir_fd, name, r)
        if kind == "dir":
            with _subdir(dir_fd, name, r) as sub:
                _whole_dir(sub, r, got, max_file)
        elif kind == "file" and _is_temp(name):
            got.left_out.append((r, "the temporary file of an unfinished atomic write"))
        elif kind == "file":
            got.add(_read(dir_fd, name, r, max_file))
        elif kind is not None:
            raise Refused(f"{r} is not a regular file")


def _listed_tree(dir_fd: int, rel: str, depth: int, names: tuple[str, ...], got: _Gathered,
                 max_file: int) -> None:
    """The files ``names`` (each one a listed file) in every directory
    ``depth`` levels below ``dir_fd``: diagnostics/goal_decode/ at depth 2,
    probes/ at depth 3. On the way down, as in runs/, a symlink is refused
    and an entry that is not a directory is left out and listed. Nothing
    else in those directories is opened."""
    for name in sorted(os.listdir(dir_fd)):
        r = f"{rel}/{name}"
        if _kind(dir_fd, name, r) != "dir":
            got.left_out.append((r, "not a directory"))
            continue
        with _subdir(dir_fd, name, r) as sub:
            if depth > 1:
                _listed_tree(sub, r, depth - 1, names, got, max_file)
            else:
                for fname in names:
                    got.add(_listed_file(sub, fname, f"{r}/{fname}", max_file))


def collect(*, max_file: int = MAX_FILE_BYTES, max_total: int = MAX_TOTAL_BYTES) -> CopySet:
    """The copy set of the store at ``paths.root()``, read and checked. Raises
    Refused, naming the file, for anything it must not copy."""
    root = paths.root()
    runs, (index_dir, index_name) = _rel(paths.runs_dir()), Path(_rel(store.index_path())).parts
    grids, contract_dir = _rel(paths.grids_dir()), _rel(paths.contract_dir())
    testsets_top = _rel(paths.testsets_dir(0).parent)
    diagnostics = _rel(paths.diagnostics_dir())
    got = _Gathered(max_total)
    # The root itself may be reached through a link: the caller named it.
    root_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with _maybe_dir(root_fd, runs) as runs_fd:
            for name in sorted(os.listdir(runs_fd)) if runs_fd is not None else []:
                rel = f"{runs}/{name}"
                if _kind(runs_fd, name, rel) != "dir":
                    got.left_out.append((rel, "not a run directory"))
                    continue
                with _subdir(runs_fd, name, rel) as d:
                    for fname in (store.MANIFEST, store.SUMMARY):
                        got.add(_listed_file(d, fname, f"{rel}/{fname}", max_file))
        with _maybe_dir(root_fd, index_dir) as d:
            if d is not None:
                got.add(_listed_file(d, index_name, f"{index_dir}/{index_name}", max_file))
        for top in (grids, contract_dir):
            with _maybe_dir(root_fd, top) as d:
                if d is not None:
                    _whole_dir(d, top, got, max_file)
        with _maybe_dir(root_fd, testsets_top) as ts:
            for name in sorted(os.listdir(ts)) if ts is not None else []:
                rel = f"{testsets_top}/{name}"
                if not _STREAM_DIR.match(name) or _kind(ts, name, rel) != "dir":
                    continue                     # only s<stream> directories hold a hash list
                with _subdir(ts, name, rel) as d:
                    got.add(_listed_file(d, testsets.SHA_FILE, f"{rel}/{testsets.SHA_FILE}",
                                         max_file))
        with _maybe_dir(root_fd, diagnostics) as diag:
            if diag is not None:
                gd_rel = f"{diagnostics}/{GOAL_DECODE_DIR}"
                with _maybe_dir(diag, GOAL_DECODE_DIR, gd_rel) as gd:
                    if gd is not None:
                        _listed_tree(gd, gd_rel, 2, GOAL_DECODE_FILES, got, max_file)
        with _maybe_dir(root_fd, PROBES_DIR) as pr:
            if pr is not None:
                _listed_tree(pr, PROBES_DIR, 3, PROBE_FILES, got, max_file)
    finally:
        os.close(root_fd)
    if not got.items:
        raise Refused(f"the store at {root} holds nothing to copy; check PM_ROOT")
    return CopySet(root, sorted(got.items, key=lambda it: it.rel), got.left_out)


# ---------------------------------------------------------------------------
# Git objects, computed in Python
# ---------------------------------------------------------------------------

def object_sha(kind: str, body: bytes) -> str:
    """The sha1 git gives an object of this kind ("blob", "tree") and body."""
    return hashlib.sha1(b"%s %d\0" % (kind.encode(), len(body)) + body).hexdigest()


def build_tree(items: list[Item]) -> tuple[str, dict[str, bytes]]:
    """The root tree of the items at their paths in the branch, and every tree
    object under it ({sha: body}, children before parents), in git's format:
    entries sorted by name with a directory's name read as ending in "/",
    files at mode 100644, directories at 40000."""
    nested: dict = {}
    for it in items:
        if not it.path.startswith(f"{TREE_PREFIX}/"):
            raise GitError(f"{it.path} is outside {TREE_PREFIX}/")
        *dirs, name = it.path.split("/")
        node = nested
        for d in dirs:
            node = node.setdefault(d, {})
            if not isinstance(node, dict):
                raise GitError(f"{it.path}: {d} is both a file and a directory")
        if name in node:
            raise GitError(f"{it.path} appears twice in the copy set")
        node[name] = it.blob
    trees: dict[str, bytes] = {}

    def write(node: dict) -> str:
        entries = []
        for name, v in node.items():
            raw = os.fsencode(name)
            if not raw or raw in (b".", b"..", b".git") or b"\0" in raw:
                raise GitError(f"{name!r} cannot be a name in a git tree")
            if isinstance(v, dict):
                entries.append((raw + b"/", b"40000 " + raw + b"\0" + bytes.fromhex(write(v))))
            else:
                entries.append((raw, b"100644 " + raw + b"\0" + bytes.fromhex(v)))
        body = b"".join(e for _key, e in sorted(entries))
        sha = object_sha("tree", body)
        trees[sha] = body
        return sha

    return write(nested), trees


# ---------------------------------------------------------------------------
# The results repository
# ---------------------------------------------------------------------------

def _git_env() -> dict[str, str]:
    """The environment of every git call. The caller's GIT_* variables are
    removed: GIT_DIR, GIT_INDEX_FILE, GIT_WORK_TREE and the rest would point
    git at the caller's checkout, and GIT_CONFIG_COUNT, GIT_CONFIG_KEY_<n>,
    GIT_CONFIG_VALUE_<n> and GIT_CONFIG_PARAMETERS would set config. Four
    stay, for a push over ssh: GIT_SSH, GIT_SSH_COMMAND, GIT_SSH_VARIANT and
    GIT_ASKPASS. Git reads no system config (GIT_CONFIG_NOSYSTEM) and no
    global config (GIT_CONFIG_GLOBAL=/dev/null: neither ~/.gitconfig nor
    $XDG_CONFIG_HOME/git/config). The identity is fixed, git never prompts
    for a password, and ssh runs in batch mode unless the caller set GIT_SSH
    or GIT_SSH_COMMAND. A push to the origin over ssh needs no git config:
    ssh finds the key in ~/.ssh by itself."""
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("GIT_") or k in _KEEP_GIT_ENV}
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL="/dev/null",
               GIT_TERMINAL_PROMPT="0",
               GIT_AUTHOR_NAME=AUTHOR[0], GIT_AUTHOR_EMAIL=AUTHOR[1],
               GIT_COMMITTER_NAME=AUTHOR[0], GIT_COMMITTER_EMAIL=AUTHOR[1])
    if "GIT_SSH" not in env and "GIT_SSH_COMMAND" not in env:
        env["GIT_SSH_COMMAND"] = "ssh -o BatchMode=yes"
    return env


def _git(git_dir: Path, args, *, input: bytes | None = None, check: bool = True,
         timeout: float = GIT_TIMEOUT_S,
         opts: tuple[str, ...] = ()) -> subprocess.CompletedProcess:
    """Run ``git -c core.hooksPath=/dev/null <opts> --git-dir=<git_dir>
    <args>`` inside ``git_dir`` with ``_git_env()``, never in the caller's
    directory. ``git_dir`` is made absolute first, so it means the same
    inside itself. ``opts`` are more options before the command (the push's
    protocol limits)."""
    git_dir = Path(os.path.abspath(git_dir))
    shown = " ".join(str(a) for a in args)
    cmd = ["git", *_GIT_OPTS, *opts, f"--git-dir={git_dir}", *[str(a) for a in args]]
    try:
        r = subprocess.run(cmd, input=input, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           cwd=str(git_dir), env=_git_env(), timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise GitError(f"git {shown} took longer than {timeout} s") from exc
    if check and r.returncode:
        err = r.stderr.decode(errors="replace").strip()[-800:]
        raise GitError(_quota(f"git {shown} failed ({r.returncode}): {err}"))
    return r


def _out(r: subprocess.CompletedProcess) -> str:
    return r.stdout.decode(errors="replace").strip()


def _temp_name(path: Path) -> str:
    """The name ``_create`` makes the repository under, beside ``path``."""
    return f".{path.name}.{socket.gethostname()}.{os.getpid()}.init"


def leftovers(path: Path) -> list[str]:
    """The temporary directories that syncs killed in ``_create`` left beside
    the repository ``path``, from any host and pid. Reported, never removed."""
    pat = re.compile(rf"^\.{re.escape(path.name)}\..+\.init$")
    try:
        names = os.listdir(path.parent)
    except FileNotFoundError:
        return []
    return sorted(str(path.parent / n) for n in names if pat.match(n))


def _inside_checkout(path: Path) -> Path | None:
    """The first directory above ``path`` that holds a .git, or None."""
    for d in Path(os.path.realpath(path)).parents:
        if os.path.lexists(d / ".git"):
            return d
    return None


class ResultsRepo:
    """The bare repository that holds the branch. It records the store it
    copies (``STORE_KEY`` in its config), and refuses any other store."""

    def __init__(self, path: Path):
        self.path = Path(path)

    def git(self, *args, **kw) -> subprocess.CompletedProcess:
        return _git(self.path, args, **kw)

    @classmethod
    def open(cls, path: Path, store_root: Path, *, create: bool) -> ResultsRepo | None:
        """The repository at ``path``, checked; made first when ``create`` and
        absent; None when absent and not ``create``."""
        path = Path(path)
        above = _inside_checkout(path)
        if above is not None:
            raise SyncError(f"the results repository {path} would sit inside the git "
                            f"checkout {above}; it must not")
        if not os.path.lexists(path):
            if not create:
                return None
            cls._create(path, store_root)
        repo = cls(path)
        repo._check(store_root)
        return repo

    @staticmethod
    def _create(path: Path, store_root: Path) -> None:
        """Make the repository under a temporary name beside ``path``
        (``_temp_name``): ``mkdir``, ``git init --bare`` with an empty
        template, the config, then a rename into place, so a killed sync
        never leaves a half-made repository at ``path``. A failure removes
        the temporary directory; a kill leaves it, and later syncs report it
        (``leftovers``) without removing it. When another sync renamed its
        repository into place first, this one removes its own and goes on
        with that one, which ``_check`` then checks."""
        tmp = path.with_name(_temp_name(path))
        try:
            os.mkdir(tmp)
        except FileExistsError as exc:
            raise SyncError(f"{tmp} exists: a sync with this host and pid was killed while it "
                            "made the results repository. Check that no pm results-sync "
                            "runs, then remove it by hand") from exc
        placed = False
        try:
            _git(tmp, ["init", "--bare", "--quiet", "--template="])
            _git(tmp, ["config", STORE_KEY, os.path.realpath(store_root)])
            _git(tmp, ["config", "core.logAllRefUpdates", "true"])
            _git(tmp, ["symbolic-ref", "HEAD", REF])
            try:
                os.rename(tmp, path)
                placed = True
            except OSError:
                if not os.path.isdir(path):
                    raise
        finally:
            if not placed:
                shutil.rmtree(tmp, ignore_errors=True)

    def _check(self, store_root: Path) -> None:
        """Refuse, before the sync writes anything, a repository that is not
        bare, uses sha256, holds a config key outside FRESH_CONFIG_KEYS, or
        records another store."""
        r = self.git("rev-parse", "--is-bare-repository", check=False)
        if r.returncode or _out(r) != "true":
            raise SyncError(f"{self.path} is not a bare git repository")
        fmt = _out(self.git("rev-parse", "--show-object-format"))
        if fmt != "sha1":
            raise SyncError(f"{self.path} uses {fmt} object names; the sync hashes sha1")
        extra = sorted(set(self.config_keys()) - FRESH_CONFIG_KEYS)
        if extra:
            raise SyncError(
                f"the results repository {self.path} has {', '.join(extra)} in its own config, "
                "which pm results-sync never sets there; a url rewrite, an include or a "
                "command in that file could send the push elsewhere or run a program, so the "
                f"sync stops before it writes anything. Remove the key by hand (git "
                f"--git-dir={self.path} config --local --unset-all <key>)")
        got = _out(self.git("config", "--get", STORE_KEY, check=False))
        want = os.path.realpath(store_root)
        if got != want:
            raise SyncError(f"{self.path} holds the copy of the store {got or '(none)'}, not "
                            f"of {want}; pm results-sync did not make it for this store")

    def config_keys(self) -> list[str]:
        """Every key in the repository's own config file, as git names them
        (section and name in lower case), an include directive listed as the
        key include.path and not followed."""
        r = self.git("config", "--local", "--no-includes", "--list", "-z")
        return [e.split(b"\n", 1)[0].decode(errors="replace")
                for e in r.stdout.split(b"\0") if e]

    def tip(self) -> str | None:
        r = self.git("rev-parse", "--verify", "--quiet", f"{REF}^{{commit}}", check=False)
        return _out(r) or None if r.returncode == 0 else None

    def tree_of(self, commit: str) -> str:
        return _out(self.git("rev-parse", "--verify", f"{commit}^{{tree}}"))

    def missing(self, shas: list[str]) -> set[str]:
        if not shas:
            return set()
        r = self.git("cat-file", "--batch-check", input=("\n".join(shas) + "\n").encode())
        return {line.split()[0] for line in _out(r).splitlines() if line.endswith(" missing")}

    def write_objects(self, items: list[Item], trees: dict[str, bytes]) -> int:
        """Write every blob and tree the repository lacks; return how many.
        Blobs first, then trees, children before parents."""
        todo: dict[str, tuple[str, bytes]] = {}
        for it in items:
            todo.setdefault(it.blob, ("blob", it.data))
        for sha, body in trees.items():
            todo.setdefault(sha, ("tree", body))
        missing = self.missing(list(todo))
        for sha, (kind, body) in todo.items():
            if sha in missing:
                got = _out(self.git("hash-object", "-w", "-t", kind, "--stdin", input=body))
                if got != sha:
                    raise GitError(f"git wrote the {kind} {got} where the sync computed {sha}")
        return len(missing)

    def commit(self, tree: str, parent: str | None, message: str) -> str:
        args = ["commit-tree", "--no-gpg-sign", "-F", "-"]
        if parent is not None:
            args += ["-p", parent]
        commit = _out(self.git(*args, tree, input=message.encode()))
        if self.tree_of(commit) != tree:
            raise GitError(f"commit {commit} does not have the tree {tree}")
        return commit

    def update_ref(self, new: str, old: str | None) -> None:
        """Move the branch to ``new`` only if it is still at ``old`` (absent
        for None)."""
        r = self.git("update-ref", "-m", "pm results-sync", REF, new, old or ZERO_SHA,
                     check=False)
        if r.returncode:
            lock = self.lock_file()
            if os.path.lexists(lock):
                raise GitError(
                    f"the branch's lock file {lock} exists, so git cannot move the branch. "
                    "A sync running now holds it, or a sync that was killed left it behind. "
                    f"Check that no pm results-sync runs (squeue --name={CHAIN_NAME} -u $USER, "
                    "and ps on the node that ran one), then remove the file by hand; the sync "
                    "never removes it")
            raise GitError(_quota(f"the branch moved during the sync (expected "
                                  f"{old or 'no branch'}): "
                                  f"{r.stderr.decode(errors='replace').strip()}"))

    def loose_objects(self) -> int:
        """How many objects the repository holds outside its pack."""
        return int(_out(self.git("count-objects")).split()[0])

    def pack(self) -> str:
        """Put every loose object into one pack and remove the loose files
        (``git repack -a -d --keep-unreachable``), so the repository stays a
        few files whatever its history: the pool caps files as well as
        bytes. Objects no commit reaches (a sync that stopped before it
        moved the branch leaves some) go into the pack too, not away: a
        sync running at the same time may not have moved the branch yet.
        Says what it did."""
        n = self.loose_objects()
        if not n:
            return "nothing loose"
        self.git("repack", "-a", "-d", "--keep-unreachable", "-q", "-n",
                 "--no-write-bitmap-index", timeout=PUSH_TIMEOUT_S)
        return f"packed {n} loose objects"

    def lock_file(self) -> Path:
        """The file git holds while it moves the branch."""
        return self.path.joinpath(*f"{REF}.lock".split("/"))


# ---------------------------------------------------------------------------
# The push
# ---------------------------------------------------------------------------

def _checked_refspec() -> str:
    """REFSPEC, the one refspec this module pushes, built from BRANCH and
    checked against REFSPEC and against REF (the ref the commits go to):
    main and master are refused outright, and so is any spec that is not
    REFSPEC (another branch; a REFSPEC edited to start with "+", which would
    force) or that does not push REF to itself."""
    spec = f"refs/heads/{BRANCH}:refs/heads/{BRANCH}"
    names = set(re.split(r"[:/+]", f"{spec}:{REFSPEC}:{REF}"))
    if FORBIDDEN_BRANCHES & names:
        raise PushRefused(f"refusing to push {spec}: main and master are never pushed")
    if spec != REFSPEC or spec != f"{REF}:{REF}":
        raise PushRefused(f"refusing to push {spec}: the only refspec pm results-sync "
                          f"pushes is {REFSPEC}, and the commits go to {REF}")
    return spec


def _real_store() -> Path:
    return cls_paths.DEFAULT_RUNS_ROOT / "paper_memory"


def remote_url(remote: str | None = None) -> str:
    """Where the push goes: ``remote``, else ``PM_RESULTS_REMOTE``, else the
    origin ``REMOTE``. An allow-list of two kinds:

    - ``REMOTE``, character for character, only from the real store, and
      never under pytest (PYTEST_CURRENT_TEST is set, which a child process
      of a test inherits too);
    - the absolute path of an existing bare repository on this machine, from
      any store. The push gets the path with every symlink resolved.

    Everything else is refused with PushRefused, before any write: another
    URL (another host, https, the origin spelled another way, a ``file://``
    URL, an alias such as ``gh:`` that a config could expand), a relative
    path, and a path that is not a bare repository (the cls checkout, its
    .git)."""
    url = remote or os.environ.get(REMOTE_ENV) or REMOTE
    if url == REMOTE:
        if os.path.realpath(paths.root()) != os.path.realpath(_real_store()):
            raise PushRefused(f"the store {paths.root()} is not the real store {_real_store()}, "
                              f"and only the real store's files go to the origin {url}; set "
                              f"{REMOTE_ENV} to the absolute path of a local bare repository, "
                              "or pass --no-push")
        if os.environ.get("PYTEST_CURRENT_TEST"):
            raise PushRefused(f"refusing the network remote {url} under pytest "
                              f"({os.environ['PYTEST_CURRENT_TEST']}); a test pushes only to "
                              "a local bare repository")
        return url
    if not url.startswith("/"):
        raise PushRefused(f"refusing the remote {url!r}: pm results-sync pushes only to the "
                          f"origin {REMOTE} (from the real store) or to the absolute path of "
                          "a local bare repository")
    local = Path(os.path.realpath(url))
    r = _git(local, ["rev-parse", "--is-bare-repository"], check=False) \
        if local.is_dir() else None
    if r is None or r.returncode or _out(r) != "true":
        raise PushRefused(f"the local remote {url} is not a bare git repository")
    return str(local)


def push_protocols(url: str) -> tuple[str, ...]:
    """The git options that limit a push to ``url`` to one transport: ssh
    for the origin REMOTE, the local transport (git's "file", which covers
    a plain path) for anything else, which remote_url has checked is a local
    bare repository. Git refuses every other transport, so a url rewrite
    that reached git anyway could not turn a local push into a network one."""
    allowed = "ssh" if url == REMOTE else "file"
    return ("-c", "protocol.allow=never", "-c", f"protocol.{allowed}.allow=always")


def _push(repo: ResultsRepo, url: str) -> tuple[bool, str]:
    """Push the branch tip to ``url`` with REFSPEC, never forced, over the
    one transport ``push_protocols`` allows. Returns (whether the remote now
    has the tip, what git said)."""
    spec = _checked_refspec()
    r = repo.git("push", "--porcelain", url, spec, check=False, timeout=PUSH_TIMEOUT_S,
                 opts=push_protocols(url))
    said = {" ": "fast-forward", "*": "new branch", "=": "up to date"}
    for line in r.stdout.decode(errors="replace").splitlines():
        parts = line.split("\t")
        if len(parts) >= 3 and re.sub(r"^refs/heads/", "", parts[1].split(":")[-1]) == BRANCH:
            if parts[0] in said and r.returncode == 0:
                return True, f"{said[parts[0]]} {parts[2]}".strip()
            return False, f"rejected: {parts[2]}"
    err = r.stderr.decode(errors="replace").strip()[-800:]
    return False, f"failed ({r.returncode}): {err}"


# ---------------------------------------------------------------------------
# The sync
# ---------------------------------------------------------------------------

@dataclass
class Result:
    time: str
    store: str
    repo: str
    outcome: str = ""                  # committed, unchanged, dry run
    tree: str | None = None
    commit: str | None = None
    parent: str | None = None
    new_commit: bool = False
    files: int = 0
    bytes: int = 0
    runs: int = 0
    index_sha256: str | None = None
    left_out: list = field(default_factory=list)
    push_wanted: bool = True
    remote: str | None = None
    pushed: bool = False
    push: str = ""
    leftovers: list = field(default_factory=list)
    packed: str = ""
    successor: dict | None = None
    record: str | None = None

    @property
    def ok(self) -> bool:
        return self.outcome in ("committed", "unchanged") and \
            (self.pushed or not self.push_wanted)


def _message(copy: CopySet, tree: str) -> str:
    idx = copy.index_sha256
    return (f"paper_memory results: {copy.runs} runs, index sha256 "
            f"{idx[:12] if idx else 'none'}\n\n"
            f"pm results-sync copied {len(copy.items)} files ({copy.bytes} bytes) from the "
            f"store at {copy.root} into {TREE_PREFIX}/.\n\n"
            f"runs: {copy.runs}\n"
            f"index/runs.csv sha256: {idx or 'none (no index/runs.csv)'}\n"
            f"tree: {tree}\n")


def _write_record(res: Result, error: SyncError | None = None) -> Path:
    """Write the record of ``res`` (with ``error``'s outcome and message, if
    given). ``time`` is when the sync started, ``finished`` when it wrote
    this record; the file name carries ``finished`` too, so the names sort
    in the order the records were written."""
    now = datetime.now(timezone.utc)
    rec = {k: v for k, v in res.__dict__.items() if k != "record"}
    rec.update(branch=BRANCH, host=socket.gethostname(), pid=os.getpid(),
               left_out=[list(x) for x in res.left_out][:200],
               finished=now.isoformat(timespec="seconds"),
               error=None if error is None else str(error))
    if error is not None:
        rec["outcome"] = error.outcome
    stamp = now.strftime("%Y%m%dT%H%M%S.%fZ")
    path = paths.results_sync_dir() / f"sync_{stamp}_{os.getpid()}.json"
    store.atomic_write_json(path, rec)
    return path


def _record_failure(res: Result, err: SyncError) -> None:
    """Write the record of a sync that stopped with ``err``. When that write
    fails too (a full quota, say), raises ``err``'s kind naming both."""
    try:
        res.record = str(_write_record(res, err))
    except OSError as w:
        raise type(err)(f"{err}; its record could not be written either: "
                        f"{_os_error(w)}") from err


_RECORD_NAME = re.compile(r"^sync_\d{8}T\d{6}\.\d{6}Z_\d+\.json$")


@dataclass(frozen=True)
class SyncStatus:
    """What ``latest_status`` returns. ``alert``, the watchdog's check, and
    ``--status`` read it; the names and meanings stay as they are. Round 4
    added ``stale``, ``successor`` and ``reason`` and widened ``ok``.

    - ``record``: the path of the latest sync record; None when no sync has
      written one.
    - ``outcome``: that record's outcome (committed, unchanged, refused, push
      refused, git failed, failed), "unreadable" when the file is not a JSON
      object, None with no record.
    - ``ok``: all is in order. The latest sync committed or found nothing
      to commit and its push went through (or it was ``--no-push``), a push
      went through within STALE_AFTER_S, and the newest link of the chain
      submitted its successor or found one pending. False with no record.
    - ``pushed``: whether the latest sync's push went through.
    - ``finished``: when the latest sync wrote its record, an aware UTC
      time; None with no record or an unreadable one.
    - ``error``: the latest sync's error message; None when it had none.
    - ``last_pushed``: when the latest record whose push went through was
      written (aware, UTC); None when no sync has pushed.
    - ``stale``: no push went through within STALE_AFTER_S, counted from
      the newest ``--start`` instead when that is later (True when neither
      happened).
    - ``successor``: what the newest link did about its successor
      ("submitted job N", "pending job N continues the chain" or
      "NO SUCCESSOR: <error>"), from the newest record that has one,
      duplicate links' included; None when no link has written one.
    - ``reason``: why ``ok`` is False, every cause joined by "; "; None
      when ``ok``.

    Records of duplicate links (outcome "duplicate") and of ``--start``
    (outcome "started") are not syncs: the latest record is the latest
    sync's, though their successors count. With only a start record, no
    sync record is no problem until the start is STALE_AFTER_S old."""
    record: str | None
    outcome: str | None
    ok: bool
    pushed: bool
    finished: datetime | None
    error: str | None
    last_pushed: datetime | None
    stale: bool = True
    successor: str | None = None
    reason: str | None = None


def _finished(rec: dict) -> datetime | None:
    try:
        return datetime.fromisoformat(rec["finished"]).astimezone(timezone.utc)
    except (KeyError, TypeError, ValueError):
        return None


def latest_status(records_dir: Path | None = None, *,
                  now: datetime | None = None) -> SyncStatus:
    """The sync records in ``records_dir`` (the store's,
    ``paths.results_sync_dir()``, by default) read as of ``now`` (the current
    time if None); see SyncStatus. Reads only; never raises for a missing
    directory or a record that does not parse."""
    now = datetime.now(timezone.utc) if now is None else now.astimezone(timezone.utc)
    d = Path(records_dir) if records_dir is not None else paths.results_sync_dir()
    try:
        names = sorted((n for n in os.listdir(d) if _RECORD_NAME.match(n)), reverse=True)
    except FileNotFoundError:
        names = []
    latest: tuple[str, dict | None, str | None] | None = None
    push: dict | None = None
    succ: dict | None = None
    start: dict | None = None
    for name in names:
        path = d / name
        try:
            rec = json.loads(path.read_text())
            if not isinstance(rec, dict):
                raise ValueError(f"not a JSON object but {type(rec).__name__}")
        except (OSError, ValueError) as exc:
            if latest is None:
                latest = (str(path), None, f"{type(exc).__name__}: {exc}")
            continue
        if succ is None and isinstance(rec.get("successor"), dict):
            succ = rec["successor"]
        if start is None and rec.get("outcome") == STARTED:
            start = rec
        if latest is None and rec.get("outcome") not in (DuplicateLink.outcome, STARTED):
            latest = (str(path), rec, None)
        if push is None and rec.get("pushed") is True:
            push = rec
        if latest is not None and push is not None and succ is not None:
            break
    problems: list[str] = []
    record = outcome = finished = error = None
    pushed = False
    if latest is None and start is None:
        problems.append(f"no sync record in {d}")
    elif latest is None:
        pass                              # started; the first link has not synced yet
    elif latest[1] is None:
        record, outcome, error = latest[0], "unreadable", latest[2]
        problems.append(f"the latest record {record} is unreadable ({error})")
    else:
        rec = latest[1]
        record, outcome, error = latest[0], rec.get("outcome"), rec.get("error")
        pushed, finished = rec.get("pushed") is True, _finished(rec)
        if not (outcome in ("committed", "unchanged") and
                (pushed or rec.get("push_wanted") is False)):
            problems.append(f"the latest sync was {outcome}: "
                            f"{error or 'its push did not go through: ' + str(rec.get('push'))}"
                            f" ({record})")
    last_pushed = None if push is None else _finished(push)
    started = None if start is None else _finished(start)
    since = max((x for x in (last_pushed, started) if x is not None), default=None)
    stale = since is None or (now - since).total_seconds() > STALE_AFTER_S
    if stale:
        hours = None if since is None else f"{(now - since).total_seconds() / 3600:.0f} h"
        limit = f"the limit is {STALE_AFTER_S / 3600:.0f} h"
        if since is None:
            problems.append("no sync has pushed")
        elif since == last_pushed:
            problems.append(f"no push went through for {hours} (the last at "
                            f"{last_pushed.isoformat()}; {limit})")
        else:
            problems.append(f"no push went through in the {hours} since the chain was started "
                            f"at {started.isoformat()} ({limit})")
    successor = None if succ is None else str(succ.get("text"))
    if succ is not None and succ.get("ok") is not True:
        problems.append(f"the chain has no successor: {successor}")
    return SyncStatus(record, outcome, not problems, pushed, finished, error, last_pushed,
                      stale, successor, "; ".join(problems) or None)


def alert(now: datetime | None = None) -> tuple[str, str] | None:
    """The watchdog's check of the nightly copy, called at every pass: None
    when ``latest_status`` is ok, or when the store has no sync record and
    no record of a start or a link (the chain was never started: nothing to
    watch); else a key and the reason. The watchdog reports each key once,
    and the key changes with the latest record, the successor and, while
    the copy is stale, the UTC day: a new problem is reported when it
    appears, and a stale copy once a day."""
    now = datetime.now(timezone.utc) if now is None else now.astimezone(timezone.utc)
    s = latest_status(now=now)
    if s.ok or (s.record is None and s.successor is None):
        return None
    succ = hashlib.sha1((s.successor or "").encode()).hexdigest()[:8]
    day = f"{now:%Y-%m-%d}" if s.stale else ""
    key = f"{Path(s.record).name if s.record else 'none'}|{succ}|{day}"
    return key, f"the nightly results copy is not in order: {s.reason}"


def sync(*, push: bool = True, dry_run: bool = False, repo: Path | None = None,
         remote: str | None = None, max_file: int = MAX_FILE_BYTES,
         max_total: int = MAX_TOTAL_BYTES, out=None,
         successor: dict | None = None) -> Result:
    """Copy the store's small files to the branch, commit if the tree changed,
    and push unless ``push`` is False. ``dry_run`` runs every check a sync
    runs, prints the files and the tree to ``out`` and writes nothing.
    ``repo`` (the results repository) and ``remote`` default to
    ``paths.results_repo_dir()`` and ``remote_url()``. Raises SyncError, after
    writing a record unless ``dry_run``; a push that did not go through
    returns with ``pushed`` False. ``leftovers`` lists the temporary
    directories that killed syncs left beside the repository. After the
    commit (or none), the repository's loose objects go into its one pack;
    a pack that fails is recorded in ``packed`` and the push goes on.
    ``successor`` is what a link of the chain did about its successor
    (run_chain), kept in the record."""
    root = paths.root()
    repo_path = Path(os.path.abspath(repo if repo is not None else paths.results_repo_dir()))
    res = Result(time=store.now_iso(), store=str(root), repo=str(repo_path), push_wanted=push,
                 successor=successor)
    try:
        copy = collect(max_file=max_file, max_total=max_total)
        tree, trees = build_tree(copy.items)
        res.tree, res.files, res.bytes, res.runs = tree, len(copy.items), copy.bytes, copy.runs
        res.index_sha256, res.left_out = copy.index_sha256, copy.left_out
        url = None
        if push:                         # refuse a bad push before any write
            _checked_refspec()
            url = remote_url(remote)
        res.remote = url
        r = ResultsRepo.open(repo_path, root, create=not dry_run)
        res.leftovers = leftovers(repo_path)
        parent = None if r is None else r.tip()
        same = parent is not None and r.tree_of(parent) == tree
        if dry_run:
            res.outcome, res.commit = "dry run", parent
            _print_plan(res, copy, r is not None, same, out)
            return res
        if same:
            res.outcome, res.commit = "unchanged", parent
        else:
            r.write_objects(copy.items, trees)
            commit = r.commit(tree, parent, _message(copy, tree))
            r.update_ref(commit, parent)
            res.outcome, res.commit, res.parent, res.new_commit = "committed", commit, parent, True
        try:
            res.packed = r.pack()
        except GitError as exc:
            res.packed = f"not packed: {exc}"
        if url is None:
            res.push = "not pushed (--no-push)"
        else:
            res.pushed, res.push = _push(r, url)
    except SyncError as exc:
        if not dry_run:
            _record_failure(res, exc)
        raise
    except OSError as exc:                 # an unreadable file, git missing, a full disk
        err = SyncError(_os_error(exc))
        if not dry_run:
            _record_failure(res, err)
        raise err from exc
    try:
        res.record = str(_write_record(res))
    except OSError as exc:
        raise SyncError(f"the sync finished ({res.outcome}, commit {res.commit}, pushed "
                        f"{res.pushed}) but its record could not be written: "
                        f"{_os_error(exc)}") from exc
    return res


def _print_plan(res: Result, copy: CopySet, repo_exists: bool, same: bool, out) -> None:
    def p(s: str = "") -> None:
        print(s, file=out if out is not None else sys.stdout)

    p("pm results-sync --dry-run: what a sync would do; nothing was written")
    p(f"store   {res.store}")
    if not repo_exists:
        p(f"repo    {res.repo} (absent; a sync would create it)")
    else:
        p(f"repo    {res.repo} (branch tip {res.commit or 'none: no commit yet'})")
    p(f"branch  {BRANCH}, pushed to {res.remote or 'nowhere (--no-push)'}")
    p(f"files   {res.files} ({res.bytes} bytes), {res.runs} runs, index sha256 "
      f"{res.index_sha256 or 'none'}")
    for it in copy.items:
        p(f"  {it.blob}  {len(it.data):>9}  {it.path}")
    for rel, why in copy.left_out:
        p(f"  left out: {rel} ({why})")
    for d in res.leftovers:
        p(f"  left behind by a killed sync: {d}")
    verdict =("the branch tip has this tree, so a sync would make no commit" if same
               else "a sync would commit this tree")
    p(f"tree    {res.tree} ({verdict})")


# ---------------------------------------------------------------------------
# pm results-sync
# ---------------------------------------------------------------------------

def _sync_and_report(*, push: bool, dry_run: bool, successor: dict | None = None) -> int:
    """One sync, reported on stdout and stderr; the exit status."""
    try:
        res = sync(push=push, dry_run=dry_run, successor=successor)
    except SyncError as exc:
        print(f"pm results-sync: {exc.outcome}: {exc}", file=sys.stderr)
        return 1
    if dry_run:
        return 0
    what = (f"committed {res.commit} on {res.parent or 'no parent (the first commit)'}"
            if res.new_commit else f"no change since {res.commit}")
    print(f"pm results-sync: {what}; tree {res.tree}, {res.files} files, {res.runs} runs; "
          f"push: {res.push}")
    print(f"record: {res.record}")
    if res.leftovers:
        print(f"pm results-sync: syncs killed while making the results repository left "
              f"{', '.join(res.leftovers)}. Check that no pm results-sync runs, then remove "
              "them by hand; the sync never removes them.", file=sys.stderr)
    if not res.ok:
        print(f"pm results-sync: the push did not go through ({res.push}). Nothing was "
              f"forced. The branch in {res.repo} holds {res.commit}; a person decides how "
              "to bring the two together, and the next sync pushes again.", file=sys.stderr)
        return 1
    return 0


def print_status(out=print) -> int:
    """``--status``: print ``latest_status()``. Exit status 0 when it is ok,
    1 when it is not: the latest sync failed or did not push, no push went
    through for STALE_AFTER_S, the chain lost its successor, or no sync has
    written a record."""
    s = latest_status()
    out(f"pm results-sync --status: store {paths.root()}")
    if s.record is None:
        out(f"latest sync  none: no sync record in {paths.results_sync_dir()}")
    else:
        when = s.finished.isoformat() if s.finished else "unknown"
        out(f"latest sync  {s.outcome}; pushed {'yes' if s.pushed else 'no'}; finished {when}")
        out(f"record       {s.record}")
        if s.error:
            out(f"error        {s.error}")
    out(f"last pushed  {s.last_pushed.isoformat() if s.last_pushed else 'never'}"
        f"{' (stale)' if s.stale else ''}")
    out(f"successor    {s.successor or 'none recorded: no link of the chain has synced'}")
    out(f"status       {'ok' if s.ok else 'NOT OK: ' + str(s.reason)}")
    return 0 if s.ok else 1


# ---------------------------------------------------------------------------
# The nightly chain
# ---------------------------------------------------------------------------

def next_begin(now: datetime | None = None) -> datetime:
    """The first CHAIN_HOUR_UTC:00 UTC after ``now`` (an aware time; the
    current time if None), as the naive local wall time that sbatch reads
    ``--begin`` in."""
    now = datetime.now(timezone.utc) if now is None else now.astimezone(timezone.utc)
    t = now.replace(hour=CHAIN_HOUR_UTC, minute=0, second=0, microsecond=0)
    if t <= now:
        t += timedelta(days=1)
    return t.astimezone().replace(tzinfo=None)


def chain_args(begin: datetime) -> list[str]:
    """The sbatch options of a link of the chain. Every link, the first one
    too, logs to CHAIN_LOG under the real runs root."""
    return [f"--job-name={CHAIN_NAME}", f"--partition={CHAIN_PARTITION}",
            f"--time={CHAIN_TIME}", f"--cpus-per-task={CHAIN_CPUS}", f"--mem={CHAIN_MEM_GB}G",
            f"--output={CHAIN_LOG}",
            "--open-mode=append", "--no-requeue", f"--begin={begin:%Y-%m-%dT%H:%M:%S}"]


def chain_command(env: Mapping[str, str] | None = None) -> list[str]:
    """What a link runs from its snapshot: ``env -u NAME ... scripts/pm
    results-sync --chain``. The names are CHAIN_UNSET and every variable of
    ``env`` (default os.environ, the environment of the process that calls
    sbatch) whose name starts with GIT_, SSH_, PM_ or SBATCH_. sbatch hands the job
    that whole environment (it is called without --export), so the names
    cover every such variable the submitter had, and none of them reaches
    scripts/pm (which reads PM_PYTHON), the link's pm process, or the
    successor that process submits."""
    env = os.environ if env is None else env
    names = sorted(set(CHAIN_UNSET) | {k for k in env if k.startswith(CHAIN_DROP_PREFIXES)})
    return ["env", *[a for k in names for a in ("-u", k)], "scripts/pm", "results-sync",
            "--chain"]


def chain_script(code: Mapping) -> str:
    """A link's job script: launcher.job_script's, from the snapshot
    ``code``, running ``chain_command()``, without the cuda module line. The
    link runs on a CPU node, and the pm CLI imports without that module."""
    batch = {"batch": f"results-sync-{datetime.now():%Y%m%d-%H%M%S}", "code": code, "env": {}}
    lines = launcher.job_script(batch, chain_command(), f"nightly {CHAIN_NAME}").splitlines()
    return "\n".join(ln for ln in lines if not ln.startswith("module load cuda/")) + "\n"


def _chain_jobs(tries: int, sleep) -> list[tuple[str, str, str]] | None:
    """launcher.my_jobs(), tried up to ``tries`` times; None if squeue never
    answered."""
    for i in range(tries):
        jobs = launcher.my_jobs()
        if jobs is not None:
            return jobs
        if i + 1 < tries:
            sleep(CHAIN_SQUEUE_WAIT_S)
    return None


def _check_queue(after: str | None, *, out=print, sleep=time.sleep) -> None:
    """The squeue check before a link of the chain is submitted; returns
    when one may be. ``after`` is the job id of the link that asks; None for
    ``--start``. Only jobs of this user named exactly CHAIN_NAME count.

    - A link that finds another such job started (CHAIN_STARTED_STATES) with
      a lower job id raises DuplicateLink, with the pending ones: that link
      is tonight's, and this one submits the successor only if none is
      pending, at this read and at a second one DUPLICATE_RECHECK_S later
      (_successor).
    - Another such job pending raises ChainPending.
    - ``--start`` is also refused while such a job is live, and when squeue
      does not answer (launcher.LaunchError).
    - A link whose squeue gets no answer in CHAIN_SQUEUE_TRIES tries goes
      on: a lost link ends the chain, while two chains meet again the next
      night, where the rules above leave at most one."""
    jobs = _chain_jobs(1 if after is None else CHAIN_SQUEUE_TRIES, sleep)
    if jobs is None:
        if after is None:
            raise launcher.LaunchError("squeue did not answer; nothing submitted")
        out(f"pm results-sync: squeue did not answer in {CHAIN_SQUEUE_TRIES} tries, so another "
            f"{CHAIN_NAME} job cannot be ruled out; submitting the successor and syncing anyway "
            "(two chains meet again at the next night's links)")
        return
    others = [(j, s) for j, n, s in jobs if n == CHAIN_NAME and j != after]
    pending = [j for j, s in others if s == "PENDING"]
    if after is not None and launcher.is_job_id(after):
        lower = sorted((j for j, s in others if s in CHAIN_STARTED_STATES
                        and launcher.is_job_id(j) and int(j) < int(after)), key=int)
        if lower:
            raise DuplicateLink(f"the {CHAIN_NAME} job {lower[0]} started before this one and "
                                f"has a lower job id, so it is tonight's link; job {after} "
                                "does not sync", pending=pending)
    if pending:
        raise ChainPending(f"a {CHAIN_NAME} job {pending} is pending; nothing submitted",
                           jobs=pending)
    live = [j for j, s in others if s in launcher.LIVE_STATES]
    if after is None and live:
        raise launcher.LaunchError(f"a {CHAIN_NAME} job {live} is live and submits the "
                                   "next link itself; nothing submitted")


def submit_chain(*, code_dir: Path | None, after: str | None = None, dry_run: bool = False,
                 now: datetime | None = None, out=print, sleep=time.sleep,
                 queue: bool = True) -> str | None:
    """Submit a link of the nightly chain from the snapshot ``code_dir`` (it
    must record its commit, GIT_COMMIT): a job named CHAIN_NAME on
    CHAIN_PARTITION with 1 CPU and a CHAIN_TIME limit, beginning at
    ``next_begin(now)``, running ``chain_script``. ``after`` is the job id
    of the link that submits its successor; None for the first link, which
    a person submits (``--start``). Returns the job id; None for a dry run,
    which prints the sbatch line and the job script and submits nothing.
    ``_check_queue`` runs first and raises, submitting nothing, when no link
    may be submitted; ``queue`` False skips it, for a duplicate link that
    already read the queue."""
    if code_dir is None:
        if not dry_run:
            raise launcher.LaunchError("no code snapshot given; the chain runs only from one")
        out("would make a code snapshot (scripts/snapshot_code.sh) and submit from it")
        code = {"sha": "<the snapshot's commit>", "snapshot": "<the snapshot>"}
    else:
        code = launcher.tree_code(code_dir)
    if not code.get("snapshot") or not code.get("sha"):
        raise launcher.LaunchError(f"{code_dir} is not a code snapshot "
                                   "(scripts/snapshot_code.sh); the chain runs only from one")
    if queue:
        _check_queue(after, out=out, sleep=sleep)
    begin = next_begin(now)
    args = chain_args(begin)
    script = chain_script(code)
    if dry_run:
        out("sbatch " + " ".join(args))
        out("  # job script:\n" + "\n".join("  # " + ln for ln in script.splitlines()))
        return None
    with _without_sbatch_env():
        job = launcher.sbatch(args, script)
    out(f"submitted  {CHAIN_NAME} job {job} from {code['snapshot']} ({code['sha'][:12]}), "
        f"beginning {begin:%Y-%m-%d %H:%M} local time ({CHAIN_HOUR_UTC:02d}:00 UTC)")
    return job


def start_chain(*, snapshot: str | None, dry_run: bool, out=print) -> int:
    """``--start``: the chain's first link, submitted by a person once. It
    makes a code snapshot unless ``snapshot`` names one, and only after the
    queue check passed, so a refused start leaves no snapshot behind; a dry
    run makes none and submits nothing. A submitted start writes a record
    (outcome STARTED) in this process's store, the real one unless PM_ROOT
    says otherwise: the status reader counts staleness from it until the
    first push."""
    code_dir = Path(snapshot) if snapshot else None
    try:
        if code_dir is None and not dry_run:
            _check_queue(None, out=out)
            code = launcher.snapshot(f"{CHAIN_NAME}-{datetime.now():%Y%m%d-%H%M%S}")
            code_dir = Path(code["snapshot"])
        job = submit_chain(code_dir=code_dir, dry_run=dry_run, out=out)
    except launcher.LaunchError as exc:
        print(f"pm results-sync --start: {exc}", file=sys.stderr)
        return 1
    if job is None:
        return 0                           # a dry run
    res = Result(time=store.now_iso(), store=str(paths.root()),
                 repo=str(paths.results_repo_dir()), outcome=STARTED,
                 successor={"ok": True, "job": job, "text": f"submitted job {job} (--start)"})
    try:
        out(f"record: {_write_record(res)}")
    except OSError as err:
        print(f"pm results-sync --start: job {job} is submitted, but the start's record could "
              f"not be written: {_os_error(err)}", file=sys.stderr)
        return 1
    return 0


@contextlib.contextmanager
def _without_sbatch_env():
    """sbatch reads SBATCH_* variables as options, so none reaches the
    sbatch of a link: they are out of this process's environment while it
    runs, and back after. The job script's ``env -u`` (chain_command) names
    them too."""
    saved = {k: os.environ.pop(k) for k in list(os.environ) if k.startswith("SBATCH_")}
    try:
        yield
    finally:
        os.environ.update(saved)


def _record_duplicate(exc: DuplicateLink, out, successor: dict | None = None) -> int:
    """A duplicate link's record (outcome "duplicate", the reason as its
    error, and what it did about the successor); 0 when it was written."""
    res = Result(time=store.now_iso(), store=str(paths.root()),
                 repo=str(paths.results_repo_dir()), outcome=exc.outcome, successor=successor)
    try:
        out(f"record: {_write_record(res, exc)}")
    except OSError as err:
        out(f"pm results-sync: the duplicate link's record could not be written: "
            f"{_os_error(err)}")
        return 1
    return 0


def _pause(seconds: float) -> None:
    """The duplicate link's wait before it reads the queue again (tests
    replace it)."""
    time.sleep(seconds)


def _successor(job: str, out) -> tuple[dict, DuplicateLink | None]:
    """Link ``job`` submits its successor: what happened, for its record
    (``ok``, ``job``, ``text``), and the DuplicateLink when this link is a
    duplicate. A duplicate submits the successor when no link is pending:
    the lower-id link may have deferred to this one, which was pending when
    it looked, and then nothing else would. It reads the queue a second
    time, DUPLICATE_RECHECK_S later, before it does: when the two links
    began together, the lower-id one may be submitting the successor right
    then, and two successors would make two chains that begin together
    again the next night."""
    dup = None
    try:
        for read in (1, 2):
            try:
                new = submit_chain(code_dir=launcher.REPO_ROOT, after=job, out=out)
                break
            except DuplicateLink as exc:
                dup = exc
                out(f"pm results-sync: duplicate link: {exc}")
                if exc.pending:
                    raise ChainPending(f"a {CHAIN_NAME} job {exc.pending} is pending; nothing "
                                       "submitted", jobs=exc.pending) from None
                if read == 1:
                    out(f"pm results-sync: no link is pending; reading the queue again in "
                        f"{DUPLICATE_RECHECK_S:g} s before job {job} submits the successor")
                    _pause(DUPLICATE_RECHECK_S)
                    continue
                new = submit_chain(code_dir=launcher.REPO_ROOT, after=job, out=out,
                                   queue=False)
        return {"ok": True, "job": new, "text": f"submitted job {new}"}, dup
    except ChainPending as exc:
        out(f"pm results-sync: no successor from job {job}: {exc}; that job continues "
            "the chain")
        return {"ok": True, "job": exc.jobs[0] if exc.jobs else None,
                "text": f"pending job {', '.join(exc.jobs)} continues the chain"}, dup
    except Exception as exc:              # noqa: BLE001 -- reported; the sync still runs
        out(f"pm results-sync: NO SUCCESSOR; the chain ends with job {job} unless a person "
            f"starts it again (scripts/pm results-sync --start): {type(exc).__name__}: {exc}")
        return {"ok": False, "job": None,
                "text": f"NO SUCCESSOR: {type(exc).__name__}: {exc}"[:2000]}, dup


def run_chain(out=print) -> int:
    """``--chain``, a link's command: submit the successor, then sync. Only a
    job named CHAIN_NAME submits a successor; ``--chain`` run by hand, or
    inside an interactive job, only syncs. A link that finds a started link
    with a lower job id does not sync, submits the successor unless a link
    is pending, and records outcome "duplicate". A link that finds another
    link pending submits nothing and syncs: the pending link continues the
    chain. A failed submission does not stop the sync; it, or a failed
    sync, makes the exit status 1. The record says what the link did about
    its successor."""
    rc = 0
    succ = None
    job, name = os.environ.get("SLURM_JOB_ID"), os.environ.get("SLURM_JOB_NAME")
    if job and name == CHAIN_NAME:
        succ, dup = _successor(job, out)
        rc = 0 if succ["ok"] else 1
        if dup is not None:
            return max(rc, _record_duplicate(dup, out, succ))
    else:
        out(f"pm results-sync --chain: not a job named {CHAIN_NAME} (SLURM_JOB_NAME "
            f"{name!r}), so no successor; one sync")
    return max(rc, _sync_and_report(push=True, dry_run=False, successor=succ))


# ---------------------------------------------------------------------------
# pm results-sync
# ---------------------------------------------------------------------------

def _cmd_results_sync(args) -> int:
    if args.status and (args.dry_run or args.no_push or args.snapshot):
        print("pm results-sync: --status goes with no other option; it only reads the "
              "records", file=sys.stderr)
        return 2
    if args.status:
        return print_status()
    chain = args.start or args.chain
    if chain and args.no_push:
        print("pm results-sync: --no-push does not go with --start or --chain; the chain "
              "always pushes", file=sys.stderr)
        return 2
    if args.snapshot and not args.start:
        print("pm results-sync: --snapshot goes only with --start", file=sys.stderr)
        return 2
    if args.chain and args.dry_run:
        print("pm results-sync: --dry-run goes with --start, not --chain", file=sys.stderr)
        return 2
    if args.start:
        return start_chain(snapshot=args.snapshot, dry_run=args.dry_run)
    if args.chain:
        return run_chain()
    return _sync_and_report(push=not args.no_push, dry_run=args.dry_run)


def register(subparsers) -> None:
    p = subparsers.add_parser(
        "results-sync", help="copy the store's small files to the paper-memory-results "
        "branch and push it (runbook §6)")
    p.add_argument("--dry-run", action="store_true",
                   help="print the files and the tree a sync would commit; write nothing. "
                   "With --start: print the sbatch line; submit nothing")
    p.add_argument("--no-push", action="store_true",
                   help="commit in the results repository only; contact no remote")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--start", action="store_true",
                   help=f"submit the nightly chain's first job ({CHAIN_NAME}, "
                   f"{CHAIN_PARTITION}, {CHAIN_HOUR_UTC:02d}:00 UTC) from a code snapshot")
    g.add_argument("--chain", action="store_true",
                   help="what a job of the chain runs: submit the next night's job, then sync")
    g.add_argument("--status", action="store_true",
                   help="print the latest sync record and when a push last went through; "
                   "exit 1 unless the latest sync is ok")
    p.add_argument("--snapshot", help="with --start: an existing code snapshot to run from")
    p.set_defaults(func=_cmd_results_sync)
