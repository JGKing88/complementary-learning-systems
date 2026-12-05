"""The nightly copy of the store's small files to a git branch (runbook §6, B20).

    scripts/pm results-sync              # copy, commit and push
    scripts/pm results-sync --no-push    # copy and commit in the results repository only
    scripts/pm results-sync --dry-run    # print the files and the tree; write nothing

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
- ``testsets/s<stream>/sha256.json``, the test-set hash lists.

Heartbeats, records (``.npz``), checkpoints, logs, the queue, status files,
streams, xi tables, capacity results, the test sets and their provenance all
stay out.

**Guards.** The walk opens each directory and file relative to its parent's
descriptor with ``O_NOFOLLOW``, so it never follows a symlink. It refuses, by
name, a symlink anywhere the copy set reaches (a run directory, a listed
file, anything under grids/ or contract/), a file over ``MAX_FILE_BYTES``, a
copy set over ``MAX_TOTAL_BYTES``, an array or checkpoint suffix, a suffix
not in ``TEXT_SUFFIXES``, and a file holding a NUL byte. A refusal commits
nothing. It leaves out, and lists, the temporary files of the store's atomic
writes (``.<name>.<...>.tmp``) and the entries of runs/ that are not
directories. A run's ``log`` symlink is never opened: the walk opens only the
two listed names in a run directory.

**Git.** The branch lives in its own bare repository,
``paths.results_repo_dir()``, beside the store on the pool. Every git call
names that repository with ``--git-dir``, runs inside it, and runs with the
caller's ``GIT_*`` variables removed (the ssh ones stay), so no call can
reach the repository, index, HEAD or stash of the checkout the command runs
from. No call uses an index or a work tree. Python reads the files and
hashes every blob and tree in git's object format; ``git hash-object -w``
writes each object the repository lacks, and the sync stops if git's hash of
any object differs from its own. Every file has mode 100644, so the tree
depends only on the copied paths and bytes, and the same store gives the
same tree in any repository. When the branch tip already has that tree the
sync makes no commit. Otherwise ``git commit-tree`` makes one on the tip,
and ``git update-ref`` moves the branch only if the tip is still the one the
sync read. The branch is an orphan: its first commit has no parent, and its
tree holds only ``results/``.

**Push.** ``git push --porcelain <remote> REFSPEC``, where ``REFSPEC`` is the
fixed ``refs/heads/paper-memory-results:refs/heads/paper-memory-results``.
No function takes a ref name, and ``_checked_refspec`` refuses any refspec
built from ``BRANCH`` that is not ``REFSPEC``, and main or master outright.
Without a ``+`` git never forces, and the code never adds ``--force``. A
rejected push (someone else moved the remote branch) is reported and
recorded, never retried and never forced. Every sync pushes the branch tip,
so a sync killed between its commit and its push leaves a commit that the
next sync pushes. The remote is ``PM_RESULTS_REMOTE`` if set, else the origin
``REMOTE``. Only the real store's files go to the origin; a local remote must
be a bare repository. ``--no-push`` never contacts a remote.

**Records.** Every sync but a dry run writes one JSON record into
``paths.results_sync_dir()`` (``status/results_sync/`` in the store) by
atomic rename: time, outcome, commit, tree, file count, run count, the
index's sha256, and whether the push went through. A refused or failed sync
gets a record too, with the error. Nothing else in the store is written.
"""
from __future__ import annotations

import contextlib
import errno
import hashlib
import os
import re
import socket
import stat
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import cached_property
from pathlib import Path

import cls_paths

from . import paths, store, testsets

BRANCH = "paper-memory-results"
REF = "refs/heads/paper-memory-results"
REFSPEC = "refs/heads/paper-memory-results:refs/heads/paper-memory-results"
FORBIDDEN_BRANCHES = frozenset({"main", "master"})

# The prefix of every path in the branch's tree. It names a place inside git's
# tree, not a directory on disk.
TREE_PREFIX = "results/paper_memory"

REMOTE = "git@github.com:JGKing88/complementary-learning-systems.git"
REMOTE_ENV = "PM_RESULTS_REMOTE"
_ORIGIN_NAME = "jgking88/complementary-learning-systems"

# Today runs.csv is 2 KB for 10 runs and a manifest about 15 KB, so 2,600 runs
# come to about 0.5 MB of index and 40 MB of manifests and summaries.
MAX_FILE_BYTES = 8 << 20
MAX_TOTAL_BYTES = 256 << 20
TEXT_SUFFIXES = frozenset({".json", ".csv", ".sha256", ".yaml", ".yml", ".md", ".txt"})
ARRAY_SUFFIXES = frozenset({".npz", ".npy", ".pt", ".pth", ".ckpt", ".pkl", ".pickle",
                            ".h5", ".hdf5", ".safetensors", ".bin", ".gz", ".zip", ".tar"})

AUTHOR = ("pm results-sync", "pm-results-sync@invalid")
STORE_KEY = "pmresultssync.store"     # in the results repository's config
GIT_TIMEOUT_S = 120
PUSH_TIMEOUT_S = 600
ZERO_SHA = "0" * 40
_KEEP_GIT_ENV = frozenset({"GIT_SSH", "GIT_SSH_COMMAND", "GIT_SSH_VARIANT", "GIT_ASKPASS"})
_STREAM_DIR = re.compile(r"^s(?:0|[1-9][0-9]*)$")
_DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
_FILE_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK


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
def _maybe_dir(dir_fd: int, name: str):
    """``_subdir`` for a top-level directory of the store, or None if the
    store has none (a new store has no grids/ yet). ``name`` is one part: a
    path of several would let the kernel follow a symlink in its middle."""
    if "/" in name:
        raise ValueError(f"{name} is not a single directory name")
    kind = _kind(dir_fd, name, name)
    if kind is None:
        yield None
        return
    if kind != "dir":
        raise Refused(f"{name} is not a directory")
    with _subdir(dir_fd, name, name) as fd:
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
    list), or None if the store has none."""
    kind = _kind(dir_fd, name, rel)
    if kind is None:
        return None
    if kind != "file":
        raise Refused(f"{rel} is not a regular file")
    return _read(dir_fd, name, rel, max_file)


def _whole_dir(dir_fd: int, rel: str, items: list, left_out: list, max_file: int) -> None:
    """Every file under a directory, at any depth (grids/, contract/)."""
    for name in sorted(os.listdir(dir_fd)):
        r = f"{rel}/{name}"
        kind = _kind(dir_fd, name, r)
        if kind == "dir":
            with _subdir(dir_fd, name, r) as sub:
                _whole_dir(sub, r, items, left_out, max_file)
        elif kind == "file" and _is_temp(name):
            left_out.append((r, "the temporary file of an unfinished atomic write"))
        elif kind == "file":
            items.append(_read(dir_fd, name, r, max_file))
        elif kind is not None:
            raise Refused(f"{r} is not a regular file")


def collect(*, max_file: int = MAX_FILE_BYTES, max_total: int = MAX_TOTAL_BYTES) -> CopySet:
    """The copy set of the store at ``paths.root()``, read and checked. Raises
    Refused, naming the file, for anything it must not copy."""
    root = paths.root()
    runs, (index_dir, index_name) = _rel(paths.runs_dir()), Path(_rel(store.index_path())).parts
    grids, contract_dir = _rel(paths.grids_dir()), _rel(paths.contract_dir())
    testsets_top = _rel(paths.testsets_dir(0).parent)
    items: list[Item] = []
    left_out: list[tuple[str, str]] = []
    # The root itself may be reached through a link: the caller named it.
    root_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with _maybe_dir(root_fd, runs) as runs_fd:
            for name in sorted(os.listdir(runs_fd)) if runs_fd is not None else []:
                rel = f"{runs}/{name}"
                if _kind(runs_fd, name, rel) != "dir":
                    left_out.append((rel, "not a run directory"))
                    continue
                with _subdir(runs_fd, name, rel) as d:
                    for fname in (store.MANIFEST, store.SUMMARY):
                        it = _listed_file(d, fname, f"{rel}/{fname}", max_file)
                        if it is not None:
                            items.append(it)
        with _maybe_dir(root_fd, index_dir) as d:
            it = None if d is None else _listed_file(d, index_name, f"{index_dir}/{index_name}",
                                                      max_file)
            if it is not None:
                items.append(it)
        for top in (grids, contract_dir):
            with _maybe_dir(root_fd, top) as d:
                if d is not None:
                    _whole_dir(d, top, items, left_out, max_file)
        with _maybe_dir(root_fd, testsets_top) as ts:
            for name in sorted(os.listdir(ts)) if ts is not None else []:
                rel = f"{testsets_top}/{name}"
                if not _STREAM_DIR.match(name) or _kind(ts, name, rel) != "dir":
                    continue                     # only s<stream> directories hold a hash list
                with _subdir(ts, name, rel) as d:
                    it = _listed_file(d, testsets.SHA_FILE, f"{rel}/{testsets.SHA_FILE}",
                                      max_file)
                    if it is not None:
                        items.append(it)
    finally:
        os.close(root_fd)
    items.sort(key=lambda it: it.rel)
    total = 0
    for it in items:
        total += len(it.data)
        if total > max_total:
            raise Refused(f"the copy set passes the total cap of {max_total} bytes at "
                          f"{it.rel} ({total} bytes so far)")
    if not items:
        raise Refused(f"the store at {root} holds nothing to copy; check PM_ROOT")
    return CopySet(root, items, left_out)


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
    """The caller's environment without its GIT_* variables (GIT_DIR,
    GIT_INDEX_FILE, GIT_WORK_TREE and the rest would point git at the caller's
    checkout), keeping the ssh ones a push may need, with a fixed identity and
    no prompts."""
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("GIT_") or k in _KEEP_GIT_ENV}
    env.update(GIT_TERMINAL_PROMPT="0",
               GIT_AUTHOR_NAME=AUTHOR[0], GIT_AUTHOR_EMAIL=AUTHOR[1],
               GIT_COMMITTER_NAME=AUTHOR[0], GIT_COMMITTER_EMAIL=AUTHOR[1])
    if "GIT_SSH" not in env and "GIT_SSH_COMMAND" not in env:
        env["GIT_SSH_COMMAND"] = "ssh -o BatchMode=yes"
    return env


def _git(git_dir: Path, args, *, input: bytes | None = None, check: bool = True,
         timeout: float = GIT_TIMEOUT_S, cwd: Path | None = None) -> subprocess.CompletedProcess:
    """Run ``git --git-dir=<git_dir> <args>`` inside ``cwd`` (the repository
    itself unless given), never in the caller's directory. ``git_dir`` is made
    absolute first, so it means the same inside ``cwd``."""
    git_dir = Path(os.path.abspath(git_dir))
    cmd = ["git", f"--git-dir={git_dir}", *[str(a) for a in args]]
    try:
        r = subprocess.run(cmd, input=input, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           cwd=str(cwd or git_dir), env=_git_env(), timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise GitError(f"{' '.join(cmd[2:])} took longer than {timeout} s") from exc
    if check and r.returncode:
        err = r.stderr.decode(errors="replace").strip()[-800:]
        raise GitError(f"git {' '.join(cmd[2:])} failed ({r.returncode}): {err}")
    return r


def _out(r: subprocess.CompletedProcess) -> str:
    return r.stdout.decode(errors="replace").strip()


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
        """``git init --bare`` under a temporary name, configured, then renamed
        into place, so a killed sync never leaves a half-made repository."""
        tmp = path.with_name(f".{path.name}.{socket.gethostname()}.{os.getpid()}.init")
        _git(tmp, ["init", "--bare", "--quiet"], cwd=path.parent)
        _git(tmp, ["config", STORE_KEY, os.path.realpath(store_root)])
        _git(tmp, ["config", "core.logAllRefUpdates", "true"])
        _git(tmp, ["symbolic-ref", "HEAD", REF])
        os.rename(tmp, path)

    def _check(self, store_root: Path) -> None:
        r = self.git("rev-parse", "--is-bare-repository", check=False)
        if r.returncode or _out(r) != "true":
            raise SyncError(f"{self.path} is not a bare git repository")
        fmt = _out(self.git("rev-parse", "--show-object-format"))
        if fmt != "sha1":
            raise SyncError(f"{self.path} uses {fmt} object names; the sync hashes sha1")
        got = _out(self.git("config", "--get", STORE_KEY, check=False))
        want = os.path.realpath(store_root)
        if got != want:
            raise SyncError(f"{self.path} holds the copy of the store {got or '(none)'}, not "
                            f"of {want}; pm results-sync did not make it for this store")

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
            raise GitError(f"the branch moved during the sync (expected {old or 'no branch'}): "
                           f"{r.stderr.decode(errors='replace').strip()}")


# ---------------------------------------------------------------------------
# The push
# ---------------------------------------------------------------------------

def _checked_refspec() -> str:
    """REFSPEC, the one refspec this module pushes, built from BRANCH and
    checked against REFSPEC and REF (the ref the commits go to): main and
    master are refused outright, and anything that is not REFSPEC (another
    branch, a "+" that would force) is refused too."""
    spec = f"refs/heads/{BRANCH}:refs/heads/{BRANCH}"
    names = set(re.split(r"[:/+]", f"{spec}:{REFSPEC}:{REF}"))
    if FORBIDDEN_BRANCHES & names:
        raise PushRefused(f"refusing to push {spec}: main and master are never pushed")
    if spec != REFSPEC or spec != f"{REF}:{REF}" or spec.startswith("+"):
        raise PushRefused(f"refusing to push {spec}: the only refspec pm results-sync "
                          f"pushes is {REFSPEC}")
    return spec


def _real_store() -> Path:
    return cls_paths.DEFAULT_RUNS_ROOT / "paper_memory"


def _names_origin(url: str) -> bool:
    return _ORIGIN_NAME in url.lower()


def _is_local(url: str) -> bool:
    return url.startswith(("/", "./", "../", "file://"))


def remote_url(remote: str | None = None) -> str:
    """Where the push goes: ``remote``, else ``PM_RESULTS_REMOTE``, else the
    origin. Refuses the origin for any store but the real one (a scratch
    store, a test's store), and a local remote that is not a bare repository
    (the cls checkout itself, say)."""
    url = remote or os.environ.get(REMOTE_ENV) or REMOTE
    if url.startswith("-"):
        raise PushRefused(f"refusing the remote {url!r}: it reads as an option")
    if _names_origin(url) and os.path.realpath(paths.root()) != os.path.realpath(_real_store()):
        raise PushRefused(f"the store {paths.root()} is not the real store {_real_store()}, "
                          f"and only the real store's files go to the origin {url}; set "
                          f"{REMOTE_ENV} to another remote or pass --no-push")
    if _is_local(url):
        # git push runs inside the results repository, so a relative path
        # would mean something else there: the push gets the absolute one.
        local = Path(os.path.abspath(url.removeprefix("file://")))
        r = _git(local, ["rev-parse", "--is-bare-repository"], check=False,
                 cwd=local) if local.is_dir() else None
        if r is None or r.returncode or _out(r) != "true":
            raise PushRefused(f"the local remote {url} is not a bare git repository")
        url = str(local)
    return url


def _push(repo: ResultsRepo, url: str) -> tuple[bool, str]:
    """Push the branch tip to ``url`` with REFSPEC, never forced. Returns
    (whether the remote now has the tip, what git said)."""
    spec = _checked_refspec()
    r = repo.git("push", "--porcelain", url, spec, check=False, timeout=PUSH_TIMEOUT_S)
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
    rec = {k: v for k, v in res.__dict__.items() if k != "record"}
    rec.update(branch=BRANCH, host=socket.gethostname(), pid=os.getpid(),
               left_out=[list(x) for x in res.left_out][:200],
               error=None if error is None else str(error))
    if error is not None:
        rec["outcome"] = error.outcome
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    path = paths.results_sync_dir() / f"sync_{stamp}_{os.getpid()}.json"
    store.atomic_write_json(path, rec)
    return path


def sync(*, push: bool = True, dry_run: bool = False, repo: Path | None = None,
         remote: str | None = None, max_file: int = MAX_FILE_BYTES,
         max_total: int = MAX_TOTAL_BYTES, out=None) -> Result:
    """Copy the store's small files to the branch, commit if the tree changed,
    and push unless ``push`` is False. ``dry_run`` runs every check a sync
    runs, prints the files and the tree to ``out`` and writes nothing.
    ``repo`` (the results repository) and ``remote`` default to
    ``paths.results_repo_dir()`` and ``remote_url()``. Raises SyncError, after
    writing a record unless ``dry_run``; a push that did not go through
    returns with ``pushed`` False."""
    root = paths.root()
    repo_path = Path(os.path.abspath(repo if repo is not None else paths.results_repo_dir()))
    res = Result(time=store.now_iso(), store=str(root), repo=str(repo_path), push_wanted=push)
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
        if url is None:
            res.push = "not pushed (--no-push)"
        else:
            res.pushed, res.push = _push(r, url)
    except SyncError as exc:
        if not dry_run:
            res.record = str(_write_record(res, exc))
        raise
    except OSError as exc:                 # an unreadable file, git missing, a full disk
        err = SyncError(f"{type(exc).__name__}: {exc}")
        if not dry_run:
            res.record = str(_write_record(res, err))
        raise err from exc
    res.record = str(_write_record(res))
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
    verdict = ("the branch tip has this tree, so a sync would make no commit" if same
               else "a sync would commit this tree")
    p(f"tree    {res.tree} ({verdict})")


# ---------------------------------------------------------------------------
# pm results-sync
# ---------------------------------------------------------------------------

def _cmd_results_sync(args) -> int:
    try:
        res = sync(push=not args.no_push, dry_run=args.dry_run)
    except SyncError as exc:
        print(f"pm results-sync: {exc.outcome}: {exc}", file=sys.stderr)
        return 1
    if args.dry_run:
        return 0
    what = (f"committed {res.commit} on {res.parent or 'no parent (the first commit)'}"
            if res.new_commit else f"no change since {res.commit}")
    print(f"pm results-sync: {what}; tree {res.tree}, {res.files} files, {res.runs} runs; "
          f"push: {res.push}")
    print(f"record: {res.record}")
    if not res.ok:
        print(f"pm results-sync: the push did not go through ({res.push}). Nothing was "
              f"forced. The branch in {res.repo} holds {res.commit}; a person decides how "
              "to bring the two together, and the next sync pushes again.", file=sys.stderr)
        return 1
    return 0


def register(subparsers) -> None:
    p = subparsers.add_parser(
        "results-sync", help="copy the store's small files to the paper-memory-results "
        "branch and push it (runbook §6)")
    p.add_argument("--dry-run", action="store_true",
                   help="print the files and the tree a sync would commit; write nothing")
    p.add_argument("--no-push", action="store_true",
                   help="commit in the results repository only; contact no remote")
    p.set_defaults(func=_cmd_results_sync)
