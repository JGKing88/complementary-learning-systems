"""B20: pm results-sync, the nightly copy of the store's small files to the
paper-memory-results branch (runbook §6).

Every test runs on conftest's scratch store with a bare repository in
tmp_path as the remote. ``_no_real_remote`` fails a test at any git call that
names GitHub or the origin, before git runs, points HOME at tmp_path (no
stored credentials) and makes ssh fail, so even a broken guard in the module
cannot reach the real remote.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import os
import signal
import stat
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from analysis.paper_memory import cli, paths
from analysis.paper_memory import results_sync as rs

REPO_ROOT = Path(__file__).resolve().parents[3]
RETIRED = "contract/retired/94f9d2fa_20261204T043100Z"
RUN_T = "T1-agenthash-noxi-s42"
RUN_P = "T2-iw-ewc-pre-noxi-s42@final--10x200--p3"

# The copy set of the store ``store_tree`` builds, relative to its root.
EXPECTED = sorted([
    f"runs/{RUN_T}/manifest.json",
    f"runs/{RUN_P}/manifest.json",
    f"runs/{RUN_P}/summary.json",
    "index/runs.csv",
    "contract/contract_v1.json",
    "contract/contract_v1.sha256",
    "contract/testsets_v1.json",
    f"{RETIRED}/contract_v1.json",
    f"{RETIRED}/contract_v1.sha256",
    "grids/inweights_methods_grid_v2.json",
    "grids/x-y.json",
    "grids/x.json",
    "grids/x/rule.yaml",
    "testsets/s42/sha256.json",
    "testsets/s43/sha256.json",
])


# ---------------------------------------------------------------------------
# Helpers and fixtures
# ---------------------------------------------------------------------------

def _env() -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@invalid", GIT_COMMITTER_NAME="t",
               GIT_COMMITTER_EMAIL="t@invalid", GIT_TERMINAL_PROMPT="0",
               GIT_CONFIG_NOSYSTEM="1")
    return env


def git(*args, cwd=None, input: bytes | None = None, check: bool = True) -> str:
    """A git call of the test's own, with the caller's GIT_* variables removed."""
    r = subprocess.run(["git", *[str(a) for a in args]], cwd=cwd, input=input,
                       capture_output=True, env=_env())
    if check:
        assert r.returncode == 0, (args, r.stderr.decode())
    return r.stdout.decode().strip()


def tip(git_dir: Path) -> str | None:
    out = git(f"--git-dir={git_dir}", "rev-parse", "--verify", "--quiet", rs.REF, check=False)
    return out or None


def tree_files(git_dir: Path, rev: str) -> list[str]:
    return sorted(git(f"--git-dir={git_dir}", "ls-tree", "-r", "--name-only", rev).splitlines())


def records(pm_root: Path) -> list[dict]:
    d = pm_root / "status" / "results_sync"
    return [json.loads(p.read_text()) for p in sorted(d.glob("*.json"))] if d.exists() else []


def write(p: Path, data: bytes | str) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data.encode() if isinstance(data, str) else data)
    return p


def snapshot(top: Path) -> dict:
    """Every entry under ``top``: kind, mode, bytes or link target."""
    out = {}
    for dirpath, dirnames, filenames in os.walk(top):
        for n in dirnames + filenames:
            p = Path(dirpath) / n
            st = os.lstat(p)
            if stat.S_ISLNK(st.st_mode):
                out[str(p)] = ("link", os.readlink(p))
            elif stat.S_ISDIR(st.st_mode):
                out[str(p)] = ("dir", stat.S_IMODE(st.st_mode))
            else:
                out[str(p)] = ("file", stat.S_IMODE(st.st_mode), p.read_bytes())
    return out


@pytest.fixture(autouse=True)
def _no_real_remote(monkeypatch, tmp_path):
    """No test reaches GitHub, whatever the module under test does."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("GIT_SSH_COMMAND", "false")
    monkeypatch.delenv(rs.REMOTE_ENV, raising=False)
    real = rs._git

    def guarded(git_dir, args, **kw):
        a = [str(x) for x in args]
        if any("github" in x.lower() or rs._names_origin(x) for x in a):
            pytest.fail(f"a test reached for the real remote: git {a}")
        return real(git_dir, args, **kw)

    monkeypatch.setattr(rs, "_git", guarded)


@pytest.fixture
def store_tree(pm_root, tmp_path):
    """A scratch store with every kind of file the real one holds, plus files
    the copy set must leave out."""
    r = pm_root
    logs = tmp_path / "logs"
    write(logs / "pm_1.out", "a log, never copied\n")
    for run in (RUN_T, RUN_P):
        d = r / "runs" / run
        write(d / "manifest.json", json.dumps({"run_id": run, "status": "complete"}))
        write(d / "heartbeat.json", json.dumps({"t": 1}))
        os.symlink(logs / "pm_1.out", d / "log")
    write(r / "runs" / RUN_T / "ckpts" / "navigate_final.pt", b"PK\x03\x04\x00\x00weights")
    write(r / "runs" / RUN_P / "summary.json", json.dumps({"P": 0.5, "ACC": 0.7}))
    with open(r / "runs" / RUN_P / "blockend.npz", "wb") as f:
        np.savez(f, reached=np.zeros((2, 2, 20), dtype=bool))
    with open(r / "runs" / RUN_P / "per_update.npz", "wb") as f:
        np.savez(f, steps=np.arange(5))
    write(r / "runs" / RUN_P / "superseded.20261204T000000Z" / "summary.json", "{}")
    write(r / "runs" / "README.txt", "not a run\n")
    write(r / "index" / "runs.csv", "run_id,kind\nT1-agenthash-noxi-s42,training\n")
    write(r / "index" / "other.csv", "a,b\n")
    write(r / "contract" / "contract_v1.json", json.dumps({"version": 1}))
    write(r / "contract" / "contract_v1.sha256", "abc  contract_v1.json\n")
    write(r / "contract" / "testsets_v1.json", json.dumps({"s42": {}}))
    write(r / "contract" / ".contract_v1.json.k2j3.tmp", "half writ")
    write(r / RETIRED / "contract_v1.json", json.dumps({"version": 0}))
    write(r / RETIRED / "contract_v1.sha256", "def  contract_v1.json\n")
    write(r / "grids" / "inweights_methods_grid_v2.json", json.dumps({"grid": [1, 2]}))
    # Names whose order differs between a plain sort and git's (a directory's
    # name sorts as if it ended in "/"): x-y.json, x.json, x/.
    write(r / "grids" / "x.json", "{}")
    write(r / "grids" / "x-y.json", "[]")
    write(r / "grids" / "x" / "rule.yaml", "pick: best\n")
    for s in (42, 43):
        t = r / "testsets" / f"s{s}"
        write(t / "sha256.json", json.dumps({"test_p0_n30.json": "aa" * 32}))
        write(t / "test_p0_n30.json", json.dumps({"arenas": ["secret"]}))
        write(t / "tune_p9001_n10.json", json.dumps({"arenas": []}))
        write(t / "provenance.json", json.dumps({"by": "B3"}))
    write(r / "testsets" / "README.md", "not a stream\n")
    write(r / "streams" / "stream_42.jsonl.gz", b"\x1f\x8b\x08\x00gz")
    write(r / "streams" / "stream_42.meta.json", "{}")
    write(r / "queue" / "tranches" / "T2.json", "{}")
    write(r / "status" / "status.json", "{}")
    write(r / "status" / "ledger.csv", "a\n")
    write(r / "status" / "daily" / "2026-12-04.md", "# day\n")
    write(r / "xi_tables" / "s42" / "a.npz", b"PK\x03\x04\x00")
    write(r / "capacity" / "s42" / "c.json", "{}")
    write(r / "stand_in" / "navigate_final.pt", b"\x00")
    write(r / "README.md", "# store\n")
    return r


@pytest.fixture
def remote(tmp_path) -> Path:
    p = tmp_path / "remote.git"
    git("init", "--bare", "--quiet", p)
    return p


@pytest.fixture
def repo(pm_root) -> Path:
    """Where the sync keeps its repository for the scratch store."""
    return paths.results_repo_dir()


# ---------------------------------------------------------------------------
# The copy set
# ---------------------------------------------------------------------------

def test_repo_sits_beside_the_store(pm_root, repo):
    assert repo == pm_root.parent / f"{pm_root.name}_results.git"
    assert pm_root not in repo.parents


def test_copies_exactly_the_listed_set(store_tree, repo):
    res = rs.sync(push=False)
    assert res.outcome == "committed" and res.ok
    # The runbook's path, spelled out here rather than read from the module.
    assert tree_files(repo, res.commit) == sorted(f"results/paper_memory/{r}" for r in EXPECTED)
    for rel in EXPECTED:
        got = subprocess.run(["git", f"--git-dir={repo}", "show", f"{res.commit}:"
                              f"{rs.TREE_PREFIX}/{rel}"], capture_output=True, env=_env())
        assert got.stdout == (store_tree / rel).read_bytes(), rel
    assert res.files == len(EXPECTED) and res.runs == 2
    assert dict(res.left_out) == {
        "runs/README.txt": "not a run directory",
        "contract/.contract_v1.json.k2j3.tmp":
            "the temporary file of an unfinished atomic write"}
    # The tree holds only results/, so the branch is an orphan of results alone.
    assert git(f"--git-dir={repo}", "ls-tree", "--name-only", res.commit) == "results"
    assert git(f"--git-dir={repo}", "rev-list", "--parents", res.commit) == res.commit


def test_commit_message_names_run_count_and_index_hash(store_tree, repo):
    res = rs.sync(push=False)
    msg = git(f"--git-dir={repo}", "log", "-1", "--format=%B", res.commit)
    idx = hashlib.sha256((store_tree / "index" / "runs.csv").read_bytes()).hexdigest()
    assert msg.splitlines()[0] == f"paper_memory results: 2 runs, index sha256 {idx[:12]}"
    assert f"runs: 2\n" in msg and f"index/runs.csv sha256: {idx}" in msg
    assert res.index_sha256 == idx


@pytest.mark.parametrize("make, name, why", [
    (lambda r, t: (os.unlink(r / "runs" / RUN_P / "manifest.json"),
                   os.symlink(write(t / "elsewhere.json", "{}"),
                              r / "runs" / RUN_P / "manifest.json")),
     f"runs/{RUN_P}/manifest.json", "symlink"),
    (lambda r, t: os.symlink(write(t / "secret.json", "{}"), r / "runs" / RUN_T / "summary.json"),
     f"runs/{RUN_T}/summary.json", "symlink"),
    (lambda r, t: (write(t / "outside" / "manifest.json", "{}"),
                   os.symlink(t / "outside", r / "runs" / "T9-x-noxi-s42")),
     "runs/T9-x-noxi-s42", "symlink"),
    (lambda r, t: os.symlink(write(t / "c.json", "{}"), r / "contract" / "extra.json"),
     "contract/extra.json", "symlink"),
    (lambda r, t: os.symlink(t, r / "grids" / "loop"), "grids/loop", "symlink"),
    (lambda r, t: (write(t / "s44" / "sha256.json", "{}"),
                   os.symlink(t / "s44", r / "testsets" / "s44")),
     "testsets/s44", "symlink"),
    (lambda r, t: (os.unlink(r / "index" / "runs.csv"),
                   os.symlink(write(t / "i.csv", "a\n"), r / "index" / "runs.csv")),
     "index/runs.csv", "symlink"),
    (lambda r, t: np.save(r / "grids" / "table.npy", np.zeros(3)), "grids/table.npy",
     "array or checkpoint"),
    (lambda r, t: write(r / "contract" / "retired" / "w.pt", b"x"), "contract/retired/w.pt",
     "array or checkpoint"),
    (lambda r, t: write(r / "grids" / "blob.json", b'{"a": "\x00"}'), "grids/blob.json",
     "NUL byte"),
    (lambda r, t: write(r / "grids" / "run.sh", "echo\n"), "grids/run.sh",
     "not one of the text suffixes"),
    (lambda r, t: os.mkfifo(r / "grids" / "pipe.json"), "grids/pipe.json",
     "not a regular file"),
])
def test_guards_refuse_by_name_and_commit_nothing(store_tree, tmp_path, repo, pm_root,
                                                  make, name, why):
    make(store_tree, tmp_path)
    with pytest.raises(rs.Refused) as exc:
        rs.sync(push=False)
    assert name in str(exc.value) and why in str(exc.value)
    assert not repo.exists() or tip(repo) is None
    (rec,) = records(pm_root)
    assert rec["outcome"] == "refused" and name in rec["error"] and rec["commit"] is None


@pytest.mark.parametrize("where", ["file", "dir"])
def test_the_open_itself_refuses_a_symlink(store_tree, tmp_path, repo, monkeypatch, where):
    """O_NOFOLLOW: a symlink that took a file's or a directory's place after
    the check looked is refused at the open. ``blind`` stands for that check,
    seeing what the entry was before the swap."""
    if where == "file":
        name = f"runs/{RUN_P}/summary.json"
        os.unlink(store_tree / name)
        os.symlink(write(tmp_path / "theirs.json", "{}"), store_tree / name)
    else:
        name = "runs/T9-x-noxi-s42"
        write(tmp_path / "outside" / "manifest.json", "{}")
        os.symlink(tmp_path / "outside", store_tree / name)

    def blind(dir_fd, entry, rel):
        try:
            st = os.stat(entry, dir_fd=dir_fd)
        except FileNotFoundError:
            return None
        return "dir" if stat.S_ISDIR(st.st_mode) else \
            "file" if stat.S_ISREG(st.st_mode) else "other"

    monkeypatch.setattr(rs, "_kind", blind)
    with pytest.raises(rs.Refused, match=f"{name} is a symlink"):
        rs.sync(push=False)
    assert not repo.exists() or tip(repo) is None


def test_a_relative_repository_path_works(store_tree, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    res = rs.sync(push=False, repo=Path("rel.git"))
    assert res.repo == str(tmp_path / "rel.git") and tip(tmp_path / "rel.git") == res.commit


def test_a_refusal_after_a_sync_leaves_the_branch(store_tree, repo):
    first = rs.sync(push=False).commit
    write(store_tree / "grids" / "w.ckpt", b"x")
    with pytest.raises(rs.Refused, match="grids/w.ckpt"):
        rs.sync(push=False)
    assert tip(repo) == first


def test_oversized_file_is_refused_by_name(store_tree, repo, pm_root):
    first = rs.sync(push=False).commit
    write(store_tree / "runs" / RUN_P / "summary.json", "x" * 1001)
    with pytest.raises(rs.Refused) as exc:
        rs.sync(push=False, max_file=1000)
    assert f"runs/{RUN_P}/summary.json is 1001 bytes, over the per-file cap of 1000" \
        in str(exc.value)
    assert tip(repo) == first
    assert git(f"--git-dir={repo}", "rev-list", "--count", rs.REF) == "1"


def test_total_cap_is_refused_naming_the_file_that_passes_it(store_tree, repo):
    sizes = {rel: (store_tree / rel).stat().st_size for rel in EXPECTED}
    cap = sum(sizes[r] for r in EXPECTED[:3])
    with pytest.raises(rs.Refused) as exc:
        rs.sync(push=False, max_total=cap)
    assert f"passes the total cap of {cap} bytes at {EXPECTED[3]}" in str(exc.value)
    assert not repo.exists()


def test_cli_refuses_a_file_over_the_real_cap(store_tree, repo, capsys):
    write(store_tree / "index" / "runs.csv", b"a" * (rs.MAX_FILE_BYTES + 1))
    assert cli.main(["results-sync", "--no-push"]) == 1
    err = capsys.readouterr().err
    assert "refused: index/runs.csv is" in err and "per-file cap" in err
    assert not repo.exists()


def test_an_unreadable_file_fails_with_a_record(store_tree, repo, pm_root):
    p = store_tree / "runs" / RUN_P / "summary.json"
    p.chmod(0)
    assert not os.access(p, os.R_OK), "the test needs a user that cannot read a mode-0 file"
    with pytest.raises(rs.SyncError, match=f"runs/{RUN_P}/summary.json cannot be read"):
        rs.sync(push=False)
    (rec,) = records(pm_root)
    assert rec["outcome"] == "failed" and f"runs/{RUN_P}/summary.json" in rec["error"]
    assert not repo.exists()


def test_an_unreadable_directory_fails_with_a_record(store_tree, repo, pm_root):
    d = store_tree / "runs" / RUN_P
    d.chmod(0)
    try:
        assert not os.access(d, os.R_OK), "the test needs a user that cannot read a mode-0 dir"
        with pytest.raises(rs.SyncError, match="PermissionError") as exc:
            rs.sync(push=False)
        assert type(exc.value) is rs.SyncError
    finally:
        d.chmod(0o775)
    (rec,) = records(pm_root)
    assert rec["outcome"] == "failed" and "PermissionError" in rec["error"]
    assert not repo.exists()


def test_an_empty_store_is_refused(pm_root, repo):
    with pytest.raises(rs.Refused, match="holds nothing to copy"):
        rs.sync(push=False)
    assert not repo.exists()


# ---------------------------------------------------------------------------
# Commits and trees
# ---------------------------------------------------------------------------

def test_no_change_no_commit_then_one_commit_for_a_changed_summary(store_tree, repo, pm_root):
    a = rs.sync(push=False)
    b = rs.sync(push=False)
    assert (b.outcome, b.commit, b.new_commit) == ("unchanged", a.commit, False)
    assert tip(repo) == a.commit
    write(store_tree / "runs" / RUN_P / "summary.json", json.dumps({"P": 0.6}))
    c = rs.sync(push=False)
    assert c.outcome == "committed" and c.parent == a.commit
    assert git(f"--git-dir={repo}", "rev-list", "--count", c.commit) == "2"
    changed = git(f"--git-dir={repo}", "diff-tree", "-r", "--name-only", a.commit, c.commit)
    assert changed.splitlines() == [f"{rs.TREE_PREFIX}/runs/{RUN_P}/summary.json"]
    assert [r["outcome"] for r in records(pm_root)] == ["committed", "unchanged", "committed"]


def test_same_store_same_tree_in_two_fresh_repos_and_as_git_add(store_tree, tmp_path):
    one = rs.sync(push=False, repo=tmp_path / "one.git")
    two = rs.sync(push=False, repo=tmp_path / "two.git")
    assert one.tree == two.tree
    assert git(f"--git-dir={tmp_path / 'two.git'}", "rev-parse", f"{rs.REF}^{{tree}}") == \
        git(f"--git-dir={tmp_path / 'one.git'}", "rev-parse", f"{rs.REF}^{{tree}}") == one.tree
    # An independent tree: the same files added to a plain repository by git.
    plain = tmp_path / "plain"
    git("init", "--quiet", plain)
    for rel in EXPECTED:
        write(plain / rs.TREE_PREFIX / rel, (store_tree / rel).read_bytes())
    git("add", "-A", cwd=plain)
    assert git("write-tree", cwd=plain) == one.tree
    # Python's tree does not depend on the order it reads the files in.
    copy = rs.collect()
    assert rs.build_tree(list(reversed(copy.items)))[0] == one.tree


def test_git_disagreeing_with_the_python_hash_stops_the_sync(store_tree, repo, monkeypatch):
    monkeypatch.setattr(rs, "object_sha",
                        lambda kind, body: hashlib.sha1(b"not git " + body).hexdigest())
    with pytest.raises(rs.GitError, match="where the sync computed"):
        rs.sync(push=False)
    assert tip(repo) is None


def test_a_branch_that_moves_during_the_sync_is_not_overwritten(store_tree, repo, monkeypatch):
    a = rs.sync(push=False).commit
    tree = git(f"--git-dir={repo}", "rev-parse", f"{a}^{{tree}}")
    other = git(f"--git-dir={repo}", "commit-tree", "-p", a, "-m", "someone else", tree)
    write(store_tree / "runs" / RUN_P / "summary.json", "{}")
    real = rs.ResultsRepo.write_objects

    def moving(self, items, trees):
        n = real(self, items, trees)
        git(f"--git-dir={repo}", "update-ref", rs.REF, other)
        return n

    monkeypatch.setattr(rs.ResultsRepo, "write_objects", moving)
    with pytest.raises(rs.GitError, match="the branch moved during the sync"):
        rs.sync(push=False)
    assert tip(repo) == other


def test_only_the_record_is_written_in_the_store(store_tree, pm_root, remote):
    before = snapshot(pm_root)
    rs.sync(push=True, remote=str(remote))
    after = snapshot(pm_root)
    added = sorted(set(after) - set(before))
    assert [k for k in before if before[k] != after.get(k)] == []
    sync_dir = str(pm_root / "status" / "results_sync")
    assert added[0] == sync_dir and len(added) == 2
    assert added[1].startswith(sync_dir + "/sync_") and added[1].endswith(".json")


def test_the_record_says_what_happened(store_tree, pm_root, remote):
    res = rs.sync(push=True, remote=str(remote))
    (rec,) = records(pm_root)
    for k in ("time", "commit", "tree", "files", "runs", "index_sha256", "pushed", "push"):
        assert k in rec
    assert (rec["commit"], rec["tree"], rec["files"], rec["pushed"]) == \
        (res.commit, res.tree, len(EXPECTED), True)
    assert rec["branch"] == rs.BRANCH and rec["error"] is None
    assert Path(res.record).parent == pm_root / "status" / "results_sync"
    assert not [p for p in Path(res.record).parent.iterdir() if p.name.startswith(".")]


# ---------------------------------------------------------------------------
# The push
# ---------------------------------------------------------------------------

def test_push_creates_then_fast_forwards_the_branch(store_tree, repo, remote):
    a = rs.sync(push=True, remote=str(remote))
    assert a.pushed and a.push.startswith("new branch") and tip(remote) == a.commit
    b = rs.sync(push=True, remote=str(remote))
    assert b.pushed and b.push.startswith("up to date") and tip(remote) == a.commit
    write(store_tree / "index" / "runs.csv", "run_id\n")
    c = rs.sync(push=True, remote=str(remote))
    assert c.pushed and c.push.startswith("fast-forward") and tip(remote) == c.commit


def test_push_through_the_environment_and_the_cli(store_tree, remote, monkeypatch, capsys):
    monkeypatch.setenv(rs.REMOTE_ENV, str(remote))
    assert cli.main(["results-sync"]) == 0
    out = capsys.readouterr().out
    assert "push: new branch" in out and "record:" in out
    assert tip(remote) == tip(paths.results_repo_dir())


def test_non_fast_forward_is_refused_without_force(store_tree, repo, remote, tmp_path,
                                                   pm_root, capsys, monkeypatch):
    a = rs.sync(push=True, remote=str(remote)).commit
    # Someone else moves the remote branch.
    tree = git(f"--git-dir={remote}", "rev-parse", f"{a}^{{tree}}")
    theirs = git(f"--git-dir={remote}", "commit-tree", "-p", a, "-m", "someone else", tree)
    git(f"--git-dir={remote}", "update-ref", rs.REF, theirs)
    write(store_tree / "runs" / RUN_P / "summary.json", json.dumps({"P": 0.9}))
    res = rs.sync(push=True, remote=str(remote))
    assert res.outcome == "committed" and not res.pushed and not res.ok
    assert res.push.startswith("rejected")
    assert tip(remote) == theirs and tip(repo) == res.commit
    assert records(pm_root)[-1]["pushed"] is False
    # The CLI reports it and exits 1; the remote still has their commit.
    monkeypatch.setenv(rs.REMOTE_ENV, str(remote))
    assert cli.main(["results-sync"]) == 1
    assert "Nothing was forced" in capsys.readouterr().err
    assert tip(remote) == theirs


def test_a_branch_someone_else_made_first_is_not_overwritten(store_tree, remote, tmp_path):
    other = tmp_path / "other.git"
    git("init", "--bare", "--quiet", other)
    blob = git(f"--git-dir={other}", "hash-object", "-w", "--stdin", input=b"theirs\n")
    tree = git(f"--git-dir={other}", "mktree", input=f"100644 blob {blob}\tf\n".encode())
    theirs = git(f"--git-dir={other}", "commit-tree", "-m", "first", tree)
    git(f"--git-dir={other}", "push", "--quiet", remote, f"{theirs}:{rs.REF}")
    res = rs.sync(push=True, remote=str(remote))
    assert not res.pushed and res.push.startswith("rejected")
    assert tip(remote) == theirs


def test_the_push_uses_only_the_fixed_refspec(store_tree, remote, monkeypatch):
    calls = []
    inner = rs._git

    def spy(git_dir, args, **kw):
        calls.append([str(a) for a in args])
        return inner(git_dir, args, **kw)

    monkeypatch.setattr(rs, "_git", spy)
    rs.sync(push=True, remote=str(remote))
    pushes = [c for c in calls if c[0] == "push"]
    assert pushes == [["push", "--porcelain", str(remote), rs.REFSPEC]]
    assert rs.REFSPEC == "refs/heads/paper-memory-results:refs/heads/paper-memory-results"
    assert git(f"--git-dir={remote}", "for-each-ref", "--format=%(refname)") == rs.REF


def test_no_function_takes_a_ref_name():
    for fn in (rs.sync, rs._push, rs.remote_url, rs._checked_refspec, rs.ResultsRepo.update_ref):
        names = set(inspect.signature(fn).parameters)
        assert not names & {"ref", "branch", "refspec", "refname", "dst", "target"}, fn


@pytest.mark.parametrize("branch, refspec, ref, why", [
    ("main", None, None, "main and master are never pushed"),
    ("master", None, None, "main and master are never pushed"),
    ("other", None, None, "the only refspec"),
    ("main", "refs/heads/main:refs/heads/main", "refs/heads/main",
     "main and master are never pushed"),
    ("paper-memory-results", "+refs/heads/paper-memory-results:refs/heads/paper-memory-results",
     None, "the only refspec"),
    ("paper-memory-results", None, "refs/heads/master", "main and master are never pushed"),
])
def test_any_other_ref_is_refused_before_any_write(store_tree, repo, remote, monkeypatch,
                                                   branch, refspec, ref, why):
    monkeypatch.setattr(rs, "BRANCH", branch)
    if refspec:
        monkeypatch.setattr(rs, "REFSPEC", refspec)
    if ref:
        monkeypatch.setattr(rs, "REF", ref)
    with pytest.raises(rs.PushRefused, match=why):
        rs.sync(push=True, remote=str(remote))
    with pytest.raises(rs.PushRefused, match=why):
        rs._push(rs.ResultsRepo(repo), str(remote))
    assert not repo.exists()
    assert git(f"--git-dir={remote}", "for-each-ref") == ""


def test_a_scratch_store_never_pushes_to_the_origin(store_tree, repo, monkeypatch):
    for url in (None, "https://github.com/JGKing88/complementary-learning-systems",
                "ssh://git@github.com/JGKing88/Complementary-Learning-Systems.git"):
        if url:
            monkeypatch.setenv(rs.REMOTE_ENV, url)
        with pytest.raises(rs.PushRefused, match="is not the real store"):
            rs.sync(push=True)
        assert not repo.exists()


def test_a_local_remote_must_be_a_bare_repository(store_tree, repo, tmp_path):
    checkout = tmp_path / "checkout"
    git("init", "--quiet", checkout)
    for url in (checkout, checkout / ".git", tmp_path / "absent.git"):
        with pytest.raises(rs.PushRefused, match="not a bare git repository"):
            rs.sync(push=True, remote=str(url))
    assert not repo.exists()


def test_no_push_contacts_no_remote(store_tree, monkeypatch):
    monkeypatch.setenv(rs.REMOTE_ENV, "/nowhere/at/all.git")
    calls = []
    inner = rs._git
    monkeypatch.setattr(rs, "_git", lambda d, a, **kw: (calls.append(list(a)),
                                                         inner(d, a, **kw))[1])
    res = rs.sync(push=False)
    assert res.ok and not res.pushed and res.push == "not pushed (--no-push)"
    assert not [c for c in calls if c[0] in ("push", "fetch", "ls-remote")]
    assert not [c for c in calls if any("nowhere" in str(x) for x in c)]


# ---------------------------------------------------------------------------
# Kills, the caller's checkout, the repository's identity
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kill_at", ["_push", "update_ref"])
def test_a_sync_killed_before_its_push_is_finished_by_the_next(store_tree, repo, remote,
                                                               pm_root, kill_at):
    target = "rs._push" if kill_at == "_push" else "rs.ResultsRepo.update_ref"
    script = ("import os, signal, sys\n"
              "from analysis.paper_memory import results_sync as rs\n"
              f"{target} = lambda *a, **k: os.kill(os.getpid(), signal.SIGKILL)\n"
              "rs.sync(push=True, remote=sys.argv[1])\n")
    r = subprocess.run([sys.executable, "-c", script, str(remote)], cwd=REPO_ROOT,
                       capture_output=True, timeout=600)
    assert r.returncode == -signal.SIGKILL, r.stderr.decode()[-2000:]
    killed_tip = tip(repo)
    assert (killed_tip is not None) == (kill_at == "_push")
    assert tip(remote) is None
    sync_dir = pm_root / "status" / "results_sync"
    assert not sync_dir.exists() or list(sync_dir.iterdir()) == []
    res = rs.sync(push=True, remote=str(remote))
    assert res.pushed and tip(remote) == res.commit == tip(repo)
    assert res.new_commit == (kill_at == "update_ref")
    if killed_tip:
        assert res.commit == killed_tip
    assert git(f"--git-dir={repo}", "rev-list", "--count", rs.REF) == "1"
    (rec,) = records(pm_root)
    assert rec["pushed"] is True and rec["commit"] == res.commit


def test_the_calling_checkout_is_untouched(store_tree, remote, tmp_path, monkeypatch):
    caller = tmp_path / "caller"
    git("init", "--quiet", caller)
    write(caller / "a.txt", "one\n")
    git("add", "a.txt", cwd=caller)
    git("commit", "--quiet", "-m", "first", cwd=caller)
    write(caller / "a.txt", "stashed\n")
    git("stash", "push", "--quiet", "-m", "b20-test-stash", cwd=caller)
    write(caller / "b.txt", "staged\n")
    git("add", "b.txt", cwd=caller)
    write(caller / "a.txt", "unstaged\n")
    write(caller / "c.txt", "untracked\n")

    def state():
        g = ["-C", caller, "--no-optional-locks"]
        return (git(*g, "status", "--porcelain=v2", "--branch"),
                git(*g, "stash", "list"), git(*g, "rev-parse", "HEAD"))

    st0 = state()
    snap0 = snapshot(caller)
    # The caller's environment points git at its checkout; the sync must not
    # follow it. GIT_OBJECT_DIRECTORY would send hash-object's writes there.
    monkeypatch.chdir(caller)
    for k, v in {"GIT_DIR": caller / ".git", "GIT_WORK_TREE": caller,
                 "GIT_INDEX_FILE": caller / ".git" / "index",
                 "GIT_OBJECT_DIRECTORY": caller / ".git" / "objects",
                 "GIT_COMMON_DIR": caller / ".git"}.items():
        monkeypatch.setenv(k, str(v))
    res = rs.sync(push=True, remote=str(remote))
    write(store_tree / "index" / "runs.csv", "changed\n")
    res2 = rs.sync(push=True, remote=str(remote))
    assert res.pushed and res2.pushed and res2.new_commit
    assert snapshot(caller) == snap0
    assert state() == st0
    assert "b20-test-stash" in st0[1]


def test_a_repository_inside_a_checkout_is_refused(store_tree, tmp_path):
    checkout = tmp_path / "checkout"
    git("init", "--quiet", checkout)
    with pytest.raises(rs.SyncError, match="inside the git checkout"):
        rs.sync(push=False, repo=checkout / "sub" / "results.git")
    assert not (checkout / "sub").exists()


def test_a_repository_of_another_store_or_not_ours_is_refused(store_tree, repo, tmp_path):
    rs.sync(push=False)
    git(f"--git-dir={repo}", "config", rs.STORE_KEY, str(tmp_path / "another"))
    with pytest.raises(rs.SyncError, match="pm results-sync did not make it for this store"):
        rs.sync(push=False)
    plain = tmp_path / "plain.git"
    git("init", "--bare", "--quiet", plain)
    with pytest.raises(rs.SyncError, match="did not make it"):
        rs.sync(push=False, repo=plain)
    junk = tmp_path / "junk"
    write(junk / "file.txt", "x")
    with pytest.raises(rs.SyncError, match="not a bare git repository"):
        rs.sync(push=False, repo=junk)
    assert tip(plain) is None


# ---------------------------------------------------------------------------
# Dry run
# ---------------------------------------------------------------------------

_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
_WRITE_EVENTS = {"os.mkdir", "os.rename", "os.remove", "os.rmdir", "os.symlink", "os.link",
                 "os.chmod", "os.chown", "os.utime", "os.truncate", "shutil.rmtree",
                 "shutil.copyfile", "shutil.move"}
_WATCH: dict = {"on": None}


def _audit(event, args):
    on = _WATCH["on"]
    if on is None:
        return
    if event == "open":
        path, mode, flags = (tuple(args) + (None, None, None))[:3]
        if (isinstance(mode, str) and any(c in mode for c in "wax+")) or \
                (isinstance(flags, int) and flags & _WRITE_FLAGS):
            on["writes"].append((event, path))
    elif event in _WRITE_EVENTS:
        on["writes"].append((event, args[0] if args else None))
    elif event == "subprocess.Popen":
        on["runs"].append([str(a) for a in args[1]])
    # The import system's bytecode cache is not the sync's write.
    on["writes"][:] = [w for w in on["writes"] if "__pycache__" not in str(w[1])]


_HOOKED = {"done": False}


def _watching():
    """Start recording this process's writes and child processes (a Python
    audit hook, which Python cannot remove, so _WATCH gates it)."""
    if not _HOOKED["done"]:
        sys.addaudithook(_audit)
        _HOOKED["done"] = True
    _WATCH["on"] = {"writes": [], "runs": []}
    return _WATCH["on"]


@pytest.mark.parametrize("with_repo", [False, True])
def test_dry_run_writes_nothing_anywhere(store_tree, repo, remote, tmp_path, capsys,
                                         monkeypatch, with_repo):
    if with_repo:
        rs.sync(push=True, remote=str(remote))
        write(store_tree / "runs" / RUN_P / "summary.json", "{}")
    tmpdir = tmp_path / "tmpdir"
    tmpdir.mkdir()
    monkeypatch.setenv("TMPDIR", str(tmpdir))
    before = snapshot(tmp_path)
    watch = _watching()
    try:
        res = rs.sync(push=True, remote=str(remote), dry_run=True)
    finally:
        _WATCH["on"] = None
    assert snapshot(tmp_path) == before
    assert watch["writes"] == []
    assert watch["runs"], "a dry run reads the repositories with git"
    for run in watch["runs"]:
        assert run[0] == "git" and run[1].startswith("--git-dir="), run
        assert run[2] == "rev-parse" or run[2:4] == ["config", "--get"], run
    out = capsys.readouterr().out
    assert f"tree    {res.tree}" in out and "nothing was written" in out
    for rel in EXPECTED:
        assert f"{rs.TREE_PREFIX}/{rel}" in out
    assert res.outcome == "dry run" and res.record is None
    # The tree a dry run prints is the tree the sync then commits.
    real = rs.sync(push=False)
    assert real.tree == res.tree and real.new_commit


def test_cli_dry_run(store_tree, repo, capsys):
    assert cli.main(["results-sync", "--dry-run", "--no-push"]) == 0
    out = capsys.readouterr().out
    assert "absent; a sync would create it" in out and "a sync would commit this tree" in out
    assert not repo.exists()


def test_the_group_is_registered():
    assert cli.GROUPS["results-sync"] == ("results_sync", "B20")
