"""B20: pm results-sync, the nightly copy of the store's small files to the
paper-memory-results branch (runbook §6).

Every test runs on conftest's scratch store with a bare repository in
tmp_path as the remote. ``_no_real_remote`` fails a test at any git call that
names GitHub or the origin, before git runs, points HOME at tmp_path (no
stored credentials) and makes ssh fail, so even a broken guard in the module
cannot reach the real remote. The chain's tests run a fake sbatch and squeue
(``slurm``): ``launcher.slurm_run`` runs only programs in the fake's
directory, which is also first on PATH, and fails the test for any other.
"""
from __future__ import annotations

import dataclasses
import errno
import getpass
import hashlib
import inspect
import json
import os
import re
import shlex
import shutil
import signal
import stat
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

import cls_paths
from analysis.paper_memory import cli, launcher, paths
from analysis.paper_memory import results_sync as rs

REPO_ROOT = Path(__file__).resolve().parents[3]
RETIRED = "contract/retired/94f9d2fa_20261204T043100Z"
RUN_T = "T1-agenthash-noxi-s42"
RUN_P = "T2-iw-ewc-pre-noxi-s42@final--10x200--p3"
ORIGIN = "jgking88/complementary-learning-systems"
DECODE = "diagnostics/goal_decode/T4-ictx-gru512-noxi-s42@final/test"
PROBE = "probes/ictx_ppo_grid_v1/lr/gru512_noxi_lr0.0001"
PROBE_OLD = "probes/ictx_ppo_grid_v1/lr.retired_l40s_job1/gru512_xi_lr1e-05"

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
    f"{DECODE}/summary.json",
    f"{DECODE}/summary.md",
    f"{PROBE}/run.json",
    f"{PROBE}/lifetime_ppo.jsonl",
    f"{PROBE}/arena_hashes.jsonl",
    f"{PROBE_OLD}/run.json",
    f"{PROBE_OLD}/lifetime_ppo.jsonl",
])


# ---------------------------------------------------------------------------
# Helpers and fixtures
# ---------------------------------------------------------------------------

def _env() -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@invalid", GIT_COMMITTER_NAME="t",
               GIT_COMMITTER_EMAIL="t@invalid", GIT_TERMINAL_PROMPT="0",
               GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL="/dev/null")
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
        if any("github" in x.lower() or ORIGIN in x.lower() for x in a):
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
    # B21's goal decoder: its summaries are copied, its trials table is not.
    write(r / DECODE / "summary.json", json.dumps({"result": {"decode": {"goal": 0.9}}}))
    write(r / DECODE / "summary.md", "| target | deg |\n")
    write(r / DECODE / "trials.npz", b"PK\x03\x04\x00trials")
    write(r / DECODE / "summary.json.tmp4242", "half writ")
    write(r / "diagnostics" / "goal_decode" / "notes.txt", "not a decode directory\n")
    write(r / "diagnostics" / "another_tool" / "x.json", "{}")
    # B16's lr probe runs: what each ran and its records, not its log,
    # world or checkpoints.
    for d, names in ((PROBE, ("run.json", "lifetime_ppo.jsonl", "arena_hashes.jsonl")),
                     (PROBE_OLD, ("run.json", "lifetime_ppo.jsonl"))):
        for n in names:
            write(r / d / n, json.dumps({"file": n, "dir": d}) + "\n")
        write(r / d / "log", "a probe's stdout\n")
        write(r / d / "world.json", json.dumps({"split": "private"}))
        write(r / d / "navigate_final.pt", b"PK\x03\x04weights")
        write(r / d / "resume" / "latest.pt", b"PK\x03\x04resume")
    write(r / "probes" / "ictx_ppo_grid_v1" / "README.md", "not an axis\n")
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
            "the temporary file of an unfinished atomic write",
        "diagnostics/goal_decode/notes.txt": "not a directory",
        "probes/ictx_ppo_grid_v1/README.md": "not a directory"}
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


# The order the walk reads the copy set of ``store_tree`` in: runs/, index/,
# grids/, contract/, testsets/, each directory's entries sorted by name.
WALK = [f"runs/{RUN_T}/manifest.json", f"runs/{RUN_P}/manifest.json",
        f"runs/{RUN_P}/summary.json", "index/runs.csv",
        "grids/inweights_methods_grid_v2.json", "grids/x/rule.yaml", "grids/x-y.json",
        "grids/x.json", "contract/contract_v1.json", "contract/contract_v1.sha256",
        f"{RETIRED}/contract_v1.json", f"{RETIRED}/contract_v1.sha256",
        "contract/testsets_v1.json", "testsets/s42/sha256.json", "testsets/s43/sha256.json",
        f"{DECODE}/summary.json", f"{DECODE}/summary.md", f"{PROBE}/run.json",
        f"{PROBE}/lifetime_ppo.jsonl", f"{PROBE}/arena_hashes.jsonl", f"{PROBE_OLD}/run.json",
        f"{PROBE_OLD}/lifetime_ppo.jsonl"]


def test_the_walk_order_is_the_copy_set():
    assert sorted(WALK) == EXPECTED and len(set(WALK)) == len(WALK)


def test_total_cap_is_refused_naming_the_file_that_passes_it(store_tree, repo):
    sizes = {rel: (store_tree / rel).stat().st_size for rel in WALK}
    cap = sum(sizes[r] for r in WALK[:3])
    with pytest.raises(rs.Refused) as exc:
        rs.sync(push=False, max_total=cap)
    assert f"passes the total cap of {cap} bytes at {WALK[3]}" in str(exc.value)
    assert not repo.exists()


def test_the_caps_admit_exactly_the_cap(store_tree, repo):
    """A file of exactly max_file bytes and a copy set of exactly max_total
    bytes pass; one byte more is refused."""
    write(store_tree / "runs" / RUN_P / "summary.json", "x" * 1000)
    assert rs.sync(push=False, max_file=1000).ok
    write(store_tree / "runs" / RUN_P / "summary.json", "x" * 1001)
    with pytest.raises(rs.Refused, match="is 1001 bytes, over the per-file cap of 1000 "):
        rs.sync(push=False, max_file=1000)
    total = sum((store_tree / rel).stat().st_size for rel in WALK)
    assert rs.sync(push=False, max_total=total).ok
    with pytest.raises(rs.Refused, match=f"total cap of {total - 1} bytes at {WALK[-1]} "):
        rs.sync(push=False, max_total=total - 1)


def test_the_total_cap_stops_the_walk_before_it_reads_further(store_tree, repo):
    """The cap is checked as each file is read: a file after the one that
    passes it is never opened, so its being unreadable does not matter."""
    later = store_tree / WALK[-1]
    later.chmod(0)
    cap = sum((store_tree / rel).stat().st_size for rel in WALK[:3])
    with pytest.raises(rs.Refused, match=f"total cap of {cap} bytes at {WALK[3]}"):
        rs.sync(push=False, max_total=cap)
    with pytest.raises(rs.SyncError, match="cannot be read"):
        rs.sync(push=False)
    later.chmod(0o644)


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
    pushes = []
    inner = rs._git
    monkeypatch.setattr(rs, "_git", lambda d, a, **kw: (
        pushes.append(list(a)) if list(a)[:1] == ["push"] else None, inner(d, a, **kw))[1])
    res = rs.sync(push=True, remote=str(remote))
    assert len(pushes) == 1, "a rejected push is never tried again"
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
    # The commits would go to another ref than the one pushed.
    ("paper-memory-results", None, "refs/heads/other", "the only refspec"),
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
    with pytest.raises(rs.PushRefused, match="is not the real store"):
        rs.sync(push=True)
    for url in ("https://github.com/JGKing88/complementary-learning-systems",
                "ssh://git@github.com/JGKing88/Complementary-Learning-Systems.git",
                rs.REMOTE.lower(), rs.REMOTE + "/", " " + rs.REMOTE):
        monkeypatch.setenv(rs.REMOTE_ENV, url)
        with pytest.raises(rs.PushRefused, match="pushes only to the origin"):
            rs.sync(push=True)
    assert not repo.exists()


@pytest.mark.parametrize("url", [
    "file://{remote}", "./remote.git", "remote.git", "../{name}/remote.git", "alias:",
    "gh:complementary-learning-systems.git", "https://example.invalid/remote.git",
    "ssh://localhost{remote}", "localhost:{remote}", "-remote.git", "~/remote.git"])
def test_a_remote_that_is_not_an_absolute_path_is_refused(store_tree, repo, remote, tmp_path,
                                                          monkeypatch, url):
    """Every one of these names, or could be made to name, the bare
    repository ``remote``; none passes, whatever the cwd or config."""
    monkeypatch.chdir(tmp_path)
    url = url.format(remote=remote, name=tmp_path.name)
    with pytest.raises(rs.PushRefused, match="pushes only to the origin"):
        rs.sync(push=True, remote=url)
    monkeypatch.setenv(rs.REMOTE_ENV, url)
    with pytest.raises(rs.PushRefused, match="pushes only to the origin"):
        rs.sync(push=True)
    assert not repo.exists() and tip(remote) is None


def test_a_local_remote_is_pushed_by_its_resolved_path(store_tree, remote, tmp_path):
    link = tmp_path / "links" / "remote.git"
    link.parent.mkdir()
    os.symlink(remote, link)
    dotted = f"{tmp_path}/links/../remote.git"
    assert rs.remote_url(str(link)) == rs.remote_url(dotted) == os.path.realpath(remote)
    res = rs.sync(push=True, remote=str(link))
    assert res.pushed and res.remote == os.path.realpath(remote) and tip(remote) == res.commit


def test_the_real_store_pushes_to_the_origin_or_a_local_bare_path_only(store_tree, repo,
                                                                       remote, monkeypatch):
    """With this store taken for the real one: a local bare path passes; the
    origin is refused under pytest; any other spelling of it is refused."""
    monkeypatch.setattr(rs, "_real_store", lambda: paths.root())
    with pytest.raises(rs.PushRefused, match="under pytest"):
        rs.sync(push=True)
    monkeypatch.setenv(rs.REMOTE_ENV, rs.REMOTE.replace("JGKing88", "jgking88"))
    with pytest.raises(rs.PushRefused, match="pushes only to the origin"):
        rs.sync(push=True)
    assert not repo.exists()
    res = rs.sync(push=True, remote=str(remote))
    assert res.pushed and tip(remote) == res.commit


def test_the_origin_is_refused_in_a_child_of_a_test(store_tree):
    """PYTEST_CURRENT_TEST reaches a child process, and so does the refusal,
    with nothing monkeypatched there. The child takes the scratch store for
    the real one; without the variable it would get the origin's URL (and
    contact nothing: remote_url only names the remote)."""
    script = ("import os, sys\n"
              "from pathlib import Path\n"
              "import cls_paths\n"
              "cls_paths.DEFAULT_RUNS_ROOT = Path(os.environ['PM_ROOT']).parent\n"
              "from analysis.paper_memory import paths, results_sync as rs\n"
              "assert os.path.realpath(rs._real_store()) == os.path.realpath(paths.root())\n"
              "try:\n"
              "    print('ALLOWED', rs.remote_url())\n"
              "except rs.PushRefused as exc:\n"
              "    print('REFUSED', exc)\n")
    r = subprocess.run([sys.executable, "-c", script], cwd=REPO_ROOT, capture_output=True,
                       text=True, timeout=300)
    assert os.environ.get("PYTEST_CURRENT_TEST")
    assert r.stdout.startswith("REFUSED") and "under pytest" in r.stdout, r.stdout + r.stderr
    env = {k: v for k, v in os.environ.items() if k != "PYTEST_CURRENT_TEST"}
    r = subprocess.run([sys.executable, "-c", script], cwd=REPO_ROOT, capture_output=True,
                       text=True, timeout=300, env=env)
    assert r.stdout.strip() == f"ALLOWED {rs.REMOTE}", r.stdout + r.stderr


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
        assert run[:3] == ["git", "-c", "core.hooksPath=/dev/null"], run
        assert run[3].startswith("--git-dir="), run
        assert run[4] == "rev-parse" or run[4:6] == ["config", "--get"] or \
            run[4:] == ["config", "--local", "--no-includes", "--list", "-z"], run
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


def test_a_refused_dry_run_writes_no_record(store_tree, repo, pm_root, tmp_path):
    os.symlink(write(tmp_path / "x.json", "{}"), store_tree / "grids" / "evil.json")
    with pytest.raises(rs.Refused, match="grids/evil.json is a symlink"):
        rs.sync(push=False, dry_run=True)
    assert records(pm_root) == [] and not repo.exists()
    assert not (pm_root / "status" / "results_sync").exists()
    assert cli.main(["results-sync", "--dry-run"]) == 1
    assert records(pm_root) == []


def test_the_group_is_registered():
    assert cli.GROUPS["results-sync"] == ("results_sync", "B20")


# ---------------------------------------------------------------------------
# Round 2: guards on the walk
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("top", ["runs", "index", "grids", "contract", "testsets",
                                 "diagnostics", "diagnostics/goal_decode",
                                 "diagnostics/goal_decode/T4-ictx-gru512-noxi-s42@final", DECODE,
                                 "probes", "probes/ictx_ppo_grid_v1",
                                 "probes/ictx_ppo_grid_v1/lr", PROBE])
def test_a_top_level_directory_that_is_a_symlink_is_refused(store_tree, repo, pm_root, tmp_path,
                                                            top):
    """Also every directory on the way to the goal decoder's and the probes'
    listed files (round 3)."""
    os.rename(store_tree / top, tmp_path / "elsewhere")
    os.symlink(tmp_path / "elsewhere", store_tree / top)
    with pytest.raises(rs.Refused, match=f"^{re.escape(top)} is a symlink"):
        rs.sync(push=False)
    assert not repo.exists()
    assert records(pm_root)[-1]["outcome"] == "refused"


@pytest.mark.parametrize("rel", [f"runs/{RUN_T}/summary.json", f"runs/{RUN_P}/manifest.json",
                                 "index/runs.csv", "testsets/s42/sha256.json",
                                 f"{DECODE}/summary.md", f"{PROBE}/lifetime_ppo.jsonl"])
def test_a_listed_name_that_is_a_directory_is_refused_not_skipped(store_tree, repo, rel):
    """Refused, because a skip would drop that file from the copy without a
    word (round 2 item 3, R16)."""
    p = store_tree / rel
    if p.exists():
        p.unlink()
    write(p / "inner.json", "{}")
    with pytest.raises(rs.Refused, match=f"^{re.escape(rel)} is not a regular file"):
        rs.sync(push=False)
    assert not repo.exists()


# ---------------------------------------------------------------------------
# Round 2: making the repository, its lock, its object format
# ---------------------------------------------------------------------------

def test_a_sync_killed_while_it_makes_the_repository_leaves_none(store_tree, repo, remote,
                                                                 pm_root, capsys):
    script = ("import os, signal\n"
              "from analysis.paper_memory import results_sync as rs\n"
              "real = rs._git\n"
              "def git(d, a, **k):\n"
              "    if list(a)[:1] == ['symbolic-ref']:\n"
              "        os.kill(os.getpid(), signal.SIGKILL)\n"
              "    return real(d, a, **k)\n"
              "rs._git = git\n"
              "rs.sync(push=False)\n")
    r = subprocess.run([sys.executable, "-c", script], cwd=REPO_ROOT, capture_output=True,
                       timeout=600)
    assert r.returncode == -signal.SIGKILL, r.stderr.decode()[-2000:]
    assert not os.path.lexists(repo), "a half-made repository at the repository's path"
    (left,) = rs.leftovers(repo)
    assert Path(left).name.startswith(f".{repo.name}.") and left.endswith(".init")
    res = rs.sync(push=True, remote=str(remote))
    assert res.pushed and res.leftovers == [left] and tip(repo) == res.commit
    assert records(pm_root)[-1]["leftovers"] == [left]
    write(store_tree / "runs" / RUN_P / "summary.json", "{}")
    assert cli.main(["results-sync", "--no-push"]) == 0
    err = capsys.readouterr().err
    assert left in err and "remove them by hand" in err
    assert os.path.isdir(left), "reported, never removed"


def test_a_failed_create_removes_its_own_temporary_directory(store_tree, repo, pm_root,
                                                             monkeypatch):
    inner = rs._git

    def failing(d, a, **kw):
        if list(a)[:1] == ["symbolic-ref"]:
            raise rs.GitError("git symbolic-ref failed (the test's)")
        return inner(d, a, **kw)

    monkeypatch.setattr(rs, "_git", failing)
    with pytest.raises(rs.GitError, match="the test's"):
        rs.sync(push=False)
    assert not os.path.lexists(repo) and rs.leftovers(repo) == []
    assert records(pm_root)[-1]["outcome"] == "git failed"


def test_two_first_syncs_end_with_one_repository_and_no_leftover(store_tree, repo, monkeypatch):
    real_create = rs.ResultsRepo._create

    def racing(path, store_root):
        with pytest.MonkeyPatch.context() as m:
            m.setattr(os, "getpid", lambda: 999999)       # the other sync wins the rename
            real_create(path, store_root)
        real_create(path, store_root)                     # this one finds it in place

    monkeypatch.setattr(rs.ResultsRepo, "_create", staticmethod(racing))
    res = rs.sync(push=False)
    assert res.new_commit and tip(repo) == res.commit
    assert rs.leftovers(repo) == [] and res.leftovers == []


def test_a_leftover_with_this_host_and_pid_is_named_not_reused(store_tree, repo):
    mine = repo.with_name(rs._temp_name(repo))
    mine.mkdir()
    with pytest.raises(rs.SyncError, match=re.escape(f"{mine} exists")):
        rs.sync(push=False)
    assert mine.is_dir() and not repo.exists()


def test_a_stale_lock_is_named_and_left_in_place(store_tree, repo):
    rs.sync(push=False)
    lock = repo / "refs" / "heads" / f"{rs.BRANCH}.lock"
    lock.write_text("")
    write(store_tree / "runs" / RUN_P / "summary.json", json.dumps({"P": 0.1}))
    with pytest.raises(rs.GitError) as exc:
        rs.sync(push=False)
    msg = str(exc.value)
    assert f"lock file {lock} exists" in msg and "remove the file by hand" in msg
    assert "moved during the sync" not in msg
    assert lock.exists()


def test_a_sha256_repository_is_refused(store_tree, repo, pm_root):
    git("init", "--bare", "--quiet", "--object-format=sha256", repo)
    git(f"--git-dir={repo}", "config", rs.STORE_KEY, os.path.realpath(pm_root))
    with pytest.raises(rs.SyncError, match="uses sha256 object names"):
        rs.sync(push=False)
    assert tip(repo) is None


# ---------------------------------------------------------------------------
# Round 2: git config, hooks and the caller's environment
# ---------------------------------------------------------------------------

def _config_text(settings: dict) -> str:
    """A git config file holding ``settings`` ({"section.sub.name": value})."""
    out = []
    for key, value in settings.items():
        section, _, rest = key.partition(".")
        sub, _, name = rest.rpartition(".")
        out += [f'[{section} "{sub}"]' if sub else f"[{section}]", f"\t{name} = {value}"]
    return "\n".join(out) + "\n"


def _hostile(tmp_path: Path, remote: Path, decoy: Path, rewrite: str) -> tuple[dict, Path]:
    """Settings that would bend every git call of a sync, and the file their
    hooks write to: hooks that log and fail, a url rewrite of ``remote`` to
    ``decoy``, signing that fails, a template that plants hooks and a
    description, and the sha256 object format."""
    marker = tmp_path / "hostile_ran.txt"
    hooks, template = tmp_path / "hostile_hooks", tmp_path / "hostile_template"
    for d in (hooks, template / "hooks"):
        for h in ("reference-transaction", "pre-push", "pre-receive", "update", "post-update"):
            write(d / h, f"#!/bin/sh\necho {d} {h} >> {marker}\nexit 1\n").chmod(0o755)
    write(template / "description", "planted by a template\n")
    return {"core.hooksPath": str(hooks),
            f"url.{decoy}.{rewrite}": os.path.realpath(remote),
            "push.gpgSign": "true", "commit.gpgSign": "true", "gpg.program": "false",
            "init.templateDir": str(template), "init.defaultObjectFormat": "sha256"}, marker


@pytest.mark.parametrize("rewrite", ["pushInsteadOf", "insteadOf"])
@pytest.mark.parametrize("channel", ["home", "xdg", "env"])
def test_git_config_from_home_xdg_or_the_environment_is_ignored(store_tree, repo, remote,
                                                                tmp_path, monkeypatch,
                                                                channel, rewrite):
    decoy = tmp_path / "decoy.git"
    git("init", "--bare", "--quiet", decoy)
    settings, marker = _hostile(tmp_path, remote, decoy, rewrite)
    if channel == "home":
        write(tmp_path / "home" / ".gitconfig", _config_text(settings))
    elif channel == "xdg":
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
        write(tmp_path / "xdg" / "git" / "config", _config_text(settings))
    else:
        monkeypatch.setenv("GIT_CONFIG_COUNT", str(len(settings)))
        for i, (k, v) in enumerate(settings.items()):
            monkeypatch.setenv(f"GIT_CONFIG_KEY_{i}", k)
            monkeypatch.setenv(f"GIT_CONFIG_VALUE_{i}", v)
        monkeypatch.setenv("GIT_CONFIG_PARAMETERS",
                           " ".join(f"'{k}={v}'" for k, v in settings.items()))
    # The settings are live: git run plainly, in this environment, reads them.
    plain = subprocess.run(["git", "config", "--get", "init.defaultObjectFormat"],
                           capture_output=True, text=True, cwd=tmp_path)
    assert plain.stdout.strip() == "sha256", plain.stderr
    if rewrite == "insteadOf":
        got = subprocess.run(["git", "ls-remote", "--get-url", os.path.realpath(remote)],
                             capture_output=True, text=True, cwd=tmp_path)
        assert got.stdout.strip() == str(decoy), got.stderr
    first = rs.sync(push=True, remote=str(remote))
    write(store_tree / "runs" / RUN_P / "summary.json", json.dumps({"P": 0.2}))
    second = rs.sync(push=True, remote=str(remote))
    assert first.pushed and second.pushed and second.new_commit, (first.push, second.push)
    assert tip(remote) == second.commit and tip(decoy) is None
    assert not marker.exists(), marker.read_text() if marker.exists() else ""
    assert git(f"--git-dir={repo}", "rev-parse", "--show-object-format") == "sha1"
    assert not (repo / "description").exists()
    assert not (repo / "hooks").exists() or not list((repo / "hooks").iterdir())
    assert "gpgsig" not in git(f"--git-dir={repo}", "cat-file", "commit", second.commit)


def test_a_hook_in_the_results_repository_never_runs(store_tree, repo, remote, tmp_path):
    """A hook in the repository's hooks/ never runs. A core.hooksPath in its
    config is refused by the key check (round 3)."""
    rs.sync(push=True, remote=str(remote))
    marker = tmp_path / "hook_ran.txt"
    for h in ("reference-transaction", "pre-push"):
        write(repo / "hooks" / h, f"#!/bin/sh\necho {h} >> {marker}\nexit 1\n").chmod(0o755)
    write(store_tree / "runs" / RUN_P / "summary.json", json.dumps({"n": 1}))
    res = rs.sync(push=True, remote=str(remote))
    assert res.pushed and res.new_commit and tip(remote) == res.commit
    assert not marker.exists(), marker.read_text()


def test_git_env_drops_the_callers_git_and_config_and_never_prompts(monkeypatch):
    for k, v in {"GIT_DIR": "/x", "GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "core.hooksPath",
                 "GIT_CONFIG_VALUE_0": "/x", "GIT_CONFIG_PARAMETERS": "'a.b=c'",
                 "GIT_CONFIG": "/x", "GIT_CONFIG_SYSTEM": "/x", "GIT_CONFIG_GLOBAL": "/x",
                 "GIT_CONFIG_NOSYSTEM": "0", "GIT_TERMINAL_PROMPT": "1",
                 "GIT_TEMPLATE_DIR": "/x", "GIT_ASKPASS": "/bin/askpass",
                 "GIT_SSH_VARIANT": "ssh"}.items():
        monkeypatch.setenv(k, v)
    env = rs._git_env()
    assert env["GIT_TERMINAL_PROMPT"] == "0"
    assert env["GIT_CONFIG_NOSYSTEM"] == "1" and env["GIT_CONFIG_GLOBAL"] == "/dev/null"
    assert {k for k in env if k.startswith("GIT_")} == {
        "GIT_CONFIG_NOSYSTEM", "GIT_CONFIG_GLOBAL", "GIT_TERMINAL_PROMPT", "GIT_AUTHOR_NAME",
        "GIT_AUTHOR_EMAIL", "GIT_COMMITTER_NAME", "GIT_COMMITTER_EMAIL", "GIT_SSH_COMMAND",
        "GIT_ASKPASS", "GIT_SSH_VARIANT"}
    assert env["GIT_SSH_COMMAND"] == "false"              # the caller's (_no_real_remote's)
    monkeypatch.delenv("GIT_SSH_COMMAND")
    assert rs._git_env()["GIT_SSH_COMMAND"] == "ssh -o BatchMode=yes"


def test_git_never_runs_in_the_callers_directory(store_tree, remote, tmp_path, monkeypatch):
    """Run from a directory that no longer exists (a pruned snapshot, say):
    git, given that cwd, could not even start."""
    gone = tmp_path / "gone"
    gone.mkdir()
    monkeypatch.chdir(gone)
    gone.rmdir()
    try:
        plain = subprocess.run(["git", f"--git-dir={remote}", "rev-parse"],
                               capture_output=True, env=_env())
        res = rs.sync(push=True, remote=str(remote))
    finally:
        os.chdir(tmp_path)              # before pytest reports anything
    assert plain.returncode != 0, "git starts in a deleted directory; the test shows nothing"
    assert res.pushed and tip(remote) == res.commit


def test_a_record_is_whole_or_absent(store_tree, pm_root, monkeypatch):
    """The record goes in by atomic rename: when the rename fails, no record
    and no half-written one is left, and the sync says so."""
    def no_rename(*a, **k):
        raise OSError(28, "No space left on device (the test's)")

    monkeypatch.setattr(os, "replace", no_rename)
    with pytest.raises(rs.SyncError, match="its record could not be written"):
        rs.sync(push=False)
    d = pm_root / "status" / "results_sync"
    assert not d.exists() or sorted(p.name for p in d.iterdir()) == []


# ---------------------------------------------------------------------------
# Round 2: the nightly chain, with a fake sbatch and squeue
# ---------------------------------------------------------------------------

_FAKE_SLURM = '''#!{python}
import json, os, sys, time
name = os.path.basename(sys.argv[0])
rec = {{"cmd": name, "args": sys.argv[1:], "t": time.time()}}
fail = os.path.exists({fail!r} + "." + name) or name not in ("sbatch", "squeue")
if name == "sbatch" and not fail:
    rec["script"] = sys.stdin.read()
    rec["env"] = dict(os.environ)
    print("4242")
elif name == "squeue" and not fail:
    sys.stdout.write(open({queue!r}).read())
else:
    sys.stderr.write("fake " + name + ": refused\\n")
with open({log!r}, "a") as f:
    f.write(json.dumps(rec) + "\\n")
sys.exit(1 if fail else 0)
'''


class FakeSlurm:
    """sbatch and squeue that log their calls; sbatch answers job 4242,
    squeue prints ``queue``. Touching ``<fail>.<name>`` makes that one fail.
    scontrol, scancel and the rest are there too and always fail."""

    def __init__(self, tmp_path: Path):
        self.bin = tmp_path / "fake_slurm_bin"
        self.bin.mkdir()
        self.log = tmp_path / "fake_slurm.jsonl"
        self.queue = tmp_path / "fake_squeue.txt"
        self.queue.write_text("")
        self.fail = tmp_path / "fake_slurm_fail"
        text = _FAKE_SLURM.format(python=sys.executable, log=str(self.log),
                                  queue=str(self.queue), fail=str(self.fail))
        for name in ("sbatch", "squeue", "scontrol", "scancel", "sacct", "sinfo", "srun",
                     "salloc"):
            write(self.bin / name, text).chmod(0o755)
        self.path = f"{self.bin}{os.pathsep}{os.environ.get('PATH', '')}"

    def run(self, cmd, input=None, timeout=120):
        exe = shutil.which(cmd[0], path=self.path)
        if exe is None or Path(exe).parent != self.bin:
            pytest.fail(f"{cmd[0]} would run the real Slurm ({exe})")
        return subprocess.run([exe, *[str(c) for c in cmd[1:]]], input=input,
                              capture_output=True, text=True, timeout=timeout)

    def calls(self, name: str | None = None) -> list[dict]:
        if not self.log.exists():
            return []
        recs = [json.loads(line) for line in self.log.read_text().splitlines()]
        return [r for r in recs if name is None or r["cmd"] == name]


@pytest.fixture
def slurm(tmp_path, monkeypatch) -> FakeSlurm:
    """The fake sbatch and squeue; a duplicate link's wait before its
    second read of the queue is logged in ``pauses``, not slept."""
    fake = FakeSlurm(tmp_path)
    monkeypatch.setenv("PATH", fake.path)
    monkeypatch.setattr(launcher, "slurm_run", fake.run)
    fake.pauses = []
    monkeypatch.setattr(rs, "_pause", fake.pauses.append)
    return fake


@pytest.fixture
def snap(tmp_path, monkeypatch) -> Path:
    """A code snapshot (it records its commit), which the chain's job runs
    from: launcher.REPO_ROOT is this directory there."""
    d = tmp_path / "code" / "pm-results-sync-test"
    write(d / "GIT_COMMIT", json.dumps({"sha": "ab" * 20, "branch": "pm-B20-r2",
                                        "dirty": False}))
    monkeypatch.setattr(launcher, "REPO_ROOT", d)
    monkeypatch.setattr(launcher, "snapshot",
                        lambda *a, **k: pytest.fail("a test made a real code snapshot"))
    return d


def _as_link(monkeypatch, remote: Path, job: str = "777", name: str = rs.CHAIN_NAME) -> None:
    """This process is the chain's job ``job``, pushing to ``remote``."""
    monkeypatch.setenv("SLURM_JOB_ID", job)
    monkeypatch.setenv("SLURM_JOB_NAME", name)
    monkeypatch.setenv(rs.REMOTE_ENV, str(remote))


def _check_link_command(line: str) -> list[str]:
    """``line`` is a link's exec line: ``exec env -u NAME ... scripts/pm
    results-sync --chain``, NAME over CHAIN_UNSET and every GIT_*, SSH_*,
    PM_* and SBATCH_* variable of this process. Returns the names."""
    argv = shlex.split(line)
    assert argv[:2] == ["exec", "env"] and argv[-3:] == ["scripts/pm", "results-sync", "--chain"]
    flags, names = argv[2:-3:2], argv[3:-3:2]
    assert set(flags) == {"-u"} and len(flags) == len(names)
    assert set(rs.CHAIN_UNSET) <= set(names)
    assert {k for k in os.environ if k.startswith(("GIT_", "SSH_", "PM_", "SBATCH_"))} <= \
        set(names)
    return names


@pytest.mark.parametrize("now, want", [
    ("2026-12-05T05:59:59+00:00", "2026-12-05T06:00:00+00:00"),
    ("2026-12-05T06:00:00+00:00", "2026-12-06T06:00:00+00:00"),
    ("2026-12-05T06:00:01+00:00", "2026-12-06T06:00:00+00:00"),
    ("2026-12-05T23:30:00-05:00", "2026-12-06T06:00:00+00:00"),
    ("2027-03-14T12:00:00+00:00", "2027-03-15T06:00:00+00:00"),
    ("2027-07-01T07:00:00+00:00", "2027-07-02T06:00:00+00:00"),
])
def test_a_link_begins_at_the_next_0600_utc_in_local_time(now, want):
    got = rs.next_begin(datetime.fromisoformat(now))
    assert got.tzinfo is None
    assert got.astimezone(timezone.utc) == datetime.fromisoformat(want)


def test_start_dry_run_prints_the_sbatch_line_and_submits_nothing(slurm, snap, capsys):
    assert cli.main(["results-sync", "--start", "--dry-run", "--snapshot", str(snap)]) == 0
    out = capsys.readouterr().out
    (line,) = [ln for ln in out.splitlines() if ln.startswith("sbatch ")]
    args = line.split()[1:]
    assert args == rs.chain_args(rs.next_begin())
    for a in ("--job-name=pm-results-sync", "--partition=mit_normal", "--time=00:10:00",
              "--cpus-per-task=1", "--no-requeue"):
        assert a in args
    assert "pi_fiete" not in out and "ou_bcs_normal" not in out
    assert f"# cd {snap}" in out
    (line,) = [ln.split("# ", 1)[1] for ln in out.splitlines() if "# exec " in ln]
    _check_link_command(line)
    assert "PM_ROOT=" not in out and "CLS_RUNS=" not in out
    assert slurm.calls("sbatch") == []
    # With no snapshot named, a dry run makes none.
    assert cli.main(["results-sync", "--start", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "would make a code snapshot" in out and "sbatch --job-name=pm-results-sync" in out
    assert slurm.calls("sbatch") == []


def test_start_submits_the_first_link_from_the_snapshot(slurm, snap, capsys):
    assert cli.main(["results-sync", "--start", "--snapshot", str(snap)]) == 0
    (sb,) = slurm.calls("sbatch")
    assert sb["args"] == ["--parsable", *rs.chain_args(rs.next_begin())]
    script = sb["script"]
    assert f"\ncd {snap}\n" in script
    _check_link_command(script.rstrip().splitlines()[-1])
    assert "\nexport WANDB_MODE=disabled PYTHONUNBUFFERED=1\n" in script
    # launcher.job_script's lines, but no cuda module: the link runs on a CPU node.
    batch = {"batch": "b", "code": launcher.tree_code(snap), "env": {}}
    full = launcher.job_script(batch, rs.chain_command(), "nightly pm-results-sync").splitlines()
    assert any(ln.startswith("module load cuda/") for ln in full)
    want = [ln for ln in full if not ln.startswith(("module load cuda/", "# pm launcher:"))]
    assert [ln for ln in script.splitlines() if not ln.startswith("# pm launcher:")] == want
    assert "\nmodule load miniforge/" in script and "cuda" not in script
    assert "submitted  pm-results-sync job 4242" in capsys.readouterr().out
    assert slurm.calls("squeue")
    for c in slurm.calls("squeue"):
        assert c["args"][c["args"].index("-u") + 1] == getpass.getuser()


def test_start_refuses_a_directory_that_is_not_a_snapshot(slurm, snap, tmp_path, capsys):
    plain = tmp_path / "not_a_snapshot"
    plain.mkdir()
    assert cli.main(["results-sync", "--start", "--snapshot", str(plain)]) == 1
    assert "is not a code snapshot" in capsys.readouterr().err
    assert slurm.calls("sbatch") == []


def test_a_link_submits_its_successor_before_it_syncs(slurm, snap, store_tree, remote,
                                                      monkeypatch):
    _as_link(monkeypatch, remote)
    slurm.queue.write_text("777|pm-results-sync|RUNNING\n")
    seen = []
    real_sync = rs.sync

    def watched(**kw):
        seen.append(len(slurm.calls("sbatch")))
        return real_sync(**kw)

    monkeypatch.setattr(rs, "sync", watched)
    assert cli.main(["results-sync", "--chain"]) == 0
    assert seen == [1], "the successor is submitted before the sync starts"
    (sb,) = slurm.calls("sbatch")
    assert f"\ncd {snap}\n" in sb["script"], "the successor runs from the same snapshot"
    assert sb["args"] == ["--parsable", *rs.chain_args(rs.next_begin())]
    assert tip(remote) is not None


def test_a_failed_sync_still_leaves_a_successor(slurm, snap, pm_root, remote, monkeypatch):
    _as_link(monkeypatch, remote)
    assert cli.main(["results-sync", "--chain"]) == 1      # the store holds nothing
    assert len(slurm.calls("sbatch")) == 1
    assert records(pm_root)[-1]["outcome"] in ("refused", "failed")


def test_a_failed_submission_does_not_stop_the_sync(slurm, snap, store_tree, remote,
                                                    monkeypatch, capsys):
    _as_link(monkeypatch, remote)
    write(Path(f"{slurm.fail}.sbatch"), "")
    assert cli.main(["results-sync", "--chain"]) == 1
    assert "NO SUCCESSOR" in capsys.readouterr().out
    assert tip(remote) is not None


@pytest.mark.parametrize("queue, start_ok, link", [
    ("", True, "submits"),
    ("555|pm-results-sync|PENDING\n", False, "pending"),
    ("556|pm-results-sync-old|PENDING\n557|xpm-results-sync|PENDING\n"
     "558|PM-RESULTS-SYNC|PENDING\n559|pm-results-syn|RUNNING\n", True, "submits"),
    ("560|pm-results-sync|RUNNING\n", False, "duplicate"),
    ("561|pm-results-sync|CONFIGURING\n", False, "duplicate"),
    ("562|pm-results-sync|COMPLETING\n", False, "submits"),
    ("999|pm-results-sync|RUNNING\n", False, "submits"),
    ("999|pm-results-sync|RUNNING\n555|pm-results-sync|PENDING\n", False, "pending"),
    ("560|pm-results-sync|RUNNING\n1000|pm-results-sync|PENDING\n", False,
     "duplicate, pending"),
])
def test_the_queue_decides_what_a_start_and_a_link_do(slurm, snap, store_tree, remote, pm_root,
                                                      monkeypatch, capsys, queue, start_ok, link):
    """Only jobs named exactly pm-results-sync count. The start is refused
    while one is live, and records the link it submits. Link 777 is a
    duplicate when one started with a lower id: it does not sync, and
    submits the successor unless one is pending. Otherwise it submits unless
    one is pending, and syncs. Its record says what it did."""
    slurm.queue.write_text(queue)
    assert (cli.main(["results-sync", "--start", "--snapshot", str(snap)]) == 0) == start_ok
    assert len(slurm.calls("sbatch")) == int(start_ok)
    assert [r["outcome"] for r in records(pm_root)] == ["started"] * int(start_ok)
    capsys.readouterr()
    slurm.log.unlink(missing_ok=True)
    slurm.queue.write_text(queue + "777|pm-results-sync|RUNNING\n")
    _as_link(monkeypatch, remote)
    assert cli.main(["results-sync", "--chain"]) == 0
    out = capsys.readouterr().out
    submits = link in ("submits", "duplicate")
    assert len(slurm.calls("sbatch")) == int(submits)
    assert "NO SUCCESSOR" not in out
    assert ("continues the chain" in out) == (not submits)
    (rec,) = [r for r in records(pm_root) if r["outcome"] != "started"]
    pending = "1000" if link == "duplicate, pending" else "555"
    assert rec["successor"] == ({"ok": True, "job": "4242", "text": "submitted job 4242"}
                                if submits else
                                {"ok": True, "job": pending,
                                 "text": f"pending job {pending} continues the chain"})
    if link.startswith("duplicate"):
        assert tip(remote) is None and not paths.results_repo_dir().exists(), "no sync"
        assert rec["outcome"] == "duplicate"
        assert "lower job id" in rec["error"] and "duplicate link" in out
    else:
        assert tip(remote) is not None, "the link syncs"
        assert rec["outcome"] == "committed"
    assert slurm.calls("squeue")
    for c in slurm.calls("squeue"):
        assert c["args"][c["args"].index("-u") + 1] == getpass.getuser()


def test_squeue_down_refuses_the_start_but_not_a_successor(slurm, snap, store_tree, remote,
                                                           monkeypatch, capsys):
    monkeypatch.setattr(rs, "CHAIN_SQUEUE_WAIT_S", 0.0)
    write(Path(f"{slurm.fail}.squeue"), "")
    assert cli.main(["results-sync", "--start", "--snapshot", str(snap)]) == 1
    assert "squeue did not answer" in capsys.readouterr().err
    assert slurm.calls("sbatch") == []
    _as_link(monkeypatch, remote)
    assert cli.main(["results-sync", "--chain"]) == 0
    assert "submitting the successor and syncing anyway" in capsys.readouterr().out
    assert len(slurm.calls("sbatch")) == 1
    assert len(slurm.calls("squeue")) >= 1 + rs.CHAIN_SQUEUE_TRIES


def test_chain_outside_the_chains_job_submits_nothing(slurm, snap, store_tree, remote,
                                                      monkeypatch, capsys):
    _as_link(monkeypatch, remote, name="bash")
    assert cli.main(["results-sync", "--chain"]) == 0
    assert "so no successor" in capsys.readouterr().out
    assert slurm.calls() == [] and tip(remote) is not None


@pytest.mark.parametrize("argv", [["--start", "--no-push"], ["--chain", "--no-push"],
                                  ["--snapshot", "/x"], ["--chain", "--dry-run"],
                                  ["--status", "--dry-run"], ["--status", "--no-push"],
                                  ["--status", "--snapshot", "/x"]])
def test_chain_options_that_do_not_go_together(slurm, snap, argv):
    assert cli.main(["results-sync", *argv]) == 2
    assert slurm.calls() == []
    for both in (["--start", "--chain"], ["--status", "--chain"], ["--status", "--start"]):
        with pytest.raises(SystemExit):
            cli.main(["results-sync", *both])


# ---------------------------------------------------------------------------
# Round 3: the copy set's newer directories
# ---------------------------------------------------------------------------

def test_the_listed_names_are_the_writers_own():
    """The names written out in results_sync are the goal decoder's and the
    PPO grid's own, and the probe runs sit three levels below probes/."""
    from analysis.paper_memory import goal_decode, ppo_grid
    from hopfield_nav.training import lifetime_ppo
    assert rs.GOAL_DECODE_DIR == goal_decode.OUT_SUBDIR
    assert rs.GOAL_DECODE_FILES == (goal_decode.SUMMARY, goal_decode.TABLE_MD)
    assert lifetime_ppo.RECORD_NAME in rs.PROBE_FILES
    parts = Path(ppo_grid.load()["lr_probe"]["dir"]).parts
    assert parts[0] == rs.PROBES_DIR and len(parts) == 3      # probes/<grid>/<axis>
    assert paths.diagnostics_dir() == paths.root() / "diagnostics"


# ---------------------------------------------------------------------------
# Round 3: the results repository's own config
# ---------------------------------------------------------------------------

def _plain_push(repo: Path, url, **extra_env) -> subprocess.CompletedProcess:
    """A push from the results repository as git runs it with the test's
    own environment (system and global config off), so it reads the
    repository's own config, includes and all."""
    env = _env()
    env.update(extra_env)
    return subprocess.run(["git", f"--git-dir={repo}", "push", "--porcelain", str(url),
                           rs.REFSPEC], capture_output=True, text=True, env=env, cwd=repo)


@pytest.mark.parametrize("kind", ["pushInsteadOf", "include.path", "ssh"])
def test_a_rewrite_in_the_repositorys_own_config_is_refused_before_any_write(
        store_tree, repo, remote, tmp_path, pm_root, monkeypatch, kind):
    """The review's three probes (job 31726007). Each first shows that plain
    git, in this environment, follows the setting; the sync then refuses
    the repository, naming the key, and leaves it, the remote and the
    rewrite's target as they were."""
    rs.sync(push=False)
    elsewhere = tmp_path / "elsewhere.git"
    git("init", "--bare", "--quiet", elsewhere)
    called = tmp_path / "ssh_args.txt"
    fake_ssh = write(tmp_path / "fake_ssh.sh", f'#!/bin/sh\necho "$@" >> {called}\nexit 1\n')
    fake_ssh.chmod(0o755)
    monkeypatch.setenv("GIT_SSH_COMMAND", str(fake_ssh))
    if kind == "pushInsteadOf":
        key = f"url.{elsewhere}.pushinsteadof"
        git(f"--git-dir={repo}", "config", "--add", f"url.{elsewhere}.pushInsteadOf", remote)
    elif kind == "include.path":
        key = "include.path"
        inc = write(tmp_path / "inc.cfg", f'[url "{elsewhere}"]\n\tpushInsteadOf = {remote}\n')
        git(f"--git-dir={repo}", "config", "--add", "include.path", inc)
    else:
        key = "url.git@invalid.example:someone/elsewhere.git.pushinsteadof"
        git(f"--git-dir={repo}", "config", "--add",
            "url.git@invalid.example:someone/elsewhere.git.pushInsteadOf", remote)
    plain = _plain_push(repo, remote, GIT_SSH_COMMAND=str(fake_ssh))
    if kind == "ssh":
        assert plain.returncode != 0 and "invalid.example" in called.read_text(), plain.stderr
        called.unlink()
    else:
        assert plain.returncode == 0, plain.stderr
        assert tip(elsewhere) == tip(repo) and tip(remote) is None
        git(f"--git-dir={elsewhere}", "update-ref", "-d", rs.REF)
    write(store_tree / "runs" / RUN_P / "summary.json", json.dumps({"P": 0.2}))
    before = snapshot(repo)
    with pytest.raises(rs.SyncError, match=f" has {re.escape(key)} in its own config"):
        rs.sync(push=True, remote=str(remote))
    assert snapshot(repo) == before, "the refusal comes before any write"
    assert tip(remote) is None and tip(elsewhere) is None and not called.exists()
    assert records(pm_root)[-1]["outcome"] == "failed"


@pytest.mark.parametrize("key, value, listed", [
    ("core.sshCommand", "false", "core.sshcommand"),
    ("core.hooksPath", "/nonexistent", "core.hookspath"),
    ("core.fsmonitor", "true", "core.fsmonitor"),
    ("remote.origin.url", "/nonexistent", "remote.origin.url"),
    ("includeIf.gitdir:/.path", "/nonexistent", "includeif.gitdir:/.path"),
    ("url./nonexistent.insteadOf", "/elsewhere", "url./nonexistent.insteadof"),
    ("http.proxy", "http://invalid.example:1", "http.proxy"),
    ("pmresultssync.other", "x", "pmresultssync.other"),
])
def test_any_key_a_fresh_repository_lacks_is_refused_by_name(store_tree, repo, key, value,
                                                              listed):
    rs.sync(push=False)
    git(f"--git-dir={repo}", "config", "--add", key, value)
    before = snapshot(repo)
    for dry_run in (True, False):
        with pytest.raises(rs.SyncError, match=f" has {re.escape(listed)} in its own config"):
            rs.sync(push=False, dry_run=dry_run)
    assert snapshot(repo) == before


def test_a_fresh_repository_holds_exactly_the_allowed_keys(store_tree, repo):
    rs.sync(push=False)
    listed = git(f"--git-dir={repo}", "config", "--local", "--no-includes", "--list")
    assert sorted(ln.split("=", 1)[0] for ln in listed.splitlines()) == \
        sorted(rs.FRESH_CONFIG_KEYS)
    assert rs.ResultsRepo(repo).config_keys() == [ln.split("=", 1)[0]
                                                  for ln in listed.splitlines()]


def test_the_push_to_a_path_uses_only_the_local_transport(store_tree, repo, remote, tmp_path,
                                                          monkeypatch):
    """With the key check widened to let an ssh rewrite through, the push
    still cannot leave the local transport: git refuses ssh, and ssh never
    runs."""
    rs.sync(push=False)
    git(f"--git-dir={repo}", "config", "--add",
        "url.git@invalid.example:someone/elsewhere.git.pushInsteadOf", remote)
    monkeypatch.setattr(rs, "FRESH_CONFIG_KEYS", rs.FRESH_CONFIG_KEYS | {
        "url.git@invalid.example:someone/elsewhere.git.pushinsteadof"})
    called = tmp_path / "ssh_args.txt"
    fake_ssh = write(tmp_path / "fake_ssh.sh", f'#!/bin/sh\necho "$@" >> {called}\nexit 1\n')
    fake_ssh.chmod(0o755)
    monkeypatch.setenv("GIT_SSH_COMMAND", str(fake_ssh))
    res = rs.sync(push=True, remote=str(remote))
    assert not res.pushed and "not allowed" in res.push, res.push
    assert not called.exists() and tip(remote) is None


def test_the_push_to_the_origin_allows_only_ssh(store_tree, repo, monkeypatch):
    """The push to the origin is never run in a test; its git call is caught
    before git starts."""
    assert rs.push_protocols(rs.REMOTE) == ("-c", "protocol.allow=never",
                                            "-c", "protocol.ssh.allow=always")
    assert rs.push_protocols("/x/remote.git") == ("-c", "protocol.allow=never",
                                                  "-c", "protocol.file.allow=always")
    seen = []
    guarded = rs._git

    def caught(git_dir, args, **kw):
        if args and args[0] == "push":
            seen.append((list(args), kw.get("opts")))
            return subprocess.CompletedProcess(list(args), 1, b"", b"the test's: no push")
        return guarded(git_dir, args, **kw)

    monkeypatch.setattr(rs, "remote_url", lambda remote=None: rs.REMOTE)
    monkeypatch.setattr(rs, "_git", caught)
    res = rs.sync(push=True)
    assert seen == [(["push", "--porcelain", rs.REMOTE, rs.REFSPEC],
                     rs.push_protocols(rs.REMOTE))]
    assert not res.pushed


# ---------------------------------------------------------------------------
# Round 3: the chain
# ---------------------------------------------------------------------------

def test_two_links_running_together_leave_one_successor_and_one_sync(slurm, snap, store_tree,
                                                                     remote, pm_root,
                                                                     monkeypatch):
    """The review's probe: both links see the other running and none
    pending. The higher id is the duplicate: it does not sync, and submits
    the successor, which the lower one then finds pending."""
    slurm.queue.write_text("777|pm-results-sync|RUNNING\n888|pm-results-sync|RUNNING\n")
    _as_link(monkeypatch, remote, job="888")
    assert cli.main(["results-sync", "--chain"]) == 0
    assert len(slurm.calls("sbatch")) == 1 and tip(remote) is None
    slurm.queue.write_text("777|pm-results-sync|RUNNING\n888|pm-results-sync|RUNNING\n"
                           "4242|pm-results-sync|PENDING\n")
    _as_link(monkeypatch, remote, job="777")
    assert cli.main(["results-sync", "--chain"]) == 0
    assert len(slurm.calls("sbatch")) == 1 and tip(remote) is not None
    assert [r["outcome"] for r in records(pm_root)] == ["duplicate", "committed"]


def test_a_refused_start_makes_no_snapshot(slurm, snap, monkeypatch, capsys):
    made = []

    def fake_snapshot(tag, *a, **k):
        made.append(len(slurm.calls("squeue")))
        return launcher.tree_code(snap)

    monkeypatch.setattr(launcher, "snapshot", fake_snapshot)
    slurm.queue.write_text("555|pm-results-sync|PENDING\n")
    assert cli.main(["results-sync", "--start"]) == 1
    assert "is pending" in capsys.readouterr().err
    assert made == [] and slurm.calls("sbatch") == []
    slurm.log.unlink()
    slurm.queue.write_text("")
    assert cli.main(["results-sync", "--start"]) == 0
    assert made and made[0] >= 1, "the snapshot comes after the queue check"
    (sb,) = slurm.calls("sbatch")
    assert f"\ncd {snap}\n" in sb["script"]


def test_every_link_logs_to_the_real_logs_directory(slurm, snap, monkeypatch, tmp_path):
    """The first link too, although the starter's CLS_RUNS is scratch. A
    later link runs with CLS_RUNS unset, so the real logs directory is where
    cls_paths.logs_dir() points for it."""
    want = f"--output={cls_paths.DEFAULT_RUNS_ROOT}/logs/pm_results_sync_%j.out"
    assert Path(os.environ["CLS_RUNS"]) != cls_paths.DEFAULT_RUNS_ROOT, "the starter's is scratch"
    assert cli.main(["results-sync", "--start", "--snapshot", str(snap)]) == 0
    (sb,) = slurm.calls("sbatch")
    assert want in sb["args"]
    monkeypatch.setenv("CLS_RUNS", str(tmp_path / "another_runs_root"))
    assert want in rs.chain_args(rs.next_begin())


def test_a_link_runs_with_none_of_the_starters_git_ssh_or_pm_variables(slurm, snap, store_tree,
                                                                       remote, pm_root, tmp_path,
                                                                       monkeypatch):
    starter = {"GIT_SSH_COMMAND": "ssh -o ProxyCommand=false", "GIT_SSH": "/nonexistent/ssh",
               "GIT_ASKPASS": "/nonexistent/askpass", "SSH_ASKPASS": "/nonexistent/askpass",
               "SSH_AUTH_SOCK": str(tmp_path / "agent.sock"), "PM_PYTHON": "/nonexistent/python",
               "PM_SOMETHING_NEW": "1", "GIT_TRACE": "1",
               "SBATCH_ACCOUNT": "someone_else", "SBATCH_EXPORT": "NONE"}
    for k, v in starter.items():
        monkeypatch.setenv(k, v)
    assert cli.main(["results-sync", "--start", "--snapshot", str(snap)]) == 0
    (sb,) = slurm.calls("sbatch")
    job_env = sb["env"]                  # sbatch without --export: the job gets all of it
    sbatch_vars = {k for k in starter if k.startswith("SBATCH_")}
    assert all(job_env.get(k) == v for k, v in starter.items() if k not in sbatch_vars)
    # sbatch reads SBATCH_* as options, so its own run had none; they are back after.
    assert not sbatch_vars & set(job_env)
    assert all(os.environ[k] == starter[k] for k in sbatch_vars)
    job_env.update({k: starter[k] for k in sbatch_vars})   # as if Slurm passed them on
    # The link: the job script's last line, run from the snapshot in the
    # environment sbatch hands the job, with a recorder as scripts/pm.
    seen = tmp_path / "link_env.json"
    write(snap / "scripts" / "pm", f"#!{sys.executable}\nimport json, os, sys\n"
          f"json.dump({{'env': dict(os.environ), 'argv': sys.argv[1:]}}, "
          f"open({str(seen)!r}, 'w'))\n").chmod(0o755)
    last = sb["script"].rstrip().splitlines()[-1]
    subprocess.run(["bash", "-c", last], cwd=snap, env=job_env, check=True, timeout=60)
    got = json.loads(seen.read_text())
    assert got["argv"] == ["results-sync", "--chain"]
    kept = {k for k in got["env"]
            if k.startswith(("GIT_", "SSH_", "PM_", "SBATCH_")) or k == "CLS_RUNS"}
    assert kept == set(), kept
    # The successor: submitted by the link's pm process, in that environment.
    # PM_ROOT, CLS_RUNS and the remote point at scratch again, as in every
    # link test.
    slurm.log.unlink()
    for k in list(os.environ):
        monkeypatch.delenv(k)
    for k, v in got["env"].items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("PM_ROOT", str(pm_root))
    monkeypatch.setenv("CLS_RUNS", job_env["CLS_RUNS"])
    slurm.queue.write_text("777|pm-results-sync|RUNNING\n")
    _as_link(monkeypatch, remote)
    assert cli.main(["results-sync", "--chain"]) == 0
    (succ,) = slurm.calls("sbatch")
    assert not set(starter) & set(succ["env"])
    assert tip(remote) is not None


# ---------------------------------------------------------------------------
# Round 3: reading the records
# ---------------------------------------------------------------------------

def test_the_status_shape_is_stable():
    """B8's watchdog reads these fields."""
    assert [f.name for f in dataclasses.fields(rs.SyncStatus)] == [
        "record", "outcome", "ok", "pushed", "finished", "error", "last_pushed", "stale",
        "successor", "reason"]


def test_status_reads_the_latest_sync_and_the_last_push(store_tree, remote, pm_root, tmp_path,
                                                        capsys, monkeypatch):
    none = rs.latest_status()
    assert (none.record, none.outcome, none.ok, none.pushed, none.finished, none.error,
            none.last_pushed, none.stale, none.successor) == (None, None, False, False, None,
                                                              None, None, True, None)
    assert none.reason == f"no sync record in {paths.results_sync_dir()}; no sync has pushed"
    assert cli.main(["results-sync", "--status"]) == 1
    out = capsys.readouterr().out
    assert "latest sync  none" in out and "last pushed  never (stale)" in out
    assert "status       NOT OK: no sync record" in out
    first = rs.sync(push=True, remote=str(remote))
    rec = json.loads(Path(first.record).read_text())
    finished = datetime.fromisoformat(rec["finished"])
    assert abs((datetime.now(timezone.utc) - finished).total_seconds()) < 600
    # Move the first record's finish time two hours back, so no later record
    # shares it.
    back = (datetime.now(timezone.utc) - timedelta(hours=2)).replace(microsecond=0)
    rec["finished"] = back.isoformat()
    Path(first.record).write_text(json.dumps(rec))
    s = rs.latest_status()
    assert (s.record, s.outcome, s.ok, s.pushed, s.error, s.stale, s.reason) == (
        first.record, "committed", True, True, None, False, None)
    assert s.finished == back == s.last_pushed
    assert cli.main(["results-sync", "--status"]) == 0
    out = capsys.readouterr().out
    assert "committed; pushed yes" in out and "status       ok" in out
    # A refused sync: the latest is not ok; the last push is still the first.
    os.symlink(tmp_path / "x.json", store_tree / "grids" / "evil.json")
    with pytest.raises(rs.Refused):
        rs.sync(push=True, remote=str(remote))
    s2 = rs.latest_status()
    assert (s2.outcome, s2.ok, s2.pushed) == ("refused", False, False) and "symlink" in s2.error
    assert s2.record != first.record and s2.last_pushed == s.finished
    assert s2.reason.startswith("the latest sync was refused: grids/evil.json is a symlink")
    assert cli.main(["results-sync", "--status"]) == 1
    out = capsys.readouterr().out
    assert "latest sync  refused; pushed no" in out
    assert "error        grids/evil.json is a symlink" in out
    assert "status       NOT OK: the latest sync was refused" in out
    # A sync whose push did not go through is not ok.
    (store_tree / "grids" / "evil.json").unlink()
    real_push = rs._push
    monkeypatch.setattr(rs, "_push", lambda repo, url: (False, "rejected: the test's"))
    rs.sync(push=True, remote=str(remote))
    monkeypatch.setattr(rs, "_push", real_push)
    sr = rs.latest_status()
    assert (sr.outcome, sr.ok, sr.pushed, sr.last_pushed) == ("unchanged", False, False,
                                                              s.finished)
    assert "its push did not go through: rejected: the test's" in sr.reason
    # A --no-push sync is ok and pushes nothing.
    rs.sync(push=False)
    s3 = rs.latest_status()
    assert (s3.outcome, s3.ok, s3.pushed, s3.last_pushed) == ("unchanged", True, False,
                                                              s.finished)
    # A duplicate link's record is not a sync, so the reader skips it.
    rs._record_duplicate(rs.DuplicateLink("the test's duplicate"), out=lambda *a: None)
    assert [r["outcome"] for r in records(pm_root)][-1] == "duplicate"
    assert rs.latest_status() == s3
    # An unreadable latest record is reported, not raised.
    bad = write(paths.results_sync_dir() / "sync_29991231T000000.000000Z_1.json", "{not json")
    s4 = rs.latest_status()
    assert (s4.record, s4.outcome, s4.ok, s4.last_pushed) == (str(bad), "unreadable", False,
                                                              s.finished)
    # Other names in the directory (an atomic write's temporary file) are not records.
    bad.unlink()
    write(paths.results_sync_dir() / ".sync_x.json.k2j3.tmp", "{}")
    assert rs.latest_status() == s3


# ---------------------------------------------------------------------------
# Round 4: a dead chain shows, the successor in the record, the watchdog's
# check, packing, the quota
# ---------------------------------------------------------------------------

def _set_finished(path, when: datetime) -> None:
    rec = json.loads(Path(path).read_text())
    rec["finished"] = when.isoformat()
    Path(path).write_text(json.dumps(rec))


def _queue(*entries: tuple[str, str]) -> str:
    return "".join(f"{j}|{rs.CHAIN_NAME}|{s}\n" for j, s in entries)


def test_a_push_older_than_the_limit_is_not_ok(store_tree, remote, pm_root, capsys):
    """30 h after the last push the copy is stale: not ok and exit 1,
    although the latest sync committed and pushed."""
    assert rs.STALE_AFTER_S == 30 * 3600
    res = rs.sync(push=True, remote=str(remote))
    t0 = datetime(2026, 12, 1, 6, tzinfo=timezone.utc)
    _set_finished(res.record, t0)
    limit = timedelta(seconds=rs.STALE_AFTER_S)
    fresh = rs.latest_status(now=t0 + limit)
    assert fresh.ok and not fresh.stale and fresh.reason is None
    old = rs.latest_status(now=t0 + limit + timedelta(seconds=1))
    assert (old.ok, old.stale, old.outcome, old.pushed) == (False, True, "committed", True)
    assert old.reason.startswith("no push went through for 30 h (the last at 2026-12-01T06:00")
    # A push ten days old, through the CLI.
    _set_finished(res.record, datetime.now(timezone.utc) - timedelta(days=10))
    assert cli.main(["results-sync", "--status"]) == 1
    out = capsys.readouterr().out
    assert "(stale)" in out and "status       NOT OK: no push went through for 240 h" in out


ORDERS = {
    # The first link and the queue it sees, then the second and its queue;
    # the second also sees the successor (4242) pending if the first
    # submitted one. Links 100 and 200 come from two chains.
    "lower first, higher while it runs": (
        ("100", _queue(("100", "RUNNING"), ("200", "PENDING"))),
        ("200", _queue(("100", "RUNNING"), ("200", "RUNNING")))),
    "lower first, higher after it ends": (
        ("100", _queue(("100", "RUNNING"), ("200", "PENDING"))),
        ("200", _queue(("200", "RUNNING")))),
    "higher first, lower while it runs": (
        ("200", _queue(("100", "PENDING"), ("200", "RUNNING"))),
        ("100", _queue(("100", "RUNNING"), ("200", "RUNNING")))),
    "higher first, lower after it ends": (
        ("200", _queue(("100", "PENDING"), ("200", "RUNNING"))),
        ("100", _queue(("100", "RUNNING")))),
}


@pytest.mark.parametrize("order", list(ORDERS))
def test_two_chains_leave_exactly_one_successor_in_every_order(slurm, snap, store_tree, remote,
                                                               pm_root, monkeypatch, order):
    """Two links pending for one night. In each order they start in, one
    successor is submitted and the status is ok and names it. The first
    order is the review's dead chain: 100 defers to the pending 200, which
    then starts as a duplicate; it submits the successor now."""
    (j1, q1), (j2, q2) = ORDERS[order]
    slurm.queue.write_text(q1)
    _as_link(monkeypatch, remote, job=j1)
    assert cli.main(["results-sync", "--chain"]) == 0
    first = len(slurm.calls("sbatch"))
    slurm.queue.write_text(q2 + (_queue(("4242", "PENDING")) if first else ""))
    _as_link(monkeypatch, remote, job=j2)
    assert cli.main(["results-sync", "--chain"]) == 0
    assert len(slurm.calls("sbatch")) == 1
    # Only the review's order has a duplicate that finds no link pending:
    # it reads the queue a second time before it submits.
    assert slurm.pauses == ([rs.DUPLICATE_RECHECK_S] if order == "lower first, higher while "
                            "it runs" else [])
    assert tip(remote) is not None
    s = rs.latest_status()
    assert s.ok and s.successor == "submitted job 4242", s
    outcomes = [r["outcome"] for r in records(pm_root)]
    assert outcomes == (["committed", "duplicate"] if order.endswith("while it runs") and
                        order.startswith("lower") else ["committed", "unchanged"])


@pytest.mark.parametrize("case", ["submitted", "pending", "no successor"])
def test_a_link_records_what_it_did_about_its_successor(slurm, snap, store_tree, remote,
                                                        pm_root, monkeypatch, capsys, case):
    """The link's record keeps the successor's job, the pending link that
    continues the chain, or the NO SUCCESSOR error; --status prints it, and
    a lost successor is not ok at once, although the sync committed."""
    want = {"submitted": "submitted job 4242",
            "pending": "pending job 555 continues the chain",
            "no successor": "NO SUCCESSOR: LaunchError: "}[case]
    queue = _queue(("555", "PENDING")) if case == "pending" else ""
    if case == "no successor":
        write(Path(f"{slurm.fail}.sbatch"), "")
    slurm.queue.write_text(queue + _queue(("777", "RUNNING")))
    _as_link(monkeypatch, remote)
    ok = case != "no successor"
    assert cli.main(["results-sync", "--chain"]) == (0 if ok else 1)
    (rec,) = records(pm_root)
    assert rec["outcome"] == "committed" and rec["successor"]["ok"] is ok
    assert rec["successor"]["text"].startswith(want)
    assert rec["successor"]["job"] == {"submitted": "4242", "pending": "555"}.get(case)
    s = rs.latest_status()
    assert s.ok is ok and s.successor.startswith(want) and s.pushed and not s.stale
    capsys.readouterr()
    assert cli.main(["results-sync", "--status"]) == (0 if ok else 1)
    out = capsys.readouterr().out
    assert f"successor    {want}" in out
    if not ok:
        assert s.reason.startswith("the chain has no successor: NO SUCCESSOR")


def test_the_link_drops_the_store_variables_whatever_the_submitter_had():
    """With nothing set, the link still unsets PM_ROOT, CLS_RUNS and
    PM_RESULTS_REMOTE (the review's N13); SBATCH_* go too."""
    tail = ["scripts/pm", "results-sync", "--chain"]
    assert rs.chain_command({}) == ["env", "-u", "CLS_RUNS", "-u", "PM_RESULTS_REMOTE", "-u",
                                    "PM_ROOT", *tail]
    assert rs.chain_command({"SBATCH_QOS": "x", "SLURM_JOB_ID": "1"}) == [
        "env", "-u", "CLS_RUNS", "-u", "PM_RESULTS_REMOTE", "-u", "PM_ROOT", "-u", "SBATCH_QOS",
        *tail]


def test_start_records_the_first_link_and_starts_the_clock(slurm, snap, pm_root, capsys):
    """--start writes a record of the link it submitted. Until the first
    push the staleness clock runs from it, so a first link that never starts
    shows after STALE_AFTER_S, with no sync record at all."""
    assert rs.alert() is None, "a chain never started: nothing to watch"
    assert cli.main(["results-sync", "--start", "--dry-run", "--snapshot", str(snap)]) == 0
    assert records(pm_root) == [], "a dry run writes no record"
    assert cli.main(["results-sync", "--start", "--snapshot", str(snap)]) == 0
    (rec,) = records(pm_root)
    assert rec["outcome"] == "started"
    assert rec["successor"] == {"ok": True, "job": "4242", "text": "submitted job 4242 (--start)"}
    s = rs.latest_status()
    assert (s.ok, s.record, s.stale, s.successor, s.reason) == (
        True, None, False, "submitted job 4242 (--start)", None)
    assert rs.alert() is None
    capsys.readouterr()
    assert cli.main(["results-sync", "--status"]) == 0
    assert "latest sync  none" in capsys.readouterr().out
    late = datetime.fromisoformat(rec["finished"]) + timedelta(seconds=rs.STALE_AFTER_S + 60)
    s = rs.latest_status(now=late)
    assert not s.ok and "no push went through in the 30 h since the chain was started" in s.reason
    key, reason = rs.alert(now=late)
    assert "since the chain was started" in reason


def test_alert_reports_a_new_problem_and_a_stale_copy_once_a_day(store_tree, remote, pm_root,
                                                                  tmp_path):
    res = rs.sync(push=True, remote=str(remote))
    t0 = datetime(2026, 12, 1, 6, tzinfo=timezone.utc)
    _set_finished(res.record, t0)
    assert rs.alert(now=t0 + timedelta(hours=1)) is None
    k1, r1 = rs.alert(now=t0 + timedelta(hours=31))           # 12-02 13:00 UTC
    k2, _ = rs.alert(now=t0 + timedelta(hours=40))            # 12-02 22:00 UTC
    k3, _ = rs.alert(now=t0 + timedelta(hours=50))            # 12-03 08:00 UTC
    assert k1 == k2 != k3
    assert r1.startswith("the nightly results copy is not in order: no push went through for 31 h")
    os.symlink(tmp_path / "x.json", store_tree / "grids" / "evil.json")
    with pytest.raises(rs.Refused):
        rs.sync(push=True, remote=str(remote))
    k4, r4 = rs.alert(now=t0 + timedelta(hours=50))
    assert k4 != k3 and "the latest sync was refused" in r4


def test_the_watchdog_reports_a_copy_not_in_order_once(slurm, store_tree, remote, pm_root,
                                                       monkeypatch):
    """Every watchdog pass runs results_sync.alert(): one person event per
    alert key, in events.log and in status.json's recent reports; none while
    the copy is in order or was never started."""
    from analysis.paper_memory import watchdog
    for k in ("SLURM_JOB_ID", "SLURM_JOB_NAME", "SLURM_JOB_END_TIME"):
        monkeypatch.delenv(k, raising=False)

    def a_pass() -> None:
        watchdog.Watchdog(out=lambda *a: None, sleep=lambda s: None).cycle()

    def person() -> list[dict]:
        p = watchdog.status_path(watchdog.EVENTS_LOG)
        ev = [json.loads(ln) for ln in p.read_text().splitlines()] if p.exists() else []
        return [e for e in ev if e["event"] == "person"]

    a_pass()
    assert person() == [], "never started: nothing to watch"
    res = rs.sync(push=True, remote=str(remote))
    a_pass()
    assert person() == []
    _set_finished(res.record, datetime.now(timezone.utc) - timedelta(days=10))
    a_pass()
    a_pass()
    (ev,) = person()
    assert "nightly results copy is not in order: no push went through for 240 h" in ev["reason"]
    assert "pm results-sync --status" in ev["action"]
    doc = json.loads(watchdog.status_path(watchdog.STATUS_JSON).read_text())
    assert any("nightly results copy" in e["reason"] for e in doc["recent_person_reports"])


def test_the_repository_stays_a_few_files(store_tree, repo, remote, monkeypatch):
    """After each sync the loose objects are in one pack: the pool caps
    files, and a first sync of the real store writes over 5,000 objects."""
    def files() -> list[str]:
        return sorted(str(p.relative_to(repo)) for p in repo.rglob("*") if p.is_file())

    def loose() -> list[str]:
        return [f for f in files() if re.match(r"objects/[0-9a-f]{2}/", f)]

    def packs() -> list[str]:
        return [f for f in files() if f.startswith("objects/pack/") and f.endswith(".pack")]

    first = rs.sync(push=True, remote=str(remote))
    assert re.fullmatch(r"packed \d+ loose objects", first.packed)
    assert json.loads(Path(first.record).read_text())["packed"] == first.packed
    assert loose() == [] and len(packs()) == 1 and len(files()) <= 12, files()
    write(store_tree / "runs" / RUN_P / "summary.json", json.dumps({"P": 0.6}))
    second = rs.sync(push=True, remote=str(remote))
    assert second.new_commit and loose() == [] and len(packs()) == 1
    # A loose object left behind (by a pack that failed) goes in at the next
    # sync, which has nothing to commit.
    git(f"--git-dir={repo}", "hash-object", "-w", "--stdin", input=b"left loose\n")
    assert len(loose()) == 1
    third = rs.sync(push=False)
    assert (third.outcome, third.packed) == ("unchanged", "packed 1 loose objects")
    assert loose() == [] and rs.sync(push=False).packed == "nothing loose"
    # A pack that fails does not stop the push; the record says so.
    write(store_tree / "runs" / RUN_P / "summary.json", json.dumps({"P": 0.7}))

    def no_pack(self):
        raise rs.GitError("the test's pack failed")

    monkeypatch.setattr(rs.ResultsRepo, "pack", no_pack)
    fourth = rs.sync(push=True, remote=str(remote))
    assert fourth.pushed and fourth.packed == "not packed: the test's pack failed"
    assert tip(remote) == fourth.commit


def test_a_full_quota_is_named(store_tree, repo, pm_root, monkeypatch, tmp_path):
    """The pool caps files. A write refused for the quota, by Python or by
    git, fails with an error that says so, and so does a failed sync whose
    record cannot be written either."""
    real_write = rs.store.atomic_write_json

    def full(*a, **k):
        raise OSError(errno.EDQUOT, "Disk quota exceeded")

    monkeypatch.setattr(rs.store, "atomic_write_json", full)
    with pytest.raises(rs.SyncError) as e:
        rs.sync(push=False)
    assert "its record could not be written: OSError" in str(e.value)
    assert str(e.value).endswith(rs.QUOTA_NOTE)
    monkeypatch.setattr(rs.store, "atomic_write_json", real_write)
    real_git = shutil.which("git")
    fake = write(tmp_path / "quota_bin" / "git",
                 '#!/bin/sh\nfor a in "$@"; do\n  if [ "$a" = hash-object ]; then\n'
                 '    echo "error: unable to create temporary file: Disk quota exceeded" >&2\n'
                 f'    exit 128\n  fi\ndone\nexec {real_git} "$@"\n')
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake.parent}{os.pathsep}{os.environ['PATH']}")
    write(store_tree / "runs" / RUN_P / "summary.json", json.dumps({"P": 0.6}))
    with pytest.raises(rs.GitError) as e:
        rs.sync(push=False)
    assert "Disk quota exceeded" in str(e.value) and str(e.value).endswith(rs.QUOTA_NOTE)
    rec = records(pm_root)[-1]
    assert rec["outcome"] == "git failed" and rec["error"].endswith(rs.QUOTA_NOTE)
    monkeypatch.setattr(rs.store, "atomic_write_json", full)
    n = len(records(pm_root))
    with pytest.raises(rs.GitError) as e:
        rs.sync(push=False)
    assert "its record could not be written either" in str(e.value)
    assert str(e.value).count(rs.QUOTA_NOTE) == 2 and len(records(pm_root)) == n


@pytest.mark.parametrize("lower_submits", [True, False])
def test_two_links_that_start_together_leave_one_successor(slurm, snap, store_tree, remote,
                                                           pm_root, monkeypatch, lower_submits):
    """Links 100 and 200 of two chains begin in one scheduling cycle, and
    200 reads the queue before 100 has submitted anything. 200 is the
    duplicate and finds no link pending, so it reads the queue again
    DUPLICATE_RECHECK_S (60 s) later. If 100's successor is pending by then,
    200 submits nothing; if not (100 deferred or its submission failed),
    200 submits it."""
    both = _queue(("100", "RUNNING"), ("200", "RUNNING"))
    slurm.queue.write_text(both)
    waited = []

    def pause(seconds):
        waited.append(seconds)
        if lower_submits:
            slurm.queue.write_text(both + _queue(("4242", "PENDING")))

    monkeypatch.setattr(rs, "_pause", pause)
    _as_link(monkeypatch, remote, job="200")
    assert cli.main(["results-sync", "--chain"]) == 0
    assert rs.DUPLICATE_RECHECK_S == 60.0 and waited == [60.0]
    assert len(slurm.calls("sbatch")) == (0 if lower_submits else 1)
    # Two reads of the queue, plus launcher.sbatch's own before it submits.
    assert len(slurm.calls("squeue")) == 2 + len(slurm.calls("sbatch"))
    assert tip(remote) is None
    (rec,) = records(pm_root)
    assert rec["outcome"] == "duplicate"
    assert rec["successor"] == ({"ok": True, "job": "4242",
                                 "text": "pending job 4242 continues the chain"}
                                if lower_submits else
                                {"ok": True, "job": "4242", "text": "submitted job 4242"})
