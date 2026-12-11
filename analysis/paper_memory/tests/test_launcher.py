"""B7: the launcher (runbook §8.2, §8.3). CPU only; sbatch and squeue are
replaced by ``FakeSlurm``, the code snapshot by the working tree, and PM_ROOT
and CLS_RUNS point at temporary directories. Chains run the fake trainer
(``fake_trainer.py``) and workers the fake driver (``fake_driver.py``) as real
subprocesses, so the store sees what a real link or run writes.
"""
from __future__ import annotations

import dataclasses
import errno
import hashlib
import json
import multiprocessing as mp
import os
import re
import shutil
import signal
import socket
import stat
import subprocess
import sys
import threading
import time
from dataclasses import asdict
from datetime import datetime, timedelta
from pathlib import Path

import pytest
import yaml

from analysis.paper_memory import cli, contract, launcher, paths, store
from analysis.paper_memory.tests.fixtures_b4b5 import repo_contract  # noqa: F401
from analysis.paper_memory.tests.fixtures_b4b5 import (AIDED_ID, DPRE_ID, aided_config,
                                                       make_dpre)

pytestmark = pytest.mark.usefixtures("repo_contract")

SHA = "0123456789abcdef0123456789abcdef01234567"
FAKE_TRAINER = "analysis.paper_memory.tests.fake_trainer"
TRAIN_ID = "T0-fake-noxi-s7"
RID = f"smoke--{TRAIN_ID}"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

class FakeSlurm:
    """sbatch and squeue as the launcher calls them. ``jobs`` maps a job id to
    (name, state); sbatch adds a PENDING job.

    ``squeue -j`` fails as Slurm 26.05.4's does (measured on the cluster,
    B7 round 2): any non-numeric id fails the whole call with rc 1 and no
    output, live ids included; one unknown numeric id gives rc 1 "Invalid
    job id specified"; several ids give rc 0 and a line per known job.
    ``accept_then_timeout``: this many sbatch calls take the job, then time
    out in the client. ``fail_multi``: this many ``squeue -j`` calls of
    several ids fail with a transient error. ``start``, ``limit`` and
    ``end``: what ``squeue -o %S``, ``%l`` and ``%e`` print for a running
    job (local times, as Slurm prints them). As in real Slurm, a scancel
    sets EndTime to the cancel time and leaves StartTime and TimeLimit
    (``scancel``); ``scontrol update TimeLimit`` changes the limit and the
    EndTime with it (``update_limit``). ``sacct_fail``: how ``sacct`` fails
    (B7 round 18 N4): "error" (rc 1), "timeout" (the client times out) or
    "silent" (rc 0 and no output, for any job)."""

    def __init__(self):
        self.calls: list[tuple[list[str], str | None]] = []
        self.timeouts: list[tuple[list[str], float]] = []      # each call's timeout
        self.jobs: dict[str, tuple[str, str]] = {}
        self.next = 5000
        self.fail_squeue = False
        self.accept_then_timeout = 0
        self.fail_multi = 0
        self.start = "2026-12-02T22:00:00"
        self.limit = "1:00:00"
        self.end = "2026-12-02T23:00:00"
        self.sacct: dict[str, str] = {}
        self.sacct_fail: str | None = None

    @staticmethod
    def _t(unix: float) -> str:
        return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(unix))

    @staticmethod
    def _limit(minutes: int) -> str:
        """A limit as squeue's %l prints it: M:SS, H:MM:SS or D-HH:MM:SS."""
        d, rest = divmod(int(minutes), 1440)
        h, m = divmod(rest, 60)
        if d:
            return f"{d}-{h:02d}:{m:02d}:00"
        return f"{h}:{m:02d}:00" if h else f"{m}:00"

    def limit_ends_in(self, s: float, limit_min: int = 60) -> None:
        """A running job with a limit of ``limit_min`` that ends ``s`` seconds
        from now."""
        start = time.time() + s - 60 * limit_min
        self.start, self.limit = self._t(start), self._limit(limit_min)
        self.end = self._t(start + 60 * limit_min)

    def scancel(self) -> None:
        self.end = self._t(time.time())

    def update_limit(self, limit_min: int) -> None:
        self.limit = self._limit(limit_min)
        start = time.mktime(time.strptime(self.start, "%Y-%m-%dT%H:%M:%S"))
        self.end = self._t(start + 60 * limit_min)

    def __call__(self, cmd, input=None, timeout=120):
        self.calls.append((list(cmd), input))
        self.timeouts.append((list(cmd), timeout))
        if cmd[0] == "sbatch":
            self.next += 1
            jid = str(self.next)
            name = next(a.split("=", 1)[1] for a in cmd if a.startswith("--job-name="))
            self.jobs[jid] = (name, "PENDING")
            if self.accept_then_timeout > 0:
                self.accept_then_timeout -= 1
                raise subprocess.TimeoutExpired(cmd, timeout)
            return subprocess.CompletedProcess(cmd, 0, f"{jid}\n", "")
        if cmd[0] == "squeue":
            if self.fail_squeue:
                return subprocess.CompletedProcess(cmd, 1, "", "Socket timed out")
            if "-u" in cmd:
                out = "".join(f"{j}|{n}|{s}\n" for j, (n, s) in self.jobs.items())
                return subprocess.CompletedProcess(cmd, 0, out, "")
            ids = cmd[cmd.index("-j") + 1].split(",")
            fmt = cmd[cmd.index("-o") + 1]
            bad = [j for j in ids if not j.isdigit()]
            if bad:
                return subprocess.CompletedProcess(
                    cmd, 1, "", f"squeue: error: Invalid job id: {bad[0]}\n")
            if len(ids) > 1 and self.fail_multi > 0:
                self.fail_multi -= 1
                return subprocess.CompletedProcess(cmd, 1, "", "Socket timed out")
            known = [j for j in ids if j in self.jobs]
            if not known and len(ids) == 1:
                return subprocess.CompletedProcess(
                    cmd, 1, "", "slurm_load_jobs error: Invalid job id specified")
            if fmt == "%e":
                return subprocess.CompletedProcess(cmd, 0, f"{self.end}\n", "")
            if fmt == "%S|%l":
                return subprocess.CompletedProcess(cmd, 0, f"{self.start}|{self.limit}\n", "")
            out = "".join(f"{j}|{self.jobs[j][1]}\n" for j in known)
            return subprocess.CompletedProcess(cmd, 0, out, "")
        if cmd[0] == "sacct":
            # B7 round 17 item 11: ``sacct`` maps a job to its state as sacct
            # prints it ("CANCELLED by 123"); a job it does not know prints
            # nothing with rc 0, as real sacct does.
            if self.fail_squeue or self.sacct_fail == "error":
                return subprocess.CompletedProcess(cmd, 1, "", "Socket timed out")
            if self.sacct_fail == "timeout":
                raise subprocess.TimeoutExpired(cmd, timeout)
            if self.sacct_fail == "silent":
                return subprocess.CompletedProcess(cmd, 0, "", "")
            jid = cmd[cmd.index("-j") + 1]
            state = self.sacct.get(jid)
            return subprocess.CompletedProcess(cmd, 0, f"{state}\n" if state else "", "")
        if cmd[0] == "scancel":
            # pm stop (B7 round 16): a pending job leaves squeue at once; a
            # running one is COMPLETING until its link ends (the test's
            # _link drops it then), with EndTime the cancel (``scancel``).
            jid = cmd[1]
            if jid not in self.jobs:
                return subprocess.CompletedProcess(
                    cmd, 1, "", f"scancel: error: Kill job error on job id {jid}: Invalid "
                    "job id specified")
            name, state = self.jobs[jid]
            if state == "PENDING":
                del self.jobs[jid]
            else:
                self.jobs[jid] = (name, "COMPLETING")
                self.scancel()
            return subprocess.CompletedProcess(cmd, 0, "", "")
        raise AssertionError(f"unexpected Slurm call {cmd}")

    def sbatches(self) -> list[tuple[list[str], str]]:
        return [(c, i) for c, i in self.calls if c[0] == "sbatch"]

    def squeue_ids(self) -> list[list[str]]:
        """The ids of every ``squeue -j`` call."""
        return [c[c.index("-j") + 1].split(",") for c, _ in self.calls
                if c[0] == "squeue" and "-j" in c]


@pytest.fixture
def slurm(monkeypatch, tmp_path):
    fake = FakeSlurm()
    monkeypatch.setattr(launcher, "slurm_run", fake)
    code = {"sha": SHA, "branch": "test", "snapshot": str(launcher.REPO_ROOT), "dirty": False}
    snaps = []

    def fake_snapshot(tag, root=launcher.REPO_ROOT):
        snaps.append(tag)
        return dict(code)

    monkeypatch.setattr(launcher, "snapshot", fake_snapshot)
    monkeypatch.setattr(launcher, "tree_code", lambda root=launcher.REPO_ROOT: dict(code))
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.delenv("SLURM_JOB_END_TIME", raising=False)
    fake.snapshots = snaps
    return fake


@pytest.fixture(autouse=True)
def _runs_root(monkeypatch, tmp_path):
    """Logs into tmp. cls_paths reads CLS_RUNS once at import, so the test
    process needs RUNS_ROOT itself; the subprocesses get the variable."""
    import cls_paths
    root = tmp_path / "cls_runs"
    monkeypatch.setenv("CLS_RUNS", str(root))
    monkeypatch.setattr(cls_paths, "RUNS_ROOT", root)
    return root


@pytest.fixture(autouse=True)
def _writable_tmp(pm_root):
    yield
    for dirpath, _dirs, _files in os.walk(pm_root):
        os.chmod(dirpath, os.stat(dirpath).st_mode | stat.S_IWUSR)


@pytest.fixture
def ckpt(tmp_path) -> Path:
    p = tmp_path / "parent" / "navigate_final.pt"
    p.parent.mkdir()
    p.write_bytes(b"a checkpoint the fake driver only hashes")
    return p


def _tranche(tmp_path, runs, name="B7-test", profile="smoke-train") -> Path:
    p = tmp_path / f"{name}.yaml"
    p.write_text(yaml.safe_dump({"tranche": name, "profile": profile, "runs": runs}))
    return p


def _training(**kw) -> dict:
    args = ["--updates", "4", "--link_after", "2"] + kw.pop("extra", [])
    return {"training": TRAIN_ID, "smoke": True, "entry": FAKE_TRAINER, "args": args, **kw}


def _protocol(ckpt, **kw) -> dict:
    return {"pretraining": "T0-fake-noxi-s0@u0", "smoke": True, "driver": "fake",
            "profile": "smoke-worker", "checkpoint_path": str(ckpt), "schedules": [3],
            "n_arenas": 2, "protocol_seeds": [0, 1], "driver_args": ["--fake-seconds", "0.3"],
            **kw}


def _store_bytes() -> dict[str, bytes]:
    root = paths.root()
    return {str(p.relative_to(root)): p.read_bytes()
            for p in sorted(root.rglob("*")) if p.is_file()}


def _quiet(_line):
    pass


def _clean_tree(root=None):
    return {"sha": SHA, "branch": "test", "snapshot": None, "dirty": False}


_STUB = """\
VERSION = {version}


def plan_fields(run_id, *, checkpoint, pretraining, stream, protocol_seed, n_arenas,
                episodes, driver_args=()):
    config = {{"driver": "stub", "version": VERSION, "stream": stream,
              "protocol_seed": protocol_seed, "n_arenas": n_arenas, "schedule": episodes,
              "checkpoint": checkpoint, "pretraining": pretraining, "final": False}}
    return {{"config": config, "model": "fake", "method": "stub", "stream": stream,
            "protocol_seed": protocol_seed, "schedule": episodes, "n_arenas": n_arenas,
            "parent_checkpoint": checkpoint, "final": False}}
"""
STUB_MODULE = "pm_b7_stub_driver"


def _stub_code(tmp_path, monkeypatch, version: int, plan: bool = True,
               driver: str = "stub", models=None) -> Path:
    """A code directory that holds only a top-level driver module (not
    importable from the test process), registered as driver ``driver``."""
    d = tmp_path / f"code_v{version}{'' if plan else '_noplan'}"
    d.mkdir(exist_ok=True)
    body = _STUB.format(version=version) if plan else f"VERSION = {version}\n"
    (d / f"{STUB_MODULE}.py").write_text(body)
    monkeypatch.setitem(launcher.DRIVERS, driver, launcher.Driver(
        STUB_MODULE, models=models, smoke_only=models is None))
    return d


# ---------------------------------------------------------------------------
# Tranches and ids
# ---------------------------------------------------------------------------

def test_parse_seeds():
    assert launcher.parse_seeds("0-7") == list(range(8))
    assert launcher.parse_seeds([0, "3,5-6"]) == [0, 3, 5, 6]
    assert launcher.parse_seeds(9001) == [9001]
    with pytest.raises(launcher.LaunchError):
        launcher.parse_seeds("3-1")
    with pytest.raises(launcher.LaunchError):
        launcher.parse_seeds([1, 1])


def test_expand_gives_the_runbook_ids(ckpt):
    t = {"tranche": "T1-first", "profile": "worker", "runs": [
        {"pretraining": "T1-agenthash-noxi-s42@final", "checkpoint_path": str(ckpt),
         "schedules": [100, 200], "n_arenas": [30], "protocol_seeds": "0-1"},
        {"training": "T4-ictx-gru512-xi-s42", "profile": "train-ictx",
         "contract_kind": "ictx-train", "args": "--hidden_size 512 --seed 42"},
    ]}
    specs = launcher.expand(t)
    ids = [s.run_id for s in specs]
    assert ids == ["T1-agenthash-noxi-s42@final--30x100--p0",
                   "T1-agenthash-noxi-s42@final--30x100--p1",
                   "T1-agenthash-noxi-s42@final--30x200--p0",
                   "T1-agenthash-noxi-s42@final--30x200--p1",
                   "T4-ictx-gru512-xi-s42"]
    p0 = specs[0]
    assert (p0.kind, p0.shape, p0.stream, p0.module) == (
        "protocol", "protocol", 42, "analysis.paper_memory.protocol")
    assert p0.protocol_args() == [
        "--run-id", "T1-agenthash-noxi-s42@final--30x100--p0", "--checkpoint", str(ckpt),
        "--pretraining", "T1-agenthash-noxi-s42@final",
        "--stream", "42", "--protocol-seed", "0", "--n-arenas", "30", "--episodes", "100"]
    tr = specs[-1]
    assert (tr.kind, tr.shape, tr.entry, tr.args) == (
        "training", "training", "hopfield_nav.train_navigate",
        ("--hidden_size", "512", "--seed", "42"))


@pytest.mark.parametrize("over, match", [
    ({"pretraining": None}, "needs pretraining"),
    ({"pretraining": ""}, "needs pretraining"),
    ({"pretraining": "T0-fake-noxi-s0"}, "needs pretraining"),
    ({"checkpoint": None}, "absolute path"),
    ({"checkpoint": "rel/navigate_final.pt"}, "absolute path"),
])
def test_a_protocol_spec_without_its_pretraining_is_refused(ckpt, over, match):
    """B6 part B: protocol_args passes --pretraining and --checkpoint as given,
    and the driver refuses the string "None"; such a spec is never built."""
    (spec,) = launcher.expand({"tranche": "p", "profile": "smoke-worker",
                               "runs": [_protocol(ckpt, protocol_seeds=[0])]})
    args = spec.protocol_args()
    assert args[args.index("--pretraining") + 1] == "T0-fake-noxi-s0@u0"
    assert args[args.index("--checkpoint") + 1] == str(ckpt) and "None" not in args
    with pytest.raises(launcher.LaunchError, match=match):
        dataclasses.replace(spec, **over)
    # A training spec carries neither.
    launcher.RunSpec(run_id=RID, kind="smoke", shape="training", tranche="t",
                     profile="smoke-train")


def test_expand_smoke_method_grid_and_store_checkpoint(ckpt):
    t = {"tranche": "smoke-x", "profile": "smoke-worker", "runs": [
        {"pretraining": "T2-iw-pre-noxi-s42@16M", "model": "iw", "method": "ewc",
         "smoke": True, "driver": "fake", "schedules": [10], "n_arenas": 2,
         "protocol_seeds": [9001], "grid_points": {"07": ["--fake-seconds", "1"],
                                                   "08": []}},
    ]}
    specs = launcher.expand(t)
    # B5 round 5: family, method, then the parent's name.
    assert [s.run_id for s in specs] == [
        "smoke--T2-iw-ewc-pre-noxi-s42@16M--2x10--p9001--g07",
        "smoke--T2-iw-ewc-pre-noxi-s42@16M--2x10--p9001--g08"]
    assert specs[0].kind == "smoke" and specs[0].driver_args == ("--fake-seconds", "1")
    assert specs[0].pretraining == "T2-iw-pre-noxi-s42@16M"
    # Without checkpoint_path: the file of the label in the parent's save_dir
    # (<run>/ckpts when the store has no plan of it).
    assert specs[0].checkpoint == str(paths.run_dir("T2-iw-pre-noxi-s42") / "ckpts"
                                      / "navigate_s16M.pt")


def test_in_weights_runs_go_to_b11s_driver_with_its_method_tokens():
    """B7 round 16, addition B: an iw protocol run takes B11's driver by
    default, with B6's command line, and a PPO method token (ppo-naive,
    ppo-ewc) keeps its hyphen in the id's model part, between the family and
    the parent's name, where the adapter reads it (``learner_spec``)."""
    from analysis.paper_memory import inweights_adapter as iwa
    t = {"tranche": "T2-iw-test", "profile": "worker", "runs": [
        {"pretraining": "T2-iw-pre-noxi-s42@16M", "method": "ewc", "schedules": [200],
         "n_arenas": 10, "protocol_seeds": [3], "driver_args": ["--grid-config",
                                                                "C_ewc_lam100"]},
        {"pretraining": "T2-iw-pre-noxi-s42@16M", "method": "ppo-naive", "schedules": [200],
         "n_arenas": 10, "protocol_seeds": [0], "grid_points": {"07": []}},
    ]}
    specs = launcher.expand(t)
    assert [s.run_id for s in specs] == [
        "T2-iw-ewc-pre-noxi-s42@16M--10x200--p3",
        "T2-iw-ppo-naive-pre-noxi-s42@16M--10x200--p0--g07"]
    assert {(s.driver, s.module) for s in specs} == {
        ("iw", "analysis.paper_memory.inweights_adapter")}
    assert launcher.DRIVERS["iw"].module == iwa.__name__
    assert callable(getattr(iwa, launcher.PLAN_FUNCTION)) and callable(iwa.main)
    assert all(re.fullmatch(launcher.METHOD_RE, m) for m in iwa.PPO_TOKENS)
    assert specs[0].protocol_args()[-2:] == ["--grid-config", "C_ewc_lam100"]
    # The adapter's own split of the model part gives the token back.
    for s, token in zip(specs, ("ewc", "ppo-naive")):
        parts = store.parse_run_id(s.run_id).model.split("-")
        assert "-".join(parts[1:-1]) == token
    # B6's driver still refuses an in-weights model.
    with pytest.raises(launcher.LaunchError, match="runs \\['agenthash'\\], not 'iw'"):
        launcher.expand({**t, "runs": [dict(t["runs"][0], driver="agenthash")]})


@pytest.mark.parametrize("run, match", [
    ({"training": "T4-ictx-gru512-xi-s42", "args": ["--save_dir", "/x"]}, "launcher's"),
    ({"training": "T4-ictx-gru512-xi-s42", "args": ["--device=cuda"]}, "launcher's"),
    ({"training": "T4-ictx-gru512-xi-s42", "entry": "my.trainer"}, "paper training runs"),
    ({"training": "T4-ictx-gru512-xi-s42", "hidden": 512}, "unknown keys"),
    ({"training": "smoke--T4-ictx-gru512-xi-s42"}, "smoke: true adds it"),
    ({"training": "T4-ictx-gru512-xi-s42", "env": {"PM_ROOT": "/x"}},
     r"\['PM_ROOT'\] are not variables a tranche sets"),
    ({"training": "T4-ictx-gru512-xi-s42", "env": ["PYTORCH_CUDA_ALLOC_CONF=x"]},
     "env must map variable names to values"),
    ({"training": "T4-ictx-gru512-xi-s42", "env": {"PYTORCH_CUDA_ALLOC_CONF": True}},
     "must be a one-line string"),
    ({"training": "T4-ictx-gru512-xi-s42", "env": {"PYTORCH_CUDA_ALLOC_CONF": " "}},
     "must be a one-line string"),
    ({"training": "T4-ictx-gru512-xi-s42", "env": {"PYTORCH_CUDA_ALLOC_CONF": "a\nb"}},
     "must be a one-line string"),
    ({"pretraining": "T2-iw-pre-noxi-s42@final", "arm": "xi", "schedules": [10],
      "n_arenas": 10, "protocol_seeds": [0]}, "not the pretraining's arm"),
    ({"pretraining": "T2-iw-pre-noxi-s42@final", "model": "meta", "schedules": [10],
      "n_arenas": 10, "protocol_seeds": [0]}, "not the pretraining's model"),
    ({"pretraining": "T1-agenthash-noxi-s42@final", "method": "ewc", "schedules": [10],
      "n_arenas": 10, "protocol_seeds": [0]}, "no name after the family"),
    ({"pretraining": "T2-iw-pre-noxi-s42@u125", "smoke": True, "driver": "fake",
      "schedules": [10], "n_arenas": 10, "protocol_seeds": [0]},
     "neither final nor a step target"),
    ({"pretraining": "T1-agenthash-noxi-s42@final", "checkpoint_path": "rel/navigate_final.pt",
      "schedules": [10], "n_arenas": 10, "protocol_seeds": [0]}, "must be absolute"),
    # B7 round 16: single hyphens join a method's parts (ppo-naive); no other.
    ({"pretraining": "T2-iw-pre-noxi-s42@final", "method": "e--wc", "schedules": [10],
      "n_arenas": 10, "protocol_seeds": [0]}, "letters and digits"),
    ({"pretraining": "T2-iw-pre-noxi-s42@final", "method": "ppo-", "schedules": [10],
      "n_arenas": 10, "protocol_seeds": [0]}, "letters and digits"),
    ({"pretraining": "T2-iw-pre-noxi-s42@final", "method": "e_wc", "schedules": [10],
      "n_arenas": 10, "protocol_seeds": [0]}, "letters and digits"),
    ({"pretraining": "T2-iw-pre-noxi-s42@final", "method": "ewc", "driver": "agenthash",
      "schedules": [10], "n_arenas": 10, "protocol_seeds": [0]},
     r"driver 'agenthash' runs \['agenthash'\], not 'iw'"),
    ({"pretraining": "T2-iw-pre-noxi-s42@final", "driver": "fake", "schedules": [10],
      "n_arenas": 10, "protocol_seeds": [0]}, "smoke runs only"),
    ({"pretraining": "T1-agenthash-noxi-s42", "schedules": [10], "n_arenas": 10,
      "protocol_seeds": [0]}, "needs @<checkpoint>"),
])
def test_expand_refuses(run, match):
    with pytest.raises(launcher.LaunchError, match=match):
        launcher.expand({"tranche": "bad", "profile": "worker", "runs": [run]})


def test_expand_gives_meta_its_driver_and_refuses_a_family_with_none(monkeypatch):
    # B14 round 2 (S9) gave ictx a default driver and B17 gave meta one, so every
    # family has one now. The refusal is tested on meta with its entry removed.
    run = {"pretraining": "T3-meta-pre-noxi-s42@final", "schedules": [10],
           "n_arenas": 10, "protocol_seeds": [0]}
    spec = launcher.expand({"tranche": "m", "profile": "worker", "runs": [run]})[0]
    assert (spec.driver, spec.module) == ("meta", "analysis.paper_memory.meta")
    monkeypatch.delitem(launcher.DEFAULT_DRIVER, "meta")
    with pytest.raises(launcher.LaunchError, match="no protocol driver for model 'meta'"):
        launcher.expand({"tranche": "bad", "profile": "worker", "runs": [run]})


def test_expand_refuses_duplicates_and_mixed_worker_profiles(ckpt):
    run = _protocol(ckpt)
    with pytest.raises(launcher.LaunchError, match="appears twice"):
        launcher.expand({"tranche": "d", "runs": [run, run]})
    other = _protocol(ckpt, profile="worker", protocol_seeds=[5])
    with pytest.raises(launcher.LaunchError, match="one worker profile"):
        launcher.expand({"tranche": "d", "runs": [run, other]})


def test_profiles_match_their_runs(ckpt):
    spec = launcher.expand({"tranche": "p", "runs": [_protocol(ckpt, profile="worker")]})[0]
    with pytest.raises(launcher.LaunchError, match="not a smoke profile"):
        launcher.check_profile(spec)
    spec = launcher.expand({"tranche": "p", "profile": "smoke-worker",
                            "runs": [_training()]})[0]
    with pytest.raises(launcher.LaunchError, match="worker profile"):
        launcher.check_profile(spec)
    for p in launcher.PROFILES.values():
        assert p.source and p.time_min <= 360           # runbook §8.1: 6 h or less
        assert (p.role == "train") == (not p.requeue)    # links never requeue; workers do
        # The coordinator's decision (B7 round 2): no launcher profile asks for an
        # A100; link_start records the GPU each link got.
        assert p.gres == "gpu:1"


# ---------------------------------------------------------------------------
# pm plan
# ---------------------------------------------------------------------------

def test_plan_writes_manifests_and_queue_and_is_idempotent(tmp_path, ckpt):
    tp = _tranche(tmp_path, [_training(), _protocol(ckpt)])
    assert launcher.plan(tp, out=_quiet) == 0
    m = store.read_manifest(RID)
    assert (m["status"], m["kind"], m["config"]["updates"]) == ("planned", "smoke", 4)
    assert m["config"]["save_dir"] == str(paths.run_dir(RID) / "ckpts")
    assert m["config"]["pm_run_dir"] == str(paths.run_dir(RID))
    # smoke-train link 1: exit 13 min before the limit, resume every update.
    assert (m["config"]["exit_before_slurm_end_min"], m["config"]["resume_every"]) == (13.0, 1)
    spec = json.loads((launcher.trainings_dir() / f"{RID}.json").read_text())
    assert spec["entry"] == FAKE_TRAINER and spec["profile"] == "smoke-train"
    pids = ["smoke--T0-fake-noxi-s0@u0--2x3--p0", "smoke--T0-fake-noxi-s0@u0--2x3--p1"]
    for pid in pids:
        q = json.loads((launcher.todo_dir() / f"{pid}.json").read_text())
        assert q["module"] == "analysis.paper_memory.tests.fake_driver"
        assert q["config_hash"] == store.read_manifest(pid)["config_hash"]
        assert q["args"][:2] == ["--run-id", pid]
        assert store.read_manifest(pid)["config"]["pretraining"] == "T0-fake-noxi-s0@u0"
    before = _store_bytes()
    assert launcher.plan(tp, out=_quiet) == 0
    assert _store_bytes() == before


def test_plan_refuses_a_changed_config_and_writes_nothing(tmp_path, ckpt):
    assert launcher.plan(_tranche(tmp_path, [_training(), _protocol(ckpt)]), out=_quiet) == 0
    before = _store_bytes()
    lines = []
    changed = _tranche(tmp_path, [_training(extra=["--fail_at", "3"]), _protocol(ckpt)])
    assert launcher.plan(changed, out=lines.append) == 1
    assert "fail_at" in "\n".join(lines) and "nothing written" in lines[0]
    lines.clear()
    changed = _tranche(tmp_path, [_training(), _protocol(ckpt, driver_args=["--fake-seconds", "9"])])
    assert launcher.plan(changed, out=lines.append) == 1
    assert "config hash" in "\n".join(lines)
    # The same run in a second tranche is a different plan.
    other = _tranche(tmp_path, [_training()], name="B7-other")
    lines.clear()
    assert launcher.plan(other, out=lines.append) == 1
    assert "tranche" in "\n".join(lines)
    assert _store_bytes() == before


def test_a_contract_refusal_is_found_before_pm_plan_writes_anything(tmp_path):
    """Gate G1 (B7 round 15): plan_run's contract check refused the decode
    pretraining's 300-step smoke only while pm plan wrote, as a ContractError
    traceback; a tranche whose second run was refused there left its first
    run planned. pm plan now makes the check first and writes nothing."""
    tp = _tranche(tmp_path, [_training(), _training(training="T0-fake-noxi-s8",
                                                    contract_kind="iw-pretrain")])
    lines = []
    assert launcher.plan(tp, out=lines.append) == 1
    text = "\n".join(lines)
    assert "refused, nothing written" in lines[0]
    assert "smoke--T0-fake-noxi-s8: contract v1 check for iw-pretrain (noxi) failed" in text
    assert not store.manifest_path(RID).exists()
    assert not (launcher.trainings_dir() / f"{RID}.json").exists()


def test_a_protocol_runs_contract_refusal_is_found_before_writing(tmp_path, ckpt,
                                                                   monkeypatch):
    """The same check for a protocol run, on the contract kind its driver's
    plan_fields names."""
    code = _stub_code(tmp_path, monkeypatch, 9)
    mod = code / f"{STUB_MODULE}.py"
    body = mod.read_text()
    old = '"parent_checkpoint": checkpoint, "final": False}'
    assert body.count(old) == 1
    mod.write_text(body.replace(old, old[:-1] + ', "contract_kind": "iw-protocol"}'))
    tp = _tranche(tmp_path, [_protocol(ckpt, driver="stub", protocol_seeds=[0, 1])],
                  name="B7-stub-ck", profile="smoke-worker")
    lines = []
    assert launcher.plan(tp, code_dir=code, out=lines.append) == 1
    text = "\n".join(lines)
    assert "refused, nothing written" in lines[0]
    assert text.count("contract v1 check for iw-protocol (noxi) failed") == 2
    assert not paths.runs_dir().exists() or not any(paths.runs_dir().iterdir())


def test_a_refusal_while_pm_plan_writes_names_what_it_planned(tmp_path, monkeypatch):
    """A check of plan_run's that pm plan does not make first ends the plan
    with the runs it wrote listed, not a traceback."""
    tp = _tranche(tmp_path, [_training(), _training(training="T0-fake-noxi-s8")])
    real = store.plan_run

    def refuse_second(run_id, *a, **k):
        if run_id == "smoke--T0-fake-noxi-s8":
            raise store.StoreError(f"{run_id}: refused (test)")
        return real(run_id, *a, **k)

    monkeypatch.setattr(store, "plan_run", refuse_second)
    lines = []
    assert launcher.plan(tp, out=lines.append) == 1
    assert lines == [f"planned    {RID}",
                     "pm plan B7-test: refused smoke--T0-fake-noxi-s8 while writing, after 1 "
                     "runs were planned (listed above): smoke--T0-fake-noxi-s8: refused (test)"]
    assert store.read_manifest(RID)["status"] == "planned"


def test_plan_takes_train_navigates_own_config(tmp_path):
    """The real trainer's build_run, run by the launcher in a child process,
    gives the config train_navigate itself builds for that command line."""
    import hopfield_nav.train_navigate as tn
    from hopfield_nav.tests.golden_task_run import TASK_ARGS

    args = [a for a in TASK_ARGS]
    i = args.index("--device")
    del args[i:i + 2]
    args = ["--encoder_checkpoint", str(tmp_path / "enc.pt"), *args]
    tp = _tranche(tmp_path, [{"training": "T0-toy-noxi-s7", "smoke": True, "args": args}])
    assert launcher.plan(tp, out=_quiet) == 0
    rid = "smoke--T0-toy-noxi-s7"
    spec = launcher.spec_from_record(launcher.read_training_spec(rid))
    argv = launcher.fresh_argv(spec, launcher.PROFILES["smoke-train"])
    want = json.loads(json.dumps(asdict(tn.build_run(argv)[0])))
    m = store.read_manifest(rid)
    assert m["config"] == want
    assert m["config_hash"] == store.config_hash(asdict(tn.build_run(argv)[0]))


def test_plan_refuses_a_missing_checkpoint(tmp_path, ckpt):
    lines = []
    tp = _tranche(tmp_path, [_protocol(tmp_path / "nope.pt")])
    assert launcher.plan(tp, out=lines.append) == 1
    assert "does not exist" in "\n".join(lines)


def _paper_protocol_tranche(tmp_path, ckpt) -> Path:
    return _tranche(tmp_path, [{"pretraining": "T1-agenthash-noxi-s42@final",
                                "checkpoint_path": str(ckpt), "schedules": [100],
                                "n_arenas": 30, "protocol_seeds": [0]}],
                    name="T1-first", profile="worker")


def test_a_paper_protocol_run_needs_the_drivers_plan_fields(tmp_path, ckpt, monkeypatch):
    """A driver must say what config it will plan (plan_fields); a driver
    without it (here a stub module) gets no paper protocol run planned, and
    nothing is written."""
    code = _stub_code(tmp_path, monkeypatch, 1, plan=False, driver="agenthash",
                      models=("agenthash",))
    monkeypatch.setattr(launcher, "tree_code", _clean_tree)
    lines = []
    assert launcher.plan(_paper_protocol_tranche(tmp_path, ckpt), code_dir=code,
                         out=lines.append) == 1
    text = "\n".join(lines)
    assert f"the driver {STUB_MODULE} has no plan_fields" in text, text
    assert not paths.run_dir("T1-agenthash-noxi-s42@final--30x100--p0").exists()
    assert not launcher.todo_dir().exists() or not list(launcher.todo_dir().iterdir())


def test_plan_refuses_paper_runs_from_a_dirty_tree(tmp_path, ckpt, monkeypatch):
    """Item 6: a paper run's config is built by the code dir's code, so pm plan
    takes only committed code for paper kinds; smoke runs plan anyway."""
    monkeypatch.setattr(launcher, "tree_code", lambda root=None: dict(_clean_tree(), dirty=True))
    lines = []
    before = _store_bytes()
    assert launcher.plan(_paper_protocol_tranche(tmp_path, ckpt), out=lines.append) == 1
    assert "uncommitted changes" in "\n".join(lines) and "nothing written" in lines[0]
    assert _store_bytes() == before
    assert launcher.plan(_tranche(tmp_path, [_protocol(ckpt)]), out=_quiet) == 0


def test_protocol_runs_are_planned_by_the_code_dirs_driver_in_a_child(tmp_path, ckpt,
                                                                      monkeypatch):
    """Item 6: the plan comes from the code dir's driver, run in a child
    process; the module exists only in that directory."""
    code = _stub_code(tmp_path, monkeypatch, 7)
    tp = _tranche(tmp_path, [_protocol(ckpt, driver="stub", protocol_seeds=[0])],
                  name="B7-stub", profile="smoke-worker")
    assert launcher.plan(tp, code_dir=code, out=_quiet) == 0
    (rid,) = [s.run_id for s in launcher.expand(yaml.safe_load(tp.read_text()))]
    m = store.read_manifest(rid)
    assert m["config"]["version"] == 7 and m["config"]["driver"] == "stub"
    assert STUB_MODULE not in sys.modules
    # From the working tree, which has no such module, nothing is planned.
    lines = []
    tp2 = _tranche(tmp_path, [_protocol(ckpt, driver="stub", protocol_seeds=[1])],
                   name="B7-stub2", profile="smoke-worker")
    assert launcher.plan(tp2, out=lines.append) == 1
    assert f"cannot import the driver {STUB_MODULE}" in "\n".join(lines)


def test_aided_lifetimes_are_planned_only_after_their_decode_pretraining(tmp_path,
                                                                       monkeypatch):
    """B4/B5 round 9: an aided lifetimes training (ictx-aided-train) forks
    the complete decode pretraining its id names, and its config carries the
    sha256 of the navigate_final.pt that training recorded. pm plan refuses
    it, writing nothing, until that training is complete, and refuses a
    config that forks another file."""
    contract.install()
    monkeypatch.setattr(launcher, "tree_code", _clean_tree)
    tp = _tranche(tmp_path, [{"training": AIDED_ID, "contract_kind": "ictx-aided-train",
                              "args": ["--updates", "4"]}],
                  name="T4-aided", profile="train-ictx")
    built = {}

    def build(entry, argv, code_dir):
        return dict(built["cfg"], save_dir=argv[argv.index("--save_dir") + 1])

    monkeypatch.setattr(launcher, "build_training_config", build)
    for state in (None, "running"):
        if state:
            make_dpre(status=state)
        lines, before = [], _store_bytes()
        assert launcher.plan(tp, out=lines.append) == 1
        text = "\n".join(lines)
        assert f"forks the decode pretraining {DPRE_ID}, which is " \
               f"{state or 'not in the store'}" in text, text
        assert "once" in text and _store_bytes() == before
    store.set_status(DPRE_ID, "complete", env_steps=0)
    final = paths.run_dir(DPRE_ID) / "ckpts" / "navigate_final.pt"
    built["cfg"] = aided_config(43)                    # forks the stand-in file instead
    lines, before = [], _store_bytes()
    assert launcher.plan(tp, out=lines.append) == 1
    assert f"the navigate_final.pt that {DPRE_ID} recorded" in "\n".join(lines)
    assert _store_bytes() == before
    built["cfg"] = aided_config(43, parent=final)
    assert launcher.plan(tp, out=_quiet) == 0
    m = store.read_manifest(AIDED_ID)
    assert m["status"] == "planned" and m["contract"]["kind"] == "ictx-aided-train"
    assert m["config"]["decode_pretrain_parent_sha256"] == contract.file_sha256(final)


def test_t1_update_labels_read_navigate_u(monkeypatch):
    """B5 round 6: in thread T1, @u<N> is navigate_u<N>.pt in the save_dir
    the registered training's manifest names."""
    real = store.read_manifest
    sd = "/orcd/pool/003/jackking/cls_runs/agent_ckpts/navigate_embw_E4a95m2p_gseh_s42"

    def read(run):
        return {"config": {"save_dir": sd}} if str(run) == "T1-agenthash-noxi-s42" else real(run)

    monkeypatch.setattr(launcher.store, "read_manifest", read)
    (spec,) = launcher.expand({"tranche": "T1-curve", "profile": "worker", "runs": [
        {"pretraining": "T1-agenthash-noxi-s42@u500", "schedules": [100], "n_arenas": 10,
         "protocol_seeds": [0]}]})
    assert spec.run_id == "T1-agenthash-noxi-s42@u500--10x100--p0"
    assert spec.checkpoint == f"{sd}/navigate_u500.pt"


def test_the_default_checkpoint_is_in_the_parents_save_dir(monkeypatch):
    real = store.read_manifest

    def read(run):
        if str(run) == "T2-iw-pre-noxi-s42":
            return {"config": {"save_dir": "/pm/runs/T2-iw-pre-noxi-s42/elsewhere"}}
        return real(run)

    monkeypatch.setattr(launcher.store, "read_manifest", read)
    (spec,) = launcher.expand({"tranche": "smoke-y", "profile": "smoke-worker", "runs": [
        {"pretraining": "T2-iw-pre-noxi-s42@final", "smoke": True, "driver": "fake",
         "schedules": [10], "n_arenas": 2, "protocol_seeds": [0]}]})
    assert spec.checkpoint == "/pm/runs/T2-iw-pre-noxi-s42/elsewhere/navigate_final.pt"


# ---------------------------------------------------------------------------
# Queue claims
# ---------------------------------------------------------------------------

def _race(todo: str, mine: str, names: list[str], go, q) -> None:
    go.wait()
    won = [n for n in names
           if launcher.claim_file(Path(todo) / n, Path(mine) / n)]
    q.put(won)


def test_two_workers_racing_on_the_same_files_never_share_one(tmp_path):
    todo = tmp_path / "todo"
    a, b = tmp_path / "a", tmp_path / "b"
    for d in (todo, a, b):
        d.mkdir()
    names = [f"run{i:03d}.json" for i in range(200)]
    for n in names:
        (todo / n).write_text("{}")
    ctx = mp.get_context("fork")
    go, q = ctx.Event(), ctx.Queue()
    procs = [ctx.Process(target=_race, args=(str(todo), str(d), names, go, q)) for d in (a, b)]
    for p in procs:
        p.start()
    go.set()
    won = [q.get(timeout=60), q.get(timeout=60)]
    for p in procs:
        p.join(timeout=60)
    assert not set(won[0]) & set(won[1])
    assert sorted(won[0] + won[1]) == names
    assert sorted(p.name for p in a.iterdir()) == sorted(won[0]) or \
        sorted(p.name for p in b.iterdir()) == sorted(won[0])
    assert not list(todo.iterdir())


def _plan_protocol(tmp_path, ckpt, name="B7-q", **kw) -> list[str]:
    tp = _tranche(tmp_path, [_protocol(ckpt, **kw)], name=name, profile="smoke-worker")
    assert launcher.plan(tp, out=_quiet) == 0
    return [s.run_id for s in launcher.expand(yaml.safe_load(tp.read_text()))]


def test_dead_and_requeued_claims_go_back_to_todo(tmp_path, ckpt, slurm):
    ids = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0, 1, 2, 3])
    slurm.jobs.update({"222": ("pm-worker-B7-q-2", "RUNNING"),
                       "333": ("pm-worker-B7-q-3", "PENDING")})
    held = {"111": ids[0], "222": ids[1], "333": ids[2], "999": ids[3]}
    for job, rid in held.items():
        d = launcher.claimed_dir(job)
        d.mkdir(parents=True)
        os.rename(launcher.todo_dir() / f"{rid}.json", d / f"{rid}.json")
    store.set_status(ids[0], "running", job="111")          # its worker died mid-run
    back = launcher.return_dead_claims("999", out=_quiet)
    # 111 has ended, 333 is pending again after a requeue, 999 is this job's
    # own earlier start; 222 still runs its claim.
    assert sorted(back) == sorted([ids[0], ids[2], ids[3]])
    assert (launcher.claimed_dir("222") / f"{ids[1]}.json").exists()
    for rid in back:
        assert (launcher.todo_dir() / f"{rid}.json").exists()
    m = store.read_manifest(ids[0])
    assert m["status"] == "killed" and "111" in m["reason"]
    rec = json.loads((launcher.todo_dir() / f"{ids[0]}.json").read_text())
    assert rec["history"][-1]["event"] == "returned"
    assert not launcher.claimed_dir("111").exists()


def test_claims_stay_when_squeue_cannot_answer(tmp_path, ckpt, slurm):
    ids = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0, 1])
    for job, rid in (("111", ids[0]), ("112", ids[1])):
        d = launcher.claimed_dir(job)
        d.mkdir(parents=True)
        os.rename(launcher.todo_dir() / f"{rid}.json", d / f"{rid}.json")
    slurm.fail_squeue = True
    assert launcher.return_dead_claims("999", out=_quiet) == []
    assert (launcher.claimed_dir("111") / f"{ids[0]}.json").exists()
    assert (launcher.claimed_dir("112") / f"{ids[1]}.json").exists()


def _claim(job: str, rid: str, age_s: float = 0.0) -> Path:
    d = launcher.claimed_dir(job)
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{rid}.json"
    os.rename(launcher.todo_dir() / f"{rid}.json", f)
    if age_s:
        t = time.time() - age_s
        os.utime(f, (t, t))
        os.utime(d, (t, t))
    return f


def test_a_launch_never_steals_a_live_workers_claim(tmp_path, ckpt, slurm):
    """Item 1, the review's reproduction: pm launch staged its returns in
    claimed/launcher-<host>-<pid>/ and left it; the next return sent that
    name to squeue, the real squeue failed the whole call, and the failure
    read as "every job ended", so RUNNING job 222's claim went back to todo."""
    ids = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0, 1, 2], name="B7-steal")
    slurm.jobs["222"] = ("pm-worker-B7-steal-1", "RUNNING")
    held = _claim("222", ids[0])
    _claim("launcher-oldhost-1", ids[1], age_s=2 * launcher.STAGING_STALE_S)
    fresh = _claim("local-somehost-5", ids[2])
    tp = tmp_path / "B7-steal.yaml"
    for _ in range(2):
        rc, lines = _launch(tp, k=1)
        assert rc == 0
        assert held.exists(), lines
        assert sorted(d.name for d in launcher.claimed_dir().iterdir()) == [
            "222", "local-somehost-5"]
    assert (launcher.todo_dir() / f"{ids[1]}.json").exists()      # an idle staging dir
    assert fresh.exists()                                        # a fresh local one
    assert slurm.squeue_ids() and all(j.isdigit() for ids_ in slurm.squeue_ids()
                                      for j in ids_)


def test_job_states_never_reads_an_error_as_ended(slurm):
    slurm.jobs.update({"222": ("w", "RUNNING"), "333": ("w", "PENDING")})
    assert launcher.job_states(["111", "222", "333", "launcher-x-1"]) == {
        "222": "RUNNING", "333": "PENDING"}
    assert launcher.job_states(["111"]) == {}                  # one unknown id: ended
    assert launcher.job_states(["111", "112"]) == {}            # several: rc 0, no lines
    slurm.fail_multi = 1                                         # a transient error
    assert launcher.job_states(["111", "222"]) == {"222": "RUNNING"}
    slurm.fail_squeue = True
    assert launcher.job_states(["111", "222"]) == {"111": launcher.UNKNOWN_STATE,
                                                  "222": launcher.UNKNOWN_STATE}
    assert all(launcher.holding(s) for s in launcher.job_states(["111"]).values())


def test_move_claim_never_recreates_a_file_another_process_took(tmp_path):
    """Item 2: a claim file is moved to a private name before it is written,
    so a file another process took (returned) is not written back."""
    mine = tmp_path / "claimed" / "7001"
    mine.mkdir(parents=True)
    todo, done = tmp_path / "todo", tmp_path / "done"
    todo.mkdir()
    f = mine / "r.json"
    f.write_text('{"run_id": "r"}')
    os.rename(f, todo / "r.json")                        # another process returned it
    assert launcher.move_claim(f, {"run_id": "r", "x": 1}, done / "r.json") is False
    assert not f.exists() and not (done / "r.json").exists()
    assert json.loads((todo / "r.json").read_text()) == {"run_id": "r"}
    f.write_text('{"run_id": "r"}')                     # todo already holds the run
    assert launcher.move_claim(f, {"run_id": "r", "x": 2}, todo / "r.json") is False
    assert json.loads(f.read_text()) == {"run_id": "r"}
    assert json.loads((todo / "r.json").read_text()) == {"run_id": "r"}
    assert launcher.move_claim(f, {"run_id": "r", "x": 3}, f) is True
    assert json.loads(f.read_text())["x"] == 3 and sorted(os.listdir(mine)) == ["r.json"]


# ---------------------------------------------------------------------------
# The maintenance window
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("now, time_min, min_min, want", [
    (datetime(2026, 12, 14, 12, 0), 330, 60, ("unchanged", 330, None)),
    (datetime(2026, 12, 14, 17, 30), 330, 60, ("unchanged", 330, None)),  # ends 23:45 with slack
    (datetime(2026, 12, 14, 18, 0), 330, 60, ("shortened", 315, None)),   # 00:15 with slack
    (datetime(2026, 12, 14, 20, 0), 330, 60, ("shortened", 195, None)),
    (datetime(2026, 12, 14, 23, 30), 330, 60, ("held", 330, datetime(2026, 12, 15, 21, 0))),
    (datetime(2026, 12, 15, 3, 0), 330, 60, ("held", 330, datetime(2026, 12, 15, 21, 0))),
    (datetime(2026, 12, 15, 21, 0), 330, 60, ("unchanged", 330, None)),
    (datetime(2026, 12, 14, 22, 0), 240, 45, ("shortened", 75, None)),
    (datetime(2026, 12, 14, 23, 0), 240, 45, ("held", 240, datetime(2026, 12, 15, 21, 0))),
    # Round 12: submitted during the window, its last START_SLACK included, a
    # job waits for its end (before, 20:30 + 45 min read as "after the window").
    (datetime(2026, 12, 15, 20, 30), 330, 60, ("held", 330, datetime(2026, 12, 15, 21, 0))),
    (datetime(2026, 12, 15, 20, 59), 240, 45, ("held", 240, datetime(2026, 12, 15, 21, 0))),
    (datetime(2026, 12, 15, 0, 0), 15, 10, ("held", 15, datetime(2026, 12, 15, 21, 0))),
])
def test_fit_window(now, time_min, min_min, want):
    f = launcher.fit_window(time_min, min_min, now=now)
    assert (f.action, f.time_min, f.begin) == want


def test_fit_window_with_a_begin_already_set():
    f = launcher.fit_window(330, 60, now=datetime(2026, 12, 14, 10, 0),
                            begin=datetime(2026, 12, 14, 20, 0))
    assert (f.action, f.time_min) == ("shortened", 240)


# ---------------------------------------------------------------------------
# Chains
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("args, want", [
    ((0, False, True, "complete", "complete", False), "training_done"),
    ((0, True, False, "running", "link_done", True), "link_done"),
    ((1, False, False, "failed", "failed", True), "code_error"),
    ((1, False, False, "killed", "killed", True), "killed"),
    ((0, True, False, "running", "link_done", False), "unclear"),     # no resume file
    ((0, True, False, "running", "running", True), "unclear"),        # heartbeat not link_done
    ((-15, False, False, "running", "running", True), "unclear"),     # Slurm time limit
    ((1, False, False, "running", "running", True), "unclear"),       # refused before start
])
def test_classify_link_end(args, want):
    assert launcher.classify_link_end(*args) == want


def _launch(tp, **kw):
    lines = []
    rc = launcher.launch(str(tp), smoke=True, out=lines.append, **kw)
    return rc, lines


def _link(slurm, monkeypatch, batch_id, finishing: bool = False) -> int:
    """Run RID's newest pending link as its Slurm job would: the job turns
    RUNNING, runs ``pm worker --link`` and is gone afterwards, or, with
    ``finishing``, stays listed as COMPLETING. With no pending link it runs as
    a job submitted by hand. ``slurm.last`` is its job id."""
    name = f"pm-{RID}"
    pending = [j for j, (n, st) in slurm.jobs.items() if n == name and st == "PENDING"]
    if pending:
        job = pending[-1]
        slurm.jobs[job] = (name, "RUNNING")
    else:
        job = str(9000 + len(slurm.calls))
    slurm.last = job
    monkeypatch.setenv("SLURM_JOB_ID", job)
    store.TrainingHook._by_dir.clear()
    try:
        return launcher.run_link(RID, batch_id, out=_quiet)
    finally:
        monkeypatch.delenv("SLURM_JOB_ID")
        if finishing and job in slurm.jobs:
            slurm.jobs[job] = (name, "COMPLETING")
        else:
            slurm.jobs.pop(job, None)


def _heartbeat_state() -> str | None:
    return launcher._heartbeat(RID).get("state")


def _only_batch() -> str:
    (b,) = sorted(launcher.batches_dir().glob("*.json"))
    return b.stem


def test_a_chain_resumes_on_link_done_and_stops_at_training_done(tmp_path, slurm,
                                                                monkeypatch):
    monkeypatch.setattr(launcher, "_gpu_name", lambda: "NVIDIA A100 80GB PCIe")
    tp = _tranche(tmp_path, [_training()])
    assert launcher.plan(tp, out=_quiet) == 0
    rc, lines = _launch(tp)
    assert rc == 0 and slurm.snapshots and len(slurm.sbatches()) == 1
    args, script = slurm.sbatches()[0]
    assert f"--job-name=pm-{RID}" in args and "--no-requeue" in args and "--gres=gpu:1" in args
    assert "--partition=ou_bcs_normal,pi_fiete" in args and "--time=0:15:00" in args
    batch = _only_batch()
    assert f"scripts/pm worker --link {RID} --batch {batch}" in script
    assert f"PM_ROOT={paths.root()}" in script
    assert store.read_manifest(RID)["code"]["sha"] == SHA

    # Link 1's job is still finishing when link 2 starts (cluster job
    # 31422540 was refused for this before the fix).
    assert _link(slurm, monkeypatch, batch, finishing=True) == 0
    job1 = slurm.last
    ev = launcher.chain_events(RID)
    start = [e for e in ev if e["event"] == "trainer_start"][-1]
    assert start["mode"] == "fresh" and "--continue_from" not in start["argv"]
    assert "--exit_before_slurm_end_min" in start["argv"]
    assert start["argv"][start["argv"].index("--exit_before_slurm_end_min") + 1] == "13"
    assert [e for e in ev if e["event"] == "link_end"][-1]["outcome"] == "link_done"
    assert len(slurm.sbatches()) == 2                       # link 2 submitted by link 1
    assert f"--dependency=afterany:{job1}" in slurm.sbatches()[1][0]
    assert slurm.jobs[job1][1] == "COMPLETING"
    assert launcher.resume_path(RID).exists()
    assert store.read_manifest(RID)["status"] == "running"
    assert job1 == "5001"
    assert os.readlink(paths.run_dir(RID) / "log") == str(launcher.slurm_log(job1))

    assert _link(slurm, monkeypatch, batch) == 0
    job2 = slurm.last
    ev = launcher.chain_events(RID)
    start = [e for e in ev if e["event"] == "trainer_start"][-1]
    assert start["mode"] == "continue"
    i = start["argv"].index("--continue_from")
    assert start["argv"][i + 1] == str(paths.run_dir(RID) / "ckpts" / "resume" / "latest.pt")
    assert start["argv"][start["argv"].index("--exit_before_slurm_end_min") + 1] == "7"
    assert [e for e in ev if e["event"] == "link_end"][-1]["outcome"] == "training_done"
    assert len(slurm.sbatches()) == 2                       # nothing after TRAINING_DONE
    starts = [e for e in ev if e["event"] == "link_start"]
    assert [(e["job"], e["gpu"], e["host"], e["code"]) for e in starts] == [
        (job1, "NVIDIA A100 80GB PCIe", socket.gethostname(), SHA),
        (job2, "NVIDIA A100 80GB PCIe", socket.gethostname(), SHA)]
    m = store.read_manifest(RID)
    assert job2 == "5002"
    assert m["status"] == "complete" and m["slurm_jobs"] == [job1, job2]
    assert os.readlink(paths.run_dir(RID) / "log") == str(launcher.slurm_log(job2))

    # Launching again submits nothing, and a stray link runs nothing.
    rc, lines = _launch(tp)
    assert len(slurm.sbatches()) == 2 and any("complete (TRAINING_DONE)" in ln for ln in lines)
    assert _link(slurm, monkeypatch, batch) == 0
    assert launcher.links_run(RID) == 2


def test_a_code_error_stops_the_chain(tmp_path, slurm, monkeypatch):
    tp = _tranche(tmp_path, [_training(extra=["--fail_at", "1"])])
    assert launcher.plan(tp, out=_quiet) == 0
    _launch(tp)
    assert _link(slurm, monkeypatch, _only_batch()) != 0
    assert [e for e in launcher.chain_events(RID)
            if e["event"] == "link_end"][-1]["outcome"] == "code_error"
    assert len(slurm.sbatches()) == 1
    assert store.read_manifest(RID)["status"] == "failed"
    rc, lines = _launch(tp)
    assert len(slurm.sbatches()) == 1
    assert any("never continues a failed or killed training by itself" in ln
               and f"pm resume {RID}" in ln for ln in lines)


def test_a_second_link_job_for_a_live_run_does_not_start(tmp_path, slurm, monkeypatch):
    tp = _tranche(tmp_path, [_training()])
    assert launcher.plan(tp, out=_quiet) == 0
    _launch(tp)
    (live,) = list(slurm.jobs)
    slurm.jobs[live] = (f"pm-{RID}", "RUNNING")             # link 1 holds the run
    assert _link(slurm, monkeypatch, _only_batch()) == 3     # a hand-submitted duplicate
    assert launcher.links_run(RID) == 0
    assert store.read_manifest(RID)["status"] == "planned"
    end = [e for e in launcher.chain_events(RID) if e["event"] == "link_end"][-1]
    assert end["outcome"] == "refused" and live in end["note"]


def test_a_link_refuses_a_run_that_ran_other_code(tmp_path, slurm, monkeypatch):
    """Item 4: a link runs only the code its run ran."""
    tp = _tranche(tmp_path, [_training()])
    assert launcher.plan(tp, out=_quiet) == 0
    store.record_code(RID, {"sha": "f" * 40, "snapshot": "/elsewhere"})
    rc, lines = _launch(tp)
    assert slurm.sbatches() == [] and any("it ran code" in ln for ln in lines)
    assert _link(slurm, monkeypatch, _only_batch()) == 5        # a hand submission
    assert launcher.links_run(RID) == 0 and store.read_manifest(RID)["status"] == "planned"
    end = [e for e in launcher.chain_events(RID) if e["event"] == "link_end"][-1]
    assert end["outcome"] == "refused" and end["rc"] == 5 and "f" * 40 in end["note"]


def test_a_failed_submit_leaves_the_code_unrecorded(tmp_path, slurm, monkeypatch):
    """Item 10: the code is recorded after a successful submit; a link that
    starts with none recorded records its batch's."""
    tp = _tranche(tmp_path, [_training()])
    assert launcher.plan(tp, out=_quiet) == 0
    with monkeypatch.context() as m:
        m.setattr(launcher, "sbatch", lambda *a, **k: (_ for _ in ()).throw(
            launcher.LaunchError("sbatch refused: test")))
        rc, lines = _launch(tp)
    assert any(ln.startswith("refuse") and "sbatch refused" in ln for ln in lines)
    assert store.read_manifest(RID)["code"]["sha"] is None
    assert _link(slurm, monkeypatch, _only_batch()) == 0
    assert store.read_manifest(RID)["code"]["sha"] == SHA


def test_a_timed_out_sbatch_that_slurm_took_is_not_submitted_again(slurm):
    """Item 5: the client timed out, but Slurm took the job; squeue shows it,
    so it is not submitted twice."""
    slurm.accept_then_timeout = 1
    args = ["--job-name=pm-T4-ictx-gru512-xi-s42"]
    assert launcher.sbatch(args, "#!/bin/bash\n", sleep=lambda s: None) == "5001"
    assert len(slurm.sbatches()) == 1 and list(slurm.jobs) == ["5001"]


def test_of_two_links_of_one_run_the_lower_job_proceeds(tmp_path, slurm, monkeypatch):
    """Item 5's tie-break: a retried sbatch that Slurm took twice (squeue did
    not answer) gives two links; the lower job id runs, the other refuses."""
    tp = _tranche(tmp_path, [_training()])
    assert launcher.plan(tp, out=_quiet) == 0
    _launch(tp)
    slurm.jobs["5002"] = (f"pm-{RID}", "PENDING")        # the duplicate
    assert _link(slurm, monkeypatch, _only_batch()) == 3   # 5002 starts first: refused
    end = [e for e in launcher.chain_events(RID) if e["event"] == "link_end"][-1]
    assert end["job"] == "5002" and "5001" in end["note"]
    assert _link(slurm, monkeypatch, _only_batch()) == 0   # 5001
    assert launcher.links_run(RID) == 1
    # A link that started the trainer holds the run against a lower job id.
    launcher.chain_event(RID, "trainer_start", job="6000", link=2, mode="continue", argv=[])
    jobs = [("6000", f"pm-{RID}", "RUNNING"), ("5999", f"pm-{RID}", "PENDING"),
            ("6001", f"pm-{RID}", "PENDING"), ("5000", "pm-other", "RUNNING")]
    assert launcher.link_holders(RID, "5999", jobs) == ["6000"]
    assert launcher.link_holders(RID, "6001", jobs) == ["6000", "5999"]


def test_a_torn_chain_line_is_skipped_and_reported(tmp_path, slurm, capsys):
    """Item 8: a torn line never stops a chain or pm launch."""
    tp = _tranche(tmp_path, [_training()])
    assert launcher.plan(tp, out=_quiet) == 0
    launcher.chain_event(RID, "rerun", reason="test", was="failed", was_reason=None)
    with open(launcher.chain_path(RID), "ab") as f:
        f.write(b'{"time": "2026-12-02T10:00:00", "event": "link_st')
    rc, lines = _launch(tp)
    assert rc == 0 and len(slurm.sbatches()) == 1
    ev = launcher.chain_events(RID)
    assert [e["event"] for e in ev] == ["rerun", "submitted"]
    assert "skipping torn line 2" in capsys.readouterr().err


def test_a_failed_training_continues_only_after_pm_resume(tmp_path, slurm, monkeypatch):
    """Round 8: the launcher never continues a failed training by itself;
    after `pm resume` (store.mark_resume) pm launch submits its next link,
    which continues from the resume file and consumes the mark."""
    tp = _tranche(tmp_path, [_training(extra=["--transient_fail_at", "3"])])
    assert launcher.plan(tp, out=_quiet) == 0
    _launch(tp)
    batch = _only_batch()
    assert _link(slurm, monkeypatch, batch) == 0             # u1-u2, LINK_DONE
    assert _link(slurm, monkeypatch, batch) != 0             # u3 fails
    m = store.read_manifest(RID)
    assert m["status"] == "failed" and launcher.resume_path(RID).exists()
    n = len(slurm.sbatches())
    rc, lines = _launch(tp)
    assert len(slurm.sbatches()) == n and any(f"pm resume {RID}" in ln for ln in lines)
    assert _link(slurm, monkeypatch, batch) == 3             # a stray link: refused
    end = [e for e in launcher.chain_events(RID) if e["event"] == "link_end"][-1]
    assert end["outcome"] == "refused" and "pm resume" in end["note"]
    assert store.read_manifest(RID)["status"] == "failed"
    store.mark_resume(RID, "the failure was transient (test)")
    assert launcher.resume_mark(RID)["reason"] == "the failure was transient (test)"
    rc, lines = _launch(tp)
    assert len(slurm.sbatches()) == n + 1, lines
    sub = [e for e in launcher.chain_events(RID) if e["event"] == "submitted"][-1]
    assert sub["reason"].startswith("pm resume after failed") and "transient" in sub["reason"]
    assert _link(slurm, monkeypatch, batch) == 0             # continues: u3, u4
    ev = launcher.chain_events(RID)
    start = [e for e in ev if e["event"] == "trainer_start"][-1]
    assert start["mode"] == "continue" and start["resume_mark"]["reason"] == \
        "the failure was transient (test)"
    assert ev[-1]["outcome"] == "training_done"
    m = store.read_manifest(RID)
    assert m["status"] == "complete"
    assert [h["resume"]["reason"] for h in m["history"] if h.get("resume")] == [
        "the failure was transient (test)"]
    assert launcher.resume_mark(RID) is None


def test_a_fresh_rerun_starts_a_training_over(tmp_path, slurm, monkeypatch):
    """B4/B5 rounds 9 and 10: `pm plan --rerun RUN --fresh --reason TEXT`
    plans a failed training again with its resume point set aside and its
    recorded checkpoints retired; the next link starts fresh into a ckpts/
    that holds checkpoints."""
    tp = _tranche(tmp_path, [_training(extra=["--transient_fail_at", "3"])])
    assert launcher.plan(tp, out=_quiet) == 0
    _launch(tp)
    batch = _only_batch()
    assert _link(slurm, monkeypatch, batch) == 0             # u1-u2, LINK_DONE
    d = paths.run_dir(RID)
    step = d / "ckpts" / "navigate_s500K.pt"                 # a step target it crossed
    step.write_bytes(b"step target (test)")
    store.record_checkpoint(d, step, update=2)
    assert _link(slurm, monkeypatch, batch) != 0             # u3 fails
    assert store.read_manifest(RID)["status"] == "failed"
    resume = launcher.resume_path(RID)
    assert resume.exists()
    with pytest.raises(launcher.LaunchError, match="reason"):
        launcher.rerun(RID, " ", fresh=True)
    launcher.rerun(RID, "bad initialisation (test)", fresh=True, out=_quiet)
    m = store.read_manifest(RID)
    assert m["status"] == "planned" and not resume.exists()
    entry = m["history"][-1]
    assert entry["reason"] == ("set aside for a fresh start; its recorded checkpoints "
                               "['navigate_s500K.pt'] are retired: bad initialisation (test)")
    assert entry["retired_checkpoints"] == ["navigate_s500K.pt"]
    assert [c["name"] for c in m["retired_checkpoints"]] == ["navigate_s500K.pt"]
    assert "navigate_s500K.pt" not in (m.get("checkpoints") or {})
    # Round 11: the retired file is renamed aside, never deleted.
    kept = Path(m["retired_checkpoints"][-1]["retired_path"])
    assert not step.exists() and kept.read_bytes() == b"step target (test)"
    assert kept.name.startswith("navigate_s500K.pt.retired.")
    (moved,) = entry["set_aside"]
    assert moved["from"] == str(resume.parent)
    assert Path(moved["to"]).name.startswith("resume.set_aside.")
    assert (Path(moved["to"]) / "latest.pt").exists()        # renamed, not deleted
    ev = launcher.chain_events(RID)[-1]
    assert ev["event"] == "rerun" and ev["fresh"] is True and ev["set_aside"] == [moved]
    assert launcher.fresh_start(m) == {"kind": "set_aside", "time": entry["time"],
                                       "reason": entry["reason"]}
    rc, lines = _launch(tp)
    sub = [e for e in launcher.chain_events(RID) if e["event"] == "submitted"][-1]
    assert sub["reason"].startswith("fresh start the store set up (set aside for a fresh ")
    assert "bad initialisation" in sub["reason"]
    # Round 11: the store refuses a continuation until a start follows the
    # set-aside (FreshStartRequired); the link starts fresh although the
    # set-aside resume directory is there.
    assert (Path(moved["to"]) / "latest.pt").exists()
    assert _link(slurm, monkeypatch, batch) == 0             # fresh: u1-u2, LINK_DONE
    start = [e for e in launcher.chain_events(RID) if e["event"] == "trainer_start"][-1]
    assert start["mode"] == "fresh" and "--continue_from" not in start["argv"]
    assert "bad initialisation" in start["fresh_start"]["reason"]
    m = store.read_manifest(RID)
    assert m["status"] == "running" and launcher.fresh_start(m) is None
    (again,) = [h for h in m["history"] if "started again from update 0" in str(h["reason"])]
    assert again["status"] == "running" and "retired" not in again["reason"]
    assert [c["name"] for c in m["retired_checkpoints"]] == ["navigate_s500K.pt"]
    assert _link(slurm, monkeypatch, batch) == 0             # continues: u3, u4
    assert launcher.chain_events(RID)[-1]["outcome"] == "training_done"
    assert store.read_manifest(RID)["status"] == "complete"


def test_a_plain_rerun_without_a_resume_file_names_the_fresh_route(tmp_path, slurm,
                                                                   monkeypatch):
    """Planned again without --fresh, a training whose ckpts/ holds
    checkpoints but no resume file is not started fresh: pm launch and a
    stray link both refuse and name `pm plan --rerun RUN --fresh`."""
    tp = _tranche(tmp_path, [_training(extra=["--fail_at", "1"])])
    assert launcher.plan(tp, out=_quiet) == 0
    _launch(tp)
    batch = _only_batch()
    assert _link(slurm, monkeypatch, batch) != 0             # fails at u1, no resume file
    (paths.run_dir(RID) / "ckpts" / "navigate_s500K.pt").write_bytes(b"old (test)")
    launcher.rerun(RID, "node lost (test)", out=_quiet)
    assert store.read_manifest(RID)["status"] == "planned"
    n = len(slurm.sbatches())
    rc, lines = _launch(tp)
    assert len(slurm.sbatches()) == n
    assert any(f"pm plan --rerun {RID} --fresh" in ln for ln in lines), lines
    assert _link(slurm, monkeypatch, batch) == 4             # a stray link: refused
    end = launcher.chain_events(RID)[-1]
    assert end["outcome"] == "refused" and "--fresh" in end["note"]
    # The run is planned already; --fresh records the decision on it.
    launcher.rerun(RID, "start over (test)", fresh=True, out=_quiet)
    m = store.read_manifest(RID)
    assert m["status"] == "planned" and m["history"][-1]["set_aside"] == []
    assert m["history"][-1]["reason"] == ("a fresh start: no resume point to set aside: "
                                          "start over (test)")
    rc, lines = _launch(tp)
    assert len(slurm.sbatches()) == n + 1, lines
    sub = [e for e in launcher.chain_events(RID) if e["event"] == "submitted"][-1]
    assert sub["reason"] == ("fresh start the store set up (a fresh start: no resume point "
                             "to set aside: start over (test))")


def test_a_replan_that_retired_the_checkpoints_starts_fresh(tmp_path, slurm, monkeypatch):
    """Round 10 review, item 2: a training whose first link recorded a step
    target before its first resume point, planned again without --fresh, has
    its recorded checkpoints retired by the store at the re-plan. Round 11
    renames them aside, so only a file the store never recorded can be left
    in ckpts/; the launcher defers to the store and starts the next link
    fresh over it."""
    tp = _tranche(tmp_path, [_training()])
    assert launcher.plan(tp, out=_quiet) == 0
    _launch(tp)
    batch = _only_batch()
    assert _link(slurm, monkeypatch, batch) == 0             # u1-u2, LINK_DONE
    d = paths.run_dir(RID)
    step = d / "ckpts" / "navigate_s500K.pt"
    step.write_bytes(b"step target (test)")
    store.record_checkpoint(d, step, update=1)
    stray = d / "ckpts" / "navigate_s1M.pt"                  # written, never recorded
    stray.write_bytes(b"unrecorded step target (test)")
    # As if the link had died after the step target and before its resume
    # point: no resume file, and no next link in the queue.
    shutil.rmtree(launcher.resume_path(RID).parent)
    for job in [j for j, (n, _s) in slurm.jobs.items() if n == f"pm-{RID}"]:
        del slurm.jobs[job]
    store.set_status(RID, "failed", reason="node lost (test)", cause="lost")
    launcher.rerun(RID, "node lost (test)", out=_quiet)
    m = store.read_manifest(RID)
    assert m["status"] == "planned" and not m["checkpoints"]
    assert [c["name"] for c in m["retired_checkpoints"]] == ["navigate_s500K.pt"]
    assert launcher.fresh_start(m)["kind"] == "retired"
    assert "retired" in launcher.fresh_start(m)["reason"]
    kept = Path(m["retired_checkpoints"][-1]["retired_path"])
    assert not step.exists() and kept.name.startswith("navigate_s500K.pt.retired.")
    assert launcher.checkpoint_files(RID) == [stray]
    n = len(slurm.sbatches())
    rc, lines = _launch(tp)
    assert len(slurm.sbatches()) == n + 1, lines
    sub = [e for e in launcher.chain_events(RID) if e["event"] == "submitted"][-1]
    assert sub["reason"].startswith("fresh start the store set up (its recorded checkpoints")
    assert _link(slurm, monkeypatch, batch) == 0             # fresh: u1-u2, LINK_DONE
    start = [e for e in launcher.chain_events(RID) if e["event"] == "trainer_start"][-1]
    assert start["mode"] == "fresh" and "retired" in start["fresh_start"]["reason"]
    assert kept.read_bytes() == b"step target (test)"        # kept aside, not removed
    # The stray file was set aside at the fresh start's move to running, as
    # <name>.retired.<UTC>, and listed in unrecorded_set_aside.
    aside = store.read_manifest(RID).get("unrecorded_set_aside") or []
    assert [Path(r["from"]).name for r in aside] == ["navigate_s1M.pt"], aside
    moved = Path(aside[0]["to"])
    assert moved.name.startswith("navigate_s1M.pt.retired.") and moved.parent == stray.parent
    assert moved.read_bytes() == b"unrecorded step target (test)"


def test_pm_plan_rerun_fresh_on_the_command_line(tmp_path, ckpt, slurm, monkeypatch, capsys):
    import argparse
    ap = argparse.ArgumentParser()
    launcher.register(ap.add_subparsers())

    def pm(*argv):
        args = ap.parse_args(["plan", *argv])
        return args.func(args)

    assert pm("--fresh", "--reason", "x") == 1
    assert "--fresh goes with --rerun" in capsys.readouterr().err
    assert pm("--beyond-limit", "--reason", "x") == 1
    assert "--beyond-limit goes with --rerun" in capsys.readouterr().err
    ids = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0],
                         driver_args=["--fake-mode", "fail"], name="B7-cli")
    assert _worker("B7-cli").run() == 0
    before = store.manifest_path(ids[0]).read_bytes()
    assert pm("--rerun", ids[0], "--fresh", "--reason", "test") == 1
    assert "a protocol run" in capsys.readouterr().err
    assert store.manifest_path(ids[0]).read_bytes() == before
    tp = _tranche(tmp_path, [_training(extra=["--fail_at", "1"])])
    assert launcher.plan(tp, out=_quiet) == 0
    _launch(tp)
    assert _link(slurm, monkeypatch, _only_batch()) != 0
    assert pm("--rerun", RID, "--fresh") == 1                # no reason
    assert pm("--rerun", RID, "--reason", "x", "--beyond-limit") == 1
    assert "only for a run at the limit" in capsys.readouterr().err
    assert store.read_manifest(RID)["status"] == "failed"
    assert pm("--rerun", RID, "--fresh", "--reason", "start over (test)") == 0
    m = store.read_manifest(RID)
    assert m["status"] == "planned" and "start over (test)" in m["history"][-1]["reason"]
    assert "set_aside" in m["history"][-1]


def test_a_mark_for_an_earlier_failure_answers_nothing(tmp_path, slurm, monkeypatch):
    tp = _tranche(tmp_path, [_training(extra=["--fail_at", "1"])])
    assert launcher.plan(tp, out=_quiet) == 0
    _launch(tp)
    assert _link(slurm, monkeypatch, _only_batch()) != 0
    store.mark_resume(RID, "test")
    m = store.read_manifest(RID)
    assert launcher.resume_mark(RID, m) is not None
    # B4/B5 round 13: a note entry (a contract re-stamp, a refused rename)
    # records something without moving the run, so the mark still answers.
    for note in store.NOTE_ENTRIES:
        m["history"].append({"status": "failed", "time": store.now_iso(),
                             "reason": f"{note} (test)", note: {"test": True}})
        assert launcher.resume_mark(RID, m) is not None, note
    m["history"].append({"status": "failed", "time": store.now_iso(), "reason": "later"})
    assert launcher.resume_mark(RID, m) is None


def test_a_requeued_link_job_continues_from_the_resume_file(tmp_path, slurm, monkeypatch):
    """Round 8: a fresh start of a run that already ran and has a resume
    point is ResumeRequired. A requeued link job runs the same batch script,
    and run_link decides at each start, from the files, to continue."""
    tp = _tranche(tmp_path, [_training(extra=["--die_at", "2"])])
    assert launcher.plan(tp, out=_quiet) == 0
    _launch(tp)
    batch = _only_batch()
    (job,) = list(slurm.jobs)
    assert launcher.link_script(launcher.read_batch(batch), RID) in slurm.sbatches()[0][1]
    slurm.jobs[job] = (f"pm-{RID}", "RUNNING")
    monkeypatch.setenv("SLURM_JOB_ID", job)
    store.TrainingHook._by_dir.clear()
    assert launcher.run_link(RID, batch, out=_quiet) == -9   # the node died at u2
    assert store.read_manifest(RID)["status"] == "running"
    assert _heartbeat_state() == "running" and launcher.resume_path(RID).exists()
    # Slurm requeues the job: the same id and script, restart count 1.
    monkeypatch.setenv("SLURM_RESTART_COUNT", "1")
    # What run_link avoids: the trainer refuses a fresh start of this run
    # (ResumeRequired) and leaves the manifest as it is.
    spec = launcher.spec_from_record(launcher.read_training_spec(RID))
    argv = launcher.fresh_argv(spec, launcher.PROFILES["smoke-train"], 2)
    before = store.manifest_path(RID).read_bytes()
    r = subprocess.run([sys.executable, "-m", FAKE_TRAINER, *argv], cwd=launcher.REPO_ROOT,
                       capture_output=True, text=True, timeout=300)
    assert r.returncode != 0 and "ResumeRequired" in r.stderr, r.stderr[-2000:]
    assert store.manifest_path(RID).read_bytes() == before
    store.TrainingHook._by_dir.clear()
    assert launcher.run_link(RID, batch, out=_quiet) == 0
    starts = [e for e in launcher.chain_events(RID) if e["event"] == "trainer_start"]
    assert [(e["job"], e["mode"]) for e in starts] == [(job, "fresh"), (job, "continue")]
    assert "--continue_from" in starts[1]["argv"]
    m = store.read_manifest(RID)
    assert m["status"] == "complete" and m["slurm_jobs"] == [job]
    assert "navigate_final.pt" in m["checkpoints"]


def test_a_fresh_start_into_checkpoints_is_refused(tmp_path, slurm, monkeypatch):
    tp = _tranche(tmp_path, [_training()])
    assert launcher.plan(tp, out=_quiet) == 0
    ck = paths.run_dir(RID) / "ckpts"
    ck.mkdir(parents=True)
    (ck / "navigate_u1.pt").write_bytes(b"old")
    rc, lines = _launch(tp)
    assert slurm.sbatches() == [] and any("already holds checkpoints" in ln for ln in lines)
    # A link that starts anyway (a requeue, a hand submission) refuses too.
    bid = _only_batch()
    assert _link(slurm, monkeypatch, bid) == 4
    assert launcher.links_run(RID) == 0
    assert (ck / "navigate_u1.pt").read_bytes() == b"old"
    assert store.read_manifest(RID)["status"] == "planned"


def test_a_broken_chain_resumes_only_after_link_done(tmp_path, slurm, monkeypatch):
    tp = _tranche(tmp_path, [_training()])
    assert launcher.plan(tp, out=_quiet) == 0
    _launch(tp)
    slurm.jobs.clear()                                   # link 1's job was lost
    with monkeypatch.context() as m:
        m.setattr(launcher, "sbatch", lambda *a, **k: (_ for _ in ()).throw(
            launcher.LaunchError("sbatch refused: controller down")))
        with pytest.raises(launcher.LaunchError):
            _link(slurm, monkeypatch, _only_batch())    # LINK_DONE, but the resubmit fails
    assert _heartbeat_state() == "link_done"
    n = len(slurm.sbatches())
    rc, lines = _launch(tp)
    assert len(slurm.sbatches()) == n + 1, lines
    assert any("chain resumed" in ln for ln in lines)


def test_a_trainer_printing_bytes_that_are_not_utf8_does_not_break_its_link(
        tmp_path, slurm, monkeypatch):
    tp = _tranche(tmp_path, [_training(extra=["--bad_bytes", "1"])])
    assert launcher.plan(tp, out=_quiet) == 0
    _launch(tp)
    assert _link(slurm, monkeypatch, _only_batch()) == 0
    assert [e for e in launcher.chain_events(RID)
            if e["event"] == "link_end"][-1]["outcome"] == "link_done"


def test_launch_holds_a_job_that_would_cross_the_maintenance_window(tmp_path, slurm,
                                                                   monkeypatch):
    tp = _tranche(tmp_path, [_training()])
    assert launcher.plan(tp, out=_quiet) == 0
    monkeypatch.setattr(launcher, "_now", lambda: datetime(2026, 12, 14, 23, 50))
    _launch(tp)
    args, _ = slurm.sbatches()[0]
    assert "--begin=2026-12-15T21:00:00" in args and "--time=0:15:00" in args


def test_trainings_at_once_are_capped(tmp_path, slurm):
    assert not launcher._is_training_job("xx-T4-ictx-gru512-xi-s42")
    assert launcher._is_training_job("pm-T4-ictx-gru512-xi-s42")
    slurm.jobs["99"] = ("xx-T4-ictx-gru512-xi-s99", "RUNNING")   # not the launcher's
    for i in range(launcher.MAX_TRAININGS - 1):
        slurm.jobs[str(100 + i)] = (f"pm-T4-ictx-gru512-xi-s{i}", "RUNNING")
    tp0 = _tranche(tmp_path, [_training()])
    assert launcher.plan(tp0, out=_quiet) == 0
    rc, lines = _launch(tp0, dry_run=True)
    assert not any(ln.startswith("hold") for ln in lines)          # 11 of 12 live
    for i in range(launcher.MAX_TRAININGS - 1, launcher.MAX_TRAININGS):
        slurm.jobs[str(100 + i)] = (f"pm-T4-ictx-gru512-xi-s{i}", "RUNNING")
    slurm.jobs["200"] = ("pm-worker-x-1", "RUNNING")
    slurm.jobs["201"] = ("pm-build-B7-smoke", "RUNNING")
    rc, lines = _launch(tp0)
    assert slurm.sbatches() == [] and any(ln.startswith("hold") for ln in lines)


# ---------------------------------------------------------------------------
# Workers: naming, launch and the loop
# ---------------------------------------------------------------------------

def test_workers_are_named_per_tranche_and_launching_twice_adds_none(tmp_path, ckpt, slurm):
    _plan_protocol(tmp_path, ckpt, protocol_seeds=[0, 1, 2], name="B7-w")
    tp = tmp_path / "B7-w.yaml"
    rc, lines = _launch(tp, k=1)
    names = [next(a for a in c if a.startswith("--job-name=")) for c, _ in slurm.sbatches()]
    assert names == ["--job-name=pm-worker-B7-w-1"]        # smoke-worker: max_workers 1
    args, script = slurm.sbatches()[0]
    assert "--requeue" in args and "--partition=ou_bcs_low,ou_bcs_normal,pi_fiete" in args
    assert "--mem=10G" in args                               # 8 + 2 per run, k=1
    assert f"scripts/pm worker --tranche B7-w --profile smoke-worker --batch {_only_batch()}" \
        in script
    _launch(tp, k=1)
    assert len(slurm.sbatches()) == 1                        # the first worker is live


def test_live_workers_are_matched_by_their_exact_name(tmp_path, ckpt, slurm):
    """Item 9: tranche T2 does not count pm-worker-T2-panelB-first-3."""
    rx = launcher.worker_name_re("T2")
    assert rx.match("pm-worker-T2-12") and not rx.match("pm-worker-T2-panelB-first-3")
    assert not rx.match("pm-worker-T2-12x")
    _plan_protocol(tmp_path, ckpt, protocol_seeds=[0], name="B7-r")
    slurm.jobs["300"] = ("pm-worker-B7-r-panelB-first-3", "RUNNING")
    rc, lines = _launch(tmp_path / "B7-r.yaml", k=1)
    names = [next(a for a in c if a.startswith("--job-name=")) for c, _ in slurm.sbatches()]
    assert names == ["--job-name=pm-worker-B7-r-1"]


def test_a_run_of_old_code_gets_a_worker_from_its_batch(tmp_path, ckpt, slurm, monkeypatch):
    """Item 7: a run that ran code before is run by a worker of that code,
    submitted from the batch that recorded it; one worker group per code."""
    monkeypatch.setitem(launcher.PROFILES, "smoke-worker", dataclasses.replace(
        launcher.PROFILES["smoke-worker"], max_workers=4))
    ids = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0, 1], name="B7-old")
    tp = tmp_path / "B7-old.yaml"
    old = "a" * 40
    old_snap = tmp_path / "snap_old"
    old_snap.symlink_to(launcher.REPO_ROOT)      # the old snapshot holds the same driver

    def at(code, hour):
        monkeypatch.setattr(launcher, "snapshot", lambda tag, root=None: dict(code))
        monkeypatch.setattr(launcher, "_now", lambda: datetime(2026, 12, 2, hour, 0))

    at({"sha": old, "branch": "t", "snapshot": str(old_snap), "dirty": False}, 10)
    _launch(tp, k=1)
    old_batch = "B7-old-20261202-100000"
    assert len(slurm.sbatches()) == 2
    # One of them ran ids[0] and died; the run went back to todo.
    store.record_code(ids[0], {"sha": old, "snapshot": str(old_snap)})
    slurm.jobs.clear()
    at({"sha": SHA, "branch": "test", "snapshot": str(launcher.REPO_ROOT), "dirty": False}, 11)
    rc, lines = _launch(tp, k=1)
    new = slurm.sbatches()[2:]
    assert len(new) == 2, lines
    scripts = [s for _, s in new]
    assert f"cd {launcher.REPO_ROOT}" in scripts[0] and "--batch B7-old-20261202-110000" \
        in scripts[0]
    assert f"cd {old_snap}" in scripts[1] and f"--batch {old_batch}" in scripts[1]
    rec = json.loads((launcher.batches_dir() / "B7-old-20261202-110000.json").read_text())
    assert [(j["sha"], j["code_batch"]) for j in rec["jobs"]] == [
        (SHA, "B7-old-20261202-110000"), (old, old_batch)]
    at({"sha": SHA, "branch": "test", "snapshot": str(launcher.REPO_ROOT), "dirty": False}, 12)
    _launch(tp, k=1)
    assert len(slurm.sbatches()) == 4                   # both groups have a live worker
    # With the old snapshot gone, the old code's run waits and says why.
    old_snap.unlink()
    slurm.jobs.clear()
    at({"sha": SHA, "branch": "test", "snapshot": str(launcher.REPO_ROOT), "dirty": False}, 13)
    rc, lines = _launch(tp, k=1)
    assert len(slurm.sbatches()) == 5 and "cd " + str(launcher.REPO_ROOT) in \
        slurm.sbatches()[4][1]
    assert any(ln.startswith("refuse") and old in ln and "snapshot on disk" in ln
               for ln in lines)


def test_launch_refuses_workers_whose_code_plans_another_config(tmp_path, ckpt, slurm,
                                                                monkeypatch):
    """Item 6: before submitting workers, pm launch has the worker code's
    driver plan the queued runs again; a different config gets no worker."""
    v1 = _stub_code(tmp_path, monkeypatch, 1)
    tp = _tranche(tmp_path, [_protocol(ckpt, driver="stub", protocol_seeds=[0])],
                  name="B7-recheck", profile="smoke-worker")
    assert launcher.plan(tp, code_dir=v1, out=_quiet) == 0
    v2 = _stub_code(tmp_path, monkeypatch, 2)
    for code_dir, hour in ((v2, 10), (v1, 11)):
        monkeypatch.setattr(launcher, "snapshot", lambda tag, root=None, d=code_dir: {
            "sha": SHA, "branch": "test", "snapshot": str(d), "dirty": False})
        monkeypatch.setattr(launcher, "_now", lambda h=hour: datetime(2026, 12, 2, h, 0))
        rc, lines = _launch(tp, k=1)
        if code_dir == v2:
            assert slurm.sbatches() == [] and any("planned differently" in ln for ln in lines)
            assert any("config hash" in ln for ln in lines)
    assert len(slurm.sbatches()) == 1                    # the plan's own code: a worker


def test_a_worker_profile_needs_k(tmp_path, ckpt, slurm, monkeypatch):
    _plan_protocol(tmp_path, ckpt, name="B7-k")
    monkeypatch.setitem(launcher.PROFILES, "smoke-worker",
                        launcher.dataclasses.replace(launcher.PROFILES["smoke-worker"], k=None))
    with pytest.raises(launcher.LaunchError, match="G2"):
        _launch(tmp_path / "B7-k.yaml")


def test_dry_run_prints_sbatch_and_submits_nothing(tmp_path, ckpt, slurm):
    tp = _tranche(tmp_path, [_training(), _protocol(ckpt)])
    assert launcher.plan(tp, out=_quiet) == 0
    before = _store_bytes()
    rc, lines = _launch(tp, dry_run=True)
    text = "\n".join(lines)
    assert rc == 0 and slurm.sbatches() == [] and slurm.snapshots == []
    assert f"sbatch --job-name=pm-{RID}" in text
    assert "sbatch --job-name=pm-worker-B7-test-1" in text
    assert "--continue_from" not in text and f"--pm_run_dir {paths.run_dir(RID)}" in text
    assert "dry run: nothing submitted" in text
    assert _store_bytes() == before


ALLOC = "expandable_segments:True"


def test_a_trainings_env_reaches_its_trainer_in_every_link(tmp_path, slurm, monkeypatch,
                                                           capsys):
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    tp = _tranche(tmp_path, [_training(env={"PYTORCH_CUDA_ALLOC_CONF": ALLOC})])
    assert launcher.plan(tp, out=_quiet) == 0
    rec = launcher.read_training_spec(RID)
    assert rec["env"] == {"PYTORCH_CUDA_ALLOC_CONF": ALLOC}
    assert launcher.spec_from_record(rec).training_record() == rec    # env round-trips
    rc, lines = _launch(tp, dry_run=True)
    assert rc == 0 and any(f"would run PYTORCH_CUDA_ALLOC_CONF={ALLOC} python -m" in ln
                           for ln in lines)
    rc, _ = _launch(tp)
    batch = _only_batch()
    capsys.readouterr()
    assert _link(slurm, monkeypatch, batch) == 0
    assert _link(slurm, monkeypatch, batch) == 0
    got = [ln for ln in capsys.readouterr().out.splitlines()
           if ln.startswith("fake trainer: PYTORCH_CUDA_ALLOC_CONF=")]
    assert got == [f"fake trainer: PYTORCH_CUDA_ALLOC_CONF={ALLOC}"] * 2   # fresh, continue
    starts = [e for e in launcher.chain_events(RID) if e["event"] == "trainer_start"]
    assert [(e["mode"], e["env"]) for e in starts] == [
        ("fresh", {"PYTORCH_CUDA_ALLOC_CONF": ALLOC}),
        ("continue", {"PYTORCH_CUDA_ALLOC_CONF": ALLOC})]
    assert store.read_manifest(RID)["status"] == "complete"
    assert "PYTORCH_CUDA_ALLOC_CONF" not in os.environ      # the launcher's own is unchanged
    # The env is part of the plan: a tranche that drops it differs from it.
    tp2 = _tranche(tmp_path, [_training()])
    lines = []
    assert launcher.plan(tp2, out=lines.append) == 1
    assert any("planned differently" in ln and
               f"env ({{'PYTORCH_CUDA_ALLOC_CONF': '{ALLOC}'}} -> None)" in ln for ln in lines)


def test_a_training_without_env_keeps_the_record_it_had(tmp_path, slurm, monkeypatch,
                                                         capsys):
    # B7 round 16: a value in the submitting shell (sbatch exports it to the
    # job) does not reach a trainer whose record sets none.
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "from the submitting shell (test)")
    tp = _tranche(tmp_path, [_training()])
    assert launcher.plan(tp, out=_quiet) == 0
    rec = launcher.read_training_spec(RID)
    assert set(rec) == {"run_id", "tranche", "profile", "entry", "args", "contract_kind",
                        "method", "note"}
    assert launcher.spec_from_record(rec).training_record() == rec
    rc, _ = _launch(tp)
    capsys.readouterr()
    assert _link(slurm, monkeypatch, _only_batch()) == 0
    assert "fake trainer: PYTORCH_CUDA_ALLOC_CONF=None" in capsys.readouterr().out
    start = [e for e in launcher.chain_events(RID) if e["event"] == "trainer_start"][-1]
    assert "env" not in start


def test_launch_refuses_smoke_mismatch_and_unplanned_runs(tmp_path, ckpt, slurm):
    tp = _tranche(tmp_path, [_training()])
    with pytest.raises(launcher.LaunchError, match="not planned"):
        _launch(tp)
    assert launcher.plan(tp, out=_quiet) == 0
    with pytest.raises(launcher.LaunchError, match="smoke"):
        launcher.launch(str(tp), smoke=False, out=_quiet)


def _worker(tranche, k=2, end_in=600.0, **kw) -> launcher.Worker:
    return launcher.Worker(tranche, "smoke-worker", job=kw.pop("job", "7001"), k=k,
                           end_time=time.time() + end_in, code=kw.pop("code", None),
                           claim_cutoff_s=kw.pop("cutoff", 1.0),
                           exit_margin_s=kw.pop("margin", 2.0), poll_s=0.2,
                           term_wait_s=10.0, out=_quiet, **kw)


def test_a_worker_runs_the_queue_k_at_a_time(tmp_path, ckpt, slurm):
    runs = [_protocol(ckpt, protocol_seeds=[0, 1]),
            _protocol(ckpt, protocol_seeds=[2], driver_args=["--fake-mode", "fail"]),
            _protocol(ckpt, protocol_seeds=[3], driver_args=["--fake-mode", "refuse"])]
    tp = _tranche(tmp_path, runs, name="B7-loop", profile="smoke-worker")
    assert launcher.plan(tp, out=_quiet) == 0
    ids = [s.run_id for s in launcher.expand(yaml.safe_load(tp.read_text()))]
    contract.install()
    w = _worker("B7-loop", code={"sha": SHA, "snapshot": str(launcher.REPO_ROOT)})
    assert w.run() == 0
    out = {r["run_id"]: r["outcome"] for r in w.records}
    assert out == {ids[0]: "complete", ids[1]: "complete", ids[2]: "failed",
                   ids[3]: "refused"}
    for rid in ids:
        rec = json.loads((launcher.done_dir() / f"{rid}.json").read_text())
        assert rec["outcome"] == out[rid] and rec["attempts"] == 1
    for rid in ids[:2]:
        assert store.validate(rid).valid
        m = store.read_manifest(rid)
        assert m["status"] == "complete" and m["code"]["sha"] == SHA
        log = os.readlink(paths.run_dir(rid) / "log")
        assert log.startswith(str(tmp_path / "cls_runs" / "logs"))
        assert log == str(launcher.worker_log_dir("7001") / f"{rid}.log")
        assert "[fake protocol]" in Path(log).read_text()
    assert store.read_manifest(ids[2])["status"] == "failed"
    hb = json.loads((launcher.workers_dir() / "7001" / "heartbeat.json").read_text())
    assert hb["state"] == "exited" and hb["done"] == 4
    rec = json.loads((launcher.workers_dir() / "7001" / "worker.json").read_text())
    assert rec["state"] == "exited: queue empty"
    assert not launcher.claimed_dir("7001").exists() and not list(launcher.todo_dir().iterdir())


def test_a_worker_returns_its_claims_before_its_time_limit(tmp_path, ckpt, slurm):
    ids = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0, 1, 2],
                         driver_args=["--fake-seconds", "120"], name="B7-time")
    # 17 s of work: both drivers start (a few seconds each on one CPU), then
    # the worker stops them 3 s before its limit.
    w = _worker("B7-time", end_in=20.0, margin=3.0)
    t0 = time.time()
    assert w.run() == 0
    assert time.time() - t0 < 45
    assert sorted(p.name for p in launcher.todo_dir().iterdir()) == sorted(
        f"{r}.json" for r in ids)
    started = [r["run_id"] for r in w.records]
    assert len(started) == 2 and all(r["outcome"] == "timed_out" for r in w.records)
    for rid in started:
        m = store.read_manifest(rid)
        assert m["status"] == "killed" and "signal" in m["reason"]
        assert json.loads((launcher.todo_dir() / f"{rid}.json").read_text())["crashes"] == 1
    assert json.loads((launcher.workers_dir() / "7001" / "worker.json").read_text())[
        "state"] == "exited: time limit"


def test_a_crashed_run_is_rerun_at_most_twice(tmp_path, ckpt, slurm):
    ids = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0],
                         driver_args=["--fake-mode", "crash"], name="B7-crash")
    outcomes = []
    for i in range(3):
        w = _worker("B7-crash", job=f"80{i}")
        assert w.run() == 0
        outcomes.append(w.records[0]["outcome"])
    assert outcomes == ["crashed", "crashed", "crashed"]
    rec = json.loads((launcher.done_dir() / f"{ids[0]}.json").read_text())
    assert rec["crashes"] == 3 and rec["attempts"] == 3      # three crashes, two reruns
    m = store.read_manifest(ids[0])
    assert m["status"] == "killed"
    # B4/B5 round 9: each rerun is planned again with the worker's reason.
    again = [h["reason"] for h in m["history"] if h["status"] == "planned"][1:]
    assert len(again) == 2 and all(r.startswith("planned again after killed (") for r in again)
    assert [r.split("): ")[-1].split(" reruns it")[0] for r in again] == [
        "pm worker 801", "pm worker 802"]
    assert [e["event"] for e in rec["history"]].count("planned_again") == 2


def test_the_store_refuses_a_third_resubmission_of_a_killed_run(tmp_path, ckpt, slurm,
                                                               monkeypatch):
    """B4/B5 round 9: the store counts every resubmission after a stop,
    whatever the launcher's own count. Since B4/B5 round 13 a killed protocol
    run's moves from killed count toward KILL_LIMIT (6), not RESUBMIT_LIMIT,
    so the seventh is refused. The worker that meets the refusal moves the
    run to done as refused."""
    limit = store.KILL_LIMIT
    assert limit == 6
    monkeypatch.setattr(launcher, "MAX_CRASHES", limit + 5)
    ids = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0],
                         driver_args=["--fake-mode", "crash"], name="B7-limit")
    outcomes = []
    for i in range(limit + 1):
        w = _worker("B7-limit", job=f"82{i}")
        assert w.run() == 0
        outcomes.append(w.records[0]["outcome"])
    assert outcomes == ["crashed"] * (limit + 1)
    assert (launcher.todo_dir() / f"{ids[0]}.json").exists()   # within MAX_CRASHES
    m = store.read_manifest(ids[0])
    assert m["status"] == "killed" and store.end_cause(m) == "signal"
    assert len(store._resubmissions(m, ("killed",))) == limit
    before = store.manifest_path(ids[0]).read_bytes()
    w = _worker("B7-limit", job="829")
    assert w.run() == 0 and w.records == []                    # no driver started
    assert store.manifest_path(ids[0]).read_bytes() == before
    rec = json.loads((launcher.done_dir() / f"{ids[0]}.json").read_text())
    assert rec["outcome"] == "refused" and rec["history"][-1]["event"] == "refused"
    assert f"KILL_LIMIT allows at most {limit}" in rec["history"][-1]["why"]
    assert "--beyond-limit" in rec["history"][-1]["why"]
    assert store.read_manifest(ids[0])["status"] == "killed"
    # B4/B5 round 10: a person may go past it, logged, through pm plan --rerun.
    with pytest.raises(store.StoreError, match="beyond-limit"):
        launcher.rerun(ids[0], "test", out=_quiet)
    assert store.manifest_path(ids[0]).read_bytes() == before
    launcher.rerun(ids[0], "read the crash report (test)", beyond_limit=True, out=_quiet)
    m = store.read_manifest(ids[0])
    assert m["status"] == "planned"
    assert m["history"][-1]["beyond_limit"]["resubmission"] == limit + 1
    assert (f"beyond the limit of {limit} resubmissions (KILL_LIMIT; this is number "
            f"{limit + 1})") in m["history"][-1]["reason"]
    rec = json.loads((launcher.todo_dir() / f"{ids[0]}.json").read_text())
    assert rec["history"][-1] == dict(rec["history"][-1], event="rerun", beyond_limit=True)


def _plan_parent(tid="T2-iw-noxi-s42"):
    """A paper training in the temporary store, planned (iw-pretrain)."""
    from analysis.paper_memory.tests.fixtures_b4b5 import iw_config, stream_file
    contract.install()
    cfg = dict(iw_config("noxi"), seed=42, arena_stream=stream_file(42),
               save_dir=str(paths.run_dir(tid) / "ckpts"))
    store.plan_run(tid, "training", {"config": cfg, "contract_kind": "iw-pretrain"})
    return tid


def test_a_run_whose_parent_cannot_be_read_waits_in_todo(tmp_path, ckpt, slurm,
                                                         monkeypatch):
    """Round 10 review, item 1: a protocol run whose parent training is
    planned, failed or killed is not started, not moved to done/ and not
    counted for workers; it runs once the parent runs again."""
    tid = _plan_parent()
    ids = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0], name="B7-parent",
                         pretraining=f"{tid}@16M")
    rid = ids[0]
    assert launcher.parent_wait(rid, store.read_manifest(rid), launcher._queued_record(rid)) \
        == f"its parent training {tid} is planned"
    lines = []
    w = launcher.Worker("B7-parent", "smoke-worker", job="840", k=1,
                        end_time=time.time() + 600, code=None, claim_cutoff_s=1.0,
                        exit_margin_s=2.0, poll_s=0.2, out=lines.append)
    assert w.run() == 0 and w.records == []
    assert (launcher.todo_dir() / f"{rid}.json").exists()
    assert any(ln.startswith(f"wait       {rid}: its parent training {tid} is planned")
               for ln in lines), lines
    assert store.read_manifest(rid)["status"] == "planned"
    n = len(slurm.sbatches())
    tp = launcher.tranches_dir() / "B7-parent.yaml"
    rc, out = _launch(tp)
    assert len(slurm.sbatches()) == n, out                  # no worker for a waiting run
    assert any("wait for a parent to run again or complete (parent_status" in ln
               and "is planned" in ln for ln in out), out
    for st in ("running", "failed"):
        store.set_status(tid, st, job="1", reason="test" if st == "failed" else None,
                         cause="raised" if st == "failed" else None)
        want = None if st == "running" else f"its parent training {tid} is failed"
        assert launcher._cannot_start(rid) == want
    # @final reads a complete parent only.
    (fid,) = _plan_protocol(tmp_path, ckpt, protocol_seeds=[1], name="B7-parentf",
                            pretraining=f"{tid}@final")
    assert launcher._cannot_start(fid) == f"its parent training {tid} is failed"


def test_a_driver_refusal_while_the_parent_waits_returns_to_todo(tmp_path, ckpt, slurm,
                                                                 monkeypatch):
    """The parent was planned again after the worker checked it, and the
    driver refused: the run goes back to todo/, not done/."""
    tid = _plan_parent()
    store.set_status(tid, "running", job="1")
    ids = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0], name="B7-race",
                         pretraining=f"{tid}@16M", driver_args=["--fake-mode", "refuse"])
    real = launcher.parent_wait
    calls = []

    def flip(*a, **k):
        calls.append(a[0])
        return None if len(calls) == 1 else "its parent training is planned (test)"

    monkeypatch.setattr(launcher, "parent_wait", flip)
    w = _worker("B7-race", k=1)
    assert w.run() == 0
    assert [r["outcome"] for r in w.records] == ["parent_waits"]
    assert (launcher.todo_dir() / f"{ids[0]}.json").exists()
    assert not (launcher.done_dir() / f"{ids[0]}.json").exists()
    monkeypatch.setattr(launcher, "parent_wait", real)


def test_pm_plan_requeues_a_planned_run_stranded_in_done(tmp_path, ckpt, slurm):
    """A planned run whose queue file reached done/ without running (refused
    before it started) goes back to todo/ when its tranche is planned again."""
    ids = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0], name="B7-strand",
                         driver_args=["--fake-mode", "refuse"])
    assert _worker("B7-strand").run() == 0
    assert (launcher.done_dir() / f"{ids[0]}.json").exists()
    assert store.read_manifest(ids[0])["status"] == "planned"
    lines = []
    tp = launcher.tranches_dir() / "B7-strand.yaml"
    assert launcher.plan(tp, out=lines.append) == 0
    assert f"requeued   {ids[0]}: planned, its queue file was in done/" in lines
    rec = json.loads((launcher.todo_dir() / f"{ids[0]}.json").read_text())
    assert rec["history"][-1]["event"] == "requeued" and "outcome" not in rec


def test_the_queue_leaves_a_run_of_an_unknown_status_alone(tmp_path, ckpt, slurm):
    """A manifest status the launcher does not know is left in todo/
    (superseded runs: test_a_superseded_run_is_planned_again_only_by_a_person)."""
    ids = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0, 1], name="B7-hold")
    for rid, status in zip(ids, ("superseded", "archived")):
        m = store.read_manifest(rid)
        m["status"] = status
        store.atomic_write_json(store.manifest_path(rid), m)
        assert launcher.queue_hold(rid, m) == (f"its manifest is {status!r}, which the "
                                               "launcher leaves alone")
    w = _worker("B7-hold")
    assert w.run() == 0 and w.records == []
    assert all((launcher.todo_dir() / f"{r}.json").exists() for r in ids)


def test_a_driver_that_refuses_a_killed_run_does_not_cycle(tmp_path, ckpt, slurm):
    """A killed run that reaches a driver unplanned (B6 refuses it) ends in
    done as refused, never back in todo for the next worker."""
    ids = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0], name="B7-cycle")
    rid = ids[0]
    store.set_status(rid, "running", job="1")
    store.set_status(rid, "killed", reason="preempted (test)", cause="signal")
    w = _worker("B7-cycle", job="830")
    w._plan_again = lambda rid, mine, rec: True        # as if planned again elsewhere
    assert w.run() == 0
    assert [r["outcome"] for r in w.records] == ["refused"]
    assert (launcher.done_dir() / f"{rid}.json").exists()
    assert not (launcher.todo_dir() / f"{rid}.json").exists()


def test_a_run_stopped_at_the_time_limit_three_times_fails(tmp_path, ckpt, slurm):
    """Item 11: time-limit stops count with the crashes; the third marks the
    run failed (longer than a worker's time limit) before it is stopped.
    Round 15: its cause is refused (a worker's refusal, so a watchdog that
    resubmits by cause leaves it alone), which _finish reads as outcome
    refused, and its reason counts the time-limit stops alone."""
    ids = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0],
                         driver_args=["--fake-seconds", "120"], name="B7-long")
    outcomes = []
    for i in range(3):
        w = _worker("B7-long", k=1, job=f"81{i}", end_in=14.0, margin=3.0)
        assert w.run() == 0
        outcomes.append(w.records[0]["outcome"])
    assert outcomes == ["timed_out", "timed_out", "refused"]
    m = store.read_manifest(ids[0])
    assert m["status"] == "failed" and m["reason"].startswith(launcher.TOO_LONG)
    assert store.end_cause(m) == "refused"
    assert "reached the time limit of a worker job 3 times (the last 812)" in m["reason"]
    assert "(2 before this stop)" in m["reason"]
    rec = json.loads((launcher.done_dir() / f"{ids[0]}.json").read_text())
    assert rec["crashes"] == 2 and rec["attempts"] == 3 and rec["outcome"] == "refused"


def test_an_error_in_the_worker_loop_stops_its_drivers_and_returns_claims(tmp_path, ckpt,
                                                                          slurm):
    """Item 3: an exception (here an NFS error from the heartbeat) stops
    the drivers before the claims go back."""
    ids = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0, 1],
                         driver_args=["--fake-seconds", "120"], name="B7-err")
    w = _worker("B7-err", end_in=120.0)
    real = w._beat
    t0 = time.time()

    def beat(state, force=False):
        if state == "running" and not force and len(w.running) == 2 and (all(
                store.read_manifest(r)["status"] == "running" for r in w.running)
                or time.time() - t0 > 30):
            raise OSError("Stale file handle (test)")
        return real(state, force)

    w._beat = beat
    with pytest.raises(OSError, match="Stale file handle"):
        w.run()
    assert w.running == {} and sorted(r["run_id"] for r in w.records) == sorted(ids)
    assert all(r["outcome"] == "killed" for r in w.records)
    for rid in ids:
        assert store.read_manifest(rid)["status"] == "killed"
        assert (launcher.todo_dir() / f"{rid}.json").exists()
    assert not launcher.claimed_dir("7001").exists()
    rec = json.loads((launcher.workers_dir() / "7001" / "worker.json").read_text())
    assert rec["state"].startswith("exited: error: OSError")


def test_a_driver_that_cannot_start_leaves_the_code_unrecorded(tmp_path, ckpt, slurm,
                                                              monkeypatch):
    """Item 10, the worker's half."""
    ids = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0], name="B7-popen")
    w = _worker("B7-popen", code={"sha": SHA, "snapshot": str(launcher.REPO_ROOT)})

    def boom(*a, **k):
        raise OSError("no interpreter (test)")

    before = store.read_manifest(ids[0])["code"]
    assert before["sha"] is None                        # plan_run's empty code
    with monkeypatch.context() as m, pytest.raises(OSError, match="no interpreter"):
        m.setattr(launcher.subprocess, "Popen", boom)
        w.run()
    # B4/B5 round 9: the four keys record_code writes, all empty again.
    assert store.read_manifest(ids[0])["code"] == {
        "sha": None, "snapshot": None, "branch": None, "dirty": None}
    assert (launcher.todo_dir() / f"{ids[0]}.json").exists()


def test_a_worker_leaves_runs_of_other_code(tmp_path, ckpt, slurm):
    ids = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0], name="B7-code")
    store.record_code(ids[0], {"sha": "f" * 40, "snapshot": "/elsewhere"})
    w = _worker("B7-code", code={"sha": SHA, "snapshot": "/here"})
    assert w.run() == 0 and w.records == []
    assert (launcher.todo_dir() / f"{ids[0]}.json").exists()
    with pytest.raises(store.StoreError, match="reuses its code"):
        store.record_code(ids[0], {"sha": SHA})


@pytest.mark.parametrize("rc, status, stop, crashes, want", [
    (0, "complete", None, 0, ("done", "complete", None)),
    (1, "failed", None, 0, ("done", "failed", None)),
    (143, "killed", "signal 15", 0, ("todo", "killed", None)),
    (-9, "running", "signal 15", 0, ("todo", "killed", "killed")),
    (143, "killed", "error: OSError: x", 0, ("todo", "killed", None)),
    (143, "killed", "time limit", 0, ("todo", "timed_out", None)),
    (143, "killed", "time limit", 1, ("todo", "timed_out", None)),
    (143, "killed", "time limit", 2, ("done", "timed_out", None)),
    (1, "failed", "time limit", 2, ("done", "failed", None)),   # marked TOO_LONG first
    (-9, "running", None, 0, ("todo", "crashed", "killed")),
    (-9, "running", None, 2, ("done", "crashed", "killed")),
    (1, "running", None, 0, ("done", "failed", "failed")),
    # Round 12: still running after the worker stopped its drivers is a stop,
    # whatever the exit (a second SIGTERM ended the driver's killed handler).
    (1, "running", "signal 15", 0, ("todo", "killed", "killed")),
    (1, "running", "error: OSError: x", 0, ("todo", "killed", "killed")),
    (1, "running", "time limit", 0, ("todo", "timed_out", "killed")),
    (1, "running", "time limit", 2, ("done", "timed_out", "killed")),
    (2, "planned", None, 0, ("done", "refused", None)),
    (2, "killed", None, 0, ("done", "refused", None)),         # the driver refused it
    (-15, "planned", "signal 15", 0, ("todo", "killed", None)),  # stopped before it started
    (-15, "planned", "time limit", 0, ("todo", "timed_out", None)),
    (-9, "planned", None, 0, ("todo", "crashed", None)),
    (-9, None, None, 2, ("done", "crashed", None)),
    (1, None, None, 0, ("done", "refused", None)),
    # Round 13: a driver that exits non-zero while still planned during a
    # stop goes back to todo like a stop, not to done as refused.
    (1, "planned", "signal 15", 0, ("todo", "killed", None)),
    (2, "planned", "error: OSError: x", 0, ("todo", "killed", None)),
    (1, "planned", "time limit", 0, ("todo", "timed_out", None)),
    (1, "planned", "time limit", 2, ("done", "timed_out", None)),
    (1, None, "signal 15", 0, ("todo", "killed", None)),
    (2, "killed", "signal 15", 0, ("todo", "killed", None)),
])
def test_classify_run_end(rc, status, stop, crashes, want):
    assert launcher.classify_run_end(rc, status, stop=stop, crashes=crashes) == want


def test_rerun_after_an_infrastructure_failure(tmp_path, ckpt, slurm):
    ids = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0],
                         driver_args=["--fake-mode", "fail"], name="B7-rerun")
    assert _worker("B7-rerun").run() == 0
    assert store.read_manifest(ids[0])["status"] == "failed"
    with pytest.raises(launcher.LaunchError, match="reason"):
        launcher.rerun(ids[0], "")
    reason = store.read_manifest(ids[0])["reason"]
    launcher.rerun(ids[0], "node3807 lost its GPU (test)", out=_quiet)
    m = store.read_manifest(ids[0])
    assert m["status"] == "planned" and m["history"][-1]["status"] == "planned"
    assert m["history"][-1]["reason"].startswith(f"planned again after failed ({reason}): "
                                                 "node3807 lost its GPU (test)")
    rec = json.loads((launcher.todo_dir() / f"{ids[0]}.json").read_text())
    assert rec["history"][-1]["reason"] == "node3807 lost its GPU (test)"


def test_a_rerun_with_no_queue_file_changes_nothing(tmp_path, ckpt, slurm):
    ids = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0],
                         driver_args=["--fake-mode", "fail"], name="B7-rerun2")
    assert _worker("B7-rerun2").run() == 0
    (launcher.done_dir() / f"{ids[0]}.json").unlink()
    before = store.manifest_path(ids[0]).read_bytes()
    with pytest.raises(launcher.LaunchError, match="no queue file"):
        launcher.rerun(ids[0], "test", out=_quiet)
    assert store.manifest_path(ids[0]).read_bytes() == before


def test_planning_from_another_copy_of_the_tranche_changes_nothing(tmp_path, ckpt):
    tp = _tranche(tmp_path, [_training(), _protocol(ckpt)])
    assert launcher.plan(tp, out=_quiet) == 0
    before = _store_bytes()
    other = tmp_path / "elsewhere" / tp.name
    other.parent.mkdir()
    other.write_bytes(tp.read_bytes())
    assert launcher.plan(other, out=_quiet) == 0
    assert _store_bytes() == before
    rec = json.loads((launcher.tranches_dir() / "B7-test.json").read_text())
    assert rec["sha256"] == hashlib.sha256(tp.read_bytes()).hexdigest()
    assert str(tmp_path) not in json.dumps(rec)


def test_cli_routes_plan_launch_and_worker():
    parser = cli.build_parser()
    for argv in (["plan", "x.yaml"], ["launch", "x", "--dry-run"],
                 ["worker", "--return-dead"], ["stop", "x", "--reason", "y"]):
        args = parser.parse_args(argv)
        assert args.func.__module__ == "analysis.paper_memory.launcher"
    with pytest.raises(SystemExit):
        parser.parse_args(["stop", "x"])                 # a stop needs its reason


# ---------------------------------------------------------------------------
# B4/B5 round 11: superseded runs, ParentRetired, retired parent files, the
# acknowledgment for retiring files protocol runs read, final fresh plans
# ---------------------------------------------------------------------------

NATIVE = "T2-iw-pre-noxi-s42"
PAPER16 = "T2-iw-ewc-pre-noxi-s42@16M--10x100--p0"


def _paper_reader(started: bool = True, tranche: str = "B7-paper") -> Path:
    """NATIVE (a paper iw-pretrain training) running with navigate_s16M.pt
    recorded, and PAPER16, a paper protocol run of it, planned on that file
    and, if ``started``, running (so it read the file). Its queue file is in
    todo/, as pm plan writes it. Returns the file."""
    from analysis.paper_memory.tests.fixtures_b4b5 import (make_parent, protocol_config,
                                                           registered_testset)
    sha = registered_testset()
    f = Path(make_parent(NATIVE, label="16M", status="running"))
    cfg = protocol_config("iw", store.read_manifest(NATIVE)["config"], sha,
                          pretraining=f"{NATIVE}@16M", train_kind="iw-pretrain")
    store.plan_run(PAPER16, "protocol", {"config": cfg, "testset_hash": sha, "final": True,
                                         "method": "ewc", "contract_kind": "iw-protocol",
                                         "parent_checkpoint": str(f)})
    if started:
        store.set_status(PAPER16, "running", job="5")
    launcher.todo_dir().mkdir(parents=True, exist_ok=True)
    rec = {"run_id": PAPER16, "tranche": tranche, "profile": "smoke-worker",
           "driver": "fake", "module": "analysis.paper_memory.tests.fake_driver",
           "args": ["--run-id", PAPER16, "--checkpoint", str(f),
                    "--pretraining", f"{NATIVE}@16M"],
           "config_hash": store.read_manifest(PAPER16)["config_hash"],
           "planned": store.now_iso(), "attempts": 0, "crashes": 0, "history": []}
    (launcher.todo_dir() / f"{PAPER16}.json").write_text(json.dumps(rec))
    return f


def _complete_paper16() -> None:
    """PAPER16 complete, its queue file in done/ as a worker leaves it."""
    from analysis.paper_memory.tests.fixtures_b4b5 import (patterned_blockend,
                                                           synthetic_per_update)
    store.write_record(PAPER16, store.BLOCKEND, patterned_blockend(10, 20))
    store.write_record(PAPER16, store.PER_UPDATE, synthetic_per_update(10, 100))
    store.set_status(PAPER16, "complete")
    launcher.done_dir().mkdir(parents=True, exist_ok=True)
    os.replace(launcher.todo_dir() / f"{PAPER16}.json",
               launcher.done_dir() / f"{PAPER16}.json")


def _new_attempt_writes(f: Path) -> None:
    """NATIVE's new attempt starts from update 0 and writes the file again."""
    if store.read_manifest(NATIVE)["status"] == "planned":
        store.set_status(NATIVE, "running", job="6")
    f.write_bytes(b"checkpoint of the new attempt (test)")
    store.record_checkpoint(NATIVE, f)


def _pm_plan():
    import argparse
    ap = argparse.ArgumentParser()
    launcher.register(ap.add_subparsers())

    def pm(*argv):
        args = ap.parse_args(["plan", *argv])
        return args.func(args)
    return pm


def test_a_fresh_rerun_lists_the_runs_it_would_supersede(tmp_path, slurm, capsys):
    """A fresh plan that retires a file protocol runs read is refused with
    the list of those runs (store.DependentsExist) and changes nothing;
    `pm plan --rerun RUN --fresh --supersede-dependents` goes ahead."""
    f = _paper_reader()
    _complete_paper16()
    store.set_status(NATIVE, "failed", reason="RuntimeError: a code error (test)",
                     cause="raised")
    pm = _pm_plan()
    assert pm("--supersede-dependents", "--reason", "x") == 1
    assert "--supersede-dependents goes with --rerun" in capsys.readouterr().err
    before = _store_bytes()
    with pytest.raises(launcher.LaunchError) as exc:
        launcher.rerun(NATIVE, "the bug corrupted the run (test)", fresh=True, out=_quiet)
    msg = str(exc.value)
    assert f"  - {PAPER16} (complete, read navigate_s16M.pt)" in msg
    assert (f"`pm plan --rerun {NATIVE} --fresh --supersede-dependents --reason TEXT`"
            in msg) and "Nothing changed" in msg
    assert pm("--rerun", NATIVE, "--fresh", "--reason", "bug (test)") == 1
    assert f"{PAPER16} (complete, read navigate_s16M.pt)" in capsys.readouterr().err
    assert _store_bytes() == before and f.exists()
    assert pm("--rerun", NATIVE, "--fresh", "--supersede-dependents", "--reason",
              "the bug corrupted the run (test)") == 0
    out = capsys.readouterr().out
    assert ("superseded by this rerun (1 protocol runs read its retired checkpoints):\n"
            f"  - {PAPER16} (complete, read navigate_s16M.pt)") in out
    m = store.read_manifest(NATIVE)
    acks = [h for h in m["history"] if "supersede_dependents" in h]
    assert m["status"] == "planned" and len(acks) == 1 and acks[0]["supersede_dependents"]["by"]
    assert not f.exists() and Path(m["retired_checkpoints"][-1]["retired_path"]).exists()
    ev = launcher.chain_events(NATIVE)[-1]
    assert ev["event"] == "rerun" and ev["superseded"] == [PAPER16]
    # Nothing retired is read now: the acknowledgment is refused, nothing changes.
    store.set_status(NATIVE, "running", job="7")
    store.set_status(NATIVE, "failed", reason="node lost (test)", cause="lost")
    before = _store_bytes()
    assert pm("--rerun", NATIVE, "--supersede-dependents", "--reason", "x (test)") == 1
    assert "--supersede-dependents" in capsys.readouterr().err
    assert _store_bytes() == before
    # beyond_limit and supersede_dependents need a run that was planned.
    assert pm("--rerun", "T2-iw-pre-noxi-s43", "--beyond-limit", "--reason", "x") == 1
    assert "is not in the store" in capsys.readouterr().err
    assert _store_bytes() == before


def test_a_superseded_run_is_planned_again_only_by_a_person(tmp_path, slurm):
    """A protocol run whose parent retired the file it read is left alone by
    the queue; `pm plan --rerun RUN --reason TEXT` plans it again, complete
    or not, once the parent records the file anew, without counting toward
    the resubmit limit, and returns its queue file to todo/."""
    f = _paper_reader()
    _complete_paper16()
    store.set_status(NATIVE, "failed", reason="RuntimeError: a code error (test)",
                     cause="raised")
    launcher.rerun(NATIVE, "start over (test)", fresh=True, supersede_dependents=True,
                   out=_quiet)
    m = store.read_manifest(PAPER16)
    assert store.superseded(m) is not None
    hold = launcher.queue_hold(PAPER16, m)
    assert hold.startswith("it is superseded (its parent ") and \
        f"`pm plan --rerun {PAPER16} --reason TEXT`" in hold
    # In todo/ too, the queue leaves it alone: no worker starts it or counts it.
    os.replace(launcher.done_dir() / f"{PAPER16}.json",
               launcher.todo_dir() / f"{PAPER16}.json")
    lines = []
    w = launcher.Worker("B7-paper", "smoke-worker", job="860", k=1,
                        end_time=time.time() + 600, code=None, claim_cutoff_s=1.0,
                        exit_margin_s=2.0, poll_s=0.2, out=lines.append)
    assert w.run() == 0 and w.records == []
    assert any(ln.startswith(f"leave      {PAPER16}: it is superseded") for ln in lines)
    assert launcher._cannot_start(PAPER16) == hold
    os.replace(launcher.todo_dir() / f"{PAPER16}.json",
               launcher.done_dir() / f"{PAPER16}.json")
    # Planned again before the parent records the file anew: refused.
    before = store.manifest_path(PAPER16).read_bytes()
    with pytest.raises(store.StoreError):
        launcher.rerun(PAPER16, "its parent ran again (test)", out=_quiet)
    assert store.manifest_path(PAPER16).read_bytes() == before
    assert (launcher.done_dir() / f"{PAPER16}.json").exists()
    _new_attempt_writes(f)
    lines = []
    launcher.rerun(PAPER16, "its parent ran again (test)", out=lines.append)
    m = store.read_manifest(PAPER16)
    assert m["status"] == "planned" and m["history"][-1]["superseded"]
    assert store._resubmissions(m) == [] and launcher.queue_hold(PAPER16, m) is None
    assert lines[0].startswith(f"rerun      {PAPER16}: planned again, on the new attempt "
                               "of its parent (it was superseded: its parent ")
    rec = json.loads((launcher.todo_dir() / f"{PAPER16}.json").read_text())
    assert rec["history"][-1]["event"] == "rerun" and rec["history"][-1]["superseded"]
    assert not (launcher.done_dir() / f"{PAPER16}.json").exists()


def test_a_run_whose_parent_retired_its_file_during_the_run_waits_then_reruns(
        tmp_path, slurm):
    """store.ParentRetired: the run ends failed, an infrastructure end. It
    waits in todo/ while its parent records no such file, and a worker plans
    it again (with the reason, not counted as a resubmission) once the
    parent has written the file again."""
    f = _paper_reader()
    store.set_status(NATIVE, "failed", reason="RuntimeError: a code error (test)",
                     cause="raised")
    launcher.rerun(NATIVE, "start over (test)", fresh=True, supersede_dependents=True,
                   out=_quiet)
    with pytest.raises(store.ParentRetired):
        store.set_status(PAPER16, "complete")
    m = store.read_manifest(PAPER16)
    assert m["status"] == "failed" and launcher.parent_end(m) == "parent_retired"
    assert m["reason"].startswith("parent checkpoint retired during the run: ")
    assert store.superseded(m) is not None and launcher.queue_hold(PAPER16, m) is None
    rec = launcher._queued_record(PAPER16)
    assert launcher.parent_wait(PAPER16, m, rec) == f"its parent training {NATIVE} is planned"
    store.set_status(NATIVE, "running", job="6")             # the new attempt, from u0
    wait = launcher.parent_wait(PAPER16, m, rec)
    assert wait.startswith(f"its parent training {NATIVE} retired navigate_s16M.pt at ") \
        and wait.endswith("and has not recorded it again")
    lines = []
    w = launcher.Worker("B7-paper", "smoke-worker", job="861", k=1,
                        end_time=time.time() + 600, code=None, claim_cutoff_s=1.0,
                        exit_margin_s=2.0, poll_s=0.2, out=lines.append)
    assert w.run() == 0 and w.records == []
    assert any(ln.startswith(f"wait       {PAPER16}: its parent training") for ln in lines)
    assert (launcher.todo_dir() / f"{PAPER16}.json").exists()
    assert store.read_manifest(PAPER16)["status"] == "failed"
    _new_attempt_writes(f)
    assert launcher._cannot_start(PAPER16) is None
    path = _claim("862", PAPER16)
    rec = json.loads(path.read_text())
    w = _worker("B7-paper", job="862")
    assert w._runnable(PAPER16, path, rec) is True           # its driver would start now
    m = store.read_manifest(PAPER16)
    assert m["status"] == "planned" and m["history"][-1]["superseded"]
    assert store._resubmissions(m) == []
    assert m["history"][-1]["reason"].startswith(
        "planned again after failed (parent checkpoint retired during the run: ")
    assert ("pm worker 862 reruns it on its parent's file: it ended failed with cause "
            "parent_retired (") in m["history"][-1]["reason"]
    assert (f"a parent-side end, not its own failure; its parent {NATIVE} records "
            "navigate_s16M.pt again") in m["history"][-1]["reason"]
    assert rec["history"][-1]["event"] == "planned_again"


def test_a_queued_run_waits_while_its_parent_has_not_written_its_file_again(tmp_path,
                                                                           slurm):
    """A planned protocol run whose parent retired its file (it never read
    it, so the fresh plan needs no acknowledgment) waits in todo/: B6's
    driver would plan it again as a no-op and its move to running would be
    refused."""
    f = _paper_reader(started=False)
    store.set_status(NATIVE, "failed", reason="RuntimeError: a code error (test)",
                     cause="raised")
    launcher.rerun(NATIVE, "start over (test)", fresh=True, out=_quiet)
    assert not f.exists()
    store.set_status(NATIVE, "running", job="6")
    wait = launcher._cannot_start(PAPER16)
    assert wait and "retired navigate_s16M.pt" in wait
    with pytest.raises(store.StoreError, match="does not exist; its training "
                       f"{NATIVE} says it retired its navigate_s16M.pt"):
        store.set_status(PAPER16, "running", job="8")
    assert launcher.parent_wait(PAPER16, None, launcher._queued_record(PAPER16)) == wait
    _new_attempt_writes(f)
    assert launcher._cannot_start(PAPER16) is None


def test_a_run_waits_while_its_running_parent_writes_its_file_again(tmp_path, slurm):
    """B7 round 15 (round 14 review): a parent continuation that writes a
    step-target file in place records its sha256 only after the write
    (store.record_checkpoint). A child that started in that window ended
    failed with cause parent_changed, and plan_run refuses it while the file
    differs from the record. So it waits in todo/ until the parent records
    the file, where before round 15 the next worker planned it again at once,
    was refused, and sent it to done/ for a person."""
    f = _paper_reader(started=True)
    f.write_bytes(b"navigate_s16M.pt written again in place, not yet recorded (test)")
    store.set_status(PAPER16, "failed", reason="ParentChanged: the parent wrote "
                     "navigate_s16M.pt again (test)", cause="parent_changed")
    m = store.read_manifest(PAPER16)
    assert launcher.parent_end(m) == "parent_changed" and launcher.queue_hold(PAPER16, m) is None
    with pytest.raises(store.StoreError, match=f"navigate_s16M.pt has sha256 [0-9a-f]+, not "
                       f"[0-9a-f]+, which its training {NATIVE} recorded"):
        store.plan_run(PAPER16, "protocol", launcher.replan_fields(m),
                       reason="planned again in the window (test)")
    # The parent's link is alive (its heartbeat's job is in squeue): it is
    # writing the file and records it after the write (B7 round 16 checks).
    slurm.jobs["4242"] = (launcher.link_name(NATIVE), "RUNNING")
    store.atomic_write_json(paths.run_dir(NATIVE) / store.HEARTBEAT,
                            {"job": "4242", "unix": time.time(), "every_s": 120.0,
                             "state": "running"})
    wait = launcher._cannot_start(PAPER16)
    assert wait and wait.startswith(f"its parent training {NATIVE} is running and "
                                    "navigate_s16M.pt has sha256 ")
    assert wait.endswith("it is writing the file again and records it after the write")
    assert launcher.parent_wait(PAPER16, None, launcher._queued_record(PAPER16)) == wait
    assert launcher.cannot_start_class(PAPER16) == ("parent_writing", wait)
    w = _worker("B7-paper", job="930")
    assert w.run() == 0
    assert w.records == []                             # not started, not refused
    rec = json.loads((launcher.todo_dir() / f"{PAPER16}.json").read_text())
    assert "outcome" not in rec and not (launcher.done_dir() / f"{PAPER16}.json").exists()
    assert store.read_manifest(PAPER16)["status"] == "failed"
    # B7 round 16 (round 15 review): the parent's link died between the
    # write and the record. The run still waits (the store refuses it on
    # that file), and the reason says the job is gone and the file is
    # unrecorded, where before it said the parent was writing it.
    del slurm.jobs["4242"]
    wait = launcher._cannot_start(PAPER16)
    assert wait.startswith(f"its parent training {NATIVE} is running in the store, but its "
                           "job 4242 is gone, and navigate_s16M.pt has sha256 ")
    assert "it wrote the file without recording it" in wait
    assert f"`pm launch TRANCHE --resume {NATIVE}`" in wait      # no training record
    assert launcher.cannot_start_class(PAPER16)[0] == "parent_dead"
    # B7 round 17 item 1: a parent a person stopped is named, and only a
    # person continues it (no watchdog resubmit).
    stop = _write_stop(NATIVE, "a wrong config (test)", shape="training")
    wait = launcher._cannot_start(PAPER16)
    assert wait.endswith(f"it wrote the file without recording it: "
                         f"{launcher.stop_reason(stop)}. Nothing continues the parent but a "
                         f"person (`pm launch TRANCHE --resume {NATIVE}`), which writes and "
                         "records the file again")
    assert "watchdog" not in wait and launcher.cannot_start_class(PAPER16)[0] == "parent_dead"
    launcher.stop_path(NATIVE).unlink()
    w = _worker("B7-paper", job="931")
    assert w.run() == 0 and w.records == []
    assert (launcher.todo_dir() / f"{PAPER16}.json").exists()
    assert store.read_manifest(PAPER16)["status"] == "failed"
    # No job in the heartbeat (a run outside Slurm): judged by its age.
    store.atomic_write_json(paths.run_dir(NATIVE) / store.HEARTBEAT,
                            {"job": None, "unix": time.time(), "every_s": 120.0})
    assert launcher._cannot_start(PAPER16).endswith(
        "it is writing the file again and records it after the write")
    store.atomic_write_json(paths.run_dir(NATIVE) / store.HEARTBEAT,
                            {"job": None, "unix": time.time() - 400.0, "every_s": 120.0})
    wait = launcher._cannot_start(PAPER16)
    assert "but its heartbeat names no job and is 40" in wait
    assert "s old (over three of its 120 s intervals)" in wait
    # The parent records the file: nothing to wait for, and the store plans it.
    store.record_checkpoint(NATIVE, f)
    assert launcher._cannot_start(PAPER16) is None
    store.plan_run(PAPER16, "protocol", launcher.replan_fields(m),
                   reason="planned again once the parent recorded the file (test)")
    assert store.read_manifest(PAPER16)["status"] == "planned"
    # A complete parent writes nothing more: a file that differs from its
    # record is a person's to look at, not a wait that would never end.
    f.write_bytes(b"navigate_s16M.pt changed after the parent completed (test)")
    assert launcher._cannot_start(PAPER16).startswith(f"its parent training {NATIVE} is "
                                                      "running")
    pm = store.read_manifest(NATIVE)
    pm["status"] = "complete"                   # as if it completed meanwhile (test)
    store.atomic_write_json(store.manifest_path(NATIVE), pm)
    assert launcher._cannot_start(PAPER16) is None


def test_a_parent_retired_end_goes_back_to_todo_and_its_reruns_are_bounded(
        tmp_path, ckpt, slurm):
    """A driver whose run ends failed by ParentRetired (the fake driver's
    parent-retired mode) returns the queue file to todo/, not done/. A run
    the store does not find superseded counts toward the limit, so the store
    refuses its third rerun."""
    ids = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0], name="B7-pret",
                         driver_args=["--fake-mode", "parent-retired"])
    rid = ids[0]
    for job in ("871", "872", "873"):
        w = _worker("B7-pret", job=job)
        assert w.run() == 0
        assert [(r["outcome"], r["to"]) for r in w.records] == [("parent_retired", "todo")]
        m = store.read_manifest(rid)
        assert launcher.parent_end(m) == "parent_retired"
    assert len(store._resubmissions(m)) == 2
    replans = [h["reason"] for h in m["history"] if h["status"] == "planned"][1:]
    assert [r.split(": ", 1)[0] for r in replans] == ["planned again after failed (parent "
                                                      "checkpoint retired during the run"] * 2
    assert all("reruns it on its parent's file: it ended failed with cause "
               "parent_retired (" in r for r in replans)
    w = _worker("B7-pret", job="874")
    assert w.run() == 0
    assert [(r["outcome"], r["to"]) for r in w.records] == []
    rec = json.loads((launcher.done_dir() / f"{rid}.json").read_text())
    assert rec["outcome"] == "refused" and "resubmitted 2 times" in rec["history"][-1]["why"]


def test_a_set_aside_that_stopped_part_way_names_the_fresh_plan(tmp_path, slurm,
                                                                monkeypatch):
    """After a set-aside the store refuses a continuation (FreshStartRequired)
    and, while the resume file is still in place, a fresh start too. pm
    launch and a stray link refuse and name the fresh plan, which finishes
    the set-aside; the next link starts fresh."""
    tp = _tranche(tmp_path, [_training(extra=["--transient_fail_at", "3"])])
    assert launcher.plan(tp, out=_quiet) == 0
    _launch(tp)
    batch = _only_batch()
    assert _link(slurm, monkeypatch, batch) == 0             # u1-u2, LINK_DONE
    assert _link(slurm, monkeypatch, batch) != 0             # u3 fails
    launcher.rerun(RID, "bad initialisation (test)", fresh=True, out=_quiet)
    m = store.read_manifest(RID)
    (moved,) = m["history"][-1]["set_aside"]
    os.rename(moved["to"], moved["from"])                    # as if the rename never ran
    m["history"][-1]["set_aside"] = []
    store.atomic_write_json(store.manifest_path(RID), m)
    resume = launcher.resume_path(RID)
    assert resume.exists()
    half = launcher.unfinished_set_aside(RID, store.read_manifest(RID))
    assert half and f"`pm plan --rerun {RID} --fresh --reason TEXT`" in half
    n = len(slurm.sbatches())
    rc, lines = _launch(tp)
    assert len(slurm.sbatches()) == n
    assert any("the set-aside stopped part way" in ln for ln in lines), lines
    starts = len([e for e in launcher.chain_events(RID) if e["event"] == "trainer_start"])
    assert _link(slurm, monkeypatch, batch) == 4             # a stray link: refused
    end = launcher.chain_events(RID)[-1]
    assert end["outcome"] == "refused" and "stopped part way" in end["note"]
    assert len([e for e in launcher.chain_events(RID)
                if e["event"] == "trainer_start"]) == starts
    launcher.rerun(RID, "finish the set-aside (test)", fresh=True, out=_quiet)
    assert not resume.exists()
    rc, lines = _launch(tp)
    assert len(slurm.sbatches()) == n + 1, lines
    assert _link(slurm, monkeypatch, batch) == 0             # fresh: u1-u2, LINK_DONE
    start = [e for e in launcher.chain_events(RID) if e["event"] == "trainer_start"][-1]
    assert start["mode"] == "fresh" and "--continue_from" not in start["argv"]


# ---------------------------------------------------------------------------
# B7 round 12: stops during a stop, the claim protocol for every queue write,
# old code's own batch, superseded runs with no result, the locks, RunBusy,
# the exit floor and Slurm's time limit
# ---------------------------------------------------------------------------

def _wait_for(cond, what: str, errors: list, timeout: float = 60.0) -> bool:
    t_end = time.time() + timeout
    while time.time() < t_end:
        if cond():
            return True
        time.sleep(0.05)
    errors.append(f"timed out waiting for {what}")
    return False


def test_a_driver_signalled_twice_while_it_records_its_stop_goes_back_to_todo(
        tmp_path, ckpt, slurm):
    """Item 1: Slurm signals every process of a worker job, and the worker then
    signals its drivers again. The second SIGTERM lands while the driver writes
    its killed record (--fake-kill-delay). Since store round 13 the driver's
    handler (a copy of protocol._sigterm_handler) ignores it, so the driver
    records killed with cause signal and exits 143; the run goes back to
    todo/ and does not count as a crash. A driver without that handler exits
    1 with the run still running, which the worker marks killed
    (test_classify_run_end's rows with exit 1, running and a stop)."""
    (rid,) = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0], name="B7-term",
                            driver_args=["--fake-seconds", "120", "--fake-kill-delay", "3"])
    w = _worker("B7-term", k=1)
    errors = []

    def slurm_signals():
        try:
            if _wait_for(lambda: rid in w.running
                         and launcher._heartbeat(rid).get("update") is not None,
                         "the driver's first heartbeat", errors):
                os.kill(w.running[rid].proc.pid, signal.SIGTERM)   # Slurm's, to the driver
                time.sleep(0.5)                                     # in its killed handler now
                os.kill(os.getpid(), signal.SIGTERM)                # Slurm's, to the worker
        except Exception as exc:                                    # noqa: BLE001
            errors.append(repr(exc))

    th = threading.Thread(target=slurm_signals, daemon=True)
    th.start()
    assert w.run() == 143
    th.join(10)
    assert errors == []
    assert [(r["rc"], r["outcome"], r["to"]) for r in w.records] == [(143, "killed", "todo")]
    m = store.read_manifest(rid)
    assert m["status"] == "killed" and store.end_cause(m) == "signal"
    assert m["reason"].startswith("signal 15")    # the driver's own record
    assert len([h for h in m["history"] if h["status"] == "killed"]) == 1
    rec = json.loads((launcher.todo_dir() / f"{rid}.json").read_text())
    assert rec["crashes"] == 0 and rec["history"][-1]["outcome"] == "killed"
    log = (launcher.worker_log_dir("7001") / f"{rid}.log").read_text()
    assert "Traceback" not in log                 # the second SIGTERM was ignored


def test_claim_file_refuses_an_existing_destination(tmp_path):
    """Item 2: a claim never replaces a file (a rename would, and the queue
    would then hold the run twice); the source goes back in place."""
    todo, mine = tmp_path / "todo", tmp_path / "claimed" / "7002"
    todo.mkdir()
    mine.mkdir(parents=True)
    (todo / "r.json").write_text('{"from": "todo"}')
    (mine / "r.json").write_text('{"from": "mine"}')
    assert launcher.claim_file(todo / "r.json", mine / "r.json") is False
    assert json.loads((todo / "r.json").read_text()) == {"from": "todo"}
    assert json.loads((mine / "r.json").read_text()) == {"from": "mine"}
    assert sorted(os.listdir(mine)) == ["r.json"] and sorted(os.listdir(todo)) == ["r.json"]
    (mine / "r.json").unlink()
    assert launcher.claim_file(todo / "r.json", mine / "r.json") is True
    assert not list(todo.iterdir()) and sorted(os.listdir(mine)) == ["r.json"]
    assert launcher.claim_file(todo / "r.json", mine / "r.json") is False   # gone: lost


def test_a_rerun_racing_a_workers_claim(tmp_path, ckpt, slurm, monkeypatch):
    """Item 2: pm plan --rerun takes the queue file by renaming it to its
    private name before it plans the run again. A worker that claims the file
    first wins and the rerun changes nothing, with a message, not a
    traceback. While the rerun holds the file no worker can claim it, pm plan
    does not queue the run again, and a second rerun refuses."""
    (rid,) = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0], name="B7-rr")
    tp = tmp_path / "B7-rr.yaml"
    store.set_status(rid, "running", job="1")
    store.set_status(rid, "killed", reason="preempted (test)", cause="signal")
    q = launcher.todo_dir() / f"{rid}.json"
    assert q.exists()
    mine = launcher.claimed_dir("891")
    mine.mkdir(parents=True)
    real_find = launcher.find_queue_file

    def find_then_a_worker_claims(run_id):
        p = real_find(run_id)
        # The worker claims after the look rerun makes for its rename. Round
        # 19b: run_hold looks first, through run_tranche (a protocol run's
        # queue file names its tranche), and that look only reads.
        if sys._getframe(1).f_code.co_name == "rerun":
            assert launcher.claim_file(q, mine / q.name)
        return p

    monkeypatch.setattr(launcher, "find_queue_file", find_then_a_worker_claims)
    before = store.manifest_path(rid).read_bytes()
    with pytest.raises(launcher.LaunchError, match="moved while pm plan --rerun took it"):
        launcher.rerun(rid, "preempted (test)", out=_quiet)
    monkeypatch.setattr(launcher, "find_queue_file", real_find)
    assert store.manifest_path(rid).read_bytes() == before
    assert (mine / q.name).exists() and not list(launcher.todo_dir().iterdir())
    os.rename(mine / q.name, q)                    # the worker returned it

    # The other order: the rerun holds the file while it plans the run again.
    real_plan = store.plan_run
    seen = {}

    def plan_while_held(run_id, *a, **kw):
        if run_id == rid and not seen:
            held = q.with_name(q.name + launcher.MOVING)
            seen["found"] = launcher.find_queue_file(rid)
            seen["claimed"] = _worker("B7-rr", job="892")._claim_next()
            lines = []
            seen["plan"] = launcher.plan(tp, out=lines.append)
            seen["lines"] = lines
            seen["todo"] = sorted(p.name for p in launcher.todo_dir().iterdir())
            with pytest.raises(launcher.LaunchError, match="private name a pm plan --rerun"):
                launcher.rerun(rid, "a second rerun (test)", out=_quiet)
            seen["held"] = held.exists()
        return real_plan(run_id, *a, **kw)

    monkeypatch.setattr(store, "plan_run", plan_while_held)
    launcher.rerun(rid, "preempted (test)", out=_quiet)
    monkeypatch.setattr(store, "plan_run", real_plan)
    assert seen["found"] == q.with_name(q.name + launcher.MOVING) and seen["held"]
    assert seen["claimed"] is None and seen["plan"] == 0
    assert seen["todo"] == [q.name + launcher.MOVING]
    assert any(ln.startswith(f"left       {rid}: its queue file is at ") for ln in seen["lines"])
    assert sorted(p.name for p in launcher.todo_dir().iterdir()) == [q.name]
    m = store.read_manifest(rid)
    assert m["status"] == "planned"
    assert json.loads(q.read_text())["history"][-1]["event"] == "rerun"


def test_a_failed_rerun_puts_the_queue_file_back(tmp_path, ckpt, slurm, monkeypatch):
    (rid,) = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0], name="B7-rb",
                            driver_args=["--fake-mode", "fail"])
    assert _worker("B7-rb").run() == 0
    q = launcher.done_dir() / f"{rid}.json"
    before = q.read_bytes()

    def boom(*a, **kw):
        raise store.StoreError("refused (test)")

    monkeypatch.setattr(store, "plan_run", boom)
    with pytest.raises(store.StoreError, match="refused"):
        launcher.rerun(rid, "test", out=_quiet)
    assert q.read_bytes() == before and sorted(os.listdir(q.parent)) == [q.name]


def _plan_in_child(tp: str, go, q) -> None:
    try:
        go.wait()
        lines = []
        rc = launcher.plan(tp, out=lines.append)
        q.put((rc, lines))
    except BaseException as exc:                    # noqa: BLE001 -- reported to the test
        q.put((repr(exc), []))


def test_two_pm_plans_at_once_queue_each_run_once(tmp_path, ckpt, slurm, monkeypatch):
    """Items 2 and round 13's 4: pm plan creates a queue file exclusively (a
    temporary file, then a hard link that fails on an existing name), so a
    file another process created meanwhile is never replaced, and the plan
    says so. One pm plan runs at a time (queue/plan.lock): of two at once,
    one plans and the other refuses or finds the runs queued."""
    ids = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0, 1], name="B7-pp")
    tp = tmp_path / "B7-pp.yaml"
    todo = launcher.todo_dir()
    for rid in ids:
        (todo / f"{rid}.json").unlink()
    # Another process writes each file just before this plan does: for
    # ids[0] the same record, for ids[1] a different one.
    real = launcher._create_exclusive

    def the_other_first(dest, obj):
        if dest.parent == todo:
            other = dict(obj) if dest.name == f"{ids[0]}.json" else dict(obj, args=["--other"])
            dest.write_text(json.dumps(other))
        return real(dest, obj)

    monkeypatch.setattr(launcher, "_create_exclusive", the_other_first)
    lines = []
    assert launcher.plan(tp, out=lines.append) == 0
    monkeypatch.setattr(launcher, "_create_exclusive", real)
    assert any(ln.startswith(f"unchanged  {ids[0]}: another process queued it in ")
               and ln.endswith("with the same record") for ln in lines), lines
    assert any(ln.startswith(f"left       {ids[1]}: another process queued it differently")
               for ln in lines), lines
    assert json.loads((todo / f"{ids[1]}.json").read_text())["args"] == ["--other"]
    assert sorted(p.name for p in todo.iterdir()) == sorted(f"{r}.json" for r in ids)
    assert not (launcher.paths.queue_dir() / launcher.PLAN_LOCK).exists()

    # Two processes at once.
    for rid in ids:
        (todo / f"{rid}.json").unlink()
    ctx = mp.get_context("fork")
    go, q = ctx.Event(), ctx.Queue()
    procs = [ctx.Process(target=_plan_in_child, args=(str(tp), go, q)) for _ in range(2)]
    for p in procs:
        p.start()
    go.set()
    outs = [q.get(timeout=180), q.get(timeout=180)]
    for p in procs:
        p.join(timeout=60)
    for rc, _ in outs:
        assert rc == 0 or ("LaunchError" in rc and "plan.lock is held by pid" in rc), outs
    assert 0 in [rc for rc, _ in outs], outs
    for rid in ids:
        assert sum(ln == f"queued     {rid}" for _, o in outs for ln in o) == 1, outs
    assert sorted(p.name for p in todo.iterdir()) == sorted(f"{r}.json" for r in ids)


def test_one_pm_plan_at_a_time(tmp_path, ckpt, slurm, monkeypatch):
    """Round 13, item 4: without the plan lock, two pm plans could both find
    no queue file for a run; a worker claimed the first one's file from todo/
    before the second created its own, and the run was in claimed/7100/ and
    todo/. pm plan holds queue/plan.lock for the whole plan, so the second
    refuses while the first runs, and run again it finds the claim."""
    (rid,) = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0], name="B7-pl")
    tp = tmp_path / "B7-pl.yaml"
    q = launcher.todo_dir() / f"{rid}.json"
    q.unlink()
    lock = launcher.paths.queue_dir() / launcher.PLAN_LOCK
    mine = launcher.claimed_dir("7100")
    mine.mkdir(parents=True)
    real = launcher._create_exclusive
    seen = {}

    def created_then_claimed(dest, obj):
        ok = real(dest, obj)
        if dest == q and not seen:
            seen["lock"] = json.loads(lock.read_text())
            assert launcher.claim_file(q, mine / q.name)          # a worker claims it
            with pytest.raises(launcher.LaunchError, match="plan.lock is held by pid "
                               f"{os.getpid()} on {socket.gethostname()}"):
                launcher.plan(tp, out=_quiet)                     # the second pm plan
            seen["refused"] = True
        return ok

    monkeypatch.setattr(launcher, "_create_exclusive", created_then_claimed)
    lines = []
    assert launcher.plan(tp, out=lines.append) == 0
    monkeypatch.setattr(launcher, "_create_exclusive", real)
    assert seen["refused"] and seen["lock"]["what"] == "pm plan"
    assert f"queued     {rid}" in lines and not lock.exists()
    lines = []
    assert launcher.plan(tp, out=lines.append) == 0               # run again: it finds the claim
    assert not q.exists() and sorted(os.listdir(mine)) == [q.name]
    assert not any(ln.startswith(f"queued     {rid}") for ln in lines), lines
    # A lock its process left on this host is stale and taken over.
    lock.write_text(json.dumps({"what": "pm plan", "host": socket.gethostname(),
                                "pid": 2 ** 22 + 12345, "time": "t", "restart": None}))
    assert launcher.plan(tp, out=_quiet) == 0 and not lock.exists()


def test_a_queue_file_moving_from_a_claim_to_done_is_found(tmp_path, ckpt, slurm,
                                                          monkeypatch):
    """Round 13, item 4: one look for a queue file goes todo/, done/, then the
    claim directories; a worker that moves the file from its claim to done/
    between the two is looked for again, not missed, so pm plan does not
    queue the run a second time."""
    (rid,) = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0], name="B7-md")
    name = f"{rid}.json"
    mine = launcher.claimed_dir("7101")
    mine.mkdir(parents=True)
    os.rename(launcher.todo_dir() / name, mine / name)
    real = launcher.claimed_dir
    moved = []

    def claims_dir(job=None):
        if job is None and not moved:
            # The worker's move_claim to done/ lands after the look passed
            # done/ and before it reaches the claim directories.
            assert launcher.move_claim(mine / name, {"run_id": rid, "outcome": "refused"},
                                       launcher.done_dir() / name)
            moved.append(1)
        return real(job)

    monkeypatch.setattr(launcher, "claimed_dir", claims_dir)
    assert launcher.find_queue_file(rid) == launcher.done_dir() / name
    assert moved
    assert launcher.find_queue_file("smoke--nothing-here") is None


def test_a_queue_file_between_two_names_is_still_found(tmp_path, ckpt, slurm):
    """Item 2: while a worker claims, rewrites or returns a file it has its
    private name in the claim directory; pm plan finds it there and does not
    queue the run a second time."""
    (rid,) = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0], name="B7-mv")
    d = launcher.claimed_dir("897")
    d.mkdir(parents=True)
    mid = d / f"{rid}.json{launcher.MOVING}"
    os.rename(launcher.todo_dir() / f"{rid}.json", mid)
    assert launcher.find_queue_file(rid) == mid
    lines = []
    assert launcher.plan(tmp_path / "B7-mv.yaml", out=lines.append) == 0
    assert not list(launcher.todo_dir().iterdir())
    assert any(ln.startswith(f"left       {rid}: its queue file is at {mid}") for ln in lines)
    store.set_status(rid, "running", job="897")
    store.set_status(rid, "killed", reason="preempted (test)", cause="signal")
    with pytest.raises(launcher.LaunchError, match="worker job 897 holds its queue file"):
        launcher.rerun(rid, "test", out=_quiet)


def test_a_training_of_old_code_resumes_from_its_own_batch(tmp_path, slurm, monkeypatch):
    """Item 3: a chain finishes on the code it started with. pm launch submits
    the next link of a training that ran older code from the snapshot of the
    newest batch of that code on disk; with none on disk it refuses and names
    the snapshot that is gone. Round 13, item 6: only the snapshot comes from
    the old batch. The link's settings (partition, time, exit margin,
    resume_every) come from the profile as pm launch checks it now, in a
    batch record that keeps the old record's fields, so the old launcher
    can read it."""
    tp = _tranche(tmp_path, [_training()])
    assert launcher.plan(tp, out=_quiet) == 0
    old = "a" * 40
    old_snap = tmp_path / "snap_old"
    old_snap.symlink_to(launcher.REPO_ROOT)      # the old snapshot holds the same trainer
    new = {"sha": SHA, "branch": "test", "snapshot": str(launcher.REPO_ROOT), "dirty": False}

    def at(code, hour):
        monkeypatch.setattr(launcher, "snapshot", lambda tag, root=None: dict(code))
        monkeypatch.setattr(launcher, "_now", lambda: datetime(2026, 12, 2, hour, 0))

    at({"sha": old, "branch": "t", "snapshot": str(old_snap), "dirty": False}, 10)
    _launch(tp)
    old_batch = "B7-test-20261202-100000"
    # As a launcher from before round 12 wrote it: no update_min, and link
    # settings that today's checks refuse.
    bpath = launcher.batches_dir() / f"{old_batch}.json"
    b = json.loads(bpath.read_text())
    p = b["profiles"]["smoke-train"]
    del p["update_min"]
    p.update(exit_min=[5, 3], resume_every=7, partitions=["pi_fiete"], time_min=12)
    bpath.write_text(json.dumps(b))
    assert _link(slurm, monkeypatch, old_batch) == 0          # u1-u2 on the old code
    assert store.read_manifest(RID)["code"]["sha"] == old
    first = [e for e in launcher.chain_events(RID) if e["event"] == "trainer_start"][-1]
    assert first["argv"][first["argv"].index("--resume_every") + 1] == "7"
    slurm.jobs.clear()                                        # link 2's job was lost
    at(new, 11)
    n = len(slurm.sbatches())
    rc, lines = _launch(tp)
    assert len(slurm.sbatches()) == n + 1, lines
    derived = f"B7-test-20261202-110000-code-{old[:12]}"
    args, script = slurm.sbatches()[-1]
    assert f"cd {old_snap}" in script and f"--batch {derived}" in script
    now = launcher.PROFILES["smoke-train"]
    assert f"--partition={','.join(now.partitions)}" in args
    assert f"--time={launcher._hms(now.time_min)}" in args
    rec = json.loads((launcher.batches_dir() / f"{derived}.json").read_text())
    assert rec["code"] == b["code"] and rec["code_of"] == old_batch
    assert sorted(rec["profiles"]["smoke-train"]) == sorted(p)    # the old record's fields
    assert rec["profiles"]["smoke-train"]["exit_min"] == list(now.exit_min)
    assert rec["profiles"]["smoke-train"]["resume_every"] == now.resume_every
    sub = [e for e in launcher.chain_events(RID) if e["event"] == "submitted"][-1]
    assert sub["batch"] == derived and sub["reason"] == "chain resumed"
    assert any(ln.startswith(f"code       {RID}: it ran code {old[:12]}, so its next link "
                             f"runs from the snapshot of batch {old_batch}")
               and f"(batch {derived})" in ln for ln in lines), lines
    # Every snapshot of that code gone: refused, naming it.
    slurm.jobs.clear()
    old_snap.unlink()
    at(new, 12)
    rc, lines = _launch(tp)
    assert len(slurm.sbatches()) == n + 1
    assert any(ln.startswith(f"refuse     {RID}: it ran code {old}") and
               f"(the newest, {derived}, had {old_snap})" in ln for ln in lines), lines
    # Back on disk: the next link runs from it, with today's exit margin and
    # resume_every, and finishes the training.
    old_snap.symlink_to(launcher.REPO_ROOT)
    at(new, 13)
    _launch(tp)
    assert len(slurm.sbatches()) == n + 2
    derived = f"B7-test-20261202-130000-code-{old[:12]}"
    assert f"--batch {derived}" in slurm.sbatches()[-1][1]
    assert _link(slurm, monkeypatch, derived) == 0
    m = store.read_manifest(RID)
    assert m["status"] == "complete" and m["code"]["sha"] == old
    last = [e for e in launcher.chain_events(RID) if e["event"] == "trainer_start"][-1]
    flags = last["argv"]
    assert flags[flags.index("--resume_every") + 1] == str(now.resume_every)
    assert flags[flags.index("--exit_before_slurm_end_min") + 1] == launcher._num(
        now.exit_min_for(2))


@pytest.mark.parametrize("end, reruns", [("killed", True), ("failed", False)])
def test_a_superseded_run_with_no_result_reruns_by_itself(tmp_path, slurm, end, reruns):
    """Item 4: a superseded protocol run with no result (killed here; a
    ParentRetired end in the tests above) goes on by itself: it waits while
    its parent records no such file, then a worker plans it again, not as a
    resubmission. One that failed for its own reasons waits for a person, as
    a complete one does."""
    f = _paper_reader()                                       # PAPER16 running
    store.set_status(NATIVE, "failed", reason="RuntimeError: a code error (test)",
                     cause="raised")
    launcher.rerun(NATIVE, "start over (test)", fresh=True, supersede_dependents=True,
                   out=_quiet)
    why = "signal 15 (preempted, test)" if end == "killed" else "RuntimeError: its own (test)"
    store.set_status(PAPER16, end, reason=why,
                     cause="signal" if end == "killed" else "raised")
    m = store.read_manifest(PAPER16)
    assert store.superseded(m) is not None
    hold = launcher.queue_hold(PAPER16, m)
    store.set_status(NATIVE, "running", job="6")
    _new_attempt_writes(f)
    path = _claim("863", PAPER16)
    rec = json.loads(path.read_text())
    lines = []
    w = launcher.Worker("B7-paper", "smoke-worker", job="863", k=1,
                        end_time=time.time() + 600, code=None, claim_cutoff_s=1.0,
                        exit_margin_s=2.0, poll_s=0.2, out=lines.append)
    if not reruns:
        assert hold.startswith("it is superseded (") and "pm plan --rerun" in hold
        assert w._runnable(PAPER16, path, rec) is False
        assert (launcher.todo_dir() / f"{PAPER16}.json").exists()
        assert any(ln.startswith(f"leave      {PAPER16}: it is superseded") for ln in lines)
        assert store.read_manifest(PAPER16)["status"] == "failed"
        return
    assert hold is None
    assert w._runnable(PAPER16, path, rec) is True
    m = store.read_manifest(PAPER16)
    assert m["status"] == "planned" and m["history"][-1]["superseded"]
    assert store._resubmissions(m) == []
    assert m["history"][-1]["reason"].startswith(f"planned again after killed ({why}): "
                                                 "pm worker 863 reruns it: it was killed")
    assert rec["history"][-1]["event"] == "planned_again"


def _paper16_queue(f: Path, *driver_args: str) -> None:
    """PAPER16's queue file with the fake driver's whole command line;
    --fake-planned runs the manifest as planned (the fake cannot build a
    paper run's config)."""
    rec = launcher._queued_record(PAPER16)
    rec["args"] = ["--run-id", PAPER16, "--checkpoint", str(f), "--pretraining",
                   f"{NATIVE}@16M", "--stream", "42", "--protocol-seed", "0",
                   "--n-arenas", "10", "--episodes", "100", "--fake-blockend", "20",
                   "--fake-planned", *driver_args]
    (launcher.todo_dir() / f"{PAPER16}.json").write_text(json.dumps(rec))


def test_a_parent_retired_end_through_a_worker(tmp_path, slurm):
    """Item 4, end to end: a real store.ParentRetired through Worker._finish.
    While the fake driver runs PAPER16, its parent is planned again fresh
    and retires the file PAPER16 read; the store ends PAPER16 failed at its
    move to complete, and the worker returns it to todo/ as parent_retired.
    Once the parent writes the file again, the next worker plans it again
    (not a resubmission) and runs it to complete."""
    f = _paper_reader(started=False)
    _paper16_queue(f, "--fake-seconds", "6")
    errors = []

    def retire_during_the_run():
        try:
            if _wait_for(lambda: store.read_manifest(PAPER16)["status"] == "running",
                         "PAPER16 to run", errors):
                store.set_status(NATIVE, "failed", reason="RuntimeError: a code error (test)",
                                 cause="raised")
                launcher.rerun(NATIVE, "start over (test)", fresh=True,
                               supersede_dependents=True, out=_quiet)
        except Exception as exc:                                    # noqa: BLE001
            errors.append(repr(exc))

    th = threading.Thread(target=retire_during_the_run, daemon=True)
    th.start()
    w = _worker("B7-paper", job="880", k=1)
    assert w.run() == 0
    th.join(30)
    assert errors == []
    assert [(r["rc"], r["outcome"], r["to"]) for r in w.records] == [
        (1, "parent_retired", "todo")]
    m = store.read_manifest(PAPER16)
    assert m["status"] == "failed" and launcher.parent_end(m) == "parent_retired"
    assert store.superseded(m) is not None and not f.exists()
    rec = json.loads((launcher.todo_dir() / f"{PAPER16}.json").read_text())
    assert rec["history"][-1]["outcome"] == "parent_retired" and rec["crashes"] == 0
    _new_attempt_writes(f)
    w = _worker("B7-paper", job="881", k=1)
    assert w.run() == 0
    assert [(r["outcome"], r["to"]) for r in w.records] == [("complete", "done")]
    m = store.read_manifest(PAPER16)
    assert m["status"] == "complete" and store._resubmissions(m) == []
    replan = [h for h in m["history"] if h["status"] == "planned"][-1]
    assert ("pm worker 881 reruns it on its parent's file: it ended failed with "
            "cause parent_retired (") in replan["reason"]


def test_set_aside_and_retired_files_are_not_checkpoints(tmp_path, slurm, monkeypatch):
    """Item 5: a resume point the store set aside and a file it retired are
    kept for good; a fresh start does not train over them, so they never
    make a planned training's fresh start refuse."""
    tp = _tranche(tmp_path, [_training()])
    assert launcher.plan(tp, out=_quiet) == 0
    ck = paths.run_dir(RID) / "ckpts"
    aside = ck / "resume.set_aside.20261203T101500Z"
    aside.mkdir(parents=True)
    (aside / "latest.pt").write_bytes(b"set aside (test)")
    # The names store._set_aside_retired gives: <path>.retired.<UTC time>,
    # then .1, .2 when that name is taken.
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    for n in ("", ".1"):
        (ck / f"navigate_s500K.pt{store.RETIRED_SUFFIX}{stamp}{n}").write_bytes(b"retired")
    assert launcher.checkpoint_files(RID) == []
    step = ck / "navigate_s2M.pt"
    step.write_bytes(b"a step target (test)")
    assert launcher.checkpoint_files(RID) == [step]
    step.unlink()
    rc, lines = _launch(tp)
    assert len(slurm.sbatches()) == 1, lines
    assert _link(slurm, monkeypatch, _only_batch()) == 0
    start = [e for e in launcher.chain_events(RID) if e["event"] == "trainer_start"][-1]
    assert start["mode"] == "fresh"
    assert (aside / "latest.pt").read_bytes() == b"set aside (test)"


def test_one_worker_per_claim_directory(tmp_path, ckpt, slurm, monkeypatch):
    """Item 7: a worker holds claimed/<job>/.worker.lock (host, pid, Slurm
    restart count). A second pm worker with the same job id refuses before
    it touches anything. A lock whose process is gone on this host, or one
    an earlier start of a requeued job left, is taken over."""
    (rid,) = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0], name="B7-lock")
    d = launcher.claimed_dir("895")
    held = _claim("895", rid)
    lp = d / launcher.WORKER_LOCK
    lock = launcher.take_lock(lp, "pm worker 895")          # this process: alive
    with pytest.raises(launcher.LaunchError,
                       match=f"held by pid {os.getpid()} on {socket.gethostname()}"):
        _worker("B7-lock", job="895").run()
    assert held.exists() and not (launcher.workers_dir() / "895").exists()
    assert store.read_manifest(rid)["status"] == "planned"
    launcher.drop_lock(lp, lock)
    assert not lp.exists()
    # Its process is gone on this host: taken over.
    p = subprocess.Popen(["true"])
    p.wait()
    lp.write_text(json.dumps({"what": "pm worker 895", "host": socket.gethostname(),
                              "pid": p.pid, "time": "t", "restart": None}))
    w = _worker("B7-lock", job="895")
    assert w.run() == 0
    assert [r["outcome"] for r in w.records] == ["complete"]   # its own earlier claim
    assert not d.exists()
    # A requeued job (restart 1) on another host, after its first start (0:
    # Slurm sets SLURM_RESTART_COUNT only from the first requeue on).
    assert launcher._restart_count() is None                  # outside Slurm
    monkeypatch.setenv("SLURM_JOB_ID", "896")
    assert launcher._restart_count() == "0"
    monkeypatch.setenv("SLURM_RESTART_COUNT", "1")
    d6 = launcher.claimed_dir("896")
    for restart, ok in (("0", True), ("1", False)):
        d6.mkdir(parents=True)
        (d6 / launcher.WORKER_LOCK).write_text(json.dumps(
            {"what": "pm worker 896", "host": "node-elsewhere", "pid": 1, "time": "t",
             "restart": restart}))
        if ok:
            assert _worker("B7-lock", job="896").run() == 0
            assert not d6.exists()
        else:
            with pytest.raises(launcher.LaunchError,
                               match="held by pid 1 on node-elsewhere .*restart 1"):
                _worker("B7-lock", job="896").run()
            assert (d6 / launcher.WORKER_LOCK).exists()


def test_one_pm_launch_at_a_time(tmp_path, ckpt, slurm):
    """Item 8: pm launch holds queue/launch.lock for the whole launch; a
    second one refuses before it snapshots or submits. A dry run takes no
    lock."""
    _plan_protocol(tmp_path, ckpt, protocol_seeds=[0], name="B7-ll")
    tp = tmp_path / "B7-ll.yaml"
    lp = paths.queue_dir() / launcher.LAUNCH_LOCK
    lock = launcher.take_lock(lp, "pm launch")
    with pytest.raises(launcher.LaunchError) as exc:
        _launch(tp, k=1)
    assert str(exc.value).startswith(f"pm launch: {lp} is held by pid {os.getpid()} on "
                                     f"{socket.gethostname()}")
    assert slurm.sbatches() == [] and slurm.snapshots == []
    rc, lines = _launch(tp, k=1, dry_run=True)
    assert rc == 0 and slurm.sbatches() == []
    launcher.drop_lock(lp, lock)
    rc, lines = _launch(tp, k=1)
    assert rc == 0 and len(slurm.sbatches()) == 1 and not lp.exists()


def test_a_link_the_store_refuses_to_start_puts_its_log_link_back(tmp_path, slurm,
                                                                 monkeypatch):
    """Item 9: run_link links the run's log and records trainer_start before
    the trainer's store start. When the store refuses that start (RunBusy),
    the link puts the log link back (or removes it), records the end as busy,
    and links_run does not count it."""
    tp = _tranche(tmp_path, [_training()])
    assert launcher.plan(tp, out=_quiet) == 0
    _launch(tp)
    batch = _only_batch()
    log = paths.run_dir(RID) / "log"
    monkeypatch.setenv("PM_FAKE_TRAINER_BUSY", "1")
    assert _link(slurm, monkeypatch, batch) != 0
    assert not log.is_symlink() and not log.exists()
    end = launcher.chain_events(RID)[-1]
    assert end["event"] == "link_end" and end["outcome"] == "busy" and end["link"] == 1
    assert launcher.links_run(RID) == 0 and store.read_manifest(RID)["status"] == "planned"
    assert len(slurm.sbatches()) == 1
    monkeypatch.delenv("PM_FAKE_TRAINER_BUSY")
    assert _link(slurm, monkeypatch, batch) == 0                # link 1: u1-u2, LINK_DONE
    job1 = slurm.last
    assert os.readlink(log) == str(launcher.slurm_log(job1))
    monkeypatch.setenv("PM_FAKE_TRAINER_BUSY", "1")
    assert _link(slurm, monkeypatch, batch) != 0                # link 2's job, refused
    assert os.readlink(log) == str(launcher.slurm_log(job1))
    assert launcher.links_run(RID) == 1 and len(slurm.sbatches()) == 2
    monkeypatch.delenv("PM_FAKE_TRAINER_BUSY")
    assert _link(slurm, monkeypatch, batch) == 0                # link 2 by hand
    starts = [e for e in launcher.chain_events(RID) if e["event"] == "trainer_start"]
    assert [e["link"] for e in starts] == [1, 1, 2, 2]
    assert store.read_manifest(RID)["status"] == "complete"


def test_a_retired_file_busy_start_submits_the_next_link(tmp_path, slurm, monkeypatch):
    """Round 13, item 3: a start the store refuses with RetiredFileBusy (it
    could not rename a retired checkpoint aside) submits the next link, which
    tries again; the store fails the run at the start after
    RETIRED_RENAME_REFUSALS refusals in a row, and the chain ends there as a
    code error. Any other RunBusy still waits for a person (the test above)."""
    tp = _tranche(tmp_path, [_training()])
    assert launcher.plan(tp, out=_quiet) == 0
    _launch(tp)
    batch = _only_batch()
    assert _link(slurm, monkeypatch, batch) == 0                # link 1: u1-u2, LINK_DONE
    assert len(slurm.sbatches()) == 2
    monkeypatch.setenv("PM_FAKE_TRAINER_RETIRED_BUSY", "1")
    n_max = store.RETIRED_RENAME_REFUSALS
    for n in range(1, n_max + 1):
        assert _link(slurm, monkeypatch, batch) != 0
        ev = launcher.chain_events(RID)
        end = [e for e in ev if e["event"] == "link_end"][-1]
        assert (end["outcome"], end["link"], end["retired_rename_refused"]) == ("busy", 2, n)
        assert f"refusal {n} of {n_max}" in end["note"]
        sub = [e for e in ev if e["event"] == "submitted"][-1]
        assert sub["link"] == 2 and f"(refusal {n} of {n_max})" in sub["reason"]
        assert len(slurm.sbatches()) == 2 + n
        m = store.read_manifest(RID)
        assert m["status"] == "running" and m["history"][-1]["retired_rename_refused"] == n
    assert _link(slurm, monkeypatch, batch) != 0                # the store fails the run
    m = store.read_manifest(RID)
    assert m["status"] == "failed" and "RETIRED_RENAME_REFUSALS" in m["reason"]
    end = [e for e in launcher.chain_events(RID) if e["event"] == "link_end"][-1]
    assert end["outcome"] == "code_error" and len(slurm.sbatches()) == 2 + n_max
    assert launcher.links_run(RID) == 2


def test_a_resume_mark_still_answers_after_a_refused_start(tmp_path, slurm, monkeypatch):
    """Round 13, item 2: a start refused with RetiredFileBusy logs a history
    entry and leaves the failure the resume mark answers in place (store
    round 12). The launcher asks the store which failure that is, so pm
    launch and the next link still see the mark, and the store refuses a
    second mark for the same failure, as it should."""
    tp = _tranche(tmp_path, [_training(extra=["--fail_at", "3"])])
    assert launcher.plan(tp, out=_quiet) == 0
    _launch(tp)
    batch = _only_batch()
    assert _link(slurm, monkeypatch, batch) == 0                # link 1: u1-u2, LINK_DONE
    assert _link(slurm, monkeypatch, batch) != 0                # link 2 fails at u3
    assert store.read_manifest(RID)["status"] == "failed"
    store.mark_resume(RID, "a transient failure (test)")
    monkeypatch.setenv("PM_FAKE_TRAINER_RETIRED_BUSY", "1")
    rc, lines = _launch(tp)
    assert len(slurm.sbatches()) == 3, lines
    assert _link(slurm, monkeypatch, batch) != 0                # refused start: busy
    m = store.read_manifest(RID)
    assert m["status"] == "failed" and m["history"][-1]["retired_rename_refused"] == 1
    assert launcher.resume_mark(RID, m) is not None
    with pytest.raises(store.StoreError, match="already has a resume mark"):
        store.mark_resume(RID, "again (test)")
    assert len(slurm.sbatches()) == 4                           # the next link
    monkeypatch.delenv("PM_FAKE_TRAINER_RETIRED_BUSY")
    slurm.jobs.clear()                                          # its job was lost
    rc, lines = _launch(tp)
    assert len(slurm.sbatches()) == 5, lines
    sub = [e for e in launcher.chain_events(RID) if e["event"] == "submitted"][-1]
    assert sub["reason"].startswith("pm resume after failed")
    assert _link(slurm, monkeypatch, batch) != 0                # fails at u3 again, as told
    start = [e for e in launcher.chain_events(RID) if e["event"] == "trainer_start"][-1]
    assert start["mode"] == "continue" and start["resume_mark"]["reason"] == \
        "a transient failure (test)"


def test_every_profile_meets_its_exit_floor_and_partition_limits(tmp_path, monkeypatch):
    """Item 11 and item 10: each training profile's exit margins are at
    least 2 x its longest measured update + 5 min, and every profile's time
    limit fits each partition it lists; workers ask for ou_bcs_low with
    the overflow partitions in one list."""
    for p in launcher.PROFILES.values():
        assert launcher.profile_problems(p) == [], p.name
    ictx = launcher.PROFILES["train-ictx"]
    assert ictx.update_min == pytest.approx(800 / 60)
    assert min(ictx.exit_min) >= ictx.exit_floor() == pytest.approx(2 * 800 / 60 + 5)
    assert launcher.PROFILES["smoke-train"].exit_floor() == pytest.approx(2 * 56.9 / 60 + 5)
    w = launcher.PROFILES["worker"]
    assert w.partitions == ("ou_bcs_low", "mit_preemptable", "mit_normal_gpu")
    assert w.requeue and w.overflow == () and w.time_min <= 360
    args = launcher.sbatch_args(w, "pm-worker-x-1", launcher.Fit(w.time_min, None, "unchanged"),
                                k=4)
    assert "--partition=ou_bcs_low,mit_preemptable,mit_normal_gpu" in args
    assert "--requeue" in args and "--time=4:00:00" in args
    assert "below 31.7 min" in launcher.profile_problems(
        dataclasses.replace(ictx, exit_min=(15,)))[0]
    assert "no update_min" in launcher.profile_problems(
        dataclasses.replace(ictx, update_min=None))[0]
    assert "exceeds mit_normal_gpu's limit of 360 min" in launcher.profile_problems(
        dataclasses.replace(w, time_min=400))[0]
    monkeypatch.setitem(launcher.PROFILES, "smoke-train", dataclasses.replace(
        launcher.PROFILES["smoke-train"], exit_min=(13, 5)))
    lines = []
    assert launcher.plan(_tranche(tmp_path, [_training()]), out=lines.append) == 1
    assert any("profile smoke-train: exit_min [13, 5] is below 6.9 min" in ln
               for ln in lines), lines


def test_a_link_ends_itself_before_the_slurm_time_limit(tmp_path, slurm, monkeypatch):
    """The fake trainer honours --exit_before_slurm_end_min as train_navigate
    does: with SLURM_JOB_END_TIME set, the link ends (resume file, LINK_DONE)
    after the first update that finishes with less than the margin left,
    and the chain goes on."""
    tp = _tranche(tmp_path, [_training(extra=["--updates", "60", "--link_after", "1000",
                                              "--update_s", "0.25"])])
    assert launcher.plan(tp, out=_quiet) == 0
    _launch(tp)
    monkeypatch.setenv("SLURM_JOB_END_TIME", str(time.time() + 13 * 60 + 3))   # margin 13
    t0 = time.time()
    assert _link(slurm, monkeypatch, _only_batch()) == 0
    assert time.time() - t0 < 30
    ev = launcher.chain_events(RID)
    start = [e for e in ev if e["event"] == "trainer_start"][-1]
    assert start["argv"][start["argv"].index("--exit_before_slurm_end_min") + 1] == "13"
    assert [e for e in ev if e["event"] == "link_end"][-1]["outcome"] == "link_done"
    u = json.loads(launcher.resume_path(RID).read_text())["update"]
    assert 1 <= u < 60 and store.read_manifest(RID)["status"] == "running"
    assert len(slurm.sbatches()) == 2                           # link 2


@pytest.mark.parametrize("txt, secs", [
    ("45:00", 2700), ("3:00", 180), ("0:30", 30), ("5:30:00", 19800), ("1:00:00", 3600),
    ("1-00:00:00", 86400), ("7-12:00:00", 648000), ("UNLIMITED", None),
    ("NOT_SET", None), ("", None), ("1-x:00:00", None), ("12", None)])
def test_limit_seconds_reads_squeues_time_limit(txt, secs):
    assert launcher.limit_seconds(txt) == secs


def test_the_job_end_is_start_plus_limit_which_scancel_does_not_move(slurm, monkeypatch):
    """Round 13, item 1: squeue's EndTime (%e) becomes the cancel time when a
    job is scancelled, before its SIGTERM arrives. job_end_time reads
    StartTime + TimeLimit (%S|%l), which a scancel leaves and `scontrol
    update TimeLimit` changes; SLURM_JOB_END_TIME when squeue cannot say."""
    slurm.jobs["5001"] = ("pm-x", "RUNNING")
    slurm.limit_ends_in(3000, limit_min=330)
    want = time.mktime(time.strptime(slurm.start, "%Y-%m-%dT%H:%M:%S")) + 330 * 60
    assert launcher.job_end_time("5001") == want
    slurm.scancel()
    assert launcher.job_end_time("5001") == want
    slurm.update_limit(3)
    assert launcher.job_end_time("5001") == want - 327 * 60
    monkeypatch.setenv("SLURM_JOB_END_TIME", "1796350000")
    slurm.fail_squeue = True
    assert launcher.job_end_time("5001") == 1796350000.0
    assert not [c for c, _ in slurm.calls if c[0] == "squeue" and "%e" in c]


def _sigterm_link_when(ready, errors: list) -> threading.Thread:
    """As Slurm at a job's time limit: SIGTERM to this process (run_link's)
    once ``ready()`` holds and run_link's handler, which passes it on to the
    trainer, is in place."""
    def go():
        try:
            if _wait_for(lambda: getattr(signal.getsignal(signal.SIGTERM), "__name__", "")
                         == "forward" and ready(), "the link to be ready", errors):
                os.kill(os.getpid(), signal.SIGTERM)
        except Exception as exc:                                    # noqa: BLE001
            errors.append(repr(exc))

    th = threading.Thread(target=go, daemon=True)
    th.start()
    return th


def test_a_link_slurm_ends_at_its_time_limit_chains_if_the_resume_point_advanced(
        tmp_path, slurm, monkeypatch):
    """Item 11: a link that Slurm ends at its time limit (SIGTERM within
    TIME_LIMIT_SLACK_S of StartTime + TimeLimit as squeue gives them then)
    whose resume point advanced during the link chains like a link exit
    (outcome time_limit, not a failure). One whose resume point did not
    advance waits for a person. A scancel of a link whose resume point
    advanced is unclear and does not chain: as in real Slurm, the scancel
    sets EndTime to now before its SIGTERM, and the launcher reads StartTime
    and TimeLimit, which it does not move (round 13). A limit shortened
    during the link counts as it stands at the SIGTERM."""
    tp = _tranche(tmp_path, [_training(extra=["--updates", "30", "--link_after", "1000",
                                              "--update_s", "1"])])
    assert launcher.plan(tp, out=_quiet) == 0
    _launch(tp)
    batch = _only_batch()
    errors = []
    end_in = slurm.limit_ends_in

    def advanced_since(ident, then=None):
        def ready():
            if launcher.resume_identity(RID) == ident:
                return False
            if then is not None:
                then()
            return True
        return ready

    original = signal.signal(signal.SIGTERM, lambda s, f: None)   # never pytest's end
    try:
        end_in(10)                                                # link 1, job 5001
        th = _sigterm_link_when(advanced_since(None), errors)
        assert _link(slurm, monkeypatch, batch) == -signal.SIGTERM
        th.join(10)
        job1 = slurm.last
        end_in(10)                                                # link 2, job 5002
        th = _sigterm_link_when(lambda: True, errors)             # before its first update
        assert _link(slurm, monkeypatch, batch) == -signal.SIGTERM
        th.join(10)
        rc, lines = _launch(tp)                                   # a person decides
        assert len(slurm.sbatches()) == 2
        assert any("ended without LINK_DONE" in ln and f"--resume {RID}" in ln
                   for ln in lines), lines
        # Link 3: a scancel 70 s before the limit, less a few seconds to the
        # SIGTERM; past TIME_LIMIT_SLACK_S (30 s), so the 120 s of round 13
        # would read it as the time limit.
        end_in(70)
        slurm.jobs["5100"] = (f"pm-{RID}", "PENDING")             # submitted by hand
        th = _sigterm_link_when(advanced_since(launcher.resume_identity(RID),
                                               then=slurm.scancel), errors)
        assert _link(slurm, monkeypatch, batch) == -signal.SIGTERM
        th.join(10)
        assert abs(time.mktime(time.strptime(slurm.end, "%Y-%m-%dT%H:%M:%S"))
                   - time.time()) < 60                            # EndTime: the cancel
        # Link 4: a 60 min limit from a start 50 s ago, shortened during the
        # link to 1 min, so it then ends 10 s after this line.
        end_in(3550)
        slurm.jobs["5101"] = (f"pm-{RID}", "PENDING")
        th = _sigterm_link_when(advanced_since(launcher.resume_identity(RID),
                                               then=lambda: slurm.update_limit(1)), errors)
        assert _link(slurm, monkeypatch, batch) == -signal.SIGTERM
        th.join(10)
    finally:
        signal.signal(signal.SIGTERM, original)
    assert errors == []
    assert not [c for c, _ in slurm.calls if c[0] == "squeue" and "%e" in c]
    # Round 15: the squeue after each SIGTERM waits SIGTERM_SQUEUE_TIMEOUT_S
    # (inside KillWait), the one at each link's start the default.
    limits = [t for c, t in slurm.timeouts if c[0] == "squeue" and "%S|%l" in c]
    assert launcher.SIGTERM_SQUEUE_TIMEOUT_S == 10.0
    assert sorted(limits) == [launcher.SIGTERM_SQUEUE_TIMEOUT_S] * 4 + [120] * 4
    ev = launcher.chain_events(RID)
    ends = [e for e in ev if e["event"] == "link_end"]
    assert [e["outcome"] for e in ends] == ["time_limit", "unclear", "unclear", "time_limit"]
    assert all(e["sigterm"] and e["rc"] == -signal.SIGTERM for e in ends)
    assert "the resume point advanced" in ends[0]["note"] and "not a failure" in ends[0]["note"]
    assert "did not advance" in ends[1]["note"] and "wait_for" not in ends[1]
    # B7 round 16: a scancel without pm stop says so and waits for a person.
    assert ends[2]["wait_for"] == "person" and "a scancel without pm stop" in ends[2]["note"]
    assert f"`pm launch B7-test --resume {RID}`" in ends[2]["note"]
    def left_at_end(e):                   # seconds from the link's end to its job end
        return e["job_end"] - datetime.fromisoformat(e["time"]).timestamp()

    assert launcher.TIME_LIMIT_SLACK_S == 30.0
    assert left_at_end(ends[2]) > launcher.TIME_LIMIT_SLACK_S + 20
    assert left_at_end(ends[3]) < launcher.TIME_LIMIT_SLACK_S
    starts = [e for e in ev if e["event"] == "trainer_start"]
    assert starts[0]["resume_at_start"] is None and starts[1]["resume_at_start"]
    assert [e["mode"] for e in starts] == ["fresh", "continue", "continue", "continue"]
    subs = [e for e in ev if e["event"] == "submitted"]
    assert [(e["link"], e["reason"]) for e in subs] == [
        (1, "fresh start"), (2, "time limit, the resume point advanced"),
        (5, "time limit, the resume point advanced")]
    assert f"--dependency=afterany:{job1}" in slurm.sbatches()[1][0]
    assert "--dependency=afterany:5101" in slurm.sbatches()[2][0]
    assert len(slurm.sbatches()) == 3
    assert store.read_manifest(RID)["status"] == "running" and launcher.links_run(RID) == 4
    # Link 5's job was lost: pm launch resumes a chain that broke after a time
    # limit end, as after LINK_DONE.
    slurm.jobs.clear()
    rc, lines = _launch(tp)
    assert len(slurm.sbatches()) == 4, lines
    sub = [e for e in launcher.chain_events(RID) if e["event"] == "submitted"][-1]
    assert (sub["link"], sub["reason"]) == (5, "chain resumed after a time limit")


# ---------------------------------------------------------------------------
# B7 round 14: B4/B5 round 13's end causes, parent_changed, refused starts,
# and no silent refusal of an end the launcher records
# ---------------------------------------------------------------------------

def _status_calls(source: str):
    """(name, call) for every set_status and set_stopped call in ``source``."""
    import ast
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call):
            fn = node.func
            name = (fn.attr if isinstance(fn, ast.Attribute)
                    else fn.id if isinstance(fn, ast.Name) else None)
            if name in ("set_status", "set_stopped"):
                yield name, node


def _missing_causes(source: str, where: str) -> tuple[int, list[str]]:
    """How many ending calls ``source`` makes, and the ones with no cause. An
    ending call is a set_status whose status is failed or killed or not a
    literal, and every set_stopped. Its cause must be given, and a literal
    cause must be one of store.END_CAUSES."""
    import ast

    def arg(call, i, key):
        kw = [k.value for k in call.keywords if k.arg == key]
        return kw[0] if kw else (call.args[i] if len(call.args) > i else None)

    n, bad = 0, []
    for name, call in _status_calls(source):
        status = arg(call, 1, "status")
        literal = isinstance(status, ast.Constant) and isinstance(status.value, str)
        if name == "set_status" and literal and status.value not in ("failed", "killed"):
            continue
        n += 1
        cause = arg(call, 3 if name == "set_stopped" else 11, "cause")
        if cause is None or (isinstance(cause, ast.Constant)
                             and cause.value not in store.END_CAUSES):
            bad.append(f"{where}:{call.lineno} {name}({ast.unparse(status)}, ...)")
    return n, bad


def test_every_ending_status_change_names_its_cause():
    """B7 round 14: every move to failed or killed that the launcher and the
    fakes make passes a cause from store.END_CAUSES; a call that omits one
    fails this test. (The fake trainer ends a run through TrainingHook.fail,
    which derives the cause from the error in hand.)"""
    here = Path(__file__).parent
    n, bad = 0, []
    for p in (Path(launcher.__file__), here / "fake_driver.py", here / "fake_trainer.py"):
        k, b = _missing_causes(p.read_text(), p.name)
        n, bad = n + k, bad + b
    assert bad == []
    assert n >= 9                       # 5 in the launcher, 4 in the fake driver
    # The check itself catches a missing cause, a cause outside END_CAUSES and
    # a status that is not a literal.
    src = ("store.set_status(r, 'killed', reason='x')\n"
           "store.set_status(r, 'failed', reason='x', cause='oops')\n"
           "store.set_status(r, st, reason='x')\n"
           "set_stopped(r, 'killed', 'x', cause=None)\n"
           "store.set_status(r, 'complete')\n"
           "store.set_status(r, 'killed', reason='x', cause='signal')\n")
    k, b = _missing_causes(src, "t")
    assert k == 5 and [s.split()[0] for s in b] == ["t:1", "t:2", "t:3", "t:4"]


def test_a_parent_changed_end_goes_back_to_todo_and_is_planned_again(tmp_path, ckpt,
                                                                    slurm):
    """B4/B5 round 13: cause parent_changed (the parent file was written
    again after the model's load; the fake driver's parent-changed mode) is a
    parent-side end, as parent_retired is. The queue file goes back to todo/,
    not done/, and the next worker plans the run again on the parent's file,
    naming the cause. Whether that counts toward RESUBMIT_LIMIT changes in
    B4/B5 round 14, so nothing here counts resubmissions."""
    (rid,) = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0], name="B7-pchg",
                            driver_args=["--fake-mode", "parent-changed"])
    w = _worker("B7-pchg", job="890")
    assert w.run() == 0
    assert [(r["outcome"], r["to"]) for r in w.records] == [("parent_changed", "todo")]
    m = store.read_manifest(rid)
    assert m["status"] == "failed" and store.end_cause(m) == "parent_changed"
    assert launcher.parent_end(m) == "parent_changed"
    assert launcher.queue_hold(rid, m) is None
    rec = json.loads((launcher.todo_dir() / f"{rid}.json").read_text())
    assert rec["history"][-1]["outcome"] == "parent_changed" and rec["crashes"] == 0
    w = _worker("B7-pchg", job="891")
    assert w.run() == 0
    assert [(r["outcome"], r["to"]) for r in w.records] == [("parent_changed", "todo")]
    m = store.read_manifest(rid)
    replan = [h for h in m["history"] if h["status"] == "planned"][-1]
    assert replan["reason"].startswith("planned again after failed (")
    assert ("pm worker 891 reruns it on its parent's file: it ended failed with cause "
            "parent_changed (") in replan["reason"]
    rec = json.loads((launcher.todo_dir() / f"{rid}.json").read_text())
    assert [e["event"] for e in rec["history"]].count("planned_again") == 1
    # A failed run with any other cause is its own failure, not a parent end.
    m["end_cause"] = "raised"
    assert launcher.parent_end(m) is None


def test_a_refused_start_goes_back_to_todo_until_the_store_fails_the_run(tmp_path, ckpt,
                                                                        slurm, monkeypatch):
    """B4/B5 round 13: a driver whose move to running a check refused logs it
    (store.refuse_start) and leaves the run planned. The worker returns it to
    todo/ as start_refused, does not try it again itself, and the next
    worker does. After START_REFUSALS refusals in a row the next one ends the
    run failed with cause refused: done, outcome refused, for a person, even
    if its parent waits by then (a parent wait sends only a run still
    planned back to todo)."""
    (rid,) = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0], name="B7-rstart",
                            driver_args=["--fake-mode", "refuse-start"])
    for i in range(store.START_REFUSALS):
        w = _worker("B7-rstart", job=f"89{i + 2}")
        assert w.run() == 0
        assert [(r["outcome"], r["to"]) for r in w.records] == [("start_refused", "todo")]
        m = store.read_manifest(rid)
        assert m["status"] == "planned" and store.start_refusals(m) == i + 1
        rec = json.loads((launcher.todo_dir() / f"{rid}.json").read_text())
        assert rec["history"][-1]["start_refused"] == i + 1 and rec["crashes"] == 0
    calls = []

    def waits_after_the_check(*a, **k):
        calls.append(a[0])
        return None if len(calls) == 1 else "its parent training is planned (test)"

    monkeypatch.setattr(launcher, "parent_wait", waits_after_the_check)
    w = _worker("B7-rstart", job="899")
    assert w.run() == 0
    assert len(calls) == 1                     # _runnable's check only
    assert [(r["outcome"], r["to"]) for r in w.records] == [("refused", "done")]
    m = store.read_manifest(rid)
    assert m["status"] == "failed" and store.end_cause(m) == "refused"
    assert launcher.parent_end(m) is None
    rec = json.loads((launcher.done_dir() / f"{rid}.json").read_text())
    assert rec["outcome"] == "refused" and rec["attempts"] == store.START_REFUSALS + 1


def test_a_refused_end_is_never_silent(tmp_path, ckpt, slurm, monkeypatch, capsys):
    """B7 round 14: when the store refuses an end the launcher records (a
    driver that died, a run found running with its job gone, a returned
    claim), the run is not left looking fine. The message goes on stderr and
    with the queue file. Round 15: a refusal at a driver's end and at a
    returned claim sends the file back to todo/ (the first with the end the
    worker meant to record); the next worker tries again, and a refusal
    there leaves the file in done/ with outcome end_not_recorded for a
    person."""
    ids = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0, 1, 2], name="B7-loud",
                         driver_args=["--fake-mode", "crash"])
    real = store.set_status

    def refuse(run, status, *a, **k):
        if status in ("failed", "killed"):
            raise store.StoreError(f"{run}: refused (test)")
        return real(run, status, *a, **k)

    monkeypatch.setattr(store, "set_status", refuse)
    assert launcher.set_stopped(ids[0], "killed", "x", "lost") is None    # planned: nothing
    # A driver that died by a signal (the fake driver's crash mode).
    w = _worker("B7-loud", job="900", k=1)
    w.skip.update(ids[1:])
    assert w.run() == 0
    assert [(r["outcome"], r["to"]) for r in w.records] == [
        (launcher.END_NOT_RECORDED, "todo")]
    assert store.read_manifest(ids[0])["status"] == "running"
    rec = json.loads((launcher.todo_dir() / f"{ids[0]}.json").read_text())
    ended = rec["history"][-1]
    assert ended["event"] == "ended" and rec["outcome"] == launcher.END_NOT_RECORDED
    assert f"could not mark {ids[0]} killed (cause signal;" in ended[launcher.END_NOT_RECORDED]
    assert "refused (test)" in ended[launcher.END_NOT_RECORDED]
    pending = ended[launcher.PENDING_END]
    assert {k: pending[k] for k in ("status", "cause", "job", "to", "outcome")} == {
        "status": "killed", "cause": "signal", "job": "900", "to": "todo",
        "outcome": "crashed"}
    assert rec["crashes"] == 1                                # the crash still counts
    assert launcher._pending_end(rec) == pending
    assert f"pm queue: could not mark {ids[0]} killed" in capsys.readouterr().err
    # A returned claim: the run stays running and the file says why.
    real(ids[1], "running", job="111")
    _claim("111", ids[1])
    assert launcher.return_dead_claims("999", out=_quiet) == [ids[1]]
    rec = json.loads((launcher.todo_dir() / f"{ids[1]}.json").read_text())
    assert rec["history"][-1]["event"] == "returned"
    assert f"could not mark {ids[1]} killed (cause lost;" in \
        rec["history"][-1][launcher.END_NOT_RECORDED]
    assert store.read_manifest(ids[1])["status"] == "running"
    # The next worker finds both running with their jobs gone, is refused
    # again, and leaves them in done/ rather than start a second driver; for
    # ids[0] it tried the end worker 900 meant to record.
    w = _worker("B7-loud", job="901", k=1)
    w.skip.add(ids[2])
    assert w.run() == 0 and w.records == []
    for rid, what in ((ids[0], "killed (cause signal; the driver died with exit"),
                      (ids[1], "killed (cause lost; found running in the queue")):
        rec = json.loads((launcher.done_dir() / f"{rid}.json").read_text())
        assert rec["outcome"] == launcher.END_NOT_RECORDED
        assert rec["history"][-1]["event"] == launcher.END_NOT_RECORDED
        assert f"could not mark {rid} {what}" in rec["history"][-1]["why"]
        assert "refused (test)" in rec["history"][-1]["why"]
        assert store.read_manifest(rid)["status"] == "running"
    assert "recorded by pm worker 901: worker 900 could not" in json.loads(
        (launcher.done_dir() / f"{ids[0]}.json").read_text())["history"][-1]["why"]
    assert "pm queue: could not mark" in capsys.readouterr().err
    # With the store accepting it, the end records the cause it names.
    monkeypatch.setattr(store, "set_status", real)
    assert launcher.set_stopped(ids[1], "killed", "found running (test)", "lost") is None
    m = store.read_manifest(ids[1])
    assert m["status"] == "killed" and store.end_cause(m) == "lost"


# ---------------------------------------------------------------------------
# B7 round 15: a refused end goes back to todo with the end it meant to
# record; TOO_LONG's cause and count; squeue's timeout after a SIGTERM
# ---------------------------------------------------------------------------

def test_the_next_worker_records_the_end_a_refused_worker_meant_to(tmp_path, ckpt, slurm,
                                                                   monkeypatch):
    """A worker whose store refused a driver's end (a transient NFS error)
    sends the queue file to todo/ with that end (PENDING_END). The next
    worker that finds the run running with the first job gone records that
    end, not a plain "found running": a killed run is then planned again and
    runs (here the crash mode crashes again), and a failed one, or a last
    allowed crash, goes to done/ as it would have."""
    ids = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0, 1], name="B7-pend",
                         driver_args=["--fake-mode", "crash"])
    real = store.set_status

    def refuse(run, status, *a, **k):
        if status in ("failed", "killed"):
            raise OSError("Stale file handle (test)")
        return real(run, status, *a, **k)

    monkeypatch.setattr(store, "set_status", refuse)
    w = _worker("B7-pend", job="920", k=1)
    w.skip.add(ids[1])
    assert w.run() == 0
    assert [(r["outcome"], r["to"]) for r in w.records] == [
        (launcher.END_NOT_RECORDED, "todo")]
    monkeypatch.setattr(store, "set_status", real)
    # ids[1]: a driver that exited 1 without an end, its failed end refused.
    real(ids[1], "running", job="950")
    path = launcher.todo_dir() / f"{ids[1]}.json"
    rec = json.loads(path.read_text())
    rec["history"] += [
        {"event": "claimed", "time": store.now_iso(), "job": "950"},
        {"event": "ended", "time": store.now_iso(), "job": "950", "rc": 1,
         "outcome": launcher.END_NOT_RECORDED, launcher.END_NOT_RECORDED: "refused (test)",
         launcher.PENDING_END: {"status": "failed", "cause": "lost", "job": "950",
                                "reason": "the driver exited 1 without recording an end",
                                "to": "done", "outcome": "failed"}}]
    path.write_text(json.dumps(rec))
    w = _worker("B7-pend", job="921", k=1)
    assert w.run() == 0
    assert [(r["run_id"], r["outcome"], r["to"]) for r in w.records] == [
        (ids[0], "crashed", "todo")]
    m = store.read_manifest(ids[0])
    first = [h for h in m["history"] if h["status"] == "killed"][0]
    assert first["cause"] == "signal" and first["reason"].startswith(
        "the driver died with exit -9 (signal or kill) under worker job 920 (recorded by "
        "pm worker 921: worker 920 could not)")
    rec = json.loads((launcher.todo_dir() / f"{ids[0]}.json").read_text())
    events = [e["event"] for e in rec["history"]]
    assert events[-4:] == [launcher.END_RECORDED, "planned_again", "claimed", "ended"]
    assert rec["crashes"] == 2
    m = store.read_manifest(ids[1])
    assert m["status"] == "failed" and store.end_cause(m) == "lost"
    assert "(recorded by pm worker 921: worker 950 could not)" in m["reason"]
    rec = json.loads((launcher.done_dir() / f"{ids[1]}.json").read_text())
    assert rec["outcome"] == "failed" and rec["history"][-1]["event"] == launcher.END_RECORDED


def test_a_pending_end_is_read_only_until_the_file_is_claimed_again():
    pend = {"status": "killed", "cause": "signal", "reason": "r", "job": "1", "to": "todo",
            "outcome": "crashed"}
    ended = {"event": "ended", launcher.PENDING_END: pend}
    assert launcher._pending_end({"history": [ended]}) == pend
    assert launcher._pending_end({"history": [ended, {"event": "returned"}]}) == pend
    for later in ("claimed", launcher.END_RECORDED):
        assert launcher._pending_end({"history": [ended, {"event": later}]}) is None
    assert launcher._pending_end({"history": [{"event": "ended", "outcome": "killed"}]}) is None
    assert launcher._pending_end({}) is None


def test_too_longs_reason_counts_the_time_limit_stops_alone(tmp_path, ckpt, slurm):
    """One crash and one time-limit stop before: the reason says 2 time-limit
    stops (with this one) and 2 earlier stops and crashes together, with
    cause refused."""
    (rid,) = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0], name="B7-too")
    store.set_status(rid, "running", job="1")
    rec = {"crashes": 2, "history": [{"event": "ended", "outcome": "crashed"},
                                     {"event": "ended", "outcome": "timed_out"}]}
    w = _worker("B7-too", job="930")
    w._mark_too_long(launcher._Child(rid, None, None, Path("x"), rec, time.time()))
    m = store.read_manifest(rid)
    assert m["status"] == "failed" and store.end_cause(m) == "refused"
    assert m["reason"] == (
        f"{launcher.TOO_LONG}: its driver reached the time limit of a worker job 2 times "
        f"(the last 930), and a run is rerun at most {launcher.MAX_CRASHES} times after "
        "time-limit stops and crashes together (2 before this stop)")


# ---------------------------------------------------------------------------
# B7 round 16: a pending end lands only on its own attempt, a write that went
# through, TOO_LONG's count, m20, the trainer env, and pm stop
# ---------------------------------------------------------------------------

def _pending_queue(rid: str, job: str, pending: dict, crashes: int | None = None) -> None:
    """The queue file as a worker leaves it after the store refused its
    driver's end: back in todo/ with the end it meant to record."""
    path = launcher.todo_dir() / f"{rid}.json"
    rec = json.loads(path.read_text())
    if crashes is not None:
        rec["crashes"] = crashes
    rec["history"] += [
        {"event": "claimed", "time": store.now_iso(), "job": job},
        {"event": "ended", "time": store.now_iso(), "job": job, "rc": -9,
         "outcome": launcher.END_NOT_RECORDED, launcher.END_NOT_RECORDED: "refused (test)",
         launcher.PENDING_END: pending}]
    path.write_text(json.dumps(rec))


def test_a_pending_end_never_lands_on_a_later_attempt_run_outside_the_queue(tmp_path, ckpt,
                                                                           slurm):
    """Item 1, the round 15 review's probe: worker 900 could not record its
    driver's end (its last allowed crash, so to done/). A person then marks
    the run killed, plans it again and runs its driver by hand under job
    777, which dies without an end. Worker 901 records the plain "found
    running" end for 777, not 900's, and reruns the run; before the fix it
    recorded 900's crash on 777's attempt and sent the file to done/."""
    (rid,) = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0], name="B7-probe")
    store.set_status(rid, "running", job="900")
    _pending_queue(rid, "900", {
        "status": "killed", "cause": "signal", "job": "900", "to": "done",
        "reason": "the driver died with exit -9 under worker job 900", "outcome": "crashed"},
        crashes=launcher.MAX_CRASHES)
    store.set_status(rid, "killed", reason="by hand (test)", cause="lost")
    m = store.read_manifest(rid)
    store.plan_run(rid, m["kind"], launcher.replan_fields(m), reason="by hand (test)")
    store.set_status(rid, "running", job="777")
    w = _worker("B7-probe", job="901", k=1)
    assert w.run() == 0
    assert [(r["run_id"], r["outcome"], r["to"]) for r in w.records] == [
        (rid, "complete", "done")]
    m = store.read_manifest(rid)
    assert m["status"] == "complete"
    killed = [h for h in m["history"] if h["status"] == "killed"]
    assert (killed[-1]["cause"], killed[-1]["reason"]) == (
        "lost", "found running in the queue; its job ? is gone")
    assert not [h for h in m["history"] if "worker 900" in (h.get("reason") or "")]
    rec = json.loads((launcher.done_dir() / f"{rid}.json").read_text())
    (dropped,) = [e for e in rec["history"] if e["event"] == launcher.PENDING_DROPPED]
    assert dropped["job"] == "901" and dropped["pending"]["job"] == "900"
    assert "is for an earlier attempt" in dropped["why"] and "names job 777" in dropped["why"]


def test_a_pending_end_names_the_attempt_it_is_for():
    """The attempt key: a pending end written since round 16 names the move
    to running it ends (time and job); an older one is matched on the job."""
    run = {"status": "running", "time": "2026-12-04T10:00:00+00:00", "job": "920"}
    m = {"history": [{"status": "planned", "time": "t0", "job": None}, run]}
    new = {"job": "920", "attempt": {"time": run["time"], "job": "920"}}
    assert launcher._pending_attempt(m, new)
    assert not launcher._pending_attempt(m, dict(new, attempt={"time": "later", "job": "920"}))
    assert not launcher._pending_attempt(m, dict(new, attempt={"time": run["time"],
                                                               "job": "777"}))
    assert launcher._pending_attempt(m, {"job": "920"})                 # before round 16
    assert not launcher._pending_attempt(m, {"job": "900"})
    assert not launcher._pending_attempt({"history": [dict(run, job=None)]}, {"job": "920"})
    assert not launcher._pending_attempt({"history": m["history"][:1]}, new)
    # In the store already: the last move (notes skipped) is the pending end.
    end = {"status": "killed", "cause": "signal", "reason": "r", **new}
    moved = {"history": [*m["history"], {"status": "killed", "cause": "signal",
                                         "reason": "r", "time": "t2", "job": None},
                         {"status": "killed", "contract_restamped": {}, "time": "t3"}]}
    assert launcher._pending_in_store(moved, end)
    assert not launcher._pending_in_store(moved, dict(end, reason="other"))
    assert not launcher._pending_in_store(moved, dict(end, cause="lost"))
    assert not launcher._pending_in_store(m, end)
    # B7 round 17 (review r04): the same end for another attempt is not this
    # attempt's, whatever its status, cause and reason.
    assert not launcher._pending_in_store(moved, dict(end, attempt={"time": "later",
                                                                    "job": "920"}))
    assert not launcher._pending_in_store(moved, dict(end, attempt={"time": run["time"],
                                                                    "job": "777"}))
    # A stop's relabel note (store.NOTE_ENTRIES) is skipped like any note.
    relabel = {"status": "killed", "stop_relabeled": {"cause": "signal"}, "cause": "stopped",
               "reason": "a stop (test)", "time": "t4"}
    assert launcher._pending_in_store(dict(moved, history=[*moved["history"], relabel]), end)


def test_a_refused_end_that_went_through_is_not_rerun_again(tmp_path, ckpt, slurm,
                                                           monkeypatch):
    """Item 5: the store wrote worker 920's killed end and then answered with
    an error (an NFS reply lost after the write), on the run's last allowed
    crash. The next worker finds the end in the store and sends the file to
    done/ as the crash would have, without planning the run again; before
    the fix it planned it again and ran one more driver."""
    (rid,) = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0], name="B7-thru",
                            driver_args=["--fake-mode", "crash"])
    path = launcher.todo_dir() / f"{rid}.json"
    rec = json.loads(path.read_text())
    rec["crashes"] = launcher.MAX_CRASHES                    # this crash is the last allowed
    path.write_text(json.dumps(rec))
    real = store.set_status

    def write_then_fail(run, status, *a, **k):
        out = real(run, status, *a, **k)
        if status in ("failed", "killed"):
            raise OSError("the reply was lost after the write (test)")
        return out

    monkeypatch.setattr(store, "set_status", write_then_fail)
    w = _worker("B7-thru", job="920", k=1)
    assert w.run() == 0
    assert [(r["outcome"], r["to"]) for r in w.records] == [(launcher.END_NOT_RECORDED, "todo")]
    monkeypatch.setattr(store, "set_status", real)
    m = store.read_manifest(rid)
    assert m["status"] == "killed" and store.end_cause(m) == "signal"
    planned = [h for h in m["history"] if h["status"] == "planned"]
    w = _worker("B7-thru", job="921", k=1)
    assert w.run() == 0 and w.records == []                  # no driver started
    m = store.read_manifest(rid)
    assert m["status"] == "killed" and [h for h in m["history"]
                                        if h["status"] == "planned"] == planned
    rec = json.loads((launcher.done_dir() / f"{rid}.json").read_text())
    assert rec["outcome"] == "crashed" and rec["crashes"] == launcher.MAX_CRASHES + 1
    last = rec["history"][-1]
    assert last["event"] == launcher.END_RECORDED and last["job"] == "921"
    assert "worker 920's write went through" in last["found"]


def test_too_longs_count_holds_a_time_limit_stop_whose_end_was_refused(tmp_path, ckpt,
                                                                       slurm):
    """Item 6: a time-limit stop whose end the store refused is in the file
    as end_not_recorded with a timed_out pending end; it counts as a
    time-limit stop, and a refused crash does not."""
    (rid,) = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0], name="B7-too2")
    store.set_status(rid, "running", job="1")
    refused = {"event": "ended", "outcome": launcher.END_NOT_RECORDED}
    rec = {"crashes": 3, "history": [
        {"event": "ended", "outcome": "timed_out"},
        dict(refused, **{launcher.PENDING_END: {"outcome": "timed_out"}}),
        dict(refused, **{launcher.PENDING_END: {"outcome": "crashed"}})]}
    w = _worker("B7-too2", job="931")
    w._mark_too_long(launcher._Child(rid, None, None, Path("x"), rec, time.time()))
    m = store.read_manifest(rid)
    assert m["reason"] == (
        f"{launcher.TOO_LONG}: its driver reached the time limit of a worker job 3 times "
        f"(the last 931), and a run is rerun at most {launcher.MAX_CRASHES} times after "
        "time-limit stops and crashes together (3 before this stop)")


def test_a_worker_never_claims_again_a_run_whose_end_it_could_not_record(tmp_path, ckpt,
                                                                         slurm,
                                                                         monkeypatch):
    """Item 7 (m20): after the store refused a driver's failed end, the
    worker skips the run, so the file waits in todo/ for another worker (or
    a person) instead of this worker meeting the refusal again at once and
    sending the file to done/."""
    (rid,) = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0], name="B7-m20")
    w = _worker("B7-m20", job="940", k=1)
    w.dir.mkdir(parents=True)                                # as Worker.run does
    w.wdir.mkdir(parents=True)
    mine, rec = w._claim_next()
    n = len(store.read_manifest(rid)["history"])
    store.set_status(rid, "running", job="940")              # the driver's start
    real = store.set_status

    def refuse(run, status, *a, **k):
        if status in ("failed", "killed"):
            raise store.StoreError(f"{run}: refused (test)")
        return real(run, status, *a, **k)

    monkeypatch.setattr(store, "set_status", refuse)
    log = open(tmp_path / "m20.log", "w")
    w.running[rid] = launcher._Child(rid, None, log, mine, rec, time.time(), n)
    w._finish(w.running[rid], 1)                    # exited 1 with the run still running
    assert [(r["outcome"], r["to"]) for r in w.records] == [(launcher.END_NOT_RECORDED, "todo")]
    assert rid in w.skip
    assert w._claim_next() is None
    assert (launcher.todo_dir() / f"{rid}.json").exists()
    assert not (launcher.done_dir() / f"{rid}.json").exists()
    assert store.read_manifest(rid)["status"] == "running"


def test_a_workers_driver_gets_no_trainer_env_from_the_workers_shell(tmp_path, ckpt, slurm,
                                                                     monkeypatch):
    """Item 4: a TRAINER_ENV name set where the worker runs (sbatch exports
    the submitting shell) does not reach a protocol driver, whose queue
    record sets none."""
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "from the worker's shell (test)")
    (rid,) = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0], name="B7-env")
    w = _worker("B7-env", job="945", k=1)
    assert w.run() == 0 and [r["outcome"] for r in w.records] == ["complete"]
    log = (launcher.worker_log_dir("945") / f"{rid}.log").read_text()
    assert "fake driver: PYTORCH_CUDA_ALLOC_CONF=None" in log


def test_pm_stop_records_a_persons_stop_and_nothing_continues_the_training(tmp_path, slurm,
                                                                           monkeypatch):
    """Addition A: pm stop between two links. The stop is recorded first,
    the pending link is cancelled, and the run ends killed with the stop's
    reason. pm launch, a stray link and the watchdog's submit_link all
    leave it alone; pm launch --resume lifts the stop (the store records the
    person's resume) and the chain goes on."""
    tp = _tranche(tmp_path, [_training()])
    assert launcher.plan(tp, out=_quiet) == 0
    _launch(tp)
    batch = _only_batch()
    assert _link(slurm, monkeypatch, batch) == 0             # u1-u2, LINK_DONE
    (job2,) = [j for j, (_n, st) in slurm.jobs.items() if st == "PENDING"]
    with pytest.raises(launcher.LaunchError, match="needs --reason"):
        launcher.stop_run(RID, "  ", out=_quiet)
    assert launcher.person_stop(RID) is None
    assert launcher.stop_run(RID, "the loss diverged (test)", out=_quiet, poll_s=0.05) == 0
    stop = launcher.person_stop(RID)
    assert {k: stop[k] for k in ("run_id", "shape", "reason", "status_at_stop")} == {
        "run_id": RID, "shape": "training", "reason": "the loss diverged (test)",
        "status_at_stop": "running"}
    assert job2 not in slurm.jobs and ["scancel", job2] in [c for c, _ in slurm.calls]
    m = store.read_manifest(RID)
    assert m["status"] == "killed" and m["reason"] == launcher.stop_reason(stop)
    assert "stopped by a person (pm stop" in m["reason"]
    assert store.end_cause(m) == launcher.stop_cause() == "stopped"
    ev = launcher.chain_events(RID)
    assert [e["event"] for e in ev[-2:]] == [launcher.STOPPED, "scancel"]
    assert ev[-1]["job"] == job2 and ev[-1]["ok"] is True
    # Nothing continues it.
    n = len(slurm.sbatches())
    rc, lines = _launch(tp)
    assert len(slurm.sbatches()) == n
    assert any("stopped by a person (pm stop" in ln and f"pm launch B7-test --resume {RID}" in ln
               for ln in lines), lines
    assert _link(slurm, monkeypatch, batch) == 3             # a stray link
    end = [e for e in launcher.chain_events(RID) if e["event"] == "link_end"][-1]
    assert end["outcome"] == launcher.STOPPED and "the loss diverged (test)" in end["note"]
    with pytest.raises(launcher.LaunchError, match="stopped by a person"):
        launcher.submit_link(RID, launcher.read_batch(batch), 3, reason="watchdog (test)",
                             out=_quiet)
    assert len(slurm.sbatches()) == n and launcher._cannot_start(RID).startswith(
        "stopped by a person")
    # A second stop keeps the first record.
    assert launcher.stop_run(RID, "again (test)", out=_quiet) == 0
    assert launcher.person_stop(RID) == stop
    # --resume: a dry run says what it would do and changes nothing; a link
    # still in squeue keeps the stop; then it lifts it and submits.
    rc, lines = _launch(tp, resume=[RID], dry_run=True)
    assert any("--resume would record its pm resume mark, lift its pm stop" in ln
               for ln in lines), lines
    assert launcher.person_stop(RID) == stop and launcher.resume_mark(RID) is None
    slurm.jobs["5999"] = (launcher.link_name(RID), "COMPLETING")
    rc, lines = _launch(tp, resume=[RID])
    assert any("its pm stop stays until the cancelled link has left squeue" in ln
               for ln in lines), lines
    assert launcher.person_stop(RID) == stop and launcher.resume_mark(RID) is None
    del slurm.jobs["5999"]
    rc, lines = _launch(tp, resume=[RID])
    assert len(slurm.sbatches()) == n + 1, lines
    assert launcher.person_stop(RID) is None
    (lifted,) = list((launcher.stops_dir() / "lifted").glob("*.json"))
    rec = json.loads(lifted.read_text())
    assert rec["reason"] == "the loss diverged (test)" and \
        rec["lifted"]["why"] == "pm launch --resume"
    assert launcher.resume_mark(RID)["reason"].startswith("pm launch --resume by ")
    ev = launcher.chain_events(RID)
    assert [e["event"] for e in ev[-2:]] == ["stop_lifted", "submitted"]
    assert "lifted the pm stop of" in ev[-1]["reason"]
    assert _link(slurm, monkeypatch, batch) == 0             # continues: u3, u4
    assert store.read_manifest(RID)["status"] == "complete"


@pytest.mark.parametrize("catch,skew", [(False, False), (True, False), (True, True)])
def test_pm_stop_of_a_running_link_ends_it_stopped_and_nothing_chains(tmp_path, slurm,
                                                                      monkeypatch, catch,
                                                                      skew):
    """Addition A: pm stop while a link runs. Its scancel leaves the job
    COMPLETING, so pm stop returns 1 at once (wait_s 0); Slurm's SIGTERM
    reaches the link, whose end is outcome stopped (not unclear), with the
    run killed and no next link. B7 round 17 item 10: a trainer that catches
    the SIGTERM and records killed, cause signal (``catch``), has that end
    relabelled stopped by the link. Round 18 N4 (the review's A11): so it
    does when the stop's time is after the trainer's end (``skew``: pm stop
    ran on a login node whose clock is an hour ahead of the GPU node's),
    because the link knows it got the SIGTERM."""
    tp = _tranche(tmp_path, [_training(extra=["--updates", "30", "--link_after", "1000",
                                              "--update_s", "1"]
                                       + (["--catch_sigterm", "1"] if catch else []))])
    assert launcher.plan(tp, out=_quiet) == 0
    _launch(tp)
    batch = _only_batch()
    slurm.limit_ends_in(3000)
    errors, rcs = [], []

    def stop_once_it_runs():
        if launcher.resume_identity(RID) is None:
            return False
        rcs.append(launcher.stop_run(RID, "the wrong config (test)", out=_quiet, wait_s=0))
        if skew:
            stop = launcher.person_stop(RID)
            ahead = datetime.fromisoformat(stop["time"]) + timedelta(hours=1)
            launcher._write_json(launcher.stop_path(RID), dict(stop, time=ahead.isoformat()))
        return True

    original = signal.signal(signal.SIGTERM, lambda s, f: None)   # never pytest's end
    try:
        th = _sigterm_link_when(stop_once_it_runs, errors)
        rc = _link(slurm, monkeypatch, batch)
        assert rc == (128 + signal.SIGTERM if catch else -signal.SIGTERM)
        th.join(10)
    finally:
        signal.signal(signal.SIGTERM, original)
    assert errors == [] and rcs == [1]
    end = [e for e in launcher.chain_events(RID) if e["event"] == "link_end"][-1]
    assert end["outcome"] == launcher.STOPPED and "wait_for" not in end
    assert "the wrong config (test)" in end["note"] and end["status"] == "killed"
    stop = launcher.person_stop(RID)
    m = store.read_manifest(RID)
    assert m["status"] == "killed" and m["reason"] == launcher.stop_reason(stop)
    assert store.end_cause(m) == "stopped"
    assert ("stop_relabeled" in m["history"][-1]) == catch
    if skew:
        killed = [h for h in m["history"] if h.get("cause") == "signal"][-1]
        assert datetime.fromisoformat(killed["time"]) < datetime.fromisoformat(stop["time"])
    assert len(slurm.sbatches()) == 1                        # nothing chained


def test_pm_stop_of_a_queued_protocol_run(tmp_path, ckpt, slurm):
    """Addition A for a protocol run in todo/: its file goes to done/ with
    outcome stopped, pm plan leaves it there, no worker runs it, and pm
    launch --resume requeues it. A worker that meets a stop on a run still
    running with its job gone ends it killed with the stop's reason."""
    ids = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0, 1, 2, 3, 4], name="B7-stopq")
    # ids[3]: running in the store with its job gone (a dead attempt); pm stop
    # ends it killed with the stop. ids[4]: running under a live job outside
    # the queue; pm stop leaves its end to that job and says so.
    store.set_status(ids[3], "running", job="556")
    store.atomic_write_json(paths.run_dir(ids[3]) / store.HEARTBEAT,
                            {"job": "556", "unix": time.time(), "every_s": 60.0})
    assert launcher.stop_run(ids[3], "a dead attempt (test)", out=_quiet) == 0
    m = store.read_manifest(ids[3])
    assert m["status"] == "killed" and "a dead attempt (test)" in m["reason"]
    assert json.loads((launcher.done_dir() / f"{ids[3]}.json").read_text())["outcome"] == \
        launcher.STOPPED
    store.set_status(ids[4], "running", job="557")
    store.atomic_write_json(paths.run_dir(ids[4]) / store.HEARTBEAT,
                            {"job": "557", "unix": time.time(), "every_s": 60.0})
    slurm.jobs["557"] = ("by-hand", "RUNNING")
    lines = []
    assert launcher.stop_run(ids[4], "a hand run (test)", out=lines.append) == 1
    assert store.read_manifest(ids[4])["status"] == "running"
    assert any("running under job 557, outside the queue" in ln for ln in lines), lines
    del slurm.jobs["557"]
    assert launcher.stop_run(ids[4], "again (test)", out=_quiet) == 0  # once it is gone
    assert store.read_manifest(ids[4])["status"] == "killed"
    assert launcher.stop_run(ids[0], "not needed (test)", out=_quiet) == 0
    rec = json.loads((launcher.done_dir() / f"{ids[0]}.json").read_text())
    assert rec["outcome"] == launcher.STOPPED and rec["history"][-1]["event"] == launcher.STOPPED
    assert "not needed (test)" in rec["history"][-1]["why"]
    assert not list(launcher.claimed_dir().iterdir())       # pm stop's own claim is gone
    assert store.read_manifest(ids[0])["status"] == "planned"
    lines = []
    tp = tmp_path / "B7-stopq.yaml"
    assert launcher.plan(tp, out=lines.append) == 0
    assert (launcher.done_dir() / f"{ids[0]}.json").exists()
    assert any(ln.startswith(f"left       {ids[0]}: stopped by a person") for ln in lines)
    # ids[2]: running with its job gone and stopped while a claim held it
    # (the file is back in todo/ with the stop recorded).
    store.set_status(ids[2], "running", job="555")
    launcher.stops_dir().mkdir(parents=True, exist_ok=True)
    launcher._write_json(launcher.stop_path(ids[2]), {
        "run_id": ids[2], "shape": "protocol", "reason": "a bad seed (test)", "by": "test",
        "time": store.now_iso(), "status_at_stop": "running"})
    w = _worker("B7-stopq", job="960", k=1)
    assert w.run() == 0
    assert [r["run_id"] for r in w.records] == [ids[1]]
    m = store.read_manifest(ids[2])
    assert m["status"] == "killed" and "a bad seed (test)" in m["reason"]
    rec = json.loads((launcher.done_dir() / f"{ids[2]}.json").read_text())
    assert rec["outcome"] == launcher.STOPPED and rec["history"][-1]["job"] == "960"
    # --resume names only trainings and stopped protocol runs.
    with pytest.raises(launcher.LaunchError, match="nor protocol runs of it a person stopped"):
        _launch(tp, resume=[ids[1]])
    rc, lines = _launch(tp, resume=[ids[0]])
    assert any(ln.startswith(f"requeued   {ids[0]}") for ln in lines), lines
    assert launcher.person_stop(ids[0]) is None
    rec = json.loads((launcher.todo_dir() / f"{ids[0]}.json").read_text())
    assert "outcome" not in rec and rec["history"][-1]["event"] == "requeued"
    w = _worker("B7-stopq", job="961", k=1)
    assert w.run() == 0
    assert [(r["run_id"], r["outcome"]) for r in w.records] == [(ids[0], "complete")]


def test_pm_stop_of_a_running_protocol_run_stops_its_driver(tmp_path, ckpt, slurm):
    """Addition A: the worker running the driver sends it SIGTERM within its
    poll interval; the queue file goes to done/ as stopped, no crash
    counted, and the run is killed."""
    (rid,) = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0], name="B7-stopr",
                            driver_args=["--fake-seconds", "30"])
    errors, rcs = [], []

    def stop_when_running():
        if _wait_for(lambda: store.read_manifest(rid)["status"] == "running",
                     "the driver to start", errors):
            rcs.append(launcher.stop_run(rid, "a bad grid point (test)", out=_quiet))

    th = threading.Thread(target=stop_when_running, daemon=True)
    th.start()
    w = _worker("B7-stopr", job="970", k=1)
    t0 = time.time()
    assert w.run() == 0
    th.join(10)
    assert errors == [] and rcs == [0]
    assert time.time() - t0 < 25                             # not the driver's 30 s
    assert [(r["outcome"], r["to"]) for r in w.records] == [(launcher.STOPPED, "done")]
    rec = json.loads((launcher.done_dir() / f"{rid}.json").read_text())
    assert rec["outcome"] == launcher.STOPPED and rec.get("crashes", 0) == 0
    assert "a bad grid point (test)" in rec["history"][-1]["stopped"]
    m = store.read_manifest(rid)
    assert m["status"] == "killed"
    # B7 round 17 item 10: the fake driver, as B6's, recorded the SIGTERM as
    # cause signal; the worker relabelled it stopped.
    assert store.end_cause(m) == "stopped" and "a bad grid point (test)" in m["reason"]
    assert m["history"][-1]["stop_relabeled"]["cause"] == "signal"
    assert "stop_not_relabeled" not in rec["history"][-1]


def test_a_stop_records_cause_stopped_once_the_store_has_it(monkeypatch):
    # The store has it since B4/B5 round 15 item 1; without it, signal.
    assert "stopped" in store.END_CAUSES and launcher.stop_cause() == "stopped"
    monkeypatch.setattr(store, "END_CAUSES",
                        tuple(c for c in store.END_CAUSES if c != "stopped"))
    assert launcher.stop_cause() == "signal"


def test_a_persons_rerun_lifts_a_stop_once_the_store_plans_it_again(tmp_path, ckpt, slurm,
                                                                   monkeypatch):
    (rid,) = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0], name="B7-stoprr")
    store.set_status(rid, "running", job="1")
    store.set_status(rid, "killed", reason="preempted (test)", cause="signal")
    assert launcher.stop_run(rid, "hold it (test)", out=_quiet) == 0
    real = store.plan_run

    def refuse(*a, **k):
        raise store.StoreError("refused (test)")

    monkeypatch.setattr(store, "plan_run", refuse)
    with pytest.raises(store.StoreError):
        launcher.rerun(rid, "go on (test)", out=_quiet)
    assert launcher.person_stop(rid) is not None              # a refused rerun lifts nothing
    monkeypatch.setattr(store, "plan_run", real)
    lines = []
    launcher.rerun(rid, "go on (test)", out=lines.append)
    assert launcher.person_stop(rid) is None and any(ln.startswith("lifted") for ln in lines)
    (lifted,) = list((launcher.stops_dir() / "lifted").glob("*.json"))
    assert json.loads(lifted.read_text())["lifted"]["why"] == "pm plan --rerun: go on (test)"
    assert store.read_manifest(rid)["status"] == "planned"
    assert (launcher.todo_dir() / f"{rid}.json").exists()


# ---------------------------------------------------------------------------
# B7 round 17: the round 16 delta review's survivors, stop records on runs
# that completed, a stopped protocol run's cause, pm stop's second look,
# pm launch's wait lines and hints, unstarted links, and pm finish
# ---------------------------------------------------------------------------

def _write_stop(rid: str, reason: str = "a person's stop (test)", **kw) -> dict:
    """A stop record as pm stop writes it, without pm stop's actions."""
    stop = {"run_id": rid, "shape": kw.pop("shape", "protocol"), "reason": reason,
            "by": "test", "time": kw.pop("time", store.now_iso()),
            "status_at_stop": kw.pop("status", "running"), **kw}
    launcher.stops_dir().mkdir(parents=True, exist_ok=True)
    launcher._write_json(launcher.stop_path(rid), stop)
    return stop


def _claimed(tranche: str, job: str):
    """A worker of ``tranche`` with the next run claimed, as Worker.run would
    have it just before starting the driver."""
    w = _worker(tranche, job=job, k=1)
    w.dir.mkdir(parents=True, exist_ok=True)
    w.wdir.mkdir(parents=True, exist_ok=True)
    return w, w._claim_next()


def _moot(rid: str) -> dict:
    (lifted,) = [json.loads(p.read_text())
                 for p in (launcher.stops_dir() / "lifted").glob(f"{rid}.*.json")]
    return lifted


def test_a_stopped_protocol_run_ends_stopped_and_its_resumes_count_toward_no_cap(
        tmp_path, ckpt, slurm):
    """Items 10 and 8: the driver records the SIGTERM of a stop as killed,
    cause signal, before the worker reads the stop (as B6's driver does). The
    worker relabels that end stopped (store.relabel_stopped), pm launch
    --resume requeues the run, and the worker that claims it plans it again
    with a reason that names the stop and its lift; the store counts that
    re-plan toward no cap. KILL_LIMIT + 1 stops and resumes never reach the
    cap, where before each counted toward KILL_LIMIT."""
    (rid,) = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0], name="B7-relabel")
    tp = launcher.tranches_dir() / "B7-relabel.yaml"
    for i in range(store.KILL_LIMIT + 1):
        w, got = _claimed("B7-relabel", str(980 + i))
        assert got is not None, f"cycle {i}: not claimed"
        mine, rec = got
        if i:
            planned = store.read_manifest(rid)["history"][-1]
            assert planned["status"] == "planned" and planned["stopped"]
            assert (f"pm worker {w.job} plans it again after a person's stop: it was killed "
                    f"by pm stop (stopped by a person (pm stop") in planned["reason"]
            assert f"stop {i - 1} (test)" in planned["reason"]
            assert "lifted the stop at" in planned["reason"]
            assert "an infrastructure stop" not in planned["reason"]
        n = len(store.read_manifest(rid)["history"])
        store.set_status(rid, "running", job=w.job)          # the driver's start
        assert launcher.stop_run(rid, f"stop {i} (test)", out=_quiet) == 0   # held: 0
        store.set_status(rid, "killed", reason="signal 15 (Slurm time limit or scancel)",
                         cause="signal")                     # the driver's own record
        log = open(tmp_path / f"relabel{i}.log", "w")
        c = launcher._Child(rid, None, log, mine, rec, time.time(), n, stop_sent=True)
        w.running[rid] = c
        w._finish(c, 143)
        assert [(r["outcome"], r["to"]) for r in w.records] == [(launcher.STOPPED, "done")]
        m = store.read_manifest(rid)
        assert store.end_cause(m) == "stopped" and f"stop {i} (test)" in m["reason"]
        assert m["history"][-1]["stop_relabeled"] == {
            "cause": "signal", "reason": "signal 15 (Slurm time limit or scancel)"}
        assert m["history"][-1]["job"] == w.job
        rc, lines = _launch(tp, resume=[rid])
        assert any(ln.startswith(f"requeued   {rid}") for ln in lines), lines
    assert store._resubmissions(store.read_manifest(rid), ("killed",)) == []


def test_a_stop_relabels_only_the_signal_end_it_caused():
    """Item 10's rule (stop_ended): a killed end with cause signal is the
    stop's when this process sent the signal for it or the end came at or
    after the stop; one from before the stop is not, nor a failed end or
    another cause."""
    end = {"status": "killed", "time": "2026-12-04T10:00:00+00:00", "reason": "signal 15"}
    m = {"status": "killed", "end_cause": "signal", "history": [end]}
    stop = {"time": "2026-12-04T10:00:01+00:00"}
    assert not launcher.stop_ended(m, stop)
    assert launcher.stop_ended(m, stop, sent=True)
    assert launcher.stop_ended(m, {"time": end["time"]})
    assert launcher.stop_ended(m, {"time": "2026-12-04T09:59:59+00:00"})
    note = {"status": "killed", "time": "2026-12-04T11:00:00+00:00", "contract_restamped": {}}
    assert not launcher.stop_ended(dict(m, history=[end, note]), stop)   # notes skipped
    assert launcher.stop_ended(dict(m, end_cause="stopped"), stop)
    assert not launcher.stop_ended(dict(m, end_cause="lost"), stop, sent=True)
    assert not launcher.stop_ended(dict(m, status="failed", end_cause="raised"), stop,
                                   sent=True)
    assert not launcher.stop_ended(m, {"time": None})


def test_a_stopped_run_its_driver_left_running_ends_killed_with_the_stop(tmp_path, ckpt,
                                                                         slurm):
    """Review r03: the driver died without an end after the stop's SIGTERM
    (the store still has it running). _finish marks it killed with the
    stop's reason and cause stopped, and the queue file goes to done/."""
    (rid,) = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0], name="B7-r03")
    w, (mine, rec) = _claimed("B7-r03", "985")
    n = len(store.read_manifest(rid)["history"])
    store.set_status(rid, "running", job="985")
    assert launcher.stop_run(rid, "a wrong grid point (test)", out=_quiet) == 0
    stop = launcher.person_stop(rid)
    c = launcher._Child(rid, None, open(tmp_path / "r03.log", "w"), mine, rec, time.time(),
                        n, stop_sent=True)
    w.running[rid] = c
    w._finish(c, -9)
    m = store.read_manifest(rid)
    assert m["status"] == "killed" and store.end_cause(m) == "stopped"
    assert m["reason"] == launcher.stop_reason(stop)
    assert "stop_relabeled" not in m["history"][-1]          # recorded stopped at once
    assert [(r["outcome"], r["to"]) for r in w.records] == [(launcher.STOPPED, "done")]
    assert launcher.person_stop(rid) == stop


def _run_driver(rec: dict, log: Path) -> int:
    """The queue record's driver, run to its end as a worker's child."""
    return subprocess.run([sys.executable, "-m", rec["module"], *rec["args"], "--log", str(log)],
                          cwd=str(launcher.REPO_ROOT), env=dict(os.environ),
                          capture_output=True, timeout=120).returncode


def test_a_protocol_run_that_completes_despite_a_stop_reads_complete(tmp_path, ckpt,
                                                                     slurm):
    """Review r02 and item 7: the driver completed before the stop reached
    it. _finish records outcome complete (not stopped) and lifts the stop as
    moot; so does a worker that claims a complete run with a stop record."""
    ids = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0, 1], name="B7-r02")
    w, (mine, rec) = _claimed("B7-r02", "986")
    rid = rec["run_id"]
    n = len(store.read_manifest(rid)["history"])
    stop = _write_stop(rid, "too late (test)")               # recorded while it ran
    assert _run_driver(rec, tmp_path / "r02.log") == 0
    assert store.read_manifest(rid)["status"] == "complete"
    c = launcher._Child(rid, None, open(tmp_path / "r02w.log", "w"), mine, rec, time.time(),
                        n)
    w.running[rid] = c
    w._finish(c, 0)
    assert [(r["outcome"], r["to"]) for r in w.records] == [("complete", "done")]
    assert launcher.person_stop(rid) is None
    lifted = _moot(rid)
    assert lifted["reason"] == "too late (test)" and lifted["lifted"]["moot"] is True
    assert "the run completed anyway (its driver completed under worker 986)" in \
        lifted["lifted"]["why"]
    done = json.loads((launcher.done_dir() / f"{rid}.json").read_text())
    assert done["outcome"] == "complete"
    assert done["history"][-1]["stop_moot"] == launcher.stop_reason(stop)
    # The other run completed with its file still in todo/ (run by hand);
    # a stop recorded meanwhile is moot when a worker claims it.
    (other,) = [r for r in ids if r != rid]
    q = json.loads((launcher.todo_dir() / f"{other}.json").read_text())
    assert _run_driver(q, tmp_path / "r02b.log") == 0
    _write_stop(other, "also too late (test)")
    w2 = _worker("B7-r02", job="987", k=1)
    assert w2.run() == 0 and w2.records == []                # nothing started
    assert json.loads((launcher.done_dir() / f"{other}.json").read_text())["outcome"] == \
        "complete"
    assert launcher.person_stop(other) is None and _moot(other)["lifted"]["moot"] is True


def test_a_moot_stop_that_cannot_be_moved_leaves_the_run_complete(tmp_path, ckpt, slurm,
                                                                  monkeypatch, capsys):
    """Item 7: when the stop record of a run that completed anyway cannot be
    moved to stops/lifted/ (an OSError), the worker still sends the run to
    done/ as complete and says so on stderr; the next reader lifts it."""
    (rid,) = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0], name="B7-moot-busy")
    q = json.loads((launcher.todo_dir() / f"{rid}.json").read_text())
    assert _run_driver(q, tmp_path / "busy.log") == 0
    _write_stop(rid, "too late (test)")
    real = launcher.lift_stop

    def busy(*a, **kw):
        raise PermissionError("stops/lifted is busy (test)")

    monkeypatch.setattr(launcher, "lift_stop", busy)
    capsys.readouterr()
    w = _worker("B7-moot-busy", job="989", k=1)
    assert w.run() == 0 and w.records == []                  # nothing started
    assert json.loads((launcher.done_dir() / f"{rid}.json").read_text())["outcome"] == \
        "complete"
    assert launcher.person_stop(rid) is not None
    assert (f"could not lift the moot stop of complete run {rid}: PermissionError: "
            "stops/lifted is busy (test)") in capsys.readouterr().err
    monkeypatch.setattr(launcher, "lift_stop", real)
    assert launcher.moot_stop(rid, "a later reader (test)")["lifted"]["moot"] is True
    assert launcher.person_stop(rid) is None


def test_a_training_that_completes_despite_a_stop_reads_complete(tmp_path, slurm,
                                                                 monkeypatch):
    """Review r14 and item 7: a stop recorded while a link runs its last
    updates (without pm stop's scancel). The link ends training_done, the run
    reads complete and the stop is lifted as moot; nothing chains. A stop
    record on a complete training is moot at pm launch too."""
    tp = _tranche(tmp_path, [_training(extra=["--updates", "3", "--link_after", "1000",
                                              "--update_s", "1"])])
    assert launcher.plan(tp, out=_quiet) == 0
    _launch(tp)
    batch = _only_batch()
    errors = []

    def stop_once_it_runs():
        if _wait_for(lambda: launcher.resume_identity(RID) is not None,
                     "the first resume point", errors):
            _write_stop(RID, "too late (test)", shape="training")

    th = threading.Thread(target=stop_once_it_runs, daemon=True)
    th.start()
    assert _link(slurm, monkeypatch, batch) == 0
    th.join(10)
    assert errors == []
    end = [e for e in launcher.chain_events(RID) if e["event"] == "link_end"][-1]
    assert end["outcome"] == "training_done" and end["status"] == "complete"
    assert "completed although a person stopped it" in end["note"]
    assert store.read_manifest(RID)["status"] == "complete"
    assert launcher.person_stop(RID) is None and _moot(RID)["lifted"]["moot"] is True
    ev = [e["event"] for e in launcher.chain_events(RID)]
    assert ev[-2:] == ["stop_lifted", "link_end"]
    assert len(slurm.sbatches()) == 1                        # nothing chained
    shutil.rmtree(launcher.stops_dir() / "lifted")
    stop = _write_stop(RID, "after the end (test)", shape="training")
    # Round 18 N4 (the review's A8): a dry run changes nothing, a moot stop
    # included.
    rc, lines = _launch(tp, dry_run=True)
    assert any(ln == f"skip       {RID}: complete (TRAINING_DONE)" for ln in lines), lines
    assert launcher.person_stop(RID) == stop
    assert not (launcher.stops_dir() / "lifted").exists()
    rc, lines = _launch(tp)
    assert any(ln == f"skip       {RID}: complete (TRAINING_DONE)" for ln in lines), lines
    assert launcher.person_stop(RID) is None and _moot(RID)["lifted"]["moot"] is True
    # Round 18 N4 (the review's A24): a link that starts on the complete run
    # (one submitted by hand, say) lifts a stop recorded meanwhile as moot.
    shutil.rmtree(launcher.stops_dir() / "lifted")
    _write_stop(RID, "before a hand link (test)", shape="training")
    assert _link(slurm, monkeypatch, batch) == 0
    lifted = _moot(RID)
    assert launcher.person_stop(RID) is None and lifted["lifted"]["moot"] is True
    assert (f"it was complete when link 2 (job {slurm.last}) started"
            in lifted["lifted"]["why"])
    end = [e for e in launcher.chain_events(RID) if e["event"] == "link_end"][-1]
    assert end["outcome"] == "training_done" and end["note"] == "already complete; nothing run"


def test_a_worker_leaves_a_stopped_run_a_live_hand_job_holds(tmp_path, ckpt, slurm):
    """Review r01: a worker that meets a stop on a run that is running under
    a live job outside the queue (a hand run) returns the file to todo/ and
    leaves the run running; once the job is gone it ends it killed, cause
    stopped."""
    (rid,) = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0], name="B7-r01")
    store.set_status(rid, "running", job="558")
    store.atomic_write_json(paths.run_dir(rid) / store.HEARTBEAT,
                            {"job": "558", "unix": time.time(), "every_s": 60.0})
    slurm.jobs["558"] = ("by-hand", "RUNNING")
    stop = _write_stop(rid, "a hand run (test)")
    w = _worker("B7-r01", job="988", k=1)
    assert w.run() == 0 and w.records == []
    assert store.read_manifest(rid)["status"] == "running"
    rec = json.loads((launcher.todo_dir() / f"{rid}.json").read_text())
    assert "outcome" not in rec
    del slurm.jobs["558"]
    w = _worker("B7-r01", job="989", k=1)
    assert w.run() == 0 and w.records == []
    m = store.read_manifest(rid)
    assert m["status"] == "killed" and store.end_cause(m) == "stopped"
    assert m["reason"] == launcher.stop_reason(stop)
    rec = json.loads((launcher.done_dir() / f"{rid}.json").read_text())
    assert rec["outcome"] == launcher.STOPPED and rec["history"][-1]["job"] == "989"


def test_a_worker_relabels_a_signal_end_recorded_after_the_stop(tmp_path, ckpt, slurm):
    """Item 10 when the worker that sent the SIGTERM died before its
    _finish: the next worker that claims the file relabels a signal end
    recorded at or after the stop, and leaves one from before it."""
    ids = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0, 1], name="B7-relab2")
    for rid in ids:
        store.set_status(rid, "running", job="1")
    store.set_status(ids[1], "killed", reason="preempted (test)", cause="signal")
    m = store.read_manifest(ids[1])
    m["history"][-1]["time"] = "2026-12-01T00:00:00+00:00"   # before the stop
    store.atomic_write_json(store.manifest_path(ids[1]), m)
    for rid in ids:
        _write_stop(rid, f"stop of {rid[-2:]} (test)")
    store.set_status(ids[0], "killed", reason="signal 15 (test)", cause="signal")
    w = _worker("B7-relab2", job="990", k=1)
    assert w.run() == 0 and w.records == []
    assert store.end_cause(ids[0]) == "stopped"
    assert store.read_manifest(ids[0])["history"][-1]["stop_relabeled"]["cause"] == "signal"
    assert store.end_cause(ids[1]) == "signal"               # an end before the stop
    for rid in ids:
        assert json.loads((launcher.done_dir() / f"{rid}.json").read_text())["outcome"] == \
            launcher.STOPPED


def test_resume_requeues_only_a_queue_file_the_stop_sent_to_done(tmp_path, ckpt, slurm):
    """Review r13: a run that failed before a person stopped it has its
    queue file in done/ with outcome failed. pm launch --resume lifts the
    stop and leaves that file in done/; only outcome stopped goes back."""
    (rid,) = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0], name="B7-r13",
                            driver_args=["--fake-mode", "fail"])
    w = _worker("B7-r13", job="991", k=1)
    assert w.run() == 0 and [r["outcome"] for r in w.records] == ["failed"]
    assert launcher.stop_run(rid, "hold it (test)", out=_quiet) == 0
    rc, lines = _launch(launcher.tranches_dir() / "B7-r13.yaml", resume=[rid])
    assert launcher.person_stop(rid) is None
    assert any(ln == f"left       {rid}: its queue file stays in done/ (outcome failed): the "
               "stop did not end it" for ln in lines), lines
    assert not any(ln.startswith(f"requeued   {rid}") for ln in lines), lines
    rec = json.loads((launcher.done_dir() / f"{rid}.json").read_text())
    assert rec["outcome"] == "failed" and not (launcher.todo_dir() / f"{rid}.json").exists()


def test_resume_of_a_stopped_failed_training_lifts_the_stop_and_needs_pm_resume(
        tmp_path, slurm, monkeypatch):
    """Item 6: --resume of a training that failed and was then stopped lifts
    the stop but records no resume mark: the failure takes pm resume (runbook
    §9.3), after which pm launch continues it. Before, the lift itself was
    the mark's reason."""
    tp = _tranche(tmp_path, [_training(extra=["--transient_fail_at", "3"])])
    assert launcher.plan(tp, out=_quiet) == 0
    _launch(tp)
    batch = _only_batch()
    assert _link(slurm, monkeypatch, batch) == 0             # u1-u2, LINK_DONE
    assert _link(slurm, monkeypatch, batch) != 0             # fails at u3
    assert store.read_manifest(RID)["status"] == "failed"
    assert launcher.stop_run(RID, "look first (test)", out=_quiet, poll_s=0.05) == 0
    assert store.read_manifest(RID)["status"] == "failed"
    n = len(slurm.sbatches())
    rc, lines = _launch(tp, resume=[RID], dry_run=True)
    assert any(ln.startswith(f"# {RID}: --resume would lift its pm stop; it is failed")
               for ln in lines), lines
    assert launcher.person_stop(RID) is not None
    rc, lines = _launch(tp, resume=[RID])
    assert launcher.person_stop(RID) is None and launcher.resume_mark(RID) is None
    assert len(slurm.sbatches()) == n
    (line,) = [ln for ln in lines if ln.startswith(f"lifted     {RID}")]
    assert "an end the stop did not cause" in line
    assert f"`pm resume {RID} --reason TEXT` answers that end (runbook §9.3)" in line
    assert "then `pm launch B7-test`" in line
    store.mark_resume(RID, "a transient error (test)")
    rc, lines = _launch(tp)
    assert len(slurm.sbatches()) == n + 1, lines
    assert _link(slurm, monkeypatch, batch) == 0
    assert store.read_manifest(RID)["status"] == "complete"


def test_pm_stop_cancels_links_that_appear_after_its_cancels(tmp_path, slurm, monkeypatch):
    """Item 2: a link on code before round 16 chains at LINK_DONE without
    reading the stop record. pm stop reads squeue again after its cancels
    and cancels the new link too, until none appears, and says the run's
    code predates round 16; with round 16 code it says nothing of it. Item
    1: its output says a stop abandons the training."""
    tp = _tranche(tmp_path, [_training()])
    assert launcher.plan(tp, out=_quiet) == 0
    _launch(tp)
    (job1,) = [j for j, (_n, st) in slurm.jobs.items() if st == "PENDING"]

    def chaining(cmd, input=None, timeout=120):
        out = slurm(cmd, input, timeout)
        if cmd[0] == "scancel" and cmd[1] == job1:          # it chained as it went
            slurm.jobs["6001"] = (launcher.link_name(RID), "PENDING")
        return out

    monkeypatch.setattr(launcher, "slurm_run", chaining)
    monkeypatch.setattr(launcher, "code_has", lambda sha, since, repo=None: (
        False, f"its code 9ff3b74abcde is from before {since[:12]}"))
    lines = []
    assert launcher.stop_run(RID, "old code (test)", out=lines.append, poll_s=0.05) == 0
    assert [c[1] for c, _ in slurm.calls if c[0] == "scancel"] == [job1, "6001"]
    assert not [j for j, (n, _s) in slurm.jobs.items() if n == launcher.link_name(RID)]
    assert any(f"link jobs ['6001'] of {RID} appeared after the cancels of ['{job1}']" in ln
               for ln in lines), lines
    (old,) = [ln for ln in lines if "predates" in ln]
    assert "its code predates B7 round 16: its code 9ff3b74abcde is from before 3c5645134a4a" \
        in old and f"squeue -n {launcher.link_name(RID)}" in old
    assert any("a stop abandons the training" in ln and "pm finish" in ln for ln in lines)
    assert [e["job"] for e in launcher.chain_events(RID) if e["event"] == "scancel"] == [
        job1, "6001"]
    monkeypatch.setattr(launcher, "code_has", lambda sha, since, repo=None: (True, "x"))
    lines = []
    assert launcher.stop_run(RID, "again (test)", out=lines.append) == 0
    assert not any("predates" in ln or "may not read" in ln for ln in lines), lines


def _git_repo(repo: Path, n: int) -> list[str]:
    """A git repository at ``repo`` with ``n`` commits in a line; their
    shas, oldest first."""
    repo.mkdir()
    env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t",
               GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@t")

    def git(*a):
        return subprocess.run(["git", "-C", str(repo), *a], check=True, env=env,
                              capture_output=True, text=True).stdout.strip()

    git("init", "-q")
    shas = []
    for i in range(n):
        (repo / "f").write_text(str(i))
        git("add", "f")
        git("commit", "-q", "-m", f"c{i}")
        shas.append(git("rev-parse", "HEAD"))
    return shas


def test_code_has_reads_the_commit_graph(tmp_path):
    """Items 2 and 9: whether a run's code contains a commit, from git, on a
    repository the test builds (so it runs in a code snapshot too, B7 round
    18). A commit after it, the commit itself, one before it, one git does
    not know, none recorded, and a tree with no .git (a code snapshot)."""
    repo = tmp_path / "repo"
    old, since, new = _git_repo(repo, 3)
    assert launcher.code_has(new, since, repo) == (True, f"its code {new[:12]} contains "
                                                         f"{since[:12]}")
    assert launcher.code_has(since, since, repo)[0] is True
    assert launcher.code_has(old, since, repo) == (False, f"its code {old[:12]} is from before "
                                                          f"{since[:12]}")
    has, how = launcher.code_has("f" * 40, since, repo)
    assert has is None and how.startswith(f"git could not compare ffffffffffff with {since[:12]}")
    assert launcher.code_has(None, since, repo) == (None, "no code commit is recorded for it")
    snap = tmp_path / "snapshot"
    snap.mkdir()
    (snap / "GIT_COMMIT").write_text(json.dumps({"sha": new, "branch": "t", "dirty": False}))
    assert launcher.git_checkout(repo) and not launcher.git_checkout(snap)
    assert launcher.code_has(new, since, snap) == (
        None, f"{snap} is no git checkout (no .git: a code snapshot, say), so git cannot "
              f"compare {new[:12]} with {since[:12]}")


@pytest.mark.skipif(not launcher.git_checkout(),
                    reason="reads this repository's own history, and REPO_ROOT has no .git "
                           "(a code snapshot); test_code_has_reads_the_commit_graph tests "
                           "code_has on a repository it builds")
def test_the_stop_and_finish_commits_are_the_ones_that_added_them():
    """Items 2 and 9 in this repository: STOP_SINCE, FINISH_SINCE,
    FINISH_COUNT_SINCE and FINISH_READ_SINCE are the commits that added what
    they stand for, and the live trainings' 9ff3b74 (runbook §0.4 12-04) has
    none. Round 19b item 5: FINISH_SINCE is B4/B5 round 18's landed 0aaa439
    (a link's first counted beat reaches the heartbeat at once), which round
    17's 7b351b2 lacks; FINISH_COUNT_SINCE is 7b351b2 (a request holds
    its count), which neither round 15's b024b0b nor round 16's f600dc1
    has."""
    assert launcher.FINISH_SINCE.startswith("0aaa439")
    assert launcher.FINISH_COUNT_SINCE.startswith("7b351b2")
    assert launcher.code_has("7b351b2", launcher.FINISH_SINCE)[0] is False
    for old in ("b024b0b", "f600dc1"):
        assert launcher.code_has(old, launcher.FINISH_COUNT_SINCE)[0] is False
        assert launcher.code_has(old, launcher.FINISH_READ_SINCE)[0] is True
    for since, path, added in ((launcher.FINISH_SINCE, "analysis/paper_memory/store.py",
                                "+            first_count = steps is not None and not "
                                "self._wrote_count"),
                               (launcher.FINISH_COUNT_SINCE, "analysis/paper_memory/store.py",
                                "+def heartbeat_reached"),
                               (launcher.FINISH_READ_SINCE, "hopfield_nav/train_navigate.py",
                                "+def _pm_finish_requested"),
                               (launcher.STOP_SINCE, "analysis/paper_memory/launcher.py",
                                "+def person_stop")):
        assert launcher.code_has(since, since)[0] is True
        assert launcher.code_has("9ff3b74", since)[0] is False
        assert launcher.code_has(f"{since}~1", since)[0] is False
        show = subprocess.run(["git", "-C", str(launcher.REPO_ROOT), "show", since, "--", path],
                              capture_output=True, text=True, check=True).stdout
        assert added in show


def test_pm_launch_prints_one_wait_line_per_class(tmp_path, ckpt, slurm):
    """Item 4: each class of wait gets its own line with its count and an
    example, so a wait that needs a person never hides behind another. Item
    1: a parent a person stopped is named, with the command (item 5) that
    continues it."""
    tid = _plan_parent()
    ids = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0, 1, 2], name="B7-waits",
                         pretraining=f"{tid}@16M")
    _write_stop(ids[2], "a bad seed (test)")                 # stopped while queued
    tp = launcher.tranches_dir() / "B7-waits.yaml"
    rc, out = _launch(tp)
    waits = [ln for ln in out if ln.startswith("wait")]
    assert len(waits) == 2, out
    assert waits[0].startswith(f"wait       1 queued runs of B7-waits are stopped by a person "
                               f"(pm stop) (stopped; for example {ids[2]}: stopped by a person")
    assert f"`pm launch B7-waits --resume {ids[2]}` lifts the stop" in waits[0]
    assert waits[1] == (f"wait       2 queued runs of B7-waits wait for a parent to run "
                        f"again or complete (parent_status; for example {ids[0]}: its parent "
                        f"training {tid} is planned); they stay in todo, no workers for them")
    _write_stop(tid, "the parent is wrong (test)", shape="training", status="planned")
    rc, out = _launch(tp)
    waits = [ln for ln in out if ln.startswith("wait")]
    assert len(waits) == 2, out
    assert waits[0].startswith(f"wait       2 queued runs of B7-waits wait for a parent a "
                               f"person stopped (parent_stopped; for example {ids[0]}: its "
                               f"parent training {tid} is planned: stopped by a person")
    assert (f"the parent is wrong (test). Nothing continues the parent but a person "
            f"(`pm launch TRANCHE --resume {tid}`)") in waits[0]
    assert waits[1].startswith("wait       1 queued runs of B7-waits are stopped by a person")


def test_a_chain_whose_last_link_never_started_waits_for_a_person(tmp_path, slurm,
                                                                  monkeypatch):
    """Item 11: a person cancels a pending link without pm stop. pm launch
    (a dry run too) and the watchdog's submit_link refuse to submit again
    while sacct says CANCELLED and no link_start came, and so for a node
    that failed or did not boot before the link started; --resume continues
    the chain. A job sacct does not know is submitted as before."""
    tp = _tranche(tmp_path, [_training()])
    assert launcher.plan(tp, out=_quiet) == 0
    _launch(tp)
    batch = _only_batch()
    assert _link(slurm, monkeypatch, batch) == 0             # u1-u2, LINK_DONE
    (job2,) = [j for j, (_n, st) in slurm.jobs.items() if st == "PENDING"]
    del slurm.jobs[job2]                                     # scancel of a pending link
    slurm.sacct[job2] = "CANCELLED by 12345"
    n = len(slurm.sbatches())
    for dry in (True, False):
        rc, lines = _launch(tp, dry_run=dry)
        (line,) = [ln for ln in lines if ln.startswith(f"refuse     {RID}")]
        assert (f"its last link, job {job2}, ended CANCELLED before it started (no link_start "
                "in its chain): a scancel before it started, which reads as a person's "
                "decision") in line
        assert f"`pm launch B7-test --resume {RID}` continues the chain" in line
    assert len(slurm.sbatches()) == n
    for state, why in (("NODE_FAIL", "its node failed"), ("BOOT_FAIL", "did not boot"),
                       ("CANCELLED", "a person's decision")):
        slurm.sacct[job2] = state
        with pytest.raises(launcher.LaunchError, match=f"ended {state} before it started.*{why}"):
            launcher.submit_link(RID, launcher.read_batch(batch), 2, reason="watchdog (test)",
                                 out=_quiet)
    assert len(slurm.sbatches()) == n
    rc, lines = _launch(tp, resume=[RID])
    assert len(slurm.sbatches()) == n + 1, lines
    assert _link(slurm, monkeypatch, batch) == 0             # u3, u4: complete
    assert store.read_manifest(RID)["status"] == "complete"
    # A link that started is never an unstarted one, whatever sacct says.
    slurm.sacct[slurm.last] = "CANCELLED"
    assert launcher.unstarted_link(RID) is None
    # sacct knows nothing of a submitted job: as before, submitted.
    launcher.chain_event(RID, "submitted", job="7777", link=9, batch=batch, reason="test")
    assert launcher.unstarted_link(RID) is None
    slurm.sacct["7777"] = "PENDING"
    assert launcher.unstarted_link(RID) is None
    slurm.sacct["7777"] = "BOOT_FAIL"
    assert launcher.unstarted_link(RID) == ("7777", "BOOT_FAIL")


@pytest.mark.parametrize("kind", ["ictx-ppo-train", "ictx-ppo-tune", "ictx-decode-pretrain",
                                  "iw-transplant"])
def test_pm_finish_refuses_the_kinds_whose_contract_pins_their_stop(tmp_path, slurm, kind):
    """Item 9: store.finish_refusal's kinds are refused with its message, and
    nothing is recorded."""
    tp = _tranche(tmp_path, [_training()])
    assert launcher.plan(tp, out=_quiet) == 0
    store.set_status(RID, "running", job="1")
    m = store.read_manifest(RID)
    m["contract"] = dict(m.get("contract") or {}, kind=kind)
    store.atomic_write_json(store.manifest_path(RID), m)
    why = store.finish_refusal(kind)
    assert why
    with pytest.raises(launcher.LaunchError, match=re.escape(f"cannot be finished early: {why}")):
        launcher.finish_run(RID, "flat (test)", out=_quiet)
    assert store.finish_request(RID) is None
    assert not [e for e in launcher.chain_events(RID) if e["event"] == "finish_requested"]


def test_pm_finish_refuses_what_never_reads_a_request(tmp_path, ckpt, slurm, monkeypatch):
    """Item 9: a protocol run, a planned training, a trainer that never reads
    a request, a training whose code is from before the finish commit (as
    the live trainings on 9ff3b74 are) or whose code git cannot place, and
    a killed one with no resume point (round 19 item 4). Each refusal records nothing;
    the old-code one names a plain scancel as the way to end the run. The
    commit graph is a small repository the test builds, so the test runs in
    a code snapshot too (B7 round 18)."""
    (prid,) = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0], name="B7-finp")
    with pytest.raises(launcher.LaunchError, match="is a protocol run; pm finish ends a training"):
        launcher.finish_run(prid, "x (test)", out=_quiet)
    tp = _tranche(tmp_path, [_training()])
    assert launcher.plan(tp, out=_quiet) == 0
    with pytest.raises(launcher.LaunchError, match="needs --reason"):
        launcher.finish_run(RID, " ", out=_quiet)
    with pytest.raises(launcher.LaunchError, match=f"{RID} is planned; a finish ends"):
        launcher.finish_run(RID, "x (test)", out=_quiet)
    old, since = _git_repo(tmp_path / "repo", 2)
    store.record_code(RID, {"sha": old, "branch": "test", "snapshot": None})
    store.set_status(RID, "running", job="1")
    with pytest.raises(launcher.LaunchError,
                       match=f"runs {FAKE_TRAINER}, which never reads a finish request"):
        launcher.finish_run(RID, "x (test)", out=_quiet)
    monkeypatch.setattr(launcher, "FINISH_ENTRIES", launcher.FINISH_ENTRIES | {FAKE_TRAINER})
    monkeypatch.setattr(launcher, "REPO_ROOT", tmp_path / "repo")
    monkeypatch.setattr(launcher, "FINISH_SINCE", since)
    with pytest.raises(launcher.LaunchError) as exc:
        launcher.finish_run(RID, "the pilot at 48 h (test)", out=_quiet)
    msg = str(exc.value)
    assert msg.startswith(f"{RID}: its code {old[:12]} is from before {since[:12]}, so its "
                          "links never read a finish request")
    assert "Nothing recorded" in msg and "a plain scancel" in msg
    assert f"squeue -n {launcher.link_name(RID)}" in msg and "`pm stop` would mark it killed" in msg
    # Round 18 N2: a cancel near the time limit chains on that code too.
    assert (f"Then check `squeue -n {launcher.link_name(RID)}` once more: a link that gets the "
            "SIGTERM within 30 s of its time limit, after its resume point advanced, reads it "
            "as its time limit and submits the next link") in msg
    m = store.read_manifest(RID)
    m["code"] = dict(m["code"], sha=SHA)                     # a commit git does not know
    store.atomic_write_json(store.manifest_path(RID), m)
    with pytest.raises(launcher.LaunchError, match=f"git could not compare {SHA[:12]}.*plain "
                       "scancel"):
        launcher.finish_run(RID, "x (test)", out=_quiet)
    monkeypatch.setattr(launcher, "code_has", lambda sha, since, repo=None: (True, "new code"))
    store.set_status(RID, "killed", reason="signal 15 (test)", cause="signal")
    with pytest.raises(launcher.LaunchError) as exc:
        launcher.finish_run(RID, "x (test)", out=_quiet)
    assert str(exc.value) == (
        f"{RID} is killed and has no resume point ({launcher.resume_path(RID)}): it runs again "
        f"only after `pm plan --rerun {RID} --reason TEXT`, and that start from update 0 is a "
        "new attempt, which removes a finish request; nothing recorded. There is nothing to "
        "finish before its first resume point")
    assert store.finish_request(RID) is None and launcher.person_stop(RID) is None
    assert not [e for e in launcher.chain_events(RID) if e["event"] == "finish_requested"]


def test_pm_finish_from_a_code_snapshot_says_to_run_from_a_checkout(tmp_path, slurm,
                                                                    monkeypatch):
    """B7 round 18 (B14 round 4's review): pm finish run from a code
    snapshot (no .git) cannot place the run's commit. It refuses, records
    nothing, and says plainly that pm finish runs from a git checkout of the
    repository, not from a snapshot. pm stop from a snapshot goes on and
    says the same about the stop record."""
    monkeypatch.setattr(launcher, "FINISH_ENTRIES", launcher.FINISH_ENTRIES | {FAKE_TRAINER})
    tp = _tranche(tmp_path, [_training()])
    assert launcher.plan(tp, out=_quiet) == 0
    store.record_code(RID, {"sha": "9ff3b74", "branch": "test", "snapshot": None})
    store.set_status(RID, "running", job="1")
    snap = tmp_path / "snapshot"
    snap.mkdir()
    (snap / "GIT_COMMIT").write_text(json.dumps({"sha": SHA, "branch": "t", "dirty": False}))
    monkeypatch.setattr(launcher, "REPO_ROOT", snap)
    with pytest.raises(launcher.LaunchError) as exc:
        launcher.finish_run(RID, "the pilot at 48 h (test)", out=_quiet)
    assert str(exc.value) == (
        f"{RID}: pm finish must run from a git checkout of the repository (scripts/pm in the "
        f"main checkout or a worktree), not from a code snapshot: {snap} has no .git, so "
        "whether the run's code 9ff3b74 reads a finish request cannot be told. Nothing "
        "recorded")
    assert store.finish_request(RID) is None
    assert not [e for e in launcher.chain_events(RID) if e["event"] == "finish_requested"]
    lines = []
    assert launcher.stop_run(RID, "from a snapshot (test)", out=lines.append) == 0
    assert any(f"{snap} is no git checkout (no .git: a code snapshot, say)" in ln
               and "check `squeue -n" in ln for ln in lines), lines
    assert store.read_manifest(RID)["status"] == "killed"


def test_pm_finish_between_links_ends_the_training_at_its_next_link(tmp_path, slurm,
                                                                    monkeypatch, capsys):
    """Item 9 on the command line: pm finish after link 1 records the request
    and says the pending link ends the run at once. pm launch names the
    request, and the next link ends the run complete with no further update:
    outcome training_done with the finish, the manifest's finish record, no
    stop record, nothing chained."""
    monkeypatch.setattr(launcher, "FINISH_ENTRIES", launcher.FINISH_ENTRIES | {FAKE_TRAINER})
    monkeypatch.setattr(launcher, "code_has", lambda sha, since, repo=None: (
        True, f"its code {str(sha)[:12]} contains {since[:12]}"))
    tp = _tranche(tmp_path, [_training(extra=["--updates", "6"])])
    assert launcher.plan(tp, out=_quiet) == 0
    _launch(tp)
    batch = _only_batch()
    assert _link(slurm, monkeypatch, batch) == 0             # u1-u2, LINK_DONE
    (job2,) = [j for j, (_n, st) in slurm.jobs.items() if st == "PENDING"]
    capsys.readouterr()                                      # the link's own output
    assert cli.main(["finish", RID, "--reason", "flat at 2 updates (test)"]) == 0
    out = capsys.readouterr().out.splitlines()
    req = store.finish_request(RID)
    assert req["env_steps_at_request"] == 200 and req["update_at_request"] == 2
    assert out[0].startswith(f"finish     {RID}: request recorded by ")
    assert out[0].endswith(f"{store.FINISH_REQUEST}; its code {SHA[:12]} contains "
                           f"{launcher.FINISH_SINCE[:12]}); the trainer ends the run at the "
                           "first update boundary at or past 200 environment steps, the most "
                           "this attempt had reached by its heartbeat")
    # Round 19 item 6: the next link ends the run at the count, at once only
    # if its resume point is there (here it is: link 1 ended at u2).
    assert out[1] == (f"finish     {RID}: link job {job2} has not started; when it does, it "
                      "ends it, complete, with its resume point and navigate_final.pt, at the "
                      "first update boundary at or past 200 environment steps: at once, with "
                      "no further update, if its resume point is there already, and otherwise "
                      "once it has trained back to that count from its resume point (up to one "
                      "resume cadence)")
    assert req["reason"] == "flat at 2 updates (test)" and req["status_at_request"] == "running"
    (ev,) = [e for e in launcher.chain_events(RID) if e["event"] == "finish_requested"]
    assert ev["reason"] == "flat at 2 updates (test)"
    # Round 19 item 5: the event holds the request's count, not the
    # manifest's.
    assert ev["env_steps_at_request"] == 200 and ev["update_at_request"] == 2
    assert "env_steps" not in ev
    assert launcher.person_stop(RID) is None and not launcher.stops_dir().exists()
    assert cli.main(["finish", RID, "--reason", "again (test)"]) == 1
    assert "already has a finish request" in capsys.readouterr().err
    rc, lines = _launch(tp)
    assert any(ln.startswith(f"note       {RID}: a person asked to finish it (pm finish, ")
               and "flat at 2 updates (test)" in ln
               and ln.endswith("its next link ends it complete, at the first update boundary "
                               "at or past 200 environment steps") for ln in lines), lines
    n = len(slurm.sbatches())
    assert _link(slurm, monkeypatch, batch) == 0
    m = store.read_manifest(RID)
    assert m["status"] == "complete" and m["env_steps"] == 200
    assert m["finish"]["reason"] == "flat at 2 updates (test)" and m["finish"]["update"] == 2
    end = [e for e in launcher.chain_events(RID) if e["event"] == "link_end"][-1]
    assert end["outcome"] == "training_done" and end["finish"]["reason"] == \
        "flat at 2 updates (test)"
    assert end["note"].startswith("ended on a person's finish (pm finish, ")
    assert len(slurm.sbatches()) == n and launcher.person_stop(RID) is None
    rc, lines = _launch(tp)
    assert any(ln.startswith(f"skip       {RID}: complete (ended on a person's finish, pm "
                             "finish by ") for ln in lines), lines
    with pytest.raises(launcher.LaunchError, match="is complete; a finish ends"):
        launcher.finish_run(RID, "x (test)", out=_quiet)


def test_pm_finish_of_a_running_link_ends_it_at_the_next_update(tmp_path, slurm,
                                                                monkeypatch):
    """Item 9: pm finish while a link runs says the trainer ends at its next
    update boundary, and it does: complete before its schedule's end, with
    the finish's update. Round 19: the line names the request's count when
    the heartbeat holds one (B4/B5 round 18 writes the first counted beat
    at once), and the next boundary when it holds none (round 17 writes
    every 120 s)."""
    monkeypatch.setattr(launcher, "FINISH_ENTRIES", launcher.FINISH_ENTRIES | {FAKE_TRAINER})
    monkeypatch.setattr(launcher, "code_has", lambda sha, since, repo=None: (True, "new code"))
    tp = _tranche(tmp_path, [_training(extra=["--updates", "30", "--link_after", "1000",
                                              "--update_s", "0.5"])])
    assert launcher.plan(tp, out=_quiet) == 0
    _launch(tp)
    batch = _only_batch()
    errors, lines = [], []

    def finish_once_it_runs():
        if _wait_for(lambda: launcher.resume_identity(RID) is not None,
                     "the first resume point", errors):
            lines.append(launcher.finish_run(RID, "enough (test)", out=lines.append))

    th = threading.Thread(target=finish_once_it_runs, daemon=True)
    th.start()
    assert _link(slurm, monkeypatch, batch) == 0
    th.join(10)
    assert errors == [] and lines[-1] == 0, lines
    job, want = slurm.last, store.finish_request(RID)["env_steps_at_request"]
    if want is None:
        tail = "; the heartbeat holds no count, so the trainer ends the run at its next update "
        tail += "boundary"
        ends = "at its next update boundary"
    else:
        tail = (f"; the trainer ends the run at the first update boundary at or past {want} "
                "environment steps, the most this attempt had reached by its heartbeat")
        ends = (f"at the first update boundary at or past {want} environment steps: its next "
                "one, unless it started below that count, when it trains back to it first")
    assert lines[0].endswith(tail), lines
    assert lines[1] == (f"finish     {RID}: link job {job} is running it, and its trainer, "
                        f"which started under job {job}, ends the run, complete, with its "
                        f"resume point and navigate_final.pt, {ends}"), lines
    m = store.read_manifest(RID)
    assert m["status"] == "complete" and 1 <= m["finish"]["update"] < 30
    end = [e for e in launcher.chain_events(RID) if e["event"] == "link_end"][-1]
    assert end["outcome"] == "training_done" and end["finish"]["reason"] == "enough (test)"
    assert len(slurm.sbatches()) == 1


def test_pm_finish_of_a_stopped_training_waits_for_the_stop_to_lift(tmp_path, slurm,
                                                                    monkeypatch):
    """Item 9: a finish of a training a person stopped records the request
    and says no link starts until --resume lifts the stop; a finish never
    lifts or writes a stop. --resume then records the resume mark, and the
    next link ends the run complete with the finish."""
    monkeypatch.setattr(launcher, "FINISH_ENTRIES", launcher.FINISH_ENTRIES | {FAKE_TRAINER})
    monkeypatch.setattr(launcher, "code_has", lambda sha, since, repo=None: (True, "new code"))
    tp = _tranche(tmp_path, [_training(extra=["--updates", "6"])])
    assert launcher.plan(tp, out=_quiet) == 0
    _launch(tp)
    batch = _only_batch()
    assert _link(slurm, monkeypatch, batch) == 0
    assert launcher.stop_run(RID, "pause (test)", out=_quiet, poll_s=0.05) == 0
    stop = launcher.person_stop(RID)
    lines = []
    assert launcher.finish_run(RID, "keep its checkpoints (test)", out=lines.append) == 0
    assert lines[1] == (f"finish     {RID}: a person stopped it ({launcher.stop_reason(stop)}), "
                        f"so no link starts until `pm launch B7-test --resume {RID}` lifts the "
                        "stop; the next link then ends it, complete, with its resume point and "
                        "navigate_final.pt, at the first update boundary at or past 200 "
                        "environment steps: at once, with no further update, if its resume point "
                        "is there already, and otherwise once it has trained back to that count "
                        "from its resume point (up to one resume cadence)")
    assert launcher.person_stop(RID) == stop
    rc, out = _launch(tp, resume=[RID])
    assert launcher.person_stop(RID) is None
    assert _link(slurm, monkeypatch, batch) == 0
    m = store.read_manifest(RID)
    assert m["status"] == "complete" and m["finish"]["reason"] == "keep its checkpoints (test)"


def test_finish_relabels_the_sigterm_it_sent_whatever_the_clocks(tmp_path, ckpt, slurm):
    """Item 10: the worker that sent a driver the stop's SIGTERM relabels its
    signal end even when the driver's node clock put the end before the stop
    (``stop_sent``); a worker that did not send it judges by the times."""
    ids = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0, 1], name="B7-skew")
    for i, sent in enumerate((True, False)):
        w, (mine, rec) = _claimed("B7-skew", str(992 + i))
        rid = rec["run_id"]
        n = len(store.read_manifest(rid)["history"])
        store.set_status(rid, "running", job=w.job)
        store.set_status(rid, "killed", reason="signal 15 (test)", cause="signal")
        _write_stop(rid, "a skewed clock (test)", time="2099-01-01T00:00:00+00:00")
        c = launcher._Child(rid, None, open(tmp_path / f"skew{i}.log", "w"), mine, rec,
                            time.time(), n, stop_sent=sent)
        w.running[rid] = c
        w._finish(c, 143)
        assert store.end_cause(rid) == ("stopped" if sent else "signal")
        assert [r["outcome"] for r in w.records] == [launcher.STOPPED]
        ids.remove(rid)
    assert ids == []


def test_resume_of_a_training_relabels_a_signal_end_its_stop_sent(tmp_path, slurm,
                                                                  monkeypatch):
    """Items 6 and 10 for a training whose trainer recorded the stop's
    SIGTERM as killed, cause signal: --resume relabels that end stopped, then
    records the resume mark, and the continuation counts toward no cap. A
    signal end from before the stop is not the stop's: --resume lifts the
    stop and the run waits for pm resume."""
    tp = _tranche(tmp_path, [_training(extra=["--updates", "6"])])
    assert launcher.plan(tp, out=_quiet) == 0
    _launch(tp)
    batch = _only_batch()
    assert _link(slurm, monkeypatch, batch) == 0             # u1-u2, LINK_DONE
    for j in [j for j, (n, _s) in slurm.jobs.items() if n == launcher.link_name(RID)]:
        del slurm.jobs[j]                                    # its pending link, gone
    _write_stop(RID, "pause (test)", shape="training")      # then the trainer's record
    store.set_status(RID, "killed", reason="signal 15 (a trainer that caught it)",
                     cause="signal")
    rc, lines = _launch(tp, resume=[RID])
    assert len(slurm.sbatches()) == 3, lines
    m = store.read_manifest(RID)
    assert store.end_cause(m) == "stopped"
    assert m["history"][-1]["stop_relabeled"]["cause"] == "signal"
    assert launcher.resume_mark(RID)["reason"].startswith("pm launch --resume by ")
    assert _link(slurm, monkeypatch, batch) == 0             # u3-u4, LINK_DONE
    resumed = [e for e in store.read_manifest(RID)["history"] if e["status"] == "running"][-1]
    assert resumed["stopped"] and store._resubmissions(store.read_manifest(RID)) == []
    # A signal end before the stop.
    for j in [j for j, (n, _s) in slurm.jobs.items() if n == launcher.link_name(RID)]:
        del slurm.jobs[j]
    store.set_status(RID, "killed", reason="signal 15 (preempted, test)", cause="signal")
    _write_stop(RID, "hold (test)", shape="training", time="2099-01-01T00:00:00+00:00")
    n = len(slurm.sbatches())
    rc, lines = _launch(tp, resume=[RID])
    assert len(slurm.sbatches()) == n and launcher.person_stop(RID) is None
    assert store.end_cause(RID) == "signal" and launcher.resume_mark(RID) is None
    assert any(ln.startswith(f"lifted     {RID}") and "an end the stop did not cause" in ln
               for ln in lines), lines


# ---------------------------------------------------------------------------
# B7 round 18: the round 17 delta review (S1 to S3, N1 to N5)
# ---------------------------------------------------------------------------

def _new_code(monkeypatch) -> None:
    """The fake trainer reads finish requests, and the run's code has them."""
    monkeypatch.setattr(launcher, "FINISH_ENTRIES", launcher.FINISH_ENTRIES | {FAKE_TRAINER})
    monkeypatch.setattr(launcher, "code_has", lambda sha, since, repo=None: (True, "new code"))


def test_submit_link_passes_only_the_unstarted_link_its_caller_cancelled(tmp_path, slurm):
    """S1: the watchdog cancels a link that hung before its link_start (a
    stall), so sacct says CANCELLED and the chain has no link_start of it.
    submit_link refuses without ``own_cancel`` and when it names another
    job, and submits when it names that job; the new link's submitted event
    records the cancel it passed over. Once the new link is the chain's
    last, the old job's id passes nothing."""
    tp = _tranche(tmp_path, [_training()])
    assert launcher.plan(tp, out=_quiet) == 0
    _launch(tp)
    batch = launcher.read_batch(_only_batch())
    (job1,) = [j for j, (n, _st) in slurm.jobs.items() if n == launcher.link_name(RID)]
    del slurm.jobs[job1]                                     # the watchdog's scancel
    slurm.sacct[job1] = "CANCELLED by 4242"
    n = len(slurm.sbatches())
    for own in (None, "4243"):
        with pytest.raises(launcher.LaunchError,
                           match=f"its last link, job {job1}, ended CANCELLED before it started"):
            launcher.submit_link(RID, batch, 1, reason="watchdog (test)", out=_quiet,
                                 own_cancel=own)
    assert len(slurm.sbatches()) == n
    job = launcher.submit_link(RID, batch, 1, reason="watchdog (test)", out=_quiet,
                               own_cancel=job1)
    assert job is not None and len(slurm.sbatches()) == n + 1
    ev = launcher.chain_events(RID)[-1]
    assert ev["event"] == "submitted" and str(ev["job"]) == job
    assert ev["own_cancel"] == {"job": job1, "state": "CANCELLED"}
    del slurm.jobs[job]
    slurm.sacct[job] = "CANCELLED"
    with pytest.raises(launcher.LaunchError, match=f"its last link, job {job}, ended CANCELLED"):
        launcher.submit_link(RID, batch, 1, reason="watchdog (test)", out=_quiet,
                             own_cancel=job1)
    assert len(slurm.sbatches()) == n + 1


def test_a_finish_after_the_submit_leaves_the_last_link_unstarted(tmp_path, slurm,
                                                                  monkeypatch):
    """S2: one rule for a chain's last link that never started
    (``last_link_unstarted``): the last submitted job with no link_start or
    link_end of it after its submit, whatever else comes after. pm finish
    while link 2 is pending writes finish_requested after its submit, and a
    person then cancels link 2. It is still the unstarted last link: pm
    launch refuses without --resume, and with it the next link ends the run
    complete with the finish."""
    _new_code(monkeypatch)
    tp = _tranche(tmp_path, [_training(extra=["--updates", "6"])])
    assert launcher.plan(tp, out=_quiet) == 0
    _launch(tp)
    batch = _only_batch()
    (job1,) = [j for j, (n, _st) in slurm.jobs.items() if n == launcher.link_name(RID)]
    assert launcher.last_link_unstarted(RID) == job1         # pending
    assert not [c for c, _ in slurm.calls if c[0] == "sacct"]   # no Slurm call
    assert launcher.unstarted_link(RID) is None              # sacct does not know it
    assert _link(slurm, monkeypatch, batch) == 0             # u1-u2, LINK_DONE
    (job2,) = [j for j, (_n, st) in slurm.jobs.items() if st == "PENDING"]
    lines = []
    assert launcher.finish_run(RID, "flat at 2 updates (test)", out=lines.append) == 0
    assert lines[-1].startswith(f"finish     {RID}: link job {job2} has not started")
    del slurm.jobs[job2]                                     # a person's scancel
    slurm.sacct[job2] = "CANCELLED by 12345"
    events = launcher.chain_events(RID)
    assert [e["event"] for e in events[-2:]] == ["submitted", "finish_requested"]
    assert launcher.last_link_unstarted(RID) == job2
    assert launcher.unstarted_link(RID) == (job2, "CANCELLED")
    n = len(slurm.sbatches())
    rc, lines = _launch(tp)
    (line,) = [ln for ln in lines if ln.startswith(f"refuse     {RID}")]
    assert f"its last link, job {job2}, ended CANCELLED before it started" in line
    assert len(slurm.sbatches()) == n
    rc, lines = _launch(tp, resume=[RID])
    assert len(slurm.sbatches()) == n + 1, lines
    assert _link(slurm, monkeypatch, batch) == 0
    m = store.read_manifest(RID)
    assert m["status"] == "complete" and m["finish"]["update"] == 2
    assert launcher.last_link_unstarted(RID) is None


def _heartbeat_at(update: int, job: str = "1") -> None:
    """The run's heartbeat as its trainer left it at ``update`` (the fake
    trainer counts 100 environment steps per update)."""
    store.atomic_write_json(paths.run_dir(RID) / store.HEARTBEAT, {
        "time": store.now_iso(), "job": job, "state": None, "update": update,
        "env_steps": 100 * update})


def test_pm_finish_of_a_running_training_with_no_resume_point_keeps_the_request(
        tmp_path, slurm, monkeypatch):
    """Round 19 item 4 (B4/B5 round 17; round 18's S3 refused this): link 1
    started and died at update 3, before its first resume point; link 2 is
    RUNNING in squeue, its trainer not started. Only a start out of planned
    removes a request, so pm finish records it with the heartbeat's count
    and says link 2's trainer takes the run over from update 0 and trains
    back to that count. A contract re-stamp (a note entry) is no start;
    once link 2's trainer has started, pm finish says it ends the run at
    the count. A killed training with no resume point is refused, with a
    live link and without: it runs again only after pm plan --rerun."""
    _new_code(monkeypatch)
    tp = _tranche(tmp_path, [_training()])
    assert launcher.plan(tp, out=_quiet) == 0
    store.set_status(RID, "running", job="1")                # link 1, gone
    _heartbeat_at(3)
    assert not launcher.resume_path(RID).exists()
    slurm.jobs["2"] = (launcher.link_name(RID), "RUNNING")   # link 2, before its trainer
    m = store.read_manifest(RID)
    m["history"].append({"status": "running", "time": store.now_iso(), "job": "2",
                         "reason": "a contract re-stamp (test)", "contract_restamped": {}})
    store.atomic_write_json(store.manifest_path(RID), m)
    lines = []
    assert launcher.finish_run(RID, "enough (test)", out=lines.append) == 0
    req = store.finish_request(RID)
    assert req["env_steps_at_request"] == 300 and req["update_at_request"] == 3
    assert lines[0].endswith("; the trainer ends the run at the first update boundary at or "
                             "past 300 environment steps, the most this attempt had reached by "
                             "its heartbeat")
    assert lines[1] == (f"finish     {RID}: link job 2 is running it, and its trainer has not "
                        "started; when it does, it takes it over from update 0 and trains back "
                        "to 300 environment steps before it ends it, complete, with its resume "
                        "point and navigate_final.pt")
    (paths.run_dir(RID) / store.FINISH_REQUEST).unlink()
    store.set_status(RID, "running", job="2")                # link 2's TrainingHook.start
    assert launcher.trainer_job(store.read_manifest(RID)) == "2"
    lines = []
    assert launcher.finish_run(RID, "enough (test)", out=lines.append) == 0
    assert lines[1] == (f"finish     {RID}: link job 2 is running it, and its trainer, which "
                        "started under job 2, ends the run, complete, with its resume point and "
                        "navigate_final.pt, at the first update boundary at or past 300 "
                        "environment steps: its next one, unless it started below that count, "
                        "when it trains back to it first")
    assert store.finish_request(RID)["reason"] == "enough (test)"
    # A run that is not running has no trainer, whatever its last start named.
    m = store.read_manifest(RID)
    assert launcher.trainer_job(dict(m, status="failed")) is None
    (paths.run_dir(RID) / store.FINISH_REQUEST).unlink()
    store.set_status(RID, "killed", reason="signal 15 (test)", cause="signal")
    n = len(launcher.chain_events(RID))
    for live in (True, False):
        if not live:
            del slurm.jobs["2"]
        with pytest.raises(launcher.LaunchError, match=re.escape(
                f"{RID} is killed and has no resume point ({launcher.resume_path(RID)}): it "
                f"runs again only after `pm plan --rerun {RID} --reason TEXT`")):
            launcher.finish_run(RID, "enough (test)", out=_quiet)
    assert store.finish_request(RID) is None and len(launcher.chain_events(RID)) == n


def test_pm_finish_of_a_fresh_link_before_its_first_resume_point(tmp_path, slurm,
                                                                 monkeypatch):
    """S3: pm finish while link 1 runs from update 0, before its first resume
    point, once its trainer has started: the request stays, and the trainer
    ends the run complete at its next update boundary."""
    _new_code(monkeypatch)
    tp = _tranche(tmp_path, [_training(extra=["--updates", "30", "--link_after", "1000",
                                              "--update_s", "3"])])
    assert launcher.plan(tp, out=_quiet) == 0
    _launch(tp)
    batch = _only_batch()
    errors, lines, resumed = [], [], []

    def started():
        job = getattr(slurm, "last", None)
        return job is not None and launcher.trainer_job(store.read_manifest(RID)) == job

    def finish_once_the_trainer_started():
        if _wait_for(started, "the trainer's start", errors):
            lines.append(launcher.finish_run(RID, "enough (test)", out=lines.append))
            resumed.append(launcher.resume_path(RID).exists())

    th = threading.Thread(target=finish_once_the_trainer_started, daemon=True)
    th.start()
    assert _link(slurm, monkeypatch, batch) == 0
    th.join(10)
    assert errors == [] and lines[-1] == 0 and resumed == [False], (lines, resumed)
    m = store.read_manifest(RID)
    assert m["status"] == "complete" and m["finish"]["update"] == 1
    assert not [h for h in m["history"] if "finish_request_cleared" in h]


def test_a_lifted_stop_on_a_run_killed_before_it_replans_as_an_infrastructure_stop(
        tmp_path, ckpt, slurm):
    """N1 (the review's A10): a protocol run killed by a preemption (cause
    signal) before a person stopped it. pm stop sends its queue file to
    done/ and leaves its end alone; --resume requeues it. The worker that
    claims it plans it again as the infrastructure stop it was and names the
    lifted stop, never "killed by pm stop"; the re-plan counts toward
    KILL_LIMIT."""
    (rid,) = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0], name="B7-n1")
    store.set_status(rid, "running", job="994")
    store.set_status(rid, "killed", reason="signal 15 (Slurm time limit or scancel)",
                     cause="signal")
    assert launcher.stop_run(rid, "look at the grid first (test)", out=_quiet) == 0
    assert store.end_cause(store.read_manifest(rid)) == "signal"   # not the stop's end
    rc, lines = _launch(launcher.tranches_dir() / "B7-n1.yaml", resume=[rid])
    assert any(ln.startswith(f"requeued   {rid}") for ln in lines), lines
    w, got = _claimed("B7-n1", "995")
    assert got is not None
    planned = store.read_manifest(rid)["history"][-1]
    assert planned["status"] == "planned" and not planned.get("stopped")
    assert ("pm worker 995 reruns it: it was killed (signal 15 (Slurm time limit or scancel), "
            "cause signal) before a person's stop, an infrastructure stop that a worker reruns "
            "(runbook §8.3, §9); ") in planned["reason"]
    assert "lifted the stop at" in planned["reason"]
    assert "(pm launch --resume lifted its pm stop)" in planned["reason"]
    assert "killed by pm stop" not in planned["reason"]
    assert len(store._resubmissions(store.read_manifest(rid), ("killed",))) == 1


def test_pm_finish_names_resume_when_the_last_link_never_started(tmp_path, slurm,
                                                                 monkeypatch):
    """N3: pm finish with no live link after a person cancelled the pending
    link 2 (after link 1's LINK_DONE). The next link takes --resume (item
    11), and pm finish says so; while sacct reports the link pending, the
    line is the general one."""
    _new_code(monkeypatch)
    tp = _tranche(tmp_path, [_training(extra=["--updates", "6"])])
    assert launcher.plan(tp, out=_quiet) == 0
    _launch(tp)
    batch = _only_batch()
    assert _link(slurm, monkeypatch, batch) == 0             # u1-u2, LINK_DONE
    (job2,) = [j for j, (_n, st) in slurm.jobs.items() if st == "PENDING"]
    del slurm.jobs[job2]
    slurm.sacct[job2] = "CANCELLED by 12345"
    lines = []
    assert launcher.finish_run(RID, "enough (test)", out=lines.append) == 0
    assert lines[-1] == (f"finish     {RID}: no link is live: its last link, job {job2}, ended "
                         f"CANCELLED before it started, so `pm launch B7-test --resume {RID}` "
                         "submits its next link, which ends it, complete, with its resume point "
                         "and navigate_final.pt, at the first update boundary at or past 200 "
                         "environment steps: at once, with no further update, if its resume "
                         "point is there already, and otherwise once it has trained back to that "
                         "count from its resume point (up to one resume cadence)")
    (paths.run_dir(RID) / store.FINISH_REQUEST).unlink()
    slurm.sacct[job2] = "PENDING"
    lines = []
    assert launcher.finish_run(RID, "enough (test)", out=lines.append) == 0
    assert lines[-1].startswith(f"finish     {RID}: no link is live: its next link ends it")
    assert f"(with `--resume {RID}` if its last link did not end with LINK_DONE)" in lines[-1]


@pytest.mark.parametrize("how", ["error", "timeout", "silent"])
def test_a_sacct_that_cannot_answer_leaves_the_link_to_be_submitted(tmp_path, slurm, how):
    """N4 (the review's A1): sacct that fails (rc 1), times out or prints
    nothing never reads as an unstarted link's end: sacct_state gives None,
    and submit_link submits as before. Only sacct's own CANCELLED,
    NODE_FAIL or BOOT_FAIL refuses. Round 19 item 1: when the caller passed
    its own cancel of that link (the watchdog's stall cancel), the submitted
    event still names it, with state None, as it does after --resume."""
    tp = _tranche(tmp_path, [_training()])
    assert launcher.plan(tp, out=_quiet) == 0
    _launch(tp)
    batch = launcher.read_batch(_only_batch())
    (job1,) = [j for j, (n, _st) in slurm.jobs.items() if n == launcher.link_name(RID)]
    del slurm.jobs[job1]
    slurm.sacct[job1] = "CANCELLED"
    assert launcher.unstarted_link(RID) == (job1, "CANCELLED")
    slurm.sacct_fail = how
    assert launcher.sacct_state(job1) is None
    assert launcher.last_link_unstarted(RID) == job1
    assert launcher.unstarted_link(RID) is None
    n = len(slurm.sbatches())
    job = launcher.submit_link(RID, batch, 1, reason="watchdog (test)", out=_quiet,
                               own_cancel=job1)
    assert job is not None and len(slurm.sbatches()) == n + 1
    ev = launcher.chain_events(RID)[-1]
    assert ev["event"] == "submitted" and str(ev["job"]) == job
    assert ev["own_cancel"] == {"job": job1, "state": None}
    job = launcher.submit_link(RID, batch, 1, reason="--resume (test)", out=_quiet,
                               resume=True, own_cancel=job)
    assert launcher.chain_events(RID)[-1]["own_cancel"]["state"] is None
    assert launcher.submit_link(RID, batch, 1, reason="watchdog (test)", out=_quiet) is not None
    assert len(slurm.sbatches()) == n + 3
    assert "own_cancel" not in launcher.chain_events(RID)[-1]


def test_a_second_reader_finds_a_moot_stop_already_lifted(tmp_path, slurm, monkeypatch,
                                                         capsys):
    """N5: two readers of a complete run (a worker and pm launch, say) both
    read its stop record before either lifts it. The first moves it to
    stops/lifted/; the second finds it gone, reads that as already lifted
    and writes nothing: one lifted record, one stop_lifted chain event,
    nothing on stderr."""
    tp = _tranche(tmp_path, [_training()])
    assert launcher.plan(tp, out=_quiet) == 0
    stop = _write_stop(RID, "too late (test)", shape="training")
    real = launcher.person_stop
    monkeypatch.setattr(launcher, "person_stop", lambda rid: stop)   # both read it first
    capsys.readouterr()
    first = launcher.moot_stop(RID, "a worker's claim (test)")
    assert first is not None and first["lifted"]["moot"] is True
    assert launcher.moot_stop(RID, "pm launch (test)") is None
    assert "could not lift" not in capsys.readouterr().err
    monkeypatch.setattr(launcher, "person_stop", real)
    assert launcher.person_stop(RID) is None
    assert _moot(RID)["lifted"]["why"] == ("the run completed anyway (a worker's claim (test)), "
                                           "so the stop is moot")
    assert [e["event"] for e in launcher.chain_events(RID)].count("stop_lifted") == 1


# ---------------------------------------------------------------------------
# B7 round 19: queued launcher items from three reviews
# ---------------------------------------------------------------------------

def _child_calls(log: Path, start: int) -> list[list[str]]:
    """The child Slurm's calls logged since byte ``start``: [name, arguments,
    the test pytest was running]."""
    with log.open() as f:
        f.seek(start)
        return [ln.split("\t") for ln in f.read().splitlines()]


SLURM_COMMANDS = ("squeue", "sbatch", "scancel", "sacct", "scontrol", "srun", "salloc", "sinfo")


def test_a_child_process_finds_the_fake_squeue(child_slurm, request):
    """Item 9: a test's child process (the fake trainer's store, here a plain
    python child) finds the fake squeue first on PATH, which answers at once
    as Slurm does for a forgotten job, so the store reads the job as ended;
    the call is logged with the test. The real squeue is never asked. Round
    19b: every Slurm command a child could run resolves to the fake one."""
    start = child_slurm.stat().st_size
    assert Path(shutil.which("squeue")).parent == child_slurm.parent
    r = subprocess.run([sys.executable, "-c", "from analysis.paper_memory import store; "
                        "print(store._squeue_states('5001'), store._slurm_job_alive('5001'))"],
                       cwd=launcher.REPO_ROOT, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout.split() == ["[]", "False"]
    assert _child_calls(child_slurm, start) == [
        ["squeue", "-h -j 5001 -o %A %T", f"{request.node.nodeid} (call)"]] * 2
    for name in SLURM_COMMANDS:
        r = subprocess.run(["sh", "-c", f"command -v {name}"], capture_output=True, text=True,
                           timeout=60)
        assert r.stdout.strip() == str(child_slurm.parent / name), name


# Round 19b item 8: an environment captured when this module is imported,
# before any fixture runs (the slow suite's fixtures build their children's
# env from os.environ in a module-scoped fixture).
ENV_AT_IMPORT = dict(os.environ)


@pytest.fixture(scope="module")
def _module_child_squeue() -> str:
    return subprocess.run(["sh", "-c", "command -v squeue"], capture_output=True, text=True,
                          timeout=60).stdout.strip()


def test_a_module_fixtures_child_and_an_import_time_env_find_the_fake_squeue(
        _module_child_squeue, child_slurm):
    """Round 19b item 8 (the review's probe): child_slurm put its commands on
    PATH in the test's own setup, so a module-scoped fixture's child, set up
    before it, and a child given an environment captured at import found
    the cluster's squeue. conftest's pytest_configure puts them on PATH
    before both."""
    want = str(child_slurm.parent / "squeue")
    assert _module_child_squeue == want
    r = subprocess.run(["sh", "-c", "command -v squeue"], env=ENV_AT_IMPORT,
                       capture_output=True, text=True, timeout=60)
    assert r.stdout.strip() == want


def _conftest_module():
    """This package's conftest module, which holds the child Slurm."""
    (mod,) = [m for n, m in sys.modules.items()
              if n.endswith("paper_memory.tests.conftest") and hasattr(m, "_CHILD_SLURM")]
    return mod


def test_a_childs_sbatch_fails_the_test(child_slurm):
    """Round 19b S3 (the review's R7): a child's Slurm command other than
    squeue fails the test at child_slurm's teardown (its check, run here on
    a call the test makes, which it then takes out of the log)."""
    start = child_slurm.stat().st_size
    with pytest.raises(AssertionError) as exc:
        with _conftest_module().child_slurm_check(child_slurm):
            r = subprocess.run(["sbatch", "--wrap", "true"], capture_output=True, text=True,
                               timeout=60)
            assert r.returncode == 1 and "refused by conftest" in r.stderr
    assert str(exc.value).startswith("a child process ran Slurm commands: ['sbatch\\t--wrap "
                                     "true\\t"), str(exc.value)
    # Round 20 item 3 (the review's R8b): sacct is refused as well; only
    # squeue answers.
    with pytest.raises(AssertionError) as exc:
        with _conftest_module().child_slurm_check(child_slurm):
            r = subprocess.run(["sacct", "-j", "5001"], capture_output=True, text=True,
                               timeout=60)
            assert r.returncode == 1 and "refused by conftest" in r.stderr
    assert str(exc.value).startswith("a child process ran Slurm commands: ['sacct\\t-j "
                                     "5001\\t"), str(exc.value)
    with child_slurm.open("r+") as f:
        f.truncate(start)


def test_a_childs_sbatch_outside_any_test_fails_the_run(child_slurm):
    """Round 19b item 8: a module-scoped fixture's child runs before any
    test's child_slurm check starts, so pytest_sessionfinish reads the whole
    log and fails the run on any Slurm command but squeue. Called here on a
    stand-in session after a child's sbatch, whose line the test then takes
    out of the log; a log of squeue calls alone leaves the run as it was."""
    from types import SimpleNamespace
    conftest = _conftest_module()

    def finish() -> SimpleNamespace:
        session = SimpleNamespace(exitstatus=pytest.ExitCode.OK, config=SimpleNamespace(
            pluginmanager=SimpleNamespace(get_plugin=lambda name: None)))
        conftest.pytest_sessionfinish(session, pytest.ExitCode.OK)
        return session

    start = child_slurm.stat().st_size
    assert subprocess.run(["squeue", "-h", "-j", "5001"], capture_output=True,
                          timeout=60).returncode == 1
    assert finish().exitstatus == pytest.ExitCode.OK
    try:
        assert subprocess.run(["sbatch", "--wrap", "true"], capture_output=True,
                              timeout=60).returncode == 1
        assert finish().exitstatus == pytest.ExitCode.TESTS_FAILED
    finally:
        with child_slurm.open("r+") as f:
            f.truncate(start)


def test_a_takeover_from_update_0_after_pm_finish_trains_back_to_the_count(
        tmp_path, slurm, monkeypatch, child_slurm):
    """Item 4 end to end (B4/B5 round 17): link 1 runs from update 0 with no
    resume point and dies by SIGTERM at update 3 or later, so the run is
    running with no resume point and no live link. pm finish records the
    request at the heartbeat's count and says that only the watchdog's
    resubmit continues the run. That link (submitted by hand here) takes the
    run over from update 0, keeps the request, trains back to the count and
    ends the run complete there. Item 9: link 2's store asks squeue about
    link 1's job, and the fake on PATH answers."""
    start = child_slurm.stat().st_size
    _new_code(monkeypatch)
    monkeypatch.setitem(launcher.PROFILES, "smoke-train", dataclasses.replace(
        launcher.PROFILES["smoke-train"], resume_every=None))
    tp = _tranche(tmp_path, [_training(extra=["--updates", "40", "--link_after", "1000",
                                              "--update_s", "0.2", "--hang_beat_s", "0.05"])])
    assert launcher.plan(tp, out=_quiet) == 0
    _launch(tp)
    batch = _only_batch()
    errors = []

    def at_u3():
        hb = store.heartbeat_reached(RID)
        return hb is not None and hb["update"] >= 3

    original = signal.signal(signal.SIGTERM, lambda s, f: None)   # never pytest's end
    try:
        th = _sigterm_link_when(at_u3, errors)
        assert _link(slurm, monkeypatch, batch) == -signal.SIGTERM
        th.join(10)
    finally:
        signal.signal(signal.SIGTERM, original)
    job1 = slurm.last
    assert errors == []
    assert store.read_manifest(RID)["status"] == "running"
    assert not launcher.resume_path(RID).exists()
    hb = store.heartbeat_reached(RID)
    lines = []
    assert launcher.finish_run(RID, "enough at u3 (test)", out=lines.append) == 0
    req = store.finish_request(RID)
    want = req["env_steps_at_request"]
    assert want == hb["env_steps"] == 100 * req["update_at_request"] and want >= 300
    (ev,) = [e for e in launcher.chain_events(RID) if e["event"] == "finish_requested"]
    assert ev["env_steps_at_request"] == want and ev["update_at_request"] == want // 100
    assert lines[1] == (
        f"finish     {RID}: no link is live, and it has no resume point, which pm launch needs "
        "to continue a running training: only the watchdog submits its next link, after a "
        "node failure or its own cancel of a stalled link, and that link takes it over from "
        f"update 0 and trains back to {want} environment steps before it ends it, complete, "
        "with its resume point and navigate_final.pt. Any other end waits for a person, and a "
        "new attempt (`pm plan --rerun`) removes the request at its start")
    rc, out = _launch(tp)
    assert any("running with no live job and no resume file" in ln for ln in out), out
    assert _link(slurm, monkeypatch, batch) == 0             # the watchdog's resubmit
    m = store.read_manifest(RID)
    assert m["status"] == "complete" and m["finish"]["reason"] == "enough at u3 (test)"
    assert m["finish"]["update"] == want // 100 and m["env_steps"] == want
    assert not [h for h in m["history"] if "finish_request_cleared" in h]
    assert ["squeue", f"-h -j {job1} -o %A %T"] in [c[:2] for c in
                                                     _child_calls(child_slurm, start)]


def test_pm_finish_names_every_running_link(tmp_path, slurm, monkeypatch):
    """Item 3 (round 18 review N3): with a duplicate, two links of the run
    are PENDING, then RUNNING; pm finish names both (round 19b: the review's
    R13, the pending ones), before and after the trainer of one of them has
    started."""
    _new_code(monkeypatch)
    tp = _tranche(tmp_path, [_training(extra=["--updates", "6"])])
    assert launcher.plan(tp, out=_quiet) == 0
    _launch(tp)
    batch = _only_batch()
    assert _link(slurm, monkeypatch, batch) == 0             # u1-u2, LINK_DONE
    (job2,) = [j for j, (_n, st) in slurm.jobs.items() if st == "PENDING"]
    name = launcher.link_name(RID)
    slurm.jobs["9999"] = (name, "PENDING")                   # a duplicate
    a, b = sorted([job2, "9999"])
    lines = []
    assert launcher.finish_run(RID, "enough (test)", out=lines.append) == 0
    assert lines[1].startswith(f"finish     {RID}: link jobs {a} and {b} have not started; "
                               "when one does, it ends it, complete"), lines
    (paths.run_dir(RID) / store.FINISH_REQUEST).unlink()
    slurm.jobs[job2] = (name, "RUNNING")
    slurm.jobs["9999"] = (name, "RUNNING")
    lines = []
    assert launcher.finish_run(RID, "enough (test)", out=lines.append) == 0
    assert lines[1].startswith(f"finish     {RID}: link jobs {a} and {b} are running it, and "
                               "its trainer has not started; when it does, it ends it, "
                               "complete"), lines
    (paths.run_dir(RID) / store.FINISH_REQUEST).unlink()
    m = store.read_manifest(RID)
    m["history"].append({"status": "running", "time": store.now_iso(), "job": "9999",
                         "reason": "the duplicate's start (test)"})
    store.atomic_write_json(store.manifest_path(RID), m)
    lines = []
    assert launcher.finish_run(RID, "enough (test)", out=lines.append) == 0
    assert lines[1].startswith(f"finish     {RID}: link jobs {a} and {b} are running it, and "
                               "its trainer, which started under job 9999, ends the run"), lines
    assert launcher._link_jobs(["7", "8", "9"]) == "link jobs 7, 8 and 9"


def test_pm_finish_of_a_killed_training_names_pm_resume_until_its_mark(tmp_path, slurm,
                                                                        monkeypatch):
    """Item 6 with item 4: a killed training with a resume point and a
    pending link continues only after pm resume, so pm finish names pm
    resume, not the pending link, whose start without a mark refuses. Once
    the mark is there, the pending link is the next link."""
    _new_code(monkeypatch)
    tp = _tranche(tmp_path, [_training(extra=["--updates", "6"])])
    assert launcher.plan(tp, out=_quiet) == 0
    _launch(tp)
    assert _link(slurm, monkeypatch, _only_batch()) == 0     # u1-u2, LINK_DONE
    (job2,) = [j for j, (_n, st) in slurm.jobs.items() if st == "PENDING"]
    store.set_status(RID, "killed", reason="signal 15 (test)", cause="signal")
    nxt = ("ends it, complete, with its resume point and navigate_final.pt, at the first "
           "update boundary at or past 200 environment steps: at once, with no further "
           "update, if its resume point is there already, and otherwise once it has trained "
           "back to that count from its resume point (up to one resume cadence)")
    lines = []
    assert launcher.finish_run(RID, "enough (test)", out=lines.append) == 0
    assert lines[1] == (f"finish     {RID}: it is killed: after `pm resume {RID} --reason TEXT` "
                        f"(runbook §9.3), its next link {nxt}")
    (paths.run_dir(RID) / store.FINISH_REQUEST).unlink()
    store.mark_resume(RID, "a preemption (test)")
    lines = []
    assert launcher.finish_run(RID, "enough (test)", out=lines.append) == 0
    assert lines[1] == f"finish     {RID}: link job {job2} has not started; when it does, it {nxt}"
    del slurm.jobs[job2]
    slurm.sacct[job2] = "PENDING"
    (paths.run_dir(RID) / store.FINISH_REQUEST).unlink()
    store.set_status(RID, "running", job="7", resume_from=launcher.resume_path(RID),
                     resume_update=2)
    store.set_status(RID, "killed", reason="signal 15 again (test)", cause="signal")
    lines = []
    assert launcher.finish_run(RID, "enough (test)", out=lines.append) == 0
    assert lines[1] == (f"finish     {RID}: it is killed: after `pm resume {RID} --reason TEXT` "
                        f"(runbook §9.3), its next link (`pm launch B7-test`) {nxt}")


def test_pm_finish_refuses_round_15_and_16_code_which_ignores_the_count(tmp_path, slurm,
                                                                       monkeypatch):
    """Item 7 (round 17 review): code from FINISH_READ_SINCE (round 15) up to
    FINISH_COUNT_SINCE (round 17) reads a request but not its count, so a
    link that resumes below the count, or takes the run over from update 0,
    ends the run below it (round 19b item 7 names both); pm finish refuses
    it and says so. Round 19b item 5: round 17 code, up to FINISH_SINCE
    (round 18), acts at the count, but an attempt's first link writes no
    count for up to 120 s. Code from before FINISH_READ_SINCE never reads one. The
    commit graph is a small repository the test builds."""
    monkeypatch.setattr(launcher, "FINISH_ENTRIES", launcher.FINISH_ENTRIES | {FAKE_TRAINER})
    tp = _tranche(tmp_path, [_training()])
    assert launcher.plan(tp, out=_quiet) == 0
    pre, read, r16, count, since = _git_repo(tmp_path / "repo", 5)
    store.record_code(RID, {"sha": r16, "branch": "test", "snapshot": None})
    store.set_status(RID, "running", job="1")
    monkeypatch.setattr(launcher, "REPO_ROOT", tmp_path / "repo")
    monkeypatch.setattr(launcher, "FINISH_READ_SINCE", read)
    monkeypatch.setattr(launcher, "FINISH_COUNT_SINCE", count)
    monkeypatch.setattr(launcher, "FINISH_SINCE", since)
    for sha, what in ((count, "so its links act on a finish request at its count, but an "
                              "attempt's first link writes no count to its heartbeat for up to "
                              "120 s after it starts, whatever updates it has made: a request "
                              "made then holds no count, and if that link ends before it reads "
                              "the request, the next link ends the run below the progress the "
                              "first link had made, at once at its resume point, or after its "
                              "first update when it takes the run over from update 0 (B4/B5 "
                              "round 18 closed that window). Nothing recorded."),
                      (r16, "so its links read a finish request but not its count: a link "
                            "that resumes from a point below the count ends the run there at "
                            "once, with no further update, and one that takes the run over "
                            "from update 0 ends it after its first update, both below the "
                            "count the request records. Nothing recorded."),
                      (read, "so its links read a finish request but not its count"),
                      (pre, "so its links never read a finish request: one would be ignored "
                            "and the run would train on to its cap. Nothing recorded.")):
        m = store.read_manifest(RID)
        m["code"] = dict(m["code"], sha=sha)
        store.atomic_write_json(store.manifest_path(RID), m)
        with pytest.raises(launcher.LaunchError) as exc:
            launcher.finish_run(RID, "x (test)", out=_quiet)
        assert str(exc.value).startswith(
            f"{RID}: its code {sha[:12]} is from before {since[:12]}, {what}"), str(exc.value)
    assert store.finish_request(RID) is None
    assert not [e for e in launcher.chain_events(RID) if e["event"] == "finish_requested"]


def test_a_trainer_start_counts_as_a_started_link(tmp_path, slurm):
    """Item 8 (B8 round 6b review nit 4): link 1's link_start line is torn (a
    node died mid-append; chain_events skips it), but its trainer_start is
    there. The link started: last_link_unstarted gives None, so neither
    unstarted_link nor submit_link reads its NODE_FAIL as an unstarted end,
    and the watchdog's never_started is False. A trainer_start of another
    job starts nothing."""
    from analysis.paper_memory import watchdog
    tp = _tranche(tmp_path, [_training()])
    assert launcher.plan(tp, out=_quiet) == 0
    _launch(tp)
    batch = launcher.read_batch(_only_batch())
    (job1,) = [j for j, (n, _st) in slurm.jobs.items() if n == launcher.link_name(RID)]
    assert launcher.last_link_unstarted(RID) == job1
    with open(launcher.chain_path(RID), "ab") as f:
        f.write(f'{{"event": "link_start", "job": "{job1}", "ti'.encode())
    launcher.chain_event(RID, "trainer_start", job=job1, link=1, mode="fresh", argv=[])
    assert [e["event"] for e in launcher.chain_events(RID)][-2:] == ["submitted",
                                                                       "trainer_start"]
    assert launcher.last_link_unstarted(RID) is None
    assert watchdog.never_started(RID, job1) is False
    del slurm.jobs[job1]
    slurm.sacct[job1] = "NODE_FAIL"
    assert launcher.unstarted_link(RID) is None
    n = len(slurm.sbatches())
    job2 = launcher.submit_link(RID, batch, 2, reason="watchdog (test)", out=_quiet)
    assert job2 is not None and len(slurm.sbatches()) == n + 1
    launcher.chain_event(RID, "trainer_start", job="4242", link=2, mode="continue", argv=[])
    assert launcher.last_link_unstarted(RID) == job2
    assert watchdog.never_started(RID, job2) is True


def test_a_lift_whose_metadata_write_fails_still_records_the_lift(tmp_path, slurm,
                                                                  monkeypatch, capsys):
    """Item 2 (round 18 review N2): the rename lifts the stop, then writing
    who lifted it, when and why into the moved file fails. The chain still
    gets its stop_lifted event (B8's watchdog anchors on it), with
    metadata_missing; moot_stop returns the record and never says "could not
    lift"; stderr says the file lacks them. When the chain append after the
    move fails instead, moot_stop says the stop is lifted and the chain has
    no event."""
    tp = _tranche(tmp_path, [_training()])
    assert launcher.plan(tp, out=_quiet) == 0
    _write_stop(RID, "too late (test)", shape="training")
    real = launcher._write_json

    def full(path, obj):
        if Path(path).parent == launcher.stops_dir() / "lifted":
            raise OSError(28, "No space left on device (test)")
        return real(path, obj)

    monkeypatch.setattr(launcher, "_write_json", full)
    capsys.readouterr()
    rec = launcher.moot_stop(RID, "a link's end (test)")
    err = capsys.readouterr().err
    missing = "OSError: [Errno 28] No space left on device (test)"
    assert rec is not None and rec["lifted"]["moot"] is True
    assert rec["lifted"]["metadata_missing"] == missing
    assert launcher.person_stop(RID) is None
    assert "could not lift" not in err
    assert (f"lifted the pm stop of {RID} (moved to {launcher.stops_dir() / 'lifted'}") in err
    assert (f"but could not write who lifted it, when and why into that file ({missing}); the "
            "chain's stop_lifted event records them") in err
    moved = _moot(RID)
    assert "lifted" not in moved and moved["reason"] == "too late (test)"
    (ev,) = [e for e in launcher.chain_events(RID) if e["event"] == "stop_lifted"]
    assert ev["moot"] is True and ev["metadata_missing"] == missing
    assert ev["why"] == "the run completed anyway (a link's end (test)), so the stop is moot"
    monkeypatch.setattr(launcher, "_write_json", real)
    for p in (launcher.stops_dir() / "lifted").glob(f"{RID}.*.json"):
        p.unlink()
    _write_stop(RID, "again (test)", shape="training")

    def no_chain(run_id, event, **kw):
        raise OSError(5, "Input/output error (test)")

    monkeypatch.setattr(launcher, "chain_event", no_chain)
    assert launcher.moot_stop(RID, "a worker's claim (test)") is None
    assert launcher.person_stop(RID) is None and _moot(RID)["lifted"]["moot"] is True
    assert capsys.readouterr().err == (
        f"pm queue: lifted the moot stop of complete run {RID}, but its chain has no "
        "stop_lifted event (OSError: [Errno 5] Input/output error (test))\n")


def test_pm_finish_prints_a_store_refusal_as_one_line(tmp_path, slurm, monkeypatch, capsys):
    """Item 10: pm finish prints a StoreError from request_finish as one line
    on stderr, prints nothing on stdout, records nothing and exits 1. Round
    19b S1: B4/B5 round 18's own refusal of an unreadable heartbeat says
    "nothing was recorded, try again", so pm finish adds no "; nothing
    recorded" to it; a refusal that does not say so (a second request) gets
    it. The first request's reason has a line break, which the second's
    refusal quotes and pm finish folds."""
    _new_code(monkeypatch)
    tp = _tranche(tmp_path, [_training(extra=["--updates", "6"])])
    assert launcher.plan(tp, out=_quiet) == 0
    _launch(tp)
    assert _link(slurm, monkeypatch, _only_batch()) == 0     # u1-u2, LINK_DONE
    hb = paths.run_dir(RID) / store.HEARTBEAT
    hb.write_text("{not json")
    try:
        json.loads("{not json")
    except ValueError as exc:
        why = str(exc)
    n = len(launcher.chain_events(RID))
    capsys.readouterr()
    assert cli.main(["finish", RID, "--reason", "enough (test)"]) == 1
    cap = capsys.readouterr()
    assert cap.out == ""
    assert cap.err == (f"pm finish: {RID}: {hb} is not JSON ({why}). A finish request holds "
                       "the count the run has reached, which the heartbeat says; nothing was "
                       "recorded, try again\n")
    assert store.finish_request(RID) is None and len(launcher.chain_events(RID)) == n
    _heartbeat_at(2)
    assert cli.main(["finish", RID, "--reason", "enough\n(test)"]) == 0
    req = store.finish_request(RID)
    assert req["reason"] == "enough\n(test)"
    capsys.readouterr()
    assert cli.main(["finish", RID, "--reason", "again (test)"]) == 1
    cap = capsys.readouterr()
    assert cap.out == "" and cap.err == (
        f"pm finish: {RID} already has a finish request, by {req['who']} at {req['time']}: "
        "enough (test); nothing recorded\n")
    assert store.finish_request(RID) == req


# ---------------------------------------------------------------------------
# A tranche's hold (round 19 item 11, the B17 review's blocker B2)
# ---------------------------------------------------------------------------

HOLD = "not approved yet:\n  the meta arm waits for a person's review\n"
HOLD_LINE = "not approved yet: the meta arm waits for a person's review"


def _everything() -> dict[str, bytes | None]:
    """Every path under the store root, directories included (None), with
    each file's bytes."""
    root = paths.root()
    if not root.exists():
        return {}
    return {str(p.relative_to(root)): p.read_bytes() if p.is_file() else None
            for p in sorted(root.rglob("*"))}


def _with_hold(tp: Path, hold) -> Path:
    t = yaml.safe_load(tp.read_text())
    tp.write_text(yaml.safe_dump({**t, "hold": hold}))
    return tp


HELD_TAIL = launcher.HELD_TAIL


def _held(where: Path, name: str = "B7-test") -> str:
    return f'tranche {name} is held: {where} says "{HOLD_LINE}"' + HELD_TAIL


def test_pm_plan_and_pm_launch_refuse_a_held_tranche_and_write_nothing(tmp_path, ckpt, slurm,
                                                                       capsys):
    """Item 11: the B17 reviewer planned the not-yet-approved T3-meta-train
    in a scratch store, and pm launch --dry-run printed its sbatch lines;
    only a YAML comment held it. pm plan and pm launch (a real launch,
    --dry-run and --resume) refuse a tranche with a non-empty ``hold``
    before they take their locks: they print the text and the file and
    write nothing. With the hold blank the same tranche plans and
    launches."""
    tp = _with_hold(_tranche(tmp_path, [_training(), _protocol(ckpt)]), HOLD)

    def refused():
        before = _everything()
        with pytest.raises(launcher.LaunchError) as exc:
            launcher.plan(tp, out=_quiet)
        assert str(exc.value) == _held(tp)
        for kw in ({}, {"dry_run": True}, {"resume": [RID]}):
            with pytest.raises(launcher.LaunchError) as exc:
                _launch(tp, **kw)
            assert str(exc.value) == _held(tp), kw
        capsys.readouterr()
        assert cli.main(["plan", str(tp)]) == 1
        assert capsys.readouterr().err == f"pm plan: {_held(tp)}\n"
        assert cli.main(["launch", str(tp), "--smoke", "--dry-run"]) == 1
        assert capsys.readouterr().err == f"pm launch: {_held(tp)}\n"
        assert _everything() == before
        assert not store.manifest_path(RID).exists() and not launcher.tranches_dir().exists()
        assert slurm.calls == [] and slurm.snapshots == []

    # While another pm plan and pm launch hold their locks, the hold is
    # found first; and with no lock held, nothing is written either.
    locks = [(paths.queue_dir() / f, launcher.take_lock(paths.queue_dir() / f, what))
             for f, what in ((launcher.PLAN_LOCK, "pm plan"),
                             (launcher.LAUNCH_LOCK, "pm launch"))]
    refused()
    for lp, lock in locks:
        launcher.drop_lock(lp, lock)
    refused()
    for blank in ("", " \n ", None):
        _with_hold(tp, blank)
        assert launcher.plan(tp, out=_quiet) == 0
    assert yaml.safe_load((launcher.tranches_dir() / tp.name).read_text())["hold"] is None
    assert store.read_manifest(RID)["status"] == "planned"
    rc, _lines = _launch(tp, k=1)
    assert rc == 0 and slurm.sbatches() and len(slurm.snapshots) == 1


def test_a_hold_must_be_text(tmp_path, slurm):
    """Item 11: a hold that is not text (YAML reads ``hold: no`` as False)
    is refused as a hold is, so a misread hold never lets a tranche run."""
    tp = _tranche(tmp_path, [_training()])
    before = _everything()
    for value in (False, True, 3, ["a"]):
        _with_hold(tp, value)
        for act in (lambda: launcher.plan(tp, out=_quiet), lambda: _launch(tp, dry_run=True)):
            with pytest.raises(launcher.LaunchError) as exc:
                act()
            assert str(exc.value) == (f"{tp}: hold must be text saying why the tranche must "
                                      f"not run, not {value!r}; nothing written")
    assert _everything() == before and slurm.calls == []


def test_a_hold_in_the_committed_file_holds_a_tranche_planned_before_it(tmp_path, slurm,
                                                                        monkeypatch):
    """Item 11: ``pm launch NAME`` reads the store's copy of the tranche,
    which pm plan wrote before the hold, so a hold in the committed file
    (analysis/paper_memory/tranches/NAME.yaml) counts too. pm launch by name
    or by the path of any copy (--dry-run and --resume too) and pm plan of
    any copy are refused, naming the committed file. A committed file that
    cannot be read is refused too."""
    committed = tmp_path / "committed"
    committed.mkdir()
    monkeypatch.setattr(launcher, "COMMITTED_TRANCHES", committed)
    tp = _tranche(tmp_path, [_training()])
    assert launcher.plan(tp, out=_quiet) == 0
    assert _launch("B7-test")[0] == 0                   # reads queue/tranches/B7-test.yaml
    assert len(slurm.sbatches()) == 1
    cp = committed / "B7-test.yaml"
    cp.write_text(tp.read_text())
    _with_hold(cp, HOLD)
    copy = launcher.tranches_dir() / "B7-test.yaml"
    before, n = _everything(), len(slurm.calls)
    for arg in ("B7-test", tp, copy):
        for kw in ({}, {"dry_run": True}, {"resume": [RID]}):
            with pytest.raises(launcher.LaunchError) as exc:
                _launch(arg, **kw)
            assert str(exc.value) == _held(cp), (arg, kw)
    for p in (tp, copy, cp):
        with pytest.raises(launcher.LaunchError) as exc:
            launcher.plan(p, out=_quiet)
        assert str(exc.value) == _held(cp), p
    cp.write_text("tranche: [B7-test\n")
    with pytest.raises(launcher.LaunchError) as exc:
        _launch("B7-test", dry_run=True)
    assert str(exc.value).startswith(f"tranche B7-test: its committed file {cp} cannot be "
                                     "read (")
    assert str(exc.value).endswith("so whether it holds the tranche is unknown; nothing written")
    assert _everything() == before and len(slurm.calls) == n
    cp.unlink()
    assert _launch("B7-test", dry_run=True)[0] == 0


# ---------------------------------------------------------------------------
# Round 19b (the delta review of round 19)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("status", ["failed", "killed"])
def test_pm_finish_refuses_a_failed_or_killed_training_with_no_resume_point(
        tmp_path, slurm, monkeypatch, status):
    """Round 19 item 4, round 19b S3 (the review's R1: only killed was
    tested): a failed or killed training with no resume point runs again
    only after pm plan --rerun, whose start removes a request, so pm finish
    refuses it, with no live link and with one, and records nothing."""
    _new_code(monkeypatch)
    tp = _tranche(tmp_path, [_training()])
    assert launcher.plan(tp, out=_quiet) == 0
    store.set_status(RID, "running", job="1")
    _heartbeat_at(3)
    store.set_status(RID, status, reason=f"{status} at u3 (test)",
                     cause="signal" if status == "killed" else "raised")
    want = (f"{RID} is {status} and has no resume point ({launcher.resume_path(RID)}): it runs "
            f"again only after `pm plan --rerun {RID} --reason TEXT`, and that start from "
            "update 0 is a new attempt, which removes a finish request; nothing recorded. "
            "There is nothing to finish before its first resume point")
    for live in (False, True):
        if live:
            slurm.jobs["5005"] = (launcher.link_name(RID), "RUNNING")
        with pytest.raises(launcher.LaunchError) as exc:
            launcher.finish_run(RID, "enough (test)", out=_quiet)
        assert str(exc.value) == want, live
    assert store.finish_request(RID) is None
    assert not [e for e in launcher.chain_events(RID) if e["event"] == "finish_requested"]


def test_pm_finish_with_no_count_names_what_the_next_link_does(tmp_path, slurm, monkeypatch):
    """Round 19b S3 (the review's R2 and R3): a request with no count (no
    heartbeat file, the one case B4/B5 round 18 records none). A link that
    takes the run over from update 0 ends it after its first update; a link
    that resumes ends it at its start, with no further update."""
    _new_code(monkeypatch)
    end = "complete, with its resume point and navigate_final.pt"
    tp = _tranche(tmp_path, [_training()])
    assert launcher.plan(tp, out=_quiet) == 0
    store.set_status(RID, "running", job="1")
    assert not (paths.run_dir(RID) / store.HEARTBEAT).exists()
    slurm.jobs["5005"] = (launcher.link_name(RID), "PENDING")
    lines = []
    assert launcher.finish_run(RID, "enough (test)", out=lines.append) == 0
    assert store.finish_request(RID)["env_steps_at_request"] is None
    assert lines[0].endswith("; the heartbeat holds no count, so the trainer ends the run at "
                             "its next update boundary")
    assert lines[1] == (f"finish     {RID}: link job 5005 has not started; when it does, it "
                        f"takes it over from update 0 and ends it after its first update, {end}")
    (paths.run_dir(RID) / store.FINISH_REQUEST).unlink()
    rp = launcher.resume_path(RID)
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps({"config": {}, "update": 2}))
    lines = []
    assert launcher.finish_run(RID, "enough (test)", out=lines.append) == 0
    assert lines[1] == (f"finish     {RID}: link job 5005 has not started; when it does, it "
                        f"ends it at once, {end}, with no further update")


def test_a_protocol_stops_lift_whose_metadata_write_fails_says_nothing_else_records_them(
        tmp_path, ckpt, slurm, monkeypatch, capsys):
    """Round 19 item 2, round 19b S3 (the review's R4): a protocol run has no
    chain, so when the write of who lifted its stop, when and why fails
    after the rename, stderr says nothing else records them."""
    (pid,) = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0], name="B7-liftp")
    _write_stop(pid, "a bad seed (test)")
    real = launcher._write_json

    def full(path, obj):
        if Path(path).parent == launcher.stops_dir() / "lifted":
            raise OSError(28, "No space left on device (test)")
        return real(path, obj)

    monkeypatch.setattr(launcher, "_write_json", full)
    capsys.readouterr()
    rec = launcher.lift_stop(pid, "a person resumed it (test)")
    err = capsys.readouterr().err
    (dest,) = (launcher.stops_dir() / "lifted").glob(f"{pid}.*.json")
    missing = "OSError: [Errno 28] No space left on device (test)"
    assert err == (f"pm: lifted the pm stop of {pid} (moved to {dest}), but could not write "
                   f"who lifted it, when and why into that file ({missing}); nothing else "
                   "records them\n")
    assert rec["lifted"]["metadata_missing"] == missing and launcher.person_stop(pid) is None


def test_committed_tranches_is_the_directory_of_the_committed_tranche_files():
    """Round 19b S3 (the review's R9): every hold test patches
    COMMITTED_TRANCHES, so a wrong path here would turn the committed-file
    check off unseen. It is this package's tranches/ directory, and each
    committed tranche's name is its file's name, since the check looks the
    committed file up by the tranche's name."""
    d = Path(__file__).resolve().parents[1] / "tranches"
    assert launcher.COMMITTED_TRANCHES.resolve() == d and d.is_dir()
    files = sorted(d.glob("*.yaml"))
    assert files
    for f in files:
        t, _text = launcher.load_tranche(f)
        assert t["tranche"] == f.stem, f


def test_pm_finish_refuses_a_stopped_training_with_no_resume_point(tmp_path, slurm,
                                                                   monkeypatch):
    """Round 19b S2 (the review's probe): a running training with no resume
    point (link 1 died at update 3) and a person's stop whose wait ran out,
    so it still reads running. No link can act on a request: the cancelled
    link ends the run killed, and the stop's lift, pm launch --resume,
    refuses a running training with no resume file. pm finish refuses, with
    no live link and with the cancelled one still in squeue, and records
    nothing. Round 18 refused this case; round 19 accepted it."""
    _new_code(monkeypatch)
    tp = _tranche(tmp_path, [_training()])
    assert launcher.plan(tp, out=_quiet) == 0
    store.set_status(RID, "running", job="1")
    _heartbeat_at(3)
    stop = _write_stop(RID, "enough (test)", shape="training")
    want = (f"{RID} has a person's stop ({launcher.stop_reason(stop)}) and no resume point "
            f"({launcher.resume_path(RID)}), so no link can act on a finish request: the link "
            "the stop cancelled ends the run killed, `pm launch --resume` refuses a running "
            "training with no resume file, and a killed training with no resume point runs "
            f"again only after `pm plan --rerun {RID} --reason TEXT`, whose start from update "
            "0 is a new attempt that removes the request; nothing recorded")
    with pytest.raises(launcher.LaunchError) as exc:
        launcher.finish_run(RID, "enough (test)", out=_quiet)
    assert str(exc.value) == want
    rc, out = _launch(tp, resume=[RID])
    assert any(RID in ln and "running with no live job and no resume file" in ln
               for ln in out), out
    assert launcher.person_stop(RID) == stop
    slurm.jobs["5005"] = (launcher.link_name(RID), "COMPLETING")
    with pytest.raises(launcher.LaunchError) as exc:
        launcher.finish_run(RID, "enough (test)", out=_quiet)
    assert str(exc.value) == want
    assert store.finish_request(RID) is None
    assert not [e for e in launcher.chain_events(RID) if e["event"] == "finish_requested"]


def test_pm_plan_rerun_refuses_a_run_of_a_held_tranche(tmp_path, ckpt, slurm, monkeypatch,
                                                       capsys):
    """Round 19b item 4 (the coordinator's decision, on the review's probe):
    a tranche held after planning. Its killed protocol run, whose queue file
    a worker sent to done/, is not planned again: pm plan --rerun refuses as
    pm plan and pm launch do, changes nothing, and the file stays out of
    todo/, where a worker launched before the hold would claim it. With the
    hold blank the rerun goes through."""
    committed = tmp_path / "committed"
    committed.mkdir()
    monkeypatch.setattr(launcher, "COMMITTED_TRANCHES", committed)
    (rid,) = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0], name="B7-test")
    store.set_status(rid, "killed", reason="signal 15 (test)", cause="signal")
    launcher.done_dir().mkdir(parents=True, exist_ok=True)
    os.rename(launcher.todo_dir() / f"{rid}.json", launcher.done_dir() / f"{rid}.json")
    cp = committed / "B7-test.yaml"
    cp.write_text((tmp_path / "B7-test.yaml").read_text())
    _with_hold(cp, HOLD)
    before = _everything()
    with pytest.raises(launcher.LaunchError) as exc:
        launcher.rerun(rid, "node lost (test)", out=_quiet)
    assert str(exc.value) == _held(cp)
    capsys.readouterr()
    assert cli.main(["plan", "--rerun", rid, "--reason", "node lost (test)"]) == 1
    assert capsys.readouterr().err == f"pm plan: {_held(cp)}\n"
    assert _everything() == before
    assert store.read_manifest(rid)["status"] == "killed"
    assert not (launcher.todo_dir() / f"{rid}.json").exists()
    # Round 20 item 2 (the review's R16): with the store's planned copy gone,
    # run_hold reads the committed file alone, and the rerun is refused.
    planned = launcher.tranches_dir() / "B7-test.yaml"
    keep = planned.read_bytes()
    planned.unlink()
    with pytest.raises(launcher.LaunchError) as exc:
        launcher.rerun(rid, "node lost (test)", out=_quiet)
    assert str(exc.value) == _held(cp)
    assert not (launcher.todo_dir() / f"{rid}.json").exists()
    planned.write_bytes(keep)
    _with_hold(cp, "")
    launcher.rerun(rid, "node lost (test)", out=_quiet)
    assert store.read_manifest(rid)["status"] == "planned"
    assert (launcher.todo_dir() / f"{rid}.json").exists()


def test_pm_finish_under_a_hold_names_no_pm_launch(tmp_path, slurm, monkeypatch):
    """Round 19b item 6 (the review's probe): a training between links (its
    chain's next submit failed) waits for pm launch, which a hold refuses,
    --resume too. pm finish records the request and names pm launch only
    after "once the hold is lifted", said once (round 20 item 3). With a
    person's stop as well, the stop's lift waits for the hold too. Round 20
    item 1 (the review's R18 and R19): the line for a last link that ended
    before it started, and the line for a killed run waiting for pm
    resume."""
    _new_code(monkeypatch)
    committed = tmp_path / "committed"
    committed.mkdir()
    monkeypatch.setattr(launcher, "COMMITTED_TRANCHES", committed)
    tp = _tranche(tmp_path, [_training(extra=["--updates", "6"])])
    assert launcher.plan(tp, out=_quiet) == 0
    _launch(tp)
    batch = _only_batch()
    real = launcher.submit_link

    def failing(run_id, batch_, link, **kw):
        if kw.get("after"):
            raise launcher.LaunchError("sbatch failed (test)")
        return real(run_id, batch_, link, **kw)

    monkeypatch.setattr(launcher, "submit_link", failing)
    with pytest.raises(launcher.LaunchError, match="sbatch failed"):
        _link(slurm, monkeypatch, batch)                     # u1-u2, LINK_DONE, no next link
    monkeypatch.setattr(launcher, "submit_link", real)
    cp = committed / "B7-test.yaml"
    cp.write_text(tp.read_text())
    _with_hold(cp, HOLD)
    held = (f'its tranche B7-test is held ({cp} says "{HOLD_LINE}"), so pm launch submits '
            "nothing")
    nxt = ("ends it, complete, with its resume point and navigate_final.pt, at the first "
           "update boundary at or past 200 environment steps: at once, with no further "
           "update, if its resume point is there already, and otherwise once it has trained "
           "back to that count from its resume point (up to one resume cadence)")
    lines = []
    assert launcher.finish_run(RID, "enough (test)", out=lines.append) == 0
    assert lines[1] == (f"finish     {RID}: no link is live, and {held}; once the hold is "
                        "lifted, `pm launch B7-test` submits its next link (with `--resume "
                        f"{RID}` if its last link did not end with LINK_DONE), which {nxt}")
    for kw in ({}, {"resume": [RID]}):
        with pytest.raises(launcher.LaunchError, match="tranche B7-test is held"):
            _launch("B7-test", **kw)
    (paths.run_dir(RID) / store.FINISH_REQUEST).unlink()
    stop = _write_stop(RID, "wait for the review (test)", shape="training")
    lines = []
    assert launcher.finish_run(RID, "enough (test)", out=lines.append) == 0
    assert lines[1] == (f"finish     {RID}: a person stopped it ({launcher.stop_reason(stop)}), "
                        f"and {held}; once the hold is lifted, `pm launch B7-test --resume "
                        f"{RID}` lifts the stop, and the next link {nxt}")
    launcher.lift_stop(RID, "the review is done (test)")
    (paths.run_dir(RID) / store.FINISH_REQUEST).unlink()
    # The last link was cancelled before it started (R18).
    monkeypatch.setattr(launcher, "unstarted_link", lambda rid: ("5009", "CANCELLED"))
    lines = []
    assert launcher.finish_run(RID, "enough (test)", out=lines.append) == 0
    assert lines[1] == (f"finish     {RID}: no link is live: its last link, job 5009, ended "
                        f"CANCELLED before it started, and {held}; once the hold is lifted, "
                        f"`pm launch B7-test --resume {RID}` submits its next link, which "
                        f"{nxt}")
    monkeypatch.setattr(launcher, "unstarted_link", lambda rid: None)
    (paths.run_dir(RID) / store.FINISH_REQUEST).unlink()
    # Killed between links, with no pm resume mark yet (R19).
    store.set_status(RID, "killed", reason="signal 15 (test)", cause="signal")
    assert launcher.resume_mark(RID, store.read_manifest(RID)) is None
    lines = []
    assert launcher.finish_run(RID, "enough (test)", out=lines.append) == 0
    assert lines[1] == (f"finish     {RID}: it is killed, and {held}; once the hold is lifted "
                        f"and `pm resume {RID} --reason TEXT` (runbook §9.3) answers its end, "
                        f"`pm launch B7-test` submits its next link, which {nxt}")
    for ln in lines[1:]:
        assert ln.count("once the hold is lifted") == 1, ln


# ---------------------------------------------------------------------------
# Round 20 (the delta review of round 19b, and items queued from earlier)
# ---------------------------------------------------------------------------

def test_pm_finish_refuses_while_a_tranche_file_cannot_be_read(tmp_path, slurm, monkeypatch,
                                                               capsys):
    """Round 20 item 3: pm finish reads the run's tranche files only for its
    advice (whether a hold is on). When the store's planned copy cannot be
    read, or the committed file's hold is not text, it refuses, says that
    it records nothing ("nothing recorded", pm finish's word, not pm plan's
    "nothing written") and why it read the file. With the files readable
    the same request is recorded."""
    _new_code(monkeypatch)
    committed = tmp_path / "committed"
    committed.mkdir()
    monkeypatch.setattr(launcher, "COMMITTED_TRANCHES", committed)
    tp = _tranche(tmp_path, [_training()])
    assert launcher.plan(tp, out=_quiet) == 0
    store.set_status(RID, "running", job="1")
    _heartbeat_at(3)
    rp = launcher.resume_path(RID)
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps({"config": {}, "update": 2}))
    why = (". pm finish reads the tranche's files only for its advice on what happens next, "
           "and records no request until it can read them; nothing recorded\n")
    planned = launcher.tranches_dir() / "B7-test.yaml"
    keep = planned.read_text()
    planned.write_text("tranche: [B7-test\n")
    capsys.readouterr()
    assert cli.main(["finish", RID, "--reason", "enough (test)"]) == 1
    err = capsys.readouterr().err
    assert err.startswith(f"pm finish: {RID}: tranche B7-test: its planned copy {planned} "
                          "cannot be read ("), err
    assert err.endswith("so whether it holds the tranche is unknown" + why), err
    assert "nothing written" not in err and store.finish_request(RID) is None
    planned.write_text(keep)
    cp = committed / "B7-test.yaml"
    cp.write_text(tp.read_text())
    _with_hold(cp, ["not", "text"])
    assert cli.main(["finish", RID, "--reason", "enough (test)"]) == 1
    assert capsys.readouterr().err == (
        f"pm finish: {RID}: {cp}: hold must be text saying why the tranche must not run, not "
        "['not', 'text']" + why)
    assert store.finish_request(RID) is None
    cp.unlink()
    assert launcher.finish_run(RID, "enough (test)", out=_quiet) == 0
    assert store.finish_request(RID) is not None



def test_pm_finish_warns_about_another_committed_tranche_it_cannot_read(tmp_path, slurm,
                                                                         monkeypatch, capsys):
    """Round 20, the coordinator's decision 2: committed tranche files other
    than the run's own that cannot be read for the run-id rule (one that
    does not parse, a hold that is not text, a held one whose runs cannot
    be expanded) refuse pm plan, pm launch and pm plan --rerun, which make
    work, naming the first file. pm finish records a person's decision
    about one training, so it records the request and warns on stderr once
    per file, naming it. A file of the run's own tranche that cannot be
    read still refuses pm finish (round 19b), with the other files there."""
    _new_code(monkeypatch)
    committed = tmp_path / "committed"
    committed.mkdir()
    monkeypatch.setattr(launcher, "COMMITTED_TRANCHES", committed)
    tp = _tranche(tmp_path, [_training()])
    assert launcher.plan(tp, out=_quiet) == 0
    store.set_status(RID, "running", job="1")
    _heartbeat_at(3)
    rp = launcher.resume_path(RID)
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps({"config": {}, "update": 2}))
    badruns = committed / "B7-badruns.yaml"
    badruns.write_text(yaml.safe_dump({"tranche": "B7-badruns", "profile": "smoke-train",
                                       "runs": [], "hold": "broken (test)"}))
    broken = committed / "B7-broken.yaml"
    broken.write_text("tranche: [B7-broken\n")
    notext = _with_hold(_tranche(committed, [_training()], name="B7-notext"), ["not", "text"])
    first = (f"tranche B7-badruns: its committed file {badruns} is held, but its runs cannot "
             "be read (tranche B7-badruns: runs must be a non-empty list), so which runs it "
             "holds is unknown")
    before = _everything()
    with pytest.raises(launcher.LaunchError) as exc:
        launcher.plan(tp, out=_quiet)
    assert str(exc.value) == first + "; nothing written"
    with pytest.raises(launcher.LaunchError) as exc:
        _launch(tp, dry_run=True)
    assert str(exc.value) == first + "; nothing written"
    assert _everything() == before
    capsys.readouterr()
    lines = []
    assert launcher.finish_run(RID, "enough (test)", out=lines.append) == 0
    assert store.finish_request(RID) is not None
    assert lines[1].startswith(f"finish     {RID}: no link is live: its next link "), lines[1]
    warn = [ln for ln in capsys.readouterr().err.splitlines()
            if ln.startswith("pm finish: warning:")]
    head = f"pm finish: warning: {RID}: the hold check could not be completed for "
    tail = ("); whether that file holds this run under another tranche name is unknown. The "
            "request is recorded anyway: a hold changes only what pm finish advises next")
    assert len(warn) == 3, warn
    assert warn[0] == f"{head}{badruns} ({first}{tail}"
    assert warn[1].startswith(f"{head}{broken} (tranche B7-broken: its committed file {broken} "
                              "cannot be read ("), warn[1]
    assert warn[1].endswith(f"so whether it holds the tranche is unknown{tail}"), warn[1]
    assert warn[2] == (f"{head}{notext} ({notext}: hold must be text saying why the tranche "
                       f"must not run, not ['not', 'text']{tail}")
    # The run's own planned copy cannot be read: refused, nothing recorded.
    (paths.run_dir(RID) / store.FINISH_REQUEST).unlink()
    planned = launcher.tranches_dir() / "B7-test.yaml"
    keep = planned.read_text()
    planned.write_text("tranche: [B7-test\n")
    with pytest.raises(launcher.LaunchError) as exc:
        launcher.finish_run(RID, "enough (test)", out=_quiet)
    assert str(exc.value).startswith(f"{RID}: tranche B7-test: its planned copy {planned} "
                                     "cannot be read ("), str(exc.value)
    assert str(exc.value).endswith("records no request until it can read them; nothing "
                                   "recorded")
    assert store.finish_request(RID) is None
    planned.write_text(keep)
    # pm plan --rerun of the run, killed, is refused until the files go.
    rp.unlink()
    store.set_status(RID, "killed", reason="signal 15 (test)", cause="signal")
    with pytest.raises(launcher.LaunchError) as exc:
        launcher.rerun(RID, "node lost (test)", out=_quiet)
    assert str(exc.value) == first + "; nothing written"
    assert store.read_manifest(RID)["status"] == "killed"
    for p in (badruns, broken, notext):
        p.unlink()
    launcher.rerun(RID, "node lost (test)", out=_quiet)
    assert store.read_manifest(RID)["status"] == "planned"

def test_two_lifts_of_one_run_in_the_same_instant_keep_both_records(tmp_path, slurm,
                                                                    monkeypatch):
    """Round 20 item 4: a lifted stop's file name had one-second resolution,
    so a second lift of the run within that second replaced the first
    record (the chain kept both events). The name now holds the time to the
    microsecond and 16 random hex digits: with the clock stopped, two lifts
    keep two records."""
    tp = _tranche(tmp_path, [_training()])
    assert launcher.plan(tp, out=_quiet) == 0
    monkeypatch.setattr(launcher, "_now", lambda: datetime(2026, 12, 5, 9, 0, 0, 123456))
    for why in ("first lift (test)", "second lift (test)"):
        _write_stop(RID, f"a stop before the {why}", shape="training")
        assert launcher.lift_stop(RID, why) is not None
    files = sorted((launcher.stops_dir() / "lifted").glob(f"{RID}.*.json"))
    assert len(files) == 2
    assert sorted(json.loads(f.read_text())["lifted"]["why"] for f in files) == [
        "first lift (test)", "second lift (test)"]
    head = f"{RID}.20261205-090000-123456."
    for f in files:
        assert f.name.startswith(head) and re.fullmatch(r"[0-9a-f]{16}\.json",
                                                        f.name[len(head):]), f.name
    assert [e["why"] for e in launcher.chain_events(RID) if e["event"] == "stop_lifted"] == [
        "first lift (test)", "second lift (test)"]


def _racing_set_status(monkeypatch, then, times=1):
    """store.set_status as seen by set_stopped while the training's hook
    writes the manifest from a read made before set_stopped's write: each
    of the first ``times`` calls' write is followed by ``then(run,
    before)``, where ``before`` is the manifest's bytes before that write.
    Returns the list of statuses set_stopped asked for, and the real
    set_status."""
    real = store.set_status
    calls = []

    def raced(run, status, **kw):
        before = store.manifest_path(run).read_bytes()
        m = real(run, status, **kw)
        calls.append(status)
        if len(calls) <= times:
            then(run, before)
        return m

    monkeypatch.setattr(store, "set_status", raced)
    return calls, real


def test_a_stop_lost_to_a_concurrent_manifest_write_is_made_again(tmp_path, slurm, monkeypatch,
                                                                  capsys):
    """Round 20 item 5 (B4/B5 round 18's N3 interim): the training's hook
    can replace the manifest from a read made before set_stopped's write,
    which drops the move. set_stopped reads the manifest again after its
    write and makes the move once more, saying so on stderr."""
    tp = _tranche(tmp_path, [_training()])
    assert launcher.plan(tp, out=_quiet) == 0
    store.set_status(RID, "running", job="1")
    calls, _real = _racing_set_status(
        monkeypatch, lambda run, before: store.manifest_path(run).write_bytes(before))
    capsys.readouterr()
    assert launcher.set_stopped(RID, "killed", "a person's stop (test)", "signal") is None
    m = store.read_manifest(RID)
    assert m["status"] == "killed" and m["end_cause"] == "signal" and calls == ["killed"] * 2
    assert [e["status"] for e in m["history"]].count("killed") == 1
    assert capsys.readouterr().err == (
        f"pm queue: {RID}'s move to killed was lost to a concurrent write of its manifest (it "
        "reads running again); making it once more\n")



def test_a_stop_lost_after_an_earlier_kill_is_made_again(tmp_path, slurm, monkeypatch,
                                                         capsys):
    """Round 20c (the delta review's M14, which matched the move's history
    entry by status alone): the run was killed once, planned again and
    started again, so its history already holds a killed entry. The second
    stop's move is lost to a concurrent write. The re-read matches the
    entry by status, time and reason, so the earlier killed entry does not
    count as the move, and the move is made again."""
    tp = _tranche(tmp_path, [_training()])
    assert launcher.plan(tp, out=_quiet) == 0
    store.set_status(RID, "running", job="1")
    store.set_status(RID, "killed", reason="signal 15 (test)", cause="signal")
    store.set_status(RID, "planned", reason="node lost (test)")
    store.set_status(RID, "running", job="2")
    calls, _real = _racing_set_status(
        monkeypatch, lambda run, before: store.manifest_path(run).write_bytes(before))
    capsys.readouterr()
    assert launcher.set_stopped(RID, "killed", "a person's stop (test)", "signal") is None
    m = store.read_manifest(RID)
    assert m["status"] == "killed" and calls == ["killed"] * 2
    assert [e["reason"] for e in m["history"] if e["status"] == "killed"] == [
        "signal 15 (test)", "a person's stop (test)"]
    assert capsys.readouterr().err == (
        f"pm queue: {RID}'s move to killed was lost to a concurrent write of its manifest (it "
        "reads running again); making it once more\n")

def test_a_stop_lost_twice_is_returned_as_a_message(tmp_path, slurm, monkeypatch, capsys):
    """Round 20 item 5: a move lost to a concurrent write on both attempts
    is not dropped: set_stopped prints it and returns it, as it does a move
    the store refuses (B7 round 14), so its caller keeps it with the run's
    queue file."""
    tp = _tranche(tmp_path, [_training()])
    assert launcher.plan(tp, out=_quiet) == 0
    store.set_status(RID, "running", job="1")
    calls, _real = _racing_set_status(
        monkeypatch, lambda run, before: store.manifest_path(run).write_bytes(before), times=2)
    capsys.readouterr()
    msg = launcher.set_stopped(RID, "killed", "a person's stop (test)", "signal")
    assert msg == (f"could not mark {RID} killed (cause signal; a person's stop (test)): the "
                   "move was lost to a concurrent write of its manifest twice")
    assert store.read_manifest(RID)["status"] == "running" and calls == ["killed"] * 2
    assert capsys.readouterr().err == (
        f"pm queue: {RID}'s move to killed was lost to a concurrent write of its manifest (it "
        f"reads running again); making it once more\npm queue: {msg}\n")


def test_a_stop_whose_run_ended_by_its_own_write_is_not_made_again(tmp_path, slurm,
                                                                   monkeypatch, capsys):
    """Round 20 item 5: when the write that dropped the move is the run's own
    end (its hook's fail, from a read made before the stop's write), the
    run has left running, so set_stopped makes no second move and prints
    nothing."""
    tp = _tranche(tmp_path, [_training()])
    assert launcher.plan(tp, out=_quiet) == 0
    store.set_status(RID, "running", job="1")
    holder = {}

    def own_end(run, before):
        store.manifest_path(run).write_bytes(before)
        holder["real"](run, "failed", reason="raised at u3 (test)", cause="raised")

    calls, holder["real"] = _racing_set_status(monkeypatch, own_end)
    capsys.readouterr()
    assert launcher.set_stopped(RID, "killed", "a person's stop (test)", "signal") is None
    m = store.read_manifest(RID)
    assert m["status"] == "failed" and calls == ["killed"]
    assert "killed" not in [e["status"] for e in m["history"]]
    assert capsys.readouterr().err == ""


def test_own_cancel_of_a_job_that_is_not_the_chains_last_link_is_ignored(tmp_path, slurm,
                                                                          monkeypatch):
    """Round 20 item 6 (the round 19 review's probe): with sacct unable to
    answer, submit_link recorded own_cancel for whatever job its caller
    passed, the chain's last link or not (own_cancel 5001 with last link
    5002). A job that is not the chain's last submitted link now goes in
    ``own_cancel_ignored``, with that last link, and never in
    ``own_cancel``; the chain's last link still goes in ``own_cancel``, with
    state None."""
    tp = _tranche(tmp_path, [_training()])
    assert launcher.plan(tp, out=_quiet) == 0
    _launch(tp)
    batch = launcher.read_batch(_only_batch())
    (job1,) = [j for j, (n, _s) in slurm.jobs.items() if n == launcher.link_name(RID)]
    del slurm.jobs[job1]
    job2 = launcher.submit_link(RID, batch, 1, reason="test", out=_quiet, resume=True)
    del slurm.jobs[job2]
    monkeypatch.setattr(launcher, "sacct_state", lambda job: None)
    job3 = launcher.submit_link(RID, batch, 1, reason="test", out=_quiet, own_cancel=job1)
    ev = launcher.chain_events(RID)[-1]
    assert ev["event"] == "submitted" and str(ev["job"]) == job3
    assert "own_cancel" not in ev
    assert ev["own_cancel_ignored"] == {"job": job1, "last_link": job2}
    del slurm.jobs[job3]
    job4 = launcher.submit_link(RID, batch, 1, reason="test", out=_quiet, own_cancel=job3)
    ev = launcher.chain_events(RID)[-1]
    assert str(ev["job"]) == job4 and ev["own_cancel"] == {"job": job3, "state": None}
    assert "own_cancel_ignored" not in ev


def test_a_lift_whose_rename_reports_enoent_after_it_went_through_still_lifts(tmp_path, slurm,
                                                                              monkeypatch):
    """Round 20 item 7: the store is on NFS v4.2 (hard mount), where a
    retried rename can report ENOENT after its first attempt moved the
    file, if the server lost the session's reply cache (a server restart).
    lift_stop reads the files after a FileNotFoundError. The stop at our
    own unique name means the move went through: the lift goes on, with its
    metadata and its stop_lifted event. A stop another reader moved away is
    still read as already lifted, writing nothing. A rename that reports
    ENOENT and moved nothing, with the stop still in place, raises."""
    tp = _tranche(tmp_path, [_training()])
    assert launcher.plan(tp, out=_quiet) == 0
    _write_stop(RID, "wait (test)", shape="training")
    real = os.rename
    lifted_dir = launcher.stops_dir() / "lifted"

    def went_through(src, dst):
        real(src, dst)
        if Path(src) == launcher.stop_path(RID):
            raise FileNotFoundError(2, "No such file or directory (test: the retry)")

    monkeypatch.setattr(os, "rename", went_through)
    rec = launcher.lift_stop(RID, "the review is done (test)")
    monkeypatch.setattr(os, "rename", real)
    assert rec is not None and launcher.person_stop(RID) is None
    (dest,) = lifted_dir.glob(f"{RID}.*.json")
    assert json.loads(dest.read_text())["lifted"]["why"] == "the review is done (test)"

    def lifts():
        return [e["why"] for e in launcher.chain_events(RID) if e["event"] == "stop_lifted"]

    assert lifts() == ["the review is done (test)"]
    _write_stop(RID, "wait again (test)", shape="training")
    other = lifted_dir / "moved-by-another-reader.json"

    def beaten(src, dst):
        if Path(src) == launcher.stop_path(RID):
            real(src, other)
            raise FileNotFoundError(2, "No such file or directory (test)")
        real(src, dst)

    monkeypatch.setattr(os, "rename", beaten)
    assert launcher.lift_stop(RID, "too late (test)") is None
    monkeypatch.setattr(os, "rename", real)
    assert sorted(p.name for p in lifted_dir.iterdir()) == sorted([dest.name, other.name])
    assert lifts() == ["the review is done (test)"]
    stop = _write_stop(RID, "wait once more (test)", shape="training")

    def lost(src, dst):
        if Path(src) == launcher.stop_path(RID):
            raise FileNotFoundError(2, "No such file or directory (test: nothing moved)")
        real(src, dst)

    monkeypatch.setattr(os, "rename", lost)
    with pytest.raises(FileNotFoundError, match="nothing moved"):
        launcher.lift_stop(RID, "a lost rename (test)")
    monkeypatch.setattr(os, "rename", real)
    assert launcher.person_stop(RID) == stop and lifts() == ["the review is done (test)"]


def test_a_renamed_copy_of_a_held_tranche_is_refused_by_run_id(tmp_path, ckpt, slurm,
                                                                monkeypatch):
    """Round 20 item 8 (the review's probe): the hold was keyed by the
    tranche's name, so a copy of a held tranche under another ``tranche:``
    name planned and dry-run launched the same run ids. A run that any held
    committed tranche lists is now refused, whatever the tranche's name: pm
    plan of the copy, pm launch of a copy planned before the hold (a dry
    run, a real launch and --resume), and pm plan --rerun of its run, all
    writing nothing; pm finish names the held tranche that lists the run.
    The name rule still holds the tranche itself. A copy that lists several
    held runs names the first and how many more. A held committed file
    whose runs cannot be read refuses every pm plan and pm launch."""
    committed = tmp_path / "committed"
    committed.mkdir()
    monkeypatch.setattr(launcher, "COMMITTED_TRANCHES", committed)
    tp = _tranche(tmp_path, [_training()])
    cp = committed / "B7-test.yaml"
    cp.write_text(tp.read_text())
    copy = _tranche(tmp_path, [_training()], name="B7-test-copy")
    assert launcher.plan(copy, out=_quiet) == 0                  # before the hold
    _with_hold(cp, HOLD)
    want = (f"tranche B7-test-copy is held: its run {RID} is in tranche B7-test, whose "
            f'committed file {cp} says "{HOLD_LINE}"' + HELD_TAIL)
    before, n = _everything(), len(slurm.calls)
    with pytest.raises(launcher.LaunchError) as exc:
        launcher.plan(copy, out=_quiet)
    assert str(exc.value) == want
    for kw in ({}, {"dry_run": True}, {"resume": [RID]}):
        with pytest.raises(launcher.LaunchError) as exc:
            _launch("B7-test-copy", **kw)
        assert str(exc.value) == want, kw
    assert _everything() == before and len(slurm.calls) == n
    with pytest.raises(launcher.LaunchError) as exc:
        launcher.plan(tp, out=_quiet)
    assert str(exc.value) == _held(cp)
    # pm finish names the held tranche that lists the run, and no pm launch
    # before "once the hold is lifted".
    _new_code(monkeypatch)
    store.set_status(RID, "running", job="1")
    _heartbeat_at(3)
    rp = launcher.resume_path(RID)
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps({"config": {}, "update": 2}))
    lines = []
    assert launcher.finish_run(RID, "enough (test)", out=lines.append) == 0
    assert lines[1].startswith(
        f"finish     {RID}: no link is live, and its run is in tranche B7-test, which is held "
        f'({cp} says "{HOLD_LINE}"), so pm launch submits nothing; once the hold is lifted, '
        "`pm launch B7-test-copy` submits its next link (with `--resume"), lines[1]
    (paths.run_dir(RID) / store.FINISH_REQUEST).unlink()
    rp.unlink()
    store.set_status(RID, "killed", reason="signal 15 (test)", cause="signal")
    with pytest.raises(launcher.LaunchError) as exc:
        launcher.rerun(RID, "node lost (test)", out=_quiet)
    assert str(exc.value) == want
    assert store.read_manifest(RID)["status"] == "killed"
    # Several held runs.
    pc = _tranche(committed, [_protocol(ckpt)], name="B7-q", profile="smoke-worker")
    _with_hold(pc, HOLD)
    qcopy = _tranche(tmp_path, [_protocol(ckpt)], name="B7-q-copy", profile="smoke-worker")
    ids = sorted(s.run_id for s in launcher.expand(yaml.safe_load(qcopy.read_text())))
    assert len(ids) == 2
    with pytest.raises(launcher.LaunchError) as exc:
        launcher.plan(qcopy, out=_quiet)
    assert str(exc.value) == (f"tranche B7-q-copy is held: its run {ids[0]} (and 1 more of its "
                              f"runs) is in tranche B7-q, whose committed file {pc} says "
                              f'"{HOLD_LINE}"' + HELD_TAIL)
    # A held committed file whose runs cannot be read.
    bad = committed / "B7-bad.yaml"
    bad.write_text(yaml.safe_dump({"tranche": "B7-bad", "profile": "smoke-train", "runs": [],
                                   "hold": "broken (test)"}))
    with pytest.raises(launcher.LaunchError) as exc:
        _launch("B7-test-copy", dry_run=True)
    assert str(exc.value) == (f"tranche B7-bad: its committed file {bad} is held, but its runs "
                              "cannot be read (tranche B7-bad: runs must be a non-empty list), "
                              "so which runs it holds is unknown; nothing written")
    bad.unlink()
    _with_hold(cp, "")
    _with_hold(pc, "")
    launcher.rerun(RID, "node lost (test)", out=_quiet)
    assert store.read_manifest(RID)["status"] == "planned"
    assert _launch("B7-test-copy", dry_run=True)[0] == 0
    assert launcher.plan(qcopy, out=_quiet) == 0


# ---------------------------------------------------------------------------
# B7 round 21: snapshot reuse, the file quota
# ---------------------------------------------------------------------------

REAL_TREE_CODE = launcher.tree_code
REAL_REUSABLE = launcher.reusable_snapshot
QUOTA = "Disk quota exceeded"


def _git(repo, *args) -> str:
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t",
                           *args], capture_output=True, text=True, check=True).stdout.strip()


def _commit_repo(tmp_path) -> tuple[Path, str]:
    """A commit with a module, an executable script and a symlink."""
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "mod.py").write_text("X = 1\n")
    (repo / "run.sh").write_text("#!/bin/sh\necho hi\n")
    os.chmod(repo / "run.sh", 0o755)
    (repo / "README.md").write_text("readme\n")
    os.symlink("run.sh", repo / "link")
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "c")
    return repo, _git(repo, "rev-parse", "HEAD")


def _archive(repo, sha, dest: Path, dirty: bool = False) -> Path:
    """What scripts/snapshot_code.sh makes: git archive, then GIT_COMMIT."""
    dest.mkdir(parents=True)
    arch = subprocess.run(["git", "-C", str(repo), "archive", sha], capture_output=True,
                          check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(dest)], input=arch, check=True)
    (dest / "GIT_COMMIT").write_text(json.dumps({"sha": sha, "branch": "b", "dirty": dirty}))
    return dest


def _reuse_setup(monkeypatch, slurm, repo, sha) -> list[str]:
    """pm launch at commit ``sha`` of ``repo``: its snapshots are real copies
    (``_archive``) in CLS_CODE_ROOT, and each launch is a second later. The
    small commit has no trainer, so the trainer's config comes from this
    tree. Returns the tags it snapshotted."""
    made = []
    config = launcher.build_training_config

    def snapshot(tag, root=None):
        made.append(tag)
        return REAL_TREE_CODE(_archive(repo, sha, launcher.code_root() / tag))

    def tree_code(root=launcher.REPO_ROOT):
        # The tree pm launch runs from is the commit; a snapshot is read as
        # it is. A suite run from a snapshot has a GIT_COMMIT at REPO_ROOT
        # too, so REPO_ROOT is told apart by path, not by that file.
        if Path(root).resolve() != Path(launcher.REPO_ROOT).resolve():
            return REAL_TREE_CODE(root)
        return {"sha": sha, "branch": "b", "snapshot": None, "dirty": False}

    clock = iter(range(10_000))
    monkeypatch.setattr(launcher, "snapshot", snapshot)
    monkeypatch.setattr(launcher, "tree_code", tree_code)
    monkeypatch.setattr(launcher, "reusable_snapshot", lambda s, root=None: REAL_REUSABLE(s, repo))
    monkeypatch.setattr(launcher, "build_training_config",
                        lambda entry, argv, code_dir=None: config(entry, argv))
    monkeypatch.setattr(launcher, "_now",
                        lambda: datetime(2026, 12, 2, 10, 0) + timedelta(seconds=next(clock)))
    return made


def _batches() -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(launcher.batches_dir().glob("*.json"))]


def test_a_launch_at_a_commit_an_earlier_launch_snapshotted_reuses_its_snapshot(
        tmp_path, slurm, monkeypatch):
    """B7 round 21 item 1: on 2026-12-10 a top-up loop of `pm launch` made 14
    snapshots of commit 492461c (about 1,230 files each) and the pool hit its
    file quota. A second launch at one commit makes no snapshot: it names the
    first launch's, and marks it reused (its mtime is now)."""
    repo, sha = _commit_repo(tmp_path)
    made = _reuse_setup(monkeypatch, slurm, repo, sha)
    tp = _tranche(tmp_path, [_training()])
    assert launcher.plan(tp, out=_quiet) == 0
    rc, lines = _launch(tp)
    assert rc == 0 and len(made) == 1 and len(slurm.sbatches()) == 1, lines
    snap = launcher.code_root() / made[0]
    assert re.fullmatch(rf"pm-B7-test-{sha[:7]}-20261202-1000\d\d", made[0]), made
    (first,) = _batches()
    assert first["code"] == {"sha": sha, "branch": "b", "snapshot": str(snap), "dirty": False}
    assert "snapshot_reused" not in first
    assert launcher._SUBMITTED is None
    os.utime(snap, (1e9, 1e9))

    rc, lines = _launch(tp)
    assert rc == 0 and len(made) == 1
    second = _batches()[1]
    assert second["batch"] != first["batch"]
    assert second["code"] == first["code"] and second["snapshot_reused"] is True
    assert (f"pm launch B7-test: batch {second['batch']}, code {sha} at {snap} (reused: an "
            "earlier launch made it of this commit)") in lines
    assert os.stat(snap).st_mtime > time.time() - 600 and not any("not reusing" in ln for ln in lines)
    assert sorted(os.listdir(launcher.code_root())) == [made[0]]
    assert launcher._SUBMITTED is None

    # A dry run names the snapshot it would reuse, and changes nothing.
    os.utime(snap, (1e9, 1e9))
    rc, lines = _launch(tp, dry_run=True)
    assert rc == 0 and len(made) == 1 and len(_batches()) == 2
    assert os.stat(snap).st_mtime == 1e9
    assert any(f"code {sha} at {snap} (reused" in ln for ln in lines)


def test_a_snapshot_with_a_file_beyond_the_commit_is_not_reused(tmp_path, slurm, monkeypatch):
    """B7 round 21 item 1: only a snapshot whose files are git archive's is
    reused; otherwise the launch makes a fresh one and says why."""
    repo, sha = _commit_repo(tmp_path)
    made = _reuse_setup(monkeypatch, slurm, repo, sha)
    tp = _tranche(tmp_path, [_training()])
    assert launcher.plan(tp, out=_quiet) == 0
    assert _launch(tp)[0] == 0
    (launcher.code_root() / made[0] / "extra.txt").write_text("not in the commit\n")
    rc, lines = _launch(tp)
    assert rc == 0 and len(made) == 2
    assert f"note: not reusing snapshot {made[0]}: it holds extra.txt, which the commit does not" \
        in lines
    first, second = _batches()
    assert second["code"]["snapshot"] == str(launcher.code_root() / made[1])
    assert "snapshot_reused" not in second
    # The fresh one is reused next, ahead of the older one that fails.
    rc, lines = _launch(tp)
    assert len(made) == 2 and _batches()[2]["code"]["snapshot"] == str(
        launcher.code_root() / made[1])
    assert not any("not reusing" in ln for ln in lines)


def _pyc(snap, rel):
    p = snap / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"bytecode")


def _retarget(snap):
    (snap / "link").unlink()
    os.symlink("README.md", snap / "link")


def _to_symlink(snap):
    (snap / "README.md").unlink()
    os.symlink("run.sh", snap / "README.md")


def _git_commit(**kw):
    def f(snap):
        rec = json.loads((snap / "GIT_COMMIT").read_text())
        (snap / "GIT_COMMIT").write_text(json.dumps({**rec, **kw}))
    return f


@pytest.mark.parametrize("change,want", [
    (None, None),
    (lambda s: _pyc(s, "pkg/__pycache__/mod.cpython-311.pyc"), None),
    (lambda s: _pyc(s, "pkg/__pycache__/mod.cpython-311.opt-1.pyc"), None),
    (lambda s: _pyc(s, "pkg/__pycache__/mod.cpython-311-pytest-8.3.4.pyc"), None),
    (lambda s: (s / "GIT_COMMIT").unlink(),
     "its GIT_COMMIT cannot be read (FileNotFoundError), so it may be part-made"),
    (lambda s: (s / "GIT_COMMIT").write_text("{"),
     "its GIT_COMMIT cannot be read (JSONDecodeError), so it may be part-made"),
    (_git_commit(dirty=True), "its GIT_COMMIT records {'sha': '<sha>', 'branch': 'b', "
                              "'dirty': True}, not <sha> with dirty false"),
    (_git_commit(dirty=None), "its GIT_COMMIT records {'sha': '<sha>', 'branch': 'b', "
                              "'dirty': None}, not <sha> with dirty false"),
    (_git_commit(sha="f" * 40), f"its GIT_COMMIT records {{'sha': '{'f' * 40}', 'branch': 'b', "
                                "'dirty': False}, not <sha> with dirty false"),
    (lambda s: (s / "README.md").unlink(), "it lacks README.md"),
    (lambda s: [(s / f).unlink() for f in ("README.md", "run.sh")],
     "it lacks README.md and 1 more of the commit's files"),
    (lambda s: (s / "pkg" / "mod.py").write_text("X = 2\n"), "pkg/mod.py differs from the commit"),
    (lambda s: os.chmod(s / "run.sh", 0o644), "run.sh's executable bit differs from the commit"),
    (lambda s: os.chmod(s / "README.md", 0o755),
     "README.md's executable bit differs from the commit"),
    (_retarget, "link is not the commit's symlink"),
    (_to_symlink, "README.md is not a plain file"),
    (lambda s: (s / "extra.txt").write_text("x"), "it holds extra.txt, which the commit does not"),
    (lambda s: (s / "logs").mkdir(), "it holds the directory logs, which the commit does not"),
    (lambda s: (s / "pkg" / "__pycache__" / "sub").mkdir(parents=True),
     "it holds the directory pkg/__pycache__/sub, which the commit does not"),
    (lambda s: (s / "pkg" / "__pycache__" / "__pycache__").mkdir(parents=True),
     "it holds the directory pkg/__pycache__/__pycache__, which the commit does not"),
    (lambda s: _pyc(s, "pkg/__pycache__/gone.cpython-311.pyc"),
     "it holds pkg/__pycache__/gone.cpython-311.pyc, which the commit does not"),
    (lambda s: _pyc(s, "__pycache__/conftest.cpython-311.pyc"),
     "it holds __pycache__/conftest.cpython-311.pyc, which the commit does not"),
    (lambda s: _pyc(s, "pkg/__pycache__/notes.txt"),
     "it holds pkg/__pycache__/notes.txt, which the commit does not"),
    (lambda s: _pyc(s, "pkg/mod.cpython-311.pyc"),
     "it holds pkg/mod.cpython-311.pyc, which the commit does not"),
], ids=["ok", "pyc", "pyc-opt", "pyc-pytest", "no-git-commit", "bad-git-commit", "dirty",
        "dirty-none", "other-sha", "missing", "missing-2", "changed", "exec-lost", "exec-gained",
        "symlink-target", "file-as-symlink", "extra-file", "extra-dir", "pycache-subdir",
        "pycache-in-pycache", "orphan-pyc", "top-pyc", "pycache-junk", "pyc-outside-pycache"])
def test_a_snapshot_is_reusable_only_when_it_is_git_archives_copy(tmp_path, change, want):
    """B7 round 21 item 1: GIT_COMMIT records the commit with dirty false,
    and the files are exactly git archive's (content, executable bit,
    symlink target), but GIT_COMMIT and the bytecode caches Python writes
    beside a module of the commit."""
    repo, sha = _commit_repo(tmp_path)
    snap = _archive(repo, sha, tmp_path / "code" / "snap")
    if change is not None:
        change(snap)
    got = launcher.snapshot_problem(snap, sha, repo)
    assert got == (None if want is None else want.replace("<sha>", sha))


def test_the_newest_good_snapshot_of_the_commit_is_reused(tmp_path):
    """B7 round 21 item 1: only snapshots pm launch made (its name pattern)
    of this commit count; the newest good one wins; a symlink (one moved
    away and linked back) is never reused; each newer one passed over is
    named."""
    repo, sha = _commit_repo(tmp_path)
    croot = launcher.code_root()
    good = _archive(repo, sha, croot / f"pm-T-x-{sha[:7]}-20261201-000000")
    older = _archive(repo, sha, croot / f"pm-T-x-{sha[:7]}-20261130-000000")
    bad = _archive(repo, sha, croot / f"pm-T-y-{sha[:7]}-20261202-000000")
    (bad / "extra.txt").write_text("x")
    elsewhere = _archive(repo, sha, tmp_path / "moved" / "pm-T-z")
    os.symlink(elsewhere, croot / f"pm-T-z-{sha[:7]}-20261203-000000")
    (croot / f"pm-T-f-{sha[:7]}-20261205-000000").write_text("a file")
    for name in (f"pm-B7-hand-{sha[:7]}", f"other-{sha[:7]}-20261209-000000",
                 f"pm-T-x-{'f' * 7}-20261209-000000"):
        _archive(repo, sha, croot / name)
    got, passed = launcher.reusable_snapshot(sha, repo)
    assert got == good and older.is_dir()
    assert passed == [f"pm-T-f-{sha[:7]}-20261205-000000: it is not a directory",
                      f"pm-T-z-{sha[:7]}-20261203-000000: it is a symlink",
                      f"pm-T-y-{sha[:7]}-20261202-000000: it holds extra.txt, which the commit "
                      "does not"]
    shutil.rmtree(good)
    assert launcher.reusable_snapshot(sha, repo)[0] == older
    assert launcher.reusable_snapshot("e" * 40, repo) == (None, [])


def test_no_code_root_means_no_reuse(tmp_path, monkeypatch):
    monkeypatch.setenv("CLS_CODE_ROOT", str(tmp_path / "absent"))
    assert launcher.reusable_snapshot("e" * 40) == (None, [])
    monkeypatch.delenv("CLS_CODE_ROOT")
    assert launcher.code_root() == launcher.SNAPSHOT_ROOT


def test_the_snapshot_root_is_the_one_snapshot_code_sh_writes_into():
    """SNAPSHOT_ROOT is where reuse looks when CLS_CODE_ROOT is unset; it
    must be the script's default, or pm launch would never find a snapshot
    to reuse."""
    text = (launcher.REPO_ROOT / "scripts" / "snapshot_code.sh").read_text()
    (default,) = re.findall(r"^dest=\$\{CLS_CODE_ROOT:-(.+)\}/\$tag$", text, re.M)
    assert Path(default) == launcher.SNAPSHOT_ROOT
    assert launcher.QUOTA_EXPORT == launcher.SNAPSHOT_ROOT.parent.parent


def _edquot(path) -> OSError:
    return OSError(errno.EDQUOT, QUOTA, str(path) if path is not None else None)


def _write_fails(monkeypatch, when):
    """launcher._write_json raises EDQUOT, as the pool did on 2026-12-10, for
    a path ``when`` picks; with the temporary file's name, as mkstemp's
    error has it."""
    real = launcher._write_json

    def write(path, obj):
        if when(Path(path)):
            raise _edquot(Path(path).parent / f".{Path(path).name}.abc123.tmp")
        return real(path, obj)

    monkeypatch.setattr(launcher, "_write_json", write)


def _one_line(capsys) -> str:
    err = capsys.readouterr().err
    assert err.count("\n") == 1 and err.endswith("\n") and "Traceback" not in err, err
    return err[:-1]


def test_a_launch_lock_refused_by_the_quota_is_one_line(tmp_path, slurm, monkeypatch, capsys):
    """B7 round 21 item 2: the lock write at the file quota is one line
    naming the quota and the store, not a traceback; nothing is written or
    submitted."""
    tp = _tranche(tmp_path, [_training()])
    assert launcher.plan(tp, out=_quiet) == 0
    lock = paths.queue_dir() / launcher.LAUNCH_LOCK
    _write_fails(monkeypatch, lambda p: p.name.startswith(f".{lock.name}."))
    capsys.readouterr()
    assert cli.main(["launch", str(tp), "--smoke"]) == 1
    tmp = lock.with_name(f".{lock.name}.{socket.gethostname()}.{os.getpid()}.tmp")
    assert _one_line(capsys) == (
        f"pm launch: the launch lock: disk quota exceeded (EDQUOT, errno 122) writing "
        f"{tmp.parent / f'.{tmp.name}.abc123.tmp'}; the store is {paths.root()}. Nothing was "
        "submitted. Free files, then run pm launch again")
    assert slurm.calls == [] and slurm.snapshots == [] and not lock.exists()
    assert not launcher.batches_dir().exists()


def test_a_batch_record_refused_by_the_quota_is_one_line(tmp_path, slurm, monkeypatch, capsys):
    """B7 round 21 item 2: the batch record at the quota is one line naming
    the record (not its temporary file), the quota and the store; nothing is
    submitted and the lock is dropped. On the pool the line gives its file
    limit (QUOTA_FILES)."""
    tp = _tranche(tmp_path, [_training()])
    assert launcher.plan(tp, out=_quiet) == 0
    _write_fails(monkeypatch, lambda p: p.parent == launcher.batches_dir())
    capsys.readouterr()
    assert cli.main(["launch", str(tp), "--smoke"]) == 1
    line = _one_line(capsys)
    (bid,) = re.findall(r"writing .*/batches/(B7-test-\d{8}-\d{6})\.json;", line)
    assert line == (
        f"pm launch: B7-test: disk quota exceeded (EDQUOT, errno 122) writing "
        f"{launcher.batches_dir() / f'{bid}.json'}; the store is {paths.root()}. Nothing was "
        "submitted. Free files, then run pm launch again")
    assert slurm.sbatches() == [] and len(slurm.snapshots) == 1
    assert not (paths.queue_dir() / launcher.LAUNCH_LOCK).exists()
    assert launcher._SUBMITTED is None

    monkeypatch.setattr(launcher, "QUOTA_EXPORT", tmp_path)
    monkeypatch.setattr(launcher, "files_used", lambda p: 0)    # no warning line
    assert cli.main(["launch", str(tp), "--smoke"]) == 1
    assert f" the store is {paths.root()}. On the pool ({tmp_path}) the limit is about " \
           f"1,100,000 files (QUOTA_FILES); `df -i {tmp_path}` shows the count in use. " \
           "Nothing was submitted. " in _one_line(capsys)


def test_a_write_refused_by_the_quota_after_a_submit_names_the_job(tmp_path, slurm, monkeypatch,
                                                                   capsys):
    """B7 round 21 item 2: when the quota refuses a write after sbatch took
    a job (here the batch record that lists it), the line names that job."""
    tp = _tranche(tmp_path, [_training()])
    assert launcher.plan(tp, out=_quiet) == 0
    seen = []

    def second_batch_write(p):
        if p.parent != launcher.batches_dir():
            return False
        seen.append(p)
        return len(seen) == 2

    _write_fails(monkeypatch, second_batch_write)
    capsys.readouterr()
    assert cli.main(["launch", str(tp), "--smoke"]) == 1
    (args, _script), = slurm.sbatches()
    line = _one_line(capsys)
    assert line.endswith(f"; the store is {paths.root()}. Submitted before it: job 5001; its "
                         "batch record and chain may not list it (squeue --me shows them). "
                         "Free files, then run pm launch again")
    assert f"writing {seen[1]};" in line
    assert launcher._SUBMITTED is None
    assert not (paths.queue_dir() / launcher.LAUNCH_LOCK).exists()


def test_only_edquot_becomes_the_quota_line(tmp_path, slurm, monkeypatch):
    """B7 round 21 item 2: any other write error is raised as before."""
    assert launcher.quota_error(ValueError("x"), "w") is None
    assert launcher.quota_error(PermissionError(errno.EACCES, "no", "/f"), "w") is None
    e = launcher.quota_error(_edquot(None), "w", ["7", "8"])
    assert isinstance(e, launcher.LaunchError) and str(e) == (
        f"w: disk quota exceeded (EDQUOT, errno 122) writing a file; the store is "
        f"{paths.root()}. Submitted before it: jobs 7, 8; its batch record and chain may not "
        "list them (squeue --me shows them). Free files, then run pm launch again")
    tp = _tranche(tmp_path, [_training()])
    assert launcher.plan(tp, out=_quiet) == 0
    real = launcher._write_json

    def write(path, obj):
        if Path(path).parent == launcher.batches_dir():
            raise PermissionError(errno.EACCES, "Permission denied", str(path))
        return real(path, obj)

    monkeypatch.setattr(launcher, "_write_json", write)
    with pytest.raises(PermissionError):
        _launch(tp)
    assert launcher._SUBMITTED is None
    assert not (paths.queue_dir() / launcher.LAUNCH_LOCK).exists()


def _snapshot_script(tmp_path, body: str) -> Path:
    root = tmp_path / "fakerepo"
    (root / "scripts").mkdir(parents=True)
    script = root / "scripts" / "snapshot_code.sh"
    script.write_text("#!/bin/bash\ndest=$CLS_CODE_ROOT/$1\n" + body)
    os.chmod(script, 0o755)
    return root


def test_a_snapshot_refused_by_the_quota_is_one_line_and_leaves_no_files(tmp_path):
    """B7 round 21 item 2: snapshot_code.sh at the quota (mkdir or tar
    prints "Disk quota exceeded") is one line, and the copy it made part-way
    is removed; a copy that was there before is never touched."""
    root = _snapshot_script(tmp_path, (
        '[ -e "$dest" ] && { echo "refusing: $dest exists" >&2; exit 1; }\n'
        'mkdir -p "$dest/pkg"; echo x > "$dest/pkg/a.py"\n'
        'echo "tar: pkg/b.py: Cannot open: Disk quota exceeded" >&2; exit 2\n'))
    dest = launcher.code_root() / "pm-T-abcdef0-20261210-081400"
    with pytest.raises(launcher.LaunchError) as exc:
        launcher.snapshot(dest.name, root)
    assert str(exc.value) == (
        f"snapshot_code.sh {dest.name}: disk quota exceeded (EDQUOT, errno 122) writing {dest}; "
        f"the store is {paths.root()}. Nothing was submitted; its part-made copy {dest} was "
        "removed. Free files, then run pm launch again")
    assert not dest.exists() and "\n" not in str(exc.value)

    dest.mkdir(parents=True)
    (dest / "keep").write_text("someone else's")
    with pytest.raises(launcher.LaunchError) as exc:
        launcher.snapshot(dest.name, root)
    assert str(exc.value) == f"snapshot_code.sh {dest.name} refused: refusing: {dest} exists"
    assert (dest / "keep").read_text() == "someone else's"


def test_a_snapshot_that_fails_otherwise_after_its_copy_began_is_removed(tmp_path):
    root = _snapshot_script(tmp_path, (
        'mkdir -p "$dest"; echo x > "$dest/a.py"\n'
        'echo "tar: unexpected EOF" >&2; exit 2\n'))
    dest = launcher.code_root() / "pm-T-abcdef0-20261210-081401"
    with pytest.raises(launcher.LaunchError) as exc:
        launcher.snapshot(dest.name, root)
    assert str(exc.value) == (f"snapshot_code.sh {dest.name} refused: tar: unexpected EOF; its "
                              f"part-made copy {dest} was removed")
    assert not dest.exists()


def test_pm_launch_warns_near_the_pools_file_quota(tmp_path, slurm, monkeypatch, capsys):
    """B7 round 21 item 3: NFS does not report the per-user quota, so pm
    launch compares the export's used file count (df -i) with QUOTA_FILES
    and warns below QUOTA_WARN_FREE free; only when the store or the code
    root is on the export."""
    assert (launcher.QUOTA_FILES, launcher.QUOTA_WARN_FREE) == (1_100_000, 50_000)
    used = {"n": launcher.QUOTA_FILES - launcher.QUOTA_WARN_FREE}
    monkeypatch.setattr(launcher, "files_used", lambda p: used["n"])
    monkeypatch.setattr(launcher, "QUOTA_EXPORT", tmp_path)
    assert launcher.quota_warning() is None
    used["n"] += 1
    want = (f"warning: {tmp_path} holds 1,050,001 files, 49,999 short of the pool's per-user "
            "quota of about 1,100,000 (QUOTA_FILES; this warning starts at 50,000 left, "
            "QUOTA_WARN_FREE). At the quota every new file is refused: a new snapshot (about "
            "1,200 files), the batch record, and every run's writes")
    assert launcher.quota_warning() == want
    used["n"] = 1_100_091
    assert "holds 1,100,091 files, 0 short of" in launcher.quota_warning()
    used["n"] = None
    assert launcher.quota_warning() is None
    used["n"] = 1_060_000

    # Only the store or the code root on the export counts.
    monkeypatch.setattr(launcher, "QUOTA_EXPORT", tmp_path / "pool")
    assert launcher.quota_warning() is None
    monkeypatch.setenv("CLS_CODE_ROOT", str(tmp_path / "pool" / "code"))
    assert launcher.quota_warning().startswith(f"warning: {tmp_path / 'pool'} holds 1,060,000")

    tp = _tranche(tmp_path, [_training()])
    assert launcher.plan(tp, out=_quiet) == 0
    capsys.readouterr()
    assert _launch(tp, dry_run=True)[0] == 0
    assert capsys.readouterr().err == f"pm launch: {launcher.quota_warning()}\n"
    assert _launch(tp)[0] == 0 and len(slurm.sbatches()) == 1
    assert capsys.readouterr().err == f"pm launch: {launcher.quota_warning()}\n"


def test_files_used_is_df_i_used_count(tmp_path):
    st = os.statvfs(tmp_path)
    if st.f_files:
        assert abs(launcher.files_used(tmp_path) - (st.f_files - st.f_ffree)) < 10_000
    assert launcher.files_used(tmp_path / "absent") is None


# ---------------------------------------------------------------------------
# B7 round 22: pm plan --rerun RUN --recode
# ---------------------------------------------------------------------------

OLD_CONTRACT = "3e300e4d" + "0" * 56          # what the retired code froze (test)
SHA_B = "fedcba9876543210fedcba9876543210fedcba98"
RECODE_WHY = "contract 3e300e4d retired by pm contract reinstall (test)"


def _old_snapshot(tmp_path, sha=SHA, frozen=OLD_CONTRACT, name="oldsnap") -> Path:
    """A snapshot of code ``sha`` whose contract.py freezes ``frozen``."""
    d = tmp_path / name
    (d / "analysis" / "paper_memory").mkdir(parents=True)
    (d / launcher.CONTRACT_PY).write_text(
        f'"""the contract module of retired code (test)"""\nCONTRACT_V1_SHA256 = "{frozen}"\n')
    (d / "GIT_COMMIT").write_text(json.dumps({"sha": sha, "branch": "old", "dirty": False}))
    return d


def _tree(monkeypatch, sha, snapshot=None, dirty=False) -> None:
    """The tree pm plan and pm launch run from is at commit ``sha``."""
    code = {"sha": sha, "branch": "test", "dirty": dirty,
            "snapshot": str(launcher.REPO_ROOT if snapshot is None else snapshot)}
    monkeypatch.setattr(launcher, "tree_code", lambda root=launcher.REPO_ROOT: dict(code))
    monkeypatch.setattr(launcher, "snapshot", lambda tag, root=launcher.REPO_ROOT: dict(code))


def _edit_manifest(rid, **kw) -> None:
    """Set manifest fields by hand (a test's setup)."""
    m = store.read_manifest(rid)
    m.update(kw)
    store.write_into_run(rid, store.MANIFEST, lambda p: store.atomic_write_json(p, m))


def _newest_batch() -> str:
    return sorted(launcher.batches_dir().glob("*.json"))[-1].stem


def _recode_clock(monkeypatch) -> None:
    clock = iter(range(10_000))
    monkeypatch.setattr(launcher, "_now",
                        lambda: datetime(2026, 12, 2, 10, 0) + timedelta(seconds=next(clock)))


def test_a_killed_training_stranded_by_a_contract_reinstall_moves_to_this_trees_code(
        tmp_path, slurm, monkeypatch):
    """B7 round 22: T4-ictx-gru512-ppo-noxi-s42's case. Its first link ran on
    code A; a person stopped it; the contract was reinstalled, so A (which
    froze the old contract) can no longer start it, and pm launch --resume
    sends its next link to A's snapshot. --recode plans it again (the stop
    lifts, the resume point stays), moves its code to this tree's with a
    logged history entry, and pm launch then submits the next link from this
    tree's batch, which continues from the resume point to the end."""
    contract.install()
    _recode_clock(monkeypatch)
    tp = _tranche(tmp_path, [_training()])
    assert launcher.plan(tp, out=_quiet) == 0
    assert _launch(tp)[0] == 0
    batch_a = _only_batch()
    assert _link(slurm, monkeypatch, batch_a) == 0             # u1-u2, LINK_DONE
    assert launcher.stop_run(RID, "the contract changes (test)", out=_quiet, poll_s=0.05) == 0
    m = store.read_manifest(RID)
    assert m["status"] == "killed" and m["code"]["sha"] == SHA
    assert m["contract"]["sha256"] == contract.CONTRACT_V1_SHA256
    assert launcher.resume_path(RID).exists()
    resume_bytes = launcher.resume_path(RID).read_bytes()
    # Code A froze the contract the reinstall retired.
    old = _old_snapshot(tmp_path)
    _edit_manifest(RID, code=dict(m["code"], snapshot=str(old)))
    a_code = store.read_manifest(RID)["code"]
    _tree(monkeypatch, SHA_B)

    lines = []
    after = launcher.recode(RID, RECODE_WHY, out=lines.append)
    assert after["status"] == "planned"
    assert after["code"] == {"sha": SHA_B, "snapshot": None, "branch": "test", "dirty": False}
    planned, moved = after["history"][-2:]
    assert planned["status"] == "planned" and "planned again after killed" in planned["reason"]
    assert moved["status"] == "planned" and moved["job"] is None
    cm = moved["code_moved"]
    assert cm["from"] == a_code and cm["to"] == after["code"]
    assert cm["old_contract"] == OLD_CONTRACT
    assert cm["old_contract_read_from"] == str(old / launcher.CONTRACT_PY)
    assert cm["installed_contract"] == contract.CONTRACT_V1_SHA256
    assert cm["config_hash"] == after["config_hash"] and cm["reason"] == RECODE_WHY
    assert cm["by"] == store._who() and cm["time"] == moved["time"]
    assert moved["reason"].startswith(f"code moved from {SHA} to {SHA_B} by {store._who()}")
    assert moved["reason"].endswith(f": {RECODE_WHY}")
    assert launcher.person_stop(RID) is None
    assert launcher.resume_path(RID).read_bytes() == resume_bytes
    assert any(ln.startswith(f"recoded    {RID}: code {SHA[:12]} -> {SHA_B[:12]}")
               for ln in lines), lines
    assert any(ln.startswith(f"rerun      {RID}: planned again") for ln in lines), lines

    n = len(slurm.sbatches())
    rc, lines = _launch(tp, resume=[RID])
    assert rc == 0 and len(slurm.sbatches()) == n + 1, lines
    batch_b = _newest_batch()
    assert launcher.read_batch(batch_b)["code"]["sha"] == SHA_B
    assert f"--batch {batch_b}" in slurm.sbatches()[-1][1]
    assert not any(ln.startswith("code ") for ln in lines), lines
    assert _link(slurm, monkeypatch, batch_b) == 0             # u3-u4, TRAINING_DONE
    m = store.read_manifest(RID)
    assert m["status"] == "complete" and m["code"]["sha"] == SHA_B
    starts = [e for e in launcher.chain_events(RID) if e["event"] == "link_start"]
    assert starts[-1]["batch"] == batch_b


def test_a_planned_training_pinned_to_retired_code_moves_and_its_first_link_starts(
        tmp_path, slurm, monkeypatch):
    """B7 round 22: T4-ictx-gru512-ppo-cmb-xi-s44's case. Its first link was
    queued on code A and cancelled before it started, so the run is planned
    with code A recorded. Without --recode pm launch sends the link to A's
    snapshot; after it, to this tree's batch, and the link starts."""
    contract.install()
    _recode_clock(monkeypatch)
    old = _old_snapshot(tmp_path)
    tp = _tranche(tmp_path, [_training()])
    assert launcher.plan(tp, out=_quiet) == 0
    _tree(monkeypatch, SHA, old)
    config = launcher.build_training_config
    with monkeypatch.context() as mp:                           # A's snapshot has no trainer
        mp.setattr(launcher, "build_training_config", lambda e, a, code_dir=None: config(e, a))
        assert _launch(tp)[0] == 0
    batch_a = _only_batch()
    (job1,) = [j for j, (_n, st) in slurm.jobs.items() if st == "PENDING"]
    del slurm.jobs[job1]                                        # cancelled before it started
    assert store.read_manifest(RID)["status"] == "planned"
    assert store.read_manifest(RID)["code"]["sha"] == SHA

    _tree(monkeypatch, SHA_B)
    with monkeypatch.context() as mp:
        mp.setattr(launcher, "build_training_config", lambda e, a, code_dir=None: config(e, a))
        rc, lines = _launch(tp, resume=[RID])
    assert any(f"it ran code {SHA[:12]}, so its next link runs from the snapshot of batch "
               f"{batch_a} ({old})" in ln for ln in lines), lines
    (job2,) = [j for j, (_n, st) in slurm.jobs.items() if st == "PENDING"]
    del slurm.jobs[job2]

    after = launcher.recode(RID, RECODE_WHY, out=_quiet)
    assert after["code"]["sha"] == SHA_B and after["history"][-1]["code_moved"]["from"]["sha"] \
        == SHA
    assert not any("planned again" in str(e.get("reason")) for e in after["history"])
    rc, lines = _launch(tp, resume=[RID])
    batch_b = _newest_batch()
    assert batch_b not in (batch_a,) and launcher.read_batch(batch_b)["code"]["sha"] == SHA_B
    assert f"--batch {batch_b}" in slurm.sbatches()[-1][1], lines
    assert _link(slurm, monkeypatch, batch_b) == 0             # u1-u2, LINK_DONE
    starts = [e for e in launcher.chain_events(RID) if e["event"] == "link_start"]
    assert len(starts) == 1 and starts[0]["batch"] == batch_b
    assert store.read_manifest(RID)["status"] == "running"


def _stranded(tmp_path, slurm, monkeypatch) -> Path:
    """A planned training whose recorded code A froze a retired contract,
    and a clean tree at SHA_B that freezes the installed one. Returns the
    tranche file."""
    contract.install()
    tp = _tranche(tmp_path, [_training()])
    assert launcher.plan(tp, out=_quiet) == 0
    store.record_code(RID, {"sha": SHA, "snapshot": str(_old_snapshot(tmp_path)),
                            "branch": "old", "dirty": False})
    _tree(monkeypatch, SHA_B)
    return tp


@pytest.mark.parametrize("case,want", [
    ("reason", "--recode needs a reason"),
    ("running", f"{RID} is running; --recode moves a planned, failed or killed training only"),
    ("complete", f"{RID} is complete; --recode moves"),
    ("held", "tranche B7-test is held"),
    ("live", f"{RID}: live job 7777; cancel it first"),
    ("squeue", f"{RID}: squeue did not answer"),
    ("no-code", f"{RID} records no code yet"),
    ("dirty", "is not a clean tree at a known commit (sha "),
    ("same", f"{RID} already records this tree's code {SHA}"),
    ("no-contract", "the store has no installed contract"),
    ("tree-contract", f"this tree freezes contract {'ab' * 32}, the store holds "),
    ("restamp", f"{RID} is stamped with contract {OLD_CONTRACT}, the store holds "),
    ("unreadable", f"{RID}: which contract its code {SHA} freezes cannot be read"),
    ("still-starts", f"{RID}: its code {SHA} freezes contract "),
    ("config", f"{RID}: this tree plans it to config hash "),
])
def test_recode_refuses_and_changes_nothing(tmp_path, slurm, monkeypatch, case, want):
    """B7 round 22: each guard of --recode refuses with nothing written."""
    tp = _stranded(tmp_path, slurm, monkeypatch)
    reason = RECODE_WHY
    m = store.read_manifest(RID)
    if case == "reason":
        reason = "  "
    elif case in ("running", "complete"):
        _edit_manifest(RID, status=case)
    elif case == "held":
        _with_hold(launcher.tranches_dir() / tp.name, HOLD)
    elif case == "live":
        slurm.jobs["7777"] = (launcher.link_name(RID), "PENDING")
    elif case == "squeue":
        slurm.fail_squeue = True
    elif case == "no-code":
        _edit_manifest(RID, code={"sha": None, "snapshot": None})
    elif case == "dirty":
        _tree(monkeypatch, SHA_B, dirty=True)
    elif case == "same":
        _tree(monkeypatch, SHA)
    elif case == "no-contract":
        monkeypatch.setattr(contract, "installed_path", lambda: tmp_path / "absent.json")
    elif case == "tree-contract":
        monkeypatch.setattr(contract, "CONTRACT_V1_SHA256", "ab" * 32)
    elif case == "restamp":
        _edit_manifest(RID, contract=dict(m["contract"], sha256=OLD_CONTRACT))
    elif case == "unreadable":
        _edit_manifest(RID, code=dict(m["code"], snapshot=str(tmp_path / "gone")))
    elif case == "still-starts":
        snap = _old_snapshot(tmp_path, frozen=contract.CONTRACT_V1_SHA256, name="current")
        _edit_manifest(RID, code=dict(m["code"], snapshot=str(snap)))
    elif case == "config":
        config = launcher.build_training_config
        monkeypatch.setattr(launcher, "build_training_config",
                            lambda e, a, code_dir=None: {**config(e, a), "recode_test": 1})
    before = _everything()
    with pytest.raises(launcher.LaunchError) as exc:
        launcher.recode(RID, reason, out=_quiet)
    assert want in str(exc.value), str(exc.value)
    assert _everything() == before
    assert slurm.sbatches() == []


def test_recode_says_why_it_reads_no_contract(tmp_path, slurm, monkeypatch):
    """The refusal names where it looked for the old code's contract."""
    _stranded(tmp_path, slurm, monkeypatch)
    m = store.read_manifest(RID)
    _edit_manifest(RID, code=dict(m["code"], snapshot=str(tmp_path / "gone")))
    with pytest.raises(launcher.LaunchError) as exc:
        launcher.recode(RID, RECODE_WHY, out=_quiet)
    assert f"{tmp_path / 'gone'} (FileNotFoundError)" in str(exc.value)
    assert f"git show {SHA}:{launcher.CONTRACT_PY}" in str(exc.value)


def test_recode_refuses_a_protocol_run_and_a_run_not_in_the_store(tmp_path, slurm, ckpt):
    with pytest.raises(launcher.LaunchError, match="is not in the store"):
        launcher.recode("smoke--T0-fake-noxi-s99", RECODE_WHY, out=_quiet)
    (rid,) = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0], name="B7-rc")
    with pytest.raises(launcher.LaunchError, match="--recode moves a training only"):
        launcher.recode(rid, RECODE_WHY, out=_quiet)


def test_the_old_codes_contract_is_read_from_its_snapshot_a_batch_or_git(tmp_path, slurm):
    """frozen_contract_of reads the recorded snapshot, then a batch record's
    snapshot of that sha, each only if its GIT_COMMIT names the sha, then
    git."""
    snap = _old_snapshot(tmp_path)
    assert launcher.frozen_contract_of({"sha": SHA, "snapshot": str(snap)}) == (
        OLD_CONTRACT, str(snap / launcher.CONTRACT_PY))
    other = _old_snapshot(tmp_path, sha="1" * 40, name="other")
    got, why = launcher.frozen_contract_of({"sha": SHA, "snapshot": str(other)})
    assert got is None and f"{other} (its GIT_COMMIT names {'1' * 40})" in why
    launcher.batches_dir().mkdir(parents=True, exist_ok=True)
    (launcher.batches_dir() / "B7-x-20261202-100000.json").write_text(
        json.dumps({"batch": "B7-x-20261202-100000", "code": {"sha": SHA,
                                                               "snapshot": str(snap)}}))
    assert launcher.frozen_contract_of({"sha": SHA, "snapshot": str(other)})[0] == OLD_CONTRACT
    assert launcher.frozen_contract_of({"sha": None}) == (None, "the run records no code")
    repo = tmp_path / "gitrepo"
    (repo / "analysis" / "paper_memory").mkdir(parents=True)
    (repo / launcher.CONTRACT_PY).write_text(f'CONTRACT_V1_SHA256 = "{"c" * 64}"\n')
    for args in (["init", "-q"], ["add", "-A"], ["commit", "-q", "-m", "c"]):
        subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t",
                        *args], check=True, capture_output=True)
    sha = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], check=True,
                         capture_output=True, text=True).stdout.strip()
    assert launcher.frozen_contract_of({"sha": sha}, root=repo) == (
        "c" * 64, f"git show {sha}:{launcher.CONTRACT_PY}")


def test_pm_plan_recode_on_the_command_line(tmp_path, slurm, monkeypatch, capsys):
    _stranded(tmp_path, slurm, monkeypatch)
    capsys.readouterr()
    assert cli.main(["plan", "--recode", "--reason", "x"]) == 1
    assert capsys.readouterr().err == "pm plan: --recode goes with --rerun RUN_ID\n"
    assert cli.main(["plan", "--rerun", RID, "--recode", "--fresh", "--reason", "x"]) == 1
    assert "does not go with --fresh" in capsys.readouterr().err
    assert store.read_manifest(RID)["code"]["sha"] == SHA
    assert cli.main(["plan", "--rerun", RID, "--recode", "--reason", RECODE_WHY]) == 0
    assert store.read_manifest(RID)["code"]["sha"] == SHA_B
    assert f"recoded    {RID}: code {SHA[:12]} -> {SHA_B[:12]}" in capsys.readouterr().out


def test_a_recode_whose_code_write_fails_is_undone(tmp_path, slurm, monkeypatch):
    """If store.record_code refuses after the old code is cleared, the
    manifest gets its old code back and no code_moved entry."""
    _stranded(tmp_path, slurm, monkeypatch)
    before = store.read_manifest(RID)

    def refuse(run_id, code):
        raise store.StoreError("record_code refused (test)")

    monkeypatch.setattr(store, "record_code", refuse)
    with pytest.raises(store.StoreError, match="refused"):
        launcher.recode(RID, RECODE_WHY, out=_quiet)
    after = store.read_manifest(RID)
    assert after["code"] == before["code"] and after["history"] == before["history"]
