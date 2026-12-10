"""B8: the watchdog (runbook §9). CPU only. Slurm is ``WatchSlurm``, the
launcher tests' FakeSlurm with squeue's ``-O`` columns, sacct, scancel and
scontrol added; PM_ROOT and CLS_RUNS are temporary directories, and
conftest's guards stop a test whose store leaves them or whose Slurm calls
reach no fake. Most tests write a link's chain events, manifest and
heartbeat directly, as run_link and the trainer would; one runs the fake
trainer for real and makes its main thread hang while its heartbeat thread
goes on.
"""
from __future__ import annotations

import ast
import contextlib
import errno
import getpass
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import types
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

import cls_paths
from analysis.paper_memory import cli, launcher, paths, store, watchdog
from analysis.paper_memory.tests.fixtures_b4b5 import repo_contract  # noqa: F401
from analysis.paper_memory.tests.test_launcher import (  # noqa: F401
    FAKE_TRAINER, RID, SHA, FakeSlurm, _launch, _link, _missing_causes, _only_batch,
    _plan_protocol, _quiet, _runs_root, _store_bytes, _training, _tranche, _worker,
    _writable_tmp, ckpt)

pytestmark = pytest.mark.usefixtures("repo_contract")

_TREE_CODE = launcher.tree_code
W0 = time.mktime(launcher.MAINTENANCE[0].timetuple())
W1 = time.mktime(launcher.MAINTENANCE[1].timetuple())


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _t(unix: float | None) -> str:
    return "N/A" if unix is None else time.strftime("%Y-%m-%dT%H:%M:%S",
                                                    time.localtime(unix))


class WatchSlurm(FakeSlurm):
    """FakeSlurm with what the watchdog calls besides: ``squeue -O`` (the
    columns of watchdog.SQUEUE_FIELDS, from ``info``), ``sacct`` (from
    ``acct``, and as Slurm's, a record of a live job too: its state, End
    Unknown; only the fields ``-o`` asks for, as ``_sacct`` says, so
    launcher.sacct_state reads a real state), ``scancel`` (the job leaves
    squeue and its accounting record reads ``CANCELLED by <uid>``;
    ``on_cancel[job]`` runs first, as the signal reaching the job's
    processes) and ``scontrol update`` of a partition list, a time limit or
    an exclude list."""

    def __init__(self):
        super().__init__()
        self.info: dict[str, dict] = {}
        self.acct: dict[str, list[dict]] = {}
        self.on_cancel: dict[str, object] = {}
        self.me = getpass.getuser()

    def add(self, job: str, name: str, state: str = "PENDING", **info) -> None:
        self.jobs[job] = (name, state)
        self.info[job] = {"name": name, "user": self.me, "submit": time.time(), **info}

    def set(self, job: str, **info) -> None:
        self.info.setdefault(job, {}).update(info)

    def run(self, job: str, *, start: float, node: str = "node7", **info) -> None:
        name = self.jobs[job][0]
        self.jobs[job] = (name, "RUNNING")
        self.set(job, name=name, start=start, node=node, reason="None", **info)

    def finish(self, job: str, state: str = "COMPLETED", *, elapsed: int = 600, gpus: int = 1,
               gtype: str = "a100", exit_code: str = "0:0") -> None:
        name = (self.jobs.pop(job, None) or (None,))[0]
        info = self.info.pop(job, {})
        name = name or info.get("name") or f"pm-{RID}"
        start = info.get("start") or time.time() - elapsed
        tres = (f"billing=4,cpu=4,gres/gpu:{gtype}={gpus},gres/gpu={gpus},mem=48G,node=1"
                if gpus else "billing=1,cpu=1,mem=2G,node=1")
        self.acct.setdefault(job, []).append({
            "JobID": job, "JobName": name, "State": state, "ExitCode": exit_code,
            "ElapsedRaw": str(elapsed),
            "Partition": str(info.get("partition", "ou_bcs_normal")).split(",")[0],
            "NodeList": info.get("node", "node7"), "AllocTRES": tres, "Start": _t(start),
            "End": _t(start + elapsed), "User": self.me})

    def _line(self, job: str, name: str, state: str) -> str:
        i = self.info.get(job, {})
        running = state == "RUNNING"
        return "|".join([
            job, name, state, i.get("user", self.me), i.get("partition", "ou_bcs_normal"),
            i.get("node", "") if running else "", _t(i.get("submit")),
            _t(i.get("start")) if running else "N/A",
            _t(i.get("eligible", i.get("submit"))), self._limit(i.get("limit_min", 60)),
            i.get("exc", ""), str(i.get("restarts", 0)), i.get("dependency", "(null)"),
            i.get("reason", "None" if running else "Priority")])

    def _sacct(self, cmd) -> str:
        """sacct's output as real sacct prints it for ``-j``, ``-o`` (or
        ``--format``), ``-n`` (``--noheader``), ``-P`` and ``-D``: the fields
        ``-o`` names, in its order; a header line without ``-n``; and without
        ``-D`` only the newest record of a job that started more than once.
        Each job's records come from ``acct``, plus one for a job squeue still
        lists (its state, End Unknown). A command without ``-P`` or with a
        field the fake does not know fails the test."""
        args = list(cmd)
        opt = "-o" if "-o" in args else "--format"
        fields = [f.split("%")[0] for f in args[args.index(opt) + 1].split(",")]
        assert "-P" in args or "--parsable2" in args, f"sacct without -P: {args}"
        known = set(watchdog.SACCT_FIELDS)
        assert set(fields) <= known, f"sacct asked for {sorted(set(fields) - known)}"
        lines = [] if ("-n" in args or "--noheader" in args) else ["|".join(fields)]
        for j in args[args.index("-j") + 1].split(","):
            recs = list(self.acct.get(j, []))
            if j in self.jobs:
                name, state = self.jobs[j]
                recs.append({"JobID": j, "JobName": name, "State": state,
                             "ExitCode": "0:0", "ElapsedRaw": "0",
                             "Partition": "ou_bcs_normal", "NodeList": "", "AllocTRES": "",
                             "Start": "Unknown", "End": "Unknown", "User": self.me})
            if not ("-D" in args or "--duplicates" in args):
                recs = recs[-1:]
            lines += ["|".join(r[f] for f in fields) for r in recs]
        return "".join(ln + "\n" for ln in lines)

    def __call__(self, cmd, input=None, timeout=120):
        if cmd[0] == "sbatch":
            r = super().__call__(cmd, input, timeout)
            jid = str(self.next)
            opt = {a.split("=", 1)[0]: a.split("=", 1)[1] for a in cmd if "=" in a}
            h, m, _s = opt["--time"].split(":")
            self.info[jid] = {"name": opt["--job-name"], "user": self.me, "submit": time.time(),
                              "partition": opt["--partition"],
                              "limit_min": int(h) * 60 + int(m), "exc": opt.get("--exclude", "")}
            return r
        if cmd[0] == "squeue" and "-O" in cmd:
            self.calls.append((list(cmd), input))
            if self.fail_squeue:
                return launcher.subprocess.CompletedProcess(cmd, 1, "", "Socket timed out")
            out = "".join(self._line(j, n, s) + "\n" for j, (n, s) in self.jobs.items())
            return launcher.subprocess.CompletedProcess(cmd, 0, out, "")
        if cmd[0] == "sacct":
            self.calls.append((list(cmd), input))
            return launcher.subprocess.CompletedProcess(cmd, 0, self._sacct(cmd), "")
        if cmd[0] == "scancel":
            self.calls.append((list(cmd), input))
            job = cmd[1]
            hook = self.on_cancel.pop(job, None)
            if hook is not None:
                hook()
            if job in self.jobs:
                self.finish(job, f"CANCELLED by {os.getuid()}")
            return launcher.subprocess.CompletedProcess(cmd, 0, "", "")
        if cmd[:2] == ["scontrol", "update"]:
            self.calls.append((list(cmd), input))
            kv = dict(a.split("=", 1) for a in cmd[2:])
            i = self.info.setdefault(kv.pop("JobId"), {})
            for k, v in kv.items():
                key = {"Partition": "partition", "TimeLimit": "limit_min",
                       "ExcNodeList": "exc"}[k]
                i[key] = int(v) if key == "limit_min" else v
            return launcher.subprocess.CompletedProcess(cmd, 0, "", "")
        return super().__call__(cmd, input, timeout)

    def actions(self) -> list[list[str]]:
        """Every call that changes something: scancel, scontrol, sbatch."""
        return [c for c, _ in self.calls if c[0] in ("scancel", "scontrol", "sbatch")]


# Read at import, before conftest's guard wraps paths.root for a test.
_REAL_ROOT = paths.root


@pytest.fixture
def wslurm(monkeypatch):
    fake = WatchSlurm()
    monkeypatch.setattr(launcher, "slurm_run", fake)
    code = {"sha": SHA, "branch": "test", "snapshot": str(launcher.REPO_ROOT), "dirty": False}
    monkeypatch.setattr(launcher, "snapshot", lambda tag, root=launcher.REPO_ROOT: dict(code))
    monkeypatch.setattr(launcher, "tree_code", lambda root=launcher.REPO_ROOT: dict(code))
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.delenv("SLURM_JOB_NAME", raising=False)
    monkeypatch.delenv("SLURM_JOB_END_TIME", raising=False)
    fake.snapshots = []
    return fake


# Read at import, before the autouse fixture below replaces them for a test.
_POOL_FILES_USED = watchdog.pool_files_used
_RESULTS_SYNC_STATUS = watchdog.results_sync_status


@pytest.fixture(autouse=True)
def _pool_with_room(monkeypatch, tmp_path):
    """Every pass reads the store's file system (statvfs) and B20's results
    copy. A test sees a pool with all its files free and no results_sync
    module unless it says otherwise, so the real pool's count never alerts
    in a test, and the successor's other log directories lie in tmp_path."""
    monkeypatch.setattr(watchdog, "pool_files_used", lambda path: 0)
    monkeypatch.setattr(watchdog, "results_sync_status", lambda: None)
    monkeypatch.setattr(watchdog, "SCRATCH_LOGS", tmp_path / "scratch" / "logs")
    monkeypatch.setattr(watchdog, "HOME_LOGS", tmp_path / "home" / "logs")


_FULL: dict = {"roots": None, "added": False}
_FULL_BUSY = threading.local()


def _full_hook(event: str, args: tuple) -> None:
    """An audit hook: while ``_FULL["roots"]`` is set, a new file or
    directory under one of them fails with EDQUOT as it is opened or made;
    a file or directory that exists already is written as usual."""
    roots = _FULL["roots"]
    if roots is None or getattr(_FULL_BUSY, "on", False) or event not in ("open", "os.mkdir"):
        return
    _FULL_BUSY.on = True
    try:
        path = args[0]
        if event == "open" and not (isinstance(args[2], int) and args[2] & os.O_CREAT):
            return
        if not isinstance(path, (str, bytes, os.PathLike)):
            return
        p = os.path.realpath(os.fsdecode(path))
        if os.path.lexists(p) or not any(p == r or p.startswith(r + os.sep) for r in roots):
            return
    finally:
        _FULL_BUSY.on = False
    raise OSError(errno.EDQUOT, os.strerror(errno.EDQUOT), os.fsdecode(path))


@pytest.fixture
def full_pool():
    """``fill()`` puts the pool at its file quota, as on 2026-12-10: from
    then on a new file or directory under PM_ROOT or CLS_RUNS, and under
    each directory in ``also``, fails with EDQUOT, and a write to one that
    exists goes through. ``fill(False)`` frees them; the fixture frees them
    at teardown, whatever the test did."""
    if not _FULL["added"]:
        sys.addaudithook(_full_hook)
        _FULL["added"] = True

    def fill(on: bool = True, also=()) -> None:
        _FULL["roots"] = ([os.path.realpath(r) for r in
                           (paths.root(), cls_paths.RUNS_ROOT, *also)] if on else None)

    try:
        yield fill
    finally:
        _FULL["roots"] = None


def _wd(**kw) -> watchdog.Watchdog:
    lines: list[str] = []
    w = watchdog.Watchdog(out=lines.append, sleep=lambda s: None, **kw)
    w.lines = lines
    return w


def _pass(**kw) -> watchdog.Watchdog:
    w = _wd(**kw)
    w.cycle()
    return w


def _events(kind: str | None = None) -> list[dict]:
    p = watchdog.status_path(watchdog.EVENTS_LOG)
    ev = [json.loads(ln) for ln in p.read_text().splitlines()] if p.exists() else []
    return [e for e in ev if kind is None or e["event"] == kind]


def _chain(tmp_path, extra=()) -> str:
    """RID planned and launched: link 1 is job 5001, pending. Returns the batch."""
    tp = _tranche(tmp_path, [_training(extra=list(extra))])
    assert launcher.plan(tp, out=_quiet) == 0
    rc, _ = _launch(tp)
    assert rc == 0
    return _only_batch()


def _start_link(wslurm, job: str, batch: str, *, started_ago: float = 600.0,
                node: str = "node7") -> None:
    """``job`` runs and its link starts the trainer, as run_link records it."""
    link = launcher.links_run(RID) + 1
    wslurm.run(job, start=time.time() - started_ago, node=node)
    launcher.chain_event(RID, "link_start", job=job, link=link, batch=batch)
    launcher.chain_event(RID, "trainer_start", job=job, link=link, mode="fresh",
                         resume_at_start=launcher.resume_identity(RID))
    store.set_status(RID, "running", job=job)


def _beat(where: Path, job: str, unix: float, **kw) -> None:
    Path(where).mkdir(parents=True, exist_ok=True)
    store.atomic_write_json(Path(where) / store.HEARTBEAT, {
        "time": _t(unix), "unix": unix, "every_s": 120.0, "job": job, "restart": 0,
        "state": "running", "update": 1, "env_steps": 100, "gpu_util": None, **kw})


def _resume_file(update: int = 1) -> None:
    p = launcher.resume_path(RID)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"config": {}, "update": update}))


def _wd_submissions() -> list[dict]:
    return [e for e in launcher.chain_events(RID) if e["event"] == "submitted"
            and str(e.get("reason")).startswith(watchdog.REASON_PREFIX)]


# ---------------------------------------------------------------------------
# Never touch a job the launcher did not create
# ---------------------------------------------------------------------------

def test_jobs_the_launcher_did_not_create_are_never_touched(tmp_path, wslurm):
    batch = _chain(tmp_path)
    _set_overflow(batch, "smoke-train", ["mit_normal_gpu"])
    protocol_id = f"{RID}@u0--2x3--p0"
    assert store.parse_run_id(protocol_id).shape == "protocol"
    old = time.time() - 3 * 3600
    foreign = {
        "601": ("pm-build-B8-suite", dict(reason="Priority", submit=old, limit_min=20 * 1440)),
        "602": ("pm-smoke-B8-other", dict(start=old, node="node1")),
        "603": (f"pm-{RID}", dict(start=old, node="node2")),          # by hand, a launcher name
        "604": ("pm-T1-ghost-noxi-s3", dict(reason="DependencyNeverSatisfied", submit=old)),
        "605": ("pm-worker-B7-test-1", dict(start=old, node="node3")),  # in no batch record
        "606": ("embw_7", dict(reason="Priority", submit=old)),
        "607": ("le4_a", dict(start=old)),
        "608": ("w76_b", dict(reason="Resources", submit=old)),
        "609": ("w77_c", dict(start=old)),
        "610": (f"pm-{RID}", dict(user="someoneelse", reason="Priority", submit=old)),
        "611": ("pm-", dict(reason="Priority", submit=old)),
        "612": (f"pm-{protocol_id}", dict(reason="Resources", submit=old)),
        "613": ("pm-worker-B7-test-x", dict(start=old)),
    }
    for job, (name, info) in foreign.items():
        state = "RUNNING" if "start" in info else "PENDING"
        wslurm.add(job, name, state, **{**info, "limit_min": info.get("limit_min", 600)})
    # The launcher's own link has waited too: it alone gains a partition.
    wslurm.set("5001", reason="Priority", submit=old, eligible=old)
    for _ in range(3):
        _pass()
    for job in ("602", "603", "605"):
        wslurm.finish(job, "NODE_FAIL")
    for _ in range(2):
        _pass()

    touched = {a[1] if a[0] == "scancel" else a[2].split("=", 1)[1]
               for a in wslurm.actions() if a[0] in ("scancel", "scontrol")}
    assert touched == {"5001"}
    assert len(wslurm.sbatches()) == 1                       # pm launch's link 1 only
    asked = {j for c, _ in wslurm.calls if c[0] == "sacct"
             for j in c[c.index("-j") + 1].split(",")}
    assert not asked & set(foreign)
    st = json.loads(watchdog.status_path(watchdog.STATUS_JSON).read_text())
    assert [j["job"] for j in st["jobs"]] == ["5001"]
    left = {d["job"]: d["why"] for d in st["not_ours"]}
    assert set(left) == {"601", "604", "610", "611", "612", "613"}   # the live pm- ones
    assert "not a run id" in left["601"]
    assert "not in this store" in left["604"]
    assert "another user's job" in left["610"]
    assert "protocol id" in left["612"]
    assert "not a launcher name" in left["611"] and "not a run id" in left["613"]
    assert not _events("person") and not _events("cancel")


def test_owner_reads_names_and_records_exactly(tmp_path, wslurm):
    _chain(tmp_path)
    book = watchdog.read_book()
    me = getpass.getuser()

    def job(j, name, user=me):
        return watchdog.Job(job=j, name=name, state="RUNNING", user=user)

    assert watchdog.owner(job("5001", f"pm-{RID}"), book, me)[0].run_id == RID
    assert watchdog.owner(job("5009", f"pm-{RID}"), book, me)[0] is None
    assert watchdog.owner(job("5001", f"pm-{RID}x"), book, me)[0] is None
    assert watchdog.owner(job("5001", f"pm-{RID}", "other"), book, me)[0] is None
    assert watchdog.owner(job("5001", f"xpm-{RID}"), book, me)[0] is None
    assert watchdog.WORKER_RE.match("pm-worker-T2-panelB-first-3")
    assert not watchdog.WORKER_RE.match("pm-worker-T2-3x")


# ---------------------------------------------------------------------------
# 1. Pending jobs
# ---------------------------------------------------------------------------

def _set_overflow(batch: str, profile: str, overflow: list[str]) -> None:
    p = launcher.batches_dir() / f"{batch}.json"
    b = json.loads(p.read_text())
    b["profiles"][profile]["overflow"] = overflow
    p.write_text(json.dumps(b))


def test_a_link_pending_an_hour_gains_only_the_partitions_it_lacks(tmp_path, wslurm):
    batch = _chain(tmp_path)
    _set_overflow(batch, "smoke-train", ["pi_fiete", "mit_normal_gpu"])
    _pass()
    t = time.time()
    wslurm.set("5001", reason="Priority", submit=t - 3500, eligible=t - 3500)
    _pass()
    assert not [a for a in wslurm.actions() if a[0] == "scontrol"]
    wslurm.set("5001", submit=t - 3700, eligible=t - 3700)
    _pass()
    _pass()
    assert [a for a in wslurm.actions() if a[0] == "scontrol"] == [
        ["scontrol", "update", "JobId=5001", "Partition=ou_bcs_normal,pi_fiete,mit_normal_gpu"]]
    assert len(_events("partitions")) == 1
    assert len(_events("wait")) == 1                    # listed already: said once
    assert "adds mit_normal_gpu" in _events("partitions")[0]["reason"]
    assert "pi_evelina9" not in json.dumps(_events())   # held for Jack's decision


def test_widening_respects_partition_limits_and_caps(tmp_path, wslurm, monkeypatch):
    batch = _chain(tmp_path)
    _set_overflow(batch, "smoke-train", ["mit_normal_gpu"])
    _pass()
    old = time.time() - 2 * 3600
    # A 7 h limit does not fit mit_normal_gpu's 6 h: nothing to add.
    wslurm.set("5001", reason="Resources", submit=old, eligible=old, limit_min=420)
    _pass()
    assert not [a for a in wslurm.actions() if a[0] == "scontrol"]
    # pi_evelina9 only with --widen-pi-evelina9.
    monkeypatch.setattr(watchdog, "WIDEN_HELD", True)
    _pass()
    assert [a[3] for a in wslurm.actions() if a[0] == "scontrol"] == [
        "Partition=ou_bcs_normal,pi_fiete,pi_evelina9"]
    # A QOS cap needs nothing, however long.
    wslurm.calls.clear()
    wslurm.set("5001", reason="QOSMaxGRESPerUser", partition="ou_bcs_normal,pi_fiete")
    _pass()
    assert not wslurm.actions()


def test_a_worker_gains_pi_evelina9_only_with_the_flag(tmp_path, ckpt, wslurm, monkeypatch):
    _plan_protocol(tmp_path, ckpt, protocol_seeds=[0, 1], name="B8-wide")
    rc, _ = _launch(tmp_path / "B8-wide.yaml", k=1)
    (wjob,) = [j for j, (n, _s) in wslurm.jobs.items() if n == "pm-worker-B8-wide-1"]
    _pass()
    old = time.time() - 2 * 3600
    wslurm.set(wjob, reason="Priority", submit=old, eligible=old)
    _pass()
    assert not [a for a in wslurm.actions() if a[0] == "scontrol"]
    monkeypatch.setattr(watchdog, "WIDEN_HELD", True)
    _pass()
    assert [a for a in wslurm.actions() if a[0] == "scontrol"] == [
        ["scontrol", "update", f"JobId={wjob}",
         "Partition=ou_bcs_low,ou_bcs_normal,pi_fiete,pi_evelina9"]]
    assert rc == 0


def test_a_pending_link_whose_limit_crosses_the_window_is_shortened(tmp_path, wslurm):
    _chain(tmp_path)
    now = W0 - 3 * 3600
    wslurm.set("5001", submit=now - 600, eligible=now - 600)
    _pass(clock=lambda: W0 - 6 * 3600)
    wslurm.set("5001", limit_min=330, reason="ReqNodeNotAvail, Reserved for maintenance")
    _pass(clock=lambda: now)
    want = launcher.fit_window(330, 10, now=datetime.fromtimestamp(now))
    assert (want.action, want.time_min) == ("shortened", 135)    # 3 h less START_SLACK
    assert [a for a in wslurm.actions() if a[0] == "scontrol"] == [
        ["scontrol", "update", "JobId=5001", "TimeLimit=135"]]
    # Ten minutes on it ends before the window: nothing more.
    _pass(clock=lambda: now + 600)
    assert len([a for a in wslurm.actions() if a[0] == "scontrol"]) == 1
    (ev,) = _events("shorten")
    assert ev["job"] == "5001" and ev["run_id"] == RID and "135 min" in ev["reason"]


@pytest.mark.parametrize("now,limit_min,eligible,reason", [
    (W0 - 3 * 3600, 60, None, "ReqNodeNotAvail, May be reserved for other job"),  # backfill
    (W0 - 50 * 60, 330, None, "ReqNodeNotAvail, Reserved for maintenance"),       # too short
    (W0 - 3 * 3600, 330, W1 + 600, "BeginTime"),                                  # begins after
    (W0 + 3600, 330, None, "ReqNodeNotAvail, Reserved for maintenance"),          # in it
])
def test_the_window_rule_reads_the_arithmetic_not_the_reason(tmp_path, wslurm, now, limit_min,
                                                             eligible, reason):
    _chain(tmp_path)
    wslurm.set("5001", submit=now - 900, eligible=now - 900)
    _pass(clock=lambda: now - 600)
    info = dict(limit_min=limit_min, reason=reason)
    if eligible:
        info["eligible"] = eligible
    wslurm.set("5001", **info)
    _pass(clock=lambda: now)
    assert not [a for a in wslurm.actions() if a[0] == "scontrol"]
    if limit_min == 330 and now == W0 - 50 * 60:
        (ev,) = _events("wait")
        assert "Slurm starts it after the window" in ev["action"]


def test_a_dependency_that_can_never_be_met_is_cancelled_and_reported_once(tmp_path, wslurm):
    _chain(tmp_path)
    _pass()
    wslurm.set("5001", reason="DependencyNeverSatisfied", dependency="afterany:4999(failed)")
    _pass()
    _pass()
    assert ["scancel", "5001"] in wslurm.actions()
    assert len(wslurm.sbatches()) == 1
    (p,) = _events("person")
    assert p["job"] == "5001" and "can never be met" in p["reason"]


# ---------------------------------------------------------------------------
# 2. Running jobs: the stall rules
# ---------------------------------------------------------------------------

def _job(start_ago=3600.0, restarts=0, now=None):
    now = time.time() if now is None else now
    return watchdog.Job(job="42", name="x", state="RUNNING", start=now - start_ago,
                        restarts=restarts)


def _rows(now, gaps_s, *, steps, gpu, update, state="running"):
    """Samples [time, steps, gpu, state, update] at ``now - g`` for g in gaps_s."""
    return [[now - g, steps(k), gpu(k), state, update(k)] for k, g in enumerate(gaps_s)]


def test_stall_rules_on_synthetic_heartbeats():
    now = time.time()
    hb = {"job": "42", "restart": 0, "unix": now - 21 * 60, "state": "running", "update": 9}
    sr = watchdog.stall_reason

    st = sr(_job(), hb, [], role="train", rate=None, now=now)
    assert st.kind == "heartbeat" and "21.0 min old" in st.why
    assert sr(_job(), dict(hb, unix=now - 19 * 60), [], role="train", rate=None, now=now) is None
    # Another job's heartbeat is no sign of this one's life.
    other = dict(hb, job="41", unix=now)
    assert "no heartbeat of its own" in sr(_job(), other, [], role="train", rate=None,
                                           now=now).why
    assert sr(_job(start_ago=600), other, [], role="train", rate=None, now=now) is None
    assert "no heartbeat" in sr(_job(restarts=1), dict(hb, unix=now), [], role="train",
                                rate=None, now=now).why

    fresh = dict(hb, unix=now)
    # Throughput: under half the kind's rate over 30 minutes.
    slow = _rows(now, [1800, 1200, 600, 0], steps=lambda k: 40 * 600 * k, gpu=lambda k: 90.0,
                 update=lambda k: k + 1)
    st = sr(_job(), fresh, slow, role="train", rate=100.0, now=now)
    assert st.kind == "throughput" and "40.0 steps/s" in st.why
    ok = _rows(now, [1800, 1200, 600, 0], steps=lambda k: 60 * 600 * k, gpu=lambda k: 90.0,
               update=lambda k: k + 1)
    assert sr(_job(), fresh, ok, role="train", rate=100.0, now=now) is None
    assert sr(_job(), fresh, slow, role="train", rate=None, now=now) is None   # no rate, no rule
    assert sr(_job(), fresh, slow[1:], role="train", rate=100.0, now=now) is None  # 20 min only
    assert sr(_job(), fresh, slow, role="worker", rate=100.0, now=now) is None  # trainings only
    # The decode pretraining beats (0, 0) at every step: no throughput reading
    # (the reviewer's probe, rate 800 for its kind).
    pre = _rows(now, [1800, 1200, 600, 0], steps=lambda k: 0, gpu=lambda k: 45.0,
                update=lambda k: 0)
    assert sr(_job(), fresh, pre, role="train", rate=800.0, now=now) is None

    # Progress: update and steps the same over more than the window.
    frozen = _rows(now, [2600, 1900, 1300, 700, 100], steps=lambda k: 5000,
                   gpu=lambda k: 60.0, update=lambda k: 30)
    st = sr(_job(), fresh, frozen, role="train", rate=None, now=now, progress_s=40 * 60)
    assert st.kind == "progress" and "update (30)" in st.why and "over 40 min" in st.why
    assert sr(_job(), fresh, frozen[1:], role="train", rate=None, now=now,
              progress_s=40 * 60) is None                               # 30 min only
    assert sr(_job(), fresh, frozen, role="train", rate=None, now=now) is None   # no window
    assert sr(_job(), fresh, frozen, role="worker", rate=None, now=now,
              progress_s=40 * 60) is None
    moving = [r[:4] + [30 + (k == 4)] for k, r in enumerate(frozen)]           # u31 at the end
    assert sr(_job(), fresh, moving, role="train", rate=None, now=now,
              progress_s=40 * 60) is None
    assert sr(_job(), fresh, pre, role="train", rate=None, now=now,
              progress_s=60) is None                                    # (0, 0): exempt
    # The longest healthy gap between updates (an in-context update at 10
    # arenas, 380 to 483 s on an A100, plus a 4.6 s eval, read up to a
    # heartbeat interval late: 608 s) is a quarter of train-ictx's window.
    win = watchdog.progress_window_s(launcher.PROFILES["train-ictx"])
    for span, stalls in ((608, False), (win - 1, False), (win + 1, True)):
        two = _rows(now, [span, 0], steps=lambda k: 5000, gpu=lambda k: 60.0,
                    update=lambda k: 30)
        st = sr(_job(), fresh, two, role="train", rate=None, now=now, progress_s=win)
        assert (st is not None and st.kind == "progress") == stalls

    # GPU: under 10% cancels only with 4 readings over 30 minutes and no
    # progress across them; for a training only.
    idle = _rows(now, [1800, 1200, 600, 0], steps=lambda k: 1000, gpu=lambda k: 3.0,
                 update=lambda k: 30)
    st = sr(_job(), fresh, idle, role="train", rate=None, now=now)
    assert st.kind == "gpu" and "under 10%" in st.why and "4 readings" in st.why
    assert sr(_job(), fresh, idle, role="worker", rate=None, now=now) is None
    assert sr(_job(), fresh, idle[1:], role="train", rate=None, now=now) is None  # 20 min
    three = [idle[0], idle[2], idle[3]]                                 # 30 min, 3 readings
    assert sr(_job(), fresh, three, role="train", rate=None, now=now) is None
    four_short = _rows(now, [1200, 800, 400, 0], steps=lambda k: 1000, gpu=lambda k: 3.0,
                       update=lambda k: 30)                             # 4 readings, 20 min
    assert sr(_job(), fresh, four_short, role="train", rate=None, now=now) is None
    assert watchdog.gpu_low(four_short)["readings"] == 4
    busy_mid = [idle[0], idle[1][:2] + [50.0] + idle[1][3:], idle[2], idle[3]]
    assert sr(_job(), fresh, busy_mid, role="train", rate=None, now=now) is None
    # The reviewer's probes: a rollout-bound link at 9% whose steps and update
    # advance, and two low readings 16 minutes apart, stall nothing.
    advancing = _rows(now, [1800, 1200, 600, 0], steps=lambda k: 1_000_000 + 500_000 * k,
                      gpu=lambda k: 9.0, update=lambda k: 30 + k)
    assert sr(_job(), fresh, advancing, role="train", rate=None, now=now) is None
    assert sr(_job(), fresh, [[now - 960, 1_000_000, 9.0, "running", 30],
                              [now, 1_800_000, 8.0, "running", 31]],
              role="train", rate=None, now=now) is None
    # status.json still shows the low GPU.
    assert watchdog.gpu_low(advancing) == {"minutes": 30.0, "readings": 4,
                                           "progress_unchanged": False}
    assert watchdog.gpu_low(idle[2:]) is None                           # 10 min
    # Samples kept before the update was added read as no update.
    assert sr(_job(), fresh, [r[:4] for r in idle], role="train", rate=None,
              now=now).kind == "gpu"


def test_the_progress_window_follows_the_profile():
    assert watchdog.progress_window_s(launcher.PROFILES["train-ictx"]) == pytest.approx(2400)
    assert watchdog.progress_window_s(launcher.PROFILES["train-iw"]) == 1200
    assert watchdog.progress_window_s(None) == 1200


def test_a_stalled_link_is_cancelled_and_its_training_resubmitted(tmp_path, wslurm):
    batch = _chain(tmp_path)
    _pass()
    _start_link(wslurm, "5001", batch, started_ago=40 * 60, node="node7")
    _beat(paths.run_dir(RID), "5001", time.time() - 25 * 60)
    _pass()
    assert ["scancel", "5001"] in wslurm.actions()
    assert len(wslurm.sbatches()) == 2
    assert f"--job-name=pm-{RID}" in wslurm.sbatches()[-1][0]
    (sub,) = _wd_submissions()
    assert sub["job"] == "5002" and "heartbeat is 25" in sub["reason"]
    kinds = [e["event"] for e in _events()]
    assert kinds == ["stall", "cancel", "resubmit"]
    assert _events("stall")[0]["stall"] == "heartbeat"
    rs = _events("resubmit")[0]
    assert (rs["job"], rs["run_id"], rs["new_job"]) == ("5001", RID, "5002")
    assert "submitted link 2 as job 5002" in rs["action"]
    n = len(wslurm.actions())
    _pass()
    assert len(wslurm.actions()) == n

    # Link 2 stalls on the same node: two stalls of one run exclude nothing.
    _start_link(wslurm, "5002", batch, started_ago=40 * 60, node="node7")
    _beat(paths.run_dir(RID), "5002", time.time() - 25 * 60)
    _pass()
    assert [e["job"] for e in _wd_submissions()] == ["5002", "5003"]
    state = json.loads(watchdog.status_path(watchdog.STATE_JSON).read_text())
    assert [(s["job"], s["run"], s["kind"]) for s in state["node_stalls"]["node7"]] == [
        ("5001", RID, "heartbeat"), ("5002", RID, "heartbeat")]
    assert not watchdog.status_path(watchdog.EXCLUDE_JSON).exists()
    _pass()
    assert not [a for a in wslurm.actions() if a[0] == "scontrol"]


def test_a_node_is_excluded_after_stalls_of_two_runs_and_lifted_again(tmp_path, wslurm):
    _chain(tmp_path)
    _pass()
    now = time.time()
    w = _wd()
    job = watchdog.Job(job="900", name="x", state="RUNNING", nodes="node[7-8]")
    hb = watchdog.Stall("heartbeat", "its heartbeat is 25 min old")
    a, b = watchdog.Owned("link", run_id="runA"), watchdog.Owned("link", run_id="runB")
    # Two stalls of one run, and one of another run more than a day before.
    w._count_node_stall(job, a, hb, now - 25 * 3600)
    w._count_node_stall(job, a, hb, now - 60)
    w._count_node_stall(job, a, watchdog.Stall("progress", "frozen"), now)
    assert not watchdog.status_path(watchdog.EXCLUDE_JSON).exists()
    assert len(w.state["node_stalls"]["node7"]) == 2            # the day-old one dropped
    w._count_node_stall(job, b, hb, now)
    excl = json.loads(watchdog.status_path(watchdog.EXCLUDE_JSON).read_text())["nodes"]
    assert sorted(excl) == ["node7", "node8"]
    assert excl["node7"]["expires_unix"] == pytest.approx(now + 48 * 3600)
    assert {s["run"] for s in excl["node7"]["stalls"]} == {"runA", "runB"}
    reports = [e for e in w.events if e["event"] == "person"]
    assert len(reports) == 2 and "node7 is on the exclude list for 48 h" in reports[0]["reason"]

    # A pending link gets the listed nodes besides the one it had.
    wslurm.set("5001", exc="node3")
    _pass()
    assert ["scontrol", "update", "JobId=5001", "ExcNodeList=node3,node7,node8"] in \
        wslurm.actions()
    # 48 h on, the watchdog's entries are lifted, from the pending link too;
    # an entry a person wrote (no expiry) stays.
    excl["node7"]["expires_unix"] = excl["node8"]["expires_unix"] = time.time() - 60
    excl["node9"] = {"added": "by hand"}
    store.atomic_write_json(watchdog.status_path(watchdog.EXCLUDE_JSON), {"nodes": excl})
    _pass()
    assert sorted(json.loads(watchdog.status_path(watchdog.EXCLUDE_JSON).read_text())[
        "nodes"]) == ["node9"]
    assert "lifted node7, node8" in _events("exclude")[-2]["action"]
    assert wslurm.actions()[-1] == ["scontrol", "update", "JobId=5001", "ExcNodeList=node3,node9"]
    # Removing an entry by hand lifts it too; the link's own node3 stays.
    store.atomic_write_json(watchdog.status_path(watchdog.EXCLUDE_JSON), {"nodes": {}})
    _pass()
    assert wslurm.actions()[-1] == ["scontrol", "update", "JobId=5001", "ExcNodeList=node3"]
    n = len(wslurm.actions())
    _pass()
    assert len(wslurm.actions()) == n


def test_a_dry_run_prints_and_changes_nothing(tmp_path, wslurm):
    batch = _chain(tmp_path)
    _pass()
    _start_link(wslurm, "5001", batch, started_ago=40 * 60)
    _beat(paths.run_dir(RID), "5001", time.time() - 25 * 60)
    before = _store_bytes()
    n = len(wslurm.calls)
    w = _pass(dry_run=True)
    assert _store_bytes() == before
    assert {c[0] for c, _ in wslurm.calls[n:]} <= {"squeue", "sacct"}
    text = "\n".join(w.lines)
    assert "DRY RUN stall" in text and "DRY RUN cancel" in text and "nothing written" in text

    # An ended link: the dry run shows the sbatch it would make.
    wslurm.finish("5001", "NODE_FAIL")
    w = _pass(dry_run=True)
    assert _store_bytes() == before
    assert {c[0] for c, _ in wslurm.calls[n:]} <= {"squeue", "sacct"}
    text = "\n".join(w.lines)
    assert "would submit link 2" in text and f"--job-name=pm-{RID}" in text


def test_a_dry_run_marks_no_run_failed_and_writes_no_exclude_list(tmp_path, wslurm):
    batch = _chain(tmp_path)
    _pass()
    wslurm.run("5001", start=time.time() - 60)
    launcher.chain_event(RID, "link_start", job="5001", link=1, batch=batch)
    launcher.chain_event(RID, "trainer_start", job="5001", link=1, mode="fresh",
                         resume_at_start=None)
    log = launcher.slurm_log("5001")
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("Traceback (most recent call last):\n  File \"t.py\", line 3, in <module>\n"
                   "ValueError: --arena_stream names no file\n")
    wslurm.finish("5001", "FAILED", exit_code="1:0")
    before = _store_bytes()
    w = _pass(dry_run=True)
    assert "would mark the run failed" in "\n".join(w.lines)
    # The exclude list: a dry run counts the stalls and writes nothing.
    job = watchdog.Job(job="900", name="x", state="RUNNING", nodes="node7")
    for run in ("runA", "runB"):
        w._count_node_stall(job, watchdog.Owned("link", run_id=run),
                            watchdog.Stall("heartbeat", "old"), time.time())
    assert "DRY RUN exclude" in "\n".join(w.lines)
    assert _store_bytes() == before
    assert store.read_manifest(RID)["status"] == "planned"
    assert not wslurm.actions()[1:]                         # pm launch's sbatch only


def test_a_dry_run_reruns_replaces_and_returns_nothing(tmp_path, ckpt, wslurm):
    ids = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0, 1, 2], name="B8-dry")
    assert _launch(tmp_path / "B8-dry.yaml", k=1)[0] == 0
    (wjob,) = [j for j, (n, _s) in wslurm.jobs.items() if n == "pm-worker-B8-dry-1"]
    _pass()
    # A worker dies on a node with a claim; a run failed on an ECC error.
    wslurm.run(wjob, start=time.time() - 600, node="node9")
    d = launcher.claimed_dir(wjob)
    d.mkdir(parents=True)
    os.rename(launcher.todo_dir() / f"{ids[0]}.json", d / f"{ids[0]}.json")
    store.set_status(ids[0], "running", job=wjob)
    _beat(launcher.workers_dir() / wjob, wjob, time.time() - 30)
    _pass()
    wslurm.finish(wjob, "NODE_FAIL")
    _to_done(ids[1], "failed", "failed", "RuntimeError: CUDA error: uncorrectable ECC error "
             "encountered", "raised")
    before = _store_bytes()
    n = len(wslurm.actions())
    w = _pass(dry_run=True)
    text = "\n".join(w.lines)
    assert "would return them to the queue" in text
    assert "would plan it again" in text
    assert _store_bytes() == before
    assert len(wslurm.actions()) == n
    assert "would submit pm-worker-B8-dry-2" in text
    assert d.exists() and store.read_manifest(ids[1])["status"] == "failed"


def test_a_hung_trainer_is_cancelled_and_its_chain_goes_on(tmp_path, wslurm, monkeypatch):
    """The fake trainer's main thread hangs at u2; its heartbeat thread goes
    on writing every 0.5 s, as a real hang's would. The heartbeat stays
    fresh, the update stays at 2: the progress rule (its window cut to 2 s)
    cancels the link (the signal kills the trainer, the link records
    unclear) and the watchdog submits link 2, which continues from u1. Link 2
    ends LINK_DONE and chains link 3 itself; the watchdog leaves that alone,
    and the run completes."""
    monkeypatch.setattr(watchdog, "PROGRESS_MIN_S", 2.0)
    monkeypatch.setattr(watchdog, "PROGRESS_UPDATES", 0.0)
    batch = _chain(tmp_path, extra=["--hang_at", "2", "--hang_beat_s", "0.5"])
    _pass()
    job = "5001"
    wslurm.run(job, start=time.time(), node="node5")
    hung = paths.run_dir(RID) / "ckpts" / "hung"
    errors: list[BaseException] = []
    pid: list[int] = []
    beats: list[dict] = []

    def link_ended() -> bool:
        return any(e["event"] == "link_end" and e.get("job") == job
                   for e in launcher.chain_events(RID))

    def the_watchdog():
        # run_link sets a SIGTERM handler, so it runs in the main thread and
        # the watchdog here. scancel signals the trainer, and Slurm's
        # KillWait lets the link record its end before the job is gone.
        try:
            deadline = time.time() + 60
            while not hung.exists() and time.time() < deadline:
                time.sleep(0.1)
            assert hung.exists()
            pid.append(json.loads((paths.run_dir(RID) / store.HEARTBEAT).read_text())["pid"])

            def signal_the_job():
                beats.append(json.loads((paths.run_dir(RID) / store.HEARTBEAT).read_text()))
                os.kill(pid[0], signal.SIGTERM)
                deadline = time.time() + 30
                while not link_ended() and time.time() < deadline:
                    time.sleep(0.1)

            wslurm.on_cancel[job] = signal_the_job
            time.sleep(1.0)
            _pass()                       # u2, first reading
            assert job not in [a[1] for a in wslurm.actions() if a[0] == "scancel"]
            time.sleep(3.0)
            _pass()                       # u2 again, 3 s on
        except BaseException as exc:      # noqa: BLE001 -- re-raised in the test's thread
            errors.append(exc)
        finally:
            if pid and not link_ended():
                with contextlib.suppress(ProcessLookupError):
                    os.kill(pid[0], signal.SIGKILL)

    t = threading.Thread(target=the_watchdog)
    t.start()
    monkeypatch.setenv("SLURM_JOB_ID", job)
    store.TrainingHook._by_dir.clear()
    try:
        launcher.run_link(RID, batch, out=_quiet)
    finally:
        monkeypatch.delenv("SLURM_JOB_ID")
        t.join(90)
    if errors:
        raise errors[0]
    assert ["scancel", job] in wslurm.actions()
    (st,) = _events("stall")
    assert st["stall"] == "progress" and "update (2)" in st["reason"]
    # The heartbeat was fresh when the watchdog cancelled the link.
    (hb,) = beats
    assert hb["update"] == 2 and time.time() - hb["unix"] < 30
    end = [e for e in launcher.chain_events(RID) if e["event"] == "link_end"][-1]
    assert (end["job"], end["outcome"]) == (job, "unclear")
    (sub,) = _wd_submissions()
    assert sub["job"] == "5002" and sub["link"] == 2

    assert _link(wslurm, monkeypatch, batch) == 0          # link 2: u2, u3, LINK_DONE
    wslurm.finish("5002")
    starts = [e for e in launcher.chain_events(RID) if e["event"] == "trainer_start"]
    assert starts[-1]["mode"] == "continue"
    assert len(wslurm.sbatches()) == 3                     # link 2 chained link 3
    _pass()
    assert len(wslurm.sbatches()) == 3                     # and the watchdog left it alone
    assert _link(wslurm, monkeypatch, batch) == 0          # link 3: u4, TRAINING_DONE
    wslurm.finish("5003")
    _pass()
    assert store.read_manifest(RID)["status"] == "complete"
    assert len(wslurm.sbatches()) == 3 and len(_wd_submissions()) == 1


def _readings(wslurm, batch, t0, rows, **extra):
    """Start link 5001 at ``t0`` and run a pass 10 minutes apart for each
    (update, env_steps, gpu_util) in ``rows``, its heartbeat 30 s before."""
    _pass(clock=lambda: t0)
    _start_link(wslurm, "5001", batch, started_ago=0)
    wslurm.set("5001", start=t0)
    cancelled_at = None
    for k, (u, n, util) in enumerate(rows):
        t = t0 + 600 * (k + 1)
        _beat(paths.run_dir(RID), "5001", t - 30, update=u, env_steps=n, gpu_util=util, **extra)
        _pass(clock=lambda t=t: t)
        if cancelled_at is None and ["scancel", "5001"] in wslurm.actions():
            cancelled_at = k
    return cancelled_at


def test_a_low_gpu_cancels_only_a_training_that_stopped(tmp_path, wslurm, monkeypatch):
    batch = _chain(tmp_path)
    # Keep the progress rule out of the way, to see the GPU rule alone.
    monkeypatch.setattr(watchdog, "PROGRESS_MIN_S", 24 * 3600.0)
    t0 = time.time()
    # Rollout-bound: 9% for 50 min while the update climbs: status only.
    rows = [(k + 1, 1000 * (k + 1), 9.0) for k in range(5)]
    assert _readings(wslurm, batch, t0, rows) is None
    st = json.loads(watchdog.status_path(watchdog.STATUS_JSON).read_text())
    assert st["jobs"][0]["gpu_low"] == {"minutes": 40.0, "readings": 5,
                                        "progress_unchanged": False}
    assert not _events("stall")


def test_a_low_gpu_with_no_progress_for_30_minutes_cancels(tmp_path, wslurm, monkeypatch):
    batch = _chain(tmp_path)
    monkeypatch.setattr(watchdog, "PROGRESS_MIN_S", 24 * 3600.0)
    t0 = time.time()
    rows = [(1, 100, 50.0)] + [(2, 200, util) for util in (3.0, 2.0, 4.0, 1.0)]
    assert _readings(wslurm, batch, t0, rows) == 4           # 4 low readings over 30 min
    (st,) = _events("stall")
    assert st["stall"] == "gpu" and "GPU utilisation" in st["reason"]
    state = json.loads(watchdog.status_path(watchdog.STATE_JSON).read_text())
    assert "node7" not in state["node_stalls"]                  # a GPU stall counts no node


def test_no_progress_for_the_window_cancels_a_training(tmp_path, wslurm):
    batch = _chain(tmp_path)
    t0 = time.time()
    # smoke-train: update_min 0.95, so the window is PROGRESS_MIN_S (20 min).
    rows = [(1, 100, 60.0)] + [(2, 200, 60.0)] * 4
    assert _readings(wslurm, batch, t0, rows) == 4           # u2 from 10 to 40 min: 30 > 20
    (st,) = _events("stall")
    assert st["stall"] == "progress"
    state = json.loads(watchdog.status_path(watchdog.STATE_JSON).read_text())
    assert [s["kind"] for s in state["node_stalls"]["node7"]] == ["progress"]


@pytest.mark.parametrize("kind,frozen", [
    ("ictx-decode-pretrain", (5, 500)),      # frozen, but exempt by its kind
    ("ictx-train", (0, 0)),                  # (0, 0): exempt for any kind
])
def test_the_decode_pretraining_is_exempt_from_the_progress_rule(tmp_path, wslurm,
                                                               monkeypatch, kind, frozen):
    batch = _chain(tmp_path)
    monkeypatch.setattr(watchdog.Watchdog, "contract_kind", lambda self, rid: kind)
    rows = [(*frozen, 60.0)] * 6
    assert _readings(wslurm, batch, time.time(), rows) is None
    assert not _events("stall")


@pytest.mark.parametrize("per_s,stalls", [(40, True), (60, False)])
def test_throughput_under_half_the_kinds_rate_for_30_minutes_stalls(tmp_path, wslurm,
                                                                    monkeypatch, per_s, stalls):
    batch = _chain(tmp_path)
    monkeypatch.setattr(watchdog.Watchdog, "contract_kind", lambda self, rid: "ictx-train")
    # By kind and arena count; the kind alone, and a profile, give no rate here.
    store.atomic_write_json(watchdog.status_path(watchdog.RATES_JSON), {
        "kinds": {"ictx-train@10": 100.0, "ictx-train": 1000.0},
        "profiles": {"smoke-train": 1.0}})
    rows = [(k + 1, 1000 + per_s * 600 * k, 90.0) for k in range(4)]
    got = _readings(wslurm, batch, time.time(), rows, n_arenas=10)
    assert got == (3 if stalls else None)
    st = json.loads(watchdog.status_path(watchdog.STATUS_JSON).read_text())
    assert st["rates"] == {"ictx-train@10": 100.0, "ictx-train": 1000.0}
    if stalls:
        assert "under 0.5 of its kind's 100" in _events("stall")[0]["reason"]
    else:
        assert st["jobs"][0]["throughput"]["rate_key"] == "ictx-train@10"


@pytest.mark.parametrize("rates", [None, {"profiles": {"smoke-train": 1000.0}},
                                   {"kinds": {"iw-pretrain": 1000.0}}])
def test_no_rate_for_the_kind_no_throughput_rule(tmp_path, wslurm, monkeypatch, rates):
    batch = _chain(tmp_path)
    monkeypatch.setattr(watchdog.Watchdog, "contract_kind", lambda self, rid: "ictx-train")
    if rates is not None:            # the old shape (by profile), or another kind
        store.atomic_write_json(watchdog.status_path(watchdog.RATES_JSON), rates)
    rows = [(k + 1, 1000 + 10 * 600 * k, 90.0) for k in range(4)]
    assert _readings(wslurm, batch, time.time(), rows) is None
    assert not _events("stall")


# ---------------------------------------------------------------------------
# 3. Ended jobs
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("outcome,extra,chained,want", [
    ("link_done", {}, True, "none"),
    ("time_limit", {"note": "the resume point advanced"}, True, "none"),
    (launcher.BUSY, {"retired_rename_refused": 1}, True, "none"),
    ("link_done", {}, False, "resubmit"),          # the link's own submit failed
    (launcher.BUSY, {}, False, "resubmit"),        # RunBusy, and no job holds the run now
])
def test_the_launchers_own_chaining_is_never_duplicated(tmp_path, wslurm, outcome, extra,
                                                       chained, want):
    batch = _chain(tmp_path)
    _pass()
    _start_link(wslurm, "5001", batch)
    _resume_file()
    launcher.chain_event(RID, "link_end", job="5001", link=1, outcome=outcome, rc=0, **extra)
    if chained:
        launcher.submit_link(RID, launcher.read_batch(batch), 2, reason="the link's own",
                             after="5001", out=_quiet)
    wslurm.finish("5001")
    assert watchdog.decide_link_end(RID, "5001", state="COMPLETED", cancelled=None,
                                    live_link=False).action == want
    n = len(wslurm.sbatches())
    _pass()
    _pass()
    assert len(wslurm.sbatches()) == n + (want == "resubmit")
    assert len(_wd_submissions()) == (want == "resubmit")


def test_a_link_a_person_cancelled_reads_unclear_and_waits(tmp_path, wslurm):
    batch = _chain(tmp_path)
    _pass()
    _start_link(wslurm, "5001", batch)
    _resume_file()
    launcher.chain_event(RID, "link_end", job="5001", link=1, outcome="unclear", rc=-15,
                         status="running", sigterm=True)
    wslurm.finish("5001", "CANCELLED by 12345")
    for _ in range(3):
        _pass()
    assert len(wslurm.sbatches()) == 1
    (p,) = _events("person")
    assert p["job"] == "5001" and "a person cancelled the link" in p["reason"]
    assert store.read_manifest(RID)["status"] == "running"


# A person's decisions: pm stop (B7 round 16), a scancel without it, and a
# chain whose last link never started (pm launch refuses it, B7 round 17).

def _stop(rid: str = RID) -> int:
    """pm stop, through the launcher: it records the stop, then cancels the
    run's live links and marks a training killed (cause signal until the
    store has ``stopped``)."""
    return launcher.stop_run(rid, "test: a person stops it", out=_quiet, wait_s=5.0,
                             poll_s=0.01)


def _stop_record_only(rid: str = RID) -> None:
    """pm stop's record alone, as when its scancel failed, and for a
    training the chain event pm stop writes with it."""
    m = store.read_manifest(rid)
    launcher.stops_dir().mkdir(parents=True, exist_ok=True)
    store.atomic_write_json(launcher.stop_path(rid), {
        "run_id": rid, "shape": store.shape_of(m), "reason": "test: a person stops it",
        "by": "someone", "time": store.now_iso(), "status_at_stop": m["status"]})
    if store.shape_of(m) == "training":
        launcher.chain_event(rid, launcher.STOPPED, by="someone",
                             reason="test: a person stops it", status=m["status"])


@pytest.mark.parametrize("how", ["node_fail", "stall_cancel", "lifted", "node_fail_lifted"])
def test_a_stopped_training_is_never_resubmitted_whatever_its_end(tmp_path, wslurm, how):
    """node_fail: a link that ended on a node failure, then pm stop. stall_cancel:
    pm stop lands while the watchdog cancels a stalled link (the scancel
    reaches the job as pm stop runs), so the run is killed with cause signal
    after the watchdog's own stall cancel, a link of round 15 code that
    records no stopped outcome. lifted: a link that ended ``stopped`` whose
    stop a person lifted without a new link. node_fail_lifted: node_fail,
    then the stop lifted with no new link, so only the run's cause stopped
    says it was a person's decision. None is resubmitted or reported; each
    is logged."""
    batch = _chain(tmp_path)
    _pass()
    if how == "stall_cancel":
        _start_link(wslurm, "5001", batch, started_ago=40 * 60)
        _resume_file()
        _beat(paths.run_dir(RID), "5001", time.time() - 25 * 60)
        wslurm.on_cancel["5001"] = _stop
    else:
        _start_link(wslurm, "5001", batch)
        _resume_file()
    if how in ("node_fail", "node_fail_lifted"):
        wslurm.finish("5001", "NODE_FAIL")
        assert _stop() == 0
        if how == "node_fail_lifted":
            assert launcher.lift_stop(RID, "test: lifted, nothing resumed") is not None
    elif how == "lifted":
        _stop_record_only()
        launcher.chain_event(RID, "link_end", job="5001", link=1, outcome=launcher.STOPPED,
                             rc=3, note="stopped by a person (test)")
        launcher.set_stopped(RID, "killed", "stopped by a person (test)", launcher.stop_cause())
        wslurm.finish("5001", f"CANCELLED by {os.getuid()}")
        assert launcher.lift_stop(RID, "test: lifted, nothing resumed") is not None
    for _ in range(3):
        _pass()
    m = store.read_manifest(RID)
    assert m["status"] == "killed" and store.end_cause(m) == launcher.stop_cause()
    if how == "stall_cancel":
        assert ["scancel", "5001"] in wslurm.actions() and _events("cancel")
    assert not _wd_submissions() and len(wslurm.sbatches()) == 1
    assert not _events("person") and not (paths.run_dir(RID) / store.RESUME_MARK).exists()
    (info,) = [e for e in _events("info") if e.get("job") == "5001"]
    assert "a person's decision" in info["action"]
    assert ("lifted since" if how.endswith("lifted") else "a person stopped the run") in \
        info["reason"]


def test_a_link_that_ended_stopped_stays_a_persons_after_the_lift(tmp_path, wslurm,
                                                                 monkeypatch):
    """pm stop's scancel failed while link 1 was pending: the link started,
    read the stop and ended ``stopped`` before its trainer (run_link), so
    the run stays planned. A person lifts the stop with nothing resumed:
    only the link's outcome says it was their decision."""
    batch = _chain(tmp_path)
    _pass()
    _stop_record_only()
    assert _link(wslurm, monkeypatch, batch) == 3
    wslurm.finish("5001", "FAILED", exit_code="3:0")
    end = [e for e in launcher.chain_events(RID) if e["event"] == "link_end"][-1]
    assert end["outcome"] == launcher.STOPPED and store.read_manifest(RID)["status"] == "planned"
    assert launcher.lift_stop(RID, "test: lifted, nothing resumed") is not None
    for _ in range(3):
        _pass()
    assert not _events("person") and not _wd_submissions()
    (info,) = [e for e in _events("info") if e.get("job") == "5001"]
    assert "lifted since" in info["reason"] and "a person's decision" in info["action"]


def test_a_stopped_runs_links_are_neither_widened_nor_cancelled(tmp_path, wslurm):
    """pm stop's scancel failed: its pending link is not widened, and once it
    runs, a stalled heartbeat cancels nothing. status.json lists the stop."""
    batch = _chain(tmp_path)
    _set_overflow(batch, "smoke-train", ["pi_fiete", "mit_normal_gpu"])
    _pass()
    _stop_record_only()
    t = time.time()
    wslurm.set("5001", reason="Priority", submit=t - 3700, eligible=t - 3700)
    _pass()
    _pass()
    _start_link(wslurm, "5001", batch, started_ago=40 * 60)
    _beat(paths.run_dir(RID), "5001", time.time() - 25 * 60)
    _pass()
    _pass()
    assert not [a for a in wslurm.actions() if a[0] in ("scontrol", "scancel")]
    (info,) = [e for e in _events("info") if e.get("job") == "5001"]
    assert "a person stopped the run" in info["reason"]
    assert not _events("stall") and not _events("partitions")
    st = json.loads(watchdog.status_path(watchdog.STATUS_JSON).read_text())
    assert [(r["run_id"], r["reason"], r["shape"]) for r in st["stopped"]] == [
        (RID, "test: a person stops it", "training")]


def test_resubmit_reads_the_stop_under_the_lock(tmp_path, wslurm):
    """pm stop recorded after the pass decided to resubmit: the watchdog's
    own check under the lock stops it, before submit_link's refusal."""
    batch = _chain(tmp_path)
    _pass()
    _start_link(wslurm, "5001", batch)
    wslurm.finish("5001", "NODE_FAIL")
    _stop_record_only()
    w = _wd()
    w.book = watchdog.read_book()
    assert w.resubmit_link("5001", RID, "Slurm ended it with NODE_FAIL", resume=False) is True
    assert len(wslurm.sbatches()) == 1 and not _wd_submissions()
    (info,) = _events("info")
    assert "a person stopped the run" in info["reason"] and info["action"] == \
        "nothing resubmitted"
    assert not _events("note")


def test_stopped_protocol_runs_get_no_rerun_and_no_worker(tmp_path, ckpt, wslurm, monkeypatch):
    """Three protocol runs a person stopped: one a live worker holds, one in
    todo/ (pm stop sends it to done/ with outcome stopped) and one that
    failed on an infrastructure fault (a rerun case but for the stop). When
    the worker dies, its claim goes back to todo/ (the next worker sends it
    to done/), nothing is rerun and no worker replaces it."""
    ids = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0, 1, 2], name="B8-stop")
    assert _launch(tmp_path / "B8-stop.yaml", k=1)[0] == 0
    (wjob,) = [j for j, (n, _s) in wslurm.jobs.items() if n == "pm-worker-B8-stop-1"]
    _pass()
    wslurm.run(wjob, start=time.time() - 600, node="node9")
    d = launcher.claimed_dir(wjob)
    d.mkdir(parents=True)
    os.rename(launcher.todo_dir() / f"{ids[0]}.json", d / f"{ids[0]}.json")
    store.set_status(ids[0], "running", job=wjob)
    _beat(launcher.workers_dir() / wjob, wjob, time.time() - 30)
    _to_done(ids[2], "failed", "failed", "RuntimeError: CUDA error: uncorrectable ECC error "
             "encountered", "raised")
    for rid in ids:
        assert _stop(rid) == 0
    assert json.loads((launcher.done_dir() / f"{ids[1]}.json").read_text())["outcome"] == \
        launcher.STOPPED
    # ids[1]'s stop is lifted with no requeue: its outcome still reads stopped.
    assert launcher.lift_stop(ids[1], "test: lifted, not requeued") is not None
    called = []
    monkeypatch.setattr(launcher, "rerun", lambda *a, **k: called.append(a))
    # A rerun decided before the stop landed reads it too.
    w = _wd()
    w.rerun_protocol(ids[2], "it failed on an infrastructure fault (test)",
                     json.loads((launcher.done_dir() / f"{ids[2]}.json").read_text()))
    assert called == [] and "not planned again" in _events("info")[-1]["action"]
    _pass()
    wslurm.finish(wjob, "NODE_FAIL", gpus=1)
    _pass()
    _pass()
    assert called == [] and not _events("rerun") and not _events("replace")
    assert (launcher.todo_dir() / f"{ids[0]}.json").exists()
    (claims,) = _events("claims")
    assert ids[0] in claims["runs"] and "stopped runs among them" in claims["action"]
    assert "no runs of its tranche wait" in [e for e in _events("info")
                                             if e.get("job") == wjob][0]["action"]
    left = {e["run_id"] for e in _events("info") if "a person's decision" in e["action"]}
    assert left == {ids[1], ids[2]}
    assert not [e for e in _events("person") if e.get("run_id") in ids]


@pytest.mark.parametrize("state", ["CANCELLED by 12345", "NODE_FAIL", "COMPLETED"])
def test_a_scancel_without_pm_stop_waits_for_a_person(tmp_path, wslurm, state):
    """The launcher ends a link SIGTERMed before its time limit with no stop
    record ``unclear`` with ``wait_for: person`` (B7 round 16). Whatever
    Slurm's end state, the watchdog reports it once and submits nothing."""
    batch = _chain(tmp_path)
    _pass()
    _start_link(wslurm, "5001", batch)
    _resume_file()
    launcher.chain_event(RID, "link_end", job="5001", link=1, outcome="unclear", rc=-15,
                         status="running", sigterm=True, wait_for="person",
                         note="a scancel without pm stop (test)")
    wslurm.finish("5001", state)
    for _ in range(3):
        _pass()
    assert len(wslurm.sbatches()) == 1 and not _wd_submissions()
    (p,) = _events("person")
    assert p["job"] == "5001" and "a scancel without pm stop" in p["reason"]
    assert f"`pm launch B7-test --resume {RID}` continues it" in p["reason"]


def test_the_watchdogs_own_scancel_is_not_a_persons(tmp_path, wslurm):
    """The watchdog cancels a stalled link; the link records ``unclear`` with
    ``wait_for: person`` (no pm stop), as run_link does for any SIGTERM
    before the limit. The watchdog sent that scancel, so it resubmits."""
    batch = _chain(tmp_path)
    _pass()
    _start_link(wslurm, "5001", batch, started_ago=40 * 60)
    _resume_file()
    _beat(paths.run_dir(RID), "5001", time.time() - 25 * 60)
    wslurm.on_cancel["5001"] = lambda: launcher.chain_event(
        RID, "link_end", job="5001", link=1, outcome="unclear", rc=-15, status="running",
        sigterm=True, wait_for="person", note="a scancel without pm stop (test)")
    _pass()
    _pass()
    assert ["scancel", "5001"] in wslurm.actions()
    assert [e["job"] for e in _wd_submissions()] == ["5002"]
    assert not _events("person")


@pytest.mark.parametrize("state", ["NODE_FAIL", "CANCELLED by 12345", None])
def test_a_chain_whose_last_link_never_started_is_a_persons(tmp_path, wslurm, monkeypatch,
                                                             state):
    """Link 1 left Slurm without starting (cancelled while pending, or
    ended before run_link began): the chain's last event is its submitted
    and there is no link_start. pm launch refuses such a chain without
    --resume (B7 round 17); the watchdog reports it once and submits
    nothing, though a node failure would be resubmitted after a start."""
    monkeypatch.setattr(watchdog, "ACCT_WAIT_S", 0.0)
    _chain(tmp_path)
    _pass()
    if state is None:
        wslurm.jobs.pop("5001")                      # gone, and sacct does not know it
    else:
        wslurm.finish("5001", state)
    for _ in range(3):
        _pass()
    assert len(wslurm.sbatches()) == 1 and not _wd_submissions()
    (p,) = _events("person")
    assert p["job"] == "5001" and "never started" in p["reason"]
    assert f"`pm launch B7-test --resume {RID}` continues it" in p["reason"]
    assert store.read_manifest(RID)["status"] == "planned"


@pytest.mark.parametrize("state", ["BOOT_FAIL", "NODE_FAIL"])
def test_a_node_failure_before_link_start_waits_for_a_person(tmp_path, wslurm, state):
    """The reviewer's n1, kept as the coordinator decided (behaviour change
    (a)): link 2, chained by link 1, starts on a node that fails before
    run_link records its link_start. sacct names the infrastructure, yet the
    chain waits for a person, as pm launch refuses it without --resume."""
    batch = _chain(tmp_path)
    _pass()
    _start_link(wslurm, "5001", batch)
    _resume_file()
    launcher.chain_event(RID, "link_end", job="5001", link=1, outcome="link_done", rc=0)
    launcher.submit_link(RID, launcher.read_batch(batch), 2, reason="LINK_DONE",
                         after="5001", out=_quiet)
    wslurm.finish("5001")
    _pass()
    wslurm.run("5002", start=time.time() - 30)
    wslurm.finish("5002", state, elapsed=5)
    _pass()
    _pass()
    assert not _wd_submissions()
    (p,) = _events("person")
    assert p["job"] == "5002" and "never started" in p["reason"]


def _reported_never_started_once(job: str, passes: int = 5) -> None:
    """Over ``passes`` passes the watchdog submits nothing, tries no submit
    (no "submit failed" note), and reports ``job`` once as never started."""
    subs, notes, persons = len(_wd_submissions()), len(_events("note")), len(_events("person"))
    for _ in range(passes):
        _pass()
    assert len(_wd_submissions()) == subs and len(_events("note")) == notes
    (p,) = _events("person")[persons:]
    assert p["job"] == job and "never started" in p["reason"], p
    assert f"`pm launch B7-test --resume {RID}` continues it" in p["reason"]


def test_a_finish_request_after_the_submit_leaves_a_never_started_link_a_persons(
        tmp_path, wslurm, monkeypatch):
    """The review's f1 (B7 round 17's S2): link 1 ends LINK_DONE and chains
    job 5002; pm finish writes ``finish_requested`` while 5002 is pending;
    5002's node fails before run_link records its link_start. By the
    launcher's one rule (``last_link_unstarted``) 5002 never started,
    whatever follows its submit. Until part B the watchdog read the chain's
    last event, decided resubmit, which submit_link refuses, and after 3
    refusals reported "the resubmission failed 3 times" and went on trying
    each pass."""
    _finish_allowed(monkeypatch)
    batch = _chain(tmp_path)
    _pass()
    _start_link(wslurm, "5001", batch)
    _resume_file()
    launcher.chain_event(RID, "link_end", job="5001", link=1, outcome="link_done", rc=0)
    launcher.submit_link(RID, launcher.read_batch(batch), 2, reason="LINK_DONE",
                         after="5001", out=_quiet)
    wslurm.finish("5001")
    _pass()
    assert launcher.finish_run(RID, "enough (test)", out=_quiet) == 0
    assert launcher.chain_events(RID)[-1]["event"] == "finish_requested"
    wslurm.run("5002", start=time.time() - 30)
    wslurm.finish("5002", "NODE_FAIL", elapsed=5)
    assert launcher.unstarted_link(RID) == ("5002", "NODE_FAIL")
    _reported_never_started_once("5002")


def test_a_stop_lifted_after_the_submit_leaves_a_never_started_link_a_persons(
        tmp_path, wslurm):
    """pm stop while link 1 is pending: its node fails as the scancel
    arrives, so the link ends NODE_FAIL before its start, and the planned
    run stays planned. A person lifts the stop with nothing resumed. The
    chain's ``stopped``, ``scancel`` and ``stop_lifted`` follow the submit;
    the link never started, and a person hears of it once."""
    _chain(tmp_path)
    _pass()

    def node_fails():
        wslurm.run("5001", start=time.time() - 30)
        wslurm.finish("5001", "NODE_FAIL", elapsed=5)

    wslurm.on_cancel["5001"] = node_fails
    assert _stop() == 0
    assert launcher.lift_stop(RID, "test: lifted, nothing resumed") is not None
    assert [e["event"] for e in launcher.chain_events(RID)] == [
        "submitted", launcher.STOPPED, "scancel", "stop_lifted"]
    assert store.read_manifest(RID)["status"] == "planned"
    _reported_never_started_once("5001")


@pytest.mark.parametrize("between", ["finish_requested", "stop_lifted", "scancel"])
def test_never_started_reads_the_last_submit_whatever_follows_it(tmp_path, wslurm, between):
    """The launcher's one rule, through decide_link_end: each event its
    writer puts between a submit and the end (pm finish, launcher.lift_stop,
    pm stop's scancel) leaves the last submitted link unstarted, and its
    end goes to a person. A link_start of it, after any of them, starts it."""
    batch = _chain(tmp_path)
    fields = {"finish_requested": {"by": "jk", "reason": "enough", "status": "planned",
                                   "env_steps": None},
              "stop_lifted": {"by": "jk", "why": "pm launch --resume", "stopped_by": "jk",
                              "stopped_at": store.now_iso()},
              "scancel": {"job": "5001", "by": "jk", "ok": True}}[between]
    launcher.chain_event(RID, between, **fields)
    wslurm.finish("5001", "NODE_FAIL")
    assert watchdog.never_started(RID, "5001") and not watchdog.never_started(RID, "5000")
    d = watchdog.decide_link_end(RID, "5001", state="NODE_FAIL", cancelled=None,
                                 live_link=False)
    assert d.action == "person" and "never started" in d.why
    launcher.chain_event(RID, "link_start", job="5001", link=1, batch=batch)
    assert not watchdog.never_started(RID, "5001")
    assert watchdog.decide_link_end(RID, "5001", state="NODE_FAIL", cancelled=None,
                                    live_link=False).action == "resubmit"


def test_a_trainer_start_alone_starts_the_link(tmp_path, wslurm):
    """B7 round 19 item 8, as never_started's docstrings say: a link whose
    link_start line was torn but whose trainer_start is in the chain has
    started, so its node failure is judged as a started link's."""
    _chain(tmp_path)
    launcher.chain_event(RID, "trainer_start", job="5001", link=1, mode="fresh",
                         resume_at_start=launcher.resume_identity(RID))
    wslurm.finish("5001", "NODE_FAIL")
    assert not watchdog.never_started(RID, "5001")
    assert watchdog.decide_link_end(RID, "5001", state="NODE_FAIL", cancelled=None,
                                    live_link=False).action == "resubmit"


@pytest.mark.parametrize("sacct_answers", [True, False])
def test_the_watchdogs_own_stall_cancel_before_link_start_is_resubmitted(
        tmp_path, wslurm, monkeypatch, sacct_answers):
    """Round 17's S1 probe: link 1 runs in Slurm, but its script hangs before
    run_link writes link_start or a heartbeat. The watchdog cancels it for a
    stall, and its state file records that cancel. Its resubmit passes the
    job as ``own_cancel``, so submit_link lets that unstarted end through,
    and the ``submitted`` event records it. When the launcher's sacct cannot
    answer (round 18's N1), the submit goes through, and the event still
    names the cancel, with state None (B7 round 19 item 1); the watchdog's
    record is its state file either way. A
    person's cancel of the new link before it starts gets no such pass: it
    is reported once as never started."""
    if not sacct_answers:
        monkeypatch.setattr(launcher, "sacct_state", lambda job: None)
    _chain(tmp_path)
    _pass()
    wslurm.run("5001", start=time.time() - watchdog.HEARTBEAT_STALE_S - 600)
    _pass()                                # cancels 5001, then resubmits in the same pass
    assert ["scancel", "5001"] in wslurm.actions()
    state = json.loads(watchdog.status_path(watchdog.STATE_JSON).read_text())
    assert state["cancelled"]["5001"]["for"] == "stall"
    assert [e["event"] for e in launcher.chain_events(RID)] == ["submitted", "submitted"]
    for _ in range(2):
        _pass()
    (sub,) = _wd_submissions()
    assert sub["job"] == "5002" and "no heartbeat of its own" in sub["reason"]
    assert sub.get("own_cancel") == {"job": "5001",
                                     "state": "CANCELLED" if sacct_answers else None}
    assert not _events("note") and not _events("person")
    wslurm.finish("5002", "CANCELLED by 1234")
    _reported_never_started_once("5002")
    assert [e["job"] for e in _wd_submissions()] == ["5002"]


def test_resubmit_passes_own_cancel_only_for_its_own_stall_cancel(tmp_path, wslurm):
    """resubmit_link names a job as ``own_cancel`` only when the watchdog's
    state file records its own stall cancel of that job, never from sacct,
    where a person's scancel reads the same. Job 5001 ended CANCELLED before
    it started: with no record, or a record of a dependency cancel,
    submit_link refuses it; with a stall record it goes through, in a dry
    run too."""
    _chain(tmp_path)
    wslurm.finish("5001", "CANCELLED by 1234")
    w = _wd()
    assert w.resubmit_link("5001", RID, "test", resume=False) is False
    w.state["cancelled"]["5001"] = {"for": "dependency", "why": "test"}
    assert w.resubmit_link("5001", RID, "test", resume=False) is False
    assert [e["reason"].split("submit failed: ")[1][:60] for e in _events("note")] == [
        f"{RID}: its last link, job 5001, ended CANCELLED before"[:60]] * 2
    assert not _wd_submissions()
    dry = _wd(dry_run=True)
    dry.state["cancelled"]["5001"] = {"for": "stall", "why": "test"}
    assert dry.resubmit_link("5001", RID, "test", resume=False) is True
    assert not _wd_submissions() and "would submit link 1" in dry.events[-1]["action"]
    w.state["cancelled"]["5001"] = {"for": "stall", "why": "test"}
    assert w.resubmit_link("5001", RID, "test", resume=False) is True
    (sub,) = _wd_submissions()
    assert sub["own_cancel"] == {"job": "5001", "state": "CANCELLED"}


def test_the_fake_sacct_answers_what_its_o_asks(tmp_path, wslurm):
    """WatchSlurm's sacct prints the fields ``-o`` names, so the launcher's
    sacct_state reads a state and the tests see round 17's refusal of a
    chain whose last link ended before it started (unstarted_link)."""
    batch = _chain(tmp_path)
    assert launcher.sacct_state("5001") == "PENDING"
    assert launcher.unstarted_link(RID) is None
    wslurm.finish("5001", "CANCELLED by 12345")
    assert launcher.sacct_state("5001") == "CANCELLED"
    assert watchdog.acct_state(watchdog.sacct_records(["5001"])["5001"]) == "CANCELLED"
    assert launcher.unstarted_link(RID) == ("5001", "CANCELLED")
    with pytest.raises(launcher.LaunchError, match="ended CANCELLED before it started"):
        launcher.submit_link(RID, launcher.read_batch(batch), 1, reason="test", out=_quiet)
    # A job that started twice: -D lists both starts, without it only the newest.
    wslurm.add("6001", f"pm-{RID}", "RUNNING")
    wslurm.finish("6001", "NODE_FAIL")
    wslurm.add("6001", f"pm-{RID}", "RUNNING")
    wslurm.finish("6001", "COMPLETED")
    assert [r["State"] for r in watchdog.sacct_records(["6001"])["6001"]] == ["NODE_FAIL",
                                                                              "COMPLETED"]
    assert launcher.sacct_state("6001") == "COMPLETED"


# The events of B7 round 17: pm finish, moot stops and relabelled stops.

def _finish_allowed(monkeypatch) -> None:
    """pm finish of the fake trainer, on code git places after FINISH_SINCE."""
    monkeypatch.setattr(launcher, "FINISH_ENTRIES", launcher.FINISH_ENTRIES | {FAKE_TRAINER})
    monkeypatch.setattr(launcher, "code_has", lambda sha, since, repo=None: (True, "new code"))


def test_a_finish_request_is_neither_an_end_nor_a_stop(tmp_path, wslurm, monkeypatch):
    """pm finish on a running link records ``finish_requested`` in the chain
    and a request in the run, and no stop. The watchdog reads neither an end
    nor a stop in it: the link's node then fails before its trainer reads
    the request, and the run is resubmitted (its next link reads the request
    and ends the run complete)."""
    _finish_allowed(monkeypatch)
    batch = _chain(tmp_path)
    _pass()
    _start_link(wslurm, "5001", batch)
    _resume_file()
    _beat(paths.run_dir(RID), "5001", time.time() - 30)
    assert launcher.finish_run(RID, "enough (test)", out=_quiet) == 0
    assert launcher.chain_events(RID)[-1]["event"] == "finish_requested"
    _pass()
    assert not _events("info") and not _events("cancel") and not _events("person")
    wslurm.finish("5001", "NODE_FAIL")
    _pass()
    assert [e["job"] for e in _wd_submissions()] == ["5002"]
    assert not _events("person") and not _events("info")
    st = json.loads(watchdog.status_path(watchdog.STATUS_JSON).read_text())
    assert st["stopped"] == [] and store.finish_request(RID)["reason"] == "enough (test)"


def test_a_training_a_person_finished_needs_nothing(tmp_path, wslurm, monkeypatch):
    """Round 17's shapes, made by the launcher and the fake trainer: pm
    finish between links, then link 2 ends the run complete at once, outcome
    training_done with the finish. The watchdog submits, cancels and
    reports nothing, and logs no stop."""
    _finish_allowed(monkeypatch)
    batch = _chain(tmp_path, extra=["--updates", "6"])
    _pass()
    assert _link(wslurm, monkeypatch, batch) == 0            # u1-u2, LINK_DONE: job 5002 next
    wslurm.finish("5001")
    assert launcher.finish_run(RID, "flat at 2 updates (test)", out=_quiet) == 0
    _pass()
    assert _link(wslurm, monkeypatch, batch) == 0
    wslurm.finish("5002")
    end = [e for e in launcher.chain_events(RID) if e["event"] == "link_end"][-1]
    assert end["job"] == "5002" and end["outcome"] == "training_done"
    assert end["finish"]["reason"] == "flat at 2 updates (test)"
    assert store.read_manifest(RID)["finish"]["reason"] == "flat at 2 updates (test)"
    _pass()
    _pass()
    assert watchdog.decide_link_end(RID, "5002", state="COMPLETED", cancelled=None,
                                    live_link=False).action == "none"
    assert len(wslurm.sbatches()) == 2 and not _wd_submissions()
    assert not [a for a in wslurm.actions() if a[0] != "sbatch"]
    assert not _events("person") and not _events("info")


def test_a_stop_lifted_as_moot_is_no_stop(tmp_path, wslurm, monkeypatch):
    """A person's stop recorded as the training's last link ended complete:
    status.json lists it until pm launch finds the run complete and lifts
    the stop as moot (B7 round 17 item 7: stops/lifted/ with "moot": true,
    a stop_lifted chain event). Then no stop is listed, and the watchdog
    reports, logs and submits nothing for the run."""
    tp = _tranche(tmp_path, [_training()])
    assert launcher.plan(tp, out=_quiet) == 0 and _launch(tp)[0] == 0
    batch = _only_batch()
    _pass()
    assert _link(wslurm, monkeypatch, batch) == 0            # u1-u2, LINK_DONE
    wslurm.finish("5001")
    assert _link(wslurm, monkeypatch, batch) == 0            # u3-u4, TRAINING_DONE
    wslurm.finish("5002")
    _stop_record_only()
    _pass()
    st = json.loads(watchdog.status_path(watchdog.STATUS_JSON).read_text())
    assert [r["run_id"] for r in st["stopped"]] == [RID]
    assert _launch(tp)[0] == 0
    assert launcher.person_stop(RID) is None
    (lifted,) = (launcher.stops_dir() / "lifted").glob(f"{RID}.*.json")
    assert json.loads(lifted.read_text())["lifted"]["moot"] is True
    assert [e for e in launcher.chain_events(RID) if e["event"] == "stop_lifted"][-1]["moot"]
    _pass()
    _pass()
    st = json.loads(watchdog.status_path(watchdog.STATUS_JSON).read_text())
    assert st["stopped"] == [] and watchdog.stopped(RID) is None
    assert not _events("person") and not _events("info") and not _wd_submissions()


def test_a_signal_end_relabelled_as_a_stop_is_a_persons_decision(tmp_path, wslurm):
    """B7 round 17 item 10's shape for a training: the trainer caught pm
    stop's SIGTERM and recorded killed, cause signal, and its link died
    before recording its end; pm stop relabelled the end stopped
    (store.relabel_stopped, a stop_relabeled history entry). Once the stop is
    lifted with nothing resumed, the run is a person's decision: no report,
    no resume, logged once."""
    batch = _chain(tmp_path)
    _pass()
    _start_link(wslurm, "5001", batch)
    _resume_file()
    wslurm.on_cancel["5001"] = lambda: store.set_status(
        RID, "killed", reason="signal 15 (a trainer that caught it)", cause="signal")
    assert _stop() == 0
    m = store.read_manifest(RID)
    assert store.end_cause(m) == launcher.STOPPED and "stop_relabeled" in m["history"][-1]
    assert launcher.lift_stop(RID, "test: lifted, nothing resumed") is not None
    for _ in range(3):
        _pass()
    assert not _events("person") and not _wd_submissions()
    assert not (paths.run_dir(RID) / store.RESUME_MARK).exists()
    (info,) = [e for e in _events("info") if e.get("job") == "5001"]
    assert "lifted since" in info["reason"] and "a person's decision" in info["action"]


def test_a_link_resumed_after_a_stop_is_judged_as_any_other(tmp_path, wslurm, monkeypatch):
    """pm launch --resume lifts the stop of a training killed by it and
    records its resume mark; the run stays killed, cause stopped, until a
    trainer starts. The link it submitted is from after the stop's end, so
    a node failure after its link_start, before its trainer started, is
    resubmitted on that mark, not left as the person's stop."""
    tp = _tranche(tmp_path, [_training()])
    assert launcher.plan(tp, out=_quiet) == 0 and _launch(tp)[0] == 0
    batch = _only_batch()
    _pass()
    _start_link(wslurm, "5001", batch)
    _resume_file()
    wslurm.finish("5001", "NODE_FAIL")
    assert _stop() == 0
    _pass()
    assert _launch(tp, resume=[RID])[0] == 0
    assert launcher.person_stop(RID) is None
    (job2,) = [j for j, (_n, st) in wslurm.jobs.items() if st == "PENDING"]
    wslurm.run(job2, start=time.time() - 60)
    launcher.chain_event(RID, "link_start", job=job2, link=2, batch=batch)
    wslurm.finish(job2, "NODE_FAIL")
    m = store.read_manifest(RID)
    assert m["status"] == "killed" and store.end_cause(m) == launcher.STOPPED
    assert watchdog.decide_link_end(RID, job2, state="NODE_FAIL", cancelled=None,
                                    live_link=False).action == "resume"
    # Link 1 is from before the stop, whatever was submitted since.
    assert watchdog.decide_link_end(RID, "5001", state="NODE_FAIL", cancelled=None,
                                    live_link=False).action == "stopped"
    _pass()
    (sub,) = _wd_submissions()
    assert sub["job"] != job2 and not _events("person")


def _lose_chain_events(monkeypatch, *names: str) -> None:
    """launcher.chain_event raises OSError (a full disk) for these events."""
    real = launcher.chain_event

    def lost(rid, event, **kw):
        if event in names:
            raise OSError(28, "No space left on device")
        return real(rid, event, **kw)

    monkeypatch.setattr(launcher, "chain_event", lost)


def _stopped_after_a_node_fail(tmp_path, wslurm, monkeypatch, *, lose_stop: bool):
    """Link 5001 starts and its node fails; then pm stop, whose chain event
    is lost when ``lose_stop`` (the first pm stop raises after writing its
    record, and a second keeps the record and writes no event). Returns the
    tranche and the batch."""
    tp = _tranche(tmp_path, [_training()])
    assert launcher.plan(tp, out=_quiet) == 0 and _launch(tp)[0] == 0
    batch = _only_batch()
    _pass()
    _start_link(wslurm, "5001", batch)
    _resume_file()
    wslurm.finish("5001", "NODE_FAIL")
    if lose_stop:
        with pytest.MonkeyPatch.context() as mp:
            _lose_chain_events(mp, launcher.STOPPED)
            with pytest.raises(OSError):
                _stop()
    assert _stop() == 0
    m = store.read_manifest(RID)
    assert m["status"] == "killed" and store.end_cause(m) == launcher.STOPPED
    stops = [e for e in launcher.chain_events(RID) if e["event"] == launcher.STOPPED]
    assert len(stops) == (0 if lose_stop else 1)
    return tp, batch


def test_a_stop_whose_chain_event_was_lost_is_anchored_on_its_lift(tmp_path, wslurm,
                                                                    monkeypatch):
    """The reviewer's f3: pm stop's chain event is lost, so the chain has no
    ``stopped`` event. pm launch --resume lifts the stop (a ``stop_lifted``
    event) and submits link 2, whose node fails after its link_start,
    before its trainer. The lift anchors the chain: link 2 is resumed on its
    mark, not left silently as the stop's, and link 1 stays the stop's."""
    tp, batch = _stopped_after_a_node_fail(tmp_path, wslurm, monkeypatch, lose_stop=True)
    _pass()
    assert _launch(tp, resume=[RID])[0] == 0
    (job2,) = [j for j, (_n, st) in wslurm.jobs.items() if st == "PENDING"]
    wslurm.run(job2, start=time.time() - 60)
    launcher.chain_event(RID, "link_start", job=job2, link=2, batch=batch)
    wslurm.finish(job2, "NODE_FAIL")
    assert watchdog.decide_link_end(RID, job2, state="NODE_FAIL", cancelled=None,
                                    live_link=False).action == "resume"
    assert watchdog.decide_link_end(RID, "5001", state="NODE_FAIL", cancelled=None,
                                    live_link=False).action == "stopped"
    _pass()
    (sub,) = _wd_submissions()
    assert sub["job"] != job2 and not _events("person")


def test_a_stopped_training_whose_chain_lost_both_stop_events_goes_to_a_person(
        tmp_path, wslurm, monkeypatch):
    """f3 with the lift's chain event lost too: pm launch --resume moved the
    record to stops/lifted/, then its chain_event(stop_lifted) raised, so
    nothing was submitted. The run is killed with cause stopped, with no
    stop record, and its chain has neither event, so the watchdog cannot
    tell the stop's link from a resumed one: a person hears of it once, and
    nothing is submitted. Another live link of the run still comes first."""
    _stopped_after_a_node_fail(tmp_path, wslurm, monkeypatch, lose_stop=True)
    with pytest.MonkeyPatch.context() as mp:
        _lose_chain_events(mp, "stop_lifted")
        with pytest.raises(OSError):
            launcher.lift_stop(RID, "pm launch --resume")
    assert launcher.person_stop(RID) is None
    assert not [e for e in launcher.chain_events(RID) if e["event"] in watchdog.STOP_MARKS]
    assert watchdog.decide_link_end(RID, "5001", state="NODE_FAIL", cancelled=None,
                                    live_link=True).action == "none"
    for _ in range(3):
        _pass()
    assert not _wd_submissions()
    (p,) = _events("person")
    assert p["job"] == "5001" and "neither pm stop's `stopped` event nor a `stop_lifted`" \
        in p["reason"]
    assert "`pm launch B7-test --resume " + RID + "` continues it" in p["reason"]


def test_a_second_stop_after_a_resume_is_the_stop_of_the_resumed_link(tmp_path, wslurm,
                                                                      monkeypatch):
    """The reviewer's c1: stop, --resume (link 2 submitted after the first
    stop's events), a second pm stop while link 2 runs, then a lift with
    nothing resumed. Link 2's end is the second stop's: the chain's last
    stop event decides, not its first."""
    tp, batch = _stopped_after_a_node_fail(tmp_path, wslurm, monkeypatch, lose_stop=False)
    _pass()
    assert _launch(tp, resume=[RID])[0] == 0
    (job2,) = [j for j, (_n, st) in wslurm.jobs.items() if st == "PENDING"]
    wslurm.run(job2, start=time.time() - 60)
    launcher.chain_event(RID, "link_start", job=job2, link=2, batch=batch)
    assert _stop() == 0
    m = store.read_manifest(RID)
    assert m["status"] == "killed" and store.end_cause(m) == launcher.STOPPED
    events = launcher.chain_events(RID)
    assert len([e for e in events if e["event"] == launcher.STOPPED]) == 2
    assert launcher.lift_stop(RID, "test: lifted, nothing resumed") is not None
    for _ in range(2):
        _pass()
    assert not _wd_submissions() and not _events("person")
    (info,) = [e for e in _events("info") if e.get("job") == job2]
    assert "a person's decision" in info["action"]


def test_a_runaway_accounting_record_is_reported_once(tmp_path, wslurm):
    """The reviewer's n4: sacct calls job 5001 RUNNING after it left squeue.
    Nothing is decided while it does; ACCT_WAIT_S after it left squeue a
    person hears of it once."""
    batch = _chain(tmp_path)
    _pass()
    _start_link(wslurm, "5001", batch)
    _resume_file()
    wslurm.finish("5001", "RUNNING")
    t0 = time.time()
    for k in range(5):
        _pass(clock=lambda k=k: t0 + 3600 * k)
    assert not _wd_submissions()
    (p,) = _events("person")
    assert p["job"] == "5001" and "sacct calls job 5001 RUNNING" in p["reason"]
    assert "60 min after it left squeue" in p["reason"]


def test_a_resubmitted_link_gets_the_exclude_list_in_the_same_pass(tmp_path, wslurm):
    """The reviewer's n5: submit_link takes no exclude list, so the watchdog
    gives the new link's job the listed nodes with scontrol in the pass that
    submits it, and lifts them with the rest when the list drops them."""
    batch = _chain(tmp_path)
    _pass()
    store.atomic_write_json(watchdog.status_path(watchdog.EXCLUDE_JSON),
                            {"nodes": {"node7": {"by": "a person"}}})
    _start_link(wslurm, "5001", batch)
    _resume_file()
    wslurm.finish("5001", "NODE_FAIL")
    _pass()
    assert [e["job"] for e in _wd_submissions()] == ["5002"]
    assert ["scontrol", "update", "JobId=5002", "ExcNodeList=node7"] in wslurm.actions()
    state = json.loads(watchdog.status_path(watchdog.STATE_JSON).read_text())
    assert state["exc_applied"]["5002"] == ["node7"]
    _pass()
    assert len([a for a in wslurm.actions() if a[0] == "scontrol"]) == 1
    store.atomic_write_json(watchdog.status_path(watchdog.EXCLUDE_JSON), {"nodes": {}})
    _pass()
    assert ["scontrol", "update", "JobId=5002", "ExcNodeList="] in wslurm.actions()


def test_a_submit_that_keeps_failing_goes_to_a_person_once(tmp_path, wslurm, monkeypatch):
    """submit_link refuses the resubmission at every pass: the watchdog keeps
    trying, and after SUBMIT_FAIL_PASSES passes a person hears of it once."""
    batch = _chain(tmp_path)
    _pass()
    _start_link(wslurm, "5001", batch)
    _resume_file()
    wslurm.finish("5001", "NODE_FAIL")

    def refuses(*a, **k):
        raise launcher.LaunchError("the batch's snapshot is gone (test)")

    monkeypatch.setattr(launcher, "submit_link", refuses)
    for _ in range(2):
        _pass()
    assert not _events("person") and len(_events("note")) == 2
    for _ in range(3):
        _pass()
    (p,) = _events("person")
    assert p["job"] == "5001" and "failed 3 times" in p["reason"]
    assert "snapshot is gone" in p["reason"] and len(_events("note")) == 5


def test_a_successful_submit_resets_the_failure_count(tmp_path, wslurm, monkeypatch):
    """Two refused resubmissions, then one that goes through: the count
    starts again, so the next link's two refusals reach no person."""
    batch = _chain(tmp_path)
    _pass()
    _start_link(wslurm, "5001", batch)
    _resume_file()
    wslurm.finish("5001", "NODE_FAIL")
    real, refuse = launcher.submit_link, [True]

    def submit(*a, **k):
        if refuse[0]:
            raise launcher.LaunchError("sbatch timed out (test)")
        return real(*a, **k)

    monkeypatch.setattr(launcher, "submit_link", submit)
    _pass()
    _pass()
    assert watchdog._read_json(watchdog.status_path(watchdog.STATE_JSON), {})[
        "submit_fail"][RID]["n"] == 2
    refuse[0] = False
    _pass()
    assert [e["job"] for e in _wd_submissions()] == ["5002"]
    assert RID not in watchdog._read_json(watchdog.status_path(watchdog.STATE_JSON),
                                          {})["submit_fail"]
    refuse[0] = True
    _start_link(wslurm, "5002", batch)
    _resume_file(2)
    wslurm.finish("5002", "NODE_FAIL")
    _pass()
    _pass()
    assert len(_events("note")) == 4 and not _events("person")


def test_a_node_failure_is_resubmitted_at_most_twice_without_progress(tmp_path, wslurm):
    batch = _chain(tmp_path)
    _pass()
    for job in ("5001", "5002", "5003"):
        _start_link(wslurm, job, batch)
        wslurm.finish(job, "NODE_FAIL")
        _pass()
    assert [e["job"] for e in _wd_submissions()] == ["5002", "5003"]
    (p,) = _events("person")
    assert p["job"] == "5003" and "resubmitted it 2 times" in p["reason"]
    assert len(wslurm.sbatches()) == 3


def test_a_hold_added_after_launch_leaves_the_watchdog_watching(tmp_path, ckpt, wslurm,
                                                                monkeypatch):
    """B7 round 19 item 11: a tranche's ``hold`` stops pm plan and pm launch
    only. The watchdog reads no tranche YAML (its one tranche read is
    queue/tranches/NAME.json, for a job's thread), so it goes on with runs
    launched before the hold: it resubmits a training's link after a node
    failure, and replaces a worker that died while runs of its tranche
    wait."""
    batch = _chain(tmp_path)
    (pid,) = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0], name="B8-held")
    assert _launch(tmp_path / "B8-held.yaml", k=1)[0] == 0
    committed = tmp_path / "committed"
    committed.mkdir()
    monkeypatch.setattr(launcher, "COMMITTED_TRANCHES", committed)
    for name in ("B7-test", "B8-held"):
        tp = tmp_path / f"{name}.yaml"
        tp.write_text(tp.read_text() + "hold: waits for a person (test)\n")
        (committed / tp.name).write_text(tp.read_text())
        for arg in (tp, name):
            with pytest.raises(launcher.LaunchError, match=f"tranche {name} is held"):
                _launch(arg, dry_run=True)
    (wjob,) = [j for j, (n, _s) in wslurm.jobs.items() if n == "pm-worker-B8-held-1"]
    _pass()
    _start_link(wslurm, "5001", batch)
    wslurm.run(wjob, start=time.time() - 600, node="node9")
    d = launcher.claimed_dir(wjob)
    d.mkdir(parents=True)
    os.rename(launcher.todo_dir() / f"{pid}.json", d / f"{pid}.json")
    store.set_status(pid, "running", job=wjob)
    _beat(launcher.workers_dir() / wjob, wjob, time.time() - 30)
    _pass()
    wslurm.finish("5001", "NODE_FAIL")
    wslurm.finish(wjob, "NODE_FAIL", gpus=1)
    _pass()
    (sub,) = _wd_submissions()
    assert sub["link"] == 2 and "NODE_FAIL" in sub["reason"]
    (rep,) = _events("replace")
    assert rep["job"] == wjob and rep["tranche"] == "B8-held"
    names = [a for args, _script in wslurm.sbatches() for a in args
             if a.startswith("--job-name=")]
    assert names[-2:] in ([f"--job-name=pm-{RID}", "--job-name=pm-worker-B8-held-2"],
                          ["--job-name=pm-worker-B8-held-2", f"--job-name=pm-{RID}"])


def test_resubmissions_count_from_the_last_progress(monkeypatch):
    wd = watchdog.REASON_PREFIX + "x"
    ev = [{"event": "submitted", "reason": "LINK_DONE"},
          {"event": "trainer_start", "resume_at_start": "A"},
          {"event": "submitted", "reason": wd},
          {"event": "trainer_start", "resume_at_start": "A"},
          {"event": "submitted", "reason": wd}]
    monkeypatch.setattr(launcher, "resume_identity", lambda rid: "A")
    assert watchdog.resubmits_without_progress(RID, ev) == 2
    monkeypatch.setattr(launcher, "resume_identity", lambda rid: "B")
    assert watchdog.resubmits_without_progress(
        RID, ev[:3] + [{"event": "trainer_start", "resume_at_start": "B"}] + ev[4:]) == 1
    monkeypatch.setattr(launcher, "resume_identity", lambda rid: "A")
    assert watchdog.resubmits_without_progress(
        RID, ev + [{"event": "link_end", "outcome": "link_done"}]) == 0
    monkeypatch.setattr(launcher, "resume_identity", lambda rid: "C")   # advanced since
    assert watchdog.resubmits_without_progress(RID, ev) == 0


def test_a_training_failed_on_infrastructure_resumes_within_the_store_limit(tmp_path, wslurm,
                                                                           monkeypatch):
    batch = _chain(tmp_path)
    _pass()
    _start_link(wslurm, "5001", batch)
    _resume_file()
    store.set_status(RID, "failed", reason="OutOfMemoryError: CUDA out of memory. Tried to "
                     "allocate 2.00 GiB", cause="raised")
    launcher.chain_event(RID, "link_end", job="5001", link=1, outcome="code_error", rc=1,
                         status="failed")
    wslurm.finish("5001", "FAILED", exit_code="1:0")
    _pass()
    mark = json.loads((paths.run_dir(RID) / store.RESUME_MARK).read_text())
    assert mark["reason"].startswith(watchdog.REASON_PREFIX) and "beyond_limit" not in mark
    assert "out of memory" in mark["reason"]
    assert [e["job"] for e in _wd_submissions()] == ["5002"]
    assert "recorded pm resume" in _events("resubmit")[0]["action"]


def test_a_training_at_the_store_limit_is_left_for_a_person(tmp_path, wslurm, monkeypatch):
    monkeypatch.setattr(store, "RESUBMIT_LIMIT", 0)
    batch = _chain(tmp_path)
    _pass()
    _start_link(wslurm, "5001", batch)
    _resume_file()
    store.set_status(RID, "failed", reason="RuntimeError: CUDA error: uncorrectable ECC error "
                     "encountered", cause="raised")
    wslurm.finish("5001", "FAILED", exit_code="1:0")
    before = store.manifest_path(RID).read_bytes()
    _pass()
    assert len(wslurm.sbatches()) == 1
    assert not (paths.run_dir(RID) / store.RESUME_MARK).exists()
    assert store.manifest_path(RID).read_bytes() == before
    (p,) = _events("person")
    assert "the store refused pm resume" in p["action"] and "RESUBMIT_LIMIT" in p["reason"]


@pytest.mark.parametrize("reason,resume_file", [
    ("ValueError: the arena stream has 9 arenas, not 10", True),
    ("OutOfMemoryError: CUDA out of memory", False),           # a config that never ran
])
def test_a_code_error_is_reported_and_never_resubmitted(tmp_path, wslurm, reason, resume_file):
    batch = _chain(tmp_path)
    _pass()
    _start_link(wslurm, "5001", batch)
    if resume_file:
        _resume_file()
    store.set_status(RID, "failed", reason=reason, cause="raised")
    wslurm.finish("5001", "FAILED", exit_code="1:0")
    before = store.manifest_path(RID).read_bytes()
    _pass()
    _pass()
    assert len(wslurm.sbatches()) == 1
    assert store.manifest_path(RID).read_bytes() == before
    (p,) = _events("person")
    assert p["reason"].startswith("code error, reported")
    st = json.loads(watchdog.status_path(watchdog.STATUS_JSON).read_text())
    assert st["needs_person"] == []                     # this pass reported nothing new
    assert [r["reason"] for r in st["recent_person_reports"]] == [p["reason"]]


def test_a_link_that_died_after_its_trainer_ended_marks_nothing(tmp_path, wslurm):
    batch = _chain(tmp_path)
    _pass()
    _start_link(wslurm, "5001", batch)
    _resume_file()
    _beat(paths.run_dir(RID), "5001", time.time() - 60, state="link_done", update=2)
    log = launcher.slurm_log("5001")
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("LINK_DONE u=2\nTraceback (most recent call last):\n  File \"l.py\", "
                   "line 9, in run_link\nKeyError: 'batch'\n")
    wslurm.finish("5001", "FAILED", exit_code="1:0")
    before = store.manifest_path(RID).read_bytes()
    _pass()
    assert store.manifest_path(RID).read_bytes() == before
    assert len(wslurm.sbatches()) == 1
    (p,) = _events("person")
    assert "the trainer ended its link (link_done)" in p["reason"]


def test_a_trainer_that_died_before_recording_its_end_is_marked_failed(tmp_path, wslurm):
    batch = _chain(tmp_path)
    _pass()
    wslurm.run("5001", start=time.time() - 60)
    launcher.chain_event(RID, "link_start", job="5001", link=1, batch=batch)
    launcher.chain_event(RID, "trainer_start", job="5001", link=1, mode="fresh",
                         resume_at_start=None)
    log = launcher.slurm_log("5001")
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("pm link 1 of ...\nTraceback (most recent call last):\n  File \"t.py\", "
                   "line 3, in <module>\n    main()\nValueError: --arena_stream names no file\n")
    launcher.chain_event(RID, "link_end", job="5001", link=1, outcome="unclear", rc=1,
                         status="planned")
    wslurm.finish("5001", "FAILED", exit_code="1:0")
    _pass()
    m = store.read_manifest(RID)
    assert m["status"] == "failed" and store.end_cause(m) == "raised"
    assert "ValueError: --arena_stream names no file" in m["reason"]
    assert len(wslurm.sbatches()) == 1
    assert [e["event"] for e in _events()] == ["code_error", "person"]


def test_a_time_limit_is_resubmitted_only_after_progress(tmp_path, wslurm):
    batch = _chain(tmp_path)
    _pass()
    # Link 1: the launcher recorded no progress at its time limit.
    _start_link(wslurm, "5001", batch)
    launcher.chain_event(RID, "link_end", job="5001", link=1, outcome="unclear", rc=-15,
                         status="running", sigterm=True,
                         note="Slurm ended the link at its time limit and the resume point "
                              "did not advance during the link; a person or the watchdog "
                              "decides")
    wslurm.finish("5001", "TIMEOUT")
    _pass()
    assert len(wslurm.sbatches()) == 1 and len(_events("person")) == 1
    # Link 2, by hand: killed at its limit before it could record its end,
    # after the resume point advanced.
    wslurm.add("5100", f"pm-{RID}")
    launcher.chain_event(RID, "submitted", job="5100", link=2, batch=batch, reason="by hand")
    _start_link(wslurm, "5100", batch)
    _resume_file(update=2)
    wslurm.finish("5100", "TIMEOUT")
    _pass()
    assert [e["job"] for e in _wd_submissions()] == ["5002"]


@pytest.mark.parametrize("cause,reason", [
    ("parent_retired", "ParentRetired: (test)"),
    ("refused", "GPUMemoryError: CUDA out of memory, the width needs 66 GB (test)"),
])
def test_parent_and_refused_ends_wait(tmp_path, wslurm, cause, reason):
    batch = _chain(tmp_path)
    _pass()
    _start_link(wslurm, "5001", batch)
    _resume_file()
    store.set_status(RID, "failed", reason=reason, cause=cause)
    wslurm.finish("5001", "FAILED", exit_code="1:0")
    _pass()
    _pass()
    assert len(wslurm.sbatches()) == 1
    assert not (paths.run_dir(RID) / store.RESUME_MARK).exists()
    (p,) = _events("person")
    assert f"cause {cause}" in p["reason"]


def test_a_refused_start_waits_for_a_person(tmp_path, wslurm):
    batch = _chain(tmp_path)
    _pass()
    wslurm.run("5001", start=time.time() - 60)
    launcher.chain_event(RID, "link_start", job="5001", link=1, batch=batch)
    launcher.chain_event(RID, "link_end", job="5001", link=1, outcome="refused", rc=5,
                         note="the run ran code abc; this link's batch is def")
    wslurm.finish("5001", "FAILED", exit_code="5:0")
    _pass()
    _pass()
    assert len(wslurm.sbatches()) == 1
    (p,) = _events("person")
    assert "refused to start" in p["reason"] and "ran code abc" in p["reason"]


def test_a_live_link_of_the_run_leaves_any_end_alone(tmp_path, wslurm):
    batch = _chain(tmp_path)
    _pass()
    _start_link(wslurm, "5001", batch)
    _resume_file()
    wslurm.finish("5001", "NODE_FAIL")
    stall = {"for": "stall", "why": "its heartbeat is 25 min old"}
    dec = watchdog.decide_link_end
    assert dec(RID, "5001", state="NODE_FAIL", cancelled=None, live_link=True).action == "none"
    assert dec(RID, "5001", state="NODE_FAIL", cancelled=None,
               live_link=False).action == "resubmit"
    assert dec(RID, "5001", state="CANCELLED", cancelled=stall, live_link=True).action == "none"
    store.set_status(RID, "killed", reason="SIGTERM (test)", cause="signal")
    assert dec(RID, "5001", state="CANCELLED", cancelled=stall, live_link=True).action == "none"
    assert dec(RID, "5001", state="CANCELLED", cancelled=stall,
               live_link=False).action == "resume"


def test_resubmit_reads_squeue_again_under_the_lock(tmp_path, wslurm):
    """The pass read squeue before; by the time it holds the launch lock, a
    link of the run (a person's, here) is pending: nothing is submitted."""
    batch = _chain(tmp_path)
    _pass()
    _start_link(wslurm, "5001", batch)
    wslurm.finish("5001", "NODE_FAIL")
    wslurm.add("5100", f"pm-{RID}")
    w = _wd()
    w.book = watchdog.read_book()
    assert w.resubmit_link("5001", RID, "Slurm ended it with NODE_FAIL", resume=False) is True
    assert len(wslurm.sbatches()) == 1 and not _wd_submissions()
    assert "live link ['5100']" in "\n".join(w.lines)


def test_a_time_limit_with_no_recorded_end_and_no_progress_waits(tmp_path, wslurm):
    batch = _chain(tmp_path)
    _pass()
    _resume_file(update=2)
    _start_link(wslurm, "5001", batch)        # its trainer started from that resume file
    wslurm.finish("5001", "TIMEOUT")
    _pass()
    _pass()
    assert len(wslurm.sbatches()) == 1 and not _wd_submissions()
    (p,) = _events("person")
    assert "resume point did not advance" in p["reason"]


@pytest.mark.parametrize("state", ["CANCELLED by 12345", "FAILED", "COMPLETED"])
def test_a_training_a_person_killed_is_never_resumed(tmp_path, wslurm, state):
    """Neither the watchdog nor a node failure ended it: a person's SIGINT to
    the trainer, say. It waits for that person."""
    batch = _chain(tmp_path)
    _pass()
    _start_link(wslurm, "5001", batch)
    _resume_file()
    store.set_status(RID, "killed", reason="KeyboardInterrupt: a person's SIGINT (test)",
                     cause="signal")
    launcher.chain_event(RID, "link_end", job="5001", link=1, outcome="unclear", rc=-2,
                         status="killed")
    wslurm.finish("5001", state)
    _pass()
    _pass()
    assert len(wslurm.sbatches()) == 1 and not _wd_submissions()
    assert not (paths.run_dir(RID) / store.RESUME_MARK).exists()
    assert store.read_manifest(RID)["status"] == "killed"
    (p,) = _events("person")
    assert "it was killed" in p["reason"]


def test_a_launcher_crash_before_the_trainer_marks_nothing(tmp_path, wslurm):
    """Link 2's job dies in run_link before it starts the trainer (no
    trainer_start for job 5002; its log ends in a launcher traceback). The
    run is still running from link 1: the watchdog reports it and leaves the
    training alone (the reviewer's probe)."""
    batch = _chain(tmp_path)
    _pass()
    _start_link(wslurm, "5001", batch)
    _resume_file()
    launcher.chain_event(RID, "link_end", job="5001", link=1, outcome="link_done", rc=0)
    launcher.submit_link(RID, launcher.read_batch(batch), 2, reason="LINK_DONE",
                         after="5001", out=_quiet)
    wslurm.finish("5001")
    _pass()
    wslurm.run("5002", start=time.time() - 60)
    launcher.chain_event(RID, "link_start", job="5002", link=2, batch=batch)
    log = launcher.slurm_log("5002")
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("Traceback (most recent call last):\n  File \"x\", line 1, in <module>\n"
                   "PermissionError: [Errno 13] Permission denied: '/some/queue/file'\n")
    wslurm.finish("5002", "FAILED", exit_code="1:0")
    before = store.manifest_path(RID).read_bytes()
    _pass()
    assert store.manifest_path(RID).read_bytes() == before
    assert store.read_manifest(RID)["status"] == "running"
    assert not _events("code_error")
    (p,) = _events("person")
    assert "before it started the trainer" in p["reason"] and "PermissionError" in p["reason"]


def test_a_link_squeue_did_not_list_yet_is_not_an_end(tmp_path, wslurm, monkeypatch):
    """Link 1 chains link 2 while a pass runs. The book is read before
    squeue, so a link submitted during the pass is either in both or in
    neither (the reviewer's probe: submitted while the book is read). And a
    job the book lists that squeue misses but sacct calls live (PENDING) is
    not taken for ended. When link 2 later dies on a node failure, the
    watchdog resubmits it."""
    batch = _chain(tmp_path)
    _pass()
    _start_link(wslurm, "5001", batch)
    _resume_file()
    real_read_book = watchdog.read_book
    fired = []

    def racing_book():
        if not fired:
            fired.append(1)
            launcher.submit_link(RID, launcher.read_batch(batch), 2, reason="LINK_DONE",
                                 after="5001", out=_quiet)
        return real_read_book()

    monkeypatch.setattr(watchdog, "read_book", racing_book)
    _pass()
    monkeypatch.setattr(watchdog, "read_book", real_read_book)
    state = json.loads(watchdog.status_path(watchdog.STATE_JSON).read_text())
    assert "5002" not in state["handled"]
    # squeue misses 5002 for one pass; sacct has it PENDING.
    real_squeue = watchdog.squeue_jobs
    monkeypatch.setattr(watchdog, "squeue_jobs", lambda user=None: [
        j for j in real_squeue(user) if j.job != "5002"])
    _pass()
    monkeypatch.setattr(watchdog, "squeue_jobs", real_squeue)
    state = json.loads(watchdog.status_path(watchdog.STATE_JSON).read_text())
    assert "5002" not in state["handled"] and "5002" in state["gone_since"]
    _pass()                                            # squeue lists it again
    state = json.loads(watchdog.status_path(watchdog.STATE_JSON).read_text())
    assert "5002" not in state["handled"] and "5002" not in state["gone_since"]
    launcher.chain_event(RID, "link_end", job="5001", link=1, outcome="link_done", rc=0)
    wslurm.finish("5001")
    _pass()
    _start_link(wslurm, "5002", batch)
    wslurm.finish("5002", "NODE_FAIL")
    _pass()
    assert [e["job"] for e in _wd_submissions()] == ["5003"]
    assert not _events("person")


def _ecc_failure_before(wslurm, batch) -> None:
    _start_link(wslurm, "5001", batch)
    _resume_file()
    store.set_status(RID, "failed", reason="RuntimeError: uncorrectable ECC error encountered",
                     cause="raised")
    launcher.chain_event(RID, "link_end", job="5001", link=1, outcome="code_error", rc=1)
    wslurm.finish("5001", "FAILED", exit_code="1:0")


@pytest.mark.parametrize("state,trusted", [
    # the 06:03 draft's file: a baseline, empty maps, no root, no last pass
    ({"baseline": "2026-12-04T11:03:19+00:00", "handled": {}, "started": "x"}, False),
    ({"root": "/elsewhere/paper_memory", "last_pass_unix": "now", "handled": {}}, False),
    ({"root": "here", "last_pass_unix": -3 * 3600, "handled": {}}, False),
    ({"root": "here", "last_pass_unix": -5 * 60, "handled": {}}, True),
])
def test_a_foreign_or_stale_state_file_takes_a_new_baseline(tmp_path, wslurm, state, trusted):
    """A training that failed on an ECC error before the state file was
    written: a trusted state file acts on its end (resumes it); one with no
    root, another store's root, or a last pass 3 h ago takes a new baseline,
    acts on nothing and tells a person (the reviewer's probe)."""
    batch = _chain(tmp_path)
    _ecc_failure_before(wslurm, batch)
    if state.get("root") == "here":
        state = dict(state, root=watchdog.store_root())
    if isinstance(state.get("last_pass_unix"), (int, float)):
        state = dict(state, last_pass_unix=time.time() + state["last_pass_unix"])
    elif state.get("last_pass_unix") == "now":
        state = dict(state, last_pass_unix=time.time())
    watchdog.status_path(watchdog.STATE_JSON).parent.mkdir(parents=True, exist_ok=True)
    store.atomic_write_json(watchdog.status_path(watchdog.STATE_JSON), state)
    w = _pass()
    _pass()
    if trusted:
        assert [e["job"] for e in _wd_submissions()] == ["5002"]
        assert (paths.run_dir(RID) / store.RESUME_MARK).exists()
        return
    assert "first pass" in "\n".join(w.lines)
    assert not _wd_submissions() and not (paths.run_dir(RID) / store.RESUME_MARK).exists()
    (p,) = _events("person")
    assert p["reason"].startswith("a new baseline: ")
    saved = json.loads(watchdog.status_path(watchdog.STATE_JSON).read_text())
    assert saved["root"] == watchdog.store_root() and saved["handled"]["5001"] == "baseline"
    assert time.time() - saved["last_pass_unix"] < 60


def test_the_first_pass_cancels_nothing_and_the_next_pass_does(tmp_path, wslurm):
    """No state file, and a link whose heartbeat is 25 min old: the first
    pass cancels nothing (its baseline would take the end and orphan the
    run); the next pass cancels it and resubmits (the reviewer's probe)."""
    batch = _chain(tmp_path)
    _start_link(wslurm, "5001", batch, started_ago=40 * 60)
    _beat(paths.run_dir(RID), "5001", time.time() - 25 * 60)
    w = _pass()
    assert "first pass" in "\n".join(w.lines)
    assert not [a for a in wslurm.actions() if a[0] == "scancel"]
    (st,) = _events("stall")
    assert "not cancelled in a first pass" in st["action"]
    _pass()
    assert ["scancel", "5001"] in wslurm.actions()
    assert [e["job"] for e in _wd_submissions()] == ["5002"]


def test_an_error_on_one_job_is_reported_and_the_pass_goes_on(tmp_path, wslurm, monkeypatch):
    """A pass cancels a stalled link, then raises before it reads the end
    (the reviewer's probe: an OSError in _ended). The pass goes on and saves
    the cancel, so the next pass resubmits the link instead of reading the
    end as a person's cancel."""
    batch = _chain(tmp_path)
    _pass()
    _start_link(wslurm, "5001", batch, started_ago=40 * 60)
    _beat(paths.run_dir(RID), "5001", time.time() - 25 * 60)
    boom = []
    real_ended = watchdog.Watchdog._ended

    def ended(self, now):
        if not boom:
            boom.append(1)
            raise OSError("Stale file handle")
        return real_ended(self, now)

    monkeypatch.setattr(watchdog.Watchdog, "_ended", ended)
    _pass()
    assert ["scancel", "5001"] in wslurm.actions()
    st = json.loads(watchdog.status_path(watchdog.STATUS_JSON).read_text())
    assert st["errors_this_pass"][0]["error"] == "OSError: Stale file handle"
    (p,) = _events("person")
    assert "ended jobs raised OSError" in p["reason"]
    _pass()
    assert [e["job"] for e in _wd_submissions()] == ["5002"]
    assert len(_events("person")) == 1


def test_a_bad_record_stops_only_its_own_job(tmp_path, wslurm, monkeypatch):
    batch = _chain(tmp_path)
    _pass()
    _start_link(wslurm, "5001", batch)
    wslurm.finish("5001", "NODE_FAIL")
    real = watchdog.decide_link_end

    def bad(rid, job, **kw):
        raise ValueError(f"{rid}: manifest.json is not JSON (test)")

    monkeypatch.setattr(watchdog, "decide_link_end", bad)
    # A done/ file that is no queue record, beside it.
    launcher.done_dir().mkdir(parents=True, exist_ok=True)
    (launcher.done_dir() / "junk.json").write_text("[1, 2]")
    _pass()
    st = json.loads(watchdog.status_path(watchdog.STATUS_JSON).read_text())
    assert {e["what"] for e in st["errors_this_pass"]} == {"ended job", "done run"}
    _pass()                       # the junk file is marked seen; the bad record raises again
    st = json.loads(watchdog.status_path(watchdog.STATUS_JSON).read_text())
    assert {e["what"] for e in st["errors_this_pass"]} == {"ended job"}
    assert len([e for e in _events("person") if "ended job raised" in e["reason"]]) == 1
    assert len([e for e in _events("person") if "done run raised" in e["reason"]]) == 1
    assert not _wd_submissions() and st["pass_complete"]
    monkeypatch.setattr(watchdog, "decide_link_end", real)
    _pass()
    assert [e["job"] for e in _wd_submissions()] == ["5002"]


@pytest.mark.parametrize("cause,reason", [
    ("parent_retired", "ParentRetired: the pretraining retired its checkpoint (test)"),
    ("parent_changed", "ParentChanged: the checkpoint's bytes changed (test)"),
])
def test_a_protocol_run_whose_parent_changed_is_the_launchers(tmp_path, ckpt, wslurm,
                                                             monkeypatch, cause, reason):
    (rid,) = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0], name="B8-par")
    _pass()
    _to_done(rid, "failed", "failed", reason, cause)
    called = []
    monkeypatch.setattr(launcher, "rerun", lambda *a, **k: called.append(a))
    _pass()
    _pass()
    assert called == [] and not _events("person") and not _events("rerun")


def test_the_first_pass_acts_on_no_done_file_from_before_it(tmp_path, ckpt, wslurm,
                                                           monkeypatch):
    (rid,) = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0], name="B8-old")
    _to_done(rid, "failed", "failed", "RuntimeError: CUDA error: uncorrectable ECC error "
             "encountered", "raised")
    called = []
    monkeypatch.setattr(launcher, "rerun", lambda *a, **k: called.append(a))
    _pass()
    _pass()
    assert called == [] and not _events("rerun")
    assert json.loads(watchdog.status_path(watchdog.STATE_JSON).read_text())["done_seen"][rid]


# ---------------------------------------------------------------------------
# Protocol runs and workers
# ---------------------------------------------------------------------------

def test_seven_preemptions_end_at_the_kill_limit_and_are_only_reported(tmp_path, ckpt, wslurm,
                                                                       monkeypatch):
    (rid,) = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0], name="B8-pre")
    _pass()
    for i in range(store.KILL_LIMIT + 1):
        store.set_status(rid, "running", job=str(700 + i))
        store.set_status(rid, "killed", reason=f"preempted (test, {i + 1})", cause="signal")
        if i < store.KILL_LIMIT:
            m = store.read_manifest(rid)
            store.plan_run(rid, m["kind"], launcher.replan_fields(m),
                           reason=f"pm worker {700 + i} reruns it: preempted (test)")
    w = _worker("B8-pre", job="7999")
    assert w.run() == 0 and w.records == []
    rec = json.loads((launcher.done_dir() / f"{rid}.json").read_text())
    assert rec["outcome"] == "refused" and "KILL_LIMIT" in rec["history"][-1]["why"]
    before = store.manifest_path(rid).read_bytes()
    called = []
    monkeypatch.setattr(launcher, "rerun", lambda *a, **k: called.append((a, k)))
    _pass()
    _pass()
    assert called == [] and store.manifest_path(rid).read_bytes() == before
    (p,) = _events("person")
    assert p["run_id"] == rid and "refused" in p["reason"] and "KILL_LIMIT" in p["reason"]
    assert not wslurm.sbatches()


def test_a_dead_node_returns_the_claim_with_cause_lost_and_replaces_the_worker(tmp_path, ckpt,
                                                                             wslurm):
    ids = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0, 1], name="B8-node")
    assert _launch(tmp_path / "B8-node.yaml", k=1)[0] == 0
    (wjob,) = [j for j, (n, _s) in wslurm.jobs.items() if n == "pm-worker-B8-node-1"]
    _pass()
    wslurm.run(wjob, start=time.time() - 600, node="node9")
    d = launcher.claimed_dir(wjob)
    d.mkdir(parents=True)
    os.rename(launcher.todo_dir() / f"{ids[0]}.json", d / f"{ids[0]}.json")
    store.set_status(ids[0], "running", job=wjob)
    _beat(launcher.workers_dir() / wjob, wjob, time.time() - 30)
    _pass()
    assert not [a for a in wslurm.actions() if a[0] != "sbatch"]
    # A queue file with no run id among the waiting runs stops nothing.
    (launcher.todo_dir() / "zz-no-run-id.json").write_text(json.dumps(
        {"tranche": "B8-node", "profile": "smoke-worker"}))
    wslurm.finish(wjob, "NODE_FAIL", gpus=1)
    _pass()
    m = store.read_manifest(ids[0])
    assert m["status"] == "killed" and store.end_cause(m) == "lost"
    assert (launcher.todo_dir() / f"{ids[0]}.json").exists() and not d.exists()
    assert ids[0] in _events("claims")[0]["runs"]
    (args, script) = wslurm.sbatches()[-1]
    assert "--job-name=pm-worker-B8-node-2" in args
    assert "scripts/pm worker --tranche B8-node --profile smoke-worker" in script
    (rep,) = _events("replace")
    new = rep["new_job"]
    b = json.loads((launcher.batches_dir() / f"{_only_batch()}.json").read_text())
    entry = [j for j in b["jobs"] if j.get("job") == new][0]
    assert entry["replaces"] == wjob and entry["name"] == "pm-worker-B8-node-2"
    # The replacement is a launcher job of this store; it fails on a node
    # too and is replaced once more; then a person decides.
    for depth in (1, 2):
        job = [j for j, (n, _s) in wslurm.jobs.items() if n.startswith("pm-worker-B8-node-")][0]
        wslurm.run(job, start=time.time() - 60, node="node9")
        wslurm.finish(job, "NODE_FAIL")
        _pass()
        assert len(_events("replace")) == min(depth + 1, 2)
    assert "replacement 2 deep" in _events("person")[-1]["reason"]


def test_a_stalled_worker_is_cancelled_its_claim_returned_and_it_is_replaced(tmp_path, ckpt,
                                                                           wslurm):
    (rid,) = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0], name="B8-ws")
    assert _launch(tmp_path / "B8-ws.yaml", k=1)[0] == 0
    (wjob,) = [j for j, (n, _s) in wslurm.jobs.items() if n == "pm-worker-B8-ws-1"]
    _pass()
    wslurm.run(wjob, start=time.time() - 3600, node="node8")
    d = launcher.claimed_dir(wjob)
    d.mkdir(parents=True)
    os.rename(launcher.todo_dir() / f"{rid}.json", d / f"{rid}.json")
    store.set_status(rid, "running", job=wjob)
    # GPU idle is no stall for a worker (its drivers are CPU-bound); the
    # heartbeat 25 minutes old is.
    _beat(launcher.workers_dir() / wjob, wjob, time.time() - 25 * 60, gpu_util=0.0)
    _pass()
    assert ["scancel", wjob] in wslurm.actions()
    assert "heartbeat is 25" in _events("stall")[0]["reason"]
    m = store.read_manifest(rid)
    assert m["status"] == "killed" and store.end_cause(m) == "lost"
    assert (launcher.todo_dir() / f"{rid}.json").exists()
    (rep,) = _events("replace")
    assert rep["job"] == wjob and "1 runs wait" in rep["action"]
    assert "--job-name=pm-worker-B8-ws-2" in wslurm.sbatches()[-1][0]
    n = len(wslurm.actions())
    _pass()
    assert len(wslurm.actions()) == n


def test_refusals_in_done_wait_for_a_person(tmp_path, ckpt, wslurm, monkeypatch):
    ids = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0, 1], name="B8-ref")
    _pass()
    # A run stopped at a worker's limit more than MAX_CRASHES times (TOO_LONG,
    # cause refused since B7 round 15).
    _to_done(ids[0], "timed_out", "failed", f"{launcher.TOO_LONG}: its driver reached the "
             "time limit of a worker job 3 times (test)", "refused")
    # A check refused it after it was planned.
    _to_done(ids[1], "failed", "failed", "ContractError: the stream changed (test)", "refused")
    called = []
    monkeypatch.setattr(launcher, "rerun", lambda *a, **k: called.append(a))
    _pass()
    _pass()
    assert called == []
    reasons = {e["run_id"]: e["reason"] for e in _events("person")}
    assert set(reasons) == set(ids)
    assert "queue outcome timed_out" in reasons[ids[0]] and "cause refused" in reasons[ids[0]]
    assert "cause refused" in reasons[ids[1]]


def test_an_end_a_worker_could_not_record_is_the_next_workers(tmp_path, ckpt, wslurm,
                                                               monkeypatch):
    """B7 round 15: a worker whose set_stopped was refused sends the queue
    file back to todo/ with the end it meant to record (PENDING_END), and
    the next worker records it. The watchdog leaves such a file alone; only
    a second refusal (the file in done/ as END_NOT_RECORDED) goes to a
    person, which test_protocol_runs_in_done_rerun_only_on_infrastructure
    covers."""
    (rid,) = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0], name="B8-pend")
    _pass()
    store.set_status(rid, "running", job="31")
    q = launcher.todo_dir() / f"{rid}.json"
    rec = json.loads(q.read_text())
    rec["outcome"] = launcher.END_NOT_RECORDED
    rec[launcher.END_NOT_RECORDED] = "OSError: [Errno 116] Stale file handle (test)"
    rec.setdefault("history", []).append({
        "event": "ended", "outcome": launcher.END_NOT_RECORDED,
        launcher.PENDING_END: {"status": "failed", "cause": "lost", "job": "31", "to": "done",
                               "reason": "the driver exited 1 without recording an end",
                               "outcome": "failed"}})
    q.write_text(json.dumps(rec))
    assert launcher._pending_end(rec)["cause"] == "lost"    # the launcher reads it so
    called = []
    monkeypatch.setattr(launcher, "rerun", lambda *a, **k: called.append(a))
    _pass()
    _pass()
    assert called == [] and wslurm.actions() == []
    assert not _events("person") and not _events("rerun")
    assert store.read_manifest(rid)["status"] == "running" and q.exists()
    # The next worker is refused too: the file goes to done/, and a person
    # learns both the refusal and the end to record.
    rec["history"].append({"event": launcher.END_NOT_RECORDED, "job": "32",
                           "why": "OSError: [Errno 5] Input/output error (test)"})
    q.unlink()
    launcher.done_dir().mkdir(parents=True, exist_ok=True)
    (launcher.done_dir() / f"{rid}.json").write_text(json.dumps(rec))
    _pass()
    (p,) = _events("person")
    assert p["run_id"] == rid and "Input/output error" in p["reason"]
    assert "the end to record: failed (cause lost)" in p["reason"]
    assert called == [] and wslurm.actions() == []


def _to_done(rid: str, outcome: str, status: str | None = None, reason: str = "",
             cause: str | None = None, **extra) -> None:
    if status:
        store.set_status(rid, "running", job="1")
        store.set_status(rid, status, reason=reason, cause=cause)
    q = launcher.todo_dir() / f"{rid}.json"
    rec = json.loads(q.read_text())
    rec.update(outcome=outcome, **extra)
    rec.setdefault("history", []).append({"event": "ended", "outcome": outcome})
    q.unlink()
    launcher.done_dir().mkdir(parents=True, exist_ok=True)
    (launcher.done_dir() / f"{rid}.json").write_text(json.dumps(rec))


def test_protocol_runs_in_done_rerun_only_on_infrastructure(tmp_path, ckpt, wslurm, monkeypatch):
    ids = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0, 1, 2, 3, 4], name="B8-done")
    _pass()
    _to_done(ids[0], "failed", "failed", "RuntimeError: CUDA error: uncorrectable ECC error "
             "encountered", "raised")
    _to_done(ids[1], "failed", "failed", "ValueError: bad arena (test)", "raised")
    _to_done(ids[2], launcher.END_NOT_RECORDED, **{launcher.END_NOT_RECORDED: "could not mark"})
    _to_done(ids[3], "complete")
    _pass()
    _pass()
    assert store.read_manifest(ids[0])["status"] == "planned"
    assert (launcher.todo_dir() / f"{ids[0]}.json").exists()
    assert [e["run_id"] for e in _events("rerun")] == [ids[0]]
    assert sorted(e["run_id"] for e in _events("person")) == sorted([ids[1], ids[2]])
    # At the store's limit the rerun is refused, and a person decides.
    monkeypatch.setattr(store, "RESUBMIT_LIMIT", 0)
    _to_done(ids[4], "failed", "failed", "OSError: [Errno 116] Stale file handle", "raised")
    before = store.manifest_path(ids[4]).read_bytes()
    _pass()
    assert store.manifest_path(ids[4]).read_bytes() == before
    p = _events("person")[-1]
    assert p["run_id"] == ids[4] and "refused the rerun" in p["action"]
    assert "--beyond-limit" in p["reason"]


def test_a_protocol_run_relabelled_stopped_is_a_persons_decision(tmp_path, ckpt, wslurm):
    """store.relabel_stopped's shape on a protocol run (B7 round 17 item 10):
    the driver's killed, cause signal, relabelled cause stopped with a
    stop_relabeled history entry, and no stop record (lifted since). Whatever
    outcome its done/ record names, the run is a person's decision: no rerun
    and no report."""
    ids = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0, 1], name="B8-relabel")
    _pass()
    for rid, outcome in zip(ids, (launcher.STOPPED, "killed")):
        _to_done(rid, outcome, "killed", "signal 15 (the driver caught it)", "signal")
        m = store.relabel_stopped(rid, "stopped by a person (pm stop, test)")
        assert store.end_cause(m) == launcher.STOPPED and "stop_relabeled" in m["history"][-1]
    _pass()
    _pass()
    assert not _events("person") and not _events("rerun")
    left = {e["run_id"] for e in _events("info") if "a person's decision" in e["action"]}
    assert left == set(ids)


# ---------------------------------------------------------------------------
# 4. Records, the first pass, the lock and the watchdog's own job
# ---------------------------------------------------------------------------

def test_status_events_ledger_and_the_pm_commands(tmp_path, wslurm, capsys):
    batch = _chain(tmp_path)
    _pass()
    _start_link(wslurm, "5001", batch, started_ago=1200, node="node4")
    _beat(paths.run_dir(RID), "5001", time.time() - 60, update=3, env_steps=300, gpu_util=87.0)
    _pass()
    st = json.loads(watchdog.status_path(watchdog.STATUS_JSON).read_text())
    (j,) = st["jobs"]
    assert (j["job"], j["state"], j["kind"], j["run_id"]) == ("5001", "RUNNING", "link", RID)
    assert j["heartbeat"]["update"] == 3 and 50 <= j["heartbeat"]["age_s"] <= 90
    assert j["running_s"] >= 1200 and j["age_s"] >= 0 and "steps_per_s" in j["throughput"]
    assert st["squeue_ok"] and st["counts"] == {"RUNNING": 1}

    launcher.chain_event(RID, "link_end", job="5001", link=1, outcome="link_done", rc=0)
    launcher.submit_link(RID, launcher.read_batch(batch), 2, reason="LINK_DONE", after="5001",
                         out=_quiet)
    wslurm.finish("5001", "COMPLETED", elapsed=5400, gtype="h100")
    _pass()
    _pass()
    rows = watchdog.read_ledger()
    assert [(r["job"], r["kind"], r["thread"], r["gpu_type"], r["gpus"], r["elapsed_s"],
             r["gpu_hours"], r["state"], r["partition"]) for r in rows] == [
        ("5001", "link", "T0", "h100", "1", "5400", "1.5", "COMPLETED", "ou_bcs_normal")]
    for e in _events():
        assert {"time", "event", "job", "run_id", "reason", "action"} <= set(e)
    assert cli.main(["ledger"]) == 0
    out = capsys.readouterr().out
    assert "T0" in out and "1.50 GPU-h of    60" in out
    assert cli.main(["status"]) == 0
    assert "5002" in capsys.readouterr().out


def test_the_first_pass_acts_on_no_end_from_before_it(tmp_path, wslurm):
    batch = _chain(tmp_path)
    _start_link(wslurm, "5001", batch)
    wslurm.finish("5001", "NODE_FAIL")
    w = _pass()
    assert "first pass" in "\n".join(w.lines)
    assert len(wslurm.sbatches()) == 1
    assert watchdog.read_ledger()[0]["state"] == "NODE_FAIL"
    # The run is left running with no live link: a person hears of it.
    (p,) = _events("person")
    assert p["run_id"] == RID and "took the end of job(s) 5001 into its baseline" in p["reason"]
    _pass()
    assert len(wslurm.sbatches()) == 1 and not _events("resubmit")
    assert len(_events("person")) == 1


def test_the_first_pass_reports_no_run_a_person_stopped(tmp_path, wslurm):
    """pm stop cancelled a planned training's pending link before any pass;
    it stays planned. The first pass takes the end into its baseline and
    reports no orphan: the stop was a person's decision."""
    _chain(tmp_path)
    assert _stop() == 0
    assert store.read_manifest(RID)["status"] == "planned"
    assert ["scancel", "5001"] in wslurm.actions()
    w = _pass()
    assert "first pass" in "\n".join(w.lines)
    _pass()
    assert not _events("person") and len(wslurm.sbatches()) == 1


def test_nothing_is_decided_when_squeue_or_sacct_cannot_answer(tmp_path, wslurm):
    batch = _chain(tmp_path)
    # A first pass that squeue does not answer leaves no state, so the next
    # pass is the first one; status.json is written all the same.
    wslurm.fail_squeue = True
    _pass()
    assert not watchdog.status_path(watchdog.STATE_JSON).exists()
    assert not json.loads(watchdog.status_path(watchdog.STATUS_JSON).read_text())["squeue_ok"]
    wslurm.fail_squeue = False
    assert "first pass" in "\n".join(_pass().lines)
    _start_link(wslurm, "5001", batch)
    wslurm.finish("5001", "NODE_FAIL")
    wslurm.fail_squeue = True
    _pass()
    wslurm.fail_squeue = False
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(watchdog, "sacct_records", lambda ids: None)
        _pass()
    assert len(wslurm.sbatches()) == 1
    _pass()
    assert [e["job"] for e in _wd_submissions()] == ["5002"]


def test_an_error_on_one_run_in_a_first_pass_still_takes_the_baseline(tmp_path, wslurm,
                                                                     monkeypatch):
    """The orphan report of one run raises: the error, which names the run,
    goes to a person once, and the first pass takes its baseline, so the next
    pass is no first pass and acts on nothing from before it."""
    batch = _chain(tmp_path)
    _start_link(wslurm, "5001", batch)
    wslurm.finish("5001", "NODE_FAIL")
    monkeypatch.setattr(watchdog.Watchdog, "_report_orphan",
                        lambda *a: (_ for _ in ()).throw(OSError("Input/output error")))
    _pass()
    state = json.loads(watchdog.status_path(watchdog.STATE_JSON).read_text())
    assert state["handled"]["5001"] == "baseline" and watchdog.UNFINISHED not in state
    (p,) = _events("person")
    assert p["run_id"] == RID and "baseline raised OSError" in p["reason"]
    w = _pass()
    assert not w.first and "first pass" not in "\n".join(w.lines)
    assert not _wd_submissions() and len(_events("person")) == 1


def test_one_bad_done_file_does_not_keep_every_pass_a_first_pass(tmp_path, wslurm):
    """The reviewer's n2: a done/ file holding ``[]`` raised in every pass, no
    first pass ever saved its baseline, a stalled link was never cancelled
    and the error went to a person every 10 minutes. The file is marked seen
    before it raises: one report, a baseline, then the stall is cancelled."""
    batch = _chain(tmp_path)
    launcher.done_dir().mkdir(parents=True, exist_ok=True)
    (launcher.done_dir() / "junk.json").write_text("[]")
    _start_link(wslurm, "5001", batch, started_ago=60 * 60)
    _beat(paths.run_dir(RID), "5001", time.time() - 25 * 60)
    w = _pass()
    assert "first pass" in "\n".join(w.lines) and not w.first      # it took its baseline
    assert not [a for a in wslurm.actions() if a[0] == "scancel"]
    assert watchdog.status_path(watchdog.STATE_JSON).exists()
    for _ in range(3):
        _pass()
    assert ["scancel", "5001"] in wslurm.actions()
    assert [e["job"] for e in _wd_submissions()] == ["5002"]
    (p,) = [e for e in _events("person") if "raised" in e["reason"]]
    assert "junk.json holds no queue record" in p["reason"]
    st = json.loads(watchdog.status_path(watchdog.STATUS_JSON).read_text())
    assert st["errors_this_pass"] == []
    # A changed file is read again; the same error is not reported again.
    (launcher.done_dir() / "junk.json").write_text("[1]")
    _pass()
    st = json.loads(watchdog.status_path(watchdog.STATUS_JSON).read_text())
    assert [e["what"] for e in st["errors_this_pass"]] == ["done run"]
    assert len([e for e in _events("person") if "raised" in e["reason"]]) == 1


def test_a_first_pass_that_cannot_read_sacct_takes_no_baseline(tmp_path, wslurm, monkeypatch):
    """The reviewer's n3: a first pass with no sacct answer saved an empty
    baseline, and the second pass resumed a training a person had left
    failed. Now it is unfinished: the next pass is a first pass again, which
    takes that end into its baseline. Three unfinished first passes in a row
    go to a person once."""
    batch = _chain(tmp_path)
    _start_link(wslurm, "5001", batch)
    _resume_file()
    store.set_status(RID, "failed", reason="RuntimeError: uncorrectable ECC error encountered",
                     cause="raised")
    launcher.chain_event(RID, "link_end", job="5001", link=1, outcome="code_error", rc=1)
    wslurm.finish("5001", "FAILED", exit_code="1:0")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(watchdog, "sacct_records", lambda ids: None)
        for n in (1, 2, 3, 4):
            w = _pass()
            assert w.first
            carry = json.loads(watchdog.status_path(watchdog.STATE_JSON).read_text())
            assert carry[watchdog.UNFINISHED] == n and "handled" not in carry
            assert carry["unfinished_why"] == "sacct did not answer"
    (p,) = _events("person")
    assert "3 first passes in a row could not finish" in p["reason"]
    st = json.loads(watchdog.status_path(watchdog.STATUS_JSON).read_text())
    assert st["watchdog"]["first_pass_unfinished"] == "sacct did not answer"
    w = _pass()                                         # sacct answers: the baseline
    assert "first pass" in "\n".join(w.lines) and not w.first
    assert "a new baseline" not in json.dumps(_events())
    state = json.loads(watchdog.status_path(watchdog.STATE_JSON).read_text())
    assert state["handled"]["5001"] == "baseline" and watchdog.UNFINISHED not in state
    _pass()
    assert not _wd_submissions() and not (paths.run_dir(RID) / store.RESUME_MARK).exists()
    assert len(_events("person")) == 1


def test_a_whole_step_that_raises_in_a_first_pass_is_reported_once(tmp_path, wslurm,
                                                                   monkeypatch):
    """The ended-jobs step raises as a whole in every first pass: no
    baseline, and the error is reported once across passes (the state file
    carries what was reported)."""
    _chain(tmp_path)
    monkeypatch.setattr(watchdog.Watchdog, "_ended",
                        lambda self, now: (_ for _ in ()).throw(OSError("Stale file handle")))
    for _ in range(2):
        assert _pass().first
    raised = [e for e in _events("person") if "ended jobs raised" in e["reason"]]
    assert len(raised) == 1
    carry = json.loads(watchdog.status_path(watchdog.STATE_JSON).read_text())
    assert carry["unfinished_why"] == "the ended jobs step raised"


def test_a_first_pass_writes_no_state_before_it_ends(tmp_path, wslurm, monkeypatch):
    """A first pass widens a pending link (scontrol, then a state save in a
    later pass), yet writes no state file before its end: one cut short
    halfway leaves none."""
    batch = _chain(tmp_path)
    _set_overflow(batch, "smoke-train", ["pi_fiete", "mit_normal_gpu"])
    t = time.time()
    wslurm.set("5001", reason="Priority", submit=t - 3700, eligible=t - 3700)
    seen = []
    real = watchdog.Watchdog._done_runs

    def done_runs(self):
        seen.append(watchdog.status_path(watchdog.STATE_JSON).exists())
        return real(self)

    monkeypatch.setattr(watchdog.Watchdog, "_done_runs", done_runs)
    _pass()
    assert [a for a in wslurm.actions() if a[0] == "scontrol"]       # it acted mid-pass
    assert seen == [False] and watchdog.status_path(watchdog.STATE_JSON).exists()


def test_the_state_is_on_disk_after_each_action(tmp_path, wslurm, monkeypatch):
    """The cancel's record is saved before the scancel, and an end's record
    as soon as it is handled, so a pass that dies after either loses
    neither."""
    batch = _chain(tmp_path)
    _pass()
    _start_link(wslurm, "5001", batch, started_ago=40 * 60)
    _beat(paths.run_dir(RID), "5001", time.time() - 25 * 60)
    at_cancel = []
    wslurm.on_cancel["5001"] = lambda: at_cancel.append(json.loads(
        watchdog.status_path(watchdog.STATE_JSON).read_text())["cancelled"].get("5001"))
    after_ends = []
    real = watchdog.Watchdog._done_runs

    def done_runs(self):
        after_ends.append(json.loads(
            watchdog.status_path(watchdog.STATE_JSON).read_text())["handled"].get("5001"))
        return real(self)

    monkeypatch.setattr(watchdog.Watchdog, "_done_runs", done_runs)
    _pass()
    assert at_cancel and at_cancel[0]["for"] == "stall"
    assert after_ends and after_ends[0] is not None
    assert [e["job"] for e in _wd_submissions()] == ["5002"]


def test_a_first_pass_returns_no_dead_claims_and_reads_the_book_first(tmp_path, ckpt, wslurm,
                                                                       monkeypatch):
    """A dead worker's claim waits for the pass after the baseline; and each
    pass reads the launcher's records before squeue."""
    ids = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0], name="B8-fc")
    assert _launch(tmp_path / "B8-fc.yaml", k=1)[0] == 0
    (wjob,) = [j for j, (n, _s) in wslurm.jobs.items() if n == "pm-worker-B8-fc-1"]
    d = launcher.claimed_dir(wjob)
    d.mkdir(parents=True)
    os.rename(launcher.todo_dir() / f"{ids[0]}.json", d / f"{ids[0]}.json")
    wslurm.finish(wjob, "NODE_FAIL")
    order = []
    real_book, real_squeue = watchdog.read_book, watchdog.squeue_jobs
    monkeypatch.setattr(watchdog, "read_book", lambda: order.append("book") or real_book())
    monkeypatch.setattr(watchdog, "squeue_jobs",
                        lambda user=None: order.append("squeue") or real_squeue(user))
    _pass()
    assert order == ["book", "squeue"]
    assert (d / f"{ids[0]}.json").exists() and not _events("claims")
    _pass()
    assert (launcher.todo_dir() / f"{ids[0]}.json").exists() and _events("claims")


def test_every_pass_writes_status_json(tmp_path, wslurm):
    """The coordinator alerts on status.json's age: an idle pass (no launcher
    job at all) writes it too."""
    _pass()
    first = json.loads(watchdog.status_path(watchdog.STATUS_JSON).read_text())
    assert first["jobs"] == [] and first["squeue_ok"] and first["pass_complete"]
    os.utime(watchdog.status_path(watchdog.STATUS_JSON), (1, 1))
    _pass()
    assert watchdog.status_path(watchdog.STATUS_JSON).stat().st_mtime > 1
    st = json.loads(watchdog.status_path(watchdog.STATUS_JSON).read_text())
    assert st["stopped"] == [] and st["watchdog"]["widens_to"] == []
    assert st["watchdog"]["store"] == watchdog.store_root()


def _calls_named(tree, name):
    out = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Call):
            f = n.func
            fname = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None)
            if fname == name:
                out.append(n)
    return out


def test_the_watchdog_never_passes_beyond_limit_and_names_every_cause():
    """No call passes beyond_limit by keyword, by position (mark_resume's
    third argument) or through ``**`` (a dict built elsewhere); the name and
    the string appear nowhere in the code, so no getattr, partial or dict
    can carry it. A name built at run time ("beyond" + "_limit") is beyond
    what a source check can see; the store's own refusal past its limits is
    the backstop (test_a_training_at_the_store_limit_is_left_for_a_person)."""
    src = Path(watchdog.__file__).read_text()
    tree = ast.parse(src)
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
    assert not [c for c in calls if any(k.arg == "beyond_limit" for k in c.keywords)]
    store_calls = [c for name in ("mark_resume", "rerun", "set_status", "set_stopped",
                                  "submit_link", "plan_run") for c in _calls_named(tree, name)]
    assert not [c for c in store_calls if any(k.arg is None for k in c.keywords)]   # no **kw
    assert all(len(c.args) <= 2 for c in _calls_named(tree, "mark_resume"))
    assert len(_calls_named(tree, "mark_resume")) == 1
    docstrings = {id(n.body[0].value) for n in ast.walk(tree)
                  if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef))
                  and n.body and isinstance(n.body[0], ast.Expr)
                  and isinstance(n.body[0].value, ast.Constant)}
    for n in ast.walk(tree):
        if isinstance(n, ast.Name):
            assert "beyond" not in n.id.lower()
        elif isinstance(n, ast.Attribute):
            assert "beyond" not in n.attr.lower()
        elif isinstance(n, ast.arg):
            assert "beyond" not in n.arg.lower()
        elif isinstance(n, ast.Constant) and isinstance(n.value, str) and \
                id(n) not in docstrings:
            assert "beyond_limit" not in n.value and "--beyond-limit" not in n.value
            assert n.value != "mark_resume"
    # No store or launcher function is looked up by name.
    assert not [c for c in _calls_named(tree, "getattr") if c.args
                and isinstance(c.args[0], ast.Name) and c.args[0].id in ("store", "launcher")]
    n, bad = _missing_causes(src, "watchdog.py")
    assert bad == [] and n == 1
    # Submissions and queue moves only through the launcher and the store.
    assert '"sbatch"' not in src and "os.rename" not in src and "shutil" not in src
    assert "move_claim" not in src and "return_claim(" not in src


def test_every_end_cause_maps_to_an_action(tmp_path, wslurm):
    """Every store.END_CAUSES value has an action, so a cause the store adds
    fails here until it is mapped. ``stopped`` (B4/B5 round 15) is mapped
    already, to a person: a stop is a person's decision."""
    assert set(store.END_CAUSES) <= set(watchdog.CAUSE_ACTIONS)
    assert set(watchdog.CAUSE_ACTIONS) - set(store.END_CAUSES) <= {launcher.STOPPED}
    assert watchdog.CAUSE_ACTIONS[launcher.STOPPED] == ("person", "person")
    for training, protocol in watchdog.CAUSE_ACTIONS.values():
        assert training in ("classify", "person")
        assert protocol in ("classify", "person", "launcher")
    assert {c for c, (_t, p) in watchdog.CAUSE_ACTIONS.items() if p == "launcher"} == \
        set(launcher.PARENT_CAUSES)
    _chain(tmp_path)
    assert watchdog.stopped(RID) is None and watchdog.stopped(None) is None
    _stop_record_only()
    assert "test: a person stops it" in watchdog.stopped(RID)


def test_one_watchdog_at_a_time(wslurm):
    me = watchdog.take_watchdog_lock()
    with pytest.raises(launcher.LaunchError, match="another watchdog"):
        watchdog.take_watchdog_lock()
    watchdog.drop_watchdog_lock(me)
    p = watchdog.status_path(watchdog.LOCK)
    p.write_text(json.dumps({"job": None, "host": socket.gethostname(), "pid": 4194303 + 7}))
    assert watchdog.take_watchdog_lock()["pid"] == os.getpid()      # a dead pid: stale
    p.write_text(json.dumps({"job": "4242", "job_name": "pm-watchdog", "host": "elsewhere",
                            "pid": 1}))
    wslurm.add("4242", "pm-watchdog", "RUNNING")
    with pytest.raises(launcher.LaunchError, match="job 4242"):
        watchdog.take_watchdog_lock()
    wslurm.finish("4242")
    assert watchdog.take_watchdog_lock()["pid"] == os.getpid()


def test_a_lock_left_in_a_live_interactive_job_is_judged_by_its_process(wslurm,
                                                                        monkeypatch):
    """The reviewer's n6: a --once killed inside a live 7-day interactive job
    left a lock naming that job. Only the watchdog's own job is judged by
    Slurm; this one is judged by its pid on this host, and on another host
    by the age of the newest write of the lock or status.json."""
    wslurm.add("31352433", "bash", "RUNNING")
    p = watchdog.status_path(watchdog.LOCK)
    p.parent.mkdir(parents=True, exist_ok=True)
    held = {"job": "31352433", "job_name": "bash", "host": socket.gethostname(),
            "pid": 4194303 + 7, "time": "2026-12-04T15:00:00+00:00"}
    p.write_text(json.dumps(held))
    monkeypatch.setenv("SLURM_JOB_ID", "31700000")
    monkeypatch.setenv("SLURM_JOB_NAME", "pm-watchdog")
    me = watchdog.take_watchdog_lock()                     # a dead pid: stale
    assert (me["job"], me["job_name"]) == ("31700000", "pm-watchdog")
    # On another host: fresh writes hold it, 31 minutes without one do not.
    p.write_text(json.dumps(dict(held, host="elsewhere", pid=1)))
    with pytest.raises(launcher.LaunchError, match="named bash"):
        watchdog.take_watchdog_lock()
    old = time.time() - 31 * 60
    os.utime(p, (old, old))
    assert watchdog.take_watchdog_lock()["pid"] == os.getpid()
    # The watchdog's own job, live, holds it whatever its pid and writes.
    p.write_text(json.dumps(dict(held, job_name="pm-watchdog", host="elsewhere", pid=1)))
    os.utime(p, (old, old))
    with pytest.raises(launcher.LaunchError, match="job 31352433 named pm-watchdog"):
        watchdog.take_watchdog_lock()


def test_a_lock_whose_pid_went_to_another_process_is_stale(wslurm):
    """A lock on this host whose pid is alive is held only while that pid is
    the process that wrote it: the lock records the process's start
    (proc_start), and a pid the kernel gave to a new process reads another."""
    me = watchdog.proc_start(os.getpid())
    assert me is not None and me == watchdog.proc_start(os.getpid())
    assert watchdog.proc_start(4194303 + 7) is None
    p = watchdog.status_path(watchdog.LOCK)
    p.parent.mkdir(parents=True, exist_ok=True)
    held = {"job": None, "job_name": None, "host": socket.gethostname(), "pid": os.getpid(),
            "pid_start": me, "time": "2026-12-04T15:00:00+00:00"}
    p.write_text(json.dumps(held))
    with pytest.raises(launcher.LaunchError, match="another watchdog holds"):
        watchdog.take_watchdog_lock()
    boot, ticks = me.rsplit(":", 1)
    p.write_text(json.dumps(dict(held, pid_start=f"{boot}:{int(ticks) - 1}")))
    taken = watchdog.take_watchdog_lock()
    assert taken["pid_start"] == me and json.loads(p.read_text()) == taken
    # A lock from before round 6 records no start: its live pid holds it.
    p.write_text(json.dumps({k: v for k, v in held.items() if k != "pid_start"}))
    with pytest.raises(launcher.LaunchError, match="another watchdog holds"):
        watchdog.take_watchdog_lock()
    # Two processes read two starts in one boot: a child started after this one.
    child = subprocess.Popen(["sleep", "60"])
    try:
        theirs = watchdog.proc_start(child.pid)
        assert theirs is not None and theirs != me and theirs.split(":")[0] == boot
        assert int(theirs.rsplit(":", 1)[1]) > int(ticks)
    finally:
        child.kill()
        child.wait()


def test_a_sigtermed_once_writes_status_and_drops_its_lock(tmp_path, wslurm, monkeypatch):
    """pm watchdog --once gets SIGTERM mid-pass (a scancel of the job it runs
    in): SystemExit, status.json written, the lock gone, handlers back. The
    first pass it cut short takes no baseline."""
    _chain(tmp_path)

    def term(self):
        os.kill(os.getpid(), signal.SIGTERM)

    monkeypatch.setattr(watchdog.Watchdog, "_done_runs", term)
    handlers = (signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGINT))
    with pytest.raises(SystemExit) as got:
        watchdog.run_once(out=_quiet)
    assert got.value.code == 128 + signal.SIGTERM
    assert not watchdog.status_path(watchdog.LOCK).exists()
    assert watchdog.status_path(watchdog.STATUS_JSON).exists()
    assert (signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGINT)) == handlers
    state = json.loads(watchdog.status_path(watchdog.STATE_JSON).read_text())
    assert "last_pass" not in state and state[watchdog.UNFINISHED] == 1
    assert state["unfinished_why"] == "the pass stopped on an error"


def test_the_loop_waits_for_the_lock_its_predecessor_holds(tmp_path, wslurm, monkeypatch,
                                                          capsys):
    """A successor that starts while its predecessor is COMPLETING finds the
    lock held: it tries again instead of exiting, and runs once it is free."""
    monkeypatch.setattr(watchdog, "LOCK_RETRY_S", 0.2)
    monkeypatch.setattr(watchdog, "LOCK_WAIT_S", 30.0)
    p = watchdog.status_path(watchdog.LOCK)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"job": "4242", "job_name": "pm-watchdog", "host": "elsewhere",
                            "pid": 1}))
    wslurm.add("4242", "pm-watchdog", "COMPLETING")
    real_take = watchdog.take_watchdog_lock
    tries = []

    def take():
        tries.append(1)
        if len(tries) == 3:
            wslurm.finish("4242")         # the predecessor has gone
        return real_take()

    monkeypatch.setattr(watchdog, "take_watchdog_lock", take)
    lines: list[str] = []
    assert watchdog.run_loop(every_s=0.0, max_cycles=1, out=lines.append) == 0
    assert len(tries) == 3
    assert sum("another watchdog holds" in ln and "job 4242" in ln
               and "trying again in 0.2 s" in ln for ln in lines) == 2
    assert watchdog.status_path(watchdog.STATUS_JSON).exists() and not p.exists()
    # A lock held past LOCK_WAIT_S: the loop gives up with the holder's name.
    monkeypatch.setattr(watchdog, "LOCK_WAIT_S", 0.5)
    p.write_text(json.dumps({"job": "4243", "job_name": "pm-watchdog", "host": "elsewhere",
                            "pid": 1}))
    wslurm.add("4243", "pm-watchdog", "RUNNING")
    before = json.loads(watchdog.status_path(watchdog.STATUS_JSON).read_text())
    with pytest.raises(launcher.LaunchError, match="job 4243"):
        watchdog.run_loop(every_s=0.0, max_cycles=1, out=_quiet)
    (rep,) = _events("person")
    assert "gave up waiting" in rep["reason"] and "job 4243" in rep["reason"]
    assert "no successor" in rep["action"]
    # status.json says it too, and keeps the holder's last pass as it was.
    after = json.loads(watchdog.status_path(watchdog.STATUS_JSON).read_text())
    assert after["lock_gave_up"] == rep and after["needs_person"][-1] == rep
    assert after["recent_person_reports"][-1] == rep
    assert {k: v for k, v in after.items()
            if k not in ("lock_gave_up", "needs_person", "recent_person_reports")} == \
        {k: v for k, v in before.items() if k not in ("needs_person", "recent_person_reports")}
    capsys.readouterr()
    assert watchdog.main(["status"]) == 0
    assert "WATCHDOG JOB - GAVE UP at " in capsys.readouterr().out


def test_the_guard_stops_any_write_outside_the_test_store(tmp_path_factory, wslurm, pm_root,
                                                         monkeypatch, request,
                                                         _store_stays_temporary,
                                                         _slurm_stays_fake):
    """The 2026-12-04 incident's shape, pointed at another temporary directory
    and never at the real store: a write of watchdog_state.json alone, a
    whole pass (status.json and watchdog_state.json), and _writable_tmp's
    teardown walk fail before anything is touched; and conftest's guards
    are no patches of the test's own ``monkeypatch``, so an undo of it would
    leave them."""
    names = request.fixturenames
    # _writable_tmp (test_launcher's) walks paths.root() at teardown: the
    # guards must be set up before it and before monkeypatch, so they are
    # torn down after both.
    for guard in ("_store_stays_temporary", "_slurm_stays_fake"):
        assert names.index(guard) < names.index("_writable_tmp")
        assert names.index(guard) < names.index("monkeypatch")
    elsewhere = tmp_path_factory.mktemp("elsewhere")
    ro = elsewhere / "runs" / "done"
    ro.mkdir(parents=True)
    os.chmod(ro, 0o555)
    before = sorted(elsewhere.rglob("*"))
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("PM_ROOT", str(elsewhere))
        with pytest.raises(pytest.fail.Exception, match="outside this test's"):
            store.atomic_write_json(watchdog.status_path(watchdog.STATE_JSON), {"baseline": "x"})
        with pytest.raises(pytest.fail.Exception, match="outside this test's"):
            _pass()
        handlers = (signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGINT))
        with pytest.raises(pytest.fail.Exception, match="outside this test's"):
            watchdog.run_loop(every_s=0.0, max_cycles=1, out=_quiet)
        # The lock is taken before the loop's handlers replace these.
        assert (signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGINT)) == handlers
        with pytest.raises(pytest.fail.Exception, match="outside this test's"):
            for dirpath, _dirs, _files in os.walk(paths.root()):      # _writable_tmp's walk
                os.chmod(dirpath, os.stat(dirpath).st_mode | 0o200)
    assert sorted(elsewhere.rglob("*")) == before
    assert oct(os.stat(ro).st_mode & 0o777) == "0o555"
    os.chmod(ro, 0o755)
    assert len(_store_stays_temporary) == 4
    # What the draft did was monkeypatch.undo(), which tests never call now.
    # An undo puts back the old values the test's monkeypatch recorded: for
    # launcher.slurm_run that is conftest's refusing stub, under wslurm. The
    # guards' own patches (paths.root, store.slurm_run, CLS_RUNS) are no
    # record of it, so they would stay.
    olds = {(id(o), n): v for o, n, v in monkeypatch._setattr}
    assert olds[(id(launcher), "slurm_run")] is _slurm_stays_fake
    for obj, name in ((paths, "root"), (paths, "runs_root"), (store, "slurm_run"),
                      (cls_paths, "runs_root")):
        assert (id(obj), name) not in olds
    # test_launcher's _runs_root sets CLS_RUNS over the guard's; an undo
    # would put back the guard's, inside this test's directory.
    tmp = pm_root.parent
    assert olds.get((id(cls_paths), "RUNS_ROOT"), tmp / "cls_runs") == tmp / "cls_runs"
    assert {v for d, k, v in monkeypatch._setitem if k == "CLS_RUNS"} <= {str(tmp / "cls_runs")}
    assert paths.root is not _REAL_ROOT
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("PM_ROOT", str(elsewhere))
        with pytest.raises(pytest.fail.Exception, match="outside this test's"):
            paths.root()
        mp.setenv("CLS_RUNS", str(elsewhere))
        with pytest.raises(pytest.fail.Exception, match="runs root"):
            cls_paths.runs_root()
    # The refusing stub: submit_watchdog never reaches sbatch.
    snap = elsewhere / "snap"
    snap.mkdir()
    (snap / "GIT_COMMIT").write_text(json.dumps({"sha": SHA, "branch": "x"}))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(launcher, "slurm_run", _slurm_stays_fake)
        with pytest.raises(launcher.LaunchError, match="squeue did not answer"):
            watchdog.submit_watchdog(code_dir=snap, out=_quiet)
    assert [c[0] for c in _slurm_stays_fake.calls] == ["squeue"]
    _slurm_stays_fake.calls.clear()
    _store_stays_temporary.clear()


@pytest.mark.reads_real_store("PM_TEST_BUILT_STORE")
def test_the_one_opt_out_reads_a_built_store_and_writes_nothing_there(
        tmp_path, tmp_path_factory, monkeypatch, _store_stays_temporary):
    """conftest's ``reads_real_store``, the slow xi parity test's opt-out: the
    store root may lie in the store its variable names, the runs root may be
    the real one, and a write in that store, by the store, xi_tables or the
    launcher, fails the test before it touches anything. The built store
    here is another temporary directory, never the real store, and the runs
    root stays test_launcher's ``_runs_root`` in tmp_path: the real one is
    only computed."""
    from analysis.paper_memory import xi_tables
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("CLS_RUNS", str(cls_paths.DEFAULT_RUNS_ROOT))
        assert cls_paths.runs_root() == cls_paths.DEFAULT_RUNS_ROOT
    built = tmp_path_factory.mktemp("built_store")
    (built / "kept.json").write_text("{}")
    monkeypatch.setenv("PM_TEST_BUILT_STORE", str(built))
    monkeypatch.setenv("PM_ROOT", str(built))
    assert paths.root() == built and json.loads((paths.root() / "kept.json").read_text()) == {}
    before = _tree(built)
    # chain_event appends with open("ab"): the reviewer's f5 wrote through it.
    for write in (lambda: store.atomic_write_json(built / "new.json", {}),
                  lambda: xi_tables.write_atomic(built / "t.npz", {}, {}),
                  lambda: launcher.chain_event("R-probe", "probe", note="refused"),
                  lambda: store.make_readonly(built)):
        with pytest.raises(pytest.fail.Exception,
                           match=r"a reads_real_store test tried \S+ on .*under the real roots"):
            write()
    assert _tree(built) == before
    store.atomic_write_json(tmp_path / "own.json", {})          # its own directory is free
    _store_stays_temporary.clear()
    with pytest.MonkeyPatch.context() as mp:
        mp.delenv("PM_TEST_BUILT_STORE")
        with pytest.raises(pytest.fail.Exception, match="outside this test's"):
            paths.root()
    assert _store_stays_temporary == [built]
    _store_stays_temporary.clear()


def _tree(root: Path) -> list:
    """Every path under ``root`` with its type, mode, mtime and bytes."""
    return sorted((str(p), p.lstat().st_mode, p.lstat().st_mtime_ns,
                   p.read_bytes() if p.is_file() and not p.is_symlink() else None)
                  for p in root.rglob("*"))


@pytest.mark.reads_real_store("PM_TEST_BUILT_STORE")
def test_the_opt_out_refuses_every_kind_of_write_under_a_real_root(
        tmp_path, tmp_path_factory, monkeypatch, _store_stays_temporary):
    """The reviewer's f5: reads_real_store refused only the writes it
    wrapped. Its audit hook refuses each kind of write under the store the
    variable names, here a temporary directory, never the real store: an
    open for writing, an exclusive create, a rename, a replace, an unlink
    (by path and against a directory's descriptor), an rmdir, a mkdir, a
    symlink made there, a hard link to a file there, a chmod, a chown, a
    utime, a truncate, an rmtree, and a write through a symlink in tmp_path.
    Nothing there changes. A mkdir of a directory that exists, the bytecode
    cache, a read and a copy out of it go through, and so do writes in
    tmp_path, even when a real root holds tmp_path."""
    import shutil
    built = tmp_path_factory.mktemp("built_store")
    kept, sub = built / "kept.json", built / "sub"
    kept.write_text("{}")
    sub.mkdir()
    (sub / "old.txt").write_text("x")
    monkeypatch.setenv("PM_TEST_BUILT_STORE", str(built))
    before = _tree(built)
    (tmp_path / "link").symlink_to(kept)
    dir_fd = os.open(built, os.O_RDONLY)
    kinds = {
        "open": [lambda: open(kept, "w"), lambda: open(kept, "a"), lambda: open(kept, "r+b"),
                 lambda: (built / "new.txt").write_text("x"),
                 lambda: os.open(built / "x", os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644),
                 lambda: open(tmp_path / "link", "w")],
        "os.rename": [lambda: os.rename(kept, built / "moved.json"),
                      lambda: os.replace(tmp_path / "own.txt", built / "kept.json"),
                      lambda: (sub / "old.txt").rename(tmp_path / "taken.txt")],
        "os.remove": [lambda: os.unlink(kept), lambda: (sub / "old.txt").unlink(),
                      lambda: os.unlink("kept.json", dir_fd=dir_fd)],
        "os.rmdir": [lambda: os.rmdir(sub)],
        "os.mkdir": [lambda: (built / "new").mkdir(),
                     lambda: os.makedirs(built / "a" / "b")],
        "os.symlink": [lambda: os.symlink(tmp_path / "own.txt", built / "ln")],
        "os.link": [lambda: os.link(kept, tmp_path / "hard")],
        "os.chmod": [lambda: os.chmod(kept, 0o444), lambda: os.chmod(sub, 0o555)],
        "os.chown": [lambda: os.chown(kept, os.getuid(), -1)],
        "os.utime": [lambda: os.utime(kept, (0, 0))],
        "os.truncate": [lambda: os.truncate(kept, 0)],
        "shutil.rmtree": [lambda: shutil.rmtree(sub)],
    }
    (tmp_path / "own.txt").write_text("mine")
    try:
        for event, writes in kinds.items():
            for write in writes:
                with pytest.raises(pytest.fail.Exception, match=rf"tried {re.escape(event)} "
                                   rf"on [^,]*{re.escape(str(built))}/.*, a write under"):
                    write()
    finally:
        os.close(dir_fd)
    assert _tree(built) == before
    # One path each, but the first rename names two in the store.
    assert len(_store_stays_temporary) == sum(len(w) for w in kinds.values()) + 1
    _store_stays_temporary.clear()
    sub.mkdir(exist_ok=True)
    (sub / "__pycache__").mkdir()
    (sub / "__pycache__").rmdir()
    before = _tree(built)                                 # sub's mtime moved
    assert json.loads(kept.read_text()) == {} and (tmp_path / "link").read_text() == "{}"
    shutil.copy(kept, tmp_path / "copy.json")
    os.chmod(tmp_path / "copy.json", 0o600)
    (tmp_path / "copy.json").unlink()
    assert _tree(built) == before and not _store_stays_temporary
    # A real root that holds tmp_path (a pytest base directory under the
    # runs root, say): tmp_path stays writable, the rest of the root does not.
    monkeypatch.setenv("PM_TEST_BUILT_STORE", str(tmp_path.parent))
    assert built.parent == tmp_path.parent
    (tmp_path / "own.txt").write_text("still mine")
    with pytest.raises(pytest.fail.Exception, match="tried open on"):
        kept.write_text("[]")
    assert _tree(built) == before
    assert _store_stays_temporary == [kept]
    _store_stays_temporary.clear()


def _conftest():
    """This package's conftest module, which holds the audit hook's flag."""
    (mod,) = [m for n, m in sys.modules.items()
              if n.endswith("paper_memory.tests.conftest") and hasattr(m, "_AUDIT")]
    return mod


@pytest.mark.reads_real_store("PM_TEST_BUILT_STORE")
def test_the_opt_out_judges_a_bytecode_cache_by_where_it_resolves(
        tmp_path, tmp_path_factory, monkeypatch, _store_stays_temporary):
    """The review's g3: a directory named __pycache__ that links elsewhere
    in the store passed a write to that place, as the allowance read the
    path before its links. It now needs __pycache__ in the resolved path
    too: the write is refused, and a real bytecode cache still goes
    through."""
    built = tmp_path_factory.mktemp("built_store")
    (built / "status").mkdir()
    (built / "x").mkdir()
    (built / "x" / "__pycache__").symlink_to(built / "status")
    (built / "pkg" / "__pycache__").mkdir(parents=True)
    monkeypatch.setenv("PM_TEST_BUILT_STORE", str(built))
    before = _tree(built)
    via = built / "x" / "__pycache__" / "status.json"
    with pytest.raises(pytest.fail.Exception,
                       match=rf"tried open on {re.escape(str(via))}, a write"):
        via.write_text("{}")
    assert _tree(built) == before
    assert _store_stays_temporary == [via]
    _store_stays_temporary.clear()
    (built / "pkg" / "__pycache__" / "m.cpython.pyc").write_bytes(b"")
    (built / "pkg" / "__pycache__" / "m.cpython.pyc").unlink()
    assert not _store_stays_temporary


@pytest.mark.reads_real_store("PM_TEST_BUILT_STORE")
def test_the_opt_out_checks_a_write_from_another_thread_during_a_check(
        tmp_path, tmp_path_factory, monkeypatch, _store_stays_temporary):
    """The hook marks a thread inside its own check per thread: while the
    first thread is inside the check, a write from a second thread is
    checked and refused too. With one flag for all threads it went through."""
    built = tmp_path_factory.mktemp("built_store")
    monkeypatch.setenv("PM_TEST_BUILT_STORE", str(built))
    cf = _conftest()
    real_check, seen, started = cf._real_write, {}, []

    def other_thread_writes():
        try:
            (built / "b.txt").write_text("x")
            seen["b"] = "written"
        except BaseException as exc:            # pytest.fail's Failed
            seen["b"] = type(exc).__name__

    def check_with_a_second_writer(p, real, own):
        if not started:                          # the first check only
            started.append(p)
            t = threading.Thread(target=other_thread_writes)
            t.start()
            t.join(30)
        return real_check(p, real, own)

    monkeypatch.setattr(cf, "_real_write", check_with_a_second_writer)
    with pytest.raises(pytest.fail.Exception, match="tried open on"):
        (built / "a.txt").write_text("x")
    assert seen == {"b": "Failed"} and sorted(built.iterdir()) == []
    assert sorted(p.name for p in _store_stays_temporary) == ["a.txt", "b.txt"]
    _store_stays_temporary.clear()


# The next four run in this order: a marked test that ends early (an error
# in setup, a skip in its body), then an unmarked one that finds the audit
# flag cleared. A flag left set would put every later test under the
# finished test's roots, the whole real runs root among them.

@pytest.fixture
def _setup_fails():
    raise RuntimeError("a fixture that fails in setup (the review's k2a)")


@pytest.mark.xfail(raises=RuntimeError, strict=True, reason="its setup fails on purpose")
@pytest.mark.reads_real_store("PM_TEST_BUILT_STORE")
def test_a_marked_test_whose_setup_fails(tmp_path, _setup_fails):
    """Its setup fails after conftest set the audit flag (the review's k2a)."""


def test_the_audit_flag_is_clear_after_a_marked_test_whose_setup_failed(tmp_path):
    """The review's k2b: the run after test_a_marked_test_whose_setup_fails."""
    assert _conftest()._AUDIT["on"] is None
    (tmp_path / "w.txt").write_text("an unmarked test writes freely")


@pytest.mark.reads_real_store("PM_TEST_BUILT_STORE")
def test_a_marked_test_that_skips_in_its_body(tmp_path, tmp_path_factory, monkeypatch):
    """It skips with the audit flag set, as the parity test does without a
    GPU (the review's k3a)."""
    monkeypatch.setenv("PM_TEST_BUILT_STORE", str(tmp_path_factory.mktemp("built_store")))
    assert _conftest()._AUDIT["on"] is not None
    pytest.skip("skips with the audit flag set, on purpose")


def test_the_audit_flag_is_clear_after_a_marked_test_skipped(tmp_path):
    """The review's k3b: the run after test_a_marked_test_that_skips_in_its_body."""
    assert _conftest()._AUDIT["on"] is None


def test_the_loop_runs_passes_under_its_lock(tmp_path, wslurm):
    _chain(tmp_path)
    lines: list[str] = []
    assert watchdog.run_loop(every_s=0.0, max_cycles=2, out=lines.append) == 0
    assert not watchdog.status_path(watchdog.LOCK).exists()
    assert watchdog.status_path(watchdog.STATUS_JSON).exists()
    assert sum("first pass" in ln for ln in lines) == 1


def test_the_loop_submits_its_successor_unless_it_is_bounded(tmp_path, wslurm, monkeypatch):
    _chain(tmp_path)
    wslurm.add("777", "pm-watchdog", "RUNNING", start=time.time() - 3600)
    monkeypatch.setenv("SLURM_JOB_ID", "777")
    monkeypatch.setattr(launcher, "job_end_time", lambda job=None: time.time() + 60)
    n = len(wslurm.sbatches())
    assert watchdog.run_loop(every_s=0.0, max_cycles=5, out=_quiet) == 0
    assert len(wslurm.sbatches()) == n                  # bounded: no successor
    monkeypatch.setenv("SLURM_JOB_NAME", "bash")        # by hand, in an interactive job
    assert watchdog.run_loop(every_s=0.0, out=_quiet) == 0
    assert len(wslurm.sbatches()) == n
    monkeypatch.setenv("SLURM_JOB_NAME", "pm-watchdog")
    assert watchdog.run_loop(every_s=0.0, out=_quiet) == 0
    args, script = wslurm.sbatches()[-1]
    assert "--job-name=pm-watchdog" in args and "--dependency=afterany:777" in args
    assert "scripts/pm watchdog --loop" in script
    assert "--partition=pi_fiete,ou_bcs_normal" in args and "--time=6:00:00" in args
    assert "--partition" not in script and "--widen-pi-evelina9" not in script
    # A job submitted on other partitions, with another limit and pi_evelina9
    # widening, hands them all on.
    wslurm.finish(str(wslurm.next))
    monkeypatch.setattr(watchdog, "WIDEN_HELD", True)
    assert watchdog.run_loop(every_s=0.0, partition="ou_bcs_normal", time_min=1440,
                             out=_quiet) == 0
    args, script = wslurm.sbatches()[-1]
    assert "--partition=ou_bcs_normal" in args
    assert "--partition ou_bcs_normal --time-min 1440 --widen-pi-evelina9" in script


def test_the_watchdog_job_takes_other_partitions_within_their_limits(tmp_path, wslurm):
    far = W0 - 10 * 86400
    args = watchdog.watchdog_args(name="pm-watchdog", partition="pi_fiete,ou_bcs_normal",
                                  time_min=1440, now=far)
    assert "--partition=pi_fiete,ou_bcs_normal" in args and "--time=24:00:00" in args
    with pytest.raises(launcher.LaunchError, match="not a comma-separated list"):
        watchdog.watchdog_args(name="pm-watchdog", partition="pi_fiete; scancel -u x", now=far)
    with pytest.raises(launcher.LaunchError, match="mit_normal_gpu's limit of 360"):
        watchdog.watchdog_args(name="pm-watchdog", partition="pi_fiete,mit_normal_gpu",
                               time_min=1440, now=far)
    with pytest.raises(launcher.LaunchError, match="ou_bcs_normal's limit of 1440"):
        watchdog.watchdog_args(name="pm-watchdog", time_min=1441, now=far)
    assert watchdog.main(["watchdog", "--submit", "--partition", "pi_fiete,mit_normal_gpu",
                          "--time-min", "1440"]) == 1
    assert not wslurm.sbatches()


def test_the_watchdog_job_fits_the_maintenance_window(tmp_path, wslurm, monkeypatch):
    args = watchdog.watchdog_args(name="pm-watchdog", now=W0 - 2 * 86400)
    for a in ("--job-name=pm-watchdog", "--partition=pi_fiete,ou_bcs_normal",
              "--cpus-per-task=1", "--mem=2G", "--no-requeue", "--time=6:00:00"):
        assert a in args
    near = W0 - 3 * 3600
    fit = launcher.fit_window(360, 60, now=datetime.fromtimestamp(near))
    assert fit.action == "shortened"
    assert f"--time={fit.time_min // 60}:{fit.time_min % 60:02d}:00" in watchdog.watchdog_args(
        name="pm-watchdog", now=near)
    held = watchdog.watchdog_args(name="pm-watchdog", now=W0 + 3600)
    assert "--begin=2026-12-15T21:00:00" in held and "--time=6:00:00" in held

    monkeypatch.setattr(launcher, "tree_code", _TREE_CODE)
    plain = tmp_path / "not_a_snapshot"
    plain.mkdir()
    with pytest.raises(launcher.LaunchError, match="not a code snapshot"):
        watchdog.submit_watchdog(code_dir=plain, out=_quiet)
    snap = tmp_path / "snap"
    snap.mkdir()
    (snap / "GIT_COMMIT").write_text(json.dumps({"sha": SHA, "branch": "b", "dirty": False}))
    job = watchdog.submit_watchdog(code_dir=snap, out=_quiet)
    args, script = wslurm.sbatches()[-1]
    assert "--job-name=pm-watchdog" in args and "--partition=pi_fiete,ou_bcs_normal" in args
    assert f"cd {snap}" in script and f"PM_ROOT={paths.root()}" in script
    assert "scripts/pm watchdog --loop --every 600 --job-name pm-watchdog" in script
    with pytest.raises(launcher.LaunchError, match="is live"):
        watchdog.submit_watchdog(code_dir=snap, out=_quiet)
    succ = watchdog.submit_watchdog(code_dir=snap, after=job, out=_quiet)
    assert f"--dependency=afterany:{job}" in wslurm.sbatches()[-1][0] and succ != job
    assert "--heartbeat-stale-min" not in wslurm.sbatches()[-1][1]
    # A smoke's shorter stale threshold goes with the job and its successor.
    monkeypatch.setattr(watchdog, "HEARTBEAT_STALE_S", 240.0)
    wslurm.finish(job)
    wslurm.finish(succ)
    last = watchdog.submit_watchdog(code_dir=snap, time_min=60, max_cycles=30, out=_quiet)
    args, script = wslurm.sbatches()[-1]
    assert "--heartbeat-stale-min 4 --max-cycles 30" in script and "--time=1:00:00" in args
    wslurm.finish(last)


def test_a_dry_run_submit_makes_no_snapshot(tmp_path, wslurm, monkeypatch, capsys):
    # main() sets the module's WIDEN_HELD; this puts it back after the test.
    monkeypatch.setattr(watchdog, "WIDEN_HELD", False)
    made = []

    def snapshot(*a, **k):
        made.append(a)
        raise launcher.LaunchError("no snapshot in this test")

    monkeypatch.setattr(launcher, "snapshot", snapshot)
    assert watchdog.main(["watchdog", "--submit", "--dry-run", "--widen-pi-evelina9"]) == 0
    out = capsys.readouterr().out
    assert made == [] and not wslurm.sbatches()
    assert "would make a code snapshot (scripts/snapshot_code.sh)" in out
    assert "sbatch --job-name=pm-watchdog" in out and "--widen-pi-evelina9" in out
    # Without --dry-run the snapshot comes first.
    assert watchdog.main(["watchdog", "--submit"]) == 1
    assert len(made) == 1 and not wslurm.sbatches()


# ---------------------------------------------------------------------------
# A full pool, the pool's file count and the results copy (B8 round 7)
# ---------------------------------------------------------------------------

_SCRATCH_LOGS = watchdog.SCRATCH_LOGS          # read at import, before the fixture
_HOME_LOGS = watchdog.HOME_LOGS


def _store_files() -> set[str]:
    """Every file and directory under PM_ROOT and CLS_RUNS."""
    out: set[str] = set()
    for root in (paths.root(), cls_paths.RUNS_ROOT):
        for dirpath, dirs, files in os.walk(root):
            out.update(os.path.join(dirpath, n) for n in dirs + files)
    return out


def _events_exist() -> None:
    """status/events.log exists, as in the real store: one earlier event."""
    _wd().event("note", reason="an earlier event", action="none")


def _watchdog_job(wslurm, monkeypatch, job: str, end_in_s: float) -> None:
    """This process is the watchdog's job ``job``, whose limit ends in
    ``end_in_s`` seconds."""
    wslurm.add(job, "pm-watchdog", "RUNNING", start=time.time() - 3600)
    monkeypatch.setenv("SLURM_JOB_ID", job)
    monkeypatch.setenv("SLURM_JOB_NAME", "pm-watchdog")
    end = time.time() + end_in_s
    monkeypatch.setattr(launcher, "job_end_time", lambda job=None: end)


def test_a_pass_on_a_full_pool_alerts_with_no_new_file(tmp_path, wslurm, full_pool, capsys):
    """2026-12-10: the pool at its file quota refuses the temporary files of
    the state and status.json with EDQUOT. The pass alerts on stderr and in
    events.log, which exists, names the quota, makes no new file and leaves
    status.json and the state as the last pass wrote them. A stalled link
    is not cancelled while its cancel cannot be recorded first. With no
    events.log the alert goes to stderr only. Once the pool has room, the
    next pass cancels the link, and `pm status` shows the alerts written
    after its status.json."""
    batch = _chain(tmp_path)
    _pass()
    _start_link(wslurm, "5001", batch, started_ago=watchdog.HEARTBEAT_STALE_S + 600)
    _events_exist()
    status = watchdog.status_path(watchdog.STATUS_JSON).read_bytes()
    state = watchdog.status_path(watchdog.STATE_JSON).read_bytes()
    before = _store_files()
    capsys.readouterr()
    full_pool()
    w = watchdog.run_pass(_wd())
    full_pool(False)
    assert len(w.no_room) == 2 and {e.errno for e in w.no_room} == {errno.EDQUOT}
    assert _store_files() == before
    assert watchdog.status_path(watchdog.STATUS_JSON).read_bytes() == status
    assert watchdog.status_path(watchdog.STATE_JSON).read_bytes() == state
    assert not [a for a in wslurm.actions() if a[0] == "scancel"]
    (al,) = _events("alert")
    assert al["reason"].startswith("a watchdog pass hit EDQUOT (Disk quota exceeded) writing ")
    assert ".watchdog_state.json." in al["reason"]
    assert "the pool's per-user file limit, POOL_FILE_LIMIT, is 1,100,000 files" in al["reason"]
    assert str(watchdog.SCRATCH_LOGS) in al["action"] and len(al["refused"]) == 2
    assert capsys.readouterr().err.count("pm watchdog ALERT: a watchdog pass hit EDQUOT") == 1
    # No events.log: stderr only, and still no new file.
    os.remove(watchdog.status_path(watchdog.EVENTS_LOG))
    before = _store_files()
    full_pool()
    w = watchdog.run_pass(_wd())
    full_pool(False)
    assert w.no_room and _store_files() == before
    assert "pm watchdog ALERT: a watchdog pass hit EDQUOT" in capsys.readouterr().err
    # Room again: the stalled link is cancelled.
    _events_exist()
    _pass()
    assert ["scancel", "5001"] in wslurm.actions()
    # pm status lists alerts written after its status.json.
    p = watchdog.status_path(watchdog.STATUS_JSON)
    st = json.loads(p.read_text())
    store.atomic_write_json(p, dict(st, updated="2026-12-10T08:00:00+00:00"))
    full_pool()
    watchdog.run_pass(_wd())
    full_pool(False)
    capsys.readouterr()
    assert watchdog.main(["status"]) == 0
    out = capsys.readouterr().out
    assert "ALERTS AFTER THIS STATUS (1, from " in out and "a watchdog pass hit EDQUOT" in out


def test_after_a_pass_on_a_full_pool_the_successor_logs_on_scratch(tmp_path, wslurm,
                                                                   monkeypatch, full_pool):
    """Job 32512245 FAILED at once: Slurm could not open its log on the full
    pool, and the chain died. A job whose pass hit the quota gives its
    successor a log under SCRATCH_LOGS (made if missing) with the pool
    still full; a job whose passes had room keeps CLS_RUNS's logs."""
    _chain(tmp_path)
    _events_exist()
    _watchdog_job(wslurm, monkeypatch, "777", 60.0)
    assert watchdog.run_loop(every_s=0.0, out=_quiet) == 0
    args, _script = wslurm.sbatches()[-1]
    assert f"--output={cls_paths.logs_dir() / 'pm_%j.out'}" in args
    assert not watchdog.SCRATCH_LOGS.exists()
    wslurm.finish(str(wslurm.next))
    real_pass = watchdog.run_pass

    def pass_on_a_full_pool(w):
        full_pool()                      # after the lock; full from here to the end
        return real_pass(w)

    monkeypatch.setattr(watchdog, "run_pass", pass_on_a_full_pool)
    lines: list[str] = []
    assert watchdog.run_loop(every_s=0.0, out=lines.append) == 0
    args, _script = wslurm.sbatches()[-1]
    assert f"--output={watchdog.SCRATCH_LOGS / 'pm_%j.out'}" in args
    assert "--dependency=afterany:777" in args and watchdog.SCRATCH_LOGS.is_dir()
    assert any(f"log {watchdog.SCRATCH_LOGS}/pm_{wslurm.next}.out" in ln for ln in lines)
    assert len(_events("alert")) == 1


def test_the_successor_logs_off_the_pool_after_a_refused_write_or_under_10k_files(
        tmp_path, wslurm, full_pool, capsys):
    """successor_log_dir: CLS_RUNS's logs (None) unless a write was refused
    for room or the last reading is under the lowest alert floor; then
    SCRATCH_LOGS, or HOME_LOGS when scratch takes no new file (scratch was
    full too on 2026-12-10), each probed with a file it makes and removes.
    With neither, an alert and None. SCRATCH_LOGS is on scratch and
    HOME_LOGS in home, neither on the pool."""
    s, h = watchdog.SCRATCH_LOGS, watchdog.HOME_LOGS
    assert watchdog.successor_log_dir(False, None) is None
    assert watchdog.successor_log_dir(False, 10_000) is None and not s.exists()
    assert watchdog.successor_log_dir(False, 9_999) == s and os.listdir(s) == []
    assert watchdog.successor_log_dir(True, 500_000) == s
    other = tmp_path / "other" / "logs"            # submit_watchdog makes a log_dir it is given
    job = watchdog.submit_watchdog(code_dir=launcher.REPO_ROOT, log_dir=other, out=_quiet)
    assert other.is_dir() and f"--output={other / 'pm_%j.out'}" in wslurm.sbatches()[-1][0]
    wslurm.finish(job)
    _events_exist()
    full_pool(also=[s.parent])
    assert watchdog.successor_log_dir(True, None) == h and os.listdir(h) == []
    full_pool(also=[s.parent, h.parent])
    capsys.readouterr()
    assert watchdog.successor_log_dir(True, None) is None
    (al,) = _events("alert")
    assert al["reason"] == (f"no file system has room for the watchdog successor's log: "
                            f"neither {s} nor {h} takes a new file")
    assert "pm watchdog ALERT: no file system has room" in capsys.readouterr().err
    assert str(_SCRATCH_LOGS).startswith("/orcd/scratch/")
    assert str(_HOME_LOGS).startswith(str(Path.home()))
    for d in (_SCRATCH_LOGS, _HOME_LOGS):
        assert not str(d).startswith(str(cls_paths.DEFAULT_RUNS_ROOT))


def test_a_job_with_no_room_for_its_lock_waits_then_hands_on(tmp_path, wslurm, monkeypatch,
                                                             full_pool, capsys):
    """A successor that starts on a full pool cannot create the lock file
    its predecessor removed. It alerts once, tries every LOCK_RETRY_S until
    SUCCESSOR_MARGIN_S before its limit, then submits its own successor,
    logging under SCRATCH_LOGS, alerts that it gave up and exits with no
    pass (LockNoRoom). When the pool frees during the wait, it takes the
    lock and runs its passes."""
    _chain(tmp_path)
    _events_exist()
    monkeypatch.setattr(watchdog, "LOCK_RETRY_S", 0.2)
    _watchdog_job(wslurm, monkeypatch, "888", watchdog.SUCCESSOR_MARGIN_S + 1.0)
    real_take = watchdog.take_watchdog_lock
    tries: list[int] = []

    def take():
        tries.append(1)
        return real_take()

    monkeypatch.setattr(watchdog, "take_watchdog_lock", take)
    full_pool()
    capsys.readouterr()
    with pytest.raises(watchdog.LockNoRoom, match="EDQUOT"):
        watchdog.run_loop(every_s=0.0, out=_quiet)
    assert len(tries) >= 3
    args, _script = wslurm.sbatches()[-1]
    job = str(wslurm.next)
    assert f"--output={watchdog.SCRATCH_LOGS / 'pm_%j.out'}" in args
    assert "--dependency=afterany:888" in args
    first, gave_up = _events("alert")
    assert "could not take its lock: cannot create" in first["reason"]
    assert "EDQUOT" in first["reason"] and "gave up on its lock" in gave_up["reason"]
    assert f"its successor, job {job}, logs in {watchdog.SCRATCH_LOGS} and" in gave_up["action"]
    assert not watchdog.status_path(watchdog.LOCK).exists()
    assert not watchdog.status_path(watchdog.STATUS_JSON).exists()        # no pass ran
    assert capsys.readouterr().err.count("pm watchdog ALERT") == 2
    # The pool frees during the wait: the lock, then the pass.
    wslurm.finish(job)
    tries.clear()

    def take_then_room():
        tries.append(1)
        if len(tries) == 3:
            full_pool(False)
        return real_take()

    monkeypatch.setattr(watchdog, "take_watchdog_lock", take_then_room)
    _watchdog_job(wslurm, monkeypatch, "889", watchdog.SUCCESSOR_MARGIN_S + 60.0)
    assert watchdog.run_loop(every_s=0.0, max_cycles=1, out=_quiet) == 0
    assert len(tries) == 3 and watchdog.status_path(watchdog.STATUS_JSON).exists()
    assert len(_events("alert")) == 3 and not watchdog.status_path(watchdog.LOCK).exists()


def test_a_successor_that_cannot_be_submitted_is_an_alert(tmp_path, wslurm, monkeypatch):
    _chain(tmp_path)
    _events_exist()
    _watchdog_job(wslurm, monkeypatch, "777", 60.0)

    def refuse(**kw):
        raise launcher.LaunchError("sbatch refused: no partition")

    monkeypatch.setattr(watchdog, "submit_watchdog", refuse)
    lines: list[str] = []
    assert watchdog.run_loop(every_s=0.0, out=lines.append) == 0
    (al,) = _events("alert")
    assert al["reason"] == ("the watchdog's job could not submit its successor: sbatch "
                            "refused: no partition")
    assert "the chain ends with this job" in al["action"]
    assert any("NO SUCCESSOR" in ln for ln in lines)


def test_the_pool_file_count_alerts_below_50k_and_again_below_10k(tmp_path, wslurm,
                                                                  monkeypatch, capsys):
    """Each pass reads the used file count of the store's file system into
    status.json and alerts once when the headroom under POOL_FILE_LIMIT
    falls below 50,000, once more below 10,000, and again once it was back
    over a floor. A reading past both floors at once alerts once, naming
    10,000, and counts as past both. Exactly 50,000 left is not below.
    No reading, no alert."""
    _chain(tmp_path)
    limit = watchdog.POOL_FILE_LIMIT
    readings = iter([limit - 50_000, limit - 49_000, limit - 45_000, limit - 9_000,
                     limit - 8_000, limit - 30_000, limit - 9_500, limit - 60_000,
                     limit - 5_000, limit - 30_000, None])
    asked: list = []
    monkeypatch.setattr(watchdog, "pool_files_used",
                        lambda path: asked.append(path) or next(readings))
    floors = []
    for _ in range(9):
        n = len(_events("alert"))
        _pass()
        floors.append([re.search(r"less than ([\d,]+) left", a["reason"]).group(1)
                       for a in _events("alert")[n:]])
    assert floors == [[], ["50,000"], [], ["10,000"], [], [], ["10,000"], [], ["10,000"]]
    assert set(asked) == {watchdog.store_root()}
    al = _events("alert")[-1]
    assert al["reason"] == (f"the store's file system ({watchdog.store_root()}) has 1,095,000 "
                            "files in use (df -i), 5,000 under the pool's per-user limit of "
                            "1,100,000 (POOL_FILE_LIMIT): less than 10,000 left")
    st = json.loads(watchdog.status_path(watchdog.STATUS_JSON).read_text())
    assert st["pool_files"] == {"path": watchdog.store_root(), "used": limit - 5_000,
                                "limit": limit, "headroom": 5_000,
                                "alerts_below": [50_000, 10_000]}
    assert st["needs_person"][-1] == al and st["recent_person_reports"][-1] == al
    capsys.readouterr()
    assert watchdog.main(["status"]) == 0
    assert "pool files: 1,095,000 in use, 5,000 under the limit of 1,100,000  LOW" in \
        capsys.readouterr().out
    for _ in range(2):
        _pass()
    st = json.loads(watchdog.status_path(watchdog.STATUS_JSON).read_text())
    assert st["pool_files"]["used"] is None and len(_events("alert")) == 4


def test_no_room_reads_causes_and_append_existing_makes_no_file(tmp_path):
    """no_room finds EDQUOT or ENOSPC in an exception or the ones it came
    from; append_existing writes only to a file that exists."""
    q = OSError(errno.EDQUOT, "Disk quota exceeded", "/pool/x")
    try:
        try:
            raise q
        except OSError as exc:
            raise launcher.LaunchError("submit failed") from exc
    except launcher.LaunchError as exc:
        assert watchdog.no_room(exc) is q
    assert watchdog.no_room(OSError(errno.ENOSPC, "No space left on device")).errno == \
        errno.ENOSPC
    assert watchdog.no_room(OSError(errno.EIO, "I/O")) is None and watchdog.no_room(None) is None
    p = tmp_path / "events.log"
    assert not watchdog.append_existing(p, "a\n") and not p.exists()
    p.write_text("")
    assert watchdog.append_existing(p, "a\n") and watchdog.append_existing(p, "b\n")
    assert p.read_text() == "a\nb\n"


def test_pool_files_used_reads_what_df_i_reads(tmp_path, monkeypatch):
    """IUsed of df -i: statvfs's file count less its free files; None when
    statvfs fails or the file system reports no file count."""
    df = subprocess.run(["df", "-iP", str(tmp_path)], capture_output=True, text=True,
                        check=True).stdout.splitlines()[1].split()
    used = _POOL_FILES_USED(tmp_path)
    assert isinstance(used, int) and abs(used - int(df[2])) <= max(1000, int(df[2]) // 100)
    fake = types.SimpleNamespace(f_files=953_383_919, f_ffree=952_283_828)
    monkeypatch.setattr(watchdog.os, "statvfs", lambda p: fake)
    assert _POOL_FILES_USED("/x") == 1_100_091
    fake.f_files = 0
    assert _POOL_FILES_USED("/x") is None

    def stale(p):
        raise OSError(errno.ESTALE, "Stale file handle")

    monkeypatch.setattr(watchdog.os, "statvfs", stale)
    assert _POOL_FILES_USED("/x") is None


@dataclass(frozen=True)
class _Sync:
    """B20 round 3's SyncStatus: the fields its docstring keeps for B8."""
    record: str | None
    outcome: str | None
    ok: bool
    pushed: bool
    finished: datetime | None
    error: str | None
    last_pushed: datetime | None


_REC = "/store/status/results_sync/sync_20261210T060102.000000Z_9.json"


def _hours_ago(now: float, h: float) -> datetime:
    return datetime.fromtimestamp(now, timezone.utc) - timedelta(hours=h)


def test_the_results_sync_hook_reads_b20s_module_when_it_is_there(monkeypatch):
    """results_sync_status: None while the tree has no results_sync module
    (B20 has not landed), else that module's latest_status()."""
    name = "analysis.paper_memory.results_sync"
    monkeypatch.setitem(sys.modules, name, None)
    assert _RESULTS_SYNC_STATUS() is None
    st = _Sync(None, None, False, False, None, None, None)
    stub = types.ModuleType(name)
    stub.latest_status = lambda: st
    monkeypatch.setitem(sys.modules, name, stub)
    assert _RESULTS_SYNC_STATUS() is st

    def broken(n):                       # the module is there, a module it needs is not
        raise ModuleNotFoundError("No module named 'gitlib'", name="gitlib")

    monkeypatch.setattr(watchdog.importlib, "import_module", broken)
    with pytest.raises(ModuleNotFoundError, match="gitlib"):
        _RESULTS_SYNC_STATUS()


def test_results_sync_problems_and_their_keys():
    """A sync not ok is reported once per record; a last push over 30 h
    old, or none at all, once a day. B20 round 4's SyncStatus gives its own
    reason, which the report uses."""
    now = time.time()
    day = datetime.fromtimestamp(now, timezone.utc).strftime("%Y-%m-%d")
    p = watchdog.results_sync_problem
    assert p(None, now) is None
    ago = _hours_ago(now, 2)
    assert p(_Sync(_REC, "committed", True, True, ago, None, ago), now) is None
    assert p(_Sync(_REC, "push refused", False, False, ago, "rejected", _hours_ago(now, 25)),
             now) == ("sync_20261210T060102.000000Z_9.json|push refused|",
                      f"the nightly results copy is not in order: the latest sync ({_REC}) "
                      "ended push refused: rejected")
    old = _hours_ago(now, 31)
    key, why = p(_Sync(_REC, "unchanged", True, True, old, None, old), now)
    assert key == f"sync_20261210T060102.000000Z_9.json|unchanged|{day}"
    assert why == (f"the nightly results copy is not in order: the last push went through at "
                   f"{old.isoformat()}, 31 h ago (RESULTS_SYNC_MAX_AGE_S is 30 h)")
    assert p(_Sync(None, None, False, False, None, None, None), now) == (
        f"none|None|{day}", "the nightly results copy is not in order: no sync has written "
        "a record")
    r4 = types.SimpleNamespace(record=None, outcome=None, ok=False, pushed=False, finished=None,
                               error=None, last_pushed=None, reason="no push went through in "
                               "the 31 h since the chain was started")
    assert p(r4, now)[1] == ("the nightly results copy is not in order: no push went through "
                             "in the 31 h since the chain was started")
    started = types.SimpleNamespace(**dict(vars(r4), ok=True, reason=None))
    assert p(started, now) is None
    stale = types.SimpleNamespace(**dict(vars(r4), last_pushed=old, reason="no push went "
                                         "through for 31 h"))
    assert p(stale, now) == (f"none|None|{day}", "the nightly results copy is not in order: "
                             "no push went through for 31 h")


def test_a_results_copy_not_in_order_is_an_alert_once_per_key(tmp_path, wslurm, monkeypatch):
    _chain(tmp_path)
    now = time.time()
    ago = _hours_ago(now, 2)
    sync = {"st": _Sync(_REC, "committed", True, True, ago, None, ago)}
    monkeypatch.setattr(watchdog, "results_sync_status", lambda: sync["st"])
    _pass()
    assert not _events("alert")
    sync["st"] = _Sync(_REC.replace("_9", "_10"), "git failed", False, False, ago,
                       "fatal: bad object", ago)
    for _ in range(2):
        _pass()
    (al,) = _events("alert")
    assert al["reason"].endswith("ended git failed: fatal: bad object")
    assert "scripts/pm results-sync --status" in al["action"]
    sync["st"] = _Sync(_REC.replace("_9", "_11"), "failed", False, False, ago, "OSError", ago)
    _pass()
    assert len(_events("alert")) == 2


def test_hostlists_and_failure_text():
    assert watchdog.expand_hostlist("node[3806,3809-3811],gpu7") == [
        "node3806", "node3809", "node3810", "node3811", "gpu7"]
    assert watchdog.expand_hostlist("node0[08-10]") == ["node008", "node009", "node010"]
    assert watchdog.expand_hostlist("") == []
    cf = watchdog.classify_failure
    assert cf("torch.OutOfMemoryError: CUDA out of memory.", ran_before=True)[0] == "infra"
    assert cf("torch.OutOfMemoryError: CUDA out of memory.", ran_before=False)[0] == "code"
    assert cf("RuntimeError: CUDA error: uncorrectable ECC error encountered",
              ran_before=False)[0] == "infra"
    assert cf("OSError: [Errno 116] Stale file handle", ran_before=False)[0] == "infra"
    assert cf("ValueError: no", ran_before=True) == ("code", "a code error (ValueError: no)")
    text = ("x\nTraceback (most recent call last):\n  File \"a\", line 1\n    f()\n"
            "KeyError: 'arena'\nlater output\n")
    assert watchdog.last_exception(text) == "KeyError: 'arena'"
    assert watchdog.last_exception("no traceback here") is None
    assert launcher.limit_seconds("7-00:00:00") == 7 * 86400
