"""B8: the watchdog (runbook §9). CPU only. Slurm is ``WatchSlurm``, the
launcher tests' FakeSlurm with squeue's ``-O`` columns, sacct, scancel and
scontrol added; PM_ROOT and CLS_RUNS are temporary directories. Most tests
write a link's chain events, manifest and heartbeat directly, as run_link
and the trainer would; one runs the fake trainer for real and makes it hang.
"""
from __future__ import annotations

import ast
import contextlib
import getpass
import json
import os
import signal
import socket
import threading
import time
from datetime import datetime
from pathlib import Path

import pytest

from analysis.paper_memory import cli, launcher, paths, store, watchdog
from analysis.paper_memory.tests.fixtures_b4b5 import repo_contract  # noqa: F401
from analysis.paper_memory.tests.test_launcher import (  # noqa: F401
    RID, SHA, FakeSlurm, _launch, _link, _missing_causes, _only_batch, _plan_protocol, _quiet,
    _runs_root, _store_bytes, _training, _tranche, _worker, _writable_tmp, ckpt)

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
    ``acct``), ``scancel`` (the job leaves squeue and its accounting record
    reads ``CANCELLED by <uid>``; ``on_cancel[job]`` runs first, as the
    signal reaching the job's processes) and ``scontrol update`` of a
    partition list, a time limit or an exclude list."""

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
            ids = cmd[cmd.index("-j") + 1].split(",")
            out = "".join("|".join(r[f] for f in watchdog.SACCT_FIELDS) + "\n"
                          for j in ids for r in self.acct.get(j, []))
            return launcher.subprocess.CompletedProcess(cmd, 0, out, "")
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


_REAL_ROOT = paths.root


@pytest.fixture(autouse=True)
def _store_stays_temporary(pm_root, tmp_path):
    """Stop a test before it reads or writes a store outside its temporary
    directory. ``monkeypatch.undo()`` also undoes conftest's PM_ROOT and
    SLURM_* changes, and the rest of the test then runs against the real store
    and the real Slurm: on 2026-12-04 a draft of a test here wrote
    status/status.json and status/watchdog_state.json into the real store that
    way (the coordinator moved both to status/retired_b8_test_20261204T110319Z/).

    Every store path this process computes, the watchdog's status files
    included, comes from ``paths.root()``, read at call time (no module
    keeps one from import time), and a subprocess the test starts inherits
    PM_ROOT after the launcher has read the run's records through it. This
    fixture wraps ``paths.root`` with its own MonkeyPatch, which a test's
    ``monkeypatch.undo()`` does not undo, and fails the test
    (``pytest.fail``, a BaseException that the watchdog's ``except
    Exception`` cannot swallow) when the root resolves outside
    ``tmp_path``. The path is computed, never touched, so the failure comes
    before any write of any file."""
    left: list[Path] = []

    def root() -> Path:
        r = _REAL_ROOT()
        if r != tmp_path and tmp_path not in r.parents:
            left.append(r)
            pytest.fail(f"the store resolved to {r}, outside this test's {tmp_path} (did the "
                        "test undo conftest's PM_ROOT?)", pytrace=True)
        return r

    guard = pytest.MonkeyPatch()
    guard.setattr(paths, "root", root)
    try:
        yield left
    finally:
        guard.undo()
    assert not left, f"the store resolved outside the test's directory: {left}"
    assert os.environ.get("PM_ROOT") == str(pm_root), "PM_ROOT left the test's store"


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
    _chain(tmp_path)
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
        ["scontrol", "update", "JobId=5001",
         "Partition=ou_bcs_normal,pi_fiete,mit_normal_gpu,pi_evelina9"]]
    assert len(_events("partitions")) == 1
    assert len(_events("wait")) == 1                    # listed already: said once
    assert "adds mit_normal_gpu,pi_evelina9" in _events("partitions")[0]["reason"]


def test_widening_respects_partition_limits_and_caps(tmp_path, wslurm):
    batch = _chain(tmp_path)
    _set_overflow(batch, "smoke-train", ["mit_normal_gpu"])
    _pass()
    old = time.time() - 2 * 3600
    # A 7 h limit does not fit mit_normal_gpu's 6 h.
    wslurm.set("5001", reason="Resources", submit=old, eligible=old, limit_min=420)
    _pass()
    assert [a[3] for a in wslurm.actions() if a[0] == "scontrol"] == [
        "Partition=ou_bcs_normal,pi_fiete,pi_evelina9"]
    # A QOS cap needs nothing, however long.
    wslurm.calls.clear()
    wslurm.set("5001", reason="QOSMaxGRESPerUser", partition="ou_bcs_normal,pi_fiete")
    _pass()
    assert not wslurm.actions()


def test_a_worker_pending_an_hour_gains_pi_evelina9(tmp_path, ckpt, wslurm):
    _plan_protocol(tmp_path, ckpt, protocol_seeds=[0, 1], name="B8-wide")
    rc, _ = _launch(tmp_path / "B8-wide.yaml", k=1)
    (wjob,) = [j for j, (n, _s) in wslurm.jobs.items() if n == "pm-worker-B8-wide-1"]
    _pass()
    old = time.time() - 2 * 3600
    wslurm.set(wjob, reason="Priority", submit=old, eligible=old)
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


def test_stall_rules_on_synthetic_heartbeats():
    now = time.time()
    hb = {"job": "42", "restart": 0, "unix": now - 21 * 60, "state": "running", "update": 9}
    sr = watchdog.stall_reason
    assert "21.0 min old" in sr(_job(), hb, [], role="train", rate=None, now=now)
    assert sr(_job(), dict(hb, unix=now - 19 * 60), [], role="train", rate=None, now=now) is None
    # Another job's heartbeat is no sign of this one's life.
    other = dict(hb, job="41", unix=now)
    assert "no heartbeat of its own" in sr(_job(), other, [], role="train", rate=None, now=now)
    assert sr(_job(start_ago=600), other, [], role="train", rate=None, now=now) is None
    assert "no heartbeat" in sr(_job(restarts=1), dict(hb, unix=now), [], role="train",
                                rate=None, now=now)

    fresh = dict(hb, unix=now)
    # Throughput: under half the type's rate over 30 minutes.
    slow = [[now - 1800 + 600 * k, 40 * 600 * k, 90.0, "running"] for k in range(4)]
    assert "40.0 steps/s" in sr(_job(), fresh, slow, role="train", rate=100.0, now=now)
    ok = [[s[0], 60 * 600 * k, 90.0, "running"] for k, s in enumerate(slow)]
    assert sr(_job(), fresh, ok, role="train", rate=100.0, now=now) is None
    assert sr(_job(), fresh, slow, role="train", rate=None, now=now) is None   # no rate, no rule
    assert sr(_job(), fresh, slow[1:], role="train", rate=100.0, now=now) is None  # 20 min only

    # GPU: under 10% for 15 minutes, for a training only.
    idle = [[now - 1200 + 600 * k, 1000 * k, 3.0, "running"] for k in range(3)]
    assert "under 10%" in sr(_job(), fresh, idle, role="train", rate=None, now=now)
    assert sr(_job(), fresh, idle, role="worker", rate=None, now=now) is None
    assert sr(_job(), fresh, idle[1:], role="train", rate=None, now=now) is None  # 10 min
    busy_mid = [idle[0], [idle[1][0], 1000, 50.0, "running"], idle[2]]
    assert sr(_job(), fresh, busy_mid, role="train", rate=None, now=now) is None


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
    rs = _events("resubmit")[0]
    assert (rs["job"], rs["run_id"], rs["new_job"]) == ("5001", RID, "5002")
    assert "submitted link 2 as job 5002" in rs["action"]
    n = len(wslurm.actions())
    _pass()
    assert len(wslurm.actions()) == n

    # Link 2 stalls on the same node: the node goes on the exclude list,
    # and link 3, pending, gets it.
    _start_link(wslurm, "5002", batch, started_ago=40 * 60, node="node7")
    _beat(paths.run_dir(RID), "5002", time.time() - 25 * 60)
    _pass()
    excl = json.loads(watchdog.status_path(watchdog.EXCLUDE_JSON).read_text())["nodes"]
    assert list(excl) == ["node7"] and [s["job"] for s in excl["node7"]["stalls"]] == [
        "5001", "5002"]
    assert [e["job"] for e in _wd_submissions()] == ["5002", "5003"]
    _pass()
    assert ["scontrol", "update", "JobId=5003", "ExcNodeList=node7"] in wslurm.actions()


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


def test_a_hung_trainer_is_cancelled_and_its_chain_goes_on(tmp_path, wslurm, monkeypatch):
    """The fake trainer stops its heartbeat at u2 and hangs. The watchdog
    finds the stale heartbeat, cancels the link (the signal kills the
    trainer, the link records unclear), and submits link 2, which continues
    from u1. Link 2 ends LINK_DONE and chains link 3 itself; the watchdog
    leaves that alone, and the run completes."""
    monkeypatch.setattr(watchdog, "HEARTBEAT_STALE_S", 3.0)
    batch = _chain(tmp_path, extra=["--hang_at", "2"])
    _pass()
    job = "5001"
    wslurm.run(job, start=time.time(), node="node5")
    hung = paths.run_dir(RID) / "ckpts" / "hung"
    errors: list[BaseException] = []
    pid: list[int] = []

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
                os.kill(pid[0], signal.SIGTERM)
                deadline = time.time() + 30
                while not link_ended() and time.time() < deadline:
                    time.sleep(0.1)

            wslurm.on_cancel[job] = signal_the_job
            time.sleep(3.5)
            _pass()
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


def test_a_gpu_idle_for_15_minutes_stalls_a_training(tmp_path, wslurm):
    batch = _chain(tmp_path)
    t0 = time.time()
    _pass(clock=lambda: t0)
    _start_link(wslurm, "5001", batch, started_ago=0)
    wslurm.set("5001", start=t0)
    for k, util in enumerate([3.0, 2.0, 4.0]):
        t = t0 + 600 * (k + 1)
        _beat(paths.run_dir(RID), "5001", t - 30, update=k + 1, env_steps=100 * (k + 1),
              gpu_util=util)
        _pass(clock=lambda t=t: t)
        assert (["scancel", "5001"] in wslurm.actions()) == (k == 2)
    (st,) = _events("stall")
    assert "GPU utilisation" in st["reason"]


@pytest.mark.parametrize("per_s,stalls", [(40, True), (60, False)])
def test_throughput_under_half_the_types_rate_for_30_minutes_stalls(tmp_path, wslurm, per_s,
                                                                   stalls):
    batch = _chain(tmp_path)
    store.atomic_write_json(watchdog.status_path(watchdog.RATES_JSON),
                            {"profiles": {"smoke-train": 100.0}})
    t0 = time.time()
    _pass(clock=lambda: t0)
    _start_link(wslurm, "5001", batch, started_ago=0)
    wslurm.set("5001", start=t0)
    for k in range(4):
        t = t0 + 600 * (k + 1)
        _beat(paths.run_dir(RID), "5001", t - 30, update=k, env_steps=per_s * 600 * k,
              gpu_util=90.0)
        _pass(clock=lambda t=t: t)
        assert (["scancel", "5001"] in wslurm.actions()) == (stalls and k == 3)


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
    _pass()
    assert len(wslurm.sbatches()) == 1 and not _events("resubmit")


def test_nothing_is_decided_when_squeue_or_sacct_cannot_answer(tmp_path, wslurm):
    batch = _chain(tmp_path)
    # A first pass that squeue does not answer leaves no state, so the next
    # pass is the first one.
    wslurm.fail_squeue = True
    _pass()
    assert not watchdog.status_path(watchdog.STATE_JSON).exists()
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


def test_the_watchdog_never_passes_beyond_limit_and_names_every_cause():
    src = Path(watchdog.__file__).read_text()
    calls = [n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Call)]
    assert not [c for c in calls if any(k.arg == "beyond_limit" for k in c.keywords)]
    n, bad = _missing_causes(src, "watchdog.py")
    assert bad == [] and n == 1
    # Submissions and queue moves only through the launcher and the store.
    assert '"sbatch"' not in src and "os.rename" not in src and "shutil" not in src
    assert "move_claim" not in src and "return_claim(" not in src


def test_one_watchdog_at_a_time(wslurm):
    me = watchdog.take_watchdog_lock()
    with pytest.raises(launcher.LaunchError, match="another watchdog"):
        watchdog.take_watchdog_lock()
    watchdog.drop_watchdog_lock(me)
    p = watchdog.status_path(watchdog.LOCK)
    p.write_text(json.dumps({"job": None, "host": socket.gethostname(), "pid": 4194303 + 7}))
    assert watchdog.take_watchdog_lock()["pid"] == os.getpid()      # a dead pid: stale
    p.write_text(json.dumps({"job": "4242", "host": "elsewhere", "pid": 1}))
    wslurm.add("4242", "pm-watchdog", "RUNNING")
    with pytest.raises(launcher.LaunchError, match="job 4242"):
        watchdog.take_watchdog_lock()
    wslurm.finish("4242")
    assert watchdog.take_watchdog_lock()["pid"] == os.getpid()


def test_the_guard_stops_any_write_outside_the_test_store(tmp_path_factory, wslurm, pm_root,
                                                         monkeypatch, request,
                                                         _store_stays_temporary):
    """The 2026-12-04 incident's shape, pointed at another temporary directory
    and never at the real store: a write of watchdog_state.json alone, and a
    whole pass (status.json and watchdog_state.json), fail before anything is
    written; and the guard outlives a test's ``monkeypatch.undo()``."""
    names = request.fixturenames
    # _writable_tmp (test_launcher's) walks paths.root() at teardown: the guard
    # must be set up before it, so it is torn down after it.
    assert names.index("_store_stays_temporary") < names.index("_writable_tmp")
    elsewhere = tmp_path_factory.mktemp("elsewhere")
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
    assert list(elsewhere.rglob("*")) == []
    assert len(_store_stays_temporary) == 3
    # What the draft did: monkeypatch.undo() drops conftest's PM_ROOT. The guard
    # has its own MonkeyPatch, so it stays. PM_ROOT goes straight to another
    # temporary directory, so no path here resolves to the real store.
    monkeypatch.undo()
    monkeypatch.setenv("PM_ROOT", str(elsewhere))
    assert paths.root is not _REAL_ROOT
    with pytest.raises(pytest.fail.Exception, match="outside this test's"):
        paths.root()
    monkeypatch.setenv("PM_ROOT", str(pm_root))
    _store_stays_temporary.clear()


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
    assert "--partition=pi_fiete" in args and "--partition" not in script
    # A job submitted on other partitions hands them, and its limit, on.
    wslurm.finish(str(wslurm.next))
    assert watchdog.run_loop(every_s=0.0, partition="pi_fiete,ou_bcs_normal", time_min=1440,
                             out=_quiet) == 0
    args, script = wslurm.sbatches()[-1]
    assert "--partition=pi_fiete,ou_bcs_normal" in args
    assert "--partition pi_fiete,ou_bcs_normal --time-min 1440" in script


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
    assert watchdog.main(["watchdog", "--submit", "--partition", "pi_fiete,mit_normal_gpu",
                          "--time-min", "1440"]) == 1
    assert not wslurm.sbatches()


def test_the_watchdog_job_fits_the_maintenance_window(tmp_path, wslurm, monkeypatch):
    args = watchdog.watchdog_args(name="pm-watchdog", now=W0 - 2 * 86400)
    fit = launcher.fit_window(7 * 1440, 60, now=datetime.fromtimestamp(W0 - 2 * 86400))
    assert fit.action == "shortened"
    limit = f"--time={fit.time_min // 60}:{fit.time_min % 60:02d}:00"
    for a in ("--job-name=pm-watchdog", "--partition=pi_fiete", "--cpus-per-task=1",
              "--mem=2G", "--no-requeue", limit):
        assert a in args
    held = watchdog.watchdog_args(name="pm-watchdog", now=W0 + 3600)
    assert "--begin=2026-12-15T21:00:00" in held and "--time=168:00:00" in held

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
    assert "--job-name=pm-watchdog" in args and "--partition=pi_fiete" in args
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
