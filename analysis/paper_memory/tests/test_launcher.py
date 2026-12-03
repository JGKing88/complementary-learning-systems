"""B7: the launcher (runbook §8.2, §8.3). CPU only; sbatch and squeue are
replaced by ``FakeSlurm``, the code snapshot by the working tree, and PM_ROOT
and CLS_RUNS point at temporary directories. Chains run the fake trainer
(``fake_trainer.py``) and workers the fake driver (``fake_driver.py``) as real
subprocesses, so the store sees what a real link or run writes.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import stat
import subprocess
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import pytest
import yaml

from analysis.paper_memory import cli, contract, launcher, paths, store
from analysis.paper_memory.tests.fixtures_b4b5 import repo_contract  # noqa: F401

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
    (name, state); sbatch adds a PENDING job."""

    def __init__(self):
        self.calls: list[tuple[list[str], str | None]] = []
        self.jobs: dict[str, tuple[str, str]] = {}
        self.next = 5000
        self.fail_squeue = False

    def __call__(self, cmd, input=None, timeout=120):
        self.calls.append((list(cmd), input))
        if cmd[0] == "sbatch":
            self.next += 1
            jid = str(self.next)
            name = next(a.split("=", 1)[1] for a in cmd if a.startswith("--job-name="))
            self.jobs[jid] = (name, "PENDING")
            return subprocess.CompletedProcess(cmd, 0, f"{jid}\n", "")
        if cmd[0] == "squeue":
            if self.fail_squeue:
                return subprocess.CompletedProcess(cmd, 1, "", "Socket timed out")
            if "-u" in cmd:
                out = "".join(f"{j}|{n}|{s}\n" for j, (n, s) in self.jobs.items())
                return subprocess.CompletedProcess(cmd, 0, out, "")
            ids = cmd[cmd.index("-j") + 1].split(",")
            fmt = cmd[cmd.index("-o") + 1]
            known = [j for j in ids if j in self.jobs]
            if not known:
                return subprocess.CompletedProcess(
                    cmd, 1, "", "slurm_load_jobs error: Invalid job id specified")
            if fmt == "%e":
                return subprocess.CompletedProcess(cmd, 0, "2026-12-02T23:00:00\n", "")
            out = "".join(f"{j}|{self.jobs[j][1]}\n" for j in known)
            return subprocess.CompletedProcess(cmd, 0, out, "")
        raise AssertionError(f"unexpected Slurm call {cmd}")

    def sbatches(self) -> list[tuple[list[str], str]]:
        return [(c, i) for c, i in self.calls if c[0] == "sbatch"]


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
def _writable_tmp():
    yield
    for dirpath, _dirs, _files in os.walk(paths.root()):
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


@pytest.mark.parametrize("run, match", [
    ({"training": "T4-ictx-gru512-xi-s42", "args": ["--save_dir", "/x"]}, "launcher's"),
    ({"training": "T4-ictx-gru512-xi-s42", "args": ["--device=cuda"]}, "launcher's"),
    ({"training": "T4-ictx-gru512-xi-s42", "entry": "my.trainer"}, "paper training runs"),
    ({"training": "T4-ictx-gru512-xi-s42", "hidden": 512}, "unknown keys"),
    ({"training": "smoke--T4-ictx-gru512-xi-s42"}, "smoke: true adds it"),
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
    ({"pretraining": "T2-iw-pre-noxi-s42@final", "method": "ewc", "schedules": [10],
      "n_arenas": 10, "protocol_seeds": [0]}, "no protocol driver for model 'iw'"),
    ({"pretraining": "T2-iw-pre-noxi-s42@final", "method": "e-wc", "schedules": [10],
      "n_arenas": 10, "protocol_seeds": [0]}, "letters and digits"),
    ({"pretraining": "T2-iw-pre-noxi-s42@final", "driver": "fake", "schedules": [10],
      "n_arenas": 10, "protocol_seeds": [0]}, "smoke runs only"),
    ({"pretraining": "T1-agenthash-noxi-s42", "schedules": [10], "n_arenas": 10,
      "protocol_seeds": [0]}, "needs @<checkpoint>"),
])
def test_expand_refuses(run, match):
    with pytest.raises(launcher.LaunchError, match=match):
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


def test_a_paper_protocol_run_needs_the_drivers_plan_fields(tmp_path, ckpt):
    """B6's driver must say what config it will plan (plan_fields); until it
    does, pm plan refuses paper protocol runs and writes nothing."""
    lines = []
    tp = _tranche(tmp_path, [{"pretraining": "T1-agenthash-noxi-s42@final",
                              "checkpoint_path": str(ckpt), "schedules": [100],
                              "n_arenas": 30, "protocol_seeds": [0]}],
                  name="T1-first", profile="worker")
    assert launcher.plan(tp, out=lines.append) == 1
    assert "analysis.paper_memory.protocol" in "\n".join(lines)
    assert not paths.run_dir("T1-agenthash-noxi-s42@final--30x100--p0").exists()
    assert not launcher.todo_dir().exists() or not list(launcher.todo_dir().iterdir())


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
    ids = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0])
    d = launcher.claimed_dir("111")
    d.mkdir(parents=True)
    os.rename(launcher.todo_dir() / f"{ids[0]}.json", d / f"{ids[0]}.json")
    slurm.fail_squeue = True
    assert launcher.return_dead_claims("999", out=_quiet) == []
    assert (d / f"{ids[0]}.json").exists()


# ---------------------------------------------------------------------------
# The maintenance window
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("now, time_min, min_min, want", [
    (datetime(2026, 12, 14, 12, 0), 330, 60, ("unchanged", 330, None)),
    (datetime(2026, 12, 14, 18, 0), 330, 60, ("unchanged", 330, None)),   # ends 23:45 with slack
    (datetime(2026, 12, 14, 20, 0), 330, 60, ("shortened", 225, None)),
    (datetime(2026, 12, 14, 23, 30), 330, 60, ("held", 330, datetime(2026, 12, 15, 21, 0))),
    (datetime(2026, 12, 15, 3, 0), 330, 60, ("held", 330, datetime(2026, 12, 15, 21, 0))),
    (datetime(2026, 12, 15, 21, 0), 330, 60, ("unchanged", 330, None)),
    (datetime(2026, 12, 14, 22, 0), 240, 45, ("shortened", 105, None)),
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
    tp = _tranche(tmp_path, [_training()])
    assert launcher.plan(tp, out=_quiet) == 0
    rc, lines = _launch(tp)
    assert rc == 0 and slurm.snapshots and len(slurm.sbatches()) == 1
    args, script = slurm.sbatches()[0]
    assert f"--job-name=pm-{RID}" in args and "--no-requeue" in args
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
    assert start["argv"][start["argv"].index("--exit_before_slurm_end_min") + 1] == "3"
    assert [e for e in ev if e["event"] == "link_end"][-1]["outcome"] == "training_done"
    assert len(slurm.sbatches()) == 2                       # nothing after TRAINING_DONE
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
    assert any("never resubmitted after a code error" in ln for ln in lines)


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


def test_launch_holds_a_job_that_would_cross_the_maintenance_window(tmp_path, slurm,
                                                                   monkeypatch):
    tp = _tranche(tmp_path, [_training()])
    assert launcher.plan(tp, out=_quiet) == 0
    monkeypatch.setattr(launcher, "_now", lambda: datetime(2026, 12, 14, 23, 50))
    _launch(tp)
    args, _ = slurm.sbatches()[0]
    assert "--begin=2026-12-15T21:00:00" in args and "--time=0:15:00" in args


def test_trainings_at_once_are_capped(tmp_path, slurm):
    for i in range(launcher.MAX_TRAININGS):
        slurm.jobs[str(100 + i)] = (f"pm-T4-ictx-gru512-xi-s{i}", "RUNNING")
    slurm.jobs["200"] = ("pm-worker-x-1", "RUNNING")
    slurm.jobs["201"] = ("pm-build-B7-smoke", "RUNNING")
    tp = _tranche(tmp_path, [_training()])
    assert launcher.plan(tp, out=_quiet) == 0
    rc, lines = _launch(tp)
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
    assert len(started) == 2 and all(r["outcome"] == "killed" for r in w.records)
    for rid in started:
        m = store.read_manifest(rid)
        assert m["status"] == "killed" and "signal" in m["reason"]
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
    assert store.read_manifest(ids[0])["status"] == "killed"


def test_a_worker_leaves_runs_of_other_code(tmp_path, ckpt, slurm):
    ids = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0], name="B7-code")
    launcher.record_code(ids[0], {"sha": "f" * 40, "snapshot": "/elsewhere"})
    w = _worker("B7-code", code={"sha": SHA, "snapshot": "/here"})
    assert w.run() == 0 and w.records == []
    assert (launcher.todo_dir() / f"{ids[0]}.json").exists()
    with pytest.raises(launcher.LaunchError, match="reuses its code"):
        launcher.record_code(ids[0], {"sha": SHA})


@pytest.mark.parametrize("rc, status, stopping, crashes, want", [
    (0, "complete", False, 0, ("done", "complete", None)),
    (1, "failed", False, 0, ("done", "failed", None)),
    (143, "killed", True, 0, ("todo", "killed", None)),
    (-9, "running", True, 0, ("todo", "killed", "killed")),
    (-9, "running", False, 0, ("todo", "crashed", "killed")),
    (-9, "running", False, 2, ("done", "crashed", "killed")),
    (1, "running", False, 0, ("done", "failed", "failed")),
    (2, "planned", False, 0, ("done", "refused", None)),
    (-15, "planned", True, 0, ("todo", "killed", None)),      # stopped before it started
    (-9, "planned", False, 0, ("todo", "crashed", None)),
    (-9, None, False, 2, ("done", "crashed", None)),
    (1, None, False, 0, ("done", "refused", None)),
])
def test_classify_run_end(rc, status, stopping, crashes, want):
    assert launcher.classify_run_end(rc, status, stopping=stopping, crashes=crashes) == want


def test_rerun_after_an_infrastructure_failure(tmp_path, ckpt, slurm):
    ids = _plan_protocol(tmp_path, ckpt, protocol_seeds=[0],
                         driver_args=["--fake-mode", "fail"], name="B7-rerun")
    assert _worker("B7-rerun").run() == 0
    assert store.read_manifest(ids[0])["status"] == "failed"
    with pytest.raises(launcher.LaunchError, match="reason"):
        launcher.rerun(ids[0], "")
    launcher.rerun(ids[0], "node3807 lost its GPU (test)", out=_quiet)
    m = store.read_manifest(ids[0])
    assert m["status"] == "planned" and m["history"][-1]["status"] == "planned"
    rec = json.loads((launcher.todo_dir() / f"{ids[0]}.json").read_text())
    assert rec["history"][-1]["reason"] == "node3807 lost its GPU (test)"


def test_cli_routes_plan_launch_and_worker():
    parser = cli.build_parser()
    for argv in (["plan", "x.yaml"], ["launch", "x", "--dry-run"],
                 ["worker", "--return-dead"]):
        args = parser.parse_args(argv)
        assert args.func.__module__ == "analysis.paper_memory.launcher"
