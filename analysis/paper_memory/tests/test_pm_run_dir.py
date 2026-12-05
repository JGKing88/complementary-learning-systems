"""B5: ``train_navigate --pm_run_dir``, end to end on a tiny CPU run.

The run is golden_task_run's toy recipe (a 4 x 4 arena, hidden 16, 3
updates), so nothing loads the real scaffold; each run takes about 10 s.
"""
from __future__ import annotations

import json
import os
import re
import stat
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

import pytest
import torch

from analysis.paper_memory import contract, paths, store
from analysis.paper_memory.tests.fixtures_b4b5 import repo_contract  # noqa: F401
from hopfield_nav.config import TrainConfig
from hopfield_nav.tests.golden_task_run import REPO_ROOT, TASK_ARGS

pytestmark = [pytest.mark.usefixtures("repo_contract"), pytest.mark.slow]


@pytest.fixture(autouse=True)
def _writable_tmp(pm_root):
    yield
    for dirpath, _dirs, _files in os.walk(pm_root):
        os.chmod(dirpath, os.stat(dirpath).st_mode | stat.S_IWUSR)


@pytest.fixture
def env(tmp_path, pm_root):
    """The links' environment: this process's, without any SLURM_* variable of
    the shell running the tests (a Slurm job's restart count or end time would
    change every link), and job 777."""
    base = {k: v for k, v in os.environ.items() if not k.startswith("SLURM_")}
    e = dict(base, CLS_RUNS=str(tmp_path / "cls_runs"), PM_ROOT=str(pm_root),
             WANDB_MODE="disabled", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
             SLURM_JOB_ID="777",
             PYTHONPATH=str(REPO_ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    enc = tmp_path / "enc.pt"
    _run(["encoder_training.save_untrained_encoder", "--encoder-type", "mlp",
          "--out-dim", "8", "--hidden-dim", "32", "--num-hidden-layers", "2",
          "--gain", "5.0", "--lambdas", "3", "4", "--seed", "0", "--out", str(enc)], e)
    e["_ENC"] = str(enc)
    return e


def _run(args, env, check=True):
    proc = subprocess.run([sys.executable, "-m", *args], cwd=REPO_ROOT,
                          env={k: v for k, v in env.items() if not k.startswith("_")},
                          capture_output=True, text=True, timeout=600)
    if check and proc.returncode != 0:
        raise RuntimeError(f"exit {proc.returncode}\n{proc.stdout[-2000:]}\n{proc.stderr[-3000:]}")
    return proc


def _argv(env, run_dir: Path | None, save_dir: Path, *extra) -> list[str]:
    pm = ["--pm_run_dir", str(run_dir)] if run_dir is not None else []
    return ["--encoder_checkpoint", env["_ENC"], *TASK_ARGS, "--save_dir",
            str(save_dir), *pm, *extra]


def _train(env, run_dir: Path | None, save_dir: Path, *extra, check=True):
    return _run(["hopfield_nav.train_navigate", *_argv(env, run_dir, save_dir, *extra)],
                env, check=check)


def _plan(rid: str, env, save: str | None = "ckpts", *extra, **fields) -> Path:
    """Plan a smoke run with the config its command line builds, as a
    launcher does; the hook refuses a run whose config differs from it."""
    import hopfield_nav.train_navigate as tn

    d = store.run_path(rid)
    cfg = asdict(tn.build_run(_argv(env, d, d / (save or "ckpts"), *extra))[0])
    store.plan_run(rid, store.parse_run_id(rid).kind, {"config": cfg, **fields})
    return d


def test_the_links_environment_holds_only_its_own_slurm_job(env):
    """Round 8 item 11."""
    assert sorted(k for k in env if k.startswith("SLURM_")) == ["SLURM_JOB_ID"]
    assert env["SLURM_JOB_ID"] == "777"


def test_the_flag_is_off_by_default():
    import hopfield_nav.train_navigate as tn

    assert TrainConfig().pm_run_dir is None
    assert tn.CFG_FIELDS["pm_run_dir"] == ("pm_run_dir",)
    assert tn.build_parser().parse_args([]).pm_run_dir is None
    assert tn._pm_run(TrainConfig()) is None


def test_a_run_moves_its_manifest_and_writes_heartbeats(env):
    contract.install()
    rid = "smoke--T0-toy-noxi-s7"
    d = _plan(rid, env)
    _train(env, d, d / "ckpts")
    m = store.read_manifest(rid)
    hb = json.loads((d / store.HEARTBEAT).read_text())
    assert m["status"] == "complete"
    assert [h["status"] for h in m["history"]] == ["planned", "running", "complete"]
    # Round 16 item 3: the trainer's end reason; this run ran out of schedule.
    assert m["end_reason"] == m["history"][-1]["end_reason"] == "schedule_end"
    assert m.get("finish") is None
    assert m["slurm_jobs"] == ["777"] and m["host"]
    assert m["env_steps"] == hb["env_steps"] > 0
    assert hb["update"] == 3 and hb["job"] == "777" and hb["state"] == "complete"
    run_json = json.loads((d / "ckpts" / "run.json").read_text())
    assert run_json["config"]["pm_run_dir"] == str(d)
    # A continuation takes its config from the resume point, so a chain's next
    # link writes to the same run directory without being told.
    resume = torch.load(d / "ckpts" / "resume" / "latest.pt", map_location="cpu",
                        weights_only=False)
    assert resume["config"]["pm_run_dir"] == str(d)
    assert store.writable_paths(d) == []
    assert store.validate(rid).valid


def test_a_fork_does_not_inherit_the_parents_run_dir(env, tmp_path):
    contract.install()
    rid = "smoke--T0-toy-noxi-s7"
    d = _plan(rid, env)
    _train(env, d, d / "ckpts")
    before = store.read_manifest(rid)
    # Had the fork inherited --pm_run_dir it would try to restart a complete
    # run, which the store refuses.
    _run(["hopfield_nav.train_navigate", "--load_checkpoint",
          str(d / "ckpts" / "navigate_final.pt"), "--save_dir", str(tmp_path / "fork")], env)
    assert store.read_manifest(rid) == before
    fork = torch.load(tmp_path / "fork" / "navigate_final.pt", map_location="cpu",
                      weights_only=False)
    assert fork["config"]["pm_run_dir"] is None


def test_an_unplanned_run_dir_stops_the_run_at_once(env, tmp_path):
    proc = _train(env, tmp_path / "not_planned", tmp_path / "save", check=False)
    assert proc.returncode != 0
    assert "plan the run first" in proc.stderr
    assert not (tmp_path / "save").exists()


def test_a_crash_marks_the_run_failed_with_its_reason(env, tmp_path):
    contract.install()
    rid = "smoke--T0-toy-noxi-s8"
    env = dict(env, _ENC=str(tmp_path / "missing_encoder.pt"))
    d = _plan(rid, env)
    proc = _train(env, d, d / "ckpts", check=False)
    assert proc.returncode != 0
    m = store.read_manifest(rid)
    assert m["status"] == "failed"
    assert "missing_encoder.pt" in m["reason"]
    assert [h["status"] for h in m["history"]] == ["planned", "running", "failed"]


def test_a_contract_run_is_checked_before_it_starts(env):
    """A manifest under a contract kind makes the trainer check its config; the
    toy recipe is nothing like the contract, so the run fails before training."""
    contract.install()
    rid = "T2-iw-pre-noxi-s42"
    from analysis.paper_memory.tests.fixtures_b4b5 import iw_config

    store.plan_run(rid, "training", {"config": iw_config(), "contract_kind": "iw-pretrain"})
    d = store.run_path(rid)
    proc = _train(env, d, d / "ckpts", check=False)
    assert proc.returncode != 0 and "ContractError" in proc.stderr
    m = store.read_manifest(rid)
    assert m["status"] == "failed" and "env.size" in m["reason"]
    assert not (d / "ckpts").exists()


def test_a_run_whose_config_differs_from_the_plan_is_refused(env):
    """A link typed with another setting is another run: the hook refuses it
    before training and the run is marked failed with the keys that differ."""
    contract.install()
    rid = "smoke--T0-toy-noxi-s9"
    d = _plan(rid, env)
    proc = _train(env, d, d / "ckpts", "--goal_radius", "0.5", check=False)
    assert proc.returncode != 0 and "StoreError" in proc.stderr
    m = store.read_manifest(rid)
    assert m["status"] == "failed" and "env.goal_radius" in m["reason"]
    assert not (d / "ckpts").exists()


def test_a_real_link_return_leaves_the_run_running_and_the_next_link_ends_it(env):
    """Item 10: the real wiring. A link whose Slurm job ends in a minute, with
    a 5 minute margin, takes B13's link-return path after update 1: the run
    stays running and writable and the heartbeat says link_done. The next
    link, another job, continues from the resume point and completes it."""
    contract.install()
    rid = "smoke--T0-toy-noxi-s10"
    d = _plan(rid, env)
    near = dict(env, SLURM_JOB_END_TIME=str(int(time.time()) + 60))
    proc = _train(near, d, d / "ckpts",
                  "--exit_before_slurm_end_min", "5", "--resume_every", "1")
    m = store.read_manifest(rid)
    hb = json.loads((d / store.HEARTBEAT).read_text())
    assert (m["status"], m["ended"], m["slurm_jobs"]) == ("running", None, ["777"]), \
        proc.stdout[-2000:]
    assert (hb["state"], hb["update"], hb["job"]) == ("link_done", 1, "777")
    assert not (d / "ckpts" / "navigate_final.pt").exists()
    assert store.writable_paths(d) != [] and not (d / store.CLAIM).exists()
    far = dict(env, SLURM_JOB_ID="778", SLURM_JOB_END_TIME=str(int(time.time()) + 10 ** 6))
    _run(["hopfield_nav.train_navigate", "--continue_from",
          str(d / "ckpts" / "resume" / "latest.pt")], far)
    m = store.read_manifest(rid)
    hb = json.loads((d / store.HEARTBEAT).read_text())
    assert [h["status"] for h in m["history"]] == ["planned", "running", "running",
                                                   "complete"]
    assert m["slurm_jobs"] == ["777", "778"]
    assert (hb["state"], hb["update"], hb["job"]) == ("complete", 3, "778")
    assert m["env_steps"] == hb["env_steps"] > 0
    assert store.writable_paths(d) == [] and not (d / store.CLAIM).exists()
    assert store.validate(rid).valid


# ---------------------------------------------------------------------------
# Round 7 item 7: a link that dies without LINK_DONE
# ---------------------------------------------------------------------------

LONG = ("--schedule", "task:12,visits=2", "--resume_every", "1")


def _fake_squeue(tmp_path, env):
    """squeue as Slurm answers for a job it has forgotten, first on PATH, so
    the test never asks the real scheduler about job 777."""
    b = tmp_path / "bin"
    b.mkdir(exist_ok=True)
    f = b / "squeue"
    f.write_text("#!/bin/sh\necho 'slurm_load_jobs error: Invalid job id specified' >&2\n"
                 "exit 1\n")
    f.chmod(0o755)
    return dict(env, PATH=f"{b}{os.pathsep}{env['PATH']}")


def _signalled_link(env, d, sig) -> subprocess.CompletedProcess:
    """Run the first link of a 12-update run and send it ``sig`` once its
    first resume point is written."""
    latest = d / "ckpts" / "resume" / "latest.pt"
    proc = subprocess.Popen(
        [sys.executable, "-m", "hopfield_nav.train_navigate",
         *_argv(env, d, d / "ckpts", *LONG)], cwd=REPO_ROOT,
        env={k: v for k, v in env.items() if not k.startswith("_")},
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    deadline = time.time() + 300
    while not latest.exists() and proc.poll() is None and time.time() < deadline:
        time.sleep(0.05)
    assert proc.poll() is None, "the link ended before its first resume point"
    assert latest.exists()
    proc.send_signal(sig)
    out, err = proc.communicate(timeout=120)
    return subprocess.CompletedProcess(proc.args, proc.returncode, out, err)


def _continue(env, d, **over):
    return _run(["hopfield_nav.train_navigate", "--continue_from",
                 str(d / "ckpts" / "resume" / "latest.pt")], dict(env, **over))


def _ends_complete(rid, d, statuses, jobs):
    m = store.read_manifest(rid)
    hb = json.loads((d / store.HEARTBEAT).read_text())
    assert [h["status"] for h in m["history"]] == statuses
    assert m["slurm_jobs"] == jobs
    assert (hb["state"], hb["update"]) == ("complete", 12)
    assert m["env_steps"] == hb["env_steps"] > 0
    assert store.writable_paths(d) == [] and not (d / store.CLAIM).exists()
    assert store.validate(rid).valid
    return m


def test_a_requeue_that_runs_the_same_argv_again_is_refused(env, tmp_path):
    """Round 8 item 3. Preemption with --requeue: SIGTERM, which
    train_navigate does not catch, ends the link without LINK_DONE, and Slurm
    runs the job's script again under the same job id: the same argv, without
    --continue_from. The run already ran and has resume/latest.pt, so the
    store refuses the fresh start (ResumeRequired) and leaves the run as it
    was, running, for a continuation; the requeued link trains nothing."""
    import signal
    contract.install()
    rid = "smoke--T0-toy-noxi-s14"
    env = _fake_squeue(tmp_path, env)
    d = _plan(rid, env, None, *LONG)
    proc = _signalled_link(env, d, signal.SIGTERM)
    assert proc.returncode == -signal.SIGTERM, proc.stderr[-2000:]
    before = store.read_manifest(rid)
    resume = d / "ckpts" / "resume" / "latest.pt"
    resume_bytes = resume.read_bytes()
    requeued = _train(dict(env, SLURM_RESTART_COUNT="1"), d, d / "ckpts", *LONG,
                      check=False)
    assert requeued.returncode != 0
    assert "ResumeRequired" in requeued.stderr
    assert f"(--continue_from {resume})" in requeued.stderr
    assert store.read_manifest(rid) == before and before["status"] == "running"
    assert resume.read_bytes() == resume_bytes and not (d / store.CLAIM).exists()


def test_a_requeue_that_continues_from_its_resume_point_ends_the_run(env, tmp_path):
    """The continue path of a requeue (a job script that passes
    --continue_from when the resume point exists): SIGTERM ends the link
    without LINK_DONE, the run stays running with a running heartbeat, and
    the requeued link (same job id, restart 1) continues from
    resume/latest.pt, records the interruption, and ends the run complete."""
    import signal
    contract.install()
    rid = "smoke--T0-toy-noxi-s11"
    env = _fake_squeue(tmp_path, env)
    d = _plan(rid, env, None, *LONG)
    proc = _signalled_link(env, d, signal.SIGTERM)
    assert proc.returncode == -signal.SIGTERM, proc.stderr[-2000:]
    m = store.read_manifest(rid)
    hb = json.loads((d / store.HEARTBEAT).read_text())
    assert (m["status"], m["ended"]) == ("running", None)
    assert (hb["state"], hb["job"], hb["restart"]) == ("running", "777", 0)
    _continue(env, d, SLURM_RESTART_COUNT="1")
    m = _ends_complete(rid, d, ["planned", "running", "running", "complete"], ["777"])
    why = m["history"][2]["reason"]
    assert "Slurm job 777" in why and "stopped without LINK_DONE" in why
    assert "Slurm requeued job 777 since it wrote (restart 0 -> 1)" in why
    # Round 9 item 1: the reason names the resume point's update, which
    # train_navigate passes from the checkpoint it loaded.
    at = m["history"][2]["resumed_from"]
    assert at["path"] == str(d / "ckpts" / "resume" / "latest.pt")
    assert isinstance(at["update"], int) and at["update"] > 0
    assert why.endswith(f"resumed from {at['path']} at u{at['update']}")


def test_a_link_killed_hard_is_resumed_by_another_job(env, tmp_path):
    """SIGKILL (the OOM killer, a node failure): nothing runs after it. The
    operator's pm launch --resume submits another job, which takes the run
    over once squeue no longer knows job 777, continues from the resume
    point and ends it complete."""
    import signal
    contract.install()
    rid = "smoke--T0-toy-noxi-s12"
    env = _fake_squeue(tmp_path, env)
    d = _plan(rid, env, None, *LONG)
    proc = _signalled_link(env, d, signal.SIGKILL)
    assert proc.returncode == -signal.SIGKILL
    assert store.read_manifest(rid)["status"] == "running"
    assert json.loads((d / store.HEARTBEAT).read_text())["state"] == "running"
    _continue(env, d, SLURM_JOB_ID="778")
    m = _ends_complete(rid, d, ["planned", "running", "running", "complete"], ["777", "778"])
    why = m["history"][2]["reason"]
    assert "Slurm job 777" in why and "stopped without LINK_DONE" in why
    assert "Slurm job 777 has ended" in why


def test_an_interrupted_link_is_killed_and_continues_from_its_resume_point(env, tmp_path):
    """SIGINT raises KeyboardInterrupt, and the run is marked killed. Round 8
    item 2: running it again is a decision, `pm resume RUN --reason`; then a
    continuation from its resume point runs it (killed -> running, the
    history naming who decided, when and why). A fresh start never does, and
    a continuation without the mark is refused with the command to run."""
    import signal
    from analysis.paper_memory import cli
    contract.install()
    rid = "smoke--T0-toy-noxi-s13"
    d = _plan(rid, env, None, *LONG)
    proc = _signalled_link(env, d, signal.SIGINT)
    assert proc.returncode != 0
    m = store.read_manifest(rid)
    assert m["status"] == "killed" and m["reason"].startswith("KeyboardInterrupt")
    fresh = _train(dict(env, SLURM_JOB_ID="779"), d, d / "ckpts", *LONG, check=False)
    assert fresh.returncode != 0 and "pm plan --rerun" in fresh.stderr
    unmarked = _run(["hopfield_nav.train_navigate", "--continue_from",
                     str(d / "ckpts" / "resume" / "latest.pt")],
                    dict(env, SLURM_JOB_ID="779"), check=False)
    assert unmarked.returncode != 0
    assert f'pm resume {rid} --reason "..."' in unmarked.stderr
    assert store.read_manifest(rid) == m
    assert cli.main(["resume", rid, "--reason", "test: interrupted by hand"]) == 0
    _continue(env, d, SLURM_JOB_ID="779")
    m = _ends_complete(rid, d, ["planned", "running", "killed", "running", "complete"],
                       ["777", "779"])
    assert re.match(re.escape(f"resumed from {d / 'ckpts' / 'resume' / 'latest.pt'}")
                    + r" at u\d+ after it was killed \(KeyboardInterrupt",
                    m["history"][3]["reason"]), m["history"][3]["reason"]
    assert m["history"][3]["resume"]["reason"] == "test: interrupted by hand"
    assert not (d / store.RESUME_MARK).exists()


# ---------------------------------------------------------------------------
# Round 8 item 1: a link that runs no update; item 5: recorded checkpoints
# ---------------------------------------------------------------------------

_KILL_IN_FINISH = """
import os
import signal

from analysis.paper_memory import store


def finish(self, env_steps=None, end_reason=None):
    os.kill(os.getpid(), signal.SIGKILL)


store.TrainingHook.finish = finish
import hopfield_nav.train_navigate as tn  # noqa: E402

tn.main()
"""


def test_a_link_killed_inside_finish_is_finished_by_the_next_link(env, tmp_path):
    """The reviewer's reproduction of round 8 item 1: SIGKILL inside
    TrainingHook.finish on the first link, after its last update, its last
    resume point and navigate_final.pt. The next link (--continue_from, job
    778) resumes at the last update and runs none; it ends the run complete
    with the resume point's environment steps (before the fix: planned,
    running, running, failed). Item 5: each link records the sha256 of every
    step-target file and navigate_final.pt as it writes them."""
    import signal
    contract.install()
    rid = "smoke--T0-toy-noxi-s15"
    env = _fake_squeue(tmp_path, env)
    extra = ("--resume_every", "1", "--ckpt_step_targets", "1", "2")
    d = _plan(rid, env, None, *extra)
    script = tmp_path / "kill_in_finish.py"
    script.write_text(_KILL_IN_FINISH)
    proc = subprocess.run([sys.executable, str(script), *_argv(env, d, d / "ckpts", *extra)],
                          cwd=REPO_ROOT, capture_output=True, text=True, timeout=600,
                          env={k: v for k, v in env.items() if not k.startswith("_")})
    assert proc.returncode == -signal.SIGKILL, proc.stderr[-3000:]
    m = store.read_manifest(rid)
    hb = json.loads((d / store.HEARTBEAT).read_text())
    assert m["status"] == "running" and hb["state"] == "running"     # no LINK_DONE
    ckpts = d / "ckpts"
    assert sorted(m["checkpoints"]) == ["navigate_final.pt", "navigate_s1.pt",
                                        "navigate_s2.pt"]
    resume = torch.load(ckpts / "resume" / "latest.pt", map_location="cpu",
                        weights_only=False)
    assert resume["update"] == 3
    _continue(env, d, SLURM_JOB_ID="778")
    m = store.read_manifest(rid)
    hb = json.loads((d / store.HEARTBEAT).read_text())
    assert [h["status"] for h in m["history"]] == ["planned", "running", "running",
                                                   "complete"]
    assert m["slurm_jobs"] == ["777", "778"]
    assert (hb["state"], hb["update"], hb["job"]) == ("complete", 3, "778")
    assert m["env_steps"] == resume["cum_env_steps"] == hb["env_steps"] > 0
    for name, e in m["checkpoints"].items():
        assert e["path"] == os.path.realpath(ckpts / name)
        assert e["sha256"] == contract.file_sha256(ckpts / name)
    assert m["checkpoints"]["navigate_final.pt"]["update"] == 3
    assert {m["checkpoints"][n]["update"] for n in ("navigate_s1.pt", "navigate_s2.pt")} \
        <= {1, 2, 3}
    assert store.validate(rid).valid


# ---------------------------------------------------------------------------
# Round 12 item 5b: a resume point after each step-target checkpoint
# ---------------------------------------------------------------------------

_KILL_AFTER_TARGET = """
import os
import signal

import hopfield_nav.training.resume as resume_io
from analysis.paper_memory import store

real_record, real_save = store.TrainingHook.record_checkpoint, resume_io.save
targets = []


def record_checkpoint(self, path, update=None, if_named=False):
    out = real_record(self, path, update=update, if_named=if_named)
    if os.path.basename(str(path)).startswith("navigate_s"):
        targets.append(update)
    return out


def save(*args, **kwargs):
    out = real_save(*args, **kwargs)
    if targets:                    # killed right after the target's resume point
        os.kill(os.getpid(), signal.SIGKILL)
    return out


store.TrainingHook.record_checkpoint = record_checkpoint
resume_io.save = save
import hopfield_nav.train_navigate as tn  # noqa: E402

tn.main()
"""


def test_a_run_killed_right_after_a_step_target_resumes_there_and_retires_nothing(
        env, tmp_path):
    """Round 12 item 5b: train_navigate writes a resume point in the update
    that writes a step-target file. With no other resume point due
    (--ckpt_every 0, --resume_every 100), the first link is SIGKILLed right
    after the target's resume point; before the change it had none and ran
    to the end. The next link resumes at the target's update, never writes
    the target again, and retires nothing."""
    import signal
    contract.install()
    rid = "smoke--T0-toy-noxi-s16"
    env = _fake_squeue(tmp_path, env)
    extra = ("--ckpt_every", "0", "--resume_every", "100", "--ckpt_step_targets", "1")
    d = _plan(rid, env, None, *extra)
    script = tmp_path / "kill_after_target.py"
    script.write_text(_KILL_AFTER_TARGET)
    proc = subprocess.run([sys.executable, str(script), *_argv(env, d, d / "ckpts", *extra)],
                          cwd=REPO_ROOT, capture_output=True, text=True, timeout=600,
                          env={k: v for k, v in env.items() if not k.startswith("_")})
    assert proc.returncode == -signal.SIGKILL, (proc.stdout[-2000:], proc.stderr[-3000:])
    ckpts = d / "ckpts"
    first = store.read_manifest(rid)
    target = first["checkpoints"]["navigate_s1.pt"]
    resume = torch.load(ckpts / "resume" / "latest.pt", map_location="cpu",
                        weights_only=False)
    assert first["status"] == "running" and sorted(first["checkpoints"]) == ["navigate_s1.pt"]
    assert resume["update"] == target["update"] and resume["step_targets_saved"] == [1]
    _continue(env, d, SLURM_JOB_ID="778")
    m = store.read_manifest(rid)
    assert [h["status"] for h in m["history"]] == ["planned", "running", "running",
                                                   "complete"]
    entry = m["history"][2]
    assert entry["resumed_from"]["update"] == target["update"]
    assert "retired" not in entry["reason"] and not m.get("retired_checkpoints")
    assert m["checkpoints"]["navigate_s1.pt"] == target          # never written again
    assert contract.file_sha256(ckpts / "navigate_s1.pt") == target["sha256"]
    assert sorted(m["checkpoints"]) == ["navigate_final.pt", "navigate_s1.pt"]
    assert store.validate(rid).valid


# ---------------------------------------------------------------------------
# Round 15 item 2: a person's finish, on the trainer's side
# ---------------------------------------------------------------------------

def _finished_as_requested(rid, d, req, out):
    """The run ended complete on ``req`` at the resume point's update, with
    navigate_final.pt recorded, and is valid; returns (manifest, finish)."""
    m = store.read_manifest(rid)
    fin = m["finish"]
    resume = torch.load(d / "ckpts" / "resume" / "latest.pt", map_location="cpu",
                        weights_only=False)
    hb = json.loads((d / store.HEARTBEAT).read_text())
    assert m["status"] == "complete", out[-3000:]
    assert {k: fin[k] for k in ("who", "time", "reason")} == {
        k: req[k] for k in ("who", "time", "reason")}
    assert fin["update"] == resume["update"] == hb["update"]
    assert fin["env_steps"] == m["env_steps"] == resume["cum_env_steps"] > 0
    assert hb["state"] == "complete" and m["history"][-1]["finish"] == fin
    assert m["end_reason"] == "finish_requested"                # round 16 item 3
    assert f"TRAINING_DONE reason=finish_requested u={fin['update']} " in out
    assert (d / "ckpts" / "navigate_final.pt").exists()
    assert "navigate_final.pt" in m["checkpoints"]
    assert store.writable_paths(d) == [] and not (d / store.CLAIM).exists()
    assert store.validate(rid).valid
    return m, fin


def test_a_persons_finish_ends_the_run_at_the_next_update_boundary(env):
    """A finish request written while a 12-update link runs ends the run at
    the next update boundary, as --stop_at_gate_n ends it: the resume point
    at that update, navigate_final.pt, TRAINING_DONE with reason
    finish_requested, the run complete with the finish recorded."""
    contract.install()
    rid = "smoke--T0-toy-noxi-s17"
    d = _plan(rid, env, None, *LONG)
    latest = d / "ckpts" / "resume" / "latest.pt"
    proc = subprocess.Popen(
        [sys.executable, "-m", "hopfield_nav.train_navigate",
         *_argv(env, d, d / "ckpts", *LONG)], cwd=REPO_ROOT,
        env={k: v for k, v in env.items() if not k.startswith("_")},
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    deadline = time.time() + 300
    while not latest.exists() and proc.poll() is None and time.time() < deadline:
        time.sleep(0.05)
    assert proc.poll() is None, "the link ended before its first resume point"
    req = store.request_finish(rid, who="jack", reason="flat across three targets (test)")
    out, err = proc.communicate(timeout=300)
    assert proc.returncode == 0, err[-3000:]
    m, fin = _finished_as_requested(rid, d, req, out)
    assert 1 <= fin["update"] < 12
    assert (f"stopping at u{fin['update']}: a person asked to finish the run (jack at "
            f"{req['time']}: flat across three targets (test))") in out
    assert [h["status"] for h in m["history"]] == ["planned", "running", "complete"]


def test_a_finish_between_links_ends_the_next_link_without_an_update(env):
    """A finish requested while the run waits between links (link_done):
    the next link continues from the resume point and ends there at once,
    complete, with no further update; the resume point is not written
    again."""
    contract.install()
    rid = "smoke--T0-toy-noxi-s18"
    d = _plan(rid, env)
    near = dict(env, SLURM_JOB_END_TIME=str(int(time.time()) + 60))
    _train(near, d, d / "ckpts", "--exit_before_slurm_end_min", "5", "--resume_every", "1")
    assert json.loads((d / store.HEARTBEAT).read_text())["state"] == "link_done"
    latest = d / "ckpts" / "resume" / "latest.pt"
    before = latest.read_bytes()
    req = store.request_finish(rid, who="jack", reason="the pilot's 48 h of training (test)")
    assert req["status_at_request"] == "running"
    far = dict(env, SLURM_JOB_ID="778", SLURM_JOB_END_TIME=str(int(time.time()) + 10 ** 6))
    proc = _run(["hopfield_nav.train_navigate", "--continue_from", str(latest)], far)
    m, fin = _finished_as_requested(rid, d, req, proc.stdout)
    assert fin["update"] == 1 and latest.read_bytes() == before
    assert ("already stopped: a person asked to finish the run (jack at "
            f"{req['time']}: the pilot's 48 h of training (test)); no further update "
            "after u1") in proc.stdout
    assert [h["status"] for h in m["history"]] == ["planned", "running", "running",
                                                   "complete"]
    assert m["slurm_jobs"] == ["777", "778"]


# ---------------------------------------------------------------------------
# Round 18: a counted request through the real trainer
# ---------------------------------------------------------------------------

def test_a_counted_request_ends_a_takeover_at_the_update_whose_beat_reaches_it(
        env, tmp_path):
    """Round 18 N7 and should-fix 1b: the first link of a 12-update run with
    no resume point due (--ckpt_every 0, --resume_every 100) writes its
    first update's count to the heartbeat at once, and is SIGKILLed then. A
    request holds that count (update 1). The requeued link takes the run
    over from update 0 and ends it at update 1: train_navigate beats before
    it checks the request in the same update, so the hook knows the count
    when it checks. With the check first it would end at update 2."""
    import signal
    contract.install()
    rid = "smoke--T0-toy-noxi-s19"
    env = _fake_squeue(tmp_path, env)
    extra = (*LONG, "--ckpt_every", "0", "--resume_every", "100")
    d = _plan(rid, env, None, *extra)
    hb_path = d / store.HEARTBEAT
    proc = subprocess.Popen(
        [sys.executable, "-m", "hopfield_nav.train_navigate",
         *_argv(env, d, d / "ckpts", *extra)], cwd=REPO_ROOT,
        env={k: v for k, v in env.items() if not k.startswith("_")},
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    deadline, hb = time.time() + 300, {}
    while hb.get("env_steps") is None and proc.poll() is None and time.time() < deadline:
        time.sleep(0.05)
        try:
            hb = json.loads(hb_path.read_text())
        except FileNotFoundError:
            pass
    assert proc.poll() is None, "the link ended before its first counted heartbeat"
    proc.send_signal(signal.SIGKILL)
    proc.communicate(timeout=120)
    assert proc.returncode == -signal.SIGKILL
    assert hb["update"] == 1 and hb["env_steps"] > 0
    assert not (d / "ckpts" / "resume" / "latest.pt").exists()
    req = store.request_finish(rid, who="jack", reason="flat at update 1 (test)")
    assert (req["update_at_request"], req["env_steps_at_request"]) == (1, hb["env_steps"])
    again = _train(dict(env, SLURM_RESTART_COUNT="1"), d, d / "ckpts", *extra)
    m, fin = _finished_as_requested(rid, d, req, again.stdout)
    assert (fin["update"], fin["env_steps"]) == (1, req["env_steps_at_request"])
    assert [h["status"] for h in m["history"]] == ["planned", "running", "running",
                                                   "complete"]
    assert m["history"][2]["reason"].endswith(
        "started again from update 0 without a resume point")


def test_a_run_at_its_schedules_end_ends_on_its_own_with_a_request_on_file(env, tmp_path):
    """Round 18 N5: a request that the run's last update reaches does not
    end the run there; the run ends at the end of its schedule on its own
    (end_reason schedule_end), records no finish, and the validator warns
    that the request is left over, as fake_trainer does. The request's
    count is set by hand to the steps at update 3 of this 3-update run (a
    real heartbeat reaches a later count only 120 s after its first counted
    write, too long for a test); the continuation from update 1 waits for
    it at update 2. Before the change the run ended at update 3 with a
    finish record."""
    contract.install()
    rid = "smoke--T0-toy-noxi-s20"
    ref = tmp_path / "ref"
    _train(env, None, ref)
    steps = {u: torch.load(ref / f"navigate_u{u}.pt", map_location="cpu",
                           weights_only=False)["cum_env_steps"] for u in (1, 2, 3)}
    assert steps[1] < steps[2] < steps[3]
    d = _plan(rid, env)
    near = dict(env, SLURM_JOB_END_TIME=str(int(time.time()) + 60))
    _train(near, d, d / "ckpts", "--exit_before_slurm_end_min", "5", "--resume_every", "1")
    req = store.request_finish(rid, who="jack", reason="the pilot's budget (test)")
    assert (req["update_at_request"], req["env_steps_at_request"]) == (1, steps[1])
    req = {**req, "update_at_request": 3, "env_steps_at_request": steps[3]}
    store.atomic_write_json(d / store.FINISH_REQUEST, req)
    far = dict(env, SLURM_JOB_ID="778", SLURM_JOB_END_TIME=str(int(time.time()) + 10 ** 6))
    proc = _continue(far, d)
    m = store.read_manifest(rid)
    assert (m["status"], m["end_reason"], m.get("finish")) == ("complete", "schedule_end",
                                                               None), proc.stdout[-3000:]
    assert m["env_steps"] == steps[3]
    assert f"TRAINING_DONE reason=schedule_end u=3 cum_env_steps={steps[3]}" in proc.stdout
    assert "a person asked to finish the run" not in proc.stdout
    assert proc.stderr.count(f"waits until the run is back at {steps[3]} environment "
                             "steps") == 1
    v = store.validate(rid, write=False)
    assert v.valid and any(f"{store.FINISH_REQUEST} by jack" in w and "is left over" in w
                           for w in v.warnings), (v.problems, v.warnings)


def test_a_continuation_at_its_schedules_end_ends_on_its_own_with_a_request_on_file(
        env, tmp_path):
    """Round 18 N5, between links: the first link is SIGKILLed inside
    TrainingHook.finish, after its last update and its resume point there;
    a request comes after. The next link continues at the last update, runs
    none, and ends the run at the end of its schedule, with no finish and
    the request left over: the run had ended on its own before the person
    asked. Before the change its "already stopped" check acted on the
    request."""
    import signal
    contract.install()
    rid = "smoke--T0-toy-noxi-s21"
    env = _fake_squeue(tmp_path, env)
    extra = ("--resume_every", "1")
    d = _plan(rid, env, None, *extra)
    script = tmp_path / "kill_in_finish.py"
    script.write_text(_KILL_IN_FINISH)
    proc = subprocess.run([sys.executable, str(script), *_argv(env, d, d / "ckpts", *extra)],
                          cwd=REPO_ROOT, capture_output=True, text=True, timeout=600,
                          env={k: v for k, v in env.items() if not k.startswith("_")})
    assert proc.returncode == -signal.SIGKILL, proc.stderr[-3000:]
    resume = torch.load(d / "ckpts" / "resume" / "latest.pt", map_location="cpu",
                        weights_only=False)
    assert resume["update"] == 3 and store.read_manifest(rid)["status"] == "running"
    req = store.request_finish(rid, who="jack", reason="flat (test)")
    assert req["env_steps_at_request"] <= resume["cum_env_steps"]
    proc = _continue(env, d, SLURM_JOB_ID="778")
    m = store.read_manifest(rid)
    assert (m["status"], m["end_reason"], m.get("finish")) == ("complete", "schedule_end",
                                                               None), proc.stdout[-3000:]
    assert m["env_steps"] == resume["cum_env_steps"]
    assert "TRAINING_DONE reason=schedule_end u=3 " in proc.stdout
    assert "a person asked to finish the run" not in proc.stdout
    v = store.validate(rid, write=False)
    assert v.valid and any(f"{store.FINISH_REQUEST} by jack" in w and "is left over" in w
                           for w in v.warnings), (v.problems, v.warnings)
