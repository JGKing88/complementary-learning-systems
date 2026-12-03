"""B5 with B13's chained links: `train_navigate.main` and the store hook.

B13's run_navigate ends a link early with {"status": "link", ...} and
train_navigate returns without the final checkpoint; only the run's real end
(TRAINING_DONE) calls the hook's finish. These tests stand in for
train_navigate with a function that starts the hook, beats and returns, with
or without finish, and check what `main` leaves in the store. Each link is a
new process in a real chain, so the per-process hook cache is cleared
between links.
"""
from __future__ import annotations

import json
import os
import stat
from dataclasses import asdict

import pytest

import hopfield_nav.train_navigate as tn
from analysis.paper_memory import contract, paths, store
from analysis.paper_memory.tests.fixtures_b4b5 import repo_contract  # noqa: F401
from hopfield_nav.tests.golden_task_run import TASK_ARGS

pytestmark = pytest.mark.usefixtures("repo_contract")
RID = "smoke--T0-toy-noxi-s7"


@pytest.fixture(autouse=True)
def _writable_tmp():
    yield
    for dirpath, _dirs, _files in os.walk(paths.root()):
        os.chmod(dirpath, os.stat(dirpath).st_mode | stat.S_IWUSR)


def _argv(d, tmp_path):
    return ["--encoder_checkpoint", str(tmp_path / "enc.pt"), *TASK_ARGS,
            "--save_dir", str(tmp_path / "save"), "--pm_run_dir", str(d)]


def _new_process():
    store.TrainingHook._by_dir.clear()


def _fill(cfg):
    cfg.encoder_gain = 5.0
    cfg.hopfield.beta = 5.0


def _fake_train(finish: bool, update: int, steps: int, resumed: bool = False,
                exit_code=None, link: bool | None = None):
    """train_navigate's store calls without the training: start, the startup
    fills and their record, beat, and finish only when the run really ends.
    ``resumed`` mimics a later link, whose config comes from a checkpoint with
    the fills already in it. ``link`` (by default, when not ``finish``) marks
    the hook as B13's link return does. ``exit_code`` raises SystemExit
    after that."""
    link = (not finish) if link is None else link

    def train_navigate(cfg, stages, load_checkpoint=None, resume_ck=None):
        if resumed:
            _fill(cfg)
        pm = tn._pm_run(cfg)
        pm.start(cfg)
        _fill(cfg)
        pm.record_derived(cfg)
        tn._pm_beat(cfg, update, steps)
        if link:
            pm.mark_link_exit()
        if exit_code is not None:
            raise SystemExit(exit_code)
        if finish:
            pm.finish()
    return train_navigate


def test_a_link_exit_leaves_the_run_running_and_the_next_link_ends_it(
        monkeypatch, tmp_path):
    contract.install()
    d = store.run_path(RID)
    argv = _argv(d, tmp_path)
    store.plan_run(RID, "smoke", {"config": asdict(tn.build_run(argv)[0])})

    _new_process()
    monkeypatch.setattr(tn, "train_navigate", _fake_train(False, 4, 400))
    tn.main(argv)
    m = store.read_manifest(RID)
    assert m["status"] == "running" and m["ended"] is None
    assert store.writable_paths(d) != []
    hb = json.loads((d / store.HEARTBEAT).read_text())
    assert (hb["state"], hb["update"], hb["env_steps"]) == ("link_done", 4, 400)
    assert not store.TrainingHook.for_dir(d).open

    _new_process()
    monkeypatch.setattr(tn, "train_navigate", _fake_train(True, 9, 900, resumed=True))
    tn.main(argv)
    m = store.read_manifest(RID)
    assert (m["status"], m["env_steps"]) == ("complete", 900)
    assert [h["status"] for h in m["history"]] == ["planned", "running", "running",
                                                   "complete"]
    assert json.loads((d / store.HEARTBEAT).read_text())["state"] == "complete"
    assert store.writable_paths(d) == []


def test_a_link_with_a_changed_config_fails_the_run(monkeypatch, tmp_path):
    contract.install()
    d = store.run_path(RID)
    argv = _argv(d, tmp_path)
    store.plan_run(RID, "smoke", {"config": asdict(tn.build_run(argv)[0])})
    _new_process()
    monkeypatch.setattr(tn, "train_navigate", _fake_train(False, 4, 400))
    with pytest.raises(store.StoreError, match="goal_radius"):
        tn.main([*argv, "--goal_radius", "0.5"])
    m = store.read_manifest(RID)
    assert m["status"] == "failed" and "env.goal_radius" in m["reason"]


def test_a_system_exit_after_start(monkeypatch, tmp_path):
    """SystemExit(0) ends a link only after B13's link return marked the hook;
    without the mark it fails the run with a reason that says so. A
    preflight's SystemExit (a message, so a nonzero code) fails the run."""
    contract.install()
    d = store.run_path(RID)
    argv = _argv(d, tmp_path)
    planned = {"config": asdict(tn.build_run(argv)[0])}
    store.plan_run(RID, "smoke", planned)
    _new_process()
    monkeypatch.setattr(tn, "train_navigate",
                        _fake_train(False, 1, 1, exit_code=0, link=False))
    with pytest.raises(SystemExit):
        tn.main(argv)
    m = store.read_manifest(RID)
    assert m["status"] == "failed"
    assert m["reason"] == ("SystemExit(0) before the run finished, and not on B13's "
                           "link-return path")
    assert json.loads((d / store.HEARTBEAT).read_text())["state"] == "failed"

    store.plan_run(RID, "smoke", planned)                  # the rerun
    _new_process()
    monkeypatch.setattr(tn, "train_navigate", _fake_train(False, 1, 1, exit_code=0))
    with pytest.raises(SystemExit):
        tn.main(argv)
    assert store.read_manifest(RID)["status"] == "running"
    assert json.loads((d / store.HEARTBEAT).read_text())["state"] == "link_done"

    _new_process()
    monkeypatch.setattr(tn, "train_navigate",
                        _fake_train(False, 1, 1, resumed=True, link=False,
                                    exit_code="ERROR [train]: preflight"))
    with pytest.raises(SystemExit):
        tn.main(argv)
    m = store.read_manifest(RID)
    assert m["status"] == "failed" and m["reason"] == "SystemExit: ERROR [train]: preflight"
    assert json.loads((d / store.HEARTBEAT).read_text())["state"] == "failed"


def test_a_return_without_the_link_mark_fails_the_run(monkeypatch, tmp_path):
    """train_navigate returns without finish only on B13's link-return path;
    a return without the mark leaves nothing that says the run can go on."""
    contract.install()
    d = store.run_path(RID)
    argv = _argv(d, tmp_path)
    store.plan_run(RID, "smoke", {"config": asdict(tn.build_run(argv)[0])})
    _new_process()
    monkeypatch.setattr(tn, "train_navigate", _fake_train(False, 2, 20, link=False))
    tn.main(argv)
    m = store.read_manifest(RID)
    assert m["status"] == "failed" and "not on B13's link-return path" in m["reason"]


def test_a_second_job_is_refused_and_the_first_job_finishes(monkeypatch, tmp_path):
    """The reviewer's reproduction: job 222 starts while job 111 trains the
    run. 222 is refused with RunBusy, the manifest stays running under 111,
    and 111's finish then completes the run."""
    contract.install()
    d = store.run_path(RID)
    argv = _argv(d, tmp_path)
    cfg = tn.build_run(argv)[0]
    store.plan_run(RID, "smoke", {"config": asdict(cfg)})
    monkeypatch.setenv("SLURM_JOB_ID", "111")
    first = store.TrainingHook(d)
    first.start(cfg)
    try:
        first.beat(3, 300)
        monkeypatch.setenv("SLURM_JOB_ID", "222")
        monkeypatch.setattr(store, "_squeue_states", lambda job: ["RUNNING"])
        _new_process()
        monkeypatch.setattr(tn, "train_navigate", _fake_train(True, 1, 1))
        with pytest.raises(store.RunBusy, match="Slurm job 111"):
            tn.main(argv)
        m = store.read_manifest(RID)
        assert (m["status"], m["slurm_jobs"]) == ("running", ["111"])
        hb = json.loads((d / store.HEARTBEAT).read_text())
        assert (hb["state"], hb["job"]) == ("running", "111")
        monkeypatch.setenv("SLURM_JOB_ID", "111")
        first.finish()
    finally:
        first.heartbeat.stop_thread()
    m = store.read_manifest(RID)
    assert (m["status"], m["slurm_jobs"]) == ("complete", ["111"])
    assert [h["status"] for h in m["history"]] == ["planned", "running", "complete"]


def _live_first_job(monkeypatch, tmp_path):
    """Job 111 trains the run (started, running heartbeat, squeue RUNNING);
    the environment is then job 222's, in a new process. Returns (argv,
    run dir, 111's hook, the manifest as 111 left it)."""
    contract.install()
    d = store.run_path(RID)
    argv = _argv(d, tmp_path)
    cfg = tn.build_run(argv)[0]
    store.plan_run(RID, "smoke", {"config": asdict(cfg)})
    monkeypatch.setenv("SLURM_JOB_ID", "111")
    first = store.TrainingHook(d)
    first.start(cfg)
    first.beat(3, 300)
    monkeypatch.setenv("SLURM_JOB_ID", "222")
    monkeypatch.setattr(store, "_squeue_states",
                        lambda job: ["RUNNING"] if job == "111" else [])
    _new_process()
    return argv, d, first, store.read_manifest(RID)


def _never_validated(cfg):
    raise AssertionError("train_navigate got past its claim")


def _first_job_untouched(d, first, before):
    try:
        assert store.read_manifest(RID) == before
        hb = json.loads((d / store.HEARTBEAT).read_text())
        assert (hb["state"], hb["job"]) == ("running", "111")
        assert not (d / store.CLAIM).exists()
        first.finish()
    finally:
        first.heartbeat.stop_thread()
    m = store.read_manifest(RID)
    assert [h["status"] for h in m["history"]] == ["planned", "running", "complete"]


def test_a_second_job_whose_config_fails_validation_leaves_the_live_run(
        monkeypatch, tmp_path):
    """Item 1 (c): train_navigate claims the run before validate_train_config,
    so job 222's bad config stops at RunBusy and job 111's run is untouched.
    With nobody else training the run, the same error fails it."""
    argv, d, first, before = _live_first_job(monkeypatch, tmp_path)

    def bad_config(cfg):
        raise ValueError("ERROR [config]: bad")

    monkeypatch.setattr(tn, "validate_train_config", bad_config)
    with pytest.raises(store.RunBusy, match="Slurm job 111"):
        tn.main(argv)
    _first_job_untouched(d, first, before)
    rid = "smoke--T0-toy-noxi-s8"
    d2 = store.run_path(rid)
    argv2 = _argv(d2, tmp_path)
    store.plan_run(rid, "smoke", {"config": asdict(tn.build_run(argv2)[0])})
    _new_process()
    with pytest.raises(ValueError, match="bad"):
        tn.main(argv2)
    m = store.read_manifest(rid)
    assert (m["status"], m["reason"]) == ("failed", "ValueError: ERROR [config]: bad")
    assert not (d2 / store.CLAIM).exists()


def test_a_second_job_that_cannot_read_the_heartbeat_leaves_the_live_run(
        monkeypatch, tmp_path):
    """Item 1 (a): heartbeat.json raises ESTALE for job 222."""
    import errno
    import pathlib
    argv, d, first, before = _live_first_job(monkeypatch, tmp_path)
    monkeypatch.setattr(tn, "validate_train_config", _never_validated)
    real = pathlib.Path.read_text

    def stale(self, *a, **k):
        if self.name == store.HEARTBEAT:
            raise OSError(errno.ESTALE, "Stale file handle")
        return real(self, *a, **k)

    monkeypatch.setattr(pathlib.Path, "read_text", stale)
    with pytest.raises(store.RunBusy, match="Stale file handle"):
        tn.main(argv)
    monkeypatch.setattr(pathlib.Path, "read_text", real)
    _first_job_untouched(d, first, before)


def test_a_second_job_with_squeue_down_and_a_bad_interval_leaves_the_live_run(
        monkeypatch, tmp_path):
    """Item 1 (b): squeue fails and the heartbeat's every_s is not a number,
    so float() raises ValueError inside the liveness check."""
    argv, d, first, before = _live_first_job(monkeypatch, tmp_path)
    first.heartbeat.stop_thread()
    hb = json.loads((d / store.HEARTBEAT).read_text())
    store.atomic_write_json(d / store.HEARTBEAT, dict(hb, every_s="two minutes"))
    monkeypatch.setattr(store, "_squeue_states", lambda job: None)
    monkeypatch.setattr(store, "SQUEUE_RETRY_S", 0.0)
    monkeypatch.setattr(tn, "validate_train_config", _never_validated)
    with pytest.raises(store.RunBusy, match="could not tell"):
        tn.main(argv)
    store.atomic_write_json(d / store.HEARTBEAT, hb)
    _first_job_untouched(d, first, before)


def test_an_interrupt_during_the_squeue_wait_leaves_the_live_run(monkeypatch, tmp_path):
    """Item 1: KeyboardInterrupt while job 222 waits on squeue. main's fail
    (killed) comes from a hook that never started, while 111's heartbeat says
    running, so the manifest is left alone and no claim stays behind."""
    argv, d, first, before = _live_first_job(monkeypatch, tmp_path)

    def interrupted(job):
        raise KeyboardInterrupt

    monkeypatch.setattr(store, "_squeue_states", interrupted)
    monkeypatch.setattr(tn, "validate_train_config", _never_validated)
    with pytest.raises(KeyboardInterrupt):
        tn.main(argv)
    _first_job_untouched(d, first, before)


def test_without_the_flag_main_never_touches_the_store(monkeypatch, tmp_path):
    called = []
    monkeypatch.setattr(tn, "train_navigate", lambda *a, **k: called.append(a[0]))
    argv = _argv(tmp_path / "unused", tmp_path)[:-2]  # without --pm_run_dir
    tn.main(argv)
    assert called and called[0].pm_run_dir is None
    assert not (tmp_path / "unused").exists()
