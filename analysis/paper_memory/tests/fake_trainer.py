"""A stand-in for train_navigate in the launcher's chain tests.

It has train_navigate's parts the launcher relies on: ``build_run(argv)``
returns the config as a dataclass; ``--continue_from`` takes the config from
the resume file and lets only the link flags change; ``--pm_run_dir`` drives
``store.TrainingHook`` as train_navigate does (start with the resume point
and its counters, beat, record_checkpoint for navigate_final.pt, link_done,
finish, fail); a link that ends early writes ``<save_dir>/resume/latest.pt``,
marks the hook's link exit, prints LINK_DONE and exits 0; the run's last
update prints TRAINING_DONE after ``finish``. The resume file is JSON, not a
torch checkpoint. ``--link_after N`` ends each link after N updates;
``--fail_at U`` raises at update U; ``--transient_fail_at U`` raises at
update U only the first time (a marker file in the save_dir remembers it);
``--die_at U`` writes the resume file at update U and then SIGKILLs itself,
as a node failure would end a link; ``--hang_at U`` (the first time only, as
``--transient_fail_at``) sleeps after update U's beat until a signal ends it,
as a trainer whose main thread froze: the heartbeat's daemon thread goes on
writing update U (B8's watchdog tests and smoke); ``--hang_beat_s S`` makes
the heartbeat write every S seconds instead of 120; ``--bad_bytes 1`` prints
a line that is not
UTF-8. As train_navigate, ``--resume_every N`` writes the resume file
every N updates and ``--exit_before_slurm_end_min M`` ends the link (resume
file, LINK_DONE) after the first update that finishes with less than M
minutes before SLURM_JOB_END_TIME (off when that is unset); ``--update_s S``
makes each update take S seconds. With PM_FAKE_TRAINER_BUSY=1 in its
environment the store's start refuses it (RunBusy), as when another job
holds the run. With PM_FAKE_TRAINER_RETIRED_BUSY=1 the store's rename of
retired checkpoints aside fails (an OSError from ``_set_aside_retired``),
so the store's own start logs the refusal and raises RetiredFileBusy, or,
after RETIRED_RENAME_REFUSALS refusals in a row, the StoreError that fails
the run. ``--catch_sigterm 1`` records SIGTERM as killed, cause signal, and
exits 143, as a trainer that catches it would (train_navigate does not). As
train_navigate since B4/B5 round 15, a person's finish request
(``store.request_finish``, `pm finish`) ends the run complete at the next
update boundary, or at once at a continuation's start: navigate_final.pt,
``finish`` and TRAINING_DONE reason=finish_requested.
"""
from __future__ import annotations

import argparse
import dataclasses
import errno
import json
import os
import signal
import sys
import time
from dataclasses import dataclass

from analysis.paper_memory import store


@dataclass
class FakeConfig:
    seed: int = 0
    updates: int = 4
    link_after: int = 1000
    fail_at: int = 0
    transient_fail_at: int = 0
    die_at: int = 0
    hang_at: int = 0
    hang_beat_s: float = 0.0
    bad_bytes: int = 0
    update_s: float = 0.0
    save_dir: str | None = None
    pm_run_dir: str | None = None
    device: str = "cpu"
    exit_before_slurm_end_min: float | None = None
    resume_every: int | None = None
    catch_sigterm: int = 0


SEGMENT = ("device", "exit_before_slurm_end_min", "resume_every")


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="fake_trainer")
    for f in dataclasses.fields(FakeConfig):
        typ = {"seed": int, "updates": int, "link_after": int, "fail_at": int, "bad_bytes": int,
               "transient_fail_at": int, "die_at": int, "hang_at": int,
               "catch_sigterm": int,
               "resume_every": int, "exit_before_slurm_end_min": float,
               "update_s": float, "hang_beat_s": float}.get(f.name, str)
        p.add_argument(f"--{f.name}", type=typ, default=None)
    p.add_argument("--continue_from", default=None)
    return p


def build_run(argv):
    args = _parser().parse_args(argv)
    given = {k: v for k, v in vars(args).items() if v is not None and k != "continue_from"}
    resume = None
    if args.continue_from:
        bad = sorted(set(given) - set(SEGMENT))
        if bad:
            raise SystemExit(f"--continue_from takes only {SEGMENT}, not {bad}")
        resume = json.loads(open(args.continue_from).read())
        cfg = FakeConfig(**resume["config"])
        for k, v in given.items():
            setattr(cfg, k, v)
    else:
        cfg = FakeConfig(**given)
    return cfg, None, args, resume


def _write_resume(cfg: FakeConfig, u: int) -> None:
    # Atomically, as hopfield_nav/training/resume.py's save: a new file
    # renamed over the old.
    rdir = os.path.join(cfg.save_dir, "resume")
    os.makedirs(rdir, exist_ok=True)
    tmp = os.path.join(rdir, f".latest.pt.{os.getpid()}.tmp")
    with open(tmp, "w") as f:
        f.write(json.dumps({"config": dataclasses.asdict(cfg), "update": u}))
    os.replace(tmp, os.path.join(rdir, "latest.pt"))


def _link_end(cfg: FakeConfig) -> float | None:
    """SLURM_JOB_END_TIME when --exit_before_slurm_end_min is given and the
    time is in the future; None otherwise (the link exit is off)."""
    if cfg.exit_before_slurm_end_min is None:
        return None
    try:
        t = float(os.environ.get("SLURM_JOB_END_TIME") or "nan")
    except ValueError:
        return None
    return t if t == t and t > time.time() else None


def _finish(cfg: FakeConfig, hook, u: int, why: str) -> int:
    final = os.path.join(cfg.save_dir, "navigate_final.pt")
    with open(final, "w") as f:
        f.write("{}")
    hook.record_checkpoint(final, u)
    hook.finish(end_reason=why)
    print(f"TRAINING_DONE reason={why} u={u}", flush=True)
    return 0


def main(argv=None) -> int:
    cfg, _, args, resume = build_run(argv)
    hook = store.TrainingHook.for_dir(cfg.pm_run_dir)
    if cfg.hang_beat_s:
        hook.heartbeat.every_s = float(cfg.hang_beat_s)
    link_end = _link_end(cfg)
    try:
        if os.environ.get("PM_FAKE_TRAINER_BUSY") == "1":
            raise store.RunBusy("fake trainer: another job holds the run (test)")
        if os.environ.get("PM_FAKE_TRAINER_RETIRED_BUSY") == "1":
            def busy(d, m):
                raise OSError(errno.EBUSY, "Device or resource busy (fake trainer test)")
            store._set_aside_retired = busy
        start = resume["update"] if resume else 0
        hook.start(dataclasses.asdict(cfg), resume_from=args.continue_from,
                   update=start if resume else None,
                   env_steps=100 * start if resume else None)
        if cfg.catch_sigterm:
            def on_sigterm(signum, frame):
                hook.fail(f"signal {signum} (fake trainer caught SIGTERM)", status="killed",
                          cause="signal")
                os._exit(128 + signum)

            signal.signal(signal.SIGTERM, on_sigterm)
        os.makedirs(cfg.save_dir, exist_ok=True)
        print(f"fake trainer: {'continuing from u' + str(start) if resume else 'fresh'}",
              flush=True)
        # The launcher's tests read the training's env from this line.
        print(f"fake trainer: PYTORCH_CUDA_ALLOC_CONF="
              f"{os.environ.get('PYTORCH_CUDA_ALLOC_CONF')}", flush=True)
        if start >= cfg.updates:
            # A resume point at the end of the schedule (a link that died
            # after its last update): no further update, and the run ends on
            # its own, as train_navigate (round 18 N5).
            return _finish(cfg, hook, start, "schedule_end")
        if resume and hook.finish_requested() is not None:
            # A person's finish between links: no further update.
            return _finish(cfg, hook, start, "finish_requested")
        if cfg.bad_bytes:
            sys.stdout.buffer.write(b"fake trainer: bytes that are not UTF-8: \xff\xfe\x80\n")
            sys.stdout.buffer.flush()
        for u in range(start + 1, cfg.updates + 1):
            if cfg.update_s:
                time.sleep(cfg.update_s)
            hook.beat(u, 100 * u)
            print(f"  u{u}", flush=True)
            if cfg.fail_at == u:
                raise RuntimeError(f"fake trainer: failing at u{u}")
            once = os.path.join(cfg.save_dir, "transient_failed")
            if cfg.transient_fail_at == u and not os.path.exists(once):
                open(once, "w").close()
                raise RuntimeError(f"fake trainer: a transient failure at u{u}")
            hung = os.path.join(cfg.save_dir, "hung")
            if cfg.hang_at == u and not os.path.exists(hung):
                open(hung, "w").close()
                print(f"fake trainer: hanging at u{u} (the heartbeat thread goes on)",
                      flush=True)
                while True:
                    time.sleep(3600)
            if cfg.die_at == u:
                _write_resume(cfg, u)
                os.kill(os.getpid(), signal.SIGKILL)
            if u == cfg.updates:
                return _finish(cfg, hook, u, "schedule_end")
            if hook.finish_requested() is not None:
                # A person's finish: the run ends at this update boundary.
                _write_resume(cfg, u)
                return _finish(cfg, hook, u, "finish_requested")
            timed = (link_end is not None
                     and link_end - time.time() < 60.0 * cfg.exit_before_slurm_end_min)
            if u - start >= cfg.link_after or timed:
                _write_resume(cfg, u)
                hook.mark_link_exit()
                hook.link_done()
                print(f"LINK_DONE u={u}", flush=True)
                return 0
            if cfg.resume_every and u % cfg.resume_every == 0:
                _write_resume(cfg, u)
    except BaseException as exc:
        # As train_navigate's main: RunBusy (ResumeRequired included) leaves
        # the manifest as it is.
        if isinstance(exc, store.RunBusy):
            print(f"pm: not starting, and the run's manifest is left as it is: {exc}",
                  file=sys.stderr, flush=True)
        elif hook.open or not hook.started:
            hook.fail(f"{type(exc).__name__}: {exc}")
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
