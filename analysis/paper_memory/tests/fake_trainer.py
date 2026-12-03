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
as a node failure would end a link; ``--bad_bytes 1`` prints a line that is
not UTF-8.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import signal
import sys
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
    bad_bytes: int = 0
    save_dir: str | None = None
    pm_run_dir: str | None = None
    device: str = "cpu"
    exit_before_slurm_end_min: float | None = None
    resume_every: int | None = None


SEGMENT = ("device", "exit_before_slurm_end_min", "resume_every")


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="fake_trainer")
    for f in dataclasses.fields(FakeConfig):
        typ = {"seed": int, "updates": int, "link_after": int, "fail_at": int, "bad_bytes": int,
               "transient_fail_at": int, "die_at": int,
               "resume_every": int, "exit_before_slurm_end_min": float}.get(f.name, str)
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
    rdir = os.path.join(cfg.save_dir, "resume")
    os.makedirs(rdir, exist_ok=True)
    with open(os.path.join(rdir, "latest.pt"), "w") as f:
        f.write(json.dumps({"config": dataclasses.asdict(cfg), "update": u}))


def main(argv=None) -> int:
    cfg, _, args, resume = build_run(argv)
    hook = store.TrainingHook.for_dir(cfg.pm_run_dir)
    try:
        start = resume["update"] if resume else 0
        hook.start(dataclasses.asdict(cfg), resume_from=args.continue_from,
                   update=start if resume else None,
                   env_steps=100 * start if resume else None)
        os.makedirs(cfg.save_dir, exist_ok=True)
        print(f"fake trainer: {'continuing from u' + str(start) if resume else 'fresh'}",
              flush=True)
        if cfg.bad_bytes:
            sys.stdout.buffer.write(b"fake trainer: bytes that are not UTF-8: \xff\xfe\x80\n")
            sys.stdout.buffer.flush()
        for u in range(start + 1, cfg.updates + 1):
            hook.beat(u, 100 * u)
            print(f"  u{u}", flush=True)
            if cfg.fail_at == u:
                raise RuntimeError(f"fake trainer: failing at u{u}")
            once = os.path.join(cfg.save_dir, "transient_failed")
            if cfg.transient_fail_at == u and not os.path.exists(once):
                open(once, "w").close()
                raise RuntimeError(f"fake trainer: a transient failure at u{u}")
            if cfg.die_at == u:
                _write_resume(cfg, u)
                os.kill(os.getpid(), signal.SIGKILL)
            if u == cfg.updates:
                final = os.path.join(cfg.save_dir, "navigate_final.pt")
                with open(final, "w") as f:
                    f.write("{}")
                hook.record_checkpoint(final, u)
                hook.finish()
                print(f"TRAINING_DONE reason=schedule_end u={u}", flush=True)
                return 0
            if u - start >= cfg.link_after:
                _write_resume(cfg, u)
                hook.mark_link_exit()
                hook.link_done()
                print(f"LINK_DONE u={u}", flush=True)
                return 0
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
