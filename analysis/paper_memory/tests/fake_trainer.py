"""A stand-in for train_navigate in the launcher's chain tests.

It has train_navigate's parts the launcher relies on: ``build_run(argv)``
returns the config as a dataclass; ``--continue_from`` takes the config from
the resume file and lets only the link flags change; ``--pm_run_dir`` drives
``store.TrainingHook`` (start, beat, link_done, finish, fail); a link that
ends early writes ``<save_dir>/resume/latest.pt``, marks the hook's link exit,
prints LINK_DONE and exits 0; the run's last update prints TRAINING_DONE after ``finish``. The resume
file is JSON, not a torch checkpoint. ``--link_after N`` ends each link after
N updates; ``--fail_at U`` raises at update U; ``--bad_bytes 1`` prints a
line that is not UTF-8.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from dataclasses import dataclass

from analysis.paper_memory import store


@dataclass
class FakeConfig:
    seed: int = 0
    updates: int = 4
    link_after: int = 1000
    fail_at: int = 0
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


def main(argv=None) -> int:
    cfg, _, _, resume = build_run(argv)
    hook = store.TrainingHook.for_dir(cfg.pm_run_dir)
    try:
        hook.start(dataclasses.asdict(cfg))
        start = resume["update"] if resume else 0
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
            if u == cfg.updates:
                with open(os.path.join(cfg.save_dir, "navigate_final.pt"), "w") as f:
                    f.write("{}")
                hook.finish()
                print(f"TRAINING_DONE reason=schedule_end u={u}", flush=True)
                return 0
            if u - start >= cfg.link_after:
                rdir = os.path.join(cfg.save_dir, "resume")
                os.makedirs(rdir, exist_ok=True)
                with open(os.path.join(rdir, "latest.pt"), "w") as f:
                    f.write(json.dumps({"config": dataclasses.asdict(cfg), "update": u}))
                hook.mark_link_exit()
                hook.link_done()
                print(f"LINK_DONE u={u}", flush=True)
                return 0
    except BaseException as exc:
        if hook.open or not hook.started:
            hook.fail(f"{type(exc).__name__}: {exc}")
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
