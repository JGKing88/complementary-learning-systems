"""The in-weights agents' pretraining in ``train_navigate`` (B9 and B12).

Paper memory plan section 2.5, runbook section 4.2. The in-weights agent is
Agent-HaSH's controller network with no memory (``--memory_backend none``, no
memory readouts), trained by ``train_navigate``'s supervised stages. Its
native pretraining (B9) is the schedule

    lifetime:<updates>,envs=1,k=1,sup=1,beta=0   with --lifetime_order stream

so each update's 20 stream arenas are 20 lifetimes of one arena and one
trial: each of the 8 rows runs one episode from a random cell, with its
state reset, until it reaches the goal or runs out of steps. The student
drives (beta 0), and the teacher labels every step straight at the goal
from the first (``--teacher_mode goal``) at 0.9 of the step range
(``--label_speed_frac``). The value head trains on PPO's own returns under
the run's reward, shaping included (``--sup_value_targets ppo``), so PPO at
test starts from a critic of the returns it will train on.

The second pretraining (B12) is Agent-HaSH's trained controller itself, in
the in-weights agent's layout (``--warm_start_controller``,
``policy/controller_transplant.py``), with no native training after it ("the
pretraining is identical", plan section 2.5). ``--warm_start_only`` makes
that its own run: the run's ``navigate_final.pt`` is the transplanted agent
as a zero-update checkpoint (a step-target checkpoint's payload at update 0
and 0 env steps, with no ``step_target``: 0 is outside step_targets' domain),
beside ``controller_transplant.json``, which names the source checkpoint's
absolute path and sha256; the run ends before its first update, so it takes
no step targets (the store's run ids are T2-iw-ahc-<arm>-s42; the native ones
T2-iw-pre-<arm>-s42).
The xi arms put xi last (``--encoded_state_last``) so that B12's xi columns,
at zero, leave the controller's outputs bit-identical. xi last also means the
grid code is no longer the last input columns, which the auxiliary goal and
displacement losses assume, so ``check`` refuses that combination.

Every step-target checkpoint of a run on ``--arena_stream`` also records the
stream and how far along it the run is (``stream_record``).

This module holds the flags, their config fields and their checks, so the
edits to ``train_navigate.py`` stay a few lines.
"""
from __future__ import annotations

import argparse
import json
import os

import torch

from ..config import TrainConfig

TEACHER_MODES = ("search_then_goal", "goal")
VALUE_TARGETS = ("mc", "ppo")
REPORT_NAME = "controller_transplant.json"
# The values the sup=1 knobs take when they are off: TrainConfig's defaults.
SUP_DEFAULTS = {k: getattr(TrainConfig(), k)
                for k in ("teacher_mode", "label_speed_frac", "sup_value_targets")}

CFG_FIELDS = {
    "teacher_mode": ("teacher_mode",),
    "label_speed_frac": ("label_speed_frac",),
    "sup_value_targets": ("sup_value_targets",),
    "warm_start_controller": ("warm_start_controller",),
    "warm_start_only": ("warm_start_only",),
    "encoded_state_last": ("agent.encoded_state_last",),
}


def add_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("paper memory B9 and B12: the in-weights agents")
    g.add_argument("--teacher_mode", choices=TEACHER_MODES, default=None,
                   help="sup=1 stages: the teacher's labels. 'search_then_goal' "
                        "(default) heads for the nearest unvisited cell until the "
                        "row has touched the goal, then straight at it; 'goal' "
                        "heads straight at the goal from the first step (the "
                        "in-weights agents, plan section 2.5).")
    g.add_argument("--label_speed_frac", type=float, default=None,
                   help="sup=1 stages: the labels' speed as a fraction of the step "
                        "range, lo + frac (hi - lo). Default 0.9 (0.95 cells at "
                        "steps of 0.5 to 1), the speed the teacher always used "
                        "(runbook D8).")
    g.add_argument("--sup_value_targets", choices=VALUE_TARGETS, default=None,
                   help="sup=1 stages: the value head's targets. 'mc' (default) "
                        "the discounted return over each packed sequence, its end "
                        "terminal; 'ppo' PPO's own returns (gamma, gae_lambda, "
                        "bootstrapped where a trial ran out of steps). 'ppo' needs "
                        "lifetimes of one arena and one trial.")
    g.add_argument("--warm_start_controller", default=None, metavar="CKPT",
                   help="Start from the controller in this checkpoint (B12: "
                        "Agent-HaSH's). Its memory readouts' input columns are "
                        "dropped (zero for an agent without memory), xi's are "
                        "added at zero, and any other difference is refused "
                        "(policy/controller_transplant.py). A fresh run only. "
                        "controller_transplant.json, beside the checkpoints, "
                        "names the source's path and sha256.")
    g.add_argument("--warm_start_only", action=argparse.BooleanOptionalAction,
                   default=None,
                   help="With --warm_start_controller: write the transplanted "
                        "agent as navigate_final.pt, a zero-update checkpoint "
                        "(update 0 and 0 env steps), and end the run before its "
                        "first update (B12, the transplanted controller with no "
                        "native training). The schedule is parsed and recorded "
                        "but never runs; --ckpt_step_targets and "
                        "--stop_at_last_step_target are refused.")
    g.add_argument("--encoded_state_last", action=argparse.BooleanOptionalAction,
                   default=None,
                   help="Put the xi channel after every other input channel "
                        "instead of third (the in-weights agents' xi arms; see "
                        "AgentConfig.encoded_state_last).")


def check(cfg, stages, fail, *, load_checkpoint=None, typed=(),
          continuing: bool = False) -> None:
    """Refuse B9/B12 settings that would be ignored or cannot run."""
    sup = [st for st in stages if st.sup]
    if not sup and load_checkpoint is not None:
        # A fork of a B9 checkpoint into a schedule with no sup=1 stage (a PPO
        # fine-tune): the knobs it inherited act on nothing, so they return
        # to their defaults. Knobs typed on this command line still fail below.
        inherited = [k for k, d in SUP_DEFAULTS.items()
                     if getattr(cfg, k) != d and k not in typed]
        if inherited:
            print("  (the parent's " + ", ".join(f"--{k} {getattr(cfg, k)}" for k in inherited)
                  + " act on sup=1 stages; this schedule has none, so they "
                  "return to their defaults)", flush=True)
            for k in inherited:
                setattr(cfg, k, SUP_DEFAULTS[k])
    if cfg.teacher_mode not in TEACHER_MODES:
        fail(f"--teacher_mode {cfg.teacher_mode!r} is not one of {TEACHER_MODES}")
    if not 0.0 < float(cfg.label_speed_frac) < 1.0:
        fail(f"--label_speed_frac {cfg.label_speed_frac} must lie strictly between "
             "0 and 1: a label at either end of the step range sits where the "
             "polar head's speed likelihood is clamped (runbook D8)")
    off = [k for k, d in SUP_DEFAULTS.items() if getattr(cfg, k) != d]
    if not sup and off:
        fail(", ".join(f"--{k} {getattr(cfg, k)}" for k in off)
             + ": --teacher_mode, --label_speed_frac and --sup_value_targets "
             "act on sup=1 stages; the schedule has none")
    if cfg.sup_value_targets not in VALUE_TARGETS:
        fail(f"--sup_value_targets {cfg.sup_value_targets!r} is not one of "
             f"{VALUE_TARGETS}")
    if cfg.sup_value_targets == "ppo":
        bad = [st for st in sup if not (
            st.kind == "lifetime" and (st.envs or 2) == 1
            and (st.k == 1 or (st.k is None and (st.iters or 1) == 1)))]
        if bad:
            from .stages import format_schedule
            fail("--sup_value_targets ppo needs every sup=1 stage to be a lifetime "
                 "of one arena and one trial (envs=1,k=1); not "
                 + format_schedule(bad))
    if cfg.agent.encoded_state_last and not cfg.agent.input_encoded_state:
        fail("--encoded_state_last places xi; it needs --input_encoded_state")
    if (cfg.agent.encoded_state_last and cfg.agent.input_grid_code
            and (cfg.agent.aux_goal_weight > 0 or cfg.agent.aux_disp_weight > 0)):
        fail("--encoded_state_last puts xi after the grid code, and "
             "--aux_goal_weight / --aux_disp_weight read the grid code as the "
             "last input columns (updates/ppo.py), so they would read xi")
    if cfg.warm_start_controller:
        if load_checkpoint is not None:
            if "warm_start_controller" in typed:
                fail("--warm_start_controller starts a fresh run from a "
                     "controller; --load_checkpoint forks a run. Pass one.")
            # Inherited from a parent that was itself warm-started: the
            # parent's weights already hold the transplant.
            print(f"  (the parent was started from {cfg.warm_start_controller}; "
                  "its weights are loaded, not transplanted again)", flush=True)
            cfg.warm_start_controller = None
        elif not continuing:
            # Absolute, so the config and controller_transplant.json never
            # hold a path that depends on the cwd of whoever reads them.
            cfg.warm_start_controller = os.path.abspath(cfg.warm_start_controller)
            if not os.path.isfile(cfg.warm_start_controller):
                fail(f"--warm_start_controller {cfg.warm_start_controller}: "
                     "no such file")
    if cfg.warm_start_only:
        if load_checkpoint is not None:
            if "warm_start_only" in typed:
                fail("--warm_start_only ends a warm-started run before its first "
                     "update; a --load_checkpoint fork has nothing to transplant")
            # Inherited from a warm-start-only parent (its navigate_final.pt,
            # the transplant at update 0): a fork of it trains.
            cfg.warm_start_only = False
        elif not cfg.warm_start_controller:
            fail("--warm_start_only needs --warm_start_controller")
        elif cfg.ckpt_step_targets or cfg.stop_at_last_step_target:
            fail("--warm_start_only ends the run before its first update, so "
                 "--ckpt_step_targets and --stop_at_last_step_target would never "
                 "act; leave them off (the transplant's run takes none)")


def describe(cfg) -> str:
    return (f"Supervised teacher: labels {cfg.teacher_mode}, speed "
            f"{cfg.label_speed_frac:g} of the step range; value targets "
            f"{cfg.sup_value_targets}"
            + (f" (gamma {cfg.ppo.gamma:g}, gae_lambda {cfg.ppo.gae_lambda:g}, "
               "bootstrapped at truncation)" if cfg.sup_value_targets == "ppo"
               else ""))


def warm_start(agent, cfg, embed_dim: int, device) -> dict:
    """B12: transplant ``cfg.warm_start_controller`` into ``agent``; print and
    return the report. Called on a fresh run only."""
    from ..evaluation.checkpoint_io import cfg_from_checkpoint
    from ..policy import controller_transplant as ct
    path = cfg.warm_start_controller
    ck = torch.load(path, map_location=device, weights_only=False)
    report = ct.transplant(agent, cfg, cfg_from_checkpoint(ck["config"]),
                           ck["agent_state_dict"], embed_dim=embed_dim,
                           source=str(path))
    report["source_sha256"] = file_sha256(path)
    print(ct.describe(report), flush=True)
    return report


def file_sha256(path: str) -> str:
    """sha256 of the whole file (run_manifest.file_digest reads only its
    first megabyte)."""
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_report(save_dir: str, report: dict) -> None:
    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, REPORT_NAME), "w") as f:
        json.dump(report, f, indent=1)


def stream_record(refresher, update: int) -> dict | None:
    """The arena stream a run trains on and where it is: the file, its
    digest and seed, its length, and the line update ``update`` trained on
    (lines cycle: update u reads line ((u - 1) mod n) + 1). None without
    ``--arena_stream``. Update 0 (B12's zero-update checkpoint) has trained
    on no line."""
    stream = getattr(refresher, "stream", None)
    if stream is None:
        return None
    n = len(stream)
    return {"file": stream.path,
            "file_sha256": stream.meta.get("file_sha256"),
            "seed": stream.seed,
            "n_lines": n,
            "update": int(update),
            "line": stream.line(update) if update > 0 else None,
            "passes_completed": int(update) // n if n else None}


def finish_warm_start_only(cfg, agent, world_spec, refresher,
                           report: dict) -> str:
    """``--warm_start_only`` (B12): the transplanted agent as the run's
    ``navigate_final.pt``, a zero-update checkpoint (a step-target
    checkpoint's keys at update 0 and 0 env steps, so a protocol run loads it
    as it loads a native one), with the transplant report inside it as well
    as beside it; the run marked finished; the trainer's end line. It has no
    ``step_target`` key: no step target was crossed, and 0 is outside
    step_targets' domain (parse_target refuses it). Returns the path."""
    from dataclasses import asdict

    import run_manifest

    from . import link
    payload = {
        "agent_state_dict": agent.state_dict(),
        "config": asdict(cfg),
        "world_spec": world_spec,
        "update": 0,
        "cum_episodes": 0,
        "cum_env_steps": 0,
        "controller_transplant": report,
    }
    rec = stream_record(refresher, 0)
    if rec is not None:
        payload["arena_stream"] = rec
    os.makedirs(cfg.save_dir, exist_ok=True)
    path = os.path.join(cfg.save_dir, "navigate_final.pt")
    link.atomic_torch_save(payload, path)
    run_manifest.record_checkpoint(cfg.save_dir, "navigate_final.pt", 0)
    run_manifest.finish(cfg.save_dir)
    print(f"Zero-update checkpoint (the transplanted controller): {path}", flush=True)
    print(f"{link.TRAINING_DONE} reason=warm_start_only u=0 cum_env_steps=0",
          flush=True)
    return path


__all__ = ["CFG_FIELDS", "REPORT_NAME", "SUP_DEFAULTS", "TEACHER_MODES",
           "VALUE_TARGETS", "add_args", "check", "describe", "file_sha256",
           "finish_warm_start_only", "stream_record", "warm_start",
           "write_report"]
