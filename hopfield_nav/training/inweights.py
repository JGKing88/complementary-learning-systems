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
pretraining is identical", plan section 2.5). A warm-started run writes the
transplanted agent as ``navigate_s0.pt``, a zero-update checkpoint in the
step-target format, beside ``controller_transplant.json``, so a protocol run
loads it as it loads a native ``navigate_s1M.pt``; ``--warm_start_only`` ends
the run there. The xi arms put xi last (``--encoded_state_last``) so that
B12's xi columns, at zero, leave the controller's outputs bit-identical.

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

TEACHER_MODES = ("search_then_goal", "goal")
VALUE_TARGETS = ("mc", "ppo")
REPORT_NAME = "controller_transplant.json"
# Not step_targets.filename(0), which reads "navigate_s0G.pt".
ZERO_UPDATE_NAME = "navigate_s0.pt"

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
                        "The transplanted agent is written as navigate_s0.pt, "
                        "a zero-update checkpoint in the step-target format.")
    g.add_argument("--warm_start_only", action=argparse.BooleanOptionalAction,
                   default=None,
                   help="With --warm_start_controller: write navigate_s0.pt, "
                        "navigate_final.pt and controller_transplant.json and "
                        "end the run before its first update (B12, the "
                        "transplanted controller with no native training). The "
                        "schedule is parsed and recorded but never runs.")
    g.add_argument("--encoded_state_last", action=argparse.BooleanOptionalAction,
                   default=None,
                   help="Put the xi channel after every other input channel "
                        "instead of third (the in-weights agents' xi arms; see "
                        "AgentConfig.encoded_state_last).")


def check(cfg, stages, fail, *, load_checkpoint=None, typed=(),
          continuing: bool = False) -> None:
    """Refuse B9/B12 settings that would be ignored or cannot run."""
    sup = [st for st in stages if st.sup]
    if cfg.teacher_mode not in TEACHER_MODES:
        fail(f"--teacher_mode {cfg.teacher_mode!r} is not one of {TEACHER_MODES}")
    if not 0.0 < float(cfg.label_speed_frac) < 1.0:
        fail(f"--label_speed_frac {cfg.label_speed_frac} must lie strictly between "
             "0 and 1: a label at either end of the step range sits where the "
             "polar head's speed likelihood is clamped (runbook D8)")
    if not sup and (cfg.teacher_mode != "search_then_goal"
                    or cfg.label_speed_frac != 0.9
                    or cfg.sup_value_targets != "mc"):
        fail("--teacher_mode, --label_speed_frac and --sup_value_targets act on "
             "sup=1 stages; the schedule has none")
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
        elif not continuing and not os.path.isfile(cfg.warm_start_controller):
            fail(f"--warm_start_controller {cfg.warm_start_controller}: no such file")
    if cfg.warm_start_only:
        if load_checkpoint is not None:
            if "warm_start_only" in typed:
                fail("--warm_start_only ends a warm-started run before its first "
                     "update; a --load_checkpoint fork has nothing to transplant")
            # Inherited from a warm-start-only parent (navigate_s0.pt): a fork
            # of it trains.
            cfg.warm_start_only = False
        elif not cfg.warm_start_controller:
            fail("--warm_start_only needs --warm_start_controller")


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
    print(ct.describe(report), flush=True)
    return report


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


def save_zero_update(cfg, agent, world_spec, refresher, report: dict) -> str:
    """B12: the transplanted agent as ``navigate_s0.pt``, the step-target
    checkpoint format at update 0 and 0 env steps, with the transplant report
    inside it as well as beside it. Returns the path."""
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
        "step_target": 0,
        "controller_transplant": report,
    }
    rec = stream_record(refresher, 0)
    if rec is not None:
        payload["arena_stream"] = rec
    os.makedirs(cfg.save_dir, exist_ok=True)
    path = os.path.join(cfg.save_dir, ZERO_UPDATE_NAME)
    link.atomic_torch_save(payload, path)
    run_manifest.record_checkpoint(cfg.save_dir, ZERO_UPDATE_NAME, 0)
    print(f"Zero-update checkpoint (the transplanted controller): {path}", flush=True)
    return path


def finish_warm_start_only(cfg, agent, world_spec) -> None:
    """``--warm_start_only``: navigate_final.pt (the same weights), the run
    marked finished, and the trainer's end line."""
    from dataclasses import asdict

    import run_manifest

    from . import link
    link.atomic_torch_save({"agent_state_dict": agent.state_dict(),
                            "config": asdict(cfg), "world_spec": world_spec},
                           os.path.join(cfg.save_dir, "navigate_final.pt"))
    run_manifest.record_checkpoint(cfg.save_dir, "navigate_final.pt")
    run_manifest.finish(cfg.save_dir)
    print(f"{link.TRAINING_DONE} reason=warm_start_only u=0 cum_env_steps=0",
          flush=True)


__all__ = ["CFG_FIELDS", "REPORT_NAME", "TEACHER_MODES", "VALUE_TARGETS",
           "ZERO_UPDATE_NAME", "add_args", "check", "describe",
           "finish_warm_start_only", "save_zero_update", "stream_record",
           "warm_start", "write_report"]
