"""Navigation training: PPO over a schedule of explore and exploit stages.

Explore and exploit are two *regimes* an env can be in, not two halves of a
rollout. An exploit env starts with the goal already in its Hopfield and follows
the recall signal; an explore env starts without it and is paid for coverage.
Every update collects rollouts from both and pools them into a single PPO step,
so what a schedule controls is the *fraction of envs in the explore regime* on
each update:

    --schedule "explore:200 ; interleave:800,empty_frac=1.0->0.5,anneal=50 ; exploit:100"

Until 2026-08 that fraction was implicit in four coupled flags -- a
100%-explore warmup prefix plus one monotone anneal -- which could not express
a third segment at all, let alone a stage-specific learning rate or novelty.
Those flags are gone; `hopfield_nav/training/stages.py` holds the grammar,
`training/explore.py` and `training/exploit.py` hold one regime each, and what
is left here is the composition: walk the stages, build each update's rollout
mix, and run the shared machinery around it.

The store head never trains here -- that is `train_store`'s job.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from dataclasses import asdict

import numpy as np
import torch

from cls_paths import run_dir, run_name
import run_manifest
from .config import TrainConfig, validate_train_config
from .encoder_io import load_encoder, validate_config
from .world.env import warn_if_offcell_stores
from .policy.agent import NavAgent, compute_input_dim
from .policy.recurrent import add_recurrent_args
from .policy import channels
from .rollout.collector import RolloutCollector
from .rollout import diagnostics as rollout_diag

# `regime_gap` needs a usable recall on BOTH sides to mean anything. At
# n_distractors = 0 the goal-absent memory is empty, q = 0 exactly, and the
# explore side has no angle at all -- §7.5's degenerate condition. Half the
# steps carrying a recall is a low bar that still excludes that case.
MIN_COS_FRAC = 0.5
from .updates.ppo import ppo_update
from .updates.sup import sup_update
from .training.synth_decode import Synth, rehearse
from .evaluation.checkpoint_io import cfg_from_checkpoint
from .training.cfg_args import settle_encoder
from .training.explore import ExploreRegime
from .training.exploit import ExploitRegime
from .training.task import TaskRegime, merge_visits
from .training.prior import ExplorerPrior
from .rollout import task_stats
from .rollout import lifetime
from .training.refresh import Cadence, Refresher
from .training.refresh import ARENA_HASHES_NAME, StreamRefresher, stream_from_config
from .training import resume as resume_io
from .training import inweights  # B9 and B12, paper memory wave 1
from .training import decode_pretrain  # B15, paper memory wave 1
from .training import step_targets as step_targets_io
from .training import link
from .training.lifetime_gate import LifetimeGate
from .training import lifetime_ppo  # B16, paper memory wave 1
from .world.arena_stream import ArenaSpec, specs_hash
from .memory import backend as memory_backend
from .training.stages import (
    Knobs, ScheduleError, Stage, format_schedule, parse_schedule, resolve,
    stage_at, total_updates,
)
from .policy.action_head import action_bounds_from
from .training.world_setup import (
    build_field, do_eval, set_phase_freeze, setup_run_world,
)


def _compute_epsilon(update: int, base: float, anneal: int) -> float:
    """Linear anneal of ε from `base` → 0 over `anneal` updates (0 = constant).

    `update` is 1-indexed and global: ε is a property of how far the *run* has
    got, not of the current stage. A stage that wants its own value says
    `eps=` and bypasses this entirely.
    """
    if base <= 0:
        return 0.0
    if anneal <= 0:
        return base
    scale = max(0.0, 1.0 - (update - 1) / float(anneal))
    return base * scale


def _compute_log_kappa_max(update: int, base: float, end, anneal: int) -> float:
    """Linear ramp of the kappa CEILING from `base` -> `end` over `anneal`.

    Same shape as `_compute_epsilon`, and for the same reason: it is a property
    of how far the run has got. `end is None` or `anneal <= 0` means constant,
    which is every run before 2026-09-01.
    """
    if end is None or anneal <= 0:
        return base
    t = min(1.0, max(0.0, (update - 1) / float(anneal)))
    return base + t * (float(end) - base)


def _pm_run(cfg: TrainConfig):
    """The paper memory results store's hook for this run (build B5), or None.

    Only with --pm_run_dir. The import is deferred, so a run without the flag
    never loads the store (test_layering's DEFERRED_UPWARD_IMPORTS).
    """
    if not getattr(cfg, "pm_run_dir", None):
        return None
    from analysis.paper_memory.store import TrainingHook
    return TrainingHook.for_dir(cfg.pm_run_dir)


def _pm_beat(cfg: TrainConfig, update: int, env_steps: int, **extra) -> None:
    """Heartbeat from the update loop; the hook writes at most every 2 minutes
    from here, and its own thread writes when an update outlasts that.
    ``extra`` goes into the heartbeat (a lifetime run's ``n_arenas``)."""
    pm = _pm_run(cfg)
    if pm is not None:
        pm.beat(update, env_steps, **extra)


def _pm_finish_requested(cfg: TrainConfig) -> dict | None:
    """--pm_run_dir: a person's request to end the run early, complete
    (`pm finish`, the store's request_finish), or None. One failed open per
    call until a request exists. Without the flag, always None."""
    pm = _pm_run(cfg)
    return None if pm is None else pm.finish_requested()


def _pm_record_checkpoint(cfg: TrainConfig, path: str, update: int | None,
                          if_named: bool = False) -> None:
    """--pm_run_dir: record the sha256 of a checkpoint a protocol run may read
    (a step target, navigate_final.pt, a T1 training's navigate_u<N>.pt) as
    soon as it is written. ``if_named``: skip a file no run id names."""
    pm = _pm_run(cfg)
    if pm is not None:
        pm.record_checkpoint(path, update, if_named=if_named)


def _pm_link_done(cfg: TrainConfig) -> None:
    """`train_navigate` ended (a return, or SystemExit 0) and the hook is
    still open: only the run's real end (the TRAINING_DONE path) calls
    ``pm.finish()``. If B13's link return marked the hook, this was a chained
    link that ended before its Slurm time limit (LINK_DONE): the run stays
    running and writable, with a heartbeat whose state is link_done, and the
    next link's ``pm.start`` picks it up. Without the mark nothing says the
    run can go on, so it fails."""
    pm = _pm_run(cfg)
    if pm is None or not pm.open:
        return
    if pm.link_exit:
        pm.link_done()
    else:
        pm.fail("train_navigate ended without finishing the run and not on B13's "
                "link-return path")


def _missing_parent_message(path: str, pm_run_dir: str | None) -> str:
    """Why --load_checkpoint names no file, for p.error instead of
    torch.load's traceback. The results store renames a checkpoint it retires
    to ``<path>.retired.<UTC>`` (a training started again over it). When a
    store training beside the file (its run directory is the file's
    directory or the one above, or any store run) recorded the retirement,
    the message names that run, when and why it retired the file, where it
    kept it, the run's status now, and how to run this fork again.

    A store fork of a decode pretraining cannot run again under its own run
    id: its config names the parent's sha256, so a new file changes the
    config hash the store planned, and ``pm plan --rerun`` is refused. The
    message then says the fork needs a new run id, with a new model token
    for both the pretraining and the lifetimes (a new lineage)."""
    import glob
    import re

    real = os.path.realpath(path)
    name = os.path.basename(real)
    out = f"{path} does not exist"
    aside = sorted(glob.glob(glob.escape(real) + ".retired.*"))
    try:
        from analysis.paper_memory.store import (StoreError, all_runs, read_manifest,
                                                 recorded_checkpoint)
    except ImportError:
        return out + (f"; it was renamed aside as {aside[-1]}" if aside else "")
    d = os.path.dirname(real)
    dirs = [d, os.path.dirname(d)]
    try:
        dirs += [str(x) for x in all_runs()]
    except (StoreError, OSError):
        pass
    for run in dirs:
        if not os.path.isfile(os.path.join(run, "manifest.json")):
            continue
        try:
            m = read_manifest(run)
        except (StoreError, OSError, ValueError):
            continue
        hits = [e for e in m.get("retired_checkpoints") or []
                if e.get("path") and os.path.realpath(e["path"]) == real]
        if not hits:
            continue
        e, rid, status = hits[-1], m.get("run_id"), m.get("status")
        kept = (f", kept at {e['retired_path']}" if e.get("retired_path")
                else f", not kept ({e.get('retired_path_note')})"
                if "retired_path" in e else "")
        now = recorded_checkpoint(m, name)
        again = (f" and records {name} again at {now[0]} (sha256 {now[1]})"
                 if now is not None else "")
        me = os.path.basename(os.path.normpath(pm_run_dir)) if pm_run_dir else None
        head = (f"{out}: the results store's training {rid} retired it at "
                f"{e.get('retired')} ({e.get('why')}){kept}. {rid} is {status} "
                f"now{again}.")
        dpre = ((m.get("contract") or {}).get("kind") == "ictx-decode-pretrain"
                or "-dpre-" in str(rid))
        if me and dpre:
            new = re.sub(r"^(T\d+-[a-z]+-)([a-z0-9]+)(-dpre-)", r"\g<1>\g<2>r2\g<3>",
                         str(rid))
            if new == str(rid):
                new = "T4-ictx-gru512r2-dpre-xi-aided-s42"
            return (f"{head} {me} cannot run again under its run id: its config names "
                    f"the retired file's sha256, and a new one changes the config "
                    f"hash the store planned, so the store refuses `pm plan --rerun "
                    f"{me}`. A new decode pretraining is a new lineage, which takes a "
                    f"new model token for both the pretraining and the lifetimes "
                    f"(for example {new}): plan both under the new token and fork "
                    f"the new pretraining's {name}")
        plan = (f"plan this run again (`pm plan --rerun {me} --reason TEXT`) and "
                if me else "")
        return (f"{head} Once {rid} is complete, {plan}run this command again, so "
                f"the fork loads the {name} it records then")
    if aside:
        return (f"{out}; it was renamed aside as {aside[-1]}, as the results store "
                "retires a checkpoint, but no store training records the retirement")
    return out


def _load_fork_parent(path: str, cfg: TrainConfig, device) -> dict:
    """The checkpoint a fork's weights come from.

    B15: when the config names a decode pretraining by sha256 (set by
    ``decode_pretrain.note_parent`` in ``build_run``), the file is read once,
    those bytes are hashed and compared with the recorded sha256, and the
    weights load from the same bytes. The sha256 in the run's record is then
    the sha256 of the weights that train, even if the file changed between
    ``build_run`` and here. A file that is gone by then (the store renamed it
    aside) stops the run with ``_missing_parent_message``."""
    want = getattr(cfg, "decode_pretrain_parent_sha256", None)
    if not want:
        return torch.load(path, map_location=device, weights_only=False)
    import hashlib
    import io
    try:
        with open(path, "rb") as f:
            data = f.read()
    except FileNotFoundError:
        raise SystemExit("--load_checkpoint "
                         + _missing_parent_message(path, cfg.pm_run_dir)) from None
    got = hashlib.sha256(data).hexdigest()
    if got != want:
        raise SystemExit(
            f"--load_checkpoint {path}: the file's sha256 is {got} now, not the "
            f"{want} this run recorded as decode_pretrain_parent_sha256 when it "
            "started; it changed between the check and the load, so the run stops "
            "rather than train weights its record does not name")
    return torch.load(io.BytesIO(data), map_location=device, weights_only=False)


def _decode_parent_problems(cfg: TrainConfig, parent_cfg: dict) -> list[str]:
    """B15: what is wrong with the decode pretraining a fork reads, judged as
    the results store judges a protocol run's parent (store._parent_problems).

    A pretraining that ran in the store (its config has pm_run_dir) is read
    only through the file it recorded: the run is complete, it recorded the
    file cfg.decode_pretrain_parent resolves to (record_checkpoint, by name and
    path), and the file still has the sha256 it recorded. A pretraining outside
    the store has nothing to check here; a paper ictx-aided-train run's plan
    refuses one (the store ties the file to the store pretraining of the
    kind's id), and a smoke run may fork it.
    """
    parent_run = parent_cfg.get("pm_run_dir")
    real = cfg.decode_pretrain_parent
    if not parent_run:
        return []
    from analysis.paper_memory.store import (StoreError, read_manifest,
                                             recorded_checkpoint)
    try:
        m = read_manifest(parent_run)
    except (StoreError, OSError, ValueError) as exc:
        return [f"the decode pretraining's store run {parent_run} has no readable "
                f"manifest ({exc})"]
    out = []
    if m.get("status") != "complete":
        out.append(f"the decode pretraining's store run {m.get('run_id')} is "
                   f"{m.get('status')}, not complete")
    name = os.path.basename(real)
    rec = recorded_checkpoint(m, name)
    if rec is None:
        out.append(f"the decode pretraining's store run {m.get('run_id')} recorded "
                   f"no sha256 for {name}")
    else:
        if os.path.realpath(str(rec[0])) != real:
            out.append(f"{real} is not the file the decode pretraining's store run "
                       f"{m.get('run_id')} recorded, {rec[0]}")
        if rec[1] != cfg.decode_pretrain_parent_sha256:
            out.append(f"{real} has sha256 {cfg.decode_pretrain_parent_sha256}, not "
                       f"{rec[1]}, which the decode pretraining's store run "
                       f"{m.get('run_id')} recorded")
    return out


def run_navigate(
    cfg: TrainConfig,
    stages: list[Stage],
    worlds,
    agent,
    embed_dim,
    device,
    use_wandb: bool,
    eval_world,
    eval_every: int,
    ckpt_every: int,
    dist_rng: np.random.RandomState | None = None,
    ckpt_world: dict | None = None,
    refresher: Refresher | None = None,
    record_world=None,
    start_update: int = 0,
    resume_state: dict | None = None,
    parent_ckpt: str | None = None,
) -> dict:
    """Walk the schedule, one pooled PPO update per step.

    Everything the schedule does not control is read off `cfg`: the run-wide
    novelty / ε / distractor counts and the three global anneals (novelty,
    ε, movement_log_std) that are keyed off the global update counter rather
    than a stage-local one.

    `refresher`, when given, re-draws some of each train env's traits on its own
    cadence; `record_world` rewrites `world.json` so the growing union of values
    training has used stays on disk. Both are None for a run whose envs are
    fixed, which is every run before 2026-08.

    `start_update` is the last update a resumed run completed, so the loop picks
    up at the next one. It is not merely where the counter starts: five separate
    schedules below are keyed off the global update number, and every one of
    them would otherwise re-run its opening from a mid-run policy.
    """
    n_updates_total = total_updates(stages)
    print(f"\n=== navigate: {format_schedule(stages)} "
          f"({n_updates_total} updates"
          + (f", resuming at u{start_update + 1}" if start_update else "")
          + ") ===", flush=True)

    set_phase_freeze(agent, freeze_move=False, freeze_store=cfg.freeze_store,
                     freeze_value=False, freeze_rnn=False)
    trainable = [p for p in agent.parameters() if p.requires_grad]
    mem_scale = float(getattr(cfg.agent, "trainable_memory_lr_scale", 1.0))
    if getattr(agent, "has_trainable_memory", False) and mem_scale != 1.0:
        # The memory in its own group at lr x mem_scale; the lr schedule
        # below multiplies each group's lr_scale in.
        mem = {id(p) for p in agent.memory.parameters()}
        optimizer = torch.optim.Adam(
            [{"params": [p for p in trainable if id(p) not in mem], "lr_scale": 1.0},
             {"params": [p for p in trainable if id(p) in mem], "lr_scale": mem_scale}],
            lr=cfg.ppo.lr)
        optimizer.param_groups[1]["lr"] = cfg.ppo.lr * mem_scale
    else:
        optimizer = torch.optim.Adam(trainable, lr=cfg.ppo.lr)
    # The explorer prior (training/prior.py, docs/EXPLORE_FIRST_PLAN.md §4):
    # anchored to the weights as they are RIGHT HERE, which is the parent
    # checkpoint's, before any step. A continued run would anchor to its own
    # mid-run weights, which is a different and wrong prior, so it is refused
    # rather than silently redefined.
    prior = None
    if (float(getattr(cfg, "ewc_lambda", 0.0)) > 0
            or float(getattr(cfg, "prior_kl_coef", 0.0)) > 0):
        if parent_ckpt is None:
            raise ValueError("--ewc_lambda / --prior_kl_coef anchor the policy "
                             "to the checkpoint it was forked from; they need "
                             "--load_checkpoint")
        if start_update:
            raise ValueError("the explorer prior does not support "
                             "--continue_from (the anchor would be the "
                             "resumed weights, not the explorer's)")
        prior = ExplorerPrior(
            agent, ewc_lambda=float(getattr(cfg, "ewc_lambda", 0.0)),
            kl_coef=float(getattr(cfg, "prior_kl_coef", 0.0)),
            fisher_trajectories=int(getattr(cfg, "fisher_trajectories", 256)))
        print(f"Explorer prior: {prior.describe()} (anchor = {parent_ckpt})",
              flush=True)
    # One optimizer for the whole run: stages are segments of a single training
    # trajectory, so Adam's moments carry across a boundary. A stage-level `lr`
    # retunes the existing group instead of building a new optimizer.
    current_lr = cfg.ppo.lr
    # KL-adaptive multiplier on the base lr (PPOConfig.adaptive_kl). Carried in
    # the resume point so a continuation does not restart at 1.0.
    adaptive_lr_mult = float((resume_state or {}).get("adaptive_lr_mult", 1.0))

    # After the freeze, because the freeze is what decides which parameters Adam
    # owns and therefore what shape its state has to be. The RNG is *not*
    # restored here -- see just above the loop for why it has to be last.
    if resume_state is not None:
        resume_io.restore_optimizer(
            optimizer, resume_state["optimizer_state_dict"],
            source=resume_state["_path"])
        print(f"Restored optimizer moments from {resume_state['_path']}",
              flush=True)

    # Captured once: the resume points written below have to name the wandb run
    # they belong to, so a continuation can reattach to it rather than opening
    # a second one.
    wandb_id = None
    if use_wandb:
        import wandb
        wandb_id = getattr(wandb.run, "id", None)

    # Distractors are a property of the run, not of an update -- see
    # ExploitRegime for why the count reaching 0 must not change the code path.
    use_distractors = (
        cfg.n_train_distractors_max > 0
        or (cfg.n_train_distractors_max_end or 0) > 0
        or any(s.dist_max for s in stages if s.dist_max is not None)
    )
    use_emp_distractors = (
        cfg.n_train_emp_distractors_max > 0
        or (cfg.n_train_emp_distractors_max_end or 0) > 0
        or any(s.emp_dist_max for s in stages if s.emp_dist_max is not None)
    )
    if use_distractors or use_emp_distractors:
        if dist_rng is None:
            dist_rng = np.random.RandomState(cfg.seed + 7919)
        if use_distractors:
            print(f"Exploit-regime distractors per rollout: "
                  f"~U[{cfg.n_train_distractors_min}, "
                  f"{cfg.n_train_distractors_max}]", flush=True)
        if use_emp_distractors:
            print(f"Explore-regime distractors per rollout: "
                  f"~U[{cfg.n_train_emp_distractors_min}, "
                  f"{cfg.n_train_emp_distractors_max}] (no goal pattern)",
                  flush=True)

    exploit_regime = ExploitRegime(cfg, embed_dim, device, dist_rng,
                                   use_distractors=use_distractors)
    if (not cfg.freeze_store
            and not ExploitRegime.allows_store
            and not ExploreRegime.allows_store
            and cfg.hopfield.store_cost == 0
            and cfg.hopfield.store_bonus == 0
            and cfg.ppo.store_bc_weight == 0):
        print(
            "  WARNING: --no-freeze_store, but neither regime allows stores and "
            "there is no store_cost, store_bonus or store_bc_weight. The store "
            "head would take policy-gradient updates from an action with no "
            "consequence -- noise into the store logits and, through the shared "
            "trunk, into movement. Give the action a consequence or leave the "
            "head frozen.", flush=True)

    explore_regime = ExploreRegime(cfg, embed_dim, device, dist_rng,
                                   goals_off=cfg.explore_goals_off,
                                   use_distractors=use_emp_distractors,
                                   ends_on_goal=cfg.explore_ends_on_goal)

    # The task-faithful regime (docs/TASK_FAITHFUL_PLAN.md). Built whenever a
    # `task` stage exists; its distractor range is the exploit one
    # (`dist_min..dist_max`) -- there is one memory per trajectory and it
    # starts with distractors only.
    task_stages = [st for st in stages if st.kind == "task"]
    task_regime = None
    if task_stages:
        task_regime = TaskRegime(cfg, embed_dim, device, dist_rng,
                                 use_distractors=use_distractors,
                                 batch_size=cfg.batch_envs)
        _n_reps_chk = max(int(getattr(cfg, "env_repeats", 1) or 1), 1)
        for st in task_stages:
            _v = int(st.visits or 1)
            if _n_reps_chk % _v != 0:
                raise ValueError(
                    f"task stage visits={_v} needs --env_repeats to be a "
                    f"multiple of it (got {_n_reps_chk}): a visit sequence is "
                    f"consecutive rollouts of one env within one update")
        _vis = ", ".join(str(int(st.visits or 1)) for st in task_stages)
        print(f"Task regime: search -> oracle store at the first goal touch "
              f"(once, never off-goal, head never writes) -> teleport and "
              f"continue; novelty/epsilon before the store only; one Hopfield "
              f"per trajectory"
              + (f" with ~U[{cfg.n_train_distractors_min}, "
                 f"{cfg.n_train_distractors_max}] distractors"
                 if use_distractors else " (no distractors)")
              + f"; visits={_vis} (memory kept across consecutive rollouts "
              f"of an env, state reset each rollout); novelty after the store: "
              f"{'ON' if getattr(cfg, 'task_novelty_after_store', False) else 'off'}"
              f"; input_goal_in_memory="
              f"{bool(getattr(cfg.agent, 'input_goal_in_memory', False))}",
              flush=True)
        if bool(getattr(cfg.agent, "input_goal_in_memory", False)):
            raise ValueError("the task regime never runs with "
                             "input_goal_in_memory (docs/TASK_FAITHFUL_PLAN.md §0.6)")

    if refresher is not None:
        print(f"Env refresh: {refresher.cadence.describe()} (train envs only; "
              f"the validation set is drawn once and held)", flush=True)

    n_envs = cfg.envs_per_world

    # Snapshot the config *before* the temporary overrides below. Checkpoints
    # are written mid-loop, at a moment when `novelty_reward` has been zeroed
    # for the eval that may follow and `store_bc_weight` is held at 0 for the
    # duration -- so `asdict(cfg)` taken there records the loop's scratch
    # values as if they were the run's settings. That was invisible while a
    # checkpoint's config was only ever read for its architecture; it stops
    # being invisible now that --load_checkpoint inherits the whole recipe.
    ckpt_config = asdict(cfg)

    saved = {
        "auto_nav_warmup": cfg.hopfield.auto_nav_warmup,
        "auto_store_warmup": cfg.hopfield.auto_store_warmup,
        "store_bc_weight": cfg.ppo.store_bc_weight,
        "bce_detach_trunk": cfg.ppo.bce_detach_trunk,
        "novelty_reward": cfg.hopfield.novelty_reward,
    }
    cfg.hopfield.auto_nav_warmup = 0
    cfg.hopfield.auto_store_warmup = 0
    cfg.ppo.store_bc_weight = 0.0
    cfg.ppo.bce_detach_trunk = False

    base_novelty = cfg.hopfield.novelty_reward

    log_std_anneal_active = (
        cfg.log_std_anneal_target is not None
        and cfg.log_std_anneal_end_update > cfg.log_std_anneal_start_update
    )
    # `getattr(..., None) is not None`, not `hasattr`: under
    # state_dependent_std the attribute exists and holds None, so hasattr is
    # True and the .detach() below dies.
    log_std_init_val = (
        float(agent.movement_log_std.detach().mean().item())
        if getattr(agent, "movement_log_std", None) is not None else None)

    # A knob that is accepted, echoed and then silently discarded is the most
    # expensive kind of bug this project has: `--freeze_log_std` did nothing on
    # this trainer for the whole v35 lineage, and `--epsilon_explore 0.3` on an
    # exploit-only schedule burned a run producing numbers bit-identical to its
    # control. Epsilon reaches the ROLLOUT only through the explore regime --
    # `exploit.py` hard-zeros it, because with the goal already in memory a
    # random action is a wasted step rather than exploration.
    # B16: a lifetime stage trained by PPO (no sup=1) passes epsilon to its
    # trials too, where it acts until the row has found the arena's goal.
    if cfg.epsilon_explore > 0 and not any(
            s.kind in ("explore", "interleave", "task")
            or (s.kind == "lifetime" and not s.sup) for s in stages):
        print(f"  WARNING: --epsilon_explore {cfg.epsilon_explore} is INERT for "
              f"this schedule. Epsilon applies to explore rollouts only, and "
              f"this run has none ({', '.join(s.kind for s in stages)}). The "
              f"value will be ignored -- do not read it as an active knob.",
              flush=True)

    # None follows the rollout length, which is what every run did before
    # `eval_max_steps` existed.
    eval_max_steps = (cfg.eval_max_steps if cfg.eval_max_steps is not None
                      else cfg.steps_per_rollout)

    # Wall-clock per update, excluding eval. Sizing a run from checkpoint
    # mtimes conflates the two and gets the answer wrong by the eval's share.
    t_update_mark = time.time()
    n_updates_timed = 0
    # Split of that wall-clock between collecting and optimizing, so a pool
    # shape can be sized from where the time actually goes: the serial
    # rollout calls do not shrink with batch_envs, the PPO term grows with
    # epochs x minibatches.
    t_roll_acc = t_ppo_acc = 0.0

    # Whether the store action writes / learns / pays is decided by three
    # unrelated mechanisms in three files; say so once, from the first spec
    # actually built rather than from a flag that could drift from it.

    # Last thing before the first update, and deliberately so. The saved state
    # is the stream as it stood at the *end* of an update, so every draw between
    # here and the loop is one the original run made before its first update,
    # not after its last -- restoring any earlier lets the setup below consume
    # from the restored stream and puts the continuation a few draws out of step
    # forever. Measured: restoring above the ExploreRegime constructor diverged
    # the weights at 8e-3 by the second continued update.
    if resume_state is not None:
        resume_io.restore_rng(resume_state.get("rng"))
        if dist_rng is not None and resume_state.get("dist_rng") is not None:
            dist_rng.set_state(resume_state["dist_rng"])
        resume_io.restore_env_rng(resume_state.get("env_rng"), worlds, eval_world)
        print(f"Restored RNG streams (global, distractor, per-env); "
              f"continuing at u{start_update + 1}", flush=True)

    # Captured before the loop: the ramp target for
    # revisit_anneal_updates. cfg.hopfield.revisit_penalty is
    # overwritten each update, so reading it inside the loop would
    # ramp toward the previous iteration's value and decay to 0.
    _rp_target = float(getattr(cfg.hopfield, 'revisit_penalty', 0.0))

    # Sample accounting (docs/EXPERIMENTS_SAMPLE_EFF.md). Episodes are exact
    # from the pool shape; env-steps are the REALIZED count -- an exploit row
    # ends on arrival, so `envs x batch x steps` is only a ceiling and the
    # ceiling overstates d0_base by 1.8x. Cumulative, carried across a
    # --continue_from so a resumed run's total is the run's total, and written
    # into every checkpoint so a probe can read the cost of what it scores.
    cum_episodes = int((resume_state or {}).get("cum_episodes", 0))
    cum_env_steps = int((resume_state or {}).get("cum_env_steps", 0))

    # A fork is scored BEFORE its first step, on this run's own validation
    # envs: the parent's row at u0, so every later eval of the run is a
    # delta against what it started from rather than against a number
    # measured elsewhere on other envs (docs/EXPLORE_FIRST_PLAN.md §1). A
    # fresh run has nothing to score, and a continued run already has it.
    # B17: a meta-training's evals play the starting weights without any
    # inner step, so their tags say so (navigate_u25_unadapted).
    _unadapted = "_unadapted" if getattr(cfg, "meta_inner_config", "") else ""
    if eval_world is not None and parent_ckpt is not None and not start_update:
        print(f"  [navigate_u0{_unadapted}] samples={{'episodes': 0, 'env_steps': 0}}",
              flush=True)
        do_eval(cfg, agent, eval_world, device, f"navigate_u0{_unadapted}", use_wandb,
                max_steps=eval_max_steps)

    # Idea 3: rehearse synthetic lifetimes after every update (§7.6).
    synth = (Synth(cfg, device) if getattr(cfg, "synth_rehearsal_steps", 0) > 0
             else None)

    # B13: the curriculum gate on arenas per lifetime, and the checkpoints at
    # environment-step targets. Both carry state that --continue_from restores
    # exactly: the gate's n and window, and which targets are already saved.
    gate = None
    if getattr(cfg, "lifetime_gate", None) is not None:
        gate = LifetimeGate(cfg.lifetime_gate, cfg.lifetime_gate_window,
                            cfg.lifetime_gate_start)
        if (resume_state or {}).get("lifetime_gate") is not None:
            gate.load_state_dict(resume_state["lifetime_gate"])
        print(f"Lifetime gate: {gate.describe()}", flush=True)
    # B17: first-order meta-training of the starting weights replaces the
    # lifetime stage's supervised update (analysis/paper_memory/meta.py).
    meta_trainer = None
    if getattr(cfg, "meta_inner_config", ""):
        from analysis.paper_memory.meta import MetaTrainer
        meta_trainer = MetaTrainer(cfg, agent)
        if (resume_state or {}).get("meta") is not None:
            meta_trainer.load_state_dict(resume_state["meta"])
        print(meta_trainer.describe(), flush=True)
    step_targets = [int(t) for t in (getattr(cfg, "ckpt_step_targets", None) or [])]
    step_targets_saved = [int(t) for t in
                          (resume_state or {}).get("step_targets_saved", [])]
    stop_at_cap = bool(step_targets) and bool(
        getattr(cfg, "stop_at_last_step_target", False))
    if step_targets:
        print("Step-target checkpoints: "
              + " ".join(step_targets_io.label(t) for t in step_targets)
              + (f" (the run stops at {step_targets_io.label(max(step_targets))})"
                 if stop_at_cap else ""), flush=True)
    # B16: a tuning run's budget, one of the step targets (validated in main).
    stop_env_steps = getattr(cfg, "stop_at_env_steps", None)
    if stop_env_steps is not None:
        print(f"Env-step budget: the run stops at the update that reaches "
              f"{step_targets_io.label(stop_env_steps)} (--stop_at_env_steps)",
              flush=True)
    # B13: chained Slurm links (training/link.py). The resume cadence, the
    # job's end time for --exit_before_slurm_end_min, and the curriculum stop.
    resume_every = getattr(cfg, "resume_every", None)
    stop_gate_n = getattr(cfg, "stop_at_gate_n", None)
    link_end = link_margin_s = None
    if getattr(cfg, "exit_before_slurm_end_min", None) is not None:
        link_margin_s = 60.0 * float(cfg.exit_before_slurm_end_min)
        # Raises inside a Slurm job with no end time in the future; outside
        # Slurm the link exit is off (validator checks this too, before any
        # loading).
        link_end, _src = link.link_end_time()
        if link_end is None:
            print(f"Link exit: INACTIVE, {_src}", flush=True)
        else:
            print(f"Link exit: the job ends at "
                  f"{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(link_end))} "
                  f"({_src}, {(link_end - time.time()) / 60:.1f} min from now); "
                  f"the link ends after the first update that finishes with "
                  f"less than {cfg.exit_before_slurm_end_min:g} min left",
                  flush=True)
    last_update, done_reason = start_update, "schedule_end"
    # B13 (review N3): a segment that resumes after its run already stopped
    # (it died between the stop's resume write and navigate_final.pt) runs no
    # further update. It skips the loop and goes on, as a finished run does,
    # to the final evaluation and then navigate_final.pt.
    first_update = start_update + 1
    if start_update and stop_at_cap and cum_env_steps >= max(step_targets):
        done_reason, first_update = "last_step_target", n_updates_total + 1
        print(f"  already stopped: cum_env_steps={cum_env_steps} at u{start_update} "
              f"reached the last step target "
              f"{step_targets_io.label(max(step_targets))}; no further update",
              flush=True)
    elif (start_update and gate is not None and stop_gate_n is not None
          and gate.held(stop_gate_n)):
        done_reason, first_update = f"gate_held_{stop_gate_n}", n_updates_total + 1
        print(f"  already stopped: the curriculum gate at u{start_update} held "
              f"{stop_gate_n} arenas for a full window ({gate.describe()}); "
              f"no further update", flush=True)
    elif (start_update and stop_env_steps is not None
          and cum_env_steps >= stop_env_steps):
        done_reason, first_update = "env_step_budget", n_updates_total + 1
        print(f"  already stopped: cum_env_steps={cum_env_steps} at u{start_update} "
              f"reached the env-step budget {step_targets_io.label(stop_env_steps)}; "
              f"no further update", flush=True)
    elif (start_update and start_update < n_updates_total
          and _pm_finish_requested(cfg) is not None):
        # Paper memory round 15: a person's finish, requested between links
        # or before this continuation; the run ends at its resume point.
        # Round 18 N5: a resume point at the end of the schedule (a link
        # that died after its last update) ended the run on its own first.
        _fin = _pm_finish_requested(cfg)
        done_reason, first_update = "finish_requested", n_updates_total + 1
        print(f"  already stopped: a person asked to finish the run ({_fin['who']} at "
              f"{_fin['time']}: {_fin['reason']}); no further update after "
              f"u{start_update}", flush=True)

    for update in range(first_update, n_updates_total + 1):
        stage, local_update = stage_at(stages, update)

        # Before the rollouts, so this update trains on the envs it records.
        # Every value drawn here is folded into `split.used` by the refresher
        # itself -- see training/refresh.py for why that cannot be a second,
        # forgettable call.
        refreshed = () if refresher is None else refresher.maybe_refresh(update)

        # log_std anneal: programmatically interpolate the parameter from its
        # init value to the target value across [start, end] update window.
        if log_std_anneal_active and log_std_init_val is not None:
            if update >= cfg.log_std_anneal_end_update:
                t_ls = 1.0
            elif update <= cfg.log_std_anneal_start_update:
                t_ls = 0.0
            else:
                t_ls = (update - cfg.log_std_anneal_start_update) / float(
                    cfg.log_std_anneal_end_update - cfg.log_std_anneal_start_update)
            new_log_std = log_std_init_val + t_ls * (
                cfg.log_std_anneal_target - log_std_init_val)
            with torch.no_grad():
                # No global parameter to anneal under a state-dependent head;
                # the schedule would have to become a bias offset, which is a
                # separate design question. Left unapplied rather than
                # half-applied.
                if getattr(agent, "movement_log_std", None) is not None:
                    agent.movement_log_std.data.fill_(new_log_std)

        # Anneal novelty if requested.
        if cfg.novelty_anneal:
            scale = max(0.0, 1.0 - (update - 1) / max(n_updates_total, 1))
            current_novelty = base_novelty * scale
        else:
            current_novelty = base_novelty

        # Distractor curriculum: linearly ramp max counts from start to end
        # over the first `distractor_curriculum_updates`.
        if cfg.distractor_curriculum_updates > 0:
            t = min(1.0, max(0.0,
                             (update - 1) / float(cfg.distractor_curriculum_updates)))
        else:
            t = 1.0
        if cfg.n_train_distractors_max_end is not None:
            cur_distractors_max = int(round(
                cfg.n_train_distractors_max
                + t * (cfg.n_train_distractors_max_end - cfg.n_train_distractors_max)
            ))
        else:
            cur_distractors_max = cfg.n_train_distractors_max
        if cfg.n_train_emp_distractors_max_end is not None:
            cur_emp_distractors_max = int(round(
                cfg.n_train_emp_distractors_max
                + t * (cfg.n_train_emp_distractors_max_end
                       - cfg.n_train_emp_distractors_max)
            ))
        else:
            cur_emp_distractors_max = cfg.n_train_emp_distractors_max

        # The run-wide values for this update, then the stage's overrides.
        knobs = resolve(stage, local_update, Knobs(
            lr=cfg.ppo.lr,
            empty_frac=0.0,             # always replaced by resolve()
            novelty=current_novelty,
            eps=_compute_epsilon(update, cfg.epsilon_explore,
                                 cfg.epsilon_anneal_updates),
            dist_min=cfg.n_train_distractors_min,
            dist_max=cur_distractors_max,
            emp_dist_min=cfg.n_train_emp_distractors_min,
            emp_dist_max=cur_emp_distractors_max,
        ))

        # revisit_penalty for this update. Assigned onto cfg rather than
        # passed, for the same reason as the kappa ceiling below: the
        # collector reads it where it computes the reward and no other caller
        # needs to know. `_rp_target` is captured before the loop so the ramp
        # is always toward the CONFIGURED value, never toward whatever the
        # previous iteration left behind.
        if getattr(cfg.hopfield, "revisit_anneal_updates", 0) > 0:
            _rp_frac = min(1.0, float(update)
                           / float(cfg.hopfield.revisit_anneal_updates))
            cfg.hopfield.revisit_penalty = _rp_target * _rp_frac

        # The kappa ceiling for this update. Assigned onto the head rather
        # than passed, because it is read at forward time and nothing else
        # needs to know about it.
        if getattr(cfg.agent, "log_kappa_max_end", None) is not None:
            _lkm = _compute_log_kappa_max(
                update, cfg.agent.log_kappa_max,
                cfg.agent.log_kappa_max_end,
                cfg.agent.log_kappa_anneal_updates)
            _head = getattr(agent, "polar_head", None)
            if _head is not None:
                _head.log_kappa_max = _lkm

        # The lr this update runs at: the schedule's base, times the warmup
        # ramp, times the KL-adaptive multiplier carried from the last update.
        _wu = int(getattr(cfg.ppo, "lr_warmup_updates", 0) or 0)
        if _wu > 0 and update <= _wu:
            _f0 = float(getattr(cfg.ppo, "lr_warmup_start_frac", 0.1))
            _warm = _f0 + (1.0 - _f0) * (update - 1) / float(max(_wu - 1, 1))
        else:
            _warm = 1.0
        lr_now = knobs.lr * _warm * adaptive_lr_mult
        if lr_now != current_lr:
            for group in optimizer.param_groups:
                group["lr"] = lr_now * group.get("lr_scale", 1.0)
            current_lr = lr_now

        # Regime slots: envs x repeats. `n_reps` > 1 collects each env that
        # many times in one update, each pass under its own regime draw --
        # what lets a run with fewer envs than 1/empty_frac interleave at all.
        n_reps = max(int(getattr(cfg, "env_repeats", 1) or 1), 1)
        n_slots = n_envs * n_reps
        n_emp_now = int(round(n_slots * knobs.empty_frac))
        n_pre_now = n_slots - n_emp_now

        # WHICH envs are exploit, as opposed to how many. Positionally, the
        # count alone decides: the first `n_pre_now` are exploit every update,
        # so at a fixed `empty_frac` a given env is in the same regime for the
        # whole run. That is a memorization channel -- the policy can learn
        # "this env's walls mean the recall signal is trustworthy" and gate on
        # env identity instead of on the signal, which is exactly the skill the
        # interleaved schedule exists to teach, and which does not transfer to
        # a held-out env.
        #
        # `shuffle` re-draws the assignment every update from the run's own RNG,
        # so an env is exploit on some updates and explore on others and its
        # identity carries no information about its regime. `index` is the
        # historical behaviour and stays the default, because every run before
        # 2026-08-14 was trained under it.
        if cfg.regime_assignment == "shuffle":
            is_pre = np.zeros(n_slots, dtype=bool)
            is_pre[np.random.permutation(n_slots)[:n_pre_now]] = True
        else:
            is_pre = np.arange(n_slots) < n_pre_now

        rollouts = []
        pre_flags: list[bool] = []
        t_roll0 = time.time()
        _base_obs_dropout = float(getattr(cfg, "obs_dropout", 0.0) or 0.0)
        _base_heading_dropout = float(getattr(cfg.hopfield, "heading_dropout", 0.0) or 0.0)
        is_task = stage.kind == "task"
        n_visits = int(getattr(knobs, "visits", 1) or 1) if is_task else 1
        # Idea 3 (memory_backend "none"): the recurrent state is the memory,
        # so it is carried across a visit sequence the way the other backends
        # carry theirs, and PPO trains each sequence as one trajectory.
        carry_state = is_task and memory_backend.is_none(cfg)
        seq_of: list[tuple] = []
        # Idea 3, stage 2: one short continual-protocol lifetime per row
        # (rollout/lifetime.py), recurrent state carried through it, each
        # row's lifetime one PPO trajectory.
        is_lifetime = stage.kind == "lifetime"
        lifetime_packed, lifetime_out = [], []
        # Idea 3, supervised (GRID_MLP_NAV_PLAN §7.6): the collector's teacher
        # labels every step and makes a `beta` share of the moves; no epsilon.
        is_sup = bool(getattr(knobs, "sup", False))
        t_beta = float(knobs.beta) if is_sup else None
        if is_lifetime:
            cfg.hopfield.novelty_reward = knobs.novelty
            # B13: arenas per lifetime from the curriculum gate (the stage's
            # `envs` is its ceiling), and with lifetime_order "stream" the
            # update's train envs in index order, in disjoint blocks.
            n_life = gate.arenas(knobs.envs) if gate is not None else knobs.envs
            stream = getattr(cfg, "lifetime_order", "random") == "stream"
            # With --arena_stream as well, each lifetime's arenas are checked
            # against the stream file's own cut of this update's line
            # (ArenaStream.lifetimes), and their indices and spec hash logged.
            arena_stream = getattr(refresher, "stream", None) if stream else None
            stream_picks = []
            for w_idx, world in enumerate(worlds):
                collector = RolloutCollector(world.field, cfg, embed_dim, device)
                blocks = (lifetime.stream_lifetimes(len(world.envs), knobs.envs,
                                                    n_life) if stream else None)
                for _rep in range(len(blocks) if stream else n_reps):
                    # Which arenas, and in which order they are introduced:
                    # re-drawn per lifetime from the run's own RNG, or under
                    # "stream" the next block of envs in index order.
                    pick = (blocks[_rep] if stream else
                            np.random.permutation(len(world.envs))[:n_life])
                    if arena_stream is not None:
                        _g = (w_idx * len(world.envs)) // knobs.envs + _rep
                        _want = list(arena_stream.lifetimes(update, knobs.envs)[_g][:n_life])
                        _got = [ArenaSpec.from_env(world.envs[k], world.offsets[k])
                                for k in pick]
                        if _got != _want:
                            raise RuntimeError(
                                f"update {update}: lifetime {_g} trains on envs "
                                f"{list(pick)}, which are not the first {n_life} "
                                f"arenas of the stream's lifetime {_g} (line "
                                f"{arena_stream.line(update)})")
                        stream_picks.append(([w_idx * len(world.envs) + int(k)
                                              for k in pick], specs_hash(_got)))
                    # B17: the meta-training's lifetime adapts each row's own
                    # weights after each trial in a new arena.
                    _run = (lifetime.run_lifetime if meta_trainer is None
                            else meta_trainer.run_lifetime)
                    _rs, _order = _run(
                        collector, agent, [world.envs[k] for k in pick],
                        [world.offsets[k] for k in pick], n_envs=n_life,
                        iters=knobs.iters, epsilon=0.0 if is_sup else knobs.eps,
                        update_idx=update, teacher_beta=t_beta,
                        teacher_noise_deg=cfg.teacher_noise_deg, k=knobs.k)
                    rollouts.extend(_rs)
                    pre_flags.extend([False] * len(_rs))
                    # B9: --sup_value_targets ppo keeps a one-trial
                    # lifetime's bootstrap, as PPO's returns would.
                    if meta_trainer is None:
                        lifetime_packed.append(lifetime.pack(
                            _rs, keep_bootstrap=is_sup and getattr(
                                cfg, "sup_value_targets", "mc") == "ppo"))
                    lifetime_out.append(lifetime.trial_outcomes(_rs, _order))
            if arena_stream is not None:
                print(f"  u{update} stream lifetimes: line={arena_stream.line(update)} "
                      f"n={n_life} envs="
                      + " ".join(",".join(map(str, p)) for p, _ in stream_picks)
                      + " hashes=" + ",".join(h for _, h in stream_picks),
                      flush=True)
        else:
            for w_idx, world in enumerate(worlds):
                vh = world.field
                collector = RolloutCollector(vh, cfg, embed_dim, device)
                for local_idx, env in enumerate(world.envs):
                    env_offset = world.offsets[local_idx]
                    # The memory a visit sequence carries: None at the start of a
                    # sequence, otherwise the previous rollout's Hopfields and
                    # "goal stored" flags (task regime only).
                    _carry_hops, _carry_fired, _carry_h = None, None, None
                    for slot in range(local_idx * n_reps, (local_idx + 1) * n_reps):
                        if is_task:
                            regime = task_regime
                        else:
                            regime = (exploit_regime if is_pre[slot]
                                      else explore_regime)
                        pre_flags.append(bool(is_pre[slot]))
                        # Before the spec: the exploit regime reads
                        # `env.goal_location` when it builds the memory. Under
                        # the task regime a redraw happens once per visit
                        # sequence -- the goal the memory holds must stay the
                        # goal the arena pays at.
                        _visit = (slot - local_idx * n_reps) % n_visits
                        if getattr(cfg, "redraw_goal_per_rollout", False) and (
                                not is_task or _visit == 0):
                            env.reset_goal()
                        if is_task:
                            if _visit == 0:
                                _carry_hops, _carry_fired, _carry_h = None, None, None
                            spec = regime.spec(w_idx, world, local_idx, env,
                                               env_offset, knobs,
                                               hops=_carry_hops,
                                               store_fired=_carry_fired)
                        else:
                            spec = regime.spec(w_idx, world, local_idx, env,
                                               env_offset, knobs)
                        # The collector reads novelty off cfg and the goal reward
                        # off the env, so the regime's choice has to be written
                        # into both.
                        cfg.hopfield.novelty_reward = spec.novelty_reward
                        env.goals_active = spec.goals_active
                        # Regime-specific input dropout: exploit rollouts may run
                        # under their own rates; the run-wide values are restored
                        # after the loop (as novelty is).
                        _eod = getattr(cfg, "exploit_obs_dropout", None)
                        _ehd = getattr(cfg, "exploit_heading_dropout", None)
                        cfg.obs_dropout = (float(_eod) if (is_pre[slot] and _eod is not None)
                                           else _base_obs_dropout)
                        cfg.hopfield.heading_dropout = (
                            float(_ehd) if (is_pre[slot] and _ehd is not None)
                            else _base_heading_dropout)
                        rollout = collector.collect_rollout(
                            env, agent, spec.hop, allow_store=spec.allow_store,
                            h_rnn=_carry_h if carry_state else None,
                            env_offset=env_offset,
                            update_idx=update, aux_scale=1.0,
                            epsilon_now=0.0 if is_sup else spec.epsilon,
                            goal_in_memory_init=spec.goal_in_memory_init,
                            ends_on_goal=spec.ends_on_goal,
                            task_mode=spec.task_mode,
                            store_fired_init=spec.store_fired_init,
                            teacher_beta=t_beta,
                            teacher_noise_deg=cfg.teacher_noise_deg,
                        )
                        rollouts.append(rollout)
                        seq_of.append((w_idx, local_idx,
                                       (slot - local_idx * n_reps) // n_visits))
                        if is_task:
                            _carry_hops = spec.hop
                            _carry_fired = rollout.store_fired_final
                            _carry_h = rollout.h_final
        cfg.hopfield.novelty_reward = 0.0
        cfg.obs_dropout = _base_obs_dropout
        cfg.hopfield.heading_dropout = _base_heading_dropout

        n_episodes_now = sum(int(r.rewards.shape[0]) for r in rollouts)
        n_env_steps_now = sum(
            int(r.alive_mask.sum().item()) if r.alive_mask is not None
            else int(r.rewards.numel())
            for r in rollouts)
        cum_episodes += n_episodes_now
        cum_before = cum_env_steps
        cum_env_steps += n_env_steps_now

        t_roll_acc += time.time() - t_roll0

        agent.train()
        t_ppo0 = time.time()
        if prior is not None and prior.needs_fisher:
            # Once, on the first update's rollouts, before the first step:
            # the Fisher is of the explorer, on the task, on its search
            # steps. See training/prior.py.
            _fs = prior.estimate_fisher(agent, rollouts)
            print("  explorer prior: Fisher estimated on "
                  f"{int(_fs['fisher_rows'])} rows / {int(_fs['fisher_steps'])} "
                  f"search steps (max {_fs['fisher_max']:.3e}, "
                  f"mean {_fs['fisher_mean']:.3e})", flush=True)
        if meta_trainer is not None:
            ppo_rollouts = []
        elif is_lifetime:
            ppo_rollouts = lifetime.pad_common(lifetime_packed)
        elif carry_state:
            # seq_of is in collection order, so each sequence's visits are
            # consecutive and already in visit order.
            ppo_rollouts, _seqs = [], {}
            for r, sid in zip(rollouts, seq_of):
                _seqs.setdefault(sid, []).append(r)
            ppo_rollouts = [merge_visits(v) for v in _seqs.values()]
        else:
            ppo_rollouts = rollouts
        if meta_trainer is not None:
            losses = meta_trainer.outer_step(optimizer)
        elif is_sup:
            losses = sup_update(agent, ppo_rollouts, cfg.ppo, optimizer,
                                epochs=cfg.sup_epochs,
                                n_minibatches=cfg.ppo.n_minibatches,
                                accum_chunks=int(getattr(cfg, "sup_accum_chunks", 1) or 1),
                                # B9: PPO's lambda under --sup_value_targets ppo.
                                value_lambda=(cfg.ppo.gae_lambda if getattr(
                                    cfg, "sup_value_targets", "mc") == "ppo" else 1.0))
            losses["beta"] = t_beta
        else:
            # B16: the lifetime PPO arm re-forwards its packed lifetimes once,
            # before any step, against what the collector recorded
            # (training/lifetime_ppo.py). No RNG is drawn.
            _replay = (lifetime_ppo.replay_check(agent, ppo_rollouts)
                       if is_lifetime else None)
            losses = ppo_update(agent, ppo_rollouts, cfg.ppo, optimizer,
                                aux_scale=1.0, prior=prior)
        if synth is not None:
            losses["rehearse"] = rehearse(
                agent, synth, optimizer, steps=cfg.synth_rehearsal_steps,
                batch=cfg.synth_rehearsal_batch,
                iters_choices=cfg.synth_rehearsal_iters,
                tbptt=cfg.synth_rehearsal_tbptt,
                balance=cfg.synth_rehearsal_balance,
                cap=cfg.synth_rehearsal_cap,
                prefind=cfg.synth_rehearsal_prefind,
                pursue_known=cfg.synth_rehearsal_pursue_known,
                max_grad_norm=cfg.ppo.max_grad_norm)
        if prior is not None:
            losses["prior_drift"] = prior.drift(agent)
        t_ppo_acc += time.time() - t_ppo0

        _akl = getattr(cfg.ppo, "adaptive_kl", None)
        if _akl is not None:
            _kf = float(losses.get("kl_final", 0.0))
            _fac = float(getattr(cfg.ppo, "adaptive_kl_factor", 1.5))
            if _kf > 2.0 * _akl:
                adaptive_lr_mult /= _fac
            elif _kf < 0.5 * _akl:
                adaptive_lr_mult *= _fac
            _lo = float(getattr(cfg.ppo, "adaptive_lr_min", 1e-6))
            _hi = float(getattr(cfg.ppo, "adaptive_lr_max", 1e-3))
            adaptive_lr_mult = min(max(adaptive_lr_mult,
                                       _lo / max(knobs.lr, 1e-12)),
                                   _hi / max(knobs.lr, 1e-12))
        losses["lr"] = current_lr

        mean_r = sum(r.rewards.sum().item() for r in rollouts) / max(
            sum(r.rewards.numel() for r in rollouts), 1)
        # Split by the flag recorded per rollout, not by a slice. The slice was
        # only ever correct for `index` assignment AND num_worlds == 1 -- the
        # rollout list is world-major, so `rollouts[:n_pre * n_worlds]` mixed
        # regimes as soon as there was more than one world.
        pre_rs = [r for r, pre in zip(rollouts, pre_flags) if pre]
        emp_rs = [r for r, pre in zip(rollouts, pre_flags) if not pre]
        def _mr(rs):
            if not rs:
                return 0.0
            tot = sum(r.rewards.sum().item() for r in rs)
            n = sum(r.rewards.numel() for r in rs)
            return tot / max(n, 1)
        task_now = (task_stats.merge(
            [r.task for r in rollouts if r.task is not None],
            n_cells=float(cfg.env.size * cfg.env.size))
            if is_task else {})
        lt_now = lifetime.summarise(lifetime_out) if is_lifetime else {}
        if gate is not None and is_lifetime:
            # B13: logged every update, so the curriculum can be read off
            # the log. A move takes effect from the next update.
            _n_was = gate.n
            _moved = gate.observe(lifetime_out, n_max=knobs.envs, update=update,
                                  cum_env_steps=cum_env_steps)
            _mem = (f" | gpu_peak alloc={torch.cuda.max_memory_allocated() / 2**30:.1f}GB"
                    f" reserved={torch.cuda.max_memory_reserved() / 2**30:.1f}GB"
                    if device.type == "cuda" else "")
            print(f"  u{update} lifetime gate: arenas={n_life} | "
                  + gate.describe()
                  + (f" | MOVED {_n_was} -> {gate.n}" if _moved else "")
                  + f" | steps={n_env_steps_now}" + _mem,
                  flush=True)
        if is_lifetime and not is_sup:
            # B16 (runbook 7.4, D7): KL, clip fraction, entropy, value loss,
            # success, the share of steps pinned against a wall and the
            # pool's padding, every update, on one line and in
            # <save_dir>/lifetime_ppo.jsonl.
            _rec = lifetime_ppo.record(
                update=update, cum_env_steps=cum_env_steps,
                env_steps=n_env_steps_now, arenas=n_life, losses=losses,
                lifetime_summary=lt_now, walls=lifetime_ppo.wall_stats(rollouts),
                replay=_replay, gate=gate,
                pool=lifetime_ppo.pool_stats(ppo_rollouts))
            print(lifetime_ppo.format_line(_rec), flush=True)
            lifetime_ppo.append(cfg.save_dir, _rec)
        _meta_beat = {}
        if meta_trainer is not None:
            # B17: the surviving rows and the means over them, every update,
            # on one line and in <save_dir>/meta.jsonl; the heartbeat below
            # carries the row counts.
            _meta_beat = meta_trainer.end_update(
                cfg.save_dir, update=update, cum_env_steps=cum_env_steps,
                env_steps=n_env_steps_now, arenas=n_life, losses=losses)

        if use_wandb:
            import wandb
            log = {f"train/{k}": v for k, v in losses.items()}
            log["train/mean_reward"] = mean_r
            log["train/mean_reward_pre"] = _mr(pre_rs)
            log["train/mean_reward_emp"] = _mr(emp_rs)
            log["train/current_novelty"] = knobs.novelty
            log["train/episodes"] = n_episodes_now
            log["train/env_steps"] = n_env_steps_now
            log["train/cum_episodes"] = cum_episodes
            log["train/cum_env_steps"] = cum_env_steps
            log["train/current_epsilon"] = knobs.eps
            log["train/current_emp_frac"] = knobs.empty_frac
            log["train/current_lr"] = knobs.lr
            log["train/stage_kind"] = stage.kind
            log["train/stage_local_update"] = local_update

            # Per-regime rollout diagnostics, EVERY update. docs/DUAL_TRAINING
            # §7: evals run every 25-50 updates and do not split by regime, so
            # the corner trap has only ever been diagnosed after the fact. The
            # prediction on record is that chase_q rises BEFORE edge_frac, and
            # nothing until now logged either per update.
            #
            # `cos_aq` is one statistic wearing two names: in a goal-present
            # rollout it is `follow_q`, in a goal-absent one it is `chase_q`.
            # `pre` here means the goal was pre-stored, i.e. the exploit rows.
            if is_task:
                # Same names, split by phase instead of regime: `expt` is
                # the steps after a trajectory's goal was stored, `expl`
                # the steps before.
                pre_d = [r.diag_post for r in rollouts if r.diag_post is not None]
                emp_d = [r.diag for r in rollouts if r.diag is not None]
            else:
                pre_d = [r.diag for r in pre_rs if r.diag is not None]
                emp_d = [r.diag for r in emp_rs if r.diag is not None]
            for k, v in lt_now.items():
                if v == v:
                    log[f"train/lifetime/{k}"] = v
            if gate is not None and is_lifetime:
                log["train/lifetime_gate/arenas"] = n_life
                log["train/lifetime_gate/n_next"] = gate.n
                for _k, _gr in (("known_reached", gate.rate()),
                                ("known_reached_follow_up", gate.rate_follow()),
                                ("known_reached_return", gate.rate_return())):
                    if _gr == _gr:
                        log[f"train/lifetime_gate/{_k}"] = _gr
            for k, v in task_now.items():
                if v == v:  # skip NaN
                    log[f"train/task/{k}"] = v
            for name, ds in (("expt", pre_d), ("expl", emp_d)):
                for k, v in rollout_diag.merge(ds).items():
                    log[f"train/{name}/{k}"] = v
            if pre_d and emp_d:
                # THE number for regime discrimination: how much more does the
                # policy follow the recall when there is something to follow?
                # It collapsing toward zero is mode B arriving.
                #
                # Guarded on BOTH regimes having a usable recall, because at
                # n_distractors = 0 the goal-absent memory is EMPTY, so q = 0
                # exactly and `chase_q` is undefined rather than zero (§7.5
                # calls that condition degenerate and says not to pool it).
                # Ungated, the gap would silently report exploit's own cos_aq.
                a, b = rollout_diag.merge(pre_d), rollout_diag.merge(emp_d)
                if min(a["cos_aq_frac"], b["cos_aq_frac"]) >= MIN_COS_FRAC:
                    log["train/regime_gap"] = a["cos_aq"] - b["cos_aq"]
            if refresher is not None:
                for trait in refresher.counts:
                    log[f"train/refresh_{trait}"] = int(trait in refreshed)
            log["phase_name"] = "navigate"
            wandb.log(log)

        # A lifetime run's heartbeat carries the arenas per lifetime this
        # update ran (the curriculum's count), for the watchdog (B8).
        _pm_beat(cfg, update, cum_env_steps,
                 **({"n_arenas": int(n_life)} if is_lifetime else {}), **_meta_beat)
        if meta_trainer is not None:
            # B17: DEAD_UPDATES updates in a row without an outer step fail
            # the run, with the reason in the store's manifest.
            meta_trainer.raise_if_dead()
        n_updates_timed += 1
        if update == 1 or update % max(int(getattr(cfg, "print_every", 10)), 1) == 0:
            # Under a state-dependent head there is no single sigma to print;
            # the per-update `sigma` in the PPO stats is the realized one, so
            # fall back to it rather than inventing a number here.
            log_std_mean = (
                float(agent.movement_log_std.exp().mean().item())
                if getattr(agent, "movement_log_std", None) is not None
                else float(losses.get("sigma", float("nan"))))
            _nt = max(n_updates_timed, 1)
            s_per_update = (time.time() - t_update_mark) / _nt
            print(f"  u{update}({stage.kind}): "
                  f"mean_r={mean_r:.4f} (pre={_mr(pre_rs):.4f}, "
                  f"emp={_mr(emp_rs):.4f}) nov={knobs.novelty:.3f} "
                  f"emp_frac={knobs.empty_frac:.3f} std={log_std_mean:.3f} "
                  f"s/u={s_per_update:.1f} "
                  f"(roll={t_roll_acc / _nt:.1f} ppo={t_ppo_acc / _nt:.1f}) "
                  f"eps_cum={cum_episodes} steps_cum={cum_env_steps} | "
                  + " ".join((f"{k}={v:.2e}" if k == "lr" else f"{k}={v:.3f}")
                             for k, v in losses.items())
                  + (f" | task: {task_stats.format_line(task_now)}"
                     if task_now else "")
                  + (" | lifetime: " + " ".join(f"{k}={v:.3f}" for k, v in lt_now.items())
                     if lt_now else "")
                  + (f" | refresh={','.join(refreshed)}" if refreshed else ""),
                  flush=True)
            t_update_mark, n_updates_timed = time.time(), 0
            t_roll_acc = t_ppo_acc = 0.0

        if eval_world is not None and update % max(eval_every, 1) == 0:
            print(f"  [navigate_u{update}{_unadapted}] samples={{'episodes': "
                  f"{cum_episodes}, 'env_steps': {cum_env_steps}}}", flush=True)
            do_eval(cfg, agent, eval_world, device,
                    f"navigate_u{update}{_unadapted}", use_wandb,
                    max_steps=eval_max_steps)
            # Eval time is reported by do_eval and must not be charged to the
            # updates that follow it.
            t_update_mark, n_updates_timed = time.time(), 0
            t_roll_acc = t_ppo_acc = 0.0

        # Checkpointing on its own cadence. It used to sit inside the eval
        # branch above, which coupled two things with opposite costs: an eval
        # is expensive and wants to be rare, a checkpoint is cheap and wants to
        # be frequent. So `--eval_every 20` on a 300-update run left 15
        # checkpoints, and `analysis.trajectories` -- whose rows are one
        # checkpoint each -- had nothing to draw. `--ckpt_every` defaults to
        # `--eval_every`, so an existing command line is unchanged.
        # B13: the step targets this update reached, and whether it reached
        # the last one with the stop on. Without --ckpt_step_targets both are
        # empty or False, and the block below runs as it always has.
        crossed = step_targets_io.crossed(step_targets, cum_before,
                                          cum_env_steps, step_targets_saved)
        stop_now = stop_at_cap and cum_env_steps >= max(step_targets)
        # B16: a tuning run's env-step budget (--stop_at_env_steps).
        stop_budget = (stop_env_steps is not None and not stop_now
                       and cum_env_steps >= stop_env_steps)
        # B13: --stop_at_gate_n ends training once the gate has held that
        # many arenas for one full window. --ckpt_every 0 turns periodic
        # checkpoints off (a positive cadence fires exactly as before), and
        # --resume_every sets the resume point's own cadence (unset: with each
        # periodic checkpoint, as before). A stop or a link exit always
        # writes the resume point, and so does an update that wrote a step
        # target: a continuation then never re-crosses a recorded target, and
        # the store retires one at a resume only after a crash between the
        # target's file and this resume point (paper memory round 12). The
        # resume point reads the training state and changes none of it.
        stop_gate = (gate is not None and stop_gate_n is not None
                     and gate.held(stop_gate_n))
        # Paper memory round 15: a person's finish (`pm finish`, read from the
        # store run's directory; never set without --pm_run_dir) ends the run
        # here as --stop_at_gate_n does. Round 18 N5: a run at the end of its
        # schedule ends on its own (done_reason schedule_end), as it ends at
        # a step target, its gate or its budget, so the request is not read.
        stop_finish = (not (stop_now or stop_gate or stop_budget)
                       and update < n_updates_total
                       and _pm_finish_requested(cfg) is not None)
        final_stop = stop_now or stop_gate or stop_budget or stop_finish
        periodic = link.due(update, ckpt_every) or (final_stop and ckpt_every > 0)
        link_exit = (link_end is not None and not final_stop
                     and update < n_updates_total
                     and link_end - time.time() < link_margin_s)
        resume_now = ((link.due(update, resume_every) if resume_every else periodic)
                      or final_stop or link_exit or bool(crossed))
        if periodic or crossed or resume_now:
            # Rewrite `world.json` first, so the summary this checkpoint carries
            # names the file as it now stands. The `used` union grows with every
            # refresh tick, and it is what a later `make_val_set` excludes
            # against -- a record written only at startup would let a held-out
            # val env be placed exactly where training later moved.
            if record_world is not None:
                ckpt_world = record_world()
            os.makedirs(cfg.save_dir, exist_ok=True)
            ckpt_payload = {
                "agent_state_dict": agent.state_dict(),
                "config": ckpt_config,
                "world_spec": ckpt_world,
                "update": update,
                "cum_episodes": cum_episodes,
                "cum_env_steps": cum_env_steps,
            }
            if gate is not None:
                ckpt_payload["lifetime_gate"] = gate.state_dict()
            if meta_trainer is not None:
                ckpt_payload["meta"] = meta_trainer.state_dict()        # B17
            _stream_rec = inweights.stream_record(refresher, update)    # B9
            if _stream_rec is not None:
                ckpt_payload["arena_stream"] = _stream_rec
            for _t in crossed:
                _name = step_targets_io.filename(_t)
                link.atomic_torch_save({**ckpt_payload, "step_target": _t},
                                       os.path.join(cfg.save_dir, _name))
                run_manifest.record_checkpoint(cfg.save_dir, _name, update)
                _pm_record_checkpoint(cfg, os.path.join(cfg.save_dir, _name), update)
                step_targets_saved.append(_t)
                print(f"  step target {step_targets_io.label(_t)} reached at "
                      f"u{update} (cum_env_steps={cum_env_steps}): {_name}",
                      flush=True)
        if periodic:
            link.atomic_torch_save(
                ckpt_payload, os.path.join(cfg.save_dir, f"navigate_u{update}.pt"))
            run_manifest.record_checkpoint(
                cfg.save_dir, f"navigate_u{update}.pt", update)
            _pm_record_checkpoint(cfg, os.path.join(cfg.save_dir, f"navigate_u{update}.pt"),
                                  update, if_named=True)
        if resume_now:
            # The rolling resume point, beside the fork point rather than inside
            # it -- see training/resume.py for why the two are separate files.
            # `parent` rides along so a continuation of a continuation still
            # draws its world against the original ancestor's exclusion union.
            resume_io.save(cfg.save_dir, kind="navigate", agent=agent,
                           optimizer=optimizer, update=update,
                           config=ckpt_config, world_spec=ckpt_world,
                           extra={"parent": parent_ckpt,
                                  "wandb_id": wandb_id,
                                  "cum_episodes": cum_episodes,
                                  "cum_env_steps": cum_env_steps,
                                  "adaptive_lr_mult": adaptive_lr_mult,
                                  # Its own stream, advanced once per distractor
                                  # draw, so it is not covered by the global
                                  # numpy state and has to be carried too.
                                  "dist_rng": (dist_rng.get_state()
                                               if dist_rng is not None else None),
                                  "env_rng": resume_io.env_rng_states(
                                      worlds, eval_world),
                                  # B13; absent without its flags.
                                  **({"lifetime_gate": gate.state_dict()}
                                     if gate is not None else {}),
                                  **({"step_targets_saved": list(step_targets_saved)}
                                     if step_targets else {}),
                                  # B17; absent without --meta_inner_config.
                                  **({"meta": meta_trainer.state_dict()}
                                     if meta_trainer is not None else {})})
        last_update = update
        if stop_now:
            print(f"  stopping at u{update}: cum_env_steps={cum_env_steps} "
                  f"reached the last step target "
                  f"{step_targets_io.label(max(step_targets))}", flush=True)
            done_reason = "last_step_target"
            break
        if stop_gate:
            print(f"  stopping at u{update}: the curriculum gate reached "
                  f"{stop_gate_n} arenas and held it for a full window "
                  f"({gate.describe()})", flush=True)
            done_reason = f"gate_held_{stop_gate_n}"
            break
        if stop_budget:
            print(f"  stopping at u{update}: cum_env_steps={cum_env_steps} "
                  f"reached the env-step budget "
                  f"{step_targets_io.label(stop_env_steps)}", flush=True)
            done_reason = "env_step_budget"
            break
        if stop_finish:
            _fin = _pm_finish_requested(cfg)
            print(f"  stopping at u{update}: a person asked to finish the run "
                  f"({_fin['who']} at {_fin['time']}: {_fin['reason']}); "
                  f"cum_env_steps={cum_env_steps}", flush=True)
            done_reason = "finish_requested"
            break
        if link_exit:
            # The resume point above is on disk (written through a rename);
            # nothing else of this run is open. No final eval and no
            # navigate_final.pt: the run is not finished.
            print(f"{link.LINK_DONE} u={update} cum_env_steps={cum_env_steps} "
                  f"minutes_left={(link_end - time.time()) / 60:.1f} "
                  f"resume={os.path.join(cfg.save_dir, resume_io.RESUME_SUBDIR, resume_io.RESUME_NAME)}",
                  flush=True)
            return {"status": "link", "update": update,
                    "cum_env_steps": cum_env_steps}

    do_eval(cfg, agent, eval_world, device, f"after_navigate{_unadapted}", use_wandb,
            max_steps=eval_max_steps)

    for k, v in saved.items():
        if k in ("auto_nav_warmup", "auto_store_warmup", "novelty_reward"):
            setattr(cfg.hopfield, k, v)
        else:
            setattr(cfg.ppo, k, v)
    return {"status": "done", "reason": done_reason, "update": last_update,
            "cum_env_steps": cum_env_steps,
            "meta": None if meta_trainer is None else meta_trainer.state_dict()}


def train_navigate(
    cfg: TrainConfig,
    stages: list[Stage],
    load_checkpoint: str | None = None,
    resume_ck: dict | None = None,
) -> None:
    """Run the schedule. `load_checkpoint` forks a parent; `resume_ck` continues.

    Exactly one of the two, or neither. See `training/resume.py` for why they
    are different operations rather than two spellings of one.
    """
    # B16: a PPO lifetime run on a GPU too small for its width and minibatch
    # count stops here, before it claims a store run or loads anything.
    _guard = lifetime_ppo.check_gpu_memory(
        cfg, stages, torch.device(cfg.device if torch.cuda.is_available() else "cpu"))
    if _guard:
        print(_guard, flush=True)
    # --pm_run_dir: claim the run before anything can fail, so a second job
    # started while another trains the run stops with RunBusy (main leaves
    # the manifest alone) instead of failing the live run.
    pm = _pm_run(cfg)
    if pm is not None:
        pm.claim()
    validate_train_config(cfg)
    if pm is not None:
        # A continuation's counters go in the first heartbeat, so a link that
        # runs no update (it resumes at the last one) still finishes the run.
        pm.start(cfg, resume_from=(resume_ck or {}).get("_path"),
                 update=(resume_ck or {}).get("update"),
                 env_steps=(resume_ck or {}).get("cum_env_steps"))
    warn_if_offcell_stores(cfg.env, where="train_navigate")
    # Before the encoder loads and the 12 GB scaffold builds: a refresh cadence
    # without --env_generator has nowhere to draw from, and finding that out
    # twenty minutes in is not the same as finding it out now.
    cadence = Cadence.from_config(cfg)
    stream = stream_from_config(cfg)            # --arena_stream; None when off
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    rng = np.random.RandomState(cfg.seed)

    encoder, enc_cfg, encoder_gain = load_encoder(
        cfg.encoder_checkpoint, str(device), cfg.encoder_gain)
    embed_dim = enc_cfg.out_dim
    if getattr(cfg.agent, "encoded_state_unit_var", False):
        # B13: the agent's xi-scale buffer is sized from the config, so a
        # checkpoint's config alone rebuilds it.
        cfg.agent.encoded_state_dim = int(embed_dim)
    validate_config(enc_cfg, cfg.vectorhash.lambdas, encoder_gain, cfg.fwhm_ratio)
    cfg.encoder_gain = encoder_gain
    if cfg.hopfield.beta is None:
        cfg.hopfield.beta = float(encoder_gain)
    print(f"encoder gain {encoder_gain:g} (code sharpness)   "
          f"hopfield beta {cfg.hopfield.beta:g} (recall sharpness)")

    # One scaffold field for the whole run. It is a pure function of
    # (lambdas, Npos, fwhm_ratio, encoder), so the per-world copies this used
    # to build were bit-identical -- and 12 GB each at Npos=1716.
    field = build_field(cfg, encoder)
    # The world, its record, and the refresher, in one place -- shared with
    # `train` and `train_store` so the three cannot drift about what a run
    # writes down. The preflight runs inside, and a cadence that would run the
    # domains dry raises here, before the manifest exists or a single update.
    encoder_ident = run_manifest.encoder_identity(
        cfg.encoder_checkpoint, enc_cfg, encoder_gain)
    # A continuation is the same run, so it inherits the *original* run's
    # parent -- not None, or `generate_split` would draw without the ancestor's
    # exclusion union and hand the second segment a different world than the
    # first trained on.
    start_update = int(resume_ck["update"]) if resume_ck is not None else 0
    parent_ckpt = (resume_ck.get("parent") if resume_ck is not None
                   else load_checkpoint)

    rw = setup_run_world(cfg, encoder, embed_dim, rng, field,
                         cadence=cadence, n_updates=total_updates(stages),
                         encoder_ident=encoder_ident, where="train_navigate",
                         parent_ckpt=parent_ckpt, stream=stream)
    worlds, eval_world, split = rw.worlds, rw.eval_world, rw.split

    # The worlds above are the run's envs as of update 1. Walk the refresher's
    # ticks forward to where the interruption happened, or the second segment
    # trains on envs the first one had already moved on from.
    if resume_ck is not None and rw.refresher is not None:
        ticks = rw.refresher.fast_forward(start_update)
        print(f"Refresher fast-forwarded through u{start_update}: {ticks} tick(s) "
              f"replayed, used union now "
              f"{rw.refresher.report()['n_used']}", flush=True)

    input_dim = compute_input_dim(cfg.agent, embed_dim, cfg.env.observation_size)
    print(f"Agent input_dim={input_dim} init_log_std={cfg.agent.init_log_std}",
          flush=True)
    from .policy.memory_agent import build_agent
    agent = build_agent(cfg, input_dim, action_bounds=action_bounds_from(cfg.env),
                        specs=channels.channel_specs(cfg.agent, embed_dim,
                                                     cfg.env.observation_size)).to(device)
    if getattr(cfg.agent, "encoded_state_unit_var", False):
        # B13: xi's fixed per-element scale, from the scaffold over the
        # training region (policy/xi_scale.py). A fork or a continuation
        # replaces it just below with the one its checkpoint carries.
        from .policy import xi_scale
        _xi, _xi_info = xi_scale.unit_var_scale(field.encoded_Phi, cfg.place_region)
        with torch.no_grad():
            agent.encoded_state_scale.copy_(_xi.to(device))
        print(xi_scale.describe(_xi_info), flush=True)
    if (getattr(cfg.agent, "grid_code_unit_var", False) and resume_ck is None
            and load_checkpoint is None):
        # B23: the grid code's fixed per-element scale over the training
        # region, by xi's rule (policy/grid_scale.py), for a fresh start or a
        # transplant. A fork or a continuation loads the one its checkpoint
        # carries below (a strict load, so a checkpoint without it fails), and
        # skips this pass over every cell of the region.
        from .policy import grid_scale
        _gs, _gs_info = grid_scale.unit_var_scale(cfg)
        with torch.no_grad():
            agent.grid_code_scale.copy_(_gs.to(device))
        print(grid_scale.describe(_gs_info), flush=True)

    # B12: a fresh run started from another run's controller. A continuation
    # restores its own weights below instead.
    transplant_report = None
    if (getattr(cfg, "warm_start_controller", None) and resume_ck is None
            and load_checkpoint is None):
        transplant_report = inweights.warm_start(agent, cfg, embed_dim, device)
    if any(st.sup for st in stages):
        print(inweights.describe(cfg), flush=True)

    if load_checkpoint is not None:
        # B15: a fork of a decode pretraining loads the bytes it hashes.
        ck = _load_fork_parent(load_checkpoint, cfg, device)
        sd = ck["agent_state_dict"]
        if (getattr(agent, "has_trainable_memory", False)
                and not any(k.startswith("memory.") for k in sd)):
            # A plain controller forked into one with idea 4's memory inside
            # (GRID_MLP_NAV_PLAN §7b.15 arm 5): the controller's weights come
            # from the parent; the memory (--trainable_memory_init), the frozen
            # grid MLP and the grid tables keep what the constructor built.
            own = ("memory.", "grid_table_", "grid_mlp.")
            missing, unexpected = agent.load_state_dict(sd, strict=False)
            bad = [k for k in missing if not k.startswith(own)]
            if bad or unexpected:
                raise ValueError(f"{load_checkpoint}: forking into a memory agent "
                                 f"left {bad} unloaded and {list(unexpected)} unused")
            print(f"Loaded the controller from {load_checkpoint}; the memory "
                  f"from {cfg.agent.trainable_memory_init or 'random weights'}",
                  flush=True)
        else:
            agent.load_state_dict(sd)
            print(f"Loaded agent state from {load_checkpoint}", flush=True)
        if getattr(cfg, "reset_kappa_head", False):
            head = getattr(agent, "polar_head", None)
            if head is None:
                raise ValueError("--reset_kappa_head needs the polar head")
            head.reset_spread(float(cfg.agent.init_log_kappa))
            print(f"Reset the log-kappa head to init_log_kappa="
                  f"{cfg.agent.init_log_kappa} (kappa "
                  f"{math.exp(cfg.agent.init_log_kappa):.2f})", flush=True)
    elif getattr(cfg, "reset_kappa_head", False):
        raise ValueError("--reset_kappa_head only makes sense with "
                         "--load_checkpoint")
    elif resume_ck is not None:
        agent.load_state_dict(resume_ck["agent_state_dict"])
        print(f"Continuing {resume_ck['_path']} from u{start_update}", flush=True)

    if getattr(cfg.agent, "freeze_view_input", False):
        # A gradient mask on the first layer's view columns: Adam then never
        # moves them (its moments stay zero), so zeros stay zero.
        _o = 0
        for _s in channels.channel_specs(cfg.agent, embed_dim, cfg.env.observation_size):
            if _s.name == "sensory":
                _mask = torch.ones_like(agent.rnn.weight_ih_l0)
                _mask[:, _o:_o + _s.width] = 0.0
                agent.rnn.weight_ih_l0.register_hook(lambda g, m=_mask: g * m)
                print(f"View input weights held (columns {_o}:{_o + _s.width})", flush=True)
            _o += _s.width

    if cfg.use_wandb:
        import wandb
        # Same run, same wandb run: a continuation that opened a second one
        # would split a single training curve across two charts and restate its
        # x-axis from 0.
        wandb_id = resume_ck.get("wandb_id") if resume_ck is not None else None
        wandb.init(project=cfg.wandb_project, config=asdict(cfg),
                   **({"id": wandb_id, "resume": "allow"} if wandb_id else {}))

    if cfg.save_dir is None:
        sub = run_name(*((wandb.run.name, wandb.run.id) if cfg.use_wandb else ()))
        cfg.save_dir = str(run_dir("navigate", sub))
    else:
        sub = os.path.basename(str(cfg.save_dir).rstrip("/"))

    if resume_ck is not None:
        # Not `begin`: that would drop the checkpoint list this run is still
        # adding to and restate `created` as the moment it was interrupted.
        run_manifest.resume(
            cfg.save_dir, update=start_update, config=asdict(cfg),
            wandb_run=wandb.run if cfg.use_wandb else None)
    else:
        run_manifest.begin(
            cfg.save_dir, kind="navigate", name=sub, config=asdict(cfg),
            encoder=encoder_ident,
            parent=load_checkpoint,
            wandb_run=wandb.run if cfg.use_wandb else None,
        )
        if transplant_report is not None:
            inweights.write_report(cfg.save_dir, transplant_report)

    # Written on both paths: a run has to be able to say which envs it used,
    # and the historical path could not (see docs/EVAL_SPLITS_DESIGN.md 1.4).
    refresher = rw.refresher
    if isinstance(refresher, StreamRefresher):
        # Each update's arena digests, checked against the stream, go beside
        # the run's checkpoints (paper memory runbook §3.1). Emptied on a fresh
        # start, appended to on a continuation.
        refresher.open_hash_log(os.path.join(cfg.save_dir, ARENA_HASHES_NAME),
                                fresh=resume_ck is None)
    record_world = rw.record
    ckpt_world = record_world()
    if pm is not None:
        # The startup fills (encoder gain, beta, xi width, save_dir) are in cfg
        # now, as in the checkpoints' config: the first link records them and a
        # later link must match.
        pm.record_derived(cfg)

    # B12: --warm_start_only writes the transplanted controller as the run's
    # navigate_final.pt, a zero-update checkpoint, and ends before any update.
    if transplant_report is not None and cfg.warm_start_only:
        inweights.finish_warm_start_only(cfg, agent, ckpt_world, refresher,
                                         transplant_report)
        if pm is not None:
            # --pm_run_dir: the run is complete, at 0 environment steps (the
            # contract's iw-transplant trains nothing).
            pm.record_checkpoint(os.path.join(cfg.save_dir, "navigate_final.pt"), 0)
            pm.finish(env_steps=0)
        if cfg.use_wandb:
            import wandb
            wandb.finish()
        return

    # B15: --decode_pretrain_steps trains the decode on synthetic sequences and
    # ends with a zero-update navigate_final.pt; no update of the schedule runs.
    if decode_pretrain.active(cfg):
        # --pm_run_dir: the store's heartbeat beats through the Adam steps at
        # update 0 and 0 environment steps (the pretraining takes none), with
        # the step as decode_step, the watchdog's progress count (B8).
        done = decode_pretrain.run(
            cfg, agent, field, rw.split, device, record_world=record_world,
            refresher=refresher, resume_ck=resume_ck,
            beat=(None if pm is None
                  else lambda _step: pm.beat(0, 0, decode_step=int(_step))),
            world_extra=rw.extra)
        if pm is not None:
            if done["status"] == "link":
                # A link that ended before its Slurm time limit: main's
                # _pm_link_done leaves the run running for the next link.
                pm.mark_link_exit()
            else:
                # Complete at 0 environment steps, as B12's zero-update
                # transplant is; navigate_final.pt is the file a fork reads.
                pm.record_checkpoint(done["path"], 0)
                pm.finish(env_steps=0)
        if cfg.use_wandb:
            import wandb
            wandb.finish()
        return

    outcome = run_navigate(
        cfg, stages, worlds, agent, embed_dim, device,
        cfg.use_wandb, eval_world, cfg.eval_every,
        # B13: an explicit --ckpt_every 0 turns periodic checkpoints off. Unset
        # still follows --eval_every, floored at 1 as the cadence always was.
        (cfg.ckpt_every if cfg.ckpt_every is not None
         else max(int(cfg.eval_every), 1)),
        dist_rng=rng, ckpt_world=ckpt_world, refresher=refresher,
        # A run whose envs never move needs no rewrite: the startup record
        # already describes them for the whole run.
        record_world=(record_world if refresher is not None else None),
        start_update=start_update, resume_state=resume_ck,
        parent_ckpt=parent_ckpt,
    )
    if outcome.get("status") == "link":
        # B13: this Slurm link ended before the job's time ran out; the next
        # link continues from the resume point. The run is not finished.
        if pm is not None:
            pm.mark_link_exit()
        if cfg.use_wandb:
            import wandb
            wandb.finish()
        return

    # `run_navigate` rewrote the record on its own cadence, into its own local;
    # take a final one so navigate_final.pt names the file as it ends up, with
    # the complete union of everything training touched.
    if refresher is not None:
        ckpt_world = record_world()

    os.makedirs(cfg.save_dir, exist_ok=True)
    link.atomic_torch_save({
        "agent_state_dict": agent.state_dict(),
        "config": asdict(cfg),
        "world_spec": ckpt_world,
        # B17; absent without --meta_inner_config.
        **({"meta": outcome["meta"]} if outcome.get("meta") is not None else {}),
    }, os.path.join(cfg.save_dir, "navigate_final.pt"))
    run_manifest.record_checkpoint(cfg.save_dir, "navigate_final.pt")
    run_manifest.finish(cfg.save_dir)
    if pm is not None:
        pm.record_checkpoint(os.path.join(cfg.save_dir, "navigate_final.pt"),
                             outcome.get("update"))
        # The outcome's count: a link that ran no update never beat. The end
        # reason goes into the manifest, and only "finish_requested" records
        # a person's finish (paper memory round 16 item 3).
        pm.finish(env_steps=outcome.get("cum_env_steps"), end_reason=outcome.get("reason"))
    print(f"\nDone. Saved to {cfg.save_dir}/navigate_final.pt", flush=True)
    print(f"{link.TRAINING_DONE} reason={outcome.get('reason')} "
          f"u={outcome.get('update')} cum_env_steps={outcome.get('cum_env_steps')}",
          flush=True)

    if cfg.use_wandb:
        import wandb
        wandb.finish()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

# Which TrainConfig field each flag writes, as a dotted path. One table rather
# than a hand-written constructor because the same mapping now serves two
# callers: a fresh run applies every entry, a run resuming from
# --load_checkpoint applies only the entries the caller actually typed.
# `movement_mode` has two homes and gets a tuple.
CFG_FIELDS: dict[str, tuple[str, ...]] = {
    # env
    "size": ("env.size",),
    "observation_size": ("env.observation_size",),
    "movement_mode": ("env.movement_mode", "agent.movement_mode"),
    "goal_reward": ("env.goal_reward",),
    "goal_radius": ("env.goal_radius",),
    "allow_offcell_store": ("env.allow_offcell_store",),
    "egocentric_heading": ("env.egocentric_heading",),
    "reset_state_on_teleport": ("env.reset_state_on_teleport",),
    "explore_ends_on_goal": ("explore_ends_on_goal",),
    "wall_resolution": ("env.wall_resolution",),
    "distal_amp": ("env.distal_amp",),
    "time_penalty": ("env.time_penalty",),
    "continuous_normalize": ("env.continuous_normalize",),
    "max_action_norm": ("env.max_action_norm",),
    "min_action_norm": ("env.min_action_norm",),
    # scaffold
    "lambdas": ("vectorhash.lambdas",),
    "Np": ("vectorhash.Np",),
    "static_vectorhash": ("vectorhash.static_vectorhash",),
    # agent
    "hopfield_mode": ("agent.hopfield_mode",),
    "input_encoded_state": ("agent.input_encoded_state",),
    "input_hopfield_signal": ("agent.input_hopfield_signal",),
    "input_prev_action": ("agent.input_prev_action",),
    "input_prev_displacement": ("agent.input_prev_displacement",),
    "action_squash": ("agent.action_squash",),
    "state_dependent_std": ("agent.state_dependent_std",),
    "log_std_min": ("agent.log_std_min",),
    "log_std_max": ("agent.log_std_max",),
    "action_polar": ("agent.action_polar",),
    "init_log_kappa": ("agent.init_log_kappa",),
    "log_kappa_min": ("agent.log_kappa_min",),
    "log_kappa_max": ("agent.log_kappa_max",),
    "input_abs_position": ("agent.input_abs_position",),
    "input_chart_frac": ("agent.input_chart_frac",),
    "input_q_magnitude": ("agent.input_q_magnitude",),
    "input_visited": ("agent.input_visited",),
    "aux_visited_weight": ("agent.aux_visited_weight",),
    "aux_visited_radius": ("agent.aux_visited_radius",),
    "log_kappa_max_end": ("agent.log_kappa_max_end",),
    "log_kappa_anneal_updates": ("agent.log_kappa_anneal_updates",),
    "init_speed_mu": ("agent.init_speed_mu",),
    "init_speed_nu": ("agent.init_speed_nu",),
    "speed_nu_min": ("agent.speed_nu_min",),
    "speed_nu_max": ("agent.speed_nu_max",),
    "speed_mu_eps": ("agent.speed_mu_eps",),
    "dir_soft": ("agent.dir_soft",),
    "freeze_speed": ("agent.freeze_speed",),
    "input_prev_reward": ("agent.input_prev_reward",),
    "input_hopfield_raw": ("agent.input_hopfield_raw",),
    "input_hopfield_multistep": ("agent.input_hopfield_multistep",),
    "input_sensory": ("agent.input_sensory",),
    "input_goal_in_memory": ("agent.input_goal_in_memory",),
    "init_log_std": ("agent.init_log_std",),
    "freeze_log_std": ("agent.freeze_log_std",),
    "hidden_size": ("agent.hidden_size",),
    "num_rnn_layers": ("agent.num_rnn_layers",),
    "rnn_cell": ("agent.rnn_cell",),
    "rnn_nonlinearity": ("agent.rnn_nonlinearity",),
    "memory_backend": ("agent.memory_backend",),
    "grid_mlp_checkpoint": ("agent.grid_mlp_checkpoint",),
    "scale_q_by_c": ("agent.scale_q_by_c",),
    "input_memory_conf": ("agent.input_memory_conf",),
    "recurrent_memory_checkpoint": ("agent.recurrent_memory_checkpoint",),
    "recurrent_c_scale": ("agent.recurrent_c_scale",),
    "trainable_memory": ("agent.trainable_memory",),
    "trainable_memory_init": ("agent.trainable_memory_init",),
    "trainable_memory_hidden": ("agent.trainable_memory_hidden",),
    "trainable_memory_lr_scale": ("agent.trainable_memory_lr_scale",),
    "input_grid_code": ("agent.input_grid_code",),
    "aux_goal_weight": ("agent.aux_goal_weight",),
    "aux_disp_weight": ("agent.aux_disp_weight",),
    "teacher_noise_deg": ("teacher_noise_deg",),
    "sup_epochs": ("sup_epochs",),
    "synth_rehearsal_steps": ("synth_rehearsal_steps",),
    "synth_rehearsal_batch": ("synth_rehearsal_batch",),
    "synth_rehearsal_iters": ("synth_rehearsal_iters",),
    "synth_rehearsal_tbptt": ("synth_rehearsal_tbptt",),
    "synth_rehearsal_balance": ("synth_rehearsal_balance",),
    "synth_rehearsal_cap": ("synth_rehearsal_cap",),
    "synth_rehearsal_prefind": ("synth_rehearsal_prefind",),
    "synth_rehearsal_pursue_known": ("synth_rehearsal_pursue_known",),
    "head_mlp_layers": ("agent.head_mlp_layers",),
    "freeze_trunk": ("agent.freeze_trunk",),
    "freeze_view_input": ("agent.freeze_view_input",),
    "hopfield_storage_rule": ("hopfield.storage_rule",),
    # ppo
    "lr": ("ppo.lr",),
    "move_ent_coef": ("ppo.ent_coef",),
    "ppo_clip_coef": ("ppo.clip_coef",),
    # Sample-efficiency knobs (docs/EXPERIMENTS_SAMPLE_EFF.md). None of these
    # existed as flags before 2026-09-13: every run to date took the
    # dataclass defaults (4 epochs x 4 minibatches, no KL stop), which at
    # d0_base's 1,280-trajectory pool is 16 gradient steps on ~64k-transition
    # minibatches per update -- the reason that run needed 928k episodes.
    "ppo_epochs": ("ppo.ppo_epochs",),
    "n_minibatches": ("ppo.n_minibatches",),
    "target_kl": ("ppo.target_kl",),
    "lr_warmup_updates": ("ppo.lr_warmup_updates",),
    "lr_warmup_start_frac": ("ppo.lr_warmup_start_frac",),
    "adaptive_kl": ("ppo.adaptive_kl",),
    "adaptive_kl_factor": ("ppo.adaptive_kl_factor",),
    "adaptive_lr_min": ("ppo.adaptive_lr_min",),
    "adaptive_lr_max": ("ppo.adaptive_lr_max",),
    "gamma": ("ppo.gamma",),
    "gae_lambda": ("ppo.gae_lambda",),
    "vf_coef": ("ppo.vf_coef",),
    # reward shaping
    "novelty_reward": ("hopfield.novelty_reward",),
    "revisit_penalty": ("hopfield.revisit_penalty",),
    "wall_penalty": ("hopfield.wall_penalty",),
    "persistence_bonus": ("hopfield.persistence_bonus",),
    "persistence_realized": ("hopfield.persistence_realized",),
    "revisit_anneal_updates": ("hopfield.revisit_anneal_updates",),
    "alias_mod": ("hopfield.alias_mod",),
    "place_dropout": ("hopfield.place_dropout",),
    "heading_dropout": ("hopfield.heading_dropout",),
    "persistence_one_sided": ("hopfield.persistence_one_sided",),
    "novelty_scale_remaining": ("hopfield.novelty_scale_remaining",),
    "novelty_scale_cap": ("hopfield.novelty_scale_cap",),
    # run structure
    "encoder_checkpoint": ("encoder_checkpoint",),
    "encoder_gain": ("encoder_gain",),
    "hopfield_beta": ("hopfield.beta",),
    "hopfield_alpha": ("hopfield.alpha",),
    "fwhm_ratio": ("fwhm_ratio",),
    "num_worlds": ("num_worlds",),
    "envs_per_world": ("envs_per_world",),
    "num_val_envs": ("num_val_envs",),
    "n_val_trials": ("n_val_trials",),
    "val_distractors": ("val_n_distractors_list",),
    "union_cov_trials": ("union_cov_trials",),
    "batch_envs": ("batch_envs",),
    "steps_per_rollout": ("steps_per_rollout",),
    "eval_every": ("eval_every",),
    "print_every": ("print_every",),
    "eval_scope": ("eval_scope",),
    "freeze_store": ("freeze_store",),
    "eval_max_steps": ("eval_max_steps",),
    "ckpt_every": ("ckpt_every",),
    "save_dir": ("save_dir",),
    "pm_run_dir": ("pm_run_dir",),
    "seed": ("seed",),
    "device": ("device",),
    "use_wandb": ("use_wandb",),
    "wandb_project": ("wandb_project",),
    # env generator
    "env_generator": ("env_generator",),
    "place_region": ("place_region",),
    "goal_region": ("goal_region",),
    "wall_seeds": ("wall_seeds",),
    "place_margin": ("place_margin",),
    "goal_val_frac": ("goal_val_frac",),
    "refresh_place": ("refresh_place",),
    "refresh_wall": ("refresh_wall",),
    "refresh_goal": ("refresh_goal",),
    "refresh_size": ("refresh_size",),
    "arena_stream": ("arena_stream",),          # B2, paper memory wave 1
    # schedule
    "schedule": ("schedule",),
    "regime_assignment": ("regime_assignment",),
    "env_repeats": ("env_repeats",),
    "redraw_goal_per_rollout": ("redraw_goal_per_rollout",),
    "task_novelty_after_store": ("task_novelty_after_store",),
    "obs_dropout": ("obs_dropout",),
    "exploit_obs_dropout": ("exploit_obs_dropout",),
    "exploit_heading_dropout": ("exploit_heading_dropout",),
    "ewc_lambda": ("ewc_lambda",),
    "prior_kl_coef": ("prior_kl_coef",),
    "fisher_trajectories": ("fisher_trajectories",),
    "reset_kappa_head": ("reset_kappa_head",),
    "eval_deterministic": ("eval_deterministic",),
    "novelty_anneal": ("novelty_anneal",),
    "epsilon_explore": ("epsilon_explore",),
    "epsilon_anneal_updates": ("epsilon_anneal_updates",),
    "explore_goals_off": ("explore_goals_off",),
    "n_train_distractors_min": ("n_train_distractors_min",),
    "n_train_distractors_max": ("n_train_distractors_max",),
    "n_train_emp_distractors_min": ("n_train_emp_distractors_min",),
    "n_train_emp_distractors_max": ("n_train_emp_distractors_max",),
    "n_train_distractors_max_end": ("n_train_distractors_max_end",),
    "n_train_emp_distractors_max_end": ("n_train_emp_distractors_max_end",),
    "distractor_curriculum_updates": ("distractor_curriculum_updates",),
    "log_std_anneal_start_update": ("log_std_anneal_start_update",),
    "log_std_anneal_end_update": ("log_std_anneal_end_update",),
    "log_std_anneal_target": ("log_std_anneal_target",),
}


def _explicit_dests(parser: argparse.ArgumentParser, argv: list[str]) -> set[str]:
    """The dests of the flags the caller actually typed.

    `--load_checkpoint` makes the checkpoint's config the base, so "not
    mentioned" has to mean "inherit". A parsed Namespace cannot say that -- it
    holds a value either way -- so the information survives only in argv.

    `--flag=value` is split on '='. `BooleanOptionalAction`'s `--no-flag` needs
    no special case: argparse lists it in the same action's `option_strings`.
    The parser is built with `allow_abbrev=False` so a shortened flag cannot
    reach the Namespace while going unmatched here.
    """
    typed = {tok.split("=", 1)[0] for tok in argv if tok.startswith("-")}
    return {action.dest for action in parser._actions
            if any(opt in typed for opt in action.option_strings)}


def _set_path(cfg: TrainConfig, path: str, value) -> None:
    obj = cfg
    *parents, leaf = path.split(".")
    for part in parents:
        obj = getattr(obj, part)
    setattr(obj, leaf, value)


def apply_args(cfg: TrainConfig, args: argparse.Namespace, dests) -> None:
    """Write the named flags onto `cfg`.

    A `None` value means "the flag has no opinion" -- every such flag defaults
    to None precisely so that not passing it leaves the dataclass default (or,
    when resuming, the parent's value) in place.
    """
    for dest in dests:
        paths = CFG_FIELDS.get(dest)
        if paths is None:
            continue
        value = getattr(args, dest, None)
        if value is None:
            continue
        for path in paths:
            _set_path(cfg, path, value)


def build_parser() -> argparse.ArgumentParser:
    # allow_abbrev=False: _explicit_dests matches option strings literally, and
    # an abbreviation would parse fine while silently failing to override an
    # inherited config value.
    p = argparse.ArgumentParser(
        description="Navigation training over an explore/exploit schedule",
        allow_abbrev=False)
    p.add_argument("--encoder_checkpoint", default=None,
                   help="Required for a fresh run. Optional with "
                        "--load_checkpoint, which inherits the parent's -- pass "
                        "it only to deliberately swap encoders, which warns.")
    p.add_argument("--size", type=int, default=8)
    p.add_argument("--observation_size", type=int, default=12)
    p.add_argument("--explore_ends_on_goal",
                   action=argparse.BooleanOptionalAction, default=None,
                   help="An explore rollout ends when the agent reaches "
                        "the goal, instead of teleporting and continuing. "
                        "Per trajectory: the other B-1 keep running. On by "
                        "default since 2026-08-12. Vacuous under "
                        "--explore_goals_off, where there is no goal event "
                        "to end on. Note it truncates novelty accrual -- an "
                        "agent that finds the goal early collects fewer "
                        "coverage steps.")
    p.add_argument("--reset_state_on_teleport",
                   action=argparse.BooleanOptionalAction, default=None,
                   help="Zero the RNN hidden state and prev_reward / prev_action "
                    "when the agent teleports after reaching the goal (C5 of the "
                    "at-goal contract, world/episode.py). Default off since "
                    "2026-08-12: recurrence spans the whole rollout rather than "
                    "restarting at each goal. Applies to training and evaluation "
                    "together -- an answer that differed between them would make "
                    "the two incomparable.")
    p.add_argument("--egocentric_heading", action=argparse.BooleanOptionalAction,
                   default=True,
                   help="Foveal cone turns with the agent: heading is a "
                        "continuous angle following the direction it actually "
                        "moved, so a cell looks different depending on how the "
                        "agent arrived. --no-egocentric_heading pins every view "
                        "to North, reproducing pre-2026-08 runs.")
    p.add_argument("--wall_resolution", type=int, default=1,
                   help="How many +/-1 wall segments span one grid cell. 1 (default) is one segment per cell, the original coarse barcode. Above 1 a stripe edge can fall inside a cell, which is the only way a ray can report where within a cell it is looking from; at 1 roughly 9-14%% of cells share a bit-identical observation with another cell. 8 drives that to ~0. Changes env identity, so splits and checkpoints are tied to it.")
    p.add_argument("--distal_amp", type=float, default=0.0,
                   help="Distal panorama amplitude: each ray adds distal_amp x a per-env ±1 skyline value read by its ABSOLUTE angle (2-degree slices), so views identify the env from any cell and carry a compass. 0 (default) is off, bit-identical. See EnvConfig.distal_amp.")
    p.add_argument("--input_grid_code", action=argparse.BooleanOptionalAction, default=False,
                   help="Feed the smoothed grid code at the agent's cell (434 numbers at lambdas 11/12/13) on its own channel. Idea 3 of GRID_MLP_NAV_PLAN (with --memory_backend none).")
    p.add_argument("--aux_goal_weight", type=float, default=0.0,
                   help="Idea 3 diagnostic: weight of an auxiliary loss in which a head on the recurrent features predicts the grid code seen at the last rewarded step (the agent's own input then; never read by the policy). Needs --input_grid_code under --memory_backend none.")
    p.add_argument("--aux_disp_weight", type=float, default=0.0,
                   help="Idea 3 diagnostic: weight of an auxiliary loss in which a head on the recurrent features predicts the displacement to the cell of the last reward, worked out from the two grid codes (the code-pair-to-displacement supervision the Phase-1 grid MLP had). Never read by the policy. Needs --input_grid_code under --memory_backend none.")
    p.add_argument("--freeze_view_input", action=argparse.BooleanOptionalAction, default=False,
                   help="Idea 3: hold the trunk's view-input weights where they are (zero after synthetic pretraining) while the rest trains.")
    p.add_argument("--freeze_trunk", action=argparse.BooleanOptionalAction, default=False,
                   help="Idea 3: fix the recurrent trunk's weights so training reaches only the heads (after synthetic pretraining).")
    p.add_argument("--head_mlp_layers", type=int, default=0,
                   help="Layers of a ReLU MLP (hidden_size wide) between the recurrent trunk and every head, reading the trunk output and the step's input. 0 = none. Idea 3: the GRU holds the goal, the MLP compares it with the current grid code.")
    p.add_argument("--teacher_noise_deg", type=float, default=30.0,
                   help="sup=1 stages: SD of the Gaussian turn applied to the teacher's executed moves (labels stay clean).")
    p.add_argument("--synth_rehearsal_steps", type=int, default=0,
                   help="Idea 3: optimizer steps per update on synthetic lifetimes (training/synth_decode.py), keeping what synthetic pretraining taught. 0 = off.")
    p.add_argument("--synth_rehearsal_batch", type=int, default=64)
    p.add_argument("--synth_rehearsal_iters", type=int, nargs="+", default=[2],
                   help="Idea 3: passes per block of each rehearsed lifetime, drawn uniformly from these (long-block pretraining used 2 5 10 20).")
    p.add_argument("--synth_rehearsal_tbptt", type=int, default=0,
                   help="Idea 3: truncated-BPTT window in steps for rehearsed lifetimes, gradients accumulated over windows into one optimizer step (0 = whole lifetime; pretraining used 600).")
    p.add_argument("--synth_rehearsal_balance", action=argparse.BooleanOptionalAction, default=False,
                   help="Idea 3: weight each arena position equally in the rehearsal loss (protocol order gives the first arena many times the trials of the last).")
    p.add_argument("--synth_rehearsal_cap", type=int, default=50,
                   help="Idea 3: steps per trial in rehearsed lifetimes (the protocol uses 200).")
    p.add_argument("--synth_rehearsal_prefind", choices=["pursue", "random"], default="pursue",
                   help="Idea 3: rehearsal walker before a find; pursue leaks the goal, random does not.")
    p.add_argument("--synth_rehearsal_pursue_known", type=float, default=1.0,
                   help="Idea 3: chance a rehearsed trial in a found arena heads for the goal; below 1 the goal must survive trials that do not refresh it.")
    p.add_argument("--sup_epochs", type=int, default=2,
                   help="sup=1 stages: passes of the supervised update over each update's sequences.")
    p.add_argument("--memory_backend", choices=["hopfield", "sensory_kv", "none"],
                   default="hopfield",
                   help="Goal memory. hopfield (default): Agent-HaSH. sensory_kv: idea 1 of docs/GRID_MLP_NAV_PLAN.md -- sensory-keyed argmax store of goal grid codes; the frozen grid MLP's direction d rides the hopfield_signal channel and the recall similarity c gets a memory_conf channel. Task schedule + --eval_scope task + --distal_amp > 0 only (hopfield_nav/memory/backend.py).")
    p.add_argument("--grid_mlp_checkpoint", default=None,
                   help="sensory_kv: the Phase-1 grid MLP, e.g. $CLS_RUNS/agent_ckpts/goal_pairs_p1_grid64_bal_s0/pairs_final.pt")
    p.add_argument("--scale_q_by_c", action=argparse.BooleanOptionalAction, default=False,
                   help="sensory_kv: feed c*d instead of d (Agent-HaSH-parity variant). c is fed on memory_conf either way.")
    p.add_argument("--input_memory_conf", action=argparse.BooleanOptionalAction, default=True,
                   help="sensory_kv: feed c on its own memory_conf channel (default). --no-input_memory_conf with --scale_q_by_c leaves only c*d, the analog of Agent-HaSH's raw q.")
    p.add_argument("--recurrent_memory_checkpoint", default="",
                   help="Idea 4 (GRID_MLP_NAV_PLAN §7b.15): a trained recurrent memory "
                        "(analysis/idea4/train_protocol.py memory.pt), frozen, in place of "
                        "sensory_kv's table; lifetime stages, one memory per lifetime.")
    p.add_argument("--recurrent_c_scale", type=float, default=0.5,
                   help="Idea 4: c fed to the policy = sigmoid(memory logit) times this.")
    p.add_argument("--trainable_memory", action=argparse.BooleanOptionalAction, default=False,
                   help="Idea 4 trained by RL (§7b.15 arms 3, 4): the recurrent memory inside "
                        "the policy (policy/memory_agent.py), trained by PPO, no memory loss; "
                        "with --memory_backend sensory_kv and lifetime stages.")
    p.add_argument("--trainable_memory_init", default="",
                   help="Idea 4 RL: start the memory from this memory.pt (arm 4); empty = random.")
    p.add_argument("--trainable_memory_hidden", type=int, default=1024,
                   help="Idea 4 RL: the memory LSTM's width.")
    p.add_argument("--trainable_memory_lr_scale", type=float, default=1.0,
                   help="Idea 4 RL: the memory's lr as a multiple of the PPO lr.")
    p.add_argument("--hopfield_storage_rule", choices=["hebb", "proj"], default="hebb",
                   help="Hopfield storage rule: hebb (default) or proj, the projection rule (stored patterns are exact fixed points, no cross-talk). hopfield/core.py.")
    p.add_argument("--movement_mode", default="continuous")
    p.add_argument("--hopfield_mode", default="continuous")
    p.add_argument("--input_prev_reward", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--input_prev_action", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--action_squash", action=argparse.BooleanOptionalAction,
                   default=False,
                   help="Radial tanh on the policy MEAN, mapping ||mu|| into "
                        "[min_action_norm, max_action_norm]. Squashing the mean "
                        "rather than the sample keeps the distribution Gaussian, "
                        "so no log-prob Jacobian is needed. Fixes the unbounded "
                        "||mu|| drift a hard env clamp permits.")
    p.add_argument("--state_dependent_std", action=argparse.BooleanOptionalAction,
                   default=False,
                   help="Per-state log_std head instead of one global parameter. "
                        "Initialized to reproduce the global-sigma policy exactly.")
    p.add_argument("--log_std_min", type=float, default=-2.5)
    p.add_argument("--log_std_max", type=float, default=0.5)
    p.add_argument("--action_polar", action=argparse.BooleanOptionalAction,
                   default=False,
                   help="Heading x speed as SEPARATE distributions -- "
                        "VonMises(theta, kappa) on the allocentric heading and "
                        "a Beta on speed over [min,max]_action_norm -- instead "
                        "of one isotropic Cartesian Gaussian. Decouples "
                        "directional exploration from speed, which sigma/||mu|| "
                        "cannot. Under this flag --state_dependent_std and "
                        "--freeze_log_std govern kappa and nu; the speed mean "
                        "stays learnable.")
    p.add_argument("--init_log_kappa", type=float, default=1.85,
                   help="kappa=6.34, matching the Cartesian init sigma=exp(-0.7) "
                        "at mid-speed 1.25 (~23.8 deg of directional noise).")
    p.add_argument("--log_kappa_min", type=float, default=-1.0)
    p.add_argument("--input_abs_position",
                   action=argparse.BooleanOptionalAction, default=False,
                   help="DIAGNOSTIC ONLY (P2 doc 29.4). Feed absolute "
                        "(x, y) normalised to [-1, 1]. A boustrophedon "
                        "is memoryless but position-DEPENDENT, so it "
                        "needs to know which row it is in. Coverage "
                        "jumping means localization was the blocker; "
                        "unchanged means optimization. ORACLE, not "
                        "shippable.")
    p.add_argument("--input_q_magnitude", action=argparse.BooleanOptionalAction,
                   default=False,
                   help="Feed ||q|| as its own 1-wide channel (0 when memory is empty). With --no-input_hopfield_raw the q slot is unit, so direction and magnitude arrive apart -- the Hopfield analog of sensory_kv's (d, c); GRID_MLP_NAV_PLAN 9.3. Continuous hopfield_mode only.")
    p.add_argument("--input_chart_frac",
                   action=argparse.BooleanOptionalAction, default=False,
                   help="Feed ||q|| / ||recall - x||, the fraction of "
                        "the recalled 1024-dim displacement the local "
                        "2-D chart explains (P2 doc 7.7.2). AUC "
                        "0.974/0.988 at ten distractors against ||q||'s "
                        "0.698/0.930, and it BEATS the env-fitted "
                        "64-dim basis while needing no fit. NOT an "
                        "oracle -- every term is already computed in "
                        "the rollout, so a model trained with it is "
                        "shippable, unlike --input_visited and "
                        "--input_abs_position.")
    p.add_argument("--input_visited", action=argparse.BooleanOptionalAction,
                   default=False,
                   help="DIAGNOSTIC ONLY (P2 doc 27.5). Feed the "
                        "8-direction visitation vector to the policy "
                        "as an INPUT CHANNEL. This is an ORACLE at "
                        "test time and is NOT shippable -- it exists "
                        "to split whether the policy fails to USE "
                        "visitation or fails to EXTRACT it.")
    p.add_argument("--aux_visited_weight", type=float, default=0.0,
                   help="BCE weight on an auxiliary head predicting "
                        "which of 8 surrounding cells the agent has "
                        "already visited this episode. Forces the "
                        "hidden state to carry visitation so the "
                        "policy can stop being a fixed (position, "
                        "heading) field (P2 doc 22, 24.2). "
                        "Training-time oracle only. 0 = off.")
    p.add_argument("--aux_visited_radius", type=float, default=3.0,
                   help="How far out the 8 probed cells sit.")
    p.add_argument("--log_kappa_max_end", type=float, default=None,
                   help="Ramp log_kappa_max to this over "
                        "--log_kappa_anneal_updates. The cap is a "
                        "training-time device (kappa does not affect a "
                        "deterministic action, P2 §20.1): on early for "
                        "exploit's policy-space exploration, off late so the "
                        "mean policy is optimized nearer deployment (§24).")
    p.add_argument("--log_kappa_anneal_updates", type=int, default=0,
                   help="Updates over which to ramp log_kappa_max -> "
                        "log_kappa_max_end. 0 = constant.")
    p.add_argument("--log_kappa_max", type=float, default=5.0,
                   help="[-1, 5] -> circular sd from 106 deg down to 4.7 deg.")
    p.add_argument("--init_speed_mu", type=float, default=0.5,
                   help="NORMALIZED mean speed in (0,1); 0.5 -> 1.25 cells, "
                        "the measured billiard-coverage peak.")
    p.add_argument("--init_speed_nu", type=float, default=3.0,
                   help="Beta concentration; 3.0 -> speed sd 0.375.")
    p.add_argument("--speed_nu_min", type=float, default=2.0,
                   help="Floor forbidding a U-shaped speed density for every "
                        "mu (a U-shape needs nu < min(1/mu, 1/(1-mu)) <= 2). "
                        "One constant, so nu stays a single freezable scalar.")
    p.add_argument("--speed_nu_max", type=float, default=200.0)
    p.add_argument("--speed_mu_eps", type=float, default=0.05)
    p.add_argument("--dir_soft", type=float, default=0.05,
                   help="Softens the direction head's magnitude, which is a "
                        "gauge freedom (atan2 is scale-invariant) whose decay "
                        "would send the heading gradient to infinity. A short "
                        "direction vector becomes a LOW concentration instead. "
                        "Watch the dir_norm column: sustained values near this "
                        "mean the heading is being held near-uniform.")
    p.add_argument("--freeze_speed", type=float, default=None,
                   help="Hold speed constant at this many GRID CELLS and drop "
                        "the speed factor entirely (not a degenerate limit: "
                        "its log-prob and entropy slots are exactly zero). "
                        "All exploration becomes directional. Requires "
                        "--action_polar; inexpressible under the Cartesian "
                        "head at any parameter setting.")
    p.add_argument("--input_prev_displacement",
                   action=argparse.BooleanOptionalAction, default=False,
                   help="Feed the REALIZED displacement of the previous step "
                        "as a separate 2-D channel. Not redundant with "
                        "--input_prev_action: the norm clamp and the arena "
                        "clip both make the executed move differ from the "
                        "commanded one, and the regime cues that compare a "
                        "change in q against distance travelled need the "
                        "executed one. Continuous movement only.")
    p.add_argument("--input_hopfield_raw", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--input_hopfield_multistep", type=int, nargs="*", default=[],
                   help="If non-empty, project recall at these Hopfield iteration counts and pass each as 2-D extra input. Continuous mode only. e.g. --input_hopfield_multistep 1 2 3")
    p.add_argument("--input_sensory", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--input_encoded_state", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--input_hopfield_signal", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--input_goal_in_memory", action=argparse.BooleanOptionalAction, default=False,
                   help="Add 1-bit input: 'goal pattern is in Hopfield'. "
                        "Exploit rollouts: bit=True from t=0. Explore: "
                        "bit=False (or flips when agent stores at goal). "
                        "Eval matches: nav-eval bit=True, explore-eval bit "
                        "starts False. Bypasses regime-cue learning.")
    p.add_argument("--init_log_std", type=float, default=-0.5)
    p.add_argument("--freeze_log_std", action=argparse.BooleanOptionalAction,
                   default=False,
                   help="Hold movement_log_std at init_log_std with no "
                        "gradient. Pins policy variance so PPO loss directly "
                        "pressures the policy mean.")
    # The schedule
    p.add_argument("--schedule", type=str, default=None,
                   help="Stages, separated by ';'. Each is '<kind>:<updates>' "
                        "with optional ',key=value' overrides. Kinds: explore "
                        "(all envs start without the goal in memory), exploit "
                        "(all envs start with it), interleave (a mix). Keys: "
                        "lr, empty_frac (a number, or 'start->end' to anneal "
                        "across the stage), anneal (updates from the stage's "
                        "start to reach the end fraction), novelty, eps, "
                        "dist_min, dist_max, emp_dist_min, emp_dist_max. "
                        "A stage value overrides the run-wide flag outright. "
                        "Example: 'explore:200 ; "
                        "interleave:800,empty_frac=1.0->0.5,anneal=50 ; "
                        "exploit:100,lr=1e-4'. Required, unless "
                        "--load_checkpoint supplies one.")
    p.add_argument("--lr", type=float, default=3e-4,
                   help="Adam learning rate. A stage may override it with "
                        "'lr='; the optimizer is retuned in place, so Adam's "
                        "moments survive the boundary.")
    p.add_argument("--novelty_reward", type=float, default=0.0,
                   help="Reward per first-visit cell, explore regime only.")
    p.add_argument("--novelty_anneal", action=argparse.BooleanOptionalAction, default=False,
                   help="Linearly scale --novelty_reward to 0 across the whole "
                        "schedule. A stage's 'novelty=' ignores this.")
    p.add_argument("--epsilon_explore", type=float, default=0.0,
                   help="Per-step probability of replacing the policy's "
                        "movement with a uniform-random direction (explore-"
                        "regime envs only). 0.0 disables.")
    p.add_argument("--epsilon_anneal_updates", type=int, default=0,
                   help="Linearly anneal epsilon_explore to 0 over this "
                        "many updates. 0 = constant.")
    # No --goals_active here. Every rollout assigns `env.goals_active` from its
    # regime -- exploit always True, explore `not explore_goals_off` -- so a
    # run-wide value was overwritten before the first step and the flag did
    # nothing at all. Use --explore_goals_off, which is the knob that survives.
    # `EnvConfig.goals_active` stays: `train` and `train_phased` still set it.
    p.add_argument("--move_ent_coef", type=float, default=None,
                   help="Override PPOConfig.ent_coef (entropy bonus on "
                        "movement policy).")
    p.add_argument("--revisit_penalty", type=float, default=0.0,
                   help="Per-step reward penalty when agent occupies an "
                        "already-visited cell. Densifies the coverage "
                        "gradient: novelty alone goes silent on revisits, "
                        "this keeps signal alive.")
    p.add_argument("--wall_penalty", type=float, default=0.0,
                   help="Per-step reward penalty when agent occupies a "
                        "grid-edge cell. Counters perimeter-walk basins.")
    p.add_argument("--persistence_bonus", type=float, default=0.0,
                   help="Per-step bonus = bonus × cos(action_t, "
                        "action_{t-1}). Encourages straight-line movement "
                        "in explore phase. Stateless alternative to "
                        "revisit_penalty.")
    p.add_argument("--persistence_realized", action=argparse.BooleanOptionalAction,
                   default=False,
                   help="Score the persistence bonus on the REALIZED "
                        "displacement rather than the commanded action. "
                        "Default off, which is what every run up to P20 "
                        "trained under. On the commanded action a "
                        "wall-pinned agent collects the full bonus for not "
                        "moving (P2 doc §18.7-18.8).")
    p.add_argument("--revisit_anneal_updates", type=int, default=None,
                   help="Ramp revisit_penalty linearly from 0 to its "
                        "configured value over this many updates. A "
                        "constant penalty is self-defeating (§34.3): "
                        "it raises the coverage rate needed for "
                        "positive reward while making the early pin "
                        "more punishing.")
    p.add_argument("--alias_mod", type=int, default=None,
                   help="Fold positions modulo this before encoding, "
                        "so distinct places emit identical place "
                        "codes. Applies at training AND evaluation.")
    p.add_argument("--place_dropout", type=float, default=None,
                   help="Per-step probability of zeroing the place "
                        "code during training rollouts. Evaluation is "
                        "unaffected.")
    p.add_argument("--heading_dropout", type=float, default=None,
                   help="Same, for prev_action and prev_displacement "
                        "together.")
    p.add_argument("--persistence_one_sided",
                   action=argparse.BooleanOptionalAction,
                   default=None,
                   help="Persistence pays max(0, cos) instead of cos: "
                        "rewards smooth motion without paying the "
                        "agent not to turn around.")
    p.add_argument("--novelty_scale_remaining", action=argparse.BooleanOptionalAction,
                   default=False,
                   help="Scale novelty reward by total_cells/n_remaining "
                        "so rare late-game cells pay more.")
    p.add_argument("--novelty_scale_cap", type=float, default=10.0,
                   help="Cap on the remaining-scale multiplier.")
    # Rollout/training
    p.add_argument("--batch_envs", type=int, default=16)
    p.add_argument("--steps_per_rollout", type=int, default=400)
    p.add_argument("--num_worlds", type=int, default=1)
    p.add_argument("--envs_per_world", type=int, default=20)
    p.add_argument("--num_val_envs", type=int, default=10)
    p.add_argument("--n_val_trials", type=int, default=32)
    p.add_argument("--val_distractors", type=int, nargs="+", default=[0])
    p.add_argument("--union_cov_trials", type=int, default=0,
                   help="DEPRECATED and ignored since 2026-08-06. Union "
                        "coverage is now computed by evaluate_exploration "
                        "over its own rollouts, so the union is taken over "
                        "--n_val_trials. Passing a nonzero value warns.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--eval_every", type=int, default=50)
    p.add_argument("--print_every", type=int, default=None,
                   help="Cadence of the per-update stats line (default 10).")
    p.add_argument("--env_generator", action=argparse.BooleanOptionalAction,
                   default=False,
                   help="Draw envs from declared domains (world/generate.py) "
                        "instead of the historical placement path. Off keeps "
                        "today's envs for a given --seed; on fixes the "
                        "offset-reproducibility bug and enforces train/val "
                        "separation. world.json is written either way.")
    p.add_argument("--place_region", type=str, default="anywhere",
                   help="Where train envs may sit: 'anywhere' or "
                        "'rect:X0,Y0,W,H'. Declaring a rect is what makes a "
                        "place-OOD val set possible later -- its complement.")
    p.add_argument("--goal_region", type=str, default="any",
                   help="Which env-local cells may hold a goal: 'any', "
                        "'ring:W', 'interior:W' or 'quadrant:Q'. Declaring a "
                        "region is what makes a goal-OOD val set possible.")
    p.add_argument("--wall_seeds", type=str, default="0,10000000",
                   help="'LO,HI' range training draws wall seeds from.")
    p.add_argument("--place_margin", type=int, default=None,
                   help="Edge-to-edge train/val clearance in cells. Default "
                        "derives it from the scaffold's own cosine-vs-distance "
                        "curve (~80 at lambdas=11,12,13 fwhm=0.25).")
    p.add_argument("--goal_val_frac", type=float, default=0.2,
                   help="Share of goal cells reserved for validation.")
    # Per-trait refresh. All four require --env_generator; all four apply to the
    # train set only, because a validation set that moved under the model would
    # make every in-training curve unreadable.
    p.add_argument("--refresh_place", type=int, default=None,
                   help="Re-draw train env placements every N updates, from "
                        "--place_region and clear of the fixed val envs by the "
                        "margin. Omit to place once and hold. Requires "
                        "--env_generator.")
    p.add_argument("--refresh_wall", type=int, default=None,
                   help="Re-draw train wall seeds every N updates, excluding "
                        "every seed the run has already used. Rebuilds the "
                        "envs, so it is the one expensive cadence.")
    p.add_argument("--refresh_goal", type=int, default=None,
                   help="Re-draw train goals every N updates from the train "
                        "share of --goal_region. Replaces "
                        "--randomize_goal_per_rollout, which drew uniformly "
                        "over the arena and so could land on a cell reserved "
                        "for validation. Setting this also caps the train goal "
                        "cells at 1 - --goal_val_frac of the region up front.")
    p.add_argument("--refresh_size", type=int, default=None,
                   help="Re-draw the train env size every N updates. Needs "
                        "more than one declared size, which nothing produces "
                        "yet (Phase 6), so this currently errors at startup.")
    # B2, paper memory wave 1 (docs/PAPER_MEMORY_SECTION_RUNBOOK.md §3.1).
    p.add_argument("--arena_stream", default=None,
                   help="A stream file from `pm stream export`. Update u trains "
                        "on line ((u-1) mod n)+1 of it instead of drawn arenas; "
                        "the arenas still go into world.json's used union, and "
                        "each update's hash, checked against the file, goes to "
                        "<save_dir>/arena_hashes.jsonl. Needs --env_generator "
                        "and the stream's own --seed. Off by default.")
    p.add_argument("--freeze_store", action=argparse.BooleanOptionalAction,
                   default=True,
                   help="Pin the store head. True (default) also drops its "
                        "entire objective from the PPO loss, so a frozen head "
                        "cannot steer the shared trunk either. Pass "
                        "--no-freeze_store to train it -- but give the store "
                        "action a consequence first (see --allow_store paths), "
                        "or it learns from pure noise.")
    p.add_argument("--eval_scope", type=str, default="all",
                   choices=("all", "navexpl", "expl", "task"),
                   help="Which evaluators an in-training eval runs. 'all' is "
                        "nav + goal-discovery + exploration. 'navexpl' drops "
                        "goal discovery, which is the only evaluator that "
                        "measures the store head -- a head this trainer never "
                        "trains -- and the only unbatched one, so it costs "
                        "~73 s against ~5 s for the other two together. "
                        "'expl' is exploration only, for pure-explore "
                        "schedules where the other two are undefined. "
                        "'task' is nav + exploration + the task-faithful "
                        "protocol (docs/TASK_FAITHFUL_PLAN.md §3.5).")
    p.add_argument("--eval_max_steps", type=int, default=None,
                   help="Step budget for in-training evals. Default: follow "
                        "--steps_per_rollout, which is what this did "
                        "unconditionally before. Pin it when rollout length is "
                        "the variable under test, so mean_coverage stays the "
                        "same measurement across variants.")
    p.add_argument("--ckpt_every", type=int, default=None,
                   help="Checkpoint cadence, in updates. Default: follow "
                        "--eval_every, which is what this did unconditionally "
                        "before. Set it lower to keep a dense checkpoint "
                        "series (what analysis.trajectories draws rows from) "
                        "without paying for an eval at each one. 0 turns periodic "
                        "checkpoints off; evaluations, step-target checkpoints and "
                        "the resume point (--resume_every) go on.")
    p.add_argument("--save_dir", type=str, default=None)
    p.add_argument("--pm_run_dir", type=str, default=None,
                   help="A run directory of the paper memory results store "
                        "(runs/<run_id>/, planned first). The run writes "
                        "heartbeat.json there at most every 2 minutes and moves "
                        "manifest.json to running, then complete or failed, with "
                        "its environment steps. A continuation keeps its run's "
                        "value; a fork does not inherit it. Off by default.")
    p.add_argument("--use_wandb", action="store_true")
    p.add_argument("--wandb_project", type=str, default="hopfield-nav-phase-a-sweep")
    p.add_argument("--lambdas", type=int, nargs="+", default=[11, 12, 13])
    p.add_argument("--Np", type=int, default=400)
    p.add_argument("--static-vectorhash", dest="static_vectorhash",
                   action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--fwhm_ratio", type=float, default=0.25)
    p.add_argument("--encoder_gain", type=float, default=None,
                   help="Sharpness of the encoder's output nonlinearity: the "
                        "code is normalize(tanh(gain * z)), so raising it "
                        "makes the embedding more BINARY without changing its "
                        "magnitude. Overriding it now also applies to the "
                        "model, which it previously did not -- see "
                        "encoder_io.load_encoder.")
    p.add_argument("--hopfield_alpha", type=float, default=None,
                   help="Mixing of the recall step: x' = normalize((1 - alpha) "
                        "x + alpha tanh(beta W x)). 1 (the default) returns the "
                        "stored pattern at full length whatever the match. "
                        "Below 1 the recalled vector is the current code plus "
                        "a step toward the stored one that scales with the "
                        "match, which removes the readout's constant offset "
                        "far from the goal (analysis/hopfield_probe/"
                        "embed_width_variants.py). The step is alpha * beta / "
                        "((1 - alpha) * units), so beta then sets the length "
                        "of q.")
    p.add_argument("--hopfield_beta", type=float, default=None,
                   help="Sharpness of the Hopfield recall: the update is "
                        "tanh(beta * W x). Defaults to the encoder's gain, "
                        "which is why the two were never separable before. "
                        "At the scale W x actually takes here (~1e-4) the "
                        "default leaves tanh in its linear region, so recall "
                        "is a weighted blend rather than an attractor -- see "
                        "EXPERIMENTS_NAV_P2 section 14. Raising it is how you "
                        "get a saturating, genuinely Hopfield-like recall.")
    p.add_argument("--load_checkpoint", type=str, default=None,
                   help="FORK a new run from this checkpoint's weights. Its "
                        "config becomes the base -- every setting is inherited "
                        "except the flags you pass explicitly, so a child "
                        "reproduces its parent's recipe without re-listing it. "
                        "--save_dir is never inherited. Adam's moments are NOT "
                        "inherited: a fork is expected to be retuned, and "
                        "moments from a different objective are stale. To pick "
                        "an interrupted run back up instead, use "
                        "--continue_from.")
    p.add_argument("--continue_from", type=str, default=None,
                   help="CONTINUE this run's own trajectory from a "
                        f"{resume_io.RESUME_FILE} written by an earlier "
                        "segment (pass the file or its run directory). Unlike "
                        "--load_checkpoint this is the same run: optimizer "
                        "moments, RNG streams, the global update counter and "
                        "the env refresher's tick history all come back, and "
                        "output continues into the same --save_dir and wandb "
                        "run. Its config is taken from the resume point, so no "
                        "other flag may be given except --device and a "
                        "--schedule that lengthens the original.")
    p.add_argument("--explore_goals_off", action=argparse.BooleanOptionalAction,
                   default=False,
                   help="If True, disable goals_active for explore-regime envs "
                        "(no goal reward, no teleport). Exploit envs keep "
                        "goals_active=True. Forces explore mode to be "
                        "rewarded purely by novelty / revisit / time.")
    p.add_argument("--n_train_distractors_min", type=int, default=0,
                   help="Min distractor patterns added to an exploit-regime "
                        "Hopfield per rollout. Distractors come from grid "
                        "cells outside this env's region.")
    p.add_argument("--n_train_distractors_max", type=int, default=0,
                   help="Max distractor patterns per exploit rollout. "
                        "Per rollout, N ~ Uniform[min, max] is sampled. "
                        "0 disables (legacy: persistent goal-only Hopfield).")
    p.add_argument("--n_train_emp_distractors_min", type=int, default=0,
                   help="Min distractors in an explore-regime Hopfield per "
                        "rollout. No goal pattern; explore policy learns "
                        "to ignore non-goal recall signals.")
    p.add_argument("--n_train_emp_distractors_max", type=int, default=0,
                   help="Max distractors per explore rollout. 0 disables.")
    p.add_argument("--n_train_distractors_max_end", type=int, default=None,
                   help="Curriculum target for n_train_distractors_max. "
                        "If set, max ramps linearly from start to this over "
                        "--distractor_curriculum_updates. None = no curriculum.")
    p.add_argument("--n_train_emp_distractors_max_end", type=int, default=None,
                   help="Curriculum target for n_train_emp_distractors_max.")
    p.add_argument("--distractor_curriculum_updates", type=int, default=0,
                   help="Number of updates over which to anneal distractor "
                        "max counts from start to end. 0 = no curriculum.")
    p.add_argument("--hidden_size", type=int, default=128,
                   help="RNN hidden dim.")
    p.add_argument("--num_rnn_layers", type=int, default=1,
                   help="Number of RNN layers.")
    add_recurrent_args(p)
    p.add_argument("--goal_reward", type=float, default=1.0,
                   help="Reward at goal cell when goals_active. Bumping >1 "
                        "strengthens exploit PPO updates vs explore reward.")
    p.add_argument("--goal_radius", type=float, default=0.5,
                   help="Euclidean radius around goal that counts as 'at goal'. "
                        "Default 0.5 reproduces snap-equality on integer-snapped "
                        "positions; larger values fuzz the goal region.")
    p.add_argument("--allow_offcell_store",
                   action=argparse.BooleanOptionalAction, default=False,
                   help="Whether a store fired while at goal may write a cell other than the goal's. Only reachable at goal_radius > 0.5, where at_goal tests the float position but embeddings are read at the snapped cell. Default False: the goal cell's embedding is stored instead, so the pattern written is the one navigation will later recall. Pass --allow_offcell_store for the pre-2026-08 behavior.")
    p.add_argument("--time_penalty", type=float, default=None,
                   help="Override EnvConfig.time_penalty (default 0.01). "
                        "Higher values directly punish step count, "
                        "pressuring the policy toward shorter trajectories.")
    p.add_argument("--continuous_normalize", action=argparse.BooleanOptionalAction,
                   default=None,
                   help="If True, env unit-normalizes the action vector before "
                        "applying so step magnitude is fixed at continuous_scale "
                        "(default 1.0). Only takes effect in continuous movement_mode.")
    p.add_argument("--max_action_norm", type=float, default=None,
                   help="Soft cap on the L2 magnitude of move actions in the env. "
                        "Action with ‖a‖ > max_action_norm gets scaled down "
                        "(direction preserved). Only honored when "
                        "continuous_normalize is False. Targets the late-training "
                        "near-goal overshoot from policy mean magnitude growth.")
    p.add_argument("--min_action_norm", type=float, default=None,
                   help="Soft floor on the L2 magnitude of move actions in the env. "
                        "Action with 0 < ‖a‖ < min_action_norm gets scaled UP "
                        "(direction preserved). Only honored when "
                        "continuous_normalize is False. Forces a minimum step "
                        "magnitude so small policy means don't waste steps.")
    p.add_argument("--log_std_anneal_start_update", type=int, default=0,
                   help="Update at which to start ramping movement_log_std toward "
                        "--log_std_anneal_target. 0 disables the anneal. Counted "
                        "over the whole schedule, not within a stage.")
    p.add_argument("--log_std_anneal_end_update", type=int, default=0,
                   help="Update at which the anneal completes (log_std reaches "
                        "target). Must be > start. Requires --no-freeze_log_std "
                        "for PPO to subsequently move it; or, with --freeze_log_std, "
                        "the value is set programmatically and stays frozen at "
                        "the new value.")
    p.add_argument("--log_std_anneal_target", type=float, default=None,
                   help="Target log_std at end of anneal. e.g. -1.4 → σ≈0.247.")
    p.add_argument("--regime_assignment", choices=("index", "shuffle"),
                   default=None,
                   help="Which envs take the exploit regime, given how many do."
                        " 'index' (default) takes the first n_pre in order, so"
                        " at a fixed empty_frac an env keeps its regime for the"
                        " whole run and the policy can gate on env identity"
                        " instead of on the recall signal -- a shortcut that"
                        " does not transfer to a held-out env. 'shuffle'"
                        " re-draws the assignment every update.")
    p.add_argument("--env_repeats", type=int, default=None,
                   help="Rollouts per train env per update, each with its own"
                        " regime slot. The regime split is over envs, so a"
                        " one-env run at empty_frac 0.5 has no explore slot;"
                        " K repeats split envs x K slots instead and the same"
                        " env is collected K times in one update. Default 1.")
    p.add_argument("--redraw_goal_per_rollout", action=argparse.BooleanOptionalAction,
                   default=None,
                   help="Draw a fresh goal cell for each train env before every"
                        " rollout slot, from the env's own RNG. Default: one"
                        " goal per env for the whole run. Legacy placement path"
                        " only -- under --env_generator use --refresh_goal.")
    p.add_argument("--task_novelty_after_store",
                   action=argparse.BooleanOptionalAction, default=None,
                   help="Task regime: keep novelty / revisit shaping on after a"
                        " trajectory's goal is stored (one reward rule for the"
                        " whole rollout). Default off: explore shaping until the"
                        " store, goal reward only after -- which wave 1 showed"
                        " makes the goal a penalty while exploit is still slow.")
    p.add_argument("--exploit_obs_dropout", type=float, default=None,
                   help="obs_dropout for EXPLOIT rollouts only (explore keeps"
                        " the run-wide value). See EXPERIMENTS_SAMPLE_EFF §7.10.")
    p.add_argument("--exploit_heading_dropout", type=float, default=None,
                   help="heading_dropout (prev_action + prev_displacement) for"
                        " EXPLOIT rollouts only.")
    p.add_argument("--ewc_lambda", type=float, default=None,
                   help="Explorer prior, weight space: 0.5*lambda*sum F_i "
                        "(theta_i - theta*_i)^2 toward the --load_checkpoint "
                        "weights, F a diagonal Fisher estimated once on the "
                        "first update's search steps. 0 = off "
                        "(docs/EXPLORE_FIRST_PLAN.md section 4).")
    p.add_argument("--prior_kl_coef", type=float, default=None,
                   help="Explorer prior, behaviour space: coef * "
                        "KL(explorer || policy) on the search steps (before "
                        "the store) of every rollout, the explorer being a "
                        "frozen copy of the --load_checkpoint weights. 0 = off.")
    p.add_argument("--fisher_trajectories", type=int, default=None,
                   help="Rows the EWC Fisher is estimated on (default 256).")
    p.add_argument("--reset_kappa_head", action=argparse.BooleanOptionalAction,
                   default=None,
                   help="With --load_checkpoint: re-initialise the polar "
                        "head's log-kappa head (zero weight, bias = "
                        "init_log_kappa) so the fork starts at the fresh "
                        "policy's heading spread instead of the parent's. "
                        "The explore specialist sits at the kappa cap "
                        "(EXPERIMENTS_EXPLORE_FIRST section 3.4).")
    p.add_argument("--eval_deterministic", action=argparse.BooleanOptionalAction,
                   default=None,
                   help="Evaluate with the policy mean (default) or sampled "
                        "(--no-eval_deterministic). Sampled is the honest "
                        "read of an uncertain policy; the mean policy under "
                        "the kappa cap falls into orbits the sampled one "
                        "does not.")
    p.add_argument("--obs_dropout", type=float, default=None,
                   help="Training-only dropout probability on the sensory"
                        " (wall-code) input, per entry per step. Eval sees"
                        " the clean observation. Default 0.")
    p.add_argument("--ppo_clip_coef", type=float, default=None,
                   help="Override PPOConfig.clip_coef (default 0.2). Lower "
                        "values (0.1-0.15) limit policy update size, helping "
                        "stability when goal_reward inflates value targets.")
    p.add_argument("--ppo_epochs", type=int, default=None,
                   help="Passes over the pooled rollout per update "
                        "(PPOConfig default 4). More epochs extract more "
                        "gradient per sample; pair with --target_kl.")
    p.add_argument("--n_minibatches", type=int, default=None,
                   help="Minibatches per epoch, over TRAJECTORIES (PPOConfig "
                        "default 4). Gradient steps per update = epochs x "
                        "minibatches.")
    p.add_argument("--target_kl", type=float, default=None,
                   help="Stop the epoch loop early once the mean approx KL "
                        "(old||new) over a minibatch exceeds this (0.01-0.03 "
                        "is the usual range). Off by default, which is what "
                        "every run before 2026-09-13 did.")
    p.add_argument("--lr_warmup_updates", type=int, default=None,
                   help="Linear lr warmup over this many updates, from "
                        "lr * lr_warmup_start_frac (PPOConfig default 0 = "
                        "none).")
    p.add_argument("--lr_warmup_start_frac", type=float, default=None)
    p.add_argument("--adaptive_kl", type=float, default=None,
                   help="Target for a KL-adaptive lr: the lr is divided by "
                        "adaptive_kl_factor when the last epoch's mean approx "
                        "KL exceeds 2x this, multiplied when below half of "
                        "it, within [adaptive_lr_min, adaptive_lr_max]. Off "
                        "by default.")
    p.add_argument("--adaptive_kl_factor", type=float, default=None)
    p.add_argument("--adaptive_lr_min", type=float, default=None)
    p.add_argument("--adaptive_lr_max", type=float, default=None)
    p.add_argument("--gamma", type=float, default=None,
                   help="Discount (PPOConfig default 0.99).")
    p.add_argument("--gae_lambda", type=float, default=None,
                   help="GAE lambda (PPOConfig default 0.95).")
    p.add_argument("--vf_coef", type=float, default=None,
                   help="Value-loss weight (PPOConfig default 0.5).")
    _add_b13_args(p)
    inweights.add_args(p)                      # B9 and B12
    decode_pretrain.add_args(p)                # B15
    _add_b16_args(p)
    _add_b17_args(p)
    return p


def _add_b17_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("paper memory B17: the meta-learned in-weights agents")
    g.add_argument("--meta_inner_config", default=None, metavar="GRID_ID",
                   help="Meta-train the starting weights (analysis/paper_memory/"
                        "meta.py) with this B10 grid v2 configuration as the inner "
                        "learner (R_none: plain cloning steps). The lifetime stage "
                        "then takes one cloning step per row after each trial in a "
                        "new arena, and its update is the first-order gradient of "
                        "the cloning loss on every arena at the lifetime's end. "
                        "Off by default.")
    g.add_argument("--meta_per_weight_lr", action=argparse.BooleanOptionalAction,
                   default=None,
                   help="With --meta_inner_config: meta-train a per-weight inner "
                        "learning rate too (the plastic network's alpha). Off by "
                        "default.")
    g.add_argument("--meta_whh_end_coef", type=float, default=None, metavar="C",
                   help="With --meta_inner_config: add C * relu(sigma - "
                        "--meta_whh_sigma_max)^2 to each row's outer loss, sigma "
                        "the largest singular value of the row's recurrent matrix "
                        "at the lifetime's end (a row set aside: its last finite "
                        "weights). Its first-order gradient steps the start, "
                        "like the cloning loss's. 0 (the default) is off.")
    g.add_argument("--meta_whh_start_coef", type=float, default=None, metavar="C",
                   help="With --meta_inner_config: add C * relu(sigma - "
                        "--meta_whh_sigma_max)^2 to the outer loss, sigma the "
                        "largest singular value of the starting weights' "
                        "recurrent matrix. 0 (the default) is off.")
    g.add_argument("--meta_whh_sigma_max", type=float, default=None, metavar="S",
                   help="The threshold of both recurrent-weight penalties "
                        "(default 0: the penalty is C * sigma^2).")
    g.add_argument("--meta_label_mode", choices=("oracle", "after_find"), default=None,
                   help="With --meta_inner_config: the labels the inner loop steps "
                        "on. oracle (the default): the goal teacher's on every "
                        "new-arena trial. after_find (plan section 7 decision 3, "
                        "12-10): the oracle's labels only from the row's own first "
                        "arrival at the goal in each arena "
                        "(analysis/paper_memory/label_modes.py). The outer loss "
                        "reads the oracle's labels either way.")


def _add_b16_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("paper memory B16: the in-context agent's PPO arm")
    g.add_argument("--stop_at_env_steps", type=step_targets_io.parse_target,
                   default=None,
                   help="A tuning run's budget: end training at the first update "
                        "that reaches this many environment steps (e.g. 16M). It "
                        "must be one of --ckpt_step_targets, so the step-target "
                        "checkpoint there is the run's last. Off by default.")
    g.add_argument("--adv_norm_real_steps", action=argparse.BooleanOptionalAction,
                   default=None,
                   help="Normalise PPO's advantages over the alive steps only. "
                        "Off (the default), the mean and sd run over the whole "
                        "pool, where packed lifetimes count their padding as "
                        "zeros. Without padding both give the same numbers.")


# B13 (paper memory wave 1): the in-context agent's lifetimes, xi at unit
# variance and step-target checkpoints. Every flag defaults to off.
CFG_FIELDS.update({
    "encoded_state_unit_var": ("agent.encoded_state_unit_var",),
    "grid_code_unit_var": ("agent.grid_code_unit_var",),     # B23
    "ckpt_step_targets": ("ckpt_step_targets",),
    "stop_at_last_step_target": ("stop_at_last_step_target",),
    "lifetime_order": ("lifetime_order",),
    "lifetime_gate": ("lifetime_gate",),
    "lifetime_gate_window": ("lifetime_gate_window",),
    "lifetime_gate_start": ("lifetime_gate_start",),
    "sup_accum_chunks": ("sup_accum_chunks",),
    "resume_every": ("resume_every",),
    "exit_before_slurm_end_min": ("exit_before_slurm_end_min",),
    "stop_at_gate_n": ("stop_at_gate_n",),
})
CFG_FIELDS.update(inweights.CFG_FIELDS)        # B9 and B12
CFG_FIELDS.update(decode_pretrain.CFG_FIELDS)  # B15
# B16 (paper memory wave 1): the in-context agent's PPO arm.
CFG_FIELDS.update({
    "stop_at_env_steps": ("stop_at_env_steps",),
    "adv_norm_real_steps": ("ppo.adv_norm_real_steps",),
})
# B17 (paper memory wave 1): the meta-learned in-weights agents.
CFG_FIELDS.update({
    "meta_inner_config": ("meta_inner_config",),
    "meta_per_weight_lr": ("meta_per_weight_lr",),
    "meta_whh_end_coef": ("meta_whh_end_coef",),
    "meta_whh_start_coef": ("meta_whh_start_coef",),
    "meta_whh_sigma_max": ("meta_whh_sigma_max",),
    "meta_label_mode": ("meta_label_mode",),
})
# The settings only a meta-training reads: a fork that drops the
# meta-training drops these too, unless given (round 6, the review's N2).
META_ONLY_FIELDS = ("meta_per_weight_lr", "meta_whh_end_coef", "meta_whh_start_coef",
                    "meta_whh_sigma_max", "meta_label_mode")


def _add_b13_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("paper memory B13: lifetimes, xi scale, step targets")
    g.add_argument("--encoded_state_unit_var", action=argparse.BooleanOptionalAction,
                   default=False,
                   help="Scale the xi input (--input_encoded_state) to unit variance "
                        "per element, by a scale computed once from the scaffold's "
                        "codes over --place_region and saved in the checkpoint "
                        "(policy/xi_scale.py). Never a batch statistic.")
    g.add_argument("--grid_code_unit_var", action=argparse.BooleanOptionalAction,
                   default=False,
                   help="B23: scale the grid-code input (--input_grid_code) to unit "
                        "variance per element by xi's rule, from the code over "
                        "--place_region, saved in the checkpoint "
                        "(policy/grid_scale.py). The paper's grid arm.")
    g.add_argument("--ckpt_step_targets", type=step_targets_io.parse_target,
                   nargs="+", default=None,
                   help="Save navigate_s<label>.pt the first time cum_env_steps "
                        "reaches each of these, e.g. 1M 2M 4M 8M 16M 32M 64M 128M "
                        "160M. Any stage.")
    g.add_argument("--stop_at_last_step_target", action=argparse.BooleanOptionalAction,
                   default=False,
                   help="End the run at the update that reaches the largest "
                        "--ckpt_step_targets (the budget cap).")
    g.add_argument("--lifetime_order", choices=("random", "stream"), default="random",
                   help="Lifetime stages: 'random' (default) draws each lifetime's "
                        "arenas from a fresh permutation, so two lifetimes may "
                        "share; 'stream' takes the update's train envs in index "
                        "order in disjoint blocks of the stage's envs (20 envs, "
                        "envs=10: arenas 0-9 and 10-19).")
    g.add_argument("--lifetime_gate", type=float, default=None,
                   help="Curriculum gate on arenas per lifetime: start at "
                        "--lifetime_gate_start and move from n to n + 1 (up to the "
                        "stage's envs) when revisit success on found goals over "
                        "the last --lifetime_gate_window lifetimes at n reaches "
                        "this. Off by default.")
    g.add_argument("--lifetime_gate_window", type=int, default=200,
                   help="Lifetimes the gate pools. One lifetime is one row of a "
                        "block (16 per update at 2 blocks of 8 rows), so 200 "
                        "fills in 12.5 updates.")
    g.add_argument("--lifetime_gate_start", type=int, default=2,
                   help="Arenas per lifetime when the gate starts.")
    g.add_argument("--sup_accum_chunks", type=int, default=1,
                   help="sup=1 stages: run each minibatch's sequences in this many "
                        "chunks, accumulating gradients into one optimizer step "
                        "(runbook gate G2, when whole-lifetime backpropagation "
                        "does not fit in GPU memory). 1 = off.")
    g.add_argument("--stop_at_gate_n", type=int, default=None,
                   help="End training (TRAINING_DONE) once the curriculum gate "
                        "has reached this many arenas and held it for one full "
                        "--lifetime_gate_window.")
    g = p.add_argument_group("chained Slurm links (B13, runbook section 8.2)")
    g.add_argument("--resume_every", type=int, default=None,
                   help="Write the resume point every N updates, independent of "
                        "--ckpt_every. Default: with each periodic checkpoint. "
                        "A stop, a link exit and an update that writes a "
                        "--ckpt_step_targets file always write it too. "
                        "Required with --ckpt_every 0. May change on "
                        "--continue_from.")
    g.add_argument("--exit_before_slurm_end_min", type=float, default=None,
                   help="End this Slurm link once the job has fewer than M "
                        "minutes left at the end of an update: write the resume "
                        "point, print LINK_DONE, exit 0. The end time is "
                        "SLURM_JOB_END_TIME, else scontrol's EndTime. Pick M "
                        "above one update plus the resume write. May change on "
                        "--continue_from.")


def build_run(argv: list[str] | None = None):
    """The run a command line describes, checked as `main` checks it, without
    starting it: (cfg, stages, args, resume_ck).

    A launcher plans a results-store run (``--pm_run_dir``) with
    ``asdict(build_run(argv)[0])``: the config the first link's hook compares
    with the planned one.
    """
    p = build_parser()
    argv = sys.argv[1:] if argv is None else list(argv)
    args = p.parse_args(argv)
    explicit = _explicit_dests(p, argv)

    if args.union_cov_trials:
        print("  WARNING: --union_cov_trials is ignored since 2026-08-06. "
              "Union coverage is computed by evaluate_exploration over its own "
              "rollouts, so it is taken over --n_val_trials "
              f"({args.n_val_trials}), not over {args.union_cov_trials}.",
              flush=True)

    if args.continue_from is not None and args.load_checkpoint is not None:
        p.error("--continue_from and --load_checkpoint are different "
                "operations and cannot be combined. --load_checkpoint forks a "
                "new run from a parent's weights; --continue_from picks this "
                "run's own trajectory back up. Pass one.")

    parent_cfg = None
    resume_ck = None
    if args.continue_from is not None:
        # The config comes from the resume point in full, so nothing here reads
        # `args` except the handful of flags below that describe *this segment*
        # rather than the run. `reject_overrides` is what stops a typed
        # --goal_reward from being quietly discarded.
        resume_io.reject_overrides(
            explicit, allowed=_CONTINUE_ALLOWED, flag="--continue_from")
        resume_ck = resume_io.load(args.continue_from, "cpu", kind="navigate")
        resume_ck["_path"] = args.continue_from
        cfg = cfg_from_checkpoint(resume_ck["config"])
        if "device" in explicit:
            cfg.device = args.device
        if "schedule" in explicit:
            # Checked against the original below: lengthening is allowed,
            # rewriting an update that already ran is not.
            cfg.schedule = args.schedule
        # Idea 3's rehearsal recipe (passes per block, BPTT window) is a
        # training knob like the schedule's lr: it touches no env, goal or
        # placement, so a segment may change it. The new values go into this
        # segment's checkpoints, and run.json records the segment's argv.
        for k in (_CONTINUE_RECIPE | _CONTINUE_LINK) & explicit:
            setattr(cfg, k, getattr(args, k))
    elif args.load_checkpoint is not None:
        if not os.path.isfile(args.load_checkpoint):
            # A retired parent (the store renamed it aside) or a moved one:
            # say so, and what to do, instead of torch.load's traceback.
            p.error("--load_checkpoint "
                    + _missing_parent_message(args.load_checkpoint, args.pm_run_dir))
        ck = torch.load(args.load_checkpoint, map_location="cpu",
                        weights_only=False)
        parent_cfg = ck["config"]
        cfg = cfg_from_checkpoint(parent_cfg)
        apply_args(cfg, args, explicit)
        # Never inherited: that field holds where the parent wrote, and reusing
        # it would have this run overwrite its own parent.
        cfg.save_dir = args.save_dir
        cfg.pm_run_dir = args.pm_run_dir  # likewise the parent's store record
        # B17: a fork without a meta-training (a meta parent forked with
        # --meta_inner_config "") drops the settings only a meta-training
        # reads, unless they were given, which _check_b17 then refuses.
        if not getattr(cfg, "meta_inner_config", ""):
            for k in META_ONLY_FIELDS:
                if k not in explicit:
                    setattr(cfg, k, getattr(TrainConfig(), k))
        # B15: a fork of a decode pretraining names it in its config, and
        # reads a store-recorded pretraining only through its recorded file;
        # a fork of anything else clears what the parent's config inherited.
        if decode_pretrain.note_parent(cfg, ck, args.load_checkpoint):
            problems = _decode_parent_problems(cfg, parent_cfg)
            if problems:
                p.error(f"--load_checkpoint {args.load_checkpoint}: "
                        + "; ".join(problems))
    else:
        cfg = TrainConfig()
        apply_args(cfg, args, set(CFG_FIELDS))
    settle_encoder(cfg, parent_cfg, p.error)

    if cfg.schedule is None:
        p.error("--schedule is required. It is a list of stages separated by "
                "';', e.g. --schedule 'explore:200 ; "
                "interleave:800,empty_frac=1.0->0.5,anneal=50'. Pure "
                "exploration is --schedule 'explore:600'."
                + ("" if args.load_checkpoint is None else
                   " (--load_checkpoint carried no schedule either: it "
                   "predates the field.)"))
    try:
        stages = parse_schedule(cfg.schedule)
    except ScheduleError as exc:
        p.error(str(exc))
    # Store the canonical form, so run.json says what ran rather than however
    # it happened to be typed.
    cfg.schedule = format_schedule(stages)
    cfg.n_updates = total_updates(stages)

    if not cfg.agent.input_memory_conf and not memory_backend.is_kv(cfg):
        p.error("--no-input_memory_conf only applies to --memory_backend sensory_kv")
    if cfg.agent.input_q_magnitude and cfg.agent.hopfield_mode != "continuous":
        p.error("--input_q_magnitude needs continuous hopfield_mode")
    if cfg.agent.input_grid_code:
        cfg.agent.grid_code_dim = memory_backend.grid_code_dim(cfg)
        cfg.agent.grid_lambdas = [int(l) for l in cfg.vectorhash.lambdas]
    # B15: a displacement head trained only by sup=1 stages or decode
    # pretraining reads the vector to the goal, not the grid code, so the
    # aided arm may use it with xi alone.
    aux_reads_grid = cfg.agent.aux_goal_weight > 0 or (
        cfg.agent.aux_disp_weight > 0
        and not decode_pretrain.disp_target_is_goal_vector(cfg, stages))
    if aux_reads_grid and not (
            cfg.agent.input_grid_code and memory_backend.is_none(cfg)):
        # The target is read off the grid_code channel, which is the last
        # input column only under 'none' (sensory_kv appends memory_conf).
        p.error("--aux_goal_weight / --aux_disp_weight need --input_grid_code "
                "and --memory_backend none (a displacement head trained only "
                "by sup=1 stages needs neither)")
    kinds = {st.kind for st in stages}
    if cfg.synth_rehearsal_steps > 0 and not (
            memory_backend.is_none(cfg) and cfg.agent.input_grid_code
            and cfg.agent.aux_disp_weight > 0):
        p.error("--synth_rehearsal_steps needs --memory_backend none, "
                "--input_grid_code and --aux_disp_weight > 0")
    if cfg.synth_rehearsal_steps > 0 and cfg.agent.input_encoded_state:
        p.error("--synth_rehearsal_steps builds its sequences without xi's "
                "table, so it cannot run with --input_encoded_state")
    if any(st.sup for st in stages):
        # The teacher's labels need idea 3's carried state (GRID_MLP_NAV_PLAN
        # §7.6). Supervised task stages also need the displacement head; B13
        # lifts that for lifetime stages, whose main arm in the paper has
        # neither the auxiliary loss nor the grid code (plan section 2.5).
        if not memory_backend.is_none(cfg):
            p.error("sup=1 stages are idea 3's (--memory_backend none)")
        if cfg.agent.aux_disp_weight <= 0 and any(
                st.sup and st.kind == "task" for st in stages):
            p.error("sup=1 task stages need --aux_disp_weight > 0 (the "
                    "displacement head carries the dense goal signal)")
    _check_b13(cfg, stages, p.error)
    _check_b16(cfg, p.error)
    _check_b17(cfg, stages, p.error, typed=explicit,
               forking=args.load_checkpoint is not None)
    inweights.check(cfg, stages, p.error, load_checkpoint=args.load_checkpoint,
                    typed=explicit, continuing=args.continue_from is not None)
    decode_pretrain.check(cfg, stages, p.error, load_checkpoint=args.load_checkpoint,
                          typed=explicit, continuing=args.continue_from is not None)
    trainable4 = bool(getattr(cfg.agent, "trainable_memory", False))
    if trainable4 and getattr(cfg.agent, "recurrent_memory_checkpoint", ""):
        p.error("--trainable_memory and --recurrent_memory_checkpoint are two arms; "
                "use --trainable_memory_init to start a trainable memory from a checkpoint")
    idea4 = bool(getattr(cfg.agent, "recurrent_memory_checkpoint", "")) or trainable4
    if idea4 and not memory_backend.is_kv(cfg):
        p.error("idea 4's memory stands in for sensory_kv's table "
                "(--memory_backend sensory_kv)")
    if idea4 and kinds - {"lifetime"}:
        p.error("idea 4's memory runs lifetime stages only "
                "(one memory per lifetime, GRID_MLP_NAV_PLAN §7b.15)")
    if trainable4 and (cfg.agent.hopfield_mode != "continuous"
                       or not cfg.agent.input_hopfield_signal
                       or not cfg.agent.input_memory_conf):
        p.error("--trainable_memory fills the continuous d slot and the c slot "
                "(hopfield_mode continuous, input_hopfield_signal, input_memory_conf)")
    if "lifetime" in kinds:
        # Idea 3, stage 2: the recurrent state is the only memory there is.
        # Idea 4: one recurrent memory bank per lifetime (rollout/lifetime.py).
        if not (memory_backend.is_none(cfg) or idea4):
            p.error("lifetime stages are idea 3's (--memory_backend none) or "
                    "idea 4's (--recurrent_memory_checkpoint, --trainable_memory)")
        too_many = [st.envs for st in stages
                    if st.kind == "lifetime" and (st.envs or 2) > cfg.envs_per_world]
        if too_many:
            p.error(f"a lifetime of {max(too_many)} arenas needs "
                    f"--envs_per_world >= {max(too_many)}")
    if memory_backend.is_kv(cfg) or memory_backend.is_none(cfg):
        # Stage 1 of GRID_MLP_NAV_PLAN: the task regime and its evaluator only
        # (and, under 'none', the lifetimes of stage 2).
        other = sorted(kinds - ({"task", "lifetime"} if (memory_backend.is_none(cfg) or idea4)
                                else {"task"}))
        if other:
            p.error(f"--memory_backend {cfg.agent.memory_backend} runs task "
                    f"stages only; the schedule also has {other}")
        try:
            memory_backend.validate(cfg)
        except ValueError as exc:
            p.error(str(exc))

    if resume_ck is not None:
        _check_schedule_extends(resume_ck, stages, cfg, p.error)
    return cfg, stages, args, resume_ck


def main(argv: list[str] | None = None):
    cfg, stages, args, resume_ck = build_run(argv)
    try:
        train_navigate(cfg, stages, load_checkpoint=args.load_checkpoint,
                       resume_ck=resume_ck)
    except BaseException as exc:
        # --pm_run_dir: the store's manifest says why the run stopped. A Slurm
        # time limit (SIGTERM) raises nothing and leaves it running, which is
        # right for a chain link the next link resumes. RunBusy (another job
        # may still be training the run) leaves the manifest to that job.
        # SystemExit with code 0 or None ends a link only after B13's link
        # return marked the hook (_pm_link_done); any other exit, including a
        # preflight's SystemExit with its message, fails the run.
        pm = _pm_run(cfg)
        if pm is not None:
            from analysis.paper_memory.store import RunBusy
            if isinstance(exc, RunBusy):
                print(f"pm: not starting, and the run's manifest is left as it is: "
                      f"{exc}", file=sys.stderr, flush=True)
            elif isinstance(exc, SystemExit) and exc.code in (0, None) and pm.link_exit:
                _pm_link_done(cfg)
            elif isinstance(exc, SystemExit) and exc.code in (0, None):
                pm.fail(f"SystemExit({exc.code!r}) before the run finished, and not "
                        "on B13's link-return path")
            else:
                pm.fail(f"{type(exc).__name__}: {exc}",
                        status="killed" if isinstance(exc, KeyboardInterrupt) else "failed")
        raise
    _pm_link_done(cfg)


# The flags that describe *this segment* rather than the run, and so may be
# typed alongside --continue_from. Everything else comes from the resume point:
# a continuation that silently accepted --goal_reward would be the same class of
# bug as an optimizer dropped without a word.
_CONTINUE_RECIPE = frozenset({"synth_rehearsal_iters", "synth_rehearsal_tbptt",
                              "synth_rehearsal_balance", "synth_rehearsal_cap",
                              "synth_rehearsal_prefind",
                              "synth_rehearsal_pursue_known"})
# B13: how a Slurm link writes its resume point and when it ends (B15: and
# how often decode pretraining writes it). None touches training, so the next
# link may change them.
_CONTINUE_LINK = frozenset({"resume_every", "exit_before_slurm_end_min",
                            "decode_pretrain_resume_every"})
_CONTINUE_ALLOWED = (frozenset({"continue_from", "device", "schedule"})
                     | _CONTINUE_RECIPE | _CONTINUE_LINK)


def _check_b13(cfg: TrainConfig, stages: list[Stage], fail) -> None:
    """Refuse B13 settings that would be silently ignored or cannot run."""
    if cfg.ckpt_step_targets:
        try:
            cfg.ckpt_step_targets = step_targets_io.parse_targets(cfg.ckpt_step_targets)
        except ValueError as exc:
            fail(f"--ckpt_step_targets: {exc}")
    if cfg.stop_at_last_step_target and not cfg.ckpt_step_targets:
        fail("--stop_at_last_step_target stops at the largest --ckpt_step_targets; "
             "give the targets")
    if cfg.agent.encoded_state_unit_var and not cfg.agent.input_encoded_state:
        fail("--encoded_state_unit_var scales xi, so it needs --input_encoded_state")
    if cfg.agent.encoded_state_unit_var:
        from .world.domains import Rect, parse_place
        try:
            _region = parse_place(cfg.place_region)
        except ValueError as exc:
            fail(f"--place_region: {exc}")
        if not isinstance(_region, Rect):
            fail(f"--encoded_state_unit_var computes xi's scale over the "
                 f"training region, so --place_region must be rect:X0,Y0,W,H "
                 f"(got {cfg.place_region!r}, which includes the held-out half)")
    if cfg.agent.grid_code_unit_var:
        # B23: the grid code's scale, by xi's rule over the same region.
        if not cfg.agent.input_grid_code:
            fail("--grid_code_unit_var scales the grid code, so it needs "
                 "--input_grid_code")
        # The grid arm reads the grid code in place of xi and trains no
        # auxiliary head (contract arm grid). D6's grid-aided fallback feeds
        # the code unscaled, without --grid_code_unit_var, and is not refused.
        if cfg.agent.input_encoded_state:
            fail("--grid_code_unit_var is the grid arm, which reads the grid code "
                 "in place of xi; drop --input_encoded_state")
        aux = {k: getattr(cfg.agent, k) for k in
               ("aux_goal_weight", "aux_disp_weight", "aux_visited_weight")
               if float(getattr(cfg.agent, k, 0.0) or 0.0) > 0}
        if aux:
            fail(f"--grid_code_unit_var is the grid arm, which trains no auxiliary "
                 f"loss; got {aux}")
        from .world.domains import Rect, parse_place
        try:
            _region = parse_place(cfg.place_region)
        except ValueError as exc:
            fail(f"--place_region: {exc}")
        if not isinstance(_region, Rect):
            fail(f"--grid_code_unit_var computes the grid code's scale over the "
                 f"training region, so --place_region must be rect:X0,Y0,W,H "
                 f"(got {cfg.place_region!r}, which includes the held-out half)")
    life = [st for st in stages if st.kind == "lifetime"]
    if cfg.lifetime_order != "random" or cfg.lifetime_gate is not None:
        if not life:
            fail("--lifetime_order stream and --lifetime_gate act on lifetime "
                 "stages; the schedule has none")
        unset = [format_schedule([st]) for st in life if st.envs is None]
        if unset:
            fail("--lifetime_order stream and --lifetime_gate read a lifetime "
                 f"stage's envs as its block size and ceiling; give envs= in {unset}")
    if cfg.lifetime_order == "stream":
        bad = [st.envs for st in life if cfg.envs_per_world % st.envs]
        if bad:
            fail(f"--lifetime_order stream cuts --envs_per_world "
                 f"{cfg.envs_per_world} into disjoint blocks of envs; envs={bad[0]} "
                 "does not divide it")
        if max(int(getattr(cfg, "env_repeats", 1) or 1), 1) != 1:
            fail("--lifetime_order stream runs each block of envs once per "
                 "update; --env_repeats must be 1")
    if cfg.lifetime_gate is not None:
        no_k = [format_schedule([st]) for st in life if st.k is None]
        if no_k:
            fail("--lifetime_gate splits revisit success into follow-up and "
                 "return trials by the block order of k= (k trials in the new "
                 f"arena, then one pass); give k= in {no_k}")
        if not 0.0 <= cfg.lifetime_gate <= 1.0:
            fail(f"--lifetime_gate {cfg.lifetime_gate} is a success rate in [0, 1]")
        if cfg.lifetime_gate_window < 1:
            fail("--lifetime_gate_window must be at least 1")
        if not 1 <= cfg.lifetime_gate_start <= min(st.envs for st in life):
            fail(f"--lifetime_gate_start {cfg.lifetime_gate_start} must be between "
                 f"1 and the smallest lifetime stage's envs")
    if cfg.sup_accum_chunks < 1:
        fail("--sup_accum_chunks must be at least 1")
    if cfg.sup_accum_chunks > 1 and not any(st.sup for st in stages):
        fail("--sup_accum_chunks splits the supervised update; the schedule has "
             "no sup=1 stage")
    if cfg.ckpt_every is not None and cfg.ckpt_every < 0:
        fail("--ckpt_every must be 0 (no periodic checkpoints) or positive")
    if cfg.resume_every is not None and cfg.resume_every < 1:
        fail("--resume_every must be at least 1")
    if cfg.ckpt_every == 0 and cfg.resume_every is None:
        fail("--ckpt_every 0 turns off the periodic checkpoints, which also "
             "wrote the resume point; give --resume_every")
    if cfg.exit_before_slurm_end_min is not None and not (
            math.isfinite(cfg.exit_before_slurm_end_min)
            and cfg.exit_before_slurm_end_min > 0):
        fail("--exit_before_slurm_end_min must be a positive number of minutes")
    if cfg.exit_before_slurm_end_min is not None:
        try:
            link.link_end_time()
        except link.LinkEndTimeError as exc:
            fail(str(exc))
    if cfg.stop_at_gate_n is not None:
        if cfg.lifetime_gate is None:
            fail("--stop_at_gate_n reads the curriculum gate; give --lifetime_gate")
        top = max(st.envs for st in life)
        if not cfg.lifetime_gate_start <= cfg.stop_at_gate_n <= top:
            fail(f"--stop_at_gate_n {cfg.stop_at_gate_n} must be between "
                 f"--lifetime_gate_start {cfg.lifetime_gate_start} and the "
                 f"largest lifetime stage's envs ({top})")


def _check_b17(cfg: TrainConfig, stages: list[Stage], fail, typed=(),
               forking: bool = False) -> None:
    """Refuse a meta-training (--meta_inner_config) that cannot run as one
    (analysis/paper_memory/meta.py's check, which also refuses the
    supervised update's flags when ``typed``, the flags given, holds one,
    unless ``forking`` (--load_checkpoint), where the default value resets
    the parent's), and --meta_per_weight_lr or a recurrent-weight penalty
    without it. A fork without a meta-training has already dropped the
    parent's values of these (``META_ONLY_FIELDS``), so only flags given
    reach the refusal. Without --meta_inner_config nothing is imported."""
    if not getattr(cfg, "meta_inner_config", ""):
        if getattr(cfg, "meta_per_weight_lr", False):
            fail("--meta_per_weight_lr needs --meta_inner_config")
        for k in ("meta_whh_end_coef", "meta_whh_start_coef", "meta_whh_sigma_max"):
            if float(getattr(cfg, k, 0.0) or 0.0) != 0.0:
                fail(f"--{k} needs --meta_inner_config")
        if (getattr(cfg, "meta_label_mode", "oracle") or "oracle") != "oracle":
            fail("--meta_label_mode needs --meta_inner_config")
        return
    from analysis.paper_memory.meta import check as meta_check
    meta_check(cfg, stages, fail, typed=typed, forking=forking)


def _check_b16(cfg: TrainConfig, fail) -> None:
    """Refuse a B16 setting that would be silently ignored."""
    budget = getattr(cfg, "stop_at_env_steps", None)
    if budget is None:
        return
    if budget <= 0:
        fail("--stop_at_env_steps must be a positive number of environment steps")
    if budget not in (cfg.ckpt_step_targets or []):
        fail(f"--stop_at_env_steps {step_targets_io.label(budget)} must be one of "
             "--ckpt_step_targets, so the run's last checkpoint is the step-target "
             "checkpoint at its budget; the targets are "
             + (" ".join(step_targets_io.label(t) for t in cfg.ckpt_step_targets)
                if cfg.ckpt_step_targets else "not given"))


# Sentinel defaults for the schedule comparison below. `resolve` overwrites a
# field only where the stage sets one, so a knob that reads back as the sentinel
# is inherited from cfg -- identical on both sides, since a continuation's cfg
# comes from the resume point.
_PROBE = Knobs(lr=-1.0, empty_frac=-1.0, novelty=-1.0, eps=-1.0,
               dist_min=-1, dist_max=-1, emp_dist_min=-1, emp_dist_max=-1)


def _check_schedule_extends(resume_ck: dict, stages: list[Stage],
                            cfg: TrainConfig, fail) -> None:
    """A continuation may lengthen its schedule; it may not rewrite its past.

    Lengthening is the reason to retype `--schedule` at all: a run that hit the
    wall at u320 of 500 is continued by asking for the same 500, and one whose
    schedule turned out too short is continued by asking for more. What must not
    change is any update the first segment already ran, because those updates
    are in the weights already and a schedule disagreeing with them describes a
    run that never happened.

    Compared by *resolved knobs* rather than by stage identity, because the two
    come apart in both directions. `interleave:2` -> `interleave:4` at a flat
    empty_frac changes no past update, and rejecting it would refuse the most
    ordinary continuation there is. But `empty_frac=1.0->0.5` with no explicit
    `anneal=` spans the stage, so the same lengthening rescales the anneal and
    every past update silently moves -- which comparing the stage's *length*
    would catch and comparing its *kind* would not.

    `novelty_anneal` is checked separately: it is keyed off the run total rather
    than off any stage, so lengthening the schedule moves it even when every
    stage resolves identically.
    """
    start_update = int(resume_ck["update"])
    old_schedule = resume_ck["config"].get("schedule")
    if not old_schedule:
        return
    old_stages = parse_schedule(old_schedule)
    new_total, old_total = total_updates(stages), total_updates(old_stages)

    if new_total < start_update:
        fail(f"--continue_from: the resume point is at u{start_update}, but "
             f"--schedule '{format_schedule(stages)}' runs only {new_total} "
             "updates. A continuation cannot be shorter than what has already "
             "run.")

    if cfg.novelty_anneal and new_total != old_total and start_update > 0:
        fail(f"--continue_from: --novelty_anneal scales novelty by "
             f"1-(u-1)/n_updates, so changing the run total from {old_total} to "
             f"{new_total} changes the novelty every one of the {start_update} "
             "updates already run was trained with. Continue at the original "
             "length, or fork with --load_checkpoint.")

    for u in range(1, start_update + 1):
        old_stage, old_local = stage_at(old_stages, u)
        new_stage, new_local = stage_at(stages, u)
        if old_stage.kind != new_stage.kind:
            fail(f"--continue_from: --schedule '{format_schedule(stages)}' puts "
                 f"u{u} in a '{new_stage.kind}' stage, but the run it continues "
                 f"ran it as '{old_stage.kind}' (was '{old_schedule}').")
        if resolve(old_stage, old_local, _PROBE) != resolve(new_stage, new_local,
                                                            _PROBE):
            fail(f"--continue_from: --schedule '{format_schedule(stages)}' "
                 f"changes the knobs u{u} already ran with (was "
                 f"'{old_schedule}'):\n"
                 f"    was {resolve(old_stage, old_local, _PROBE)}\n"
                 f"    now {resolve(new_stage, new_local, _PROBE)}\n"
                 "  A continuation may add updates to the end of a schedule but "
                 "cannot change one that has already run. To train the same "
                 "weights under a different schedule, fork with "
                 "--load_checkpoint.")


if __name__ == "__main__":
    main()
