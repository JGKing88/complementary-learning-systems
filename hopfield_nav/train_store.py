"""Phase B store-head pretrain on a frozen Phase-A trunk.

Loads a V10 (or compatible) navigation-training checkpoint, freezes everything except
the store head, trains the store head with BCE-on-at-goal labels through
detached features. Goals are active so the agent encounters at-goal
cells and gets positive labels.

Usage:
    python -m hopfield_nav.train_store \
        --load_checkpoint $CLS_RUNS/agent_ckpts/navigate_<run>/navigate_u160.pt \
        --encoder_checkpoint encoders/run_20260422_185816/encoder_best.pt \
        --phase_b_updates 50 --eval_every 5 \
        --use_wandb --wandb_project hopfield-nav-phase-b
"""
from __future__ import annotations

import argparse
import os
import sys
from dataclasses import asdict

import numpy as np
import torch

from cls_paths import run_dir, run_name
import run_manifest
from .config import (
    TrainConfig, EnvConfig, VectorHashConfig, HopfieldConfig,
    AgentConfig, PPOConfig, validate_train_config,
)
from .encoder_io import load_encoder, validate_config
from .policy.agent import NavAgent, compute_input_dim
from .rollout.collector import RolloutCollector
from .updates.ppo import ppo_update
from .training.cfg_args import explicit_dests, settle_encoder
from .training.refresh import Cadence
from .training import resume as resume_io
from .training.world_setup import (
    build_field, do_eval, make_hops, set_phase_freeze, setup_run_world,
)
from .evaluation.checkpoint_io import cfg_from_checkpoint


def run_store(
    cfg: TrainConfig,
    agent: NavAgent,
    rw,
    embed_dim: int,
    device: torch.device,
    n_updates: int,
    eval_every: int,
    ckpt_every: int,
    lr: float,
    use_wandb: bool,
    ckpt_world: dict | None = None,
    parent_world: dict | None = None,
    start_update: int = 0,
    resume_state: dict | None = None,
    parent_ckpt: str | None = None,
) -> None:
    """Phase B: trunk + move + value frozen, store head trains on BCE.

    cfg should already have:
      - env.goals_active = True (needed for positive labels)
      - ppo.store_bc_weight = 1.0
      - ppo.bce_detach_trunk = True
      - ppo.bce_pos_weight_cap = 5 (or whatever cap chosen)
      - ppo.ent_coef = 0  (don't push log_std around)
    """
    print(f"\n=== Phase B: store-head pretrain, {n_updates} updates"
          + (f", resuming at u{start_update + 1}" if start_update else "")
          + " ===", flush=True)

    set_phase_freeze(agent, freeze_move=True, freeze_store=False,
                     freeze_value=True, freeze_rnn=True)
    trainable = [p for p in agent.parameters() if p.requires_grad]
    print(f"Trainable params: {sum(p.numel() for p in trainable)} "
          f"(store head only)", flush=True)
    optimizer = torch.optim.Adam(trainable, lr=lr)

    # After the freeze, which is what decides the shape of Adam's state. Phase B
    # freezes everything but the store head, so a continuation whose freeze
    # flags moved would be caught here rather than inside the first step().
    if resume_state is not None:
        resume_io.restore_optimizer(
            optimizer, resume_state["optimizer_state_dict"],
            source=resume_state["_path"])
        print(f"Restored optimizer moments from {resume_state['_path']}",
              flush=True)

    wandb_id = None
    if use_wandb:
        import wandb
        wandb_id = getattr(wandb.run, "id", None)

    worlds, eval_world = rw.worlds, rw.eval_world
    if rw.refresher is not None:
        print(f"Env refresh: {rw.refresher.cadence.describe()} (train envs "
              "only; the validation set is drawn once and held)", flush=True)

    # Per-env empty Hopfield pools (store head fires regardless; the
    # rollout still routes attempted stores into the per-env Hopfield).
    # Refresh-safe: these are empty and index-aligned, and a refresh never
    # changes how many envs a world holds.
    pools = {}
    for w_idx, world in enumerate(worlds):
        pools[w_idx] = make_hops(
            "empty_shared", cfg, world, embed_dim, device, cfg.batch_envs,
        )

    n_envs = cfg.envs_per_world

    # Last thing before the loop: the saved streams stand at the end of an
    # update, so anything drawing between here and the first rollout would put
    # the continuation permanently out of step. See training/resume.py.
    if resume_state is not None:
        resume_io.restore_rng(resume_state.get("rng"))
        resume_io.restore_env_rng(resume_state.get("env_rng"), worlds, eval_world)
        print(f"Restored RNG streams (global, per-env); continuing at "
              f"u{start_update + 1}", flush=True)

    for update in range(start_update + 1, n_updates + 1):
        rw.refresh(update)
        rollouts = []
        for w_idx, world in enumerate(worlds):
            vh = world.field
            collector = RolloutCollector(vh, cfg, embed_dim, device)
            for local_idx, env in enumerate(world.envs):
                env_offset = world.offsets[local_idx]
                hop = pools[w_idx][local_idx]
                rollout = collector.collect_rollout(
                    env, agent, hop, allow_store=False,
                    h_rnn=None, env_offset=env_offset,
                    update_idx=update, aux_scale=1.0, epsilon_now=0.0,
                )
                rollouts.append(rollout)

        agent.train()
        losses = ppo_update(agent, rollouts, cfg.ppo, optimizer, aux_scale=1.0)

        mean_r = sum(r.rewards.sum().item() for r in rollouts) / max(
            sum(r.rewards.numel() for r in rollouts), 1)

        if use_wandb:
            import wandb
            log = {f"train/{k}": v for k, v in losses.items()}
            log["train/mean_reward"] = mean_r
            log["phase_name"] = "Phase B"
            wandb.log(log)

        if update == 1 or update % 5 == 0:
            print(f"  u{update}: mean_r={mean_r:.4f} | "
                  + " ".join(f"{k}={v:.3f}" for k, v in losses.items()),
                  flush=True)

        if eval_world is not None and update % max(eval_every, 1) == 0:
            do_eval(cfg, agent, eval_world, device,
                    f"store_u{update}", use_wandb,
                    max_steps=cfg.steps_per_rollout)

        # Separate cadence -- see the same block in train_navigate for why.
        if update % max(ckpt_every, 1) == 0:
            os.makedirs(cfg.save_dir, exist_ok=True)
            if rw.refresher is not None:
                ckpt_world = rw.record()
            torch.save({
                "agent_state_dict": agent.state_dict(),
                "config": asdict(cfg),
                "update": update,
                "world_spec": ckpt_world,
                "parent_world_spec": parent_world,
            }, os.path.join(cfg.save_dir, f"store_u{update}.pt"))
            run_manifest.record_checkpoint(
                cfg.save_dir, f"store_u{update}.pt", update)
            # The rolling continuation point, beside the fork point rather than
            # inside it -- see training/resume.py.
            resume_io.save(cfg.save_dir, kind="store", agent=agent,
                           optimizer=optimizer, update=update,
                           config=asdict(cfg), world_spec=ckpt_world,
                           extra={"parent": parent_ckpt,
                                  "wandb_id": wandb_id,
                                  "parent_world_spec": parent_world,
                                  "env_rng": resume_io.env_rng_states(
                                      worlds, eval_world)})

    do_eval(cfg, agent, eval_world, device, "after_store", use_wandb,
            max_steps=cfg.steps_per_rollout)


def train_store(args) -> None:
    def _die(msg):                    # no parser in scope; same exit either way
        raise SystemExit(f"  ERROR [train_store]: {msg}")

    resume_ck = None
    if getattr(args, "continue_from", None):
        # A continuation takes its whole config from the resume point, Phase B
        # overrides included -- they were already applied when it was written,
        # and re-deriving them from `args` here would let a retyped
        # --bce_pos_weight_cap change an objective the run has already trained
        # under. The device too, unless --device was typed: the argument's
        # default (cuda) would otherwise override the run's own on a GPU node,
        # as train_navigate and train.py already avoid.
        print(f"Continuing Phase B from {args.continue_from}", flush=True)
        resume_ck = resume_io.load(args.continue_from, "cpu", kind="store")
        resume_ck["_path"] = args.continue_from
        cfg = cfg_from_checkpoint(resume_ck["config"])
        if "device" in getattr(args, "_explicit", ()):
            cfg.device = args.device
        device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
        ck = None
    else:
        device = torch.device(args.device if torch.cuda.is_available() else "cpu")
        # Load Phase A checkpoint and reconstruct its config.
        print(f"Loading Phase A checkpoint: {args.load_checkpoint}", flush=True)
        ck = torch.load(args.load_checkpoint, map_location=device,
                        weights_only=False)
        cfg = cfg_from_checkpoint(ck["config"])

        # Phase B overrides on top of Phase A's cfg.
        cfg.env.goals_active = True               # need at-goal labels
        cfg.ppo.store_bc_weight = 1.0
        cfg.ppo.bce_detach_trunk = True
        cfg.ppo.bce_pos_weight_cap = args.bce_pos_weight_cap
        cfg.ppo.ent_coef = 0.0
        # Only when typed: an unconditional assignment would write None over the
        # parent's, which is the whole failure `settle_encoder` exists to name.
        if args.encoder_checkpoint:
            cfg.encoder_checkpoint = args.encoder_checkpoint
        cfg.seed = args.seed
        cfg.device = args.device
        cfg.use_wandb = args.use_wandb
        cfg.wandb_project = args.wandb_project
        cfg.eval_every = args.eval_every
        cfg.ckpt_every = args.ckpt_every
        if args.steps_per_rollout is not None:
            cfg.steps_per_rollout = args.steps_per_rollout
        # Recorded on cfg, not just held in `args`: it is what a continuation
        # reads back to know how long the run it is continuing was meant to be.
        cfg.n_updates = args.phase_b_updates
        # Not inherited from the Phase A checkpoint: that field holds where
        # Phase A wrote, and reusing it would have Phase B overwrite its parent.
        cfg.save_dir = args.save_dir

        settle_encoder(cfg, ck["config"], _die)

    validate_train_config(cfg)
    # The parent's config comes with whatever refresh cadence Phase A used. Its
    # loop never applied it, so an inherited cadence was silently dropped;
    # resolving it here means it is either honoured or refused, and refused
    # before the encoder loads and the scaffold builds.
    cadence = Cadence.from_config(cfg)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    rng = np.random.RandomState(cfg.seed)

    encoder, enc_cfg, encoder_gain = load_encoder(
        cfg.encoder_checkpoint, str(device), cfg.encoder_gain)
    embed_dim = enc_cfg.out_dim
    validate_config(enc_cfg, cfg.vectorhash.lambdas, encoder_gain, cfg.fwhm_ratio)
    cfg.encoder_gain = encoder_gain
    if cfg.hopfield.beta is None:
        cfg.hopfield.beta = float(encoder_gain)

    # Both train and eval worlds use goals_active=True for Phase B.
    # One scaffold field for the whole run. It is a pure function of
    # (lambdas, Npos, fwhm_ratio, encoder), so the per-world copies this used
    # to build were bit-identical -- and 12 GB each at Npos=1716.
    field = build_field(cfg, encoder)
    encoder_ident = run_manifest.encoder_identity(
        cfg.encoder_checkpoint, enc_cfg, encoder_gain)
    # Phase B draws its own envs, from its own --seed. It is a continuation of
    # the agent, not of the world -- see `record_parent_world`, which copies the
    # parent's record next to this one so the difference is on the record rather
    # than left to be discovered by whoever plots the two eval curves together.
    # A continuation is the same Phase B run, so its world is drawn against the
    # *original* Phase A parent rather than against the resume point.
    start_update = int(resume_ck["update"]) if resume_ck is not None else 0
    parent_ckpt = (resume_ck.get("parent") if resume_ck is not None
                   else args.load_checkpoint)
    if resume_ck is None:
        n_updates = args.phase_b_updates
    else:
        # The originally-planned length, unless --phase_b_updates was retyped to
        # lengthen it -- the one knob a Phase B continuation may move, and the
        # reason it is on the allow-list in `main`.
        n_updates = int(resume_ck["config"].get("n_updates")
                        or args.phase_b_updates)
        if "phase_b_updates" in getattr(args, "_explicit", ()):
            if args.phase_b_updates < start_update:
                _die(f"--continue_from: the resume point is at u{start_update}, "
                     f"so --phase_b_updates {args.phase_b_updates} is already "
                     "behind it. A continuation cannot be shorter than what "
                     "has run.")
            n_updates = args.phase_b_updates
        cfg.n_updates = n_updates

    rw = setup_run_world(cfg, encoder, embed_dim, rng, field,
                         cadence=cadence, n_updates=n_updates,
                         encoder_ident=encoder_ident, where="train_store",
                         parent_ckpt=parent_ckpt)

    # The worlds are as of update 1; walk them to where the interruption was.
    if resume_ck is not None and rw.refresher is not None:
        ticks = rw.refresher.fast_forward(start_update)
        print(f"Refresher fast-forwarded through u{start_update}: "
              f"{ticks} tick(s) replayed", flush=True)

    input_dim = compute_input_dim(cfg.agent, embed_dim, cfg.env.observation_size)
    print(f"Agent input_dim={input_dim}", flush=True)
    agent = NavAgent(cfg.agent, input_dim).to(device)
    if resume_ck is not None:
        agent.load_state_dict(resume_ck["agent_state_dict"])
        print(f"Continuing from u{start_update}", flush=True)
    else:
        agent.load_state_dict(ck["agent_state_dict"])
        print(f"Loaded agent state from {args.load_checkpoint}", flush=True)

    if cfg.use_wandb:
        import wandb
        wandb_id = resume_ck.get("wandb_id") if resume_ck is not None else None
        wandb.init(project=cfg.wandb_project, config={
            **asdict(cfg),
            "phase_b_updates": n_updates,
            "phase_b_lr": args.phase_b_lr,
            "load_checkpoint": parent_ckpt,
        }, **({"id": wandb_id, "resume": "allow"} if wandb_id else {}))

    if cfg.save_dir is None:
        sub = run_name(*((wandb.run.name, wandb.run.id) if cfg.use_wandb else ()))
        cfg.save_dir = str(run_dir("store", sub))
    else:
        sub = os.path.basename(str(cfg.save_dir).rstrip("/"))

    if resume_ck is not None:
        run_manifest.resume(
            cfg.save_dir, update=start_update, config=asdict(cfg),
            wandb_run=wandb.run if cfg.use_wandb else None)
    else:
        run_manifest.begin(
            cfg.save_dir, kind="store", name=sub, config=asdict(cfg),
            encoder=encoder_ident,
            parent=args.load_checkpoint,
            wandb_run=wandb.run if cfg.use_wandb else None,
        )

    # Both worlds on the record: this run's, and a verbatim copy of the one the
    # agent was trained on before it got here.
    ckpt_world = rw.record()
    parent_world = rw.parent_world

    run_store(
        cfg, agent, rw, embed_dim, device,
        n_updates=n_updates,
        eval_every=cfg.eval_every,
        ckpt_every=(cfg.ckpt_every if cfg.ckpt_every is not None
                    else cfg.eval_every),
        lr=args.phase_b_lr,
        use_wandb=cfg.use_wandb,
        ckpt_world=ckpt_world, parent_world=parent_world,
        start_update=start_update, resume_state=resume_ck,
        parent_ckpt=parent_ckpt,
    )
    if rw.refresher is not None:
        ckpt_world = rw.record()

    os.makedirs(cfg.save_dir, exist_ok=True)
    torch.save({
        "agent_state_dict": agent.state_dict(),
        "config": asdict(cfg),
        "world_spec": ckpt_world,
        "parent_world_spec": parent_world,
    }, os.path.join(cfg.save_dir, "store_final.pt"))
    run_manifest.record_checkpoint(cfg.save_dir, "store_final.pt")
    run_manifest.finish(cfg.save_dir)
    print(f"\nDone. Saved to {cfg.save_dir}/store_final.pt", flush=True)

    if cfg.use_wandb:
        import wandb
        wandb.finish()


def main():
    p = argparse.ArgumentParser(description="Phase-B-only store-head pretrain")
    # Not `required=True` any more: --continue_from supplies the agent instead,
    # and requiring both would make a continuation restate the Phase A parent it
    # already carries. Exactly one is required, checked below.
    p.add_argument("--load_checkpoint", default=None,
                   help="FORK: Phase A checkpoint to start Phase B from. Adam's "
                        "moments are not inherited (Phase A never writes any).")
    p.add_argument("--continue_from", default=None,
                   help="CONTINUE an interrupted Phase B run from its "
                        f"{resume_io.RESUME_FILE} (pass the file or its run "
                        "directory). "
                        "Optimizer moments, RNG streams and the update counter "
                        "come back, and output continues into the same "
                        "--save_dir. Config comes from the resume point, so the "
                        "Phase B knobs are not re-read from the command line.")
    p.add_argument("--encoder_checkpoint", default=None,
                   help="Optional: --load_checkpoint is required here, so the "
                        "parent's config always names one and this is pure "
                        "restatement. Pass it only to deliberately swap "
                        "encoders, which warns.")
    p.add_argument("--phase_b_updates", type=int, default=50)
    p.add_argument("--phase_b_lr", type=float, default=3e-4)
    p.add_argument("--bce_pos_weight_cap", type=float, default=5.0,
                   help="Cap for BCE pos_weight (0 disables cap; raw "
                        "n_neg/n_pos used). V3 used raw ≈19 which drove "
                        "fire@off to 0.31-0.68. Cap at 5.")
    p.add_argument("--steps_per_rollout", type=int, default=None,
                   help="Override checkpoint's steps_per_rollout if needed")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--eval_every", type=int, default=5)
    p.add_argument("--ckpt_every", type=int, default=None,
                   help="Checkpoint cadence, in updates. Default: follow "
                        "--eval_every. See train_navigate for why they "
                        "are separate.")
    p.add_argument("--save_dir", type=str, default=None,
                   help="Checkpoint directory. Default: "
                        "<CLS_RUNS>/agent_ckpts/store_<wandb run name "
                        "or timestamp>.")
    p.add_argument("--use_wandb", action="store_true")
    p.add_argument("--wandb_project", type=str, default="hopfield-nav-phase-b")
    args = p.parse_args()

    if bool(args.load_checkpoint) == bool(args.continue_from):
        p.error("pass exactly one of --load_checkpoint (fork a new Phase B run "
                "from a Phase A checkpoint) or --continue_from (pick an "
                "interrupted Phase B run back up). They are different "
                "operations; see hopfield_nav/training/resume.py.")

    # Which flags were actually typed, as against left at their defaults. A
    # continuation's config comes from the resume point, so anything else typed
    # would be silently discarded -- which is the failure mode this whole change
    # exists to remove, not one to reintroduce here.
    args._explicit = explicit_dests(p, sys.argv[1:])
    if args.continue_from:
        resume_io.reject_overrides(
            args._explicit,
            allowed={"continue_from", "device", "phase_b_updates"},
            flag="--continue_from")

    train_store(args)


if __name__ == "__main__":
    main()
