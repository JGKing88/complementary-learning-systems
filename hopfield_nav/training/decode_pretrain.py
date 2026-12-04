"""Decode pretraining for the in-context agent's aided arm (B15).

Paper memory plan section 2.5 ("Aided arm"), runbook D6 and section 4.4. The
aided arm is the in-context agent given storage supervision: first a
single-arena synthetic pretraining of its decode with a displacement head
(stage 1 of GRID_MLP_NAV_PLAN section 7.6, the recipe that worked before),
then the main arm's DAgger lifetimes with the auxiliary goal-vector loss
(``--aux_disp_weight``). This module is the first stage.

A ``train_navigate`` run with ``--decode_pretrain_steps N`` and the lifetimes
stage's own flags builds the agent the lifetimes stage builds from those
flags (same channels, widths and xi placement, xi's unit-variance scale from
the same training region), trains it for N Adam steps on synthetic sequences,
and writes a zero-update ``navigate_final.pt`` (update 0, 0 env steps). The
lifetimes stage forks that file with ``--load_checkpoint``, which loads every
tensor strictly. It runs no update of its schedule.

The sequences (``training/synth_decode.py``) feed the agent's real input
layout: the current and previous reward, the previous action and
displacement, and xi at the agent's cell from the scaffold's own table (raw,
as the collector feeds it; the agent applies its scale). Views are zero, as
in 7.6, and the trunk's input columns for the view are zeroed when the run
ends, so the lifetimes start out ignoring the view instead of reading it
through weights that never trained. A sequence is one 20 x 20 arena: noisy
pursuit of a goal (heading noise 30 to 120 degrees per sequence), a teleport
to a random cell at each touch with the previous displacement zeroed, a new
visit every ``--decode_pretrain_visit`` steps with the state carried, and
moves of a length uniform over the env's step range. From the first touch on,
the displacement head must output the vector to the goal (in tens of cells)
at every step; the loss is its squared error on those steps. Only the trunk
(and the head MLP, if any) and the displacement head receive gradients.

Arenas lie in the run's training region (``--place_region``, a rect), clear
by the generator's margin of the run's validation arenas, with goals on the
run's training goal cells; ``--decode_pretrain_exclude_streams`` adds other
streams' validation arenas and goal cells, for one pretraining shared by
several seeds. Nothing is drawn from the held-out half, where the test sets
lie. The run's ``world.json`` records an empty used union: it trained on no
arena.

Evaluation every ``--decode_pretrain_eval_every`` steps uses one fixed batch
of fresh synthetic sequences (its own generator, the same batch every time):
on every step after a find and on the step right after a teleport, which only
the position codes can answer (7.6 scores both): R squared, the mean squared
error in cells squared, and the mean and median direction error in degrees on
targets at least 2 cells away.

A long pretraining runs as chained Slurm links like the lifetimes do: a
resume point every ``--decode_pretrain_resume_every`` steps and before a link
ends (``--exit_before_slurm_end_min``), continued with ``--continue_from``.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict

import numpy as np
import torch

import run_manifest

from ..config import TrainConfig
from ..memory import backend as memory_backend
from ..policy import channels
from ..policy.action_head import action_bounds_from
from ..world.arena_stream import meta_path
from . import inweights, link
from . import resume as resume_io
from .synth_decode import Synth
from .world_setup import SYNTHETIC_DOMAIN_KEY

CFG_FIELDS = {
    "decode_pretrain_steps": ("decode_pretrain_steps",),
    "decode_pretrain_batch": ("decode_pretrain_batch",),
    "decode_pretrain_seq": ("decode_pretrain_seq",),
    "decode_pretrain_visit": ("decode_pretrain_visit",),
    "decode_pretrain_lr": ("decode_pretrain_lr",),
    "decode_pretrain_eval_every": ("decode_pretrain_eval_every",),
    "decode_pretrain_resume_every": ("decode_pretrain_resume_every",),
    "decode_pretrain_exclude_streams": ("decode_pretrain_exclude_streams",),
}
# The values the knobs take when no pretraining runs: TrainConfig's defaults.
DEFAULTS = {k: getattr(TrainConfig(), k) for k in CFG_FIELDS}
# The checkpoint key holding the pretraining's record, and the resume point's
# key holding its state.
RECORD_KEY = "decode_pretrain"
STATE_KEY = "decode_pretrain_state"
SUMMARY_NAME = "decode_pretrain.json"
# The recipe's fixed values (GRID_MLP_NAV_PLAN 7.6, analysis/idea3/pretrain_decode.py).
GRAD_CLIP = 1.0
NOISE_DEG = (30.0, 120.0)
# The eval batch's generator seed is the run seed plus this.
EVAL_SEED_OFFSET = 1_000_003


def active(cfg) -> bool:
    """True for a decode pretraining run."""
    return int(getattr(cfg, "decode_pretrain_steps", 0) or 0) > 0


def disp_target_is_goal_vector(cfg, stages) -> bool:
    """True when every displacement-head loss of this run reads the vector to
    the goal, not the grid-code columns of the input.

    The supervised update (``updates/sup.py``) fits the head to the
    collector's ``goal_disp``, the goal's position minus the agent's, and
    decode pretraining fits it to the synthetic goal vector; neither reads an
    input column, so neither needs the grid code. PPO's auxiliary loss works
    its target out from the grid code as the last input columns
    (``updates/ppo.py``), so one PPO stage makes this False."""
    return (memory_backend.is_none(cfg) and bool(stages)
            and all(st.sup for st in stages))


def add_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("paper memory B15: the aided arm's decode pretraining")
    g.add_argument("--decode_pretrain_steps", type=int, default=None,
                   help="Make this run the aided arm's decode pretraining "
                        "(training/decode_pretrain.py): this many Adam steps on "
                        "synthetic single-arena sequences that train the trunk and "
                        "the displacement head (--aux_disp_weight > 0) to output "
                        "the vector to the goal from xi or the grid code, then a "
                        "zero-update navigate_final.pt for the lifetimes stage to "
                        "fork. Give it the lifetimes stage's own flags. 0 = off.")
    g.add_argument("--decode_pretrain_batch", type=int, default=None,
                   help="Sequences per Adam step (default 256).")
    g.add_argument("--decode_pretrain_seq", type=int, default=None,
                   help="Steps per sequence (default 400).")
    g.add_argument("--decode_pretrain_visit", type=int, default=None,
                   help="A new visit (random cell, previous step zeroed, state "
                        "carried) every this many steps (default 200).")
    g.add_argument("--decode_pretrain_lr", type=float, default=None,
                   help="Adam's learning rate (default 1e-3, the 7.6 recipe's).")
    g.add_argument("--decode_pretrain_eval_every", type=int, default=None,
                   help="Evaluate the decode every this many steps (default 500).")
    g.add_argument("--decode_pretrain_resume_every", type=int, default=None,
                   help="Write the resume point every this many steps "
                        "(default 1000).")
    g.add_argument("--decode_pretrain_exclude_streams", nargs="+", default=None,
                   metavar="STREAM",
                   help="Stream files whose validation arenas and validation goal "
                        "cells the synthetic arenas also keep clear of, besides "
                        "this run's own split (one pretraining shared by several "
                        "seeds' lifetimes).")


def check(cfg, stages, fail, *, load_checkpoint=None, typed=(),
          continuing: bool = False) -> None:
    """Refuse decode pretraining settings that would be ignored or cannot run;
    on a fork, return inherited ones to their defaults."""
    off = [k for k, d in DEFAULTS.items() if getattr(cfg, k) != d]
    if load_checkpoint is not None:
        here = [k for k in off if k in typed]
        if here:
            fail(", ".join(f"--{k}" for k in here) + " start a fresh decode "
                 "pretraining run; a --load_checkpoint fork trains its schedule "
                 "from the parent's weights")
        if off:
            # Inherited from a decode pretraining parent: the fork trains.
            print("  (the parent was a decode pretraining run; this fork trains "
                  "its schedule, so " + ", ".join(f"--{k}" for k in off)
                  + " return to their defaults)", flush=True)
            for k in off:
                setattr(cfg, k, DEFAULTS[k])
        return
    if not active(cfg):
        if off:
            fail(", ".join(f"--{k}" for k in off) + " act only with "
                 "--decode_pretrain_steps above 0")
        return
    a = cfg.agent
    if not memory_backend.is_none(cfg):
        fail("--decode_pretrain_steps trains the in-context agent, which has no "
             "memory module (--memory_backend none)")
    if a.aux_disp_weight <= 0:
        fail("--decode_pretrain_steps trains the displacement head, which exists "
             "only with --aux_disp_weight > 0")
    if not (a.input_encoded_state or a.input_grid_code):
        fail("--decode_pretrain_steps teaches the decode from a position code; "
             "give --input_encoded_state (xi) or --input_grid_code")
    if cfg.warm_start_controller:
        fail("--decode_pretrain_steps and --warm_start_controller are two "
             "different starts; pass one")
    if cfg.ckpt_step_targets or cfg.stop_at_last_step_target:
        fail("--decode_pretrain_steps ends the run before its first update, so "
             "--ckpt_step_targets and --stop_at_last_step_target would never act; "
             "leave them off (the lifetimes stage takes them)")
    if not cfg.env_generator:
        fail("--decode_pretrain_steps reads the training region and the "
             "validation split from the generator; give --env_generator")
    from ..world.domains import Rect, parse_place
    try:
        region = parse_place(cfg.place_region)
    except ValueError as exc:
        fail(f"--place_region: {exc}")
        return
    if not isinstance(region, Rect):
        fail(f"--decode_pretrain_steps keeps its arenas in the training region, "
             f"so --place_region must be rect:X0,Y0,W,H (got {cfg.place_region!r})")
    for k in ("decode_pretrain_batch", "decode_pretrain_seq",
              "decode_pretrain_visit", "decode_pretrain_eval_every",
              "decode_pretrain_resume_every"):
        if int(getattr(cfg, k)) < 1:
            fail(f"--{k} must be at least 1")
    if not (math.isfinite(cfg.decode_pretrain_lr) and cfg.decode_pretrain_lr > 0):
        fail("--decode_pretrain_lr must be a positive number")
    for path in cfg.decode_pretrain_exclude_streams:
        try:
            meta = _stream_meta(path)
        except (OSError, ValueError, KeyError) as exc:
            fail(f"--decode_pretrain_exclude_streams {path}: {exc}")
            continue
        gen = meta.get("generator", {})
        if gen.get("place_region") not in (None, cfg.place_region):
            fail(f"--decode_pretrain_exclude_streams {path}: its place region "
                 f"{gen.get('place_region')!r} is not this run's {cfg.place_region!r}")
        if gen.get("env.size") not in (None, int(cfg.env.size)):
            fail(f"--decode_pretrain_exclude_streams {path}: its arena size "
                 f"{gen.get('env.size')} is not this run's {cfg.env.size}")


def note_parent(cfg, parent_ck: dict, path: str) -> bool:
    """On every fork: say in this run's config which decode pretraining it
    loaded. A parent that is a decode pretraining run is named by the file
    the path resolves to (symlinks followed, as the results store judges a
    parent_checkpoint) and that file's sha256. Any other parent clears both
    fields, whatever its own config inherited: a run forked from trained
    aided weights did not start from the pretraining its parent names, and
    the contract and the store read these fields as what this run loaded.
    Returns whether the parent is a decode pretraining run; train_navigate
    then checks a store-recorded parent."""
    if RECORD_KEY not in parent_ck:
        old = cfg.decode_pretrain_parent
        cfg.decode_pretrain_parent = None
        cfg.decode_pretrain_parent_sha256 = None
        if old is not None:
            print(f"  the parent {os.path.realpath(path)} is not a decode "
                  f"pretraining, so decode_pretrain_parent is cleared (the "
                  f"parent's config named {old})", flush=True)
        return False
    real = os.path.realpath(path)
    cfg.decode_pretrain_parent = real
    cfg.decode_pretrain_parent_sha256 = inweights.file_sha256(real)
    print(f"  forking the decode pretraining {cfg.decode_pretrain_parent} "
          f"(sha256 {cfg.decode_pretrain_parent_sha256[:12]}...)", flush=True)
    return True


def _stream_meta(path: str) -> dict:
    """A stream's sidecar, which holds its validation arenas and goal cells."""
    mp = meta_path(path)
    if not os.path.exists(mp):
        raise ValueError(f"no sidecar at {mp}")
    with open(mp) as f:
        meta = json.load(f)
    for k in ("goal_cells_val", "base_val"):
        if k not in meta:
            raise KeyError(f"{mp} has no {k!r}")
    return meta


def exclusions(cfg, split) -> dict:
    """Where synthetic arenas and goals may go: the training region's offset
    bounds, the goal cells, and the validation arenas to keep clear of."""
    size = int(cfg.env.size)
    bounds = tuple(int(v) for v in split.domains.place.bounds(size, int(split.Npos)))
    goal_val = {tuple(int(c) for c in g) for g in split.goal_cells_val}
    avoid = {((int(v.offset[0]), int(v.offset[1])), int(v.size)) for v in split.base_val}
    sources = ["this run's split"]
    for path in cfg.decode_pretrain_exclude_streams:
        meta = _stream_meta(path)
        goal_val |= {(int(c[0]), int(c[1])) for c in meta["goal_cells_val"]}
        avoid |= {((int(b["offset"][0]), int(b["offset"][1])), int(b["size"]))
                  for b in meta["base_val"]}
        sources.append(os.path.abspath(path))
    region = set(split.domains.goal.cells(size))
    cells = sorted(region - goal_val)
    if not cells:
        raise ValueError("no goal cells left once every validation goal cell "
                         "is held out")
    return {"place_bounds": bounds, "goal_cells": cells,
            "goal_cells_excluded": sorted(region & goal_val),
            "avoid": sorted(avoid), "margin": int(split.margin),
            "period": int(split.period), "sources": sources}


def xi_table(field, bounds, size: int, device):
    """The raw xi of every cell an arena with an offset in ``bounds`` can
    reach, as a tensor on ``device``, and the table's origin."""
    x_lo, y_lo, x_hi, y_hi = bounds
    npos = int(field.Npos)
    block = field.encoded_Phi[x_lo:min(x_hi + size, npos), y_lo:min(y_hi + size, npos)]
    return (torch.from_numpy(np.ascontiguousarray(block, dtype=np.float32)).to(device),
            (int(x_lo), int(y_lo)))


def build_synth(cfg, field, split, device) -> tuple[Synth, dict]:
    """The synthetic sequences for this run's agent, and what bounds them."""
    ex = exclusions(cfg, split)
    size = int(cfg.env.size)
    xi = (xi_table(field, ex["place_bounds"], size, device)
          if cfg.agent.input_encoded_state else None)
    lo, hi = action_bounds_from(cfg.env)
    synth = Synth(cfg, device, size=size, visit=int(cfg.decode_pretrain_visit), xi=xi,
                  place_bounds=ex["place_bounds"], goal_cells=ex["goal_cells"],
                  avoid=ex["avoid"], margin=ex["margin"], period=ex["period"],
                  speed=(float(lo), float(hi)))
    ex["speed_range"] = [float(lo), float(hi)]
    ex["xi"] = (None if xi is None else
                {"origin": list(xi[1]), "shape": [int(n) for n in xi[0].shape]})
    return synth, ex


def synthetic_domain(cfg, ex: dict) -> dict:
    """What ``world.json`` records of the pretraining's synthetic world.

    ``xi_cells`` is the half-open cell rectangle whose code the sequences
    could read: every arena offset in ``place_bounds`` (inclusive) plus the
    arena size, clipped to the scaffold. Arenas keep ``margin`` cells clear
    of the ``avoid`` validation arenas, so those cells are the only ones in
    the rectangle the decode never read."""
    size = int(cfg.env.size)
    x_lo, y_lo, x_hi, y_hi = (int(v) for v in ex["place_bounds"])
    if ex.get("xi") is not None:
        (x0, y0), (nx, ny) = ex["xi"]["origin"], ex["xi"]["shape"][:2]
        cells = {"x": [int(x0), int(x0) + int(nx)], "y": [int(y0), int(y0) + int(ny)]}
    else:
        cells = {"x": [x_lo, x_hi + size], "y": [y_lo, y_hi + size]}
    return {
        "kind": "synthetic sequences (B15 decode pretraining)",
        "run": os.path.realpath(str(cfg.save_dir)),
        "code": "xi" if cfg.agent.input_encoded_state else "grid",
        "place_bounds": [x_lo, y_lo, x_hi, y_hi],
        "arena_size": size,
        "xi_cells": cells,
        "avoid": [[int(o[0]), int(o[1]), int(s)] for o, s in ex["avoid"]],
        "margin": int(ex["margin"]),
        "period": int(ex["period"]),
        "goal_cells": len(ex["goal_cells"]),
        "goal_cells_excluded": [list(c) for c in ex["goal_cells_excluded"]],
        "sources": list(ex["sources"]),
        "steps": int(cfg.decode_pretrain_steps),
        "batch": int(cfg.decode_pretrain_batch),
        "seq": int(cfg.decode_pretrain_seq),
        "visit": int(cfg.decode_pretrain_visit),
    }


def evaluate(agent, synth: Synth, B: int, T: int, seed: int) -> dict:
    """The decode on one fixed batch of fresh sequences (``seed`` fixes it).

    ``all``: every step after a find. ``first_step``: the step right after a
    teleport, where the previous displacement is zero, so only the position
    codes can answer. R squared and the mean squared error in cells squared
    over all such steps; the direction error in degrees on targets at least 2
    cells away."""
    gen = torch.Generator(device=synth.device)
    gen.manual_seed(int(seed) + EVAL_SEED_OFFSET)
    was_training = agent.training
    agent.eval()
    with torch.no_grad():
        obs, tgt, msk, fst = synth.batch(B, T, *NOISE_DEG, generator=gen)
        _, _, _, _, feats = agent(obs, return_features=True)
        pred = agent.goal_disp_head(feats)
    agent.train(was_training)
    out = {}
    for name, m in (("all", msk > 0), ("first_step", fst > 0)):
        y, p = tgt[m] * 10, pred[m] * 10
        if y.shape[0] == 0:
            out[name] = {"n": 0}
            continue
        se = ((p - y) ** 2).sum(-1)
        r2 = 1 - se.sum() / ((y - y.mean(0)) ** 2).sum().clamp_min(1e-12)
        far = y.norm(dim=-1) >= 2
        ang = torch.atan2(p[far, 1], p[far, 0]) - torch.atan2(y[far, 1], y[far, 0])
        err = (torch.remainder(ang + math.pi, 2 * math.pi) - math.pi).abs() * 180 / math.pi
        out[name] = {"r2": float(r2), "mse_cells2": float(se.mean()),
                     "dir_err_deg": float(err.mean()) if err.numel() else float("nan"),
                     "dir_err_median_deg": (float(err.median()) if err.numel()
                                            else float("nan")),
                     "n": int(m.sum()), "n_far": int(far.sum())}
    return out


def view_columns(specs) -> tuple[int, int] | None:
    """The trunk input columns of the view, from the layout."""
    o = 0
    for s in specs:
        if s.name == "sensory":
            return o, o + s.width
        o += s.width
    return None


def zero_view_columns(agent, specs) -> tuple[int, int] | None:
    """Zero the trunk's first-layer input weights on the view's columns, as
    the 7.6 recipe does at save: the views were zero in every synthetic
    sequence, so those weights never trained. Returns the columns."""
    cols = view_columns(specs)
    if cols is not None:
        with torch.no_grad():
            agent.rnn.weight_ih_l0[:, cols[0]:cols[1]] = 0.0
    return cols


def _describe_eval(ev: dict) -> str:
    def one(k):
        e = ev[k]
        if not e.get("n"):
            return f"{k}: none"
        return (f"{k} r2 {e['r2']:.3f} mse {e['mse_cells2']:.3f} dir "
                f"{e['dir_err_deg']:.1f} deg (median {e['dir_err_median_deg']:.1f})")
    return " | ".join(one(k) for k in ("all", "first_step"))


def run(cfg, agent, field, split, device, *, record_world, refresher,
        resume_ck: dict | None = None, beat=None,
        world_extra: dict | None = None) -> dict:
    """The pretraining. Returns ``{"status": "link"}`` when a Slurm link ends
    before the last step, else ``{"status": "done", "path": ...}``.

    ``beat``, if given, is called after every Adam step with the step number
    (train_navigate passes the results store's heartbeat under
    ``--pm_run_dir``); the caller records the final checkpoint and ends the
    store run from the returned status.

    ``world_extra`` (the run world's ``extra``) gets the synthetic domain
    under ``SYNTHETIC_DOMAIN_KEY`` before ``world.json`` is written."""
    t_start = time.time()
    synth, ex = build_synth(cfg, field, split, device)
    # It trains on no arena, so its record names none (a fork's parent union);
    # the diagnostics name the synthetic domain instead, which a fork carries.
    split.used = {}
    if world_extra is not None:
        world_extra[SYNTHETIC_DOMAIN_KEY] = synthetic_domain(cfg, ex)
    world_spec = record_world()
    D = sum(s.width for s in synth.specs)
    if D != agent.rnn.input_size:
        raise ValueError(f"the synthetic input is {D} wide but the agent's trunk "
                         f"reads {agent.rnn.input_size}")
    if agent.goal_disp_head is None:
        raise ValueError("the agent has no displacement head (aux_disp_weight 0)")
    N, B, T = (int(cfg.decode_pretrain_steps), int(cfg.decode_pretrain_batch),
               int(cfg.decode_pretrain_seq))
    every, res_every = int(cfg.decode_pretrain_eval_every), int(cfg.decode_pretrain_resume_every)
    opt = torch.optim.Adam(agent.parameters(), lr=float(cfg.decode_pretrain_lr))
    gen = torch.Generator(device=device)
    gen.manual_seed(int(cfg.seed))
    step, history = 0, []
    if resume_ck is not None:
        st = resume_ck.get(STATE_KEY)
        if st is None:
            raise SystemExit(f"--continue_from {resume_ck.get('_path')}: the resume "
                             "point is not a decode pretraining run's")
        resume_io.restore_optimizer(opt, resume_ck["optimizer_state_dict"],
                                    source=str(resume_ck.get("_path")))
        gen.set_state(st["generator"].cpu().to(torch.uint8))
        resume_io.restore_rng(resume_ck.get("rng"))
        step, history = int(st["step"]), list(st["history"])
        print(f"Decode pretraining continues after step {step} of {N}", flush=True)
    print(f"Decode pretraining: {N} steps of {B} sequences x {T} steps, lr "
          f"{cfg.decode_pretrain_lr:g}, a visit every {cfg.decode_pretrain_visit} "
          f"steps, layout {channels.describe(synth.specs)}; arenas at offsets "
          f"{ex['place_bounds']} clear of {len(ex['avoid'])} validation arena(s) "
          f"by {ex['margin']}, goals on {len(ex['goal_cells'])} cells "
          f"({len(ex['goal_cells_excluded'])} held out), moves of "
          f"{ex['speed_range'][0]:g} to {ex['speed_range'][1]:g} cells; sources "
          f"{ex['sources']}", flush=True)

    link_end = link_margin_s = None
    if getattr(cfg, "exit_before_slurm_end_min", None) is not None:
        link_margin_s = 60.0 * float(cfg.exit_before_slurm_end_min)
        link_end, _src = link.link_end_time()

    def save_resume(s):
        resume_io.save(cfg.save_dir, kind="navigate", agent=agent, optimizer=opt,
                       update=0, config=asdict(cfg), world_spec=world_spec,
                       extra={STATE_KEY: {"step": int(s), "history": history,
                                          "generator": gen.get_state()},
                              # The counters a continuation's store hook
                              # starts from: no update, no environment step.
                              "cum_env_steps": 0, "cum_episodes": 0})

    agent.train()
    cuda = torch.device(device).type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    t_seg, steps_seg = time.time(), 0
    for step in range(step + 1, N + 1):
        obs, tgt, msk, _ = synth.batch(B, T, *NOISE_DEG, generator=gen)
        _, _, _, _, feats = agent(obs, return_features=True)
        err = ((agent.goal_disp_head(feats) - tgt) ** 2).sum(-1)
        loss = (err * msk).sum() / msk.sum().clamp_min(1.0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(agent.parameters(), GRAD_CLIP)
        opt.step()
        steps_seg += 1
        if beat is not None:
            beat(step)
        if step % every == 0 or step == N:
            ev = evaluate(agent, synth, B, T, int(cfg.seed))
            sps = (time.time() - t_seg) / max(steps_seg, 1)
            mem = (torch.cuda.max_memory_allocated(device) / 2 ** 30) if cuda else None
            history.append({"step": step, "loss": float(loss.detach()),
                            "seconds_per_step": sps, "max_gpu_mem_gib": mem, **ev})
            print(f"decode step {step} loss {float(loss.detach()):.4f} | "
                  f"{_describe_eval(ev)} | {sps:.3f} s/step"
                  + (f" | peak GPU {mem:.1f} GiB" if mem is not None else ""),
                  flush=True)
        if step == N:
            break
        if link_end is not None and link_end - time.time() < link_margin_s:
            save_resume(step)
            print(f"{link.LINK_DONE} decode_step={step} of {N} minutes_left="
                  f"{(link_end - time.time()) / 60:.1f}", flush=True)
            return {"status": "link", "step": step}
        if step % res_every == 0:
            save_resume(step)

    # Views were zero: zero the trunk's view columns so the lifetimes start
    # out ignoring the view rather than reading it through untrained weights.
    cols = zero_view_columns(agent, synth.specs)
    record = {
        "steps": N, "batch": B, "seq": T, "visit": int(cfg.decode_pretrain_visit),
        "lr": float(cfg.decode_pretrain_lr), "grad_clip": GRAD_CLIP,
        "noise_deg": list(NOISE_DEG), "seed": int(cfg.seed),
        "layout": channels.describe(synth.specs), "input_dim": D,
        "view_columns_zeroed": list(cols) if cols is not None else None,
        "trained": ("the trunk (and the head MLP, if any) and the displacement "
                    "head, the only parameters in the loss"),
        **{k: (list(v) if isinstance(v, tuple) else v) for k, v in ex.items()},
        "history": history,
        "seconds_this_segment": time.time() - t_start,
        "gpu": torch.cuda.get_device_name(device) if cuda else None,
    }
    record["avoid"] = [[o[0], o[1], s] for o, s in ex["avoid"]]
    record["goal_cells"] = len(ex["goal_cells"])
    record["goal_cells_excluded"] = [list(c) for c in ex["goal_cells_excluded"]]
    payload = {"agent_state_dict": agent.state_dict(), "config": asdict(cfg),
               "world_spec": world_spec, "update": 0, "cum_episodes": 0,
               "cum_env_steps": 0, RECORD_KEY: record}
    rec = inweights.stream_record(refresher, 0)
    if rec is not None:
        payload["arena_stream"] = rec
    os.makedirs(cfg.save_dir, exist_ok=True)
    path = os.path.join(cfg.save_dir, "navigate_final.pt")
    link.atomic_torch_save(payload, path)
    with open(os.path.join(cfg.save_dir, SUMMARY_NAME), "w") as f:
        json.dump(record, f, indent=1)
    run_manifest.record_checkpoint(cfg.save_dir, "navigate_final.pt", 0)
    run_manifest.finish(cfg.save_dir)
    print(f"Decode pretraining done: {path} (zero-update checkpoint; view input "
          f"columns {cols} zeroed)", flush=True)
    print(f"{link.TRAINING_DONE} reason=decode_pretrain u=0 cum_env_steps=0 "
          f"decode_steps={N}", flush=True)
    return {"status": "done", "path": path}


__all__ = ["CFG_FIELDS", "DEFAULTS", "RECORD_KEY", "STATE_KEY", "SUMMARY_NAME",
           "active", "add_args", "build_synth", "check", "disp_target_is_goal_vector",
           "evaluate", "exclusions", "note_parent", "run", "synthetic_domain",
           "view_columns", "xi_table", "zero_view_columns"]
