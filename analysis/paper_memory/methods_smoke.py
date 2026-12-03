"""GPU smoke of the continual-learning methods on an in-weights checkpoint (B10).

From a B9 (or B12) checkpoint, each method runs a few cloning updates on the
first arenas of the run's validation split, with the goal teacher's labels,
in the order a protocol run calls the hooks (`CloneRunner`). One store-allowed
episode (cap 200 steps) per update, the student driving. For every update it
records the cloning NLL of that episode before and after the update, the
method's extra terms, and the GPU time of the collection, the update and the
block hooks; per method, the peak GPU memory and the bytes the method keeps.
It also checks on the GPU that XdG's fused trunk matches its step loop.

Each method is the grid configuration named in `METHODS`, built by
`method_grid.runner_for` as a tuning run builds it, from `--grid` (default:
the default grid, v2). The grid's lr and epochs apply unless `--lr`
overrides the lr for every method; the JSON records the grid (name, version,
sha256) and the override. Nothing here is a tuning result. Every update row
records how far the update moved the policy's trainable weights
(`param_change_l2`, the L2 norm of the change over all of them).

`--probe_lr` first measures what one cloning update from the checkpoint does
at each listed lr, on one collected episode: the NLL before and after, the
largest |h| over the episode after, the first step where h is not finite,
the recurrent weights' spectral radius before and after, and the top
singular value of the update to them against lr x hidden size (the most a
first Adam step, lr times the sign of the gradient, can move them). It was
added after the first smoke (job 31424817) found the state blowing up after
one update at the grid's lr of 1e-3.

`--survival_lr` then reruns every method at each listed lr and stops it at
the first update after which the state on that update's episode is not
finite or exceeds `DIVERGED_H`, recording where (or that it ran all its
updates). `--survival_grid` does the same for every distinct ported
configuration of the grid at its own lr.

    python -m analysis.paper_memory.methods_smoke --ckpt <navigate_final.pt> \\
        --out <smoke.json> [--arenas 2] [--updates 6] [--seed 0] \\
        [--probe_lr 1e-3 3e-4 1e-4] [--lr 1e-4] [--survival_lr 1e-3 3e-4] \\
        [--survival_grid] [--grid <grid.json>] [--world <world.json>]

The agent loads the checkpoint's weights directly (no `--load_checkpoint`
fork, no arena stream); the arenas are the run's validation split in the
`world.json` beside the checkpoint, or in `--world`.

It refuses a checkpoint that is not a one-layer ReLU RNN of width 1024 with
the polar head and the goal teacher. It writes only `--out`.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import time

import numpy as np
import torch

from analysis.paper_memory import method_grid as mg
from hopfield_nav.continual.policy_io import as_clone_batch, collate
from hopfield_nav.training.clone_methods import load_inweights_agent
from hopfield_nav.updates.clone_inweights import clone_nll

#: One grid configuration per method, the costliest of its family where the
#: family varies a cost knob (ER with 4 replayed episodes, naive with 4
#: epochs), so the cost measured bounds the family's.
METHODS = (
    "R_none",
    "A_lr1e-3_rst1_ep4",
    "B_er_bufinf_rb4",
    "D_clear_cc1.0",
    "E_derpp_a1",
    "C_ewc_lam100",
    "F_si_lam10",
    "G_lwf_a1",
    "M_multihead",
    "N_xdg_g0.5",
    "N2_xdgsi_g0.5_lam100",
)

#: The architecture a B10 method run expects; anything else is refused.
EXPECT = {"agent.hidden_size": 1024, "agent.num_rnn_layers": 1,
          "agent.rnn_cell": "rnn", "agent.rnn_nonlinearity": "relu",
          "agent.state_dependent_std": True, "agent.log_kappa_max": 2.5,
          "teacher_mode": "goal"}


def _sync(device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _episode_nll(policy, rollout) -> float:
    with torch.no_grad():
        return float(clone_nll(policy, *collate([as_clone_batch(rollout)])))


def _world(cfg, ckpt_path: str, n_arenas: int, device, world: str | None = None):
    from hopfield_nav.encoder_io import load_encoder
    from hopfield_nav.world.generate import build_envs
    from hopfield_nav.world.scaffold import VectorHash
    from hopfield_nav.world.spec import WorldSpec
    world = world or os.path.join(os.path.dirname(ckpt_path), "world.json")
    specs = WorldSpec.read(world).split.base_val[:n_arenas]
    if len(specs) < n_arenas:
        raise ValueError(f"{world} has {len(specs)} validation arenas, "
                         f"asked for {n_arenas}")
    encoder, enc_cfg, _ = load_encoder(cfg.encoder_checkpoint, str(device))
    torch.manual_seed(0)
    np.random.seed(0)
    vh = VectorHash(cfg.vectorhash)
    vh.build_scaffold()
    vh.precompute_encoded_phi(encoder, cfg.fwhm_ratio, device=str(device))
    envs = build_envs(specs, cfg.env, cfg.agent.movement_mode)
    for env in envs:
        env.goals_active = True
    offsets = [tuple(s.offset) for s in specs]
    return vh, int(enc_cfg.out_dim), envs, offsets, world


def _xdg_fused_vs_loop(policy, rollout) -> dict:
    """Max |fused - step loop| of XdG's trunk features on one episode, and
    for scale, the same difference for the wrapped agent itself (one cuDNN
    call over the sequence against one call per step). On the GPU cuDNN's
    RNN uses TF32 by default, so neither difference is at float32 rounding;
    the fused path is right if its difference is of the agent's own order."""
    obs = as_clone_batch(rollout).obs
    task = policy.task
    base = policy.base
    with torch.no_grad():
        fused = policy(obs, return_features=True)[4]
        policy.set_task([int(task)] * obs.shape[0])
        loop = policy(obs, return_features=True)[4]
        full = base(obs, return_features=True)[4]
        h, steps = None, []
        for t in range(obs.shape[1]):
            out = base(obs[:, t:t + 1], h, return_features=True)
            h = out[3]
            steps.append(out[4])
        step = torch.cat(steps, dim=1)
    policy.set_task(int(task))
    return {"xdg_fused_vs_loop": float((fused - loop).abs().max()),
            "agent_full_vs_step": float((full - step).abs().max()),
            "feature_abs_max": float(full.abs().max()),
            "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32)}


def _trunk_stats(agent, obs) -> dict:
    """Largest |h| over the episode and the first step where h is not
    finite. Distribution checks are off for this one forward, so a state
    that has blown up is measured rather than refused by the von Mises."""
    from torch.distributions import Distribution
    old = Distribution._validate_args
    Distribution.set_default_validate_args(False)
    try:
        with torch.no_grad():
            feats = agent(obs, return_features=True)[4]
    finally:
        Distribution.set_default_validate_args(old)
    finite = torch.isfinite(feats).all(-1)[0]
    bad = torch.nonzero(~finite)
    good = feats[0][finite]
    return {"h_abs_max": float(good.abs().max()) if good.numel() else None,
            "first_nonfinite_step": int(bad[0]) if bad.numel() else None}


def probe_lr(base_agent, collector, env, offset, lrs, *, seed: int) -> list[dict]:
    """One cloning update (no method) from the checkpoint at each lr, on the
    same collected episode."""
    from hopfield_nav.training.clone_methods import CloneRunner
    torch.manual_seed(seed)
    np.random.seed(seed)
    r = collector.collect_rollout(
        env, base_agent, [None], allow_store=True, h_rnn=None,
        env_offset=offset, task_mode=True, store_fired_init=None,
        ends_on_goal=True, freeze_done_state=True, teacher_beta=0.0)
    obs = as_clone_batch(r).obs
    hidden = int(base_agent.rnn.hidden_size)
    w0 = base_agent.rnn.weight_hh_l0.detach().clone()
    rho0 = float(torch.linalg.eigvals(w0.float()).abs().max())
    out = []
    for lr in lrs:
        agent = copy.deepcopy(base_agent)
        runner = CloneRunner(agent, None, lr=lr)
        runner.block_start(0)
        before = _episode_nll(agent, r)
        torch.manual_seed(seed)
        runner.learn(r, 0)
        w1 = agent.rnn.weight_hh_l0.detach().float()
        sig = float(torch.linalg.svdvals(w1 - w0.float())[0])
        rho = float(torch.linalg.eigvals(w1).abs().max())
        stats = _trunk_stats(agent, obs)
        after = (_episode_nll(agent, r) if stats["first_nonfinite_step"] is None
                 else None)
        out.append({"lr": lr, "episode_steps": int(obs.shape[1]),
                    "nll_before": before, "nll_after": after,
                    "dW_hh_sigma_max": sig,
                    "dW_hh_sigma_max_over_lr_x_hidden": sig / (lr * hidden),
                    "W_hh_spectral_radius_before": rho0,
                    "W_hh_spectral_radius_after": rho, **stats})
        print(f"probe lr {lr:g}: nll {before:.3f} -> {after}  |dW_hh|_2 {sig:.3f}"
              f" ({sig / (lr * hidden):.2f} of lr x H)  radius {rho0:.3f} -> "
              f"{rho:.3f}  max|h| {stats['h_abs_max']}  first non-finite step "
              f"{stats['first_nonfinite_step']}", flush=True)
    return out


#: A state larger than this after an update counts as diverged in a survival
#: run. The checkpoints' own state stays below 5 over an episode (probe rows
#: before any large step, job 31425609).
DIVERGED_H = 1e4


def _flat_params(policy) -> torch.Tensor:
    return torch.cat([q.detach().reshape(-1).float()
                      for q in policy.parameters() if q.requires_grad])


def run_method(cid: str, base_agent, cfg, collector, envs, offsets, *,
               updates: int, seed: int, device,
               lr_override: float | None = None,
               stop_on_divergence: bool = False,
               grid: dict | None = None) -> dict:
    """One method over the arenas. With `stop_on_divergence` (a survival
    run), the trunk's state on the update's own episode is measured after
    every update, and the run stops at the first update after which it is
    not finite or exceeds `DIVERGED_H`, recording where; without it, a
    non-finite loss raises. `grid` is the loaded grid (default: the
    default grid)."""
    grid = grid or mg.load()
    config = next(c for c in grid["configs"] if c["id"] == cid)
    agent = copy.deepcopy(base_agent)
    torch.manual_seed(seed)
    np.random.seed(seed)
    policy, runner = mg.runner_for(config, agent, seed=seed, n_tasks=len(envs),
                                   grid=grid, lr_override=lr_override)
    if device.type == "cuda":
        _sync(device)
        torch.cuda.reset_peak_memory_stats(device)
        mem0 = torch.cuda.memory_allocated(device)
    rows, hooks = [], []
    fused_diff = None
    diverged = None
    for k, env in enumerate(envs):
        if diverged is not None:
            break
        _sync(device)
        t0 = time.perf_counter()
        runner.block_start(k)
        _sync(device)
        hooks.append({"block": k, "hook": "block_start",
                      "s": time.perf_counter() - t0})
        for u in range(updates):
            runner.set_task(k)
            _sync(device)
            t0 = time.perf_counter()
            r = collector.collect_rollout(
                env, policy, [None], allow_store=True, h_rnn=None,
                env_offset=offsets[k], task_mode=True, store_fired_init=None,
                ends_on_goal=True, freeze_done_state=True, teacher_beta=0.0)
            _sync(device)
            t_collect = time.perf_counter() - t0
            before = _episode_nll(policy, r)
            w_before = _flat_params(policy)
            _sync(device)
            t0 = time.perf_counter()
            try:
                out = runner.learn(r, k)
            except ValueError as e:
                # With several optimizer steps per update (epochs 4), the
                # state can blow up between two of them, and the next
                # forward's von Mises refuses its NaN parameters. In a
                # survival run that is a divergence inside the update, once
                # the state on this episode confirms it; anything else
                # propagates.
                if not stop_on_divergence or "found invalid values" not in str(e):
                    raise
                stats = _trunk_stats(policy, as_clone_batch(r).obs)
                if (stats["first_nonfinite_step"] is None
                        and (stats["h_abs_max"] or 0.0) <= DIVERGED_H):
                    raise
                diverged = {"block": k, "update": u, "inside_update": True,
                            **stats}
                break
            _sync(device)
            t_learn = time.perf_counter() - t0
            if stop_on_divergence:
                stats = _trunk_stats(policy, as_clone_batch(r).obs)
                h_max = stats["h_abs_max"]
                if (stats["first_nonfinite_step"] is not None
                        or h_max is None or h_max > DIVERGED_H):
                    diverged = {"block": k, "update": u, **stats}
                    break
            after = _episode_nll(policy, r)
            moved = float((_flat_params(policy) - w_before).norm())
            if fused_diff is None and getattr(policy, "fused", False):
                fused_diff = _xdg_fused_vs_loop(policy, r)
            alive = r.alive_mask.sum().item() if r.alive_mask is not None else None
            rows.append({
                "block": k, "update": u, "episode_steps": alive,
                "reached": bool(r.goal_reached.sum().item() > 0),
                "nll_before": before, "nll_after": after,
                "clone_nll_first": out["clone_nll_first"],
                "penalty": out.get("penalty"), "aux_loss": out.get("aux_loss"),
                "grad_norm": out["grad_norm"], "n_labelled": out["n_labelled"],
                "n_replay_batches": out["n_replay_batches"],
                "clone_steps": out["clone_steps"],
                "param_change_l2": moved,
                "collect_s": t_collect, "learn_s": t_learn,
            })
            if stop_on_divergence:
                rows[-1]["h_abs_max"] = h_max
            for v in (before, after, out["clone_nll_first"]):
                if not np.isfinite(v):
                    raise FloatingPointError(f"{cid}: non-finite loss {v} at "
                                             f"block {k} update {u}")
        if diverged is not None:
            break
        _sync(device)
        t0 = time.perf_counter()
        runner.block_end(k)
        _sync(device)
        hooks.append({"block": k, "hook": "block_end",
                      "s": time.perf_counter() - t0})
    if diverged is None:
        # Evaluation shape: every arena in one batch, one task id per row.
        runner.set_task(list(range(len(envs))))
        with torch.no_grad():
            x = torch.zeros(len(envs), 3, int(policy.rnn.input_size),
                            device=device)
            policy(x)
    if not rows:
        return {"id": cid, "lr": runner.lr, "lr_override": lr_override,
                "grid": runner.grid, "updates": rows, "diverged": diverged}
    res = {
        "id": cid, "lr": runner.lr, "lr_override": lr_override,
        "grid": runner.grid, "diverged": diverged,
        "method": runner.describe()["method"],
        "arch": runner.describe()["arch"], "updates": rows, "hooks": hooks,
        "learn_s_mean": float(np.mean([r["learn_s"] for r in rows])),
        "collect_s_mean": float(np.mean([r["collect_s"] for r in rows])),
        "block_end_s_total": float(sum(h["s"] for h in hooks
                                       if h["hook"] == "block_end")),
        "nll_drop_mean": float(np.mean([r["nll_before"] - r["nll_after"]
                                        for r in rows])),
        "updates_where_nll_fell": int(sum(r["nll_after"] < r["nll_before"]
                                          for r in rows)),
        "method_state_bytes": int(runner.method.state_bytes())
        if hasattr(runner.method, "state_bytes") else None,
        "xdg_fused_vs_loop": fused_diff,
    }
    if device.type == "cuda":
        res["peak_mem_mb"] = torch.cuda.max_memory_allocated(device) / 2 ** 20
        res["mem_before_mb"] = mem0 / 2 ** 20
    return res


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--arenas", type=int, default=2)
    p.add_argument("--updates", type=int, default=6,
                   help="cloning updates (store-allowed episodes) per arena")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--methods", nargs="+", default=list(METHODS))
    p.add_argument("--device", default="cuda")
    p.add_argument("--lr", type=float, default=None,
                   help="override every configuration's lr (recorded)")
    p.add_argument("--probe_lr", type=float, nargs="*", default=[],
                   help="lrs at which to measure one update first")
    p.add_argument("--survival_lr", type=float, nargs="*", default=[],
                   help="after the methods, run each again at each of these "
                        "lrs, stopping at the first update after which the "
                        "state diverges (DIVERGED_H), and record where")
    p.add_argument("--survival_grid", action="store_true",
                   help="after the methods, run every distinct ported "
                        "configuration of the grid at its own lr, stopping "
                        "at the first update after which the state diverges")
    p.add_argument("--skip_methods", action="store_true",
                   help="run only the probe and the survival runs")
    p.add_argument("--grid", default=str(mg.GRID_PATH),
                   help="grid file (default: the default grid, v2)")
    p.add_argument("--world", default=None,
                   help="world.json whose validation arenas to use (default: "
                        "the one beside --ckpt)")
    a = p.parse_args(argv)
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists; refusing to overwrite")
    grid = mg.load(a.grid)
    device = torch.device(a.device)
    cfg, base_agent, _ = load_inweights_agent(a.ckpt, device, expect=EXPECT)
    base_agent.eval()
    vh, embed_dim, envs, offsets, world = _world(cfg, a.ckpt, a.arenas, device,
                                                 a.world)
    from hopfield_nav.rollout.collector import RolloutCollector
    ecfg = copy.deepcopy(cfg)
    ecfg.batch_envs = 1
    ecfg.steps_per_rollout = 200
    collector = RolloutCollector(vh, ecfg, embed_dim, device)
    results = {"ckpt": a.ckpt, "world": world, "arenas": a.arenas,
               "updates_per_arena": a.updates, "seed": a.seed,
               "xi": bool(cfg.agent.input_encoded_state),
               "device": torch.cuda.get_device_name(device)
               if device.type == "cuda" else "cpu",
               "grid": {k: v for k, v in mg.grid_record(grid, None).items()
                        if k not in ("config_id", "lr_override")},
               "lr_override": a.lr, "methods": []}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)

    def write():
        # After each step, so the results so far survive a later error
        # (which still propagates and fails the job).
        with open(a.out, "w") as f:
            json.dump(results, f, indent=1)

    if a.probe_lr:
        results["probe_lr"] = probe_lr(base_agent, collector, envs[0],
                                       offsets[0], a.probe_lr, seed=a.seed)
        write()
    for cid in ([] if a.skip_methods else a.methods):
        t0 = time.perf_counter()
        res = run_method(cid, base_agent, cfg, collector, envs, offsets,
                         updates=a.updates, seed=a.seed, device=device,
                         lr_override=a.lr, grid=grid)
        res["wall_s"] = time.perf_counter() - t0
        results["methods"].append(res)
        write()
        print(f"{cid:<24} learn {res['learn_s_mean'] * 1e3:7.1f} ms/update  "
              f"collect {res['collect_s_mean']:5.2f} s  "
              f"block_end {res['block_end_s_total']:5.2f} s  "
              f"peak {res.get('peak_mem_mb', float('nan')):7.0f} MB  "
              f"nll drop {res['nll_drop_mean']:+.4f} "
              f"({res['updates_where_nll_fell']}/{len(res['updates'])} fell)  "
              f"xdg {res['xdg_fused_vs_loop']}", flush=True)
        for r in res["updates"]:
            print(f"  block {r['block']} update {r['update']}: nll "
                  f"{r['nll_before']:.4f} -> {r['nll_after']:.4f}  penalty "
                  f"{r['penalty']}  |dW| {r['param_change_l2']:.4g}", flush=True)

    def survive(key, lr, cid):
        res = run_method(cid, base_agent, cfg, collector, envs, offsets,
                         updates=a.updates, seed=a.seed, device=device,
                         lr_override=lr, stop_on_divergence=True, grid=grid)
        ups = res["updates"]
        fell = sum(r["nll_after"] < r["nll_before"] for r in ups)
        results[key].append({
            "id": cid, "lr": res["lr"], "lr_override": lr,
            "diverged": res["diverged"], "updates_done": len(ups),
            "updates_where_nll_fell": int(fell),
            "h_abs_max": [r["h_abs_max"] for r in ups],
            "nll_before": [r["nll_before"] for r in ups],
            "nll_after": [r["nll_after"] for r in ups],
            "param_change_l2": [r["param_change_l2"] for r in ups]})
        write()
        print(f"{key} lr {res['lr']:g} {cid:<34} updates done "
              f"{len(ups)}/{a.updates * len(envs)}  nll fell {fell}/{len(ups)}"
              f"  first->last nll "
              f"{(ups[0]['nll_before'] if ups else float('nan')):.3f} -> "
              f"{(ups[-1]['nll_after'] if ups else float('nan')):.3f}  "
              f"diverged {res['diverged']}", flush=True)

    if a.survival_lr:
        results["survival"] = []
    for lr in a.survival_lr:
        for cid in a.methods:
            survive("survival", lr, cid)
    if a.survival_grid:
        results["survival_grid"] = []
        for c in mg.configs(grid, dedupe=True):
            survive("survival_grid", None, c["id"])
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
