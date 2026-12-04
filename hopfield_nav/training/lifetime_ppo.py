"""Paper memory B16: what the in-context agent's lifetime PPO arm records.

The PPO arm (runbook 4.4, the PPO bullet and runs step 4) is the lifetime
stage of ``train_navigate`` without ``sup=1``: the same stream-order
lifetimes, curriculum gate, 200-step trials and carried state as the DAgger
main arm, trained by Agent-HaSH's PPO update (``updates/ppo.py``) on each
row's lifetime packed into one trajectory (``rollout/lifetime.py``), so the
returns run across trials and stop at the lifetime's end. Nothing in the
update is new; this module adds what the arm records every update.

Runbook 7.4 asks every PPO run to record KL, clip fraction, entropy, value
loss, success and the fraction of steps spent pinned against a wall (D7).
``record`` gathers them into one flat dict per update, ``format_line`` prints
it on one line, and ``append`` adds it to ``<save_dir>/lifetime_ppo.jsonl``,
so the record of a chained run lives in one file across its Slurm links.
A continuation from an earlier resume point (after a crash) writes the
replayed updates again; ``read`` keeps the last record of each update.

The wall measure is the collector's own (``rollout/diagnostics.py``):
``pin_step_frac``, the share of live steps clipped by a wall to under half a
cell, over every trial of the update, and split into the steps before the
row had found the arena's goal (search) and after (known). ``pin_frac`` is
the older signature of EXPERIMENTS_NAV_P2 section 18.7, kept beside it. The
collector computes it per segment, one segment being one trial's search
steps or its known steps: the share of rows whose steps in that segment
match the signature (clipped on more than half of them, realized speed
under half a cell). The record's ``pin_frac`` is the mean of those shares
over every segment of the update, weighted by each segment's live steps. So
it is neither a share of rows over the lifetime nor split by phase; the
line prints it as ``pin_sig``.

``replay_check`` re-forwards the packed lifetimes from a zero state, before
the update takes any step, and compares the log-probabilities and values
with the ones the collector recorded step by step. The two agree exactly in
exact arithmetic, because packing keeps each row's real steps in order and
the collector carries the state across trials; any gap is floating-point
drift between one long sequence and many one-step calls, and it sets the
ratio PPO starts from.

``pool_stats`` measures the padding in PPO's pool. Packing pads every row to
the update's longest lifetime with steps that are not alive. The losses
divide by alive steps only, but ``ppo_update`` normalises the advantages
over the whole pool, padding included (as zeros), unless
``PPOConfig.adv_norm_real_steps`` is set.

``check_gpu_memory`` refuses, before the run starts, a GPU with less memory
than the run's width and minibatch count need (``GPU_NEED_MIB``, measured).
It is a guard, not a router: every GPU seen on the partitions the arm runs
on has 80 GB, and only two minibatches at width 2048 come near that.
"""
from __future__ import annotations

import json
import math
import os
import time

import torch

from ..rollout import diagnostics as rollout_diag

#: Peak GPU memory (nvidia-smi, MiB) of one lifetime PPO update by (hidden
#: size, PPO minibatches), on the PPO arm's own configuration with the gate
#: held at 10 arenas, the longest lifetimes it trains on: 16 rows of 27,995
#: steps, batch_envs 8. Width 2048 from B16 job 31551244 (one full epoch at
#: each count), width 512 from job 31505352. Activations grow with the rows
#: in a minibatch (the update's rows over the minibatch count), so fewer
#: minibatches need more.
GPU_NEED_MIB = {(2048, 2): 66003, (2048, 4): 37855, (2048, 8): 23475,
                (2048, 16): 17055, (512, 8): 13781}
#: The share added to a measured need before comparing it with the device.
GPU_MARGIN = 0.10


class GPUMemoryError(RuntimeError):
    """The GPU has less memory than the PPO run needs."""

    # A preflight refusal, raised before the run's store claim: the paper
    # memory store's end_cause_of reads this attribute and records the end as
    # "refused", not "raised" (a code error).
    end_cause = "refused"

RECORD_NAME = "lifetime_ppo.jsonl"

# PPO's own statistics (updates/ppo.py ``stats``) the record keeps.
_PPO_KEYS = ("approx_kl", "kl_final", "clip_frac", "move_entropy", "value_loss",
             "move_loss", "epochs_run", "grad_steps", "nonfinite_steps", "kappa",
             "lr")
# The wall statistics, from the collector's per-trial summaries.
_WALL_KEYS = ("pin_step_frac", "pin_frac", "edge_frac", "clip_frac",
              "realized_mag")


@torch.no_grad()
def replay_check(agent, batches, chunk_rows: int = 8) -> dict[str, float]:
    """Re-forward the packed lifetimes PPO is about to train on.

    ``batches`` are ``lifetime.pad_common``'s output. Each row is run from a
    zero state, as ``ppo_update`` runs it, in chunks of ``chunk_rows`` rows.
    Returns, over the steps PPO's surrogate scores (alive and chosen by the
    policy): ``replay_kl``, the mean k3 estimate of KL(old || new) that
    ``ppo_update`` computes as ``approx_kl``, here before any step;
    ``replay_dlogp_max``, the largest |new - old| movement log-probability;
    ``replay_dvalue_max``, the largest |new - old| value over alive steps;
    and ``replay_seconds``.

    The agent runs in eval mode for the check, so a recurrent dropout
    (``AgentConfig.dropout``; 0 for the contract's networks) draws no random
    numbers and the training run's RNG stream is the same with or without
    the check.
    """
    t0 = time.time()
    was_training = agent.training
    agent.eval()
    try:
        out = _replay(agent, batches, chunk_rows)
    finally:
        agent.train(was_training)
    out["replay_seconds"] = time.time() - t0
    return out


def _replay(agent, batches, chunk_rows: int) -> dict[str, float]:
    kl_sum, n_pol = 0.0, 0.0
    dlp_max = dv_max = 0.0
    for b in batches:
        N = b.obs.shape[0]
        for s in range(0, N, max(int(chunk_rows), 1)):
            sl = slice(s, s + chunk_rows)
            move_dist, _, values, _ = agent(b.obs[sl])
            new_lp = move_dist.log_prob(b.move_actions[sl])
            if new_lp.dim() > b.move_log_probs.dim():
                new_lp = new_lp.sum(-1)
            alive = b.alive_mask[sl] > 0
            pol = alive & (b.policy_action_mask[sl] > 0)
            lr = (new_lp - b.move_log_probs[sl]).clamp(-20.0, 20.0)
            if pol.any():
                k3 = (torch.exp(lr) - 1.0) - lr
                kl_sum += float(k3[pol].sum())
                n_pol += float(pol.sum())
                dlp_max = max(dlp_max, float(lr[pol].abs().max()))
            if alive.any():
                dv_max = max(dv_max, float((values - b.values[sl]).abs()[alive].max()))
    return {"replay_kl": kl_sum / max(n_pol, 1.0), "replay_dlogp_max": dlp_max,
            "replay_dvalue_max": dv_max}


def wall_stats(rollouts) -> dict[str, float]:
    """The update's wall statistics over every trial's live steps, and
    ``pin_step_frac`` split by phase.

    In a lifetime (task mode) the collector's ``diag`` covers the steps
    before the row had found the arena's goal (search) and ``diag_post``
    the steps after (known), with the found flag carried across trials of
    one arena: a row that starts a trial with its arena's goal found
    (``task["started_stored"]``) has every step of that trial in known.
    Each statistic is the live-step-weighted mean of the segments'
    summaries (``rollout_diag.merge``); ``pin_frac``, a share of rows within
    each segment, becomes a step-weighted mean of those shares.
    """
    search = [r.diag for r in rollouts if r.diag is not None]
    known = [r.diag_post for r in rollouts if r.diag_post is not None]
    both = rollout_diag.merge(search + known)
    out = {k: float(both.get(k, float("nan"))) for k in _WALL_KEYS}
    out["wall_steps"] = float(both.get("steps", 0.0))
    for name, ds in (("search", search), ("known", known)):
        m = rollout_diag.merge(ds)
        out[f"pin_step_frac_{name}"] = float(m.get("pin_step_frac", float("nan")))
        out[f"wall_steps_{name}"] = float(m.get("steps", 0.0))
    return out


def pool_stats(batches) -> dict[str, float]:
    """The size of PPO's pool and how much of it is padding.

    ``batches`` are the rollouts ``ppo_update`` pools along rows: one per
    lifetime after ``lifetime.pad_common``, or the collector's rollouts in
    every other stage. ``pool_rows`` rows of ``pool_len`` steps hold
    ``pool_steps`` alive steps; ``pool_padded_frac`` is the rest's share.
    A rollout without an alive mask has no padding.
    """
    rows = cells = alive = 0.0
    T = 0
    for b in batches:
        n, t = int(b.obs.shape[0]), int(b.obs.shape[1])
        rows += n
        cells += n * t
        T = max(T, t)
        alive += float(n * t if b.alive_mask is None else b.alive_mask.sum())
    return {"pool_rows": rows, "pool_len": float(T), "pool_steps": alive,
            "pool_padded_frac": 1.0 - alive / cells if cells else float("nan")}


def record(*, update: int, cum_env_steps: int, env_steps: int, arenas: int,
           losses: dict, lifetime_summary: dict, walls: dict,
           replay: dict | None, gate=None, pool: dict | None = None) -> dict:
    """One flat dict per update: the counters, PPO's statistics, success
    (``lifetime.summarise``, plus the gate's pooled rates when it runs),
    the wall statistics (wall_ prefix where a name would clash with PPO's
    clip_frac), the replay check and the pool's padding (``pool_stats``)."""
    rec = {"update": int(update), "cum_env_steps": int(cum_env_steps),
           "env_steps": int(env_steps), "arenas": int(arenas)}
    for k in _PPO_KEYS:
        if k in losses:
            rec[k] = float(losses[k])
    for k, v in lifetime_summary.items():
        rec[f"success_{k}"] = float(v)
    if gate is not None:
        rec["gate_n_next"] = int(gate.n)
        rec["gate_known_reached"] = float(gate.rate())
        rec["gate_known_reached_follow_up"] = float(gate.rate_follow())
        rec["gate_known_reached_return"] = float(gate.rate_return())
    for k, v in walls.items():
        rec[("wall_" + k) if k in ("clip_frac", "realized_mag") else k] = float(v)
    for k, v in (replay or {}).items():
        rec[k] = float(v)
    for k, v in (pool or {}).items():
        rec[k] = float(v)
    return rec


def _f(x) -> str:
    return "nan" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3f}"


def format_line(rec: dict) -> str:
    """The record on one line, printed every update."""
    g = rec.get
    return (f"  u{rec['update']} lifetime ppo: arenas={rec['arenas']} "
            f"kl={g('approx_kl', 0.0):.4f} kl_final={g('kl_final', 0.0):.4f} "
            f"clip={_f(g('clip_frac'))} ent={_f(g('move_entropy'))} "
            f"vloss={_f(g('value_loss'))} epochs={_f(g('epochs_run'))} "
            f"| success first={_f(g('success_first_found'))} "
            f"known={_f(g('success_known_reached'))} "
            f"unknown={_f(g('success_unknown_found'))} "
            f"| walls pin_steps={_f(g('pin_step_frac'))} "
            f"(search {_f(g('pin_step_frac_search'))}, known {_f(g('pin_step_frac_known'))}) "
            f"pin_sig={_f(g('pin_frac'))} edge={_f(g('edge_frac'))} "
            f"wall_clip={_f(g('wall_clip_frac'))} "
            f"| pool rows={g('pool_rows', 0):.0f} len={g('pool_len', 0):.0f} "
            f"padded={_f(g('pool_padded_frac'))} "
            f"| replay kl={g('replay_kl', float('nan')):.2e} "
            f"dlogp_max={g('replay_dlogp_max', float('nan')):.2e} "
            f"dvalue_max={g('replay_dvalue_max', float('nan')):.2e}")


def append(save_dir: str, rec: dict) -> str:
    """Append ``rec`` as one JSON line to ``<save_dir>/lifetime_ppo.jsonl``."""
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, RECORD_NAME)
    with open(path, "a") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")
        f.flush()
    return path


def read(path: str) -> list[dict]:
    """The records in update order, the last one written for each update."""
    by_update: dict[int, dict] = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rec = json.loads(line)
                by_update[int(rec["update"])] = rec
    return [by_update[u] for u in sorted(by_update)]


def gpu_need_mib(hidden: int, n_minibatches: int) -> float | None:
    """The measured need, plus the margin, of a PPO lifetime update at this
    width and minibatch count, in MiB; None where nothing measured bounds it.
    Width 512, the contract's other size, takes width 2048's need at a count
    it has no measurement of, an upper bound, since every layer is narrower.
    Other widths (test and smoke networks) have none."""
    key = (int(hidden), int(n_minibatches))
    need = GPU_NEED_MIB.get(key)
    if need is None and key[0] == 512:
        need = GPU_NEED_MIB.get((2048, key[1]))
    return None if need is None else need * (1.0 + GPU_MARGIN)


def is_ppo_lifetime(stages) -> bool:
    """True when the schedule has a lifetime stage trained by PPO (no sup)."""
    return any(st.kind == "lifetime" and not getattr(st, "sup", None) for st in stages)


def check_gpu_memory(cfg, stages, device, total_mib: float | None = None) -> str | None:
    """Refuse a GPU too small for this PPO lifetime run, before it starts.

    Applies to a run with a PPO lifetime stage on a CUDA device whose
    (hidden size, minibatch count) ``gpu_need_mib`` knows. Raises
    GPUMemoryError when the device's total memory (``total_mib``, default
    the device's own) is below the need. Returns a line for the log when it
    checked, None when it does not apply.
    """
    if not is_ppo_lifetime(stages) or torch.device(device).type != "cuda":
        return None
    hidden, nmb = int(cfg.agent.hidden_size), int(cfg.ppo.n_minibatches)
    need = gpu_need_mib(hidden, nmb)
    if need is None:
        return None
    if total_mib is None:
        total_mib = torch.cuda.get_device_properties(torch.device(device)).total_memory / 2**20
        name = torch.cuda.get_device_name(torch.device(device))
    else:
        name = "the device"
    got = f"{name} has {total_mib / 1024:.1f} GiB"
    want = (f"hidden {hidden} with {nmb} PPO minibatches needs {need / 1024:.1f} GiB "
            f"(the peak measured at 10 arenas plus {GPU_MARGIN:.0%}; "
            f"lifetime_ppo.GPU_NEED_MIB)")
    if total_mib < need:
        raise GPUMemoryError(f"GPU memory guard: {want}, but {got}. Run it on an 80 GB "
                             "GPU (A100 80GB or H100).")
    return f"GPU memory guard: {want}; {got}"


__all__ = ["GPU_MARGIN", "GPU_NEED_MIB", "GPUMemoryError", "RECORD_NAME", "append",
           "check_gpu_memory", "format_line", "gpu_need_mib", "is_ppo_lifetime",
           "pool_stats", "read", "record", "replay_check", "wall_stats"]
