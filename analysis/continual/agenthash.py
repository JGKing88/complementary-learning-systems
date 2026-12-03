"""Generate a continual-learning history JSON from a phased Hopfield checkpoint.

Loads a phased ``final.pt`` (from ``train_phased*.py``), reconstructs the
training-time eval world, and runs the sequential continual protocol over a
**frozen** policy (only the Hopfield store changes). Writes the standardized
history JSON.

Differences from ``hopfield_nav.evaluation.metrics.evaluate_sequential_episodes``:
  - records ``steps_to_goal`` per mini-episode (the loop step at which the
    agent first sat on the goal, or ``None`` if it timed out);
  - emits the standardized history schema (`reached` / `steps_to_goal` per
    (step, env)), so the same plotter handles both this and the RNN baseline;
  - splits the old combined ``oracle_store_at_goal`` flag into two independent
    knobs:
      * ``--oracle_store_at_goal``         — at goal, force store-fire
        (overrides agent's store head). Off-goal: agent decides.
      * ``--oracle_lock_store_not_at_goal``— off goal, suppress all stores.
        At goal: agent decides.
    To reproduce the old combined ``oracle_store_at_goal=True`` behavior,
    pass **both** flags.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from hopfield_nav.policy.agent import NavAgent
from hopfield_nav.encoder_io import load_encoder
from hopfield_nav.world.env import GridEnv, at_goal
from hopfield_nav.evaluation import protocols
from hopfield_nav.world.env import make_env
from hopfield_nav.evaluation.metrics import agent_step, random_start
from hopfield_nav.evaluation.rnn import optimal_path_to_goal
from hopfield_nav.evaluation.checkpoint_io import (
    cfg_from_checkpoint, eval_env_set, eval_world_for_split, load_agent,
    world_spec_for,
)
from .baseline import merge_iter_traces
from hopfield import Hopfield
from hopfield_nav.memory import backend as memory_backend
from hopfield_nav.world import generate as gen
from hopfield_nav.world.scaffold import VectorHash, place_envs


def _load_scaffold_cache(vh: VectorHash, cache_dir: str, cfg, *,
                         mmap: bool) -> None:
    """Populate ``vh.encoded_Phi`` from a prep_scaffold dump.

    Sanity-checks that ``lambdas``, ``Npos``, ``fwhm_ratio`` in the cache
    match cfg before loading. Raises on mismatch.
    """
    import json as _json
    meta_path = os.path.join(cache_dir, "meta.json")
    enc_path = os.path.join(cache_dir, "encoded_Phi.npy")
    if not os.path.exists(meta_path):
        raise RuntimeError(f"scaffold cache missing {meta_path}")
    if not os.path.exists(enc_path):
        raise RuntimeError(f"scaffold cache missing {enc_path}")
    with open(meta_path) as f:
        meta = _json.load(f)
    if list(meta["lambdas"]) != list(vh.lambdas):
        raise RuntimeError(
            f"scaffold cache lambdas {meta['lambdas']} != cfg {list(vh.lambdas)}"
        )
    if int(meta["Npos"]) != int(vh.Npos):
        raise RuntimeError(
            f"scaffold cache Npos {meta['Npos']} != cfg {int(vh.Npos)}"
        )
    if abs(float(meta["fwhm_ratio"]) - float(cfg.fwhm_ratio)) > 1e-6:
        raise RuntimeError(
            f"scaffold cache fwhm_ratio {meta['fwhm_ratio']} != cfg "
            f"{float(cfg.fwhm_ratio)}"
        )
    mmap_mode = "r" if mmap else None
    vh.encoded_Phi = np.load(enc_path, mmap_mode=mmap_mode)
    print(f"[agenthash] loaded scaffold cache from {cache_dir}/  "
          f"(mmap={mmap})  encoded_Phi.shape={vh.encoded_Phi.shape}",
          flush=True)


# The public name for code outside this module (the paper_memory Agent-HaSH
# adapter); the private name stays for existing callers.
load_scaffold_cache = _load_scaffold_cache


class _StoreTrainer:
    """Online BCE trainer for ``agent.store_head``, per-rollout batches.

    Freezes everything in ``agent`` except ``store_head`` on construction.
    Collects ``(features, at_goal_label)`` per ``agent_step`` inside a
    mini-episode; after the rollout finishes, runs ``n_updates`` BCE-with-logits
    steps on that single-rollout batch. No persistent buffer.

    Features are read from ``out["h_rnn"][-1, 0, :]`` in ``mini_episode`` —
    for the GRU this equals the trunk features the store head saw at that
    timestep, captured no-grad (which is fine: BCE backprop only updates
    ``store_head``'s own weights).
    """

    def __init__(self, agent: NavAgent, lr: float, device: torch.device) -> None:
        self.agent = agent
        self.device = device
        for p in agent.parameters():
            p.requires_grad_(False)
        for p in agent.store_head.parameters():
            p.requires_grad_(True)
        self.optimizer = torch.optim.Adam(
            agent.store_head.parameters(), lr=lr,
        )
        self._feat_step: list[torch.Tensor] = []
        self._label_step: list[float] = []

    def begin_episode(self) -> None:
        self._feat_step.clear()
        self._label_step.clear()

    def add(self, features: torch.Tensor, at_goal: bool) -> None:
        self._feat_step.append(features.detach())
        self._label_step.append(1.0 if at_goal else 0.0)

    def end_episode_train(self, n_updates: int) -> dict[str, float]:
        n_steps = len(self._feat_step)
        if n_steps == 0 or n_updates <= 0:
            return {"bce": float("nan"), "n_pos": 0, "n_neg": 0,
                    "n_steps": n_steps, "skipped": True}
        feats = torch.stack(self._feat_step, dim=0)  # (T, hidden)
        labels = torch.tensor(self._label_step, device=self.device,
                              dtype=torch.float32)
        n_pos = float(labels.sum().item())
        n_neg = float(n_steps - n_pos)
        if n_pos < 1.0 or n_neg < 1.0:
            return {"bce": float("nan"), "n_pos": int(n_pos),
                    "n_neg": int(n_neg), "n_steps": n_steps, "skipped": True}
        pos_weight = torch.tensor(n_neg / n_pos, device=self.device)
        last_loss = float("nan")
        for _ in range(n_updates):
            logits = self.agent.store_head(feats).squeeze(-1)  # (T,)
            loss = F.binary_cross_entropy_with_logits(
                logits, labels, pos_weight=pos_weight,
            )
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
            last_loss = loss.item()
        return {"bce": last_loss, "n_pos": int(n_pos), "n_neg": int(n_neg),
                "n_steps": n_steps, "skipped": False}


def mini_episode(
    *,
    agent: NavAgent,
    env: GridEnv,
    env_offset: tuple[int, int],
    vectorhash: VectorHash,
    hopfield: Hopfield,
    cfg,
    device: torch.device,
    local_idx: int,
    allow_store: bool,
    max_steps: int,
    rng: np.random.RandomState,
    goal_in_mem: dict[int, bool],
    stored_at_goal_count: dict[int, int],
    deterministic: bool,
    oracle_store_at_goal: bool,
    oracle_lock_store_not_at_goal: bool,
    lock_store_after_goal: bool,
    store_trainer: "_StoreTrainer | None" = None,
    carry: dict | None = None,
) -> tuple[int, int | None, float | None, int, int]:
    """Run one mini-episode from a random non-goal start.

    ``carry`` (idea 3, memory_backend 'none'): ``{"h": state}``, read as the
    episode's starting recurrent state and overwritten with its final one, so
    the state runs through the whole protocol as a memory would.

    Thin wrapper over ``evaluation.protocols.run_mini_episode``, which is
    shared with ``eval.evaluate_sequential_episodes``. The tuple return is kept
    so this module's caller and its history schema are unchanged.

    Returns ``(reached, steps_to_goal, path_to_goal, stored_at_goal,
    stored_off_goal)``. ``steps_to_goal`` is the loop step at which the agent
    first sat on the goal at decision time, or ``None`` if the cap was hit;
    ``path_to_goal`` is the cumulative L2 displacement to that moment.
    """
    if store_trainer is not None:
        store_trainer.begin_episode()
    rec = protocols.run_mini_episode(
        agent=agent, env=env, env_offset=env_offset, vectorhash=vectorhash,
        hopfield=hopfield, cfg=cfg, device=device, local_idx=local_idx,
        allow_store=allow_store, max_steps=max_steps, rng=rng,
        goal_in_mem=goal_in_mem, stored_at_goal_count=stored_at_goal_count,
        deterministic=deterministic,
        oracle_store_at_goal=oracle_store_at_goal,
        suppress_off_goal_stores=oracle_lock_store_not_at_goal,
        lock_store_after_goal=lock_store_after_goal,
        on_step=(None if store_trainer is None else store_trainer.add),
        h_init=None if carry is None else carry["h"],
        # Idea 3: a trial starts with no previous move, as in training.
        fresh_prev_displacement=carry is not None,
    )
    if carry is not None:
        carry["h"] = rec.h_final
    return (rec.reached, rec.steps_to_goal, rec.path_to_goal,
            rec.stored_at_goal, rec.stored_off_goal)


def install_disp_head_hooks(agent, speed: float, steer: bool) -> dict:
    """Read the agent's own displacement head in trials whose arena goal is
    stored (``state["known"]``; idea 3 diagnostic, GRID_MLP_NAV_PLAN s7.6).

    Every such step records the angle between the head and the straight line
    to the goal (``state["env"]``), when the goal is 2 or more cells away, as
    synthetic recall does. With ``steer`` the move also goes at full length
    along the head. The head is read from the same step's features, so only
    the agent's own state counts."""
    if getattr(agent, "goal_disp_head", None) is None:
        raise SystemExit("--follow_disp_head / --probe_disp_head need a "
                         "displacement head (aux_disp_weight > 0)")
    state = {"known": False, "env": None, "arena": -1, "block": -1, "t": 0,
             "n_steered": 0, "records": []}
    orig = agent.get_action_and_value

    def hooked(x, h=None, **k):
        if not state["known"]:
            return orig(x, h, **k)
        with torch.no_grad():
            _, _, _, _, feats = agent(x, h, return_features=True)
            d = agent.goal_disp_head(feats)
        env = state["env"]
        if env is not None:
            v = (np.asarray(env._goal, dtype=np.float64)
                 - np.asarray(env._continuous_pos, dtype=np.float64))
            dist = float(np.linalg.norm(v))
            if dist >= 2.0:
                p = d[0, -1].detach().cpu().numpy().astype(np.float64)
                ang = np.arctan2(p[1], p[0]) - np.arctan2(v[1], v[0])
                err = abs((ang + np.pi) % (2 * np.pi) - np.pi) * 180.0 / np.pi
                state["records"].append(
                    (state["block"], state["arena"], state["t"], float(err), dist))
        state["t"] += 1
        if steer:
            d = d / d.norm(dim=-1, keepdim=True).clamp_min(1e-6) * float(speed)
            k["move_action_override"] = d
            k["move_override_mask"] = torch.ones(x.shape[0], dtype=torch.bool,
                                                 device=x.device)
            state["n_steered"] += int(x.shape[0])
        return orig(x, h, **k)

    agent.get_action_and_value = hooked
    return state


def summarise_disp_head(records: list) -> dict:
    """Median head error per arena: at a trial's first recorded step, and over
    all recorded steps, by block too."""
    out: dict = {}
    if not records:
        return out
    arr = np.array(records, dtype=np.float64)
    for j in sorted(set(arr[:, 1].astype(int))):
        a = arr[arr[:, 1] == j]
        # First recorded step of each trial: t resets per trial, so t == 0
        # is the trial start when the start is 2+ cells from the goal.
        start = a[a[:, 2] == 0]
        out[f"arena{j}"] = {
            "start_median_deg": float(np.median(start[:, 3])) if len(start) else None,
            "all_median_deg": float(np.median(a[:, 3])),
            "n_start": int(len(start)), "n_all": int(len(a)),
            "all_median_by_block": {
                int(b): float(np.median(a[a[:, 0] == b][:, 3]))
                for b in sorted(set(a[:, 0].astype(int)))},
        }
    return out


def run_sequential(
    *,
    agent: NavAgent,
    val_envs: list[GridEnv],
    vectorhash: VectorHash,
    env_offsets: list[tuple[int, int]],
    cfg,
    device: torch.device,
    iters_per_block: int,
    max_steps: int,
    seed: int,
    deterministic: bool,
    oracle_store_at_goal: bool,
    oracle_lock_store_not_at_goal: bool,
    lock_store_after_goal: bool,
    store_trainer: "_StoreTrainer | None" = None,
    train_store_updates_per_rollout: int = 1,
    steer: dict | None = None,
    memory_factory=None,
) -> tuple[
    list[tuple[int, int, dict[int, dict]]],
    list[tuple[int, int, int]],
    dict[int, int],
]:
    """Outer continual protocol. Hopfield is created once and never reset.

    ``steer`` (from ``install_disp_head_steer``) is told before each trial
    whether that arena's goal is stored.

    Returns (trace, blocks, stored_at_goal_count). `blocks` end is inclusive.
    """
    agent.eval()
    N = len(val_envs)
    embed_dim = vectorhash.encoded_Phi.shape[2]
    # memory_backend='sensory_kv' (GRID_MLP_NAV_PLAN stage 2): the same one
    # never-reset memory, as a sensory key-value store.
    # memory_backend='none' (idea 3, GRID_MLP_NAV_PLAN §7.3): no memory at
    # all; the recurrent state is carried through every mini-episode instead.
    # Idea 4 (plan §7b.15): trained through lifetimes whose recurrent state runs
    # through every trial (rollout/lifetime.py), so it is evaluated that way too.
    idea4 = (bool(getattr(cfg.agent, "recurrent_memory_checkpoint", ""))
             or bool(getattr(cfg.agent, "trainable_memory", False)))
    carry = {"h": None} if (memory_backend.is_none(cfg) or idea4) else None
    if store_trainer is not None and carry is not None:
        raise ValueError("idea 3 has no store head to train")
    # memory_factory (--recurrent_memory, plan §7b.14): idea 4's trained
    # recurrent memory in place of idea 1's table, read by the same controller.
    hopfield = (memory_factory() if memory_factory is not None else
                None if carry is not None else
                memory_backend.kv_memory_with(cfg, [])
                if memory_backend.is_kv(cfg) else
                Hopfield(embed_dim, beta=cfg.hopfield.beta,
            storage_rule=cfg.hopfield.storage_rule, device=str(device)))
    rng = np.random.RandomState(seed)
    goal_in_mem: dict[int, bool] = {i: False for i in range(N)}
    stored_at_goal_count: dict[int, int] = {i: 0 for i in range(N)}

    trace: list[tuple[int, int, dict[int, dict]]] = []
    blocks: list[tuple[int, int, int]] = []
    cur_iter = 0
    for i in range(N):
        block_start = cur_iter
        block_bce_sum = 0.0
        block_bce_n = 0
        block_skipped = 0
        block_n_pos_total = 0
        block_n_neg_total = 0
        for _k in range(iters_per_block):
            inner: dict[int, dict] = {}
            for j in range(i + 1):
                env_j = val_envs[j]
                env_offset_j = env_offsets[j]
                allow_store = (j == i)
                if steer is not None:
                    steer.update(known=bool(goal_in_mem[j]), env=env_j,
                                 arena=j, block=i, t=0)
                if hasattr(hopfield, "tag"):              # idea 4 memory: diagnostics only
                    hopfield.tag(block=i, arena=j, goal=tuple(env_j.goal_location),
                                 known=bool(goal_in_mem[j]))
                reached, stg, ptg, sag, sog = mini_episode(
                    agent=agent, env=env_j, env_offset=env_offset_j,
                    vectorhash=vectorhash, hopfield=hopfield,
                    cfg=cfg, device=device,
                    local_idx=j, allow_store=allow_store,
                    max_steps=max_steps, rng=rng,
                    goal_in_mem=goal_in_mem,
                    stored_at_goal_count=stored_at_goal_count,
                    deterministic=deterministic,
                    oracle_store_at_goal=oracle_store_at_goal,
                    oracle_lock_store_not_at_goal=oracle_lock_store_not_at_goal,
                    lock_store_after_goal=lock_store_after_goal,
                    store_trainer=store_trainer,
                    carry=carry,
                )
                if store_trainer is not None:
                    info = store_trainer.end_episode_train(
                        train_store_updates_per_rollout
                    )
                    if info["skipped"]:
                        block_skipped += 1
                    else:
                        block_bce_sum += info["bce"]
                        block_bce_n += 1
                    block_n_pos_total += int(info["n_pos"])
                    block_n_neg_total += int(info["n_neg"])
                inner[j] = {
                    "reached": reached,
                    "steps_to_goal": stg,
                    "path_to_goal": ptg,
                    "stored_at_goal": sag,
                    "stored_off_goal": sog,
                }
            trace.append((cur_iter, i, inner))
            cur_iter += 1
        blocks.append((block_start, cur_iter - 1, i))
        line = (f"  block {i} done  cur_iter={cur_iter}  "
                f"hopfield_mem={0 if hopfield is None else hopfield.num_memories}  "
                f"goal_in_mem={goal_in_mem[i]}")
        if store_trainer is not None:
            mean_bce = (block_bce_sum / block_bce_n) if block_bce_n > 0 else float("nan")
            line += (f"  store_bce_mean={mean_bce:.4f}  "
                     f"trained={block_bce_n}  skipped={block_skipped}  "
                     f"n_pos={block_n_pos_total}  n_neg={block_n_neg_total}")
        print(line, flush=True)
        if hasattr(hopfield, "block_stats"):
            for j, r in hopfield.block_stats(i).items():
                print("    memory reads, arena %d: " % j + "  ".join(
                    f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}"
                    for k, v in r.items()), flush=True)

    return trace, blocks, stored_at_goal_count


def run_sequential_heldout(
    *,
    agent: NavAgent,
    val_envs: list[GridEnv],
    vectorhash: VectorHash,
    env_offsets: list[tuple[int, int]],
    cfg,
    device: torch.device,
    iters_per_block: int,
    max_steps: int,
    eval_max_steps: int,
    seed: int,
    deterministic: bool,
    oracle_store_at_goal: bool,
    oracle_lock_store_not_at_goal: bool,
    lock_store_after_goal: bool,
) -> tuple[list, list, dict[int, int], list]:
    """The controls' schedule (``baseline.py``), for the Hopfield agent.

    Each update is one store-allowed episode in the current env (cap
    ``max_steps``), the analogue of a control's one training rollout, followed
    by one held-out, no-store episode from a random start in every env seen
    so far (cap ``eval_max_steps``). Only the held-out episodes go in
    ``trace``, in the controls' schema, so one reader scores both; the
    training episodes go in the fourth return value.

    Held-out episodes draw starts from their own RNG stream, so evaluating
    cannot change the training episodes. Steps are numbered from 1 and blocks
    are ``[start, end_incl, env]``, as in the controls' histories.
    """
    agent.eval()
    N = len(val_envs)
    embed_dim = vectorhash.encoded_Phi.shape[2]
    hopfield = Hopfield(embed_dim, beta=cfg.hopfield.beta,
                        storage_rule=cfg.hopfield.storage_rule, device=str(device))
    rng = np.random.RandomState(seed)
    eval_rng = np.random.RandomState(seed + 1_000_003)
    goal_in_mem: dict[int, bool] = {i: False for i in range(N)}
    stored_at_goal_count: dict[int, int] = {i: 0 for i in range(N)}
    common = dict(agent=agent, vectorhash=vectorhash, hopfield=hopfield,
                  cfg=cfg, device=device, goal_in_mem=goal_in_mem,
                  stored_at_goal_count=stored_at_goal_count,
                  deterministic=deterministic,
                  oracle_store_at_goal=oracle_store_at_goal,
                  suppress_off_goal_stores=oracle_lock_store_not_at_goal,
                  lock_store_after_goal=lock_store_after_goal)

    trace, train_trace, blocks = [], [], []
    step = 1
    for i in range(N):
        block_start = step
        for _k in range(iters_per_block):
            tr = protocols.run_mini_episode(
                env=val_envs[i], env_offset=env_offsets[i], local_idx=i,
                allow_store=True, max_steps=max_steps, rng=rng, **common)
            train_trace.append([step, i, {"reached": tr.reached,
                                          "steps_to_goal": tr.steps_to_goal,
                                          "stored_at_goal": tr.stored_at_goal}])
            inner: dict[str, dict] = {}
            for j in range(i + 1):
                env_j = val_envs[j]
                rec = protocols.run_mini_episode(
                    env=env_j, env_offset=env_offsets[j], local_idx=j,
                    allow_store=False, max_steps=eval_max_steps, rng=eval_rng,
                    **common)
                optimal = float(optimal_path_to_goal(
                    np.asarray([rec.start_xy]), env_j.goal_location,
                    env_j.goal_radius, cfg.agent.movement_mode)[0])
                inner[str(j)] = {
                    "reached": rec.reached,
                    "steps_to_goal": rec.steps_to_goal,
                    "path_to_goal": rec.path_to_goal,
                    "optimal_to_goal": optimal if rec.reached else None,
                    "optimal_all": optimal,
                }
            trace.append([step, i, inner])
            step += 1
        blocks.append([block_start, step - 1, i])
        print(f"  block {i} done  step={step - 1}  "
              f"hopfield_mem={hopfield.num_memories}  "
              f"goal_in_mem={goal_in_mem[i]}", flush=True)
    return trace, blocks, stored_at_goal_count, train_trace


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    # I/O
    p.add_argument("--out", required=True,
                   help="Output history JSON path.")
    p.add_argument("--ckpt", required=True,
                   help="Phased checkpoint (final.pt from train_phased*.py).")
    p.add_argument("--run_name", default=None,
                   help="Recorded in metadata.run_name. Default: derived from --out.")
    # Cfg overrides
    p.add_argument("--encoder_override", default=None,
                   help="Override cfg.encoder_checkpoint from the ckpt.")
    p.add_argument("--device", default="cuda")
    p.add_argument("--n_envs", type=int, default=None,
                   help="Override cfg.num_val_envs (None = use ckpt's).")
    p.add_argument("--static_vectorhash", action="store_true",
                   help="Override cfg.vectorhash.static_vectorhash = True.")
    p.add_argument("--scaffold_cache", default=None,
                   help="Directory containing encoded_Phi.npy + meta.json from "
                        "prep_scaffold. If set: skip build_scaffold + "
                        "precompute_encoded_phi, load from disk instead. "
                        "Requires --static_vectorhash.")
    p.add_argument("--mmap", action="store_true",
                   help="When --scaffold_cache is set, mmap encoded_Phi.npy "
                        "(read-only) so parallel subruns share OS page-cache "
                        "pages instead of each holding a private copy.")
    # Protocol
    p.add_argument("--iters_per_block", type=int, default=800,
                   help="Outer iterations per env-block.")
    p.add_argument("--max_steps", type=int, default=100,
                   help="Mini-episode step cap.")
    p.add_argument("--seed", type=int, default=3000,
                   help="Base seed for the mini-episode RNG (iter k uses seed + k).")
    p.add_argument("--split", type=str, default="recorded",
                   help="Which validation envs to run on. 'recorded' (default) "
                        "is the run's own base_val from world.json. Otherwise "
                        "'trait=level' pairs over place/wall/goal, levels "
                        "same | held_out | ood; unnamed traits default to "
                        "held_out. Ignored when --env_seed is set, which is the "
                        "explicit baseline-matching path.")
    p.add_argument("--val_seed", type=int, default=0,
                   help="Seed for minting a --split env set.")
    p.add_argument("--val_size", type=int, default=None,
                   help="Mint the --split env set at this arena size instead "
                        "of the trained one (the size-OOD axis). Needs a "
                        "minted level, not 'recorded': the recorded set is a "
                        "fixed list of envs at the size they were built.")
    p.add_argument("--env_seed", type=int, default=None,
                   help="If set: rebuild val_envs with RandomState(env_seed) using "
                        "baseline-compatible draw order (no envs_per_world skip), "
                        "so iter k of agenthash matches iter k of baseline when "
                        "env_seed_base = baseline's --seed. If None: use the "
                        "ckpt's saved cfg.seed (legacy behavior).")
    p.add_argument("--num_full_iters", type=int, default=1,
                   help="Run the entire protocol N times with seeds [seed, "
                        "seed+1, ..., seed+N-1] (and env_seed+k when env_seed is "
                        "set). Plotter aggregates as mean ± 1σ across iters.")
    p.add_argument("--stochastic_policy", action="store_true",
                   help="Sample actions from the policy distribution instead "
                        "of using greedy argmax action selection.")
    p.add_argument("--follow_disp_head", action="store_true",
                   help="Idea 3 diagnostic (GRID_MLP_NAV_PLAN s7.6): in a trial "
                        "whose arena goal is already stored, every move goes at "
                        "full length along the agent's own displacement head; "
                        "arenas not yet found still search with the policy. The "
                        "ceiling of what the policy could do with the direction "
                        "its state holds.")
    p.add_argument("--probe_disp_head", action="store_true",
                   help="Idea 3 diagnostic: record, without steering, the angle "
                        "between the agent's displacement head and the straight "
                        "line to the goal at each step of a trial whose arena "
                        "goal is stored (2+ cells away); per-arena medians go "
                        "into metadata.disp_head_probe.")
    # Store-control flags
    p.add_argument("--lock_store_after_goal", action="store_true",
                   help="Once an env's goal has been stored, suppress further "
                        "stores in that env.")
    p.add_argument("--oracle_store_at_goal", action="store_true",
                   help="At goal: force store-fire (override agent's store head).")
    p.add_argument("--oracle_lock_store_not_at_goal", action="store_true",
                   help="Off goal: suppress all stores.")
    # Online store-head training
    p.add_argument("--train_store", action="store_true",
                   help="Train agent.store_head online via BCE during the "
                        "sequential rollout. Trunk + other heads stay frozen. "
                        "Composes with the oracle flags above (oracle gates "
                        "Hopfield writes; this gates store_head weights).")
    p.add_argument("--train_store_lr", type=float, default=3e-4,
                   help="Adam lr for store_head when --train_store is on.")
    p.add_argument("--train_store_updates_per_rollout", type=int, default=1,
                   help="BCE updates after each mini-episode (rollout). "
                        "Batch is the just-finished episode's per-step "
                        "(features, at_goal) pairs.")
    p.add_argument("--heldout_eval_steps", type=int, default=None,
                   help="Run the controls' schedule instead of the revisit "
                        "protocol: per update, one store-allowed episode in "
                        "the current env (cap --max_steps), then one held-out "
                        "no-store episode per seen env at this cap. See "
                        "run_sequential_heldout. Needs --num_full_iters 1.")
    p.add_argument("--recurrent_memory", default=None,
                   help="idea 4's trained memory (a train_protocol / train_experience "
                        "memory.pt) in place of an idea 1 checkpoint's sensory key-value "
                        "table (plan §7b.14); needs --oracle_store_at_goal")
    p.add_argument("--recurrent_c_scale", type=float, default=0.5,
                   help="c fed to the controller = sigmoid(logit) times this")
    p.add_argument("--recurrent_skip_stays", action="store_true",
                   help="step the recurrent memory only when the agent's cell changes "
                        "(its training walks move one cell every step)")
    p.add_argument("--record_memory", default=None,
                   help="with an idea 4 memory: write the agent's movement (arena, cell, "
                        "heading, store flag, known per read; goals) to this .npz, for "
                        "analysis/idea4/train_replay.py")
    p.add_argument("--goal_radius", type=float, default=None,
                   help="Override EnvConfig.goal_radius from the saved checkpoint. "
                        "Default: use the value saved at training time (or 0.5 for "
                        "checkpoints saved before the field was added).")
    args = p.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[agenthash] loading {args.ckpt}")
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg = cfg_from_checkpoint(ck["config"])
    if args.n_envs is not None:
        cfg.num_val_envs = int(args.n_envs)
    if args.static_vectorhash:
        cfg.vectorhash.static_vectorhash = True
    if args.goal_radius is not None:
        cfg.env.goal_radius = float(args.goal_radius)

    encoder_path = args.encoder_override or cfg.encoder_checkpoint
    encoder, enc_cfg, enc_gain = load_encoder(encoder_path, str(device))
    embed_dim = enc_cfg.out_dim
    if cfg.hopfield.beta is None:
        cfg.hopfield.beta = float(enc_gain)

    # Build the scaffold + encoded_Phi ONCE. Both depend only on
    # cfg.vectorhash.lambdas + the encoder, which are fixed across iters; only
    # val_envs and their offsets need to vary per-iter. Offsets are no longer
    # scaffold state, so re-placing per iter is a list rebuild and cannot
    # perturb gbook / encoded_Phi at all.
    if args.scaffold_cache is not None and not cfg.vectorhash.static_vectorhash:
        raise RuntimeError(
            "--scaffold_cache requires --static_vectorhash (the cache only "
            "stores encoded_Phi; the non-static assoc fit needs gbook too)"
        )

    torch.manual_seed(0)
    np.random.seed(0)
    if args.scaffold_cache is not None:
        # Cached path: skip the heavy scaffold build entirely. Works for both
        # env_seed-set (rebuild val_envs per iter) and env_seed-unset (rebuild
        # val_envs once via the build_eval_world draw order) flows.
        vh = VectorHash(cfg.vectorhash)
        _load_scaffold_cache(vh, args.scaffold_cache, cfg, mmap=args.mmap)
        spec = world_spec_for(args.ckpt) if args.env_seed is None else None
        if spec is not None:
            # The run recorded its world, so this is the same resolver every
            # eval CLI uses, handed the cached field instead of a rebuilt one.
            # Before 2026-09-13 this branch fell through to the RNG replay
            # below regardless of --split: a `--split place=ood` on a
            # generator run silently scored d0_base's legacy val set (same
            # seed, same skip loop), and nothing in the output said so.
            es = eval_env_set(cfg, encoder, str(device), ckpt_path=args.ckpt,
                              levels=gen.parse_levels(args.split),
                              val_seed=args.val_seed, spec=spec, field=vh,
                              size=args.val_size)
            val_envs, offsets = es["envs"], es["offsets"]
            r = es["report"]
            print(f"[agenthash] split={es['key']}: {len(val_envs)} envs"
                  + (f", place_gap>={r.get('min_place_gap_vs_train')} "
                     f"(margin {r.get('margin')})" if r else ""), flush=True)
        elif args.env_seed is None:
            if gen.parse_levels(args.split) is not None or args.val_size is not None:
                raise SystemExit(
                    f"--split {args.split} / --val_size {args.val_size} needs a "
                    f"world.json, and {args.ckpt} has none: the legacy replay "
                    "below cannot mint a level or a size.")
            # Mirror build_eval_world's val_env construction (rng skip + draws).
            rng = np.random.RandomState(cfg.seed)
            for _ in range(cfg.envs_per_world * cfg.num_worlds):
                rng.randint(0, 10_000_000)
            val_envs = [
                make_env(cfg.env, cfg.agent.movement_mode,
                         seed=int(rng.randint(0, 10_000_000)))
                for _ in range(cfg.num_val_envs)
            ]
            offsets = place_envs(cfg.num_val_envs, cfg.env.size, vh.Npos,
                                 np.random, placement="spread")
        else:
            val_envs = []      # rebuilt per iter below
            offsets = []       # ditto
    elif args.env_seed is None:
        # The shared resolver: the recorded world.json when the run has one, a
        # --split level minted from it, or the ckpt's training-time seed
        # conventions for runs predating the record. Envs constant across iters.
        val_envs, vh, offsets = eval_world_for_split(
            cfg, encoder, str(device), ckpt_path=args.ckpt, split=args.split,
            val_seed=args.val_seed, size=args.val_size)
    else:
        vh = VectorHash(cfg.vectorhash)
        vh.build_scaffold()
        vh.precompute_encoded_phi(encoder, cfg.fwhm_ratio, device=str(device))
        val_envs = []      # rebuilt per iter below
        offsets = []       # ditto

    agent = load_agent(cfg, ck["agent_state_dict"], embed_dim, device)
    steer = (install_disp_head_hooks(agent, cfg.env.max_action_norm,
                                     steer=args.follow_disp_head)
             if (args.follow_disp_head or args.probe_disp_head) else None)
    if steer is not None:
        print(f"[agenthash] displacement head: probe=True  "
              f"follow_disp_head={args.follow_disp_head}")

    n_full_iters = max(1, int(args.num_full_iters))
    print(f"[agenthash] iters_per_block={args.iters_per_block}  "
          f"max_steps={args.max_steps}  base_seed={args.seed}  "
          f"env_seed={args.env_seed}  num_full_iters={n_full_iters}")
    print(f"[agenthash] oracle_store_at_goal={args.oracle_store_at_goal}  "
          f"oracle_lock_store_not_at_goal={args.oracle_lock_store_not_at_goal}  "
          f"lock_store_after_goal={args.lock_store_after_goal}")
    print(f"[agenthash] stochastic_policy={args.stochastic_policy}")
    if args.train_store:
        print(f"[agenthash] train_store=True  lr={args.train_store_lr}  "
              f"updates_per_rollout={args.train_store_updates_per_rollout}")
    memory_factory = None
    # A controller trained around a frozen idea 4 memory (plan §7b.15) names
    # it in its config; --recurrent_memory overrides it.
    if not args.recurrent_memory and getattr(cfg.agent, "recurrent_memory_checkpoint", ""):
        args.recurrent_memory = cfg.agent.recurrent_memory_checkpoint
        args.recurrent_c_scale = float(getattr(cfg.agent, "recurrent_c_scale", 0.5))
    if args.recurrent_memory:
        if not memory_backend.is_kv(cfg):
            raise SystemExit("--recurrent_memory replaces an idea 1 checkpoint's sensory "
                             "key-value table; this checkpoint's memory_backend is "
                             f"{cfg.agent.memory_backend!r}")
        if not args.oracle_store_at_goal or args.train_store:
            raise SystemExit("--recurrent_memory writes only through the oracle store "
                             "(--oracle_store_at_goal, no --train_store)")
        from hopfield_nav.memory.recurrent_goal import RecurrentGoalMemory

        def memory_factory():
            return RecurrentGoalMemory(args.recurrent_memory, device=device,
                                       arena_size=cfg.env.size,
                                       c_scale=args.recurrent_c_scale,
                                       skip_stays=args.recurrent_skip_stays,
                                       record=args.record_memory or "")
        print(f"[agenthash] recurrent_memory={args.recurrent_memory}  "
              f"c_scale={args.recurrent_c_scale}  skip_stays={args.recurrent_skip_stays}")

    iter_traces: list[tuple[list, list]] = []
    iter_env_goals: list[list[list[int]]] = []
    iter_stored_at_goal: list[dict] = []
    iter_env_offsets: list[list[list[int]]] = []

    for k in range(n_full_iters):
        # Mini-episode RNG seed, varies per iter.
        seed_k = args.seed + k

        # When training the store head online, each --num_full_iters slot must
        # start from a fresh phase-A head (else iter k+1 inherits a partially
        # trained head from iter k, breaking seed independence).
        store_trainer: _StoreTrainer | None = None
        if args.train_store:
            agent.load_state_dict(ck["agent_state_dict"])
            agent.eval()
            store_trainer = _StoreTrainer(
                agent, lr=args.train_store_lr, device=device,
            )

        # Per-iter env rebuild (only when --env_seed is set).
        env_seed_k: int | None = None
        if args.env_seed is not None:
            env_seed_k = int(args.env_seed) + k
            # Seed global np.random so register_envs's spread-placement draws
            # vary per iter. env_rng is separate so per-env GridEnv seeds match
            # baseline's RandomState(env_seed_k) draw order.
            np.random.seed(env_seed_k)
            env_rng = np.random.RandomState(env_seed_k)
            val_envs = [
                make_env(cfg.env, cfg.agent.movement_mode,
                         seed=int(env_rng.randint(0, 10_000_000)))
                for _ in range(cfg.num_val_envs)
            ]
            # Re-place on the shared field: offsets are a property of this
            # env set, so nothing about gbook / encoded_Phi is touched.
            offsets = place_envs(cfg.num_val_envs, cfg.env.size, vh.Npos,
                                 np.random, placement="spread")

        if n_full_iters > 1:
            print(f"\n=== iter {k + 1}/{n_full_iters}  seed={seed_k}"
                  + (f"  env_seed={env_seed_k}" if env_seed_k is not None else "")
                  + " ===", flush=True)
        if k == 0 or args.env_seed is not None:
            for i, env in enumerate(val_envs):
                print(f"  env {i}: goal={env.goal_location}  "
                      f"offset={offsets[i]}")

        if args.heldout_eval_steps is not None:
            if n_full_iters != 1:
                raise SystemExit("--heldout_eval_steps writes one seed per "
                                 "file, like baseline.py: use --num_full_iters 1")
            trace, blocks, stored_at_goal_count, train_trace = (
                run_sequential_heldout(
                    agent=agent, val_envs=val_envs, vectorhash=vh,
                    env_offsets=offsets, cfg=cfg, device=device,
                    iters_per_block=args.iters_per_block,
                    max_steps=args.max_steps,
                    eval_max_steps=args.heldout_eval_steps,
                    seed=seed_k,
                    deterministic=(not args.stochastic_policy),
                    oracle_store_at_goal=args.oracle_store_at_goal,
                    oracle_lock_store_not_at_goal=(
                        args.oracle_lock_store_not_at_goal),
                    lock_store_after_goal=args.lock_store_after_goal))
            iter_traces.append((trace, blocks))
            iter_env_goals.append([list(env.goal_location) for env in val_envs])
            iter_env_offsets.append([list(offsets[i])
                                     for i in range(len(val_envs))])
            iter_stored_at_goal.append(
                {int(j): int(c) for j, c in stored_at_goal_count.items()})
            continue
        trace, blocks, stored_at_goal_count = run_sequential(
            agent=agent, val_envs=val_envs, vectorhash=vh, env_offsets=offsets,
            cfg=cfg, device=device,
            iters_per_block=args.iters_per_block,
            max_steps=args.max_steps,
            seed=seed_k,
            deterministic=(not args.stochastic_policy),
            oracle_store_at_goal=args.oracle_store_at_goal,
            oracle_lock_store_not_at_goal=args.oracle_lock_store_not_at_goal,
            lock_store_after_goal=args.lock_store_after_goal,
            store_trainer=store_trainer,
            train_store_updates_per_rollout=args.train_store_updates_per_rollout,
            steer=steer,
            memory_factory=memory_factory,
        )
        iter_traces.append((trace, blocks))
        iter_env_goals.append([list(env.goal_location) for env in val_envs])
        iter_env_offsets.append([list(offsets[i]) for i in range(len(val_envs))])
        iter_stored_at_goal.append(
            {int(j): int(c) for j, c in stored_at_goal_count.items()}
        )

    if args.heldout_eval_steps is not None:
        trace, blocks = iter_traces[0]
    else:
        trace, blocks = merge_iter_traces(iter_traces)
        train_trace = None
    run_name = args.run_name or os.path.splitext(os.path.basename(args.out))[0]
    history = {
        "metadata": {
            "model_class": "agenthash",
            "run_name": run_name,
            "n_envs": len(val_envs),
            # The size these envs actually are: --val_size can make it differ
            # from the config's, and the plotter's ceiling reads this.
            "env_size": (int(val_envs[0].size) if val_envs else cfg.env.size),
            "iters_per_block": args.iters_per_block,
            "max_steps": args.max_steps,
            "heldout_eval_steps": args.heldout_eval_steps,
            "x_axis_label": ("update" if args.heldout_eval_steps is not None
                             else "outer iteration"),
            "raw_metric_is_binary": True,
            "ckpt_path": args.ckpt,
            "num_full_iters": n_full_iters,
            "extra": {
                "encoder_path": encoder_path,
                "static_vectorhash": bool(cfg.vectorhash.static_vectorhash),
                "lock_store_after_goal": bool(args.lock_store_after_goal),
                "oracle_store_at_goal": bool(args.oracle_store_at_goal),
                "oracle_lock_store_not_at_goal": bool(args.oracle_lock_store_not_at_goal),
                "train_store": bool(args.train_store),
                "train_store_lr": float(args.train_store_lr),
                "train_store_updates_per_rollout": int(args.train_store_updates_per_rollout),
                "stochastic_policy": bool(args.stochastic_policy),
                "follow_disp_head": bool(args.follow_disp_head),
                "steered_steps": int(steer["n_steered"]) if steer is not None else 0,
                "disp_head_probe": (summarise_disp_head(steer["records"])
                                    if steer is not None else None),
                "base_seed": int(args.seed),
                "env_seed_base": int(args.env_seed) if args.env_seed is not None else None,
                "movement_mode": cfg.env.movement_mode,
                "goal_radius": float(cfg.env.goal_radius),
                "wall_resolution": int(getattr(cfg.env, "wall_resolution", 1)),
                "stored_at_goal_count_per_iter": iter_stored_at_goal,
                "env_goals_per_iter": iter_env_goals,
                "env_offsets_per_iter": iter_env_offsets,
            },
        },
        "trace": [
            [s, t, {str(k): v for k, v in inner.items()}]
            for s, t, inner in trace
        ],
        "blocks": [list(b) for b in blocks],
    }
    if train_trace is not None:
        history["train_trace"] = train_trace

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(history, f, indent=2)
    print(f"[agenthash] wrote {args.out}  "
          f"trace={len(trace)} steps  blocks={len(blocks)}")
    probe = history["metadata"].get("disp_head_probe")
    if probe:
        print("[agenthash] displacement head vs goal, median deg "
              "(trial start / all known steps):  " + "  ".join(
                  f"{k} {v['start_median_deg'] if v['start_median_deg'] is None else round(v['start_median_deg'])}"
                  f"/{round(v['all_median_deg'])}" for k, v in probe.items()))


if __name__ == "__main__":
    main()
