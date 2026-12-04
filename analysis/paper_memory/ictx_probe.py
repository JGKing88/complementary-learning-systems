"""The arena-identity probe on the in-context agent's state (B14, plan §2.7).

Plan §2.7: "a linear probe, trained on held-out lifetimes, decoding which
arena the agent is in from its state at the end of each block. If it fails,
the in-context agent's failures may be recognition rather than storage."
Runbook §4.4: "a linear classifier on block-end states, trained on held-out
lifetimes and scored on others". The design below is pre-registered in the
build notes (B14 section) and fixed by the constants of this module; a paper
probe run (kind ``probe``) refuses any other value.

**Lifetimes.** For each test set (protocol seeds 0 to 7, 30 arenas each) the
probe plays ``N_LIFETIMES`` = 24 lifetimes of its own. Lifetime l plays the
set's arenas in its own order, a permutation drawn from a PCG64 generator
seeded by a 128-bit blake2b hash of (``ORDER_TAG``, stream, protocol seed,
l, arena count), so an arena's identity is not tied to its block index as it
is in the protocol (where block k is arena k). Each lifetime runs the
protocol's store-allowed episodes on one carried state, exactly as the
in-context adapter runs them (``InContextAdapter``; a test checks the two
agree bit for bit on CPU): the schedule's episodes per arena, the store cap,
the episode start rule, the at-goal rule, sampled actions. Trial t (1-based,
counted over the lifetime) in arena a starts at
``testsets.start_cell(stream, p, "store", t, a, EPISODE_BASE + l)`` and draws
its actions from ``protocol.episode_rng`` of the same key, so no probe
episode shares a key with a protocol episode (those have episode 0 to 19).
No evaluation runs inside a lifetime, so nothing but the store-allowed
episodes touches the state.

**States and labels.** At the end of block b (after the block's last
store-allowed episode, its arrival pass included) the probe keeps the full
recurrent state, every layer, flattened to D = layers x hidden numbers. The
label is the arena of the block's last trial (on the default schedule the
block's own arena).

**Classifier.** For each set separately (the classes are that set's 30
arenas): lifetimes 0 to 15 train, 16 to 23 score. Features are standardised
by the training split's mean and standard deviation (a feature constant on
the training split keeps scale 1). The classifier is ridge regression onto
one-hot labels with an intercept, solved in the dual, with lambda = D (the
mean squared norm of a standardised training state), fixed in advance;
prediction is the argmax. The statistic is the accuracy pooled over the
eight sets' scored states (8 lifetimes x 30 blocks x 8 sets = 1920).

**Chance and its error.** Chance is 1/30 = 0.0333; its binomial standard
error is 0.0116 for one set (n = 240) and 0.0041 pooled (n = 1920). The
test: a null of ``N_PERMUTATIONS`` = 100 refits, each shuffling the labels
among the block ends of every training lifetime (seeded by
``PERMUTATION_TAG``), scored on the true labels, pooled over sets in the
same way. Arena identity is decodable if the pooled accuracy exceeds the
null's 99th percentile.

**Secondary readouts** (reported, not tested): the accuracy at lambda = D/10
and 10 D; the accuracy by block; the block index decoded from the same
states (30 classes, the same classifier); and recognition on revisits: from
a copy of the state at the end of blocks 9 and 29 (after 10 and 30 arenas),
one episode in each arena seen so far, keyed (stream, p, "blockend", the
1-based index of the block's last trial, arena, EPISODE_BASE + l), and the
state after its first and its fifth forward pass; the arena is decoded with
the same classifier, trained on the training lifetimes' episodes pooled over
both blocks (permutations within each lifetime and block). An episode that
arrives before its fifth pass gives its arrival-pass state, and the record
counts them.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import socket
import sys
import time
import traceback

import numpy as np
import torch

from . import paths, store, testsets
from . import protocol as P
from .agenthash_adapter import sample_actions
from .incontext_adapter import (InContextModel, check_arm, describe_model, policy_input,
                                reads_xi)
from .protocol import EVAL, STORE, Obs

PROBE = "arenaid"
PROBE_VERSION = 1
ORDER_TAG = "pm.ictx.probe.order.v1"
PERMUTATION_TAG = "pm.ictx.probe.perm.v1"
#: The episode field of every probe key is EPISODE_BASE + the lifetime index.
EPISODE_BASE = 1000
N_LIFETIMES = 24
N_TRAIN = 16
#: lambda = LAMBDA_PER_FEATURE x the number of features.
LAMBDA_PER_FEATURE = 1.0
LAMBDA_SENSITIVITY = (0.1, 10.0)
N_PERMUTATIONS = 100
NULL_QUANTILE = 0.99
#: Block indices (0-based) whose end states seed the recognition episodes.
RECOGNITION_BLOCKS = (9, 29)
#: Forward passes after which a recognition episode's state is kept.
RECOGNITION_PASSES = (1, 5)
TEST_SEEDS = tuple(range(8))
TEST_N_ARENAS = 30
STATES = "probe_states.npz"
RESULT = "probe.json"
DESIGN = {
    "lifetimes_per_set": N_LIFETIMES, "train_lifetimes": N_TRAIN,
    "order_tag": ORDER_TAG, "episode_base": EPISODE_BASE,
    "state": "the full recurrent state (layers x hidden) after the block's last "
             "store-allowed episode, its arrival pass included",
    "label": "the arena of the block's last trial",
    "classifier": "per set: standardise on the training split; ridge onto one-hot "
                  "labels with an intercept, dual form; argmax",
    "lambda_per_feature": LAMBDA_PER_FEATURE, "lambda_sensitivity": list(LAMBDA_SENSITIVITY),
    "statistic": "accuracy pooled over the sets' scored block ends",
    "null": "refits with the labels shuffled among the block ends of every training "
            "lifetime, scored on the true labels, pooled the same way",
    "n_permutations": N_PERMUTATIONS, "permutation_tag": PERMUTATION_TAG,
    "null_quantile": NULL_QUANTILE,
    "recognition_blocks": list(RECOGNITION_BLOCKS),
    "recognition_passes": list(RECOGNITION_PASSES),
}


class ProbeError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Lifetimes
# ---------------------------------------------------------------------------

def _seed(*parts) -> int:
    payload = "\x1f".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=16).digest(), "big")


def lifetime_order(stream: int, protocol_seed: int, lifetime: int,
                   n_arenas: int) -> np.ndarray:
    """The arrival order of lifetime ``lifetime``: arena indices, a permutation."""
    rng = np.random.Generator(np.random.PCG64(
        _seed(ORDER_TAG, int(stream), int(protocol_seed), int(lifetime), int(n_arenas))))
    return rng.permutation(int(n_arenas))


def lifetime_trials(order, schedule) -> list[tuple[int, int]]:
    """(block, arena index) of every trial, in order: ``schedule`` trials per
    arena, or the k10pass trial sequence (``protocol.k10pass_trials``) with
    arrival j mapped to ``order[j]``."""
    order = [int(a) for a in order]
    if schedule == P.K10PASS:
        return [(b, order[j]) for b, j in P.k10pass_trials(len(order))]
    if not (isinstance(schedule, int) and schedule > 0):
        raise ProbeError(f"schedule {schedule!r} is a positive number or {P.K10PASS!r}")
    return [(b, order[b]) for b in range(len(order)) for _ in range(schedule)]


def block_last_trials(trials) -> dict[int, int]:
    """Block -> the 1-based index of its last trial."""
    out = {}
    for t, (b, _) in enumerate(trials, start=1):
        out[b] = t
    return out


@dataclasses.dataclass
class Episode:
    """One episode of a row: its key's parts, cap and the Obs mode."""
    arena: P.Arena
    phase: str
    update: int
    episode: int
    cap: int
    mode: str
    tag: tuple | None = None        # keep the state at its end under this tag


@dataclasses.dataclass
class _Live:
    ep: Episode
    row: P.Row
    env: object
    rng: np.random.Generator
    t: int
    view: np.ndarray
    reward: float
    prev_action: np.ndarray
    prev_reward: float
    prev_disp: np.ndarray
    prev_xy: np.ndarray
    passes: int


def play_rows(model: InContextModel, queues: list[list[Episode]], keys: list[P.Keys],
              xi: list | None, *, h0: torch.Tensor | None = None,
              passes: tuple[int, ...] = (), on_step=None, trace=None) -> dict:
    """Play every row's episodes in order on the row's own carried state, all
    rows in one forward pass per step.

    Each episode follows ``protocol._play``: it starts at the key's start cell
    facing north with the previous inputs zeroed (``EPISODE_START_RULE``), the
    arrival step's forward pass is taken into the state and its action is not
    taken, and a capped episode ends after ``cap`` moves. The state carries
    from one episode of a row to the next (as ``InContextAdapter`` carries it
    across store-allowed episodes). ``h0`` (layers, rows, hidden) is every
    row's first state, zeros if None. ``passes``: keep each row's state after
    its n-th forward pass (counted from the row's start) for n in ``passes``,
    for rows of one episode. ``trace(rows, x, h, out)``, if given, sees every
    forward pass (for tests).

    Returns ``states`` {tag: (D,) float32} at the end of every tagged episode,
    ``pass_states`` {(row, n): (D,)} and ``early`` {(row, n): bool} (the
    episode ended before pass n, so its state is the arrival pass's),
    ``results`` (per row, the list of ``protocol.EpisodeResult``), and the
    forward passes and env steps taken.
    """
    from hopfield_nav.evaluation.protocols import env_xy_float
    from hopfield_nav.policy import channels
    from hopfield_nav.world.env import at_goal

    cfg = model.cfg
    specs = channels.channel_specs(cfg.agent, model.embed_dim, cfg.env.observation_size)
    L, Hd = int(cfg.agent.num_rnn_layers), int(cfg.agent.hidden_size)
    R = len(queues)
    dev = model.device
    if h0 is None:
        H = torch.zeros(L, R, Hd, device=dev)
    else:
        if tuple(h0.shape) != (L, R, Hd):
            raise ProbeError(f"h0 has shape {tuple(h0.shape)}, expected {(L, R, Hd)}")
        H = h0.to(dev).clone()
    if xi is not None and len(xi) != R:
        raise ProbeError(f"{len(xi)} xi tables for {R} rows")
    qi = [0] * R
    live: list[_Live | None] = [None] * R
    results: list[list] = [[] for _ in range(R)]
    states, pass_states, early = {}, {}, {}
    n_forward = n_env = 0

    def begin(r: int) -> None:
        ep = queues[r][qi[r]]
        row = keys[r].row(ep.arena, ep.phase, ep.update, ep.episode)
        env = ep.arena.new_env()
        env.set_position(row.start)
        env._heading_rad = 0.0                       # EPISODE_START_RULE
        if hasattr(env, "_last_displacement"):
            env._last_displacement = np.zeros(2, dtype=np.float64)
        live[r] = _Live(ep=ep, row=row, env=env, rng=P.episode_rng(*row.key), t=0,
                        view=env.obs(), reward=float(env.reward()),
                        prev_action=np.zeros(2, dtype=np.float32), prev_reward=0.0,
                        prev_disp=np.zeros(2, dtype=np.float64),
                        prev_xy=env_xy_float(env), passes=0)

    def end(r: int, reached: bool) -> bool:
        lv = live[r]
        a = lv.ep.arena
        results[r].append(P.EpisodeResult(
            arena=a.index, phase=lv.ep.phase, update=lv.ep.update, episode=lv.ep.episode,
            mode=lv.ep.mode, start=lv.row.start, reached=reached,
            steps=lv.t if reached else lv.ep.cap, path_len=float("nan"),
            optimal_len=P.optimal_len(lv.row.start, a.goal, a.goal_radius,
                                      a.movement_mode),
            final_cell=tuple(int(v) for v in lv.env.current_location)))
        if lv.ep.tag is not None:
            states[lv.ep.tag] = H[:, r].reshape(-1).float().cpu().numpy().copy()
        for n in passes:
            if lv.passes < n and (r, n) not in pass_states:
                pass_states[(r, n)] = H[:, r].reshape(-1).float().cpu().numpy().copy()
                early[(r, n)] = True
        qi[r] += 1
        if qi[r] < len(queues[r]):
            begin(r)
            return True
        live[r] = None
        return False

    active = [r for r in range(R) if queues[r]]
    for r in active:
        begin(r)
    with torch.no_grad():
        while active:
            obs = []
            for r in active:
                lv = live[r]
                obs.append(Obs(env=lv.env, arena=lv.ep.arena, t=lv.t,
                               at_goal=bool(at_goal(lv.env)), reward=lv.reward,
                               view=lv.view, heading=float(lv.env.heading),
                               prev_action=lv.prev_action.copy(),
                               prev_reward=lv.prev_reward,
                               prev_displacement=lv.prev_disp.copy(), rng=lv.rng,
                               mode=lv.ep.mode, key=lv.row.key))
            x = policy_input(specs, obs, None if xi is None else [xi[r] for r in active],
                             dev)
            idx = torch.as_tensor(active, dtype=torch.long, device=dev)
            h = H[:, idx].contiguous()
            out = model.agent(x, h)
            H[:, idx] = out[3]
            if trace is not None:
                trace(list(active), x, h, out)
            acts = sample_actions(out[0], [o.rng for o in obs])
            n_forward += len(active)
            still = []
            for n, r in enumerate(active):
                lv = live[r]
                lv.passes += 1
                if lv.passes in passes:
                    pass_states[(r, lv.passes)] = (
                        H[:, r].reshape(-1).float().cpu().numpy().copy())
                    early[(r, lv.passes)] = False
                if obs[n].at_goal:
                    if end(r, True):
                        still.append(r)
                    continue
                state = lv.env.step(acts[n])
                n_env += 1
                xy = env_xy_float(lv.env)
                lv.prev_disp = (np.array(lv.env._last_displacement, dtype=np.float64)
                                if hasattr(lv.env, "_last_displacement")
                                else np.asarray(xy - lv.prev_xy, dtype=np.float64))
                lv.prev_xy = xy
                lv.prev_action = np.array(acts[n], dtype=np.float32)
                lv.prev_reward = lv.reward
                lv.view = state.obs
                lv.reward = float(state.reward)
                lv.t += 1
                if lv.t >= lv.ep.cap:
                    if end(r, False):
                        still.append(r)
                    continue
                still.append(r)
            active = still
            if on_step is not None:
                on_step(n_forward, n_env)
    return {"states": states, "pass_states": pass_states, "early": early,
            "results": results, "forward_passes": n_forward, "env_steps": n_env}


@dataclasses.dataclass
class ProbeSet:
    """One set's arenas and xi tables (None for a noxi arm)."""
    protocol_seed: int
    arenas: list
    xi: object | None


def run_lifetimes(model: InContextModel, sets: list[ProbeSet], *, stream: int, schedule,
                  n_lifetimes: int = N_LIFETIMES, store_cap: int = P.STORE_CAP,
                  recognition_blocks=RECOGNITION_BLOCKS,
                  recognition_passes=RECOGNITION_PASSES, on_step=None) -> dict:
    """Every set's probe lifetimes in one batch, then the recognition
    episodes in a second batch. Returns the arrays ``probe_states.npz``
    holds (see ``STATE_ARRAYS``) and counts."""
    S, Lt = len(sets), int(n_lifetimes)
    K = len(sets[0].arenas)
    if any(len(s.arenas) != K for s in sets):
        raise ProbeError("every set must have the same number of arenas")
    queues, keys, xi, meta = [], [], [], []
    orders = np.zeros((S, Lt, K), dtype=np.int64)
    for si, s in enumerate(sets):
        for lt in range(Lt):
            order = lifetime_order(stream, s.protocol_seed, lt, K)
            orders[si, lt] = order
            trials = lifetime_trials(order, schedule)
            last = block_last_trials(trials)
            q = []
            for t, (b, a) in enumerate(trials, start=1):
                q.append(Episode(arena=s.arenas[a], phase=P.PHASE_STORE,
                                 update=t, episode=EPISODE_BASE + lt, cap=int(store_cap),
                                 mode=STORE, tag=("blockend", si, lt, b)
                                 if last[b] == t else None))
            queues.append(q)
            keys.append(P.Keys(stream, s.protocol_seed))
            xi.append(s.xi)
            meta.append((si, lt, trials, last))
    use_xi = None if all(x is None for x in xi) else xi
    t0 = time.time()
    out = play_rows(model, queues, keys, use_xi, on_step=on_step)
    lifetime_wall = time.time() - t0
    D = next(iter(out["states"].values())).shape[0]
    states = np.zeros((S, Lt, K, D), dtype=np.float32)
    labels = np.zeros((S, Lt, K), dtype=np.int64)
    reached = np.zeros((S, Lt, K), dtype=np.float64)        # success share per block
    steps = np.zeros((S, Lt, K), dtype=np.float64)          # mean steps per block
    for r, (si, lt, trials, last) in enumerate(meta):
        res = out["results"][r]
        for b in range(K):
            states[si, lt, b] = out["states"][("blockend", si, lt, b)]
            labels[si, lt, b] = trials[last[b] - 1][1]
        blk = np.array([b for b, _ in trials])
        ok = np.array([e.reached for e in res], dtype=np.float64)
        st = np.array([e.steps for e in res], dtype=np.float64)
        for b in range(K):
            reached[si, lt, b] = ok[blk == b].mean()
            steps[si, lt, b] = st[blk == b].mean()

    # recognition: from a copy of the block-end state, one episode per seen arena
    rec_blocks = [b for b in recognition_blocks if b < K]
    rq, rkeys, rxi, rmeta, h0 = [], [], [], [], []
    for r, (si, lt, trials, last) in enumerate(meta):
        arrivals = [int(a) for a in orders[si, lt]]
        for b in rec_blocks:
            for a in arrivals[:b + 1]:              # every arena seen by block b's end
                rq.append([Episode(arena=sets[si].arenas[a], phase=P.PHASE_BLOCKEND,
                                   update=last[b], episode=EPISODE_BASE + lt,
                                   cap=max(recognition_passes), mode=EVAL)])
                rkeys.append(P.Keys(stream, sets[si].protocol_seed))
                rxi.append(sets[si].xi)
                rmeta.append((si, lt, b, a))
                h0.append(states[si, lt, b])
    rec = {}
    if rq:
        L, Hd = int(model.cfg.agent.num_rnn_layers), int(model.cfg.agent.hidden_size)
        h0t = torch.from_numpy(np.stack(h0)).view(len(rq), L, Hd).permute(1, 0, 2)
        t0 = time.time()
        ro = play_rows(model, rq, rkeys, None if use_xi is None else rxi,
                       h0=h0t.contiguous(), passes=tuple(recognition_passes))
        rec_wall = time.time() - t0
        rec = {
            "rec_meta": np.array(rmeta, dtype=np.int64),      # (n, 4): set, lifetime, block, arena
            "rec_states": np.stack([np.stack([ro["pass_states"][(i, n)]
                                              for n in recognition_passes])
                                    for i in range(len(rq))]).astype(np.float32),
            "rec_early": np.array([[ro["early"][(i, n)] for n in recognition_passes]
                                   for i in range(len(rq))], dtype=bool),
            "rec_passes": np.array(recognition_passes, dtype=np.int64),
        }
    else:
        rec_wall = 0.0
    return {"states": states, "labels": labels, "orders": orders,
            "protocol_seeds": np.array([s.protocol_seed for s in sets], dtype=np.int64),
            "reached": reached, "steps": steps, **rec,
            "_counts": {"forward_passes": out["forward_passes"],
                        "env_steps": out["env_steps"],
                        "lifetime_wall_s": round(lifetime_wall, 1),
                        "recognition_wall_s": round(rec_wall, 1),
                        "n_episodes": int(sum(len(q) for q in queues)),
                        "n_recognition_episodes": len(rq)}}


# ---------------------------------------------------------------------------
# The classifier
# ---------------------------------------------------------------------------

def standardise(train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Both splits scaled by the training split's mean and standard deviation
    (a feature constant on the training split keeps scale 1)."""
    train = np.asarray(train, dtype=np.float64)
    test = np.asarray(test, dtype=np.float64)
    mu = train.mean(0)
    sd = train.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    return (train - mu) / sd, (test - mu) / sd


def ridge_predict(Xtr: np.ndarray, Ys: list[np.ndarray], Xte: np.ndarray,
                  lam: float) -> list[np.ndarray]:
    """For each one-hot target matrix in ``Ys`` (n_train, C): ridge with an
    intercept, solved in the dual, (K + lam I) A = Y - mean(Y), and the
    scores Xte Xtr^T A + mean(Y), (n_test, C). One solve serves every Y."""
    Kmat = Xtr @ Xtr.T
    n = Kmat.shape[0]
    means = [Y.mean(0, keepdims=True) for Y in Ys]
    rhs = np.concatenate([Y - m for Y, m in zip(Ys, means)], axis=1)
    A = np.linalg.solve(Kmat + float(lam) * np.eye(n), rhs)
    S = (Xte @ Xtr.T) @ A
    out, c0 = [], 0
    for Y, m in zip(Ys, means):
        c = Y.shape[1]
        out.append(S[:, c0:c0 + c] + m)
        c0 += c
    return out


def _onehot(y: np.ndarray, C: int) -> np.ndarray:
    Y = np.zeros((len(y), C), dtype=np.float64)
    Y[np.arange(len(y)), y] = 1.0
    return Y


def decode(X: np.ndarray, y: np.ndarray, lifetime: np.ndarray, group: np.ndarray,
           n_classes: int, train_lifetimes, *, lam_scale: float = LAMBDA_PER_FEATURE,
           n_perm: int = 0, perm_seed: tuple = ()) -> dict:
    """Train on the samples of ``train_lifetimes``, score the others.

    ``group``: the null shuffles labels among the training samples of one
    group (a lifetime, or a lifetime and block). Returns the accuracy, the
    number scored, the per-lifetime accuracies, the predictions on the scored
    samples and, with ``n_perm``, the null accuracies.
    """
    X = np.asarray(X).reshape(len(y), -1)
    tr = np.isin(lifetime, list(train_lifetimes))
    te = ~tr
    Xtr, Xte = standardise(X[tr], X[te])
    lam = lam_scale * X.shape[1]
    ytr, yte = y[tr], y[te]
    Ys = [_onehot(ytr, n_classes)]
    g = group[tr]
    for p in range(n_perm):
        rng = np.random.Generator(np.random.PCG64(_seed(PERMUTATION_TAG, *perm_seed, p)))
        yp = ytr.copy()
        for gv in np.unique(g):
            m = np.flatnonzero(g == gv)
            yp[m] = yp[m[rng.permutation(len(m))]]
        Ys.append(_onehot(yp, n_classes))
    scores = ridge_predict(Xtr, Ys, Xte, lam)
    pred = scores[0].argmax(1)
    hit = pred == yte
    lt = lifetime[te]
    return {"acc": float(hit.mean()), "n": int(te.sum()),
            "per_lifetime": {int(v): float(hit[lt == v].mean()) for v in np.unique(lt)},
            "pred": pred, "hit": hit,
            "null": np.array([float((s.argmax(1) == yte).mean()) for s in scores[1:]])}


def _chance(K: int, n: int) -> dict:
    p = 1.0 / K
    return {"chance": p, "chance_se": float(np.sqrt(p * (1 - p) / n))}


def _pooled(per_set: list[dict], K: int) -> dict:
    n = sum(d["n"] for d in per_set)
    acc = sum(d["acc"] * d["n"] for d in per_set) / n
    lts = [v for d in per_set for v in d["per_lifetime"].values()]
    out = {"acc": float(acc), "n": int(n), **_chance(K, n),
           "se_over_scored_lifetimes": float(np.std(lts, ddof=1) / np.sqrt(len(lts)))
           if len(lts) > 1 else None}
    if len(per_set[0]["null"]):
        null = sum(d["null"] * d["n"] for d in per_set) / n
        out.update({"null_mean": float(null.mean()),
                    f"null_q{int(NULL_QUANTILE * 100)}": float(np.quantile(null,
                                                                          NULL_QUANTILE)),
                    "p_permutation": float((1 + np.sum(null >= acc)) / (1 + len(null))),
                    "decodable": bool(acc > np.quantile(null, NULL_QUANTILE))})
    return out


def analyse(arrays: dict, *, n_train: int = N_TRAIN, n_perm: int = N_PERMUTATIONS,
            stream: int = 0) -> dict:
    """The pre-registered readouts from ``probe_states.npz``'s arrays."""
    states, labels = arrays["states"], arrays["labels"]
    S, Lt, K, D = states.shape
    train = range(n_train)
    lifetime = np.repeat(np.arange(Lt), K)
    block = np.tile(np.arange(K), Lt)
    seeds = [int(v) for v in arrays["protocol_seeds"]]
    out: dict = {"n_sets": S, "lifetimes_per_set": Lt, "train_lifetimes": n_train,
                 "n_arenas": K, "features": D,
                 "lambda": LAMBDA_PER_FEATURE * D}

    def per_set(target_fn, scale, perm, tag):
        res = []
        for si in range(S):
            X = states[si].reshape(Lt * K, D)
            y = target_fn(si)
            res.append(decode(X, y, lifetime, lifetime, K, train, lam_scale=scale,
                              n_perm=perm, perm_seed=(tag, stream, seeds[si])))
        return res

    ident = per_set(lambda si: labels[si].reshape(-1), LAMBDA_PER_FEATURE, n_perm, "ident")
    out["primary"] = _pooled(ident, K)
    out["per_set"] = [{"protocol_seed": seeds[si], "acc": d["acc"], "n": d["n"]}
                      for si, d in enumerate(ident)]
    hit_by_block = np.zeros(K)
    n_by_block = np.zeros(K)
    for d in ident:
        b = block[~np.isin(lifetime, list(train))]
        np.add.at(hit_by_block, b, d["hit"])
        np.add.at(n_by_block, b, 1)
    out["acc_by_block"] = [float(v) for v in hit_by_block / np.maximum(n_by_block, 1)]
    out["sensitivity"] = {}
    for s in LAMBDA_SENSITIVITY:
        out["sensitivity"][f"lambda_x{s:g}"] = _pooled(
            per_set(lambda si: labels[si].reshape(-1), LAMBDA_PER_FEATURE * s, 0, "sens"),
            K)["acc"]
    out["block_position"] = _pooled(per_set(lambda si: block, LAMBDA_PER_FEATURE, 0, "pos"),
                                    K)
    out["store_success_by_block"] = [float(v) for v in arrays["reached"].mean((0, 1))]
    out["store_steps_by_block"] = [float(v) for v in arrays["steps"].mean((0, 1))]

    if "rec_meta" in arrays and len(arrays["rec_meta"]):
        meta, rs = arrays["rec_meta"], arrays["rec_states"]
        passes = [int(v) for v in arrays["rec_passes"]]
        rec = {"early_arrivals": {f"pass{n}": int(arrays["rec_early"][:, i].sum())
                                  for i, n in enumerate(passes)},
               "n_episodes": int(len(meta))}
        for i, n in enumerate(passes):
            per = []
            per_b = {}
            for si in range(S):
                m = meta[:, 0] == si
                lt, b, a = meta[m, 1], meta[m, 2], meta[m, 3]
                d = decode(rs[m, i], a, lt, lt * 1000 + b, K, train,
                           n_perm=n_perm, perm_seed=("rec", n, stream, seeds[si]))
                per.append(d)
                te_b = b[~np.isin(lt, list(train))]
                for bv in np.unique(te_b):
                    h = d["hit"][te_b == bv]
                    per_b.setdefault(int(bv), []).append((h.sum(), len(h)))
            rec[f"pass{n}"] = _pooled(per, K)
            rec[f"pass{n}"]["acc_by_block"] = {
                str(bv): float(sum(h for h, _ in v) / sum(c for _, c in v))
                for bv, v in sorted(per_b.items())}
        out["recognition"] = rec
    return out


STATE_ARRAYS = ("states", "labels", "orders", "protocol_seeds", "reached", "steps",
                "rec_meta", "rec_states", "rec_early", "rec_passes")


# ---------------------------------------------------------------------------
# One probe run in the store
# ---------------------------------------------------------------------------

def probe_name(schedule) -> str:
    return f"{PROBE}-{schedule}"


def _parent(rid: store.RunId, pretraining: str | None, checkpoint: str | None) -> P.Parent:
    """The checkpoint the probe reads, under the protocol's rule
    (``protocol.resolve_parent`` on the protocol id of the probe's training
    and label)."""
    prefix = f"{rid.kind}--" if rid.kind in store.NONPAPER_KINDS else ""
    as_protocol = f"{prefix}{rid.training_id}@{rid.checkpoint}--1x1--p0"
    return P.resolve_parent(as_protocol, pretraining=pretraining, checkpoint=checkpoint)


def probe_run(run_id: str, *, schedule, protocol_seeds=TEST_SEEDS,
              n_arenas: int = TEST_N_ARENAS, n_lifetimes: int = N_LIFETIMES,
              n_train: int = N_TRAIN, n_perm: int = N_PERMUTATIONS,
              checkpoint: str | None = None, pretraining: str | None = None,
              device: str = "cuda", log: str | None = None,
              model: InContextModel | None = None, xi: dict | None = None) -> dict:
    """Plan, run and complete one arena-identity probe in the store.

    The run id is ``{training}@{label}--probe-arenaid-{schedule}`` (or after
    ``smoke--``). A paper probe (kind ``probe``) runs the pre-registered
    design only: the eight test sets at 30 arenas, 24 lifetimes, 16 to train,
    100 permutations, from a clean commit. It writes ``probe_states.npz`` and
    ``probe.json`` and moves to complete; any error ends it failed with
    ``protocol.end_cause_of``. ``model`` reuses a loaded model; ``xi`` maps a
    protocol seed to its xi tables (default: ``xi_tables.load``).
    """
    rid = store.parse_run_id(run_id)
    if rid.shape != "probe":
        raise ProbeError(f"{run_id} is a {rid.shape} id, not a probe's")
    if store.model_family(rid.model) != "ictx":
        raise ProbeError(f"{run_id}: the arena-identity probe reads in-context models")
    schedule = schedule if schedule == P.K10PASS else int(schedule)
    if rid.probe != probe_name(schedule):
        raise ProbeError(f"{run_id}: the probe is {rid.probe!r}, but schedule {schedule} "
                         f"names {probe_name(schedule)!r}")
    paper = rid.kind not in store.NONPAPER_KINDS
    design = (tuple(protocol_seeds), int(n_arenas), int(n_lifetimes), int(n_train),
              int(n_perm))
    if paper and design != (TEST_SEEDS, TEST_N_ARENAS, N_LIFETIMES, N_TRAIN, N_PERMUTATIONS):
        raise ProbeError(f"{run_id}: a paper probe runs the pre-registered design "
                         f"(sets {TEST_SEEDS}, {TEST_N_ARENAS} arenas, {N_LIFETIMES} "
                         f"lifetimes, {N_TRAIN} to train, {N_PERMUTATIONS} permutations), "
                         f"not {design}")
    if not 0 < n_train < n_lifetimes:
        raise ProbeError(f"n_train {n_train} must leave lifetimes to score")
    numerics = P.set_numerics()
    parent = _parent(rid, pretraining, checkpoint)
    if model is None:
        model = InContextModel.load(parent.path, device=device)
    if model.checkpoint_sha256 is not None and model.checkpoint_sha256 != parent.sha256:
        raise ProbeError(f"{run_id}: the model's file has sha256 {model.checkpoint_sha256}, "
                         f"the parent recorded {parent.sha256}")
    check_arm(model.cfg, rid.arm)
    stream = rid.seed
    sets, testset_hashes = [], {}
    for p in protocol_seeds:
        kind = testsets.kind_of(p)
        specs = testsets.load(stream, p, kind, n_arenas)
        arenas = P.build_arenas(specs, model.cfg.env, model.cfg.agent.movement_mode,
                                P.GOAL_RADIUS)
        tables = None
        if reads_xi(model.cfg):
            from . import xi_tables
            tables = (xi[p] if xi is not None and p in xi
                      else xi_tables.load(stream, kind, p, n_arenas))
            for a in arenas:
                if tables.arenas[a.index] != a.spec:
                    raise ProbeError(f"set {p}, arena {a.index}: the xi table holds "
                                     "another arena")
        sets.append(ProbeSet(protocol_seed=int(p), arenas=arenas, xi=tables))
        testset_hashes[str(p)] = testsets.set_sha256(stream, p, kind)
    config = {
        "probe": PROBE, "probe_version": PROBE_VERSION, "design": DESIGN,
        "stream": stream, "protocol_seeds": [int(p) for p in protocol_seeds],
        "n_arenas": int(n_arenas), "schedule": schedule,
        "lifetimes_per_set": int(n_lifetimes), "train_lifetimes": int(n_train),
        "n_permutations": int(n_perm), "store_cap": P.STORE_CAP,
        "goal_radius": P.GOAL_RADIUS, "sampled": True,
        "testset_hashes": testset_hashes, "pretraining": parent.pretraining,
        "checkpoint": parent.path, "checkpoint_sha256": parent.sha256,
        "train_config": parent.manifest.get("config"),
        "adapter": {k: v for k, v in describe_model(model.raw_config, parent.path).items()
                    if k != "config_keys"},
        "start_cell_tag": testsets.START_CELL_TAG, "action_rng_tag": P.ACTION_RNG_TAG,
        "episode_start_rule": P.EPISODE_START_RULE, **numerics,
    }
    code = P._git_code()
    if paper and not (code.get("sha") and code.get("dirty") is False):
        raise ProbeError(f"{run_id}: a paper probe runs from a clean commit, not {code}")
    fields = {"config": config, "model": "ictx", "stream": stream, "code": code,
              "note": None if paper else "smoke probe"}
    d = paths.run_dir(run_id)
    store.plan_run(run_id, rid.kind, fields)
    if log:
        store.link_log(d, log)
    hb = store.Heartbeat(d)
    t0 = time.time()
    seen = {"env": 0}
    try:
        store.set_status(d, "running", job=os.environ.get("SLURM_JOB_ID"),
                         host=socket.gethostname(), gpu=store.GPU().name())
        hb.beat(update=0, env_steps=0, force=True, phase="start")

        def on_step(n_forward, n_env):
            seen["env"] = n_env
            hb.beat(update=0, env_steps=n_env, elapsed_s=round(time.time() - t0, 1))

        arrays = run_lifetimes(model, sets, stream=stream, schedule=schedule,
                               n_lifetimes=n_lifetimes, on_step=on_step)
        counts = arrays.pop("_counts")
        seen["env"] = counts["env_steps"]
        store.atomic_write_npz(d / STATES, arrays)
        result = analyse(arrays, n_train=n_train, n_perm=n_perm, stream=stream)
        gpu = None
        if model.device.type == "cuda":
            gpu = {"name": torch.cuda.get_device_name(model.device),
                   "max_allocated_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 3),
                   "max_reserved_gb": round(torch.cuda.max_memory_reserved() / 2 ** 30, 3)}
        store.atomic_write_json(d / RESULT, {
            "run_id": run_id, "design": DESIGN, "result": result, "counts": counts,
            "wall_s": round(time.time() - t0, 1), "gpu": gpu})
        hb.beat(update=0, env_steps=counts["env_steps"], force=True, phase="done")
        return store.set_status(d, "complete", env_steps=counts["env_steps"])
    except BaseException as exc:
        reason = f"{type(exc).__name__}: {exc}\n" + traceback.format_exc()[-1500:]
        if store.read_manifest(d)["status"] == "running":
            cause = ("signal" if isinstance(exc, KeyboardInterrupt)
                     else P.end_cause_of(exc))
            store.set_status(d, "killed" if isinstance(exc, KeyboardInterrupt) else "failed",
                             reason=reason[:2000], env_steps=seen["env"], cause=cause)
        raise


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m analysis.paper_memory.ictx_probe",
        description="Run the arena-identity probe on an in-context checkpoint into the "
                    "results store (PM_ROOT overrides the store's root), or analyse a "
                    "states file again.")
    p.add_argument("--run-id")
    p.add_argument("--episodes", help="store-allowed episodes per arena, or k10pass")
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--pretraining", default=None)
    p.add_argument("--protocol-seeds", default=",".join(str(s) for s in TEST_SEEDS))
    p.add_argument("--n-arenas", type=int, default=TEST_N_ARENAS)
    p.add_argument("--lifetimes", type=int, default=N_LIFETIMES)
    p.add_argument("--train-lifetimes", type=int, default=N_TRAIN)
    p.add_argument("--permutations", type=int, default=N_PERMUTATIONS)
    p.add_argument("--device", default="cuda")
    p.add_argument("--log", default=None)
    p.add_argument("--analyse", default=None, metavar="STATES_NPZ",
                   help="print the readouts of a probe_states.npz and exit")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.analyse:
        with np.load(args.analyse) as z:
            arrays = {k: z[k] for k in z.files}
        print(json.dumps(analyse(arrays, n_train=args.train_lifetimes,
                                 n_perm=args.permutations), indent=1))
        return 0
    if not (args.run_id and args.episodes):
        raise SystemExit("--run-id and --episodes are required")
    from .incontext_adapter import parse_episodes
    t0 = time.time()
    m = probe_run(args.run_id, schedule=parse_episodes(args.episodes),
                  protocol_seeds=[int(s) for s in args.protocol_seeds.split(",")],
                  n_arenas=args.n_arenas, n_lifetimes=args.lifetimes,
                  n_train=args.train_lifetimes, n_perm=args.permutations,
                  checkpoint=args.checkpoint, pretraining=args.pretraining,
                  device=args.device, log=args.log)
    res = json.loads((paths.run_dir(m["run_id"]) / RESULT).read_text())
    print(f"[probe] {m['run_id']}  {m['status']}  wall={time.time() - t0:.1f}s  "
          f"primary={json.dumps(res['result']['primary'])}  counts={res['counts']}  "
          f"gpu={res['gpu']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
