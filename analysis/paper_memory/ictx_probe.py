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

**Round 2.** A paper probe runs as one part per test set
(``...--probe-arenaid-{schedule}-p{P}``, ``probe_run``) and a pool
(``...--probe-arenaid-{schedule}``, ``pool_run``) that checks the eight parts
and analyses their concatenated states. The block-end readout cannot fail
(the block's last input already names the arena), so two more designs are
built and pre-registered in the build notes: (a) recognition at the first
pass of a revisit as the primary readout, with chance 1/(b+1) per episode at
block b, which an echo of the block-end arena also scores; (b) the same
classifier on the zero-state network's state after one pass on the
readout's last input, with the state's gain over it as a paired sign-flip
test over the scored lifetimes. ``analyse`` computes both readouts and both
tests; ``PRIMARY_READOUT`` and ``PRIMARY_GAIN_TEST`` pick the verdict and
stay at round 1's design until Jack decides.

**Round 3** (``PROBE_VERSION`` 3). The recognition gain counts revisits only
(episodes in an arena other than the block-end arena), as ``acc_revisits``
does, so the echo cannot carry it. A paper pool runs from its parts' own
commit, so the pooled analysis is the code the parts ran. ``pool_problems``
compares a pool's recorded states sha256 with its parts' current files (a
part rerun after its pool leaves the pool stale). A part's ``probe.json``
says it is a part analysis and calls its verdict ``part_verdict``.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import re
import signal
import socket
import sys
import time
import traceback

import numpy as np
import torch

from . import paths, store, testsets, xi_tables
from . import protocol as P
from .agenthash_adapter import sample_actions
from .incontext_adapter import (InContextModel, check_arm, describe_model, policy_input,
                                reads_xi)
from .protocol import EVAL, STORE, Obs

PROBE = "arenaid"
#: 2 (round 2): runs in parts, one per test set, pooled by ``pool_run``; the
#: states file keeps the inputs, the zero-state controls and the stream.
#: 3 (round 3): the recognition gain counts revisits only; a part's
#: probe.json is labelled a part analysis.
PROBE_VERSION = 3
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
#: The readouts either of which can be the primary one (round 2, G2):
#: ``blockend`` (round 1's pre-registered readout: identity from the block-end
#: state) or ``recognition`` (identity from the state after the first pass of
#: a revisit, design (a)). Jack decides at R2; until then the default stays
#: round 1's.
READOUTS = ("blockend", "recognition")
PRIMARY_READOUT = "blockend"
#: Whether the primary verdict also needs design (b)'s gain over the
#: zero-state control. Off until Jack decides (round 1's test stands).
PRIMARY_GAIN_TEST = False
#: The gain test of design (b): a paired sign-flip test over the scored
#: lifetimes of the state's accuracy minus the zero-state control's.
GAIN_TAG = "pm.ictx.probe.gain.v1"
GAIN_FLIPS = 10_000
GAIN_ALPHA = 0.01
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
    "parts": "one run per test set (24 lifetimes); pool_run pools the eight parts "
             "before any analysis",
    "readouts": list(READOUTS),
    "recognition_chance": "1/(b+1) per episode at block b (always predicting the "
                          "block-end arena scores the same); pooled over the scored "
                          "episodes",
    "control": "the zero-state network's state after one pass on the readout's last "
               "input (the block's last forward pass; a revisit's first), decoded by "
               "the same classifier; the input alone as a secondary control",
    "gain_test": "per scored lifetime, the state's accuracy minus the control's (for "
                 "recognition over its revisits only, the episodes outside the "
                 "block-end arena, as acc_revisits counts them); the mean over "
                 "lifetimes; a one-sided paired sign-flip test",
    "gain_flips": GAIN_FLIPS, "gain_tag": GAIN_TAG, "gain_alpha": GAIN_ALPHA,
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
              passes: tuple[int, ...] = (), keep_inputs: bool = False, on_step=None,
              trace=None, on_forward=None) -> dict:
    """Play every row's episodes in order on the row's own carried state, all
    rows in one forward pass per step.

    Each episode follows ``protocol.play``: it starts at the key's start cell
    facing north with the previous inputs zeroed (``EPISODE_START_RULE``), the
    arrival step's forward pass is taken into the state and its action is not
    taken, and a capped episode ends after ``cap`` moves. The state carries
    from one episode of a row to the next (as ``InContextAdapter`` carries it
    across store-allowed episodes). ``h0`` (layers, rows, hidden) is every
    row's first state, zeros if None. ``passes``: keep each row's state after
    its n-th forward pass (counted from the row's start) for n in ``passes``,
    for rows of one episode. ``keep_inputs``: also keep the input x of every
    tagged episode's last forward pass and of each kept pass (round 2, G2).
    ``trace(rows, x, h, out)``, if given, sees every forward pass (for tests).
    ``on_forward(rows, obs, x, out, acts)``, if given, sees every forward pass
    after its actions are drawn and before any env steps: the rows that took
    it, their ``Obs`` (each env still at the position the pass read), the
    input, the policy's outputs (``out[3]`` is the new state) and the sampled
    actions. It reads and changes nothing the episodes use (B21's goal
    decoder records steps through it).

    Returns ``states`` {tag: (D,) float32} at the end of every tagged episode,
    ``pass_states`` {(row, n): (D,)} and ``early`` {(row, n): bool} (the
    episode ended before pass n, so its state is the arrival pass's), with
    ``keep_inputs`` ``inputs`` {tag: (input_dim,)} and ``pass_inputs``
    {(row, n): (input_dim,)} (an early episode's is its last pass's),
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
    inputs, pass_inputs = {}, {}
    last_x = (torch.zeros(R, sum(s.width for s in specs), device=dev) if keep_inputs
              else None)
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
            if keep_inputs:
                inputs[lv.ep.tag] = last_x[r].float().cpu().numpy().copy()
        for n in passes:
            if lv.passes < n and (r, n) not in pass_states:
                pass_states[(r, n)] = H[:, r].reshape(-1).float().cpu().numpy().copy()
                early[(r, n)] = True
                if keep_inputs:
                    pass_inputs[(r, n)] = last_x[r].float().cpu().numpy().copy()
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
            if keep_inputs:
                last_x[idx] = x[:, 0]
            if trace is not None:
                trace(list(active), x, h, out)
            acts = sample_actions(out[0], [o.rng for o in obs])
            if on_forward is not None:
                on_forward(list(active), obs, x, out, acts)
            n_forward += len(active)
            still = []
            for n, r in enumerate(active):
                lv = live[r]
                lv.passes += 1
                if lv.passes in passes:
                    pass_states[(r, lv.passes)] = (
                        H[:, r].reshape(-1).float().cpu().numpy().copy())
                    early[(r, lv.passes)] = False
                    if keep_inputs:
                        pass_inputs[(r, lv.passes)] = x[n, 0].float().cpu().numpy().copy()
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
            "inputs": inputs, "pass_inputs": pass_inputs,
            "results": results, "forward_passes": n_forward, "env_steps": n_env}


@dataclasses.dataclass
class ProbeSet:
    """One set's arenas and xi tables (None for a noxi arm)."""
    protocol_seed: int
    arenas: list
    xi: object | None


#: Rows per forward call of ``zero_state_states``.
CONTROL_CHUNK = 4096


def zero_state_states(model: InContextModel, X: np.ndarray) -> np.ndarray:
    """The network's state after one forward pass from the zero state on each
    input row of ``X`` (N, input_dim): (N, layers x hidden) float32. The
    control of design (b): what one pass on the readout's input gives with
    nothing carried."""
    L, Hd = int(model.cfg.agent.num_rnn_layers), int(model.cfg.agent.hidden_size)
    out = np.zeros((len(X), L * Hd), dtype=np.float32)
    with torch.no_grad():
        for a in range(0, len(X), CONTROL_CHUNK):
            x = torch.from_numpy(np.ascontiguousarray(X[a:a + CONTROL_CHUNK],
                                                      dtype=np.float32)).to(model.device)
            n = x.shape[0]
            h = torch.zeros(L, n, Hd, device=model.device)
            hn = model.agent(x.unsqueeze(1), h)[3]
            out[a:a + n] = hn.permute(1, 0, 2).reshape(n, L * Hd).float().cpu().numpy()
    return out


def run_lifetimes(model: InContextModel, sets: list[ProbeSet], *, stream: int, schedule,
                  n_lifetimes: int = N_LIFETIMES, store_cap: int = P.STORE_CAP,
                  recognition_blocks=RECOGNITION_BLOCKS,
                  recognition_passes=RECOGNITION_PASSES, on_step=None) -> dict:
    """Every set's probe lifetimes in one batch, then the recognition
    episodes in a second batch, then the zero-state controls of both
    readouts. Returns the arrays ``probe_states.npz`` holds (see
    ``STATE_ARRAYS``; the stream is added by the caller) and counts."""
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
    out = play_rows(model, queues, keys, use_xi, keep_inputs=True, on_step=on_step)
    lifetime_wall = time.time() - t0
    D = next(iter(out["states"].values())).shape[0]
    Din = next(iter(out["inputs"].values())).shape[0]
    states = np.zeros((S, Lt, K, D), dtype=np.float32)
    inputs = np.zeros((S, Lt, K, Din), dtype=np.float32)
    labels = np.zeros((S, Lt, K), dtype=np.int64)
    reached = np.zeros((S, Lt, K), dtype=np.float64)        # success share per block
    steps = np.zeros((S, Lt, K), dtype=np.float64)          # mean steps per block
    for r, (si, lt, trials, last) in enumerate(meta):
        res = out["results"][r]
        for b in range(K):
            states[si, lt, b] = out["states"][("blockend", si, lt, b)]
            inputs[si, lt, b] = out["inputs"][("blockend", si, lt, b)]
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
                       h0=h0t.contiguous(), passes=tuple(recognition_passes),
                       keep_inputs=True)
        rec_wall = time.time() - t0
        first = int(recognition_passes[0])
        rec_inputs = np.stack([ro["pass_inputs"][(i, first)] for i in range(len(rq))])
        rec = {
            "rec_meta": np.array(rmeta, dtype=np.int64),      # (n, 4): set, lifetime, block, arena
            "rec_states": np.stack([np.stack([ro["pass_states"][(i, n)]
                                              for n in recognition_passes])
                                    for i in range(len(rq))]).astype(np.float32),
            "rec_early": np.array([[ro["early"][(i, n)] for n in recognition_passes]
                                   for i in range(len(rq))], dtype=bool),
            "rec_passes": np.array(recognition_passes, dtype=np.int64),
            "rec_inputs": rec_inputs.astype(np.float32),
            "rec_control": zero_state_states(model, rec_inputs),
        }
    else:
        rec_wall = 0.0
    control = zero_state_states(model, inputs.reshape(-1, Din)).reshape(S, Lt, K, D)
    return {"states": states, "labels": labels, "orders": orders,
            "protocol_seeds": np.array([s.protocol_seed for s in sets], dtype=np.int64),
            "reached": reached, "steps": steps,
            "blockend_inputs": inputs, "blockend_control": control, **rec,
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


#: The one-sided 99% point of the standard normal (the echo chance's bound).
Z99 = 2.3263478740408408


def gain_test(state_runs: list[dict], control_runs: list[dict], *, readout: str,
              stream: int) -> dict:
    """Design (b)'s test: per scored lifetime of every set, the state
    classifier's accuracy minus the control classifier's; the statistic is
    the mean over lifetimes, and the null flips the sign of every lifetime's
    difference, ``GAIN_FLIPS`` times (PCG64 seeded by ``GAIN_TAG``, the
    readout and the stream). One-sided: the gain is significant if it is
    positive and p < ``GAIN_ALPHA``."""
    us, uc = {}, {}
    for si, (ds, dc) in enumerate(zip(state_runs, control_runs, strict=True)):
        us.update({(si, lt): a for lt, a in ds["per_lifetime"].items()})
        uc.update({(si, lt): a for lt, a in dc["per_lifetime"].items()})
    if sorted(us) != sorted(uc):
        raise ProbeError("the state and the control score different lifetimes")
    keys = sorted(us)
    d = np.array([us[k] - uc[k] for k in keys], dtype=np.float64)
    T = float(d.mean())
    rng = np.random.Generator(np.random.PCG64(_seed(GAIN_TAG, readout, int(stream))))
    signs = rng.choice(np.array([-1.0, 1.0]), size=(GAIN_FLIPS, len(d)))
    null = (signs * d).mean(1)
    pval = float((1 + np.sum(null >= T)) / (1 + GAIN_FLIPS))
    n_s = sum(r["n"] for r in state_runs)
    return {"readout": readout, "n_lifetimes": len(d),
            "state_acc": float(sum(r["acc"] * r["n"] for r in state_runs) / n_s),
            "control_acc": float(sum(r["acc"] * r["n"] for r in control_runs) / n_s),
            "gain": T,
            "gain_se": float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else None,
            "p_sign_flip": pval, "flips": GAIN_FLIPS,
            "significant": bool(T > 0 and pval < GAIN_ALPHA)}


def revisit_runs(runs: list[dict], meta: np.ndarray, orders: np.ndarray,
                 train) -> list[dict]:
    """Each set's recognition decode (``decode`` on its episodes) kept to the
    scored revisits: episodes in an arena other than the block-end arena,
    the ones ``acc_revisits`` counts. Returns, per set, the accuracy, the
    count and the per-lifetime accuracies, as ``gain_test`` reads them, so
    an echo of the block-end arena cannot carry the gain."""
    out = []
    for si, d in enumerate(runs):
        m = meta[:, 0] == si
        lt, b, a = meta[m, 1], meta[m, 2], meta[m, 3]
        te = ~np.isin(lt, list(train))
        lt_t, b_t, a_t = lt[te], b[te], a[te]
        rv = a_t != orders[si, lt_t, b_t]
        hit, lv = d["hit"][rv], lt_t[rv]
        out.append({"acc": float(hit.mean()) if len(hit) else 0.0, "n": int(rv.sum()),
                    "per_lifetime": {int(v): float(hit[lv == v].mean())
                                     for v in np.unique(lv)}})
    return out


def _stream_of(arrays: dict, stream: int | None) -> int:
    """The states file's stream (S5), or ``stream`` for a file without one;
    a ``stream`` that disagrees with the file's is refused."""
    if "stream" in arrays:
        have = int(np.asarray(arrays["stream"]).reshape(-1)[0])
        if stream is not None and int(stream) != have:
            raise ProbeError(f"the states file is stream {have}, not {stream}")
        return have
    if stream is None:
        raise ProbeError("the states file records no stream; give it")
    return int(stream)


def verdict(readout: dict, gain_test_on: bool) -> bool:
    """The primary readout passes: it is decodable (above the null's 99th
    percentile, and for recognition above the echo chance's 99% bound), and
    with ``gain_test_on`` its gain over the zero-state control is
    significant."""
    ok = bool(readout.get("decodable"))
    if gain_test_on:
        g = readout.get("gain_over_control")
        ok = ok and bool(g and g["significant"])
    return ok


def analyse(arrays: dict, *, n_train: int = N_TRAIN, n_perm: int = N_PERMUTATIONS,
            stream: int | None = None, primary: str = PRIMARY_READOUT,
            gain_test_on: bool = False) -> dict:
    """The pre-registered readouts from ``probe_states.npz``'s arrays.

    Both readouts are always computed (``readouts``): the block-end identity
    (round 1's primary) and recognition, each with its gain over the
    zero-state control when the file holds the controls. ``primary`` names
    the readout whose result is ``primary``, and ``gain_test_on`` whether
    its verdict needs the gain test (design (b)); see ``verdict``."""
    if primary not in READOUTS:
        raise ProbeError(f"primary readout {primary!r}: one of {READOUTS}")
    stream = _stream_of(arrays, stream)
    states, labels = arrays["states"], arrays["labels"]
    S, Lt, K, D = states.shape
    train = range(n_train)
    lifetime = np.repeat(np.arange(Lt), K)
    block = np.tile(np.arange(K), Lt)
    seeds = [int(v) for v in arrays["protocol_seeds"]]
    out: dict = {"n_sets": S, "lifetimes_per_set": Lt, "train_lifetimes": n_train,
                 "n_arenas": K, "features": D, "stream": stream,
                 "lambda": LAMBDA_PER_FEATURE * D}

    def per_set(X4, target_fn, scale, perm, tag):
        res = []
        for si in range(S):
            X = X4[si].reshape(Lt * K, -1)
            y = target_fn(si)
            res.append(decode(X, y, lifetime, lifetime, K, train, lam_scale=scale,
                              n_perm=perm, perm_seed=(tag, stream, seeds[si])))
        return res

    def ident_y(si):
        return labels[si].reshape(-1)

    ident = per_set(states, ident_y, LAMBDA_PER_FEATURE, n_perm, "ident")
    be = _pooled(ident, K)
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
    for sc in LAMBDA_SENSITIVITY:
        out["sensitivity"][f"lambda_x{sc:g}"] = _pooled(
            per_set(states, ident_y, LAMBDA_PER_FEATURE * sc, 0, "sens"), K)["acc"]
    out["block_position"] = _pooled(per_set(states, lambda si: block, LAMBDA_PER_FEATURE, 0,
                                            "pos"), K)
    out["store_success_by_block"] = [float(v) for v in arrays["reached"].mean((0, 1))]
    out["store_steps_by_block"] = [float(v) for v in arrays["steps"].mean((0, 1))]
    if "blockend_control" in arrays:
        ctrl = per_set(arrays["blockend_control"], ident_y, LAMBDA_PER_FEATURE, 0, "ctrl")
        inp = per_set(arrays["blockend_inputs"], ident_y, LAMBDA_PER_FEATURE, 0, "input")
        be["gain_over_control"] = gain_test(ident, ctrl, readout="blockend", stream=stream)
        be["gain_over_control"]["input_only_acc"] = _pooled(inp, K)["acc"]
    else:
        be["gain_over_control"] = None
    readouts = {"blockend": be}

    if "rec_meta" in arrays and len(arrays["rec_meta"]):
        meta, rs = arrays["rec_meta"], arrays["rec_states"]
        orders = arrays["orders"]
        passes = [int(v) for v in arrays["rec_passes"]]
        rec = {"early_arrivals": {f"pass{n}": int(arrays["rec_early"][:, i].sum())
                                  for i, n in enumerate(passes)},
               "n_episodes": int(len(meta))}
        runs_by_pass = {}

        def rec_runs(X, perm, tag):
            res = []
            for si in range(S):
                m = meta[:, 0] == si
                lt, b, a = meta[m, 1], meta[m, 2], meta[m, 3]
                res.append(decode(X[m], a, lt, lt * 1000 + b, K, train, n_perm=perm,
                                  perm_seed=(*tag, stream, seeds[si])))
            return res

        for i, n in enumerate(passes):
            per = rec_runs(rs[:, i], n_perm, ("rec", n))
            runs_by_pass[n] = per
            per_b: dict = {}
            chance, echo, rv_hit, rv_n = [], 0, 0, 0
            for si, d in enumerate(per):
                m = meta[:, 0] == si
                lt, b, a = meta[m, 1], meta[m, 2], meta[m, 3]
                te = ~np.isin(lt, list(train))
                lt_t, b_t, a_t = lt[te], b[te], a[te]
                end_arena = orders[si, lt_t, b_t]
                chance.append(1.0 / (b_t + 1.0))
                echo += int((d["pred"] == end_arena).sum())
                rv = a_t != end_arena
                rv_hit += int(d["hit"][rv].sum())
                rv_n += int(rv.sum())
                for bv in np.unique(b_t):
                    h = d["hit"][b_t == bv]
                    per_b.setdefault(int(bv), []).append((h.sum(), len(h)))
            r = _pooled(per, K)
            pc = np.concatenate(chance)
            r["chance_echo"] = float(pc.mean())
            r["chance_echo_se"] = float(np.sqrt((pc * (1 - pc)).sum()) / len(pc))
            r["chance_echo_q99"] = r["chance_echo"] + Z99 * r["chance_echo_se"]
            r["echo_rate"] = float(echo / len(pc))
            r["acc_revisits"] = float(rv_hit / rv_n) if rv_n else None
            r["n_revisits"] = int(rv_n)
            if "decodable" in r:
                r["decodable"] = bool(r["decodable"] and r["acc"] > r["chance_echo_q99"])
            r["acc_by_block"] = {str(bv): float(sum(h for h, _ in v) / sum(c for _, c in v))
                                 for bv, v in sorted(per_b.items())}
            rec[f"pass{n}"] = r
        first = passes[0]
        rp = dict(rec[f"pass{first}"], readout_pass=first)
        if "rec_control" in arrays:
            # Round 3: the gain counts revisits only, as acc_revisits does, so
            # that an echo of the block-end arena cannot carry it.
            ctrl = rec_runs(arrays["rec_control"], 0, ("rec-ctrl", first))
            inp = revisit_runs(rec_runs(arrays["rec_inputs"], 0, ("rec-input", first)),
                               meta, orders, train)
            rp["gain_over_control"] = gain_test(
                revisit_runs(runs_by_pass[first], meta, orders, train),
                revisit_runs(ctrl, meta, orders, train),
                readout="recognition", stream=stream)
            rp["gain_over_control"]["episodes"] = "revisits"
            rp["gain_over_control"]["input_only_acc"] = float(
                sum(r["acc"] * r["n"] for r in inp) / max(sum(r["n"] for r in inp), 1))
        else:
            rp["gain_over_control"] = None
        out["recognition"] = rec
        readouts["recognition"] = rp
    out["readouts"] = readouts
    if primary not in readouts:
        raise ProbeError(f"the states hold no {primary} readout")
    out["primary_readout"] = primary
    out["gain_test_on"] = bool(gain_test_on)
    out["primary"] = dict(readouts[primary],
                          verdict=verdict(readouts[primary], gain_test_on))
    return out


STATE_ARRAYS = ("states", "labels", "orders", "protocol_seeds", "reached", "steps",
                "blockend_inputs", "blockend_control", "rec_meta", "rec_states",
                "rec_early", "rec_passes", "rec_inputs", "rec_control", "stream")


# ---------------------------------------------------------------------------
# Probe runs in the store: one part per test set, then the pool
# ---------------------------------------------------------------------------

#: The probe's name in its run id: ``arenaid-{schedule}`` (the pool, or a
#: smoke probe of several sets) or ``arenaid-{schedule}-p{protocol seed}``
#: (one part).
PROBE_NAME_RE = re.compile(rf"^{PROBE}-(?P<schedule>[1-9][0-9]*|{P.K10PASS})"
                           r"(?:-p(?P<seed>0|[1-9][0-9]*))?$")


def probe_name(schedule, protocol_seed: int | None = None) -> str:
    """The probe's name for ``schedule``: the pool's, or with ``protocol_seed``
    the part of that test set."""
    base = f"{PROBE}-{schedule}"
    return base if protocol_seed is None else f"{base}-p{int(protocol_seed)}"


def parse_probe_name(name: str) -> tuple[int | str, int | None]:
    """(schedule, protocol seed or None) from a probe's name."""
    m = PROBE_NAME_RE.match(str(name))
    if not m:
        raise ProbeError(f"probe {name!r} is not {PROBE}-<schedule> or "
                         f"{PROBE}-<schedule>-p<protocol seed>")
    sch = m["schedule"]
    return (sch if sch == P.K10PASS else int(sch),
            None if m["seed"] is None else int(m["seed"]))


def part_id(pool_id: str, protocol_seed: int) -> str:
    """The run id of the part of ``pool_id`` that plays one test set."""
    return f"{pool_id}-p{int(protocol_seed)}"


def _parent(rid: store.RunId, pretraining: str | None, checkpoint: str | None) -> P.Parent:
    """The checkpoint the probe reads, under the protocol's rule
    (``protocol.resolve_parent`` on the protocol id of the probe's training
    and label)."""
    prefix = f"{rid.kind}--" if rid.kind in store.NONPAPER_KINDS else ""
    as_protocol = f"{prefix}{rid.training_id}@{rid.checkpoint}--1x1--p0"
    return P.resolve_parent(as_protocol, pretraining=pretraining, checkpoint=checkpoint)


def _in_store(run_id: str, kind: str, fields: dict, log: str | None, work) -> dict:
    """Plan ``run_id``, move it to running, run ``work(d, seen)`` (which
    returns the env steps and keeps ``seen["env"]`` current), and move it to
    complete. SIGTERM is handled as ``protocol.execute`` handles it
    (``protocol.sigterm_handler``): the first signal ends the run killed
    with cause ``signal`` and the process exits 143, and a signal while the
    end is written waits for it. Any other error ends the run failed with
    ``protocol.end_cause_of`` (``protocol.stop``)."""
    d = paths.run_dir(run_id)
    store.plan_run(run_id, kind, fields)
    if log:
        store.link_log(d, log)
    stopping: dict = {}
    old_handler = signal.signal(signal.SIGTERM, P.sigterm_handler(stopping))
    seen = {"env": 0}
    try:
        store.set_status(d, "running", job=os.environ.get("SLURM_JOB_ID"),
                         host=socket.gethostname(), gpu=store.GPU().name())
        env = work(d, seen)
        stopping["ending"] = True
        return store.set_status(d, "complete", env_steps=int(env))
    except P.Killed as exc:
        stopping["ending"] = True
        P.stop(d, "killed", str(exc), seen["env"], "signal")
        raise SystemExit(143)
    except KeyboardInterrupt:
        stopping["ending"] = True
        P.stop(d, "killed", "SIGINT (KeyboardInterrupt)", seen["env"], "signal")
        raise
    except BaseException as exc:
        stopping["ending"] = True
        reason = f"{type(exc).__name__}: {exc}\n" + traceback.format_exc()[-1500:]
        P.stop(d, "failed", reason, seen["env"], P.end_cause_of(exc), exc)
        raise
    finally:
        signal.signal(signal.SIGTERM, old_handler)


def probe_run(run_id: str, *, schedule, protocol_seeds=None,
              n_arenas: int = TEST_N_ARENAS, n_lifetimes: int = N_LIFETIMES,
              n_train: int = N_TRAIN, n_perm: int = N_PERMUTATIONS,
              checkpoint: str | None = None, pretraining: str | None = None,
              device: str = "cuda", log: str | None = None,
              model: InContextModel | None = None, xi: dict | None = None,
              primary: str = PRIMARY_READOUT,
              gain_test_on: bool = PRIMARY_GAIN_TEST) -> dict:
    """Plan, run and complete one part of the arena-identity probe in the store.

    A part's run id is ``{training}@{label}--probe-arenaid-{schedule}-p{P}``
    (or after ``smoke--``) and it plays test set P alone (24 rows at the
    paper design, about 1.1 to 1.4 h on the GPU at worst). A paper part
    (kind ``probe``) runs the pre-registered design only: a test set of
    ``TEST_SEEDS`` at 30 arenas, 24 lifetimes, 16 to train, 100
    permutations, the pre-registered primary readout, from a clean commit;
    ``pool_run`` pools the eight parts. A smoke probe may also run several
    sets under ``...--probe-arenaid-{schedule}``. A run writes
    ``probe_states.npz`` and ``probe.json`` (a part's analysis covers its one
    set; the pre-registered statistic is the pool's) and moves to complete;
    SIGTERM ends it killed, any error failed (``_in_store``). ``model``
    reuses a loaded model; ``xi`` maps a protocol seed to its xi tables
    (default: ``xi_tables.load``).
    """
    rid = store.parse_run_id(run_id)
    if rid.shape != "probe":
        raise ProbeError(f"{run_id} is a {rid.shape} id, not a probe's")
    if store.model_family(rid.model) != "ictx":
        raise ProbeError(f"{run_id}: the arena-identity probe reads in-context models")
    if rid.arm == "grid":
        # B23: the probe builds no grid-code input, so a grid run would fail
        # at its first step after being planned; refuse before the store sees
        # it (check_arm below refuses a grid checkpoint under another arm).
        raise ProbeError(f"{run_id}: the arena-identity probe does not run the grid arm "
                         "(it feeds no grid code)")
    schedule = schedule if schedule == P.K10PASS else int(schedule)
    name_schedule, part_seed = parse_probe_name(rid.probe)
    if name_schedule != schedule:
        raise ProbeError(f"{run_id}: the probe is {rid.probe!r}, but schedule {schedule} "
                         f"names {probe_name(schedule, part_seed)!r}")
    paper = rid.kind not in store.NONPAPER_KINDS
    if part_seed is None:
        if paper:
            raise ProbeError(f"{run_id}: a paper probe runs one part per test set "
                             f"({part_id(run_id, TEST_SEEDS[0])} and so on) and "
                             "pool_run pools them under this id")
        protocol_seeds = TEST_SEEDS if protocol_seeds is None else protocol_seeds
    else:
        protocol_seeds = (part_seed,) if protocol_seeds is None else protocol_seeds
        if tuple(int(p) for p in protocol_seeds) != (part_seed,):
            raise ProbeError(f"{run_id} is the part of test set {part_seed}, not of "
                             f"{tuple(protocol_seeds)}")
    protocol_seeds = tuple(int(p) for p in protocol_seeds)
    if primary not in READOUTS:
        raise ProbeError(f"primary readout {primary!r}: one of {READOUTS}")
    design = (int(n_arenas), int(n_lifetimes), int(n_train), int(n_perm), primary,
              bool(gain_test_on))
    want = (TEST_N_ARENAS, N_LIFETIMES, N_TRAIN, N_PERMUTATIONS, PRIMARY_READOUT,
            PRIMARY_GAIN_TEST)
    if paper and (design != want or part_seed not in TEST_SEEDS):
        raise ProbeError(f"{run_id}: a paper probe part runs the pre-registered design "
                         f"(one test set of {TEST_SEEDS}, {TEST_N_ARENAS} arenas, "
                         f"{N_LIFETIMES} lifetimes, {N_TRAIN} to train, {N_PERMUTATIONS} "
                         f"permutations, primary {PRIMARY_READOUT}, gain test "
                         f"{PRIMARY_GAIN_TEST}), not set {part_seed} with {design}")
    if not 0 < n_train < n_lifetimes:
        raise ProbeError(f"n_train {n_train} must leave lifetimes to score")
    numerics = P.set_numerics()
    parent = _parent(rid, pretraining, checkpoint)
    if model is None:
        model = InContextModel.load(parent.path, device=device)
    if model.checkpoint_sha256 is not None and model.checkpoint_sha256 != parent.sha256:
        raise ProbeError(f"{run_id}: the model's file has sha256 {model.checkpoint_sha256}, "
                         f"the parent recorded {parent.sha256}")
    # S8: the model's config is the parent's recorded config, up to the
    # fields the first link derived, as ictx_run checks it.
    if model.raw_config is None:
        raise ProbeError(f"{run_id}: the model keeps no config to check against the "
                         f"parent {parent.training}'s")
    changed = store.config_changes(parent.manifest.get("config"), model.raw_config,
                                   parent.manifest.get("derived"))
    if changed:
        raise ProbeError(f"{run_id}: the checkpoint's config differs from the one "
                         f"{parent.training} recorded: {changed}")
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
            tables = (xi[p] if xi is not None and p in xi
                      else xi_tables.load(stream, kind, p, n_arenas))
            xi_tables.check_xi_scaffold(model.cfg, tables)
            for a in arenas:
                if tables.arenas[a.index] != a.spec:
                    raise ProbeError(f"set {p}, arena {a.index}: the xi table holds "
                                     "another arena")
        sets.append(ProbeSet(protocol_seed=int(p), arenas=arenas, xi=tables))
        testset_hashes[str(p)] = testsets.set_sha256(stream, p, kind)
    config = {
        "probe": PROBE, "probe_version": PROBE_VERSION, "design": DESIGN,
        "stream": stream, "protocol_seeds": list(protocol_seeds),
        "n_arenas": int(n_arenas), "schedule": schedule,
        "lifetimes_per_set": int(n_lifetimes), "train_lifetimes": int(n_train),
        "n_permutations": int(n_perm), "store_cap": P.STORE_CAP,
        "goal_radius": P.GOAL_RADIUS, "sampled": True,
        "primary": {"readout": primary, "gain_test": bool(gain_test_on)},
        "testset_hashes": testset_hashes, "pretraining": parent.pretraining,
        "checkpoint": parent.path, "checkpoint_sha256": parent.sha256,
        "weights_sha256": model.weights_sha256,
        "train_config": parent.manifest.get("config"),
        "adapter": {k: v for k, v in describe_model(model.raw_config, parent.path).items()
                    if k != "config_keys"},
        "start_cell_tag": testsets.START_CELL_TAG, "action_rng_tag": P.ACTION_RNG_TAG,
        "episode_start_rule": P.EPISODE_START_RULE, **numerics,
    }
    code = P.git_code()
    if paper and not (code.get("sha") and code.get("dirty") is False):
        raise ProbeError(f"{run_id}: a paper probe runs from a clean commit, not {code}")
    fields = {"config": config, "model": "ictx", "stream": stream, "code": code,
              "note": None if paper else "smoke probe"}

    def work(d, seen):
        hb = store.Heartbeat(d)
        t0 = time.time()
        hb.beat(update=0, env_steps=0, force=True, phase="start")

        def on_step(n_forward, n_env):
            seen["env"] = n_env
            hb.beat(update=0, env_steps=n_env, elapsed_s=round(time.time() - t0, 1))

        model.check_weights("the probe's start")
        arrays = run_lifetimes(model, sets, stream=stream, schedule=schedule,
                               n_lifetimes=n_lifetimes, on_step=on_step)
        model.check_weights("the probe's end")
        counts = arrays.pop("_counts")
        arrays["stream"] = np.array(stream, dtype=np.int64)
        seen["env"] = counts["env_steps"]
        store.atomic_write_npz(d / STATES, arrays)
        result = analyse(arrays, n_train=n_train, n_perm=n_perm, stream=stream,
                         primary=primary, gain_test_on=gain_test_on)
        if part_seed is not None:
            # A part's verdict is on its one set; the statistic is the pool's.
            result["primary"]["part_verdict"] = result["primary"].pop("verdict")
        gpu = None
        if model.device.type == "cuda":
            gpu = {"name": torch.cuda.get_device_name(model.device),
                   "max_allocated_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 3),
                   "max_reserved_gb": round(torch.cuda.max_memory_reserved() / 2 ** 30, 3)}
        pool_id = run_id[:-len(f"-p{part_seed}")] if part_seed is not None else None
        store.atomic_write_json(d / RESULT, {
            "run_id": run_id,
            "analysis": (f"part analysis of test set {part_seed} alone, not the "
                         f"pre-registered statistic, which is the pool's ({pool_id})"
                         if part_seed is not None else
                         "smoke probe of several sets under one id"),
            "design": DESIGN, "result": result, "counts": counts,
            "part_of": pool_id,
            "wall_s": round(time.time() - t0, 1), "gpu": gpu})
        hb.beat(update=0, env_steps=counts["env_steps"], force=True, phase="done")
        return counts["env_steps"]

    return _in_store(run_id, rid.kind, fields, log, work)


#: The config keys in which a pool's parts differ by design.
PART_KEYS = ("protocol_seeds", "testset_hashes")
#: Arrays with one entry per set on the first axis, and per recognition
#: episode; ``rec_meta``'s first column is the set's index in the pool.
SET_ARRAYS = ("states", "labels", "orders", "protocol_seeds", "reached", "steps",
              "blockend_inputs", "blockend_control")
REC_ARRAYS = ("rec_meta", "rec_states", "rec_early", "rec_inputs", "rec_control")


def pool_arrays(parts: list[dict]) -> dict:
    """The states of several parts as one states file: set arrays and
    recognition arrays concatenated in the parts' order, ``rec_meta``'s set
    column renumbered to the set's index in the pool. The parts must hold
    the same arrays, recognition passes and stream."""
    names = set(parts[0])
    for a in parts[1:]:
        if set(a) != names:
            raise ProbeError(f"the parts hold different arrays: {sorted(names ^ set(a))}")
    out = {}
    for k in SET_ARRAYS:
        if k in names:
            out[k] = np.concatenate([a[k] for a in parts], axis=0)
    offset = 0
    metas = []
    for a in parts:
        n_sets = len(a["protocol_seeds"])
        if "rec_meta" in a:
            m = np.array(a["rec_meta"], copy=True)
            if len(m) and (m[:, 0].min() < 0 or m[:, 0].max() >= n_sets):
                raise ProbeError("a part's rec_meta names a set it does not hold")
            m[:, 0] += offset
            metas.append(m)
        offset += n_sets
    for k in REC_ARRAYS:
        if k in names:
            out[k] = (np.concatenate(metas, axis=0) if k == "rec_meta"
                      else np.concatenate([a[k] for a in parts], axis=0))
    for k in ("rec_passes", "stream"):
        if k in names:
            vals = [np.asarray(a[k]) for a in parts]
            if any(not np.array_equal(v, vals[0]) for v in vals[1:]):
                raise ProbeError(f"the parts differ in {k}")
            out[k] = vals[0]
    if len(np.unique(out["protocol_seeds"])) != len(out["protocol_seeds"]):
        raise ProbeError("two parts hold the same test set")
    return out


#: Where a person runs a paper pool from (round 4, N3); ``--pool``'s help and
#: ``pool_run``'s refusals say it.
POOL_FROM = ("Run the pool from the code snapshot of the parts' commit, the "
             "directory their manifests record as code.snapshot (under cls_runs/code). "
             "If it is gone, make one: check that commit out in a clean tree (git "
             "worktree add DIR SHA), then run scripts/snapshot_code.sh TAG there.")


def pool_code_hint(manifests) -> str:
    """``POOL_FROM`` with the parts' recorded commit and snapshot filled in."""
    codes = {((m.get("code") or {}).get("sha"), (m.get("code") or {}).get("snapshot"))
             for _, _, m in manifests}
    named = "; ".join(f"commit {sha}, snapshot {snap}" for sha, snap in sorted(
        codes, key=lambda c: (str(c[0]), str(c[1]))))
    return f"The parts ran from {named}. {POOL_FROM}"


def pool_run(run_id: str, *, protocol_seeds=None, log: str | None = None) -> dict:
    """Pool the parts of a probe (``{run_id}-p{P}`` for every P) into one
    probe run under ``run_id`` and analyse the pooled states, as the
    pre-registration says. A paper pool needs the eight parts of
    ``TEST_SEEDS``, each a complete paper probe, all with the same config
    apart from ``PART_KEYS`` (so the same checkpoint, design, schedule and
    primary readout) and run from the same clean commit; the pool itself
    runs from that commit (round 3), so ``analyse`` is the code the parts
    ran. Nothing is planned if a part is missing or differs. CPU only; no
    episodes run. ``pool_problems`` checks a pool against its parts later."""
    rid = store.parse_run_id(run_id)
    if rid.shape != "probe":
        raise ProbeError(f"{run_id} is a {rid.shape} id, not a probe's")
    schedule, part_seed = parse_probe_name(rid.probe)
    if part_seed is not None:
        raise ProbeError(f"{run_id} is a part; pool under {PROBE}-{schedule}")
    paper = rid.kind not in store.NONPAPER_KINDS
    seeds = tuple(int(p) for p in (TEST_SEEDS if protocol_seeds is None else protocol_seeds))
    if paper and seeds != TEST_SEEDS:
        raise ProbeError(f"{run_id}: a paper pool covers all of {TEST_SEEDS}, not {seeds}")
    if not seeds:
        raise ProbeError("no parts to pool")
    manifests, problems = [], []
    for p in seeds:
        pid = part_id(run_id, p)
        if not (paths.run_dir(pid) / store.MANIFEST).exists():
            problems.append(f"{pid} is not in the store")
            continue
        m = store.read_manifest(pid)
        if m["status"] != "complete":
            problems.append(f"{pid} is {m['status']}, not complete")
        cfg = m.get("config") or {}
        if cfg.get("protocol_seeds") != [p]:
            problems.append(f"{pid} played sets {cfg.get('protocol_seeds')}, not [{p}]")
        if cfg.get("probe_version") != PROBE_VERSION:
            problems.append(f"{pid} is probe version {cfg.get('probe_version')}, not "
                            f"{PROBE_VERSION}")
        manifests.append((pid, p, m))
    if problems:
        raise ProbeError(f"{run_id}: cannot pool:\n  " + "\n  ".join(problems))

    def common(cfg):
        return store.canonical_json({k: v for k, v in cfg.items() if k not in PART_KEYS})
    first = manifests[0][2]["config"]
    for pid, _, m in manifests[1:]:
        if common(m["config"]) != common(first):
            diff = sorted(k for k in set(first) | set(m["config"])
                          if k not in PART_KEYS
                          and store.canonical_json(first.get(k))
                          != store.canonical_json(m["config"].get(k)))
            problems.append(f"{pid}'s config differs from {manifests[0][0]}'s in {diff}")
    shas = {(m.get("code") or {}).get("sha") for _, _, m in manifests}
    if paper and (len(shas) != 1 or None in shas
                  or any((m.get("code") or {}).get("dirty") is not False
                         for _, _, m in manifests)):
        problems.append(f"the parts ran from different or unclean commits: {sorted(map(str, shas))}")
    if problems:
        raise ProbeError(f"{run_id}: cannot pool:\n  " + "\n  ".join(problems))
    code = P.git_code()
    where = pool_code_hint(manifests)
    if paper and not (code.get("sha") and code.get("dirty") is False):
        raise ProbeError(f"{run_id}: a paper pool runs from a clean commit, not {code}. "
                         f"{where}")
    if paper and code.get("sha") not in shas:
        raise ProbeError(f"{run_id}: a paper pool runs from its parts' commit "
                         f"{next(iter(shas))}, not {code.get('sha')}, so that the pooled "
                         f"analysis is the code the parts ran. {where}")
    config = {k: v for k, v in first.items() if k not in PART_KEYS}
    config.update({
        "protocol_seeds": list(seeds),
        "testset_hashes": {k: v for _, _, m in manifests
                           for k, v in m["config"]["testset_hashes"].items()},
        "pooled": True,
        "parts": {pid: {"protocol_seed": p,
                        "states_sha256": store.file_sha256(paths.run_dir(pid) / STATES),
                        "code_sha": (m.get("code") or {}).get("sha"),
                        "env_steps": m.get("env_steps")}
                  for pid, p, m in manifests},
    })
    fields = {"config": config, "model": "ictx", "stream": int(first["stream"]),
              "code": code, "note": None if paper else "smoke probe pool"}
    primary = (first.get("primary") or {}).get("readout", PRIMARY_READOUT)
    gain_on = bool((first.get("primary") or {}).get("gain_test", PRIMARY_GAIN_TEST))

    def work(d, seen):
        t0 = time.time()
        parts = []
        for pid, p, _ in manifests:
            f = paths.run_dir(pid) / STATES
            if store.file_sha256(f) != config["parts"][pid]["states_sha256"]:
                raise ProbeError(f"{f} changed while the pool read it")
            with np.load(f) as z:
                parts.append({k: z[k] for k in z.files})
        arrays = pool_arrays(parts)
        store.atomic_write_npz(d / STATES, arrays)
        result = analyse(arrays, n_train=int(first["train_lifetimes"]),
                         n_perm=int(first["n_permutations"]), stream=int(first["stream"]),
                         primary=primary, gain_test_on=gain_on)
        store.atomic_write_json(d / RESULT, {
            "run_id": run_id,
            "analysis": ("pool of every part: the pre-registered statistic" if paper
                         else "smoke pool"),
            "design": DESIGN, "result": result,
            "parts": config["parts"], "wall_s": round(time.time() - t0, 1)})
        return 0

    return _in_store(run_id, rid.kind, fields, log, work)


def pool_problems(run, m: dict | None = None) -> list[str]:
    """Why a complete pool no longer stands for its parts, or [] if it does:
    each part it recorded is still in the store, complete, and its
    ``probe_states.npz`` still has the sha256 the pool recorded when it read
    it. A part rerun after its pool completed (``pm plan --rerun``) rewrites
    its states, and the pool's statistic is then stale. ``run`` is the
    pool's run id or directory; ``m`` its manifest if already read. Any
    other run gives []. Needs only the store, so ``store.validate`` can call
    it for a pooled probe (the proposed B4/B5 change in the build notes)."""
    d = store.run_path(run)
    m = store.read_manifest(d) if m is None else m
    cfg = m.get("config") or {}
    if m.get("status") != "complete" or not cfg.get("pooled"):
        return []
    out = []
    for pid, rec in sorted((cfg.get("parts") or {}).items()):
        pd = paths.run_dir(pid)
        if not (pd / store.MANIFEST).exists():
            out.append(f"part {pid} is no longer in the store")
            continue
        pm = store.read_manifest(pd)
        if pm.get("status") != "complete":
            out.append(f"part {pid} is {pm.get('status')}, not complete")
        f = pd / STATES
        now = store.file_sha256(f) if f.exists() else None
        if now != rec.get("states_sha256"):
            out.append(f"part {pid}'s {STATES} has sha256 {str(now)[:16]}, but the pool "
                       f"read {str(rec.get('states_sha256'))[:16]}: the part changed after "
                       "the pool, whose statistic is stale; pool again "
                       f"(`pm plan --rerun {m.get('run_id')} --reason TEXT`)")
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m analysis.paper_memory.ictx_probe",
        description="Run one part of the arena-identity probe on an in-context "
                    "checkpoint into the results store (PM_ROOT overrides the store's "
                    "root), pool a probe's parts, or analyse a states file again.")
    p.add_argument("--run-id")
    p.add_argument("--episodes", help="store-allowed episodes per arena, or k10pass")
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--pretraining", default=None)
    p.add_argument("--protocol-seeds", default=None,
                   help="comma-separated; default: the part's own set, or all eight")
    p.add_argument("--n-arenas", type=int, default=TEST_N_ARENAS)
    p.add_argument("--lifetimes", type=int, default=N_LIFETIMES)
    p.add_argument("--train-lifetimes", type=int, default=N_TRAIN)
    p.add_argument("--permutations", type=int, default=N_PERMUTATIONS)
    p.add_argument("--primary", choices=READOUTS, default=PRIMARY_READOUT)
    p.add_argument("--gain-test", action="store_true", default=PRIMARY_GAIN_TEST,
                   help="the primary verdict also needs the gain over the zero-state "
                        "control (design (b))")
    p.add_argument("--device", default="cuda")
    p.add_argument("--log", default=None)
    p.add_argument("--pool", action="store_true",
                   help="pool the parts <run-id>-p<P> into the probe run <run-id>. "
                        + POOL_FROM.replace("%", "%%"))
    p.add_argument("--analyse", default=None, metavar="STATES_NPZ",
                   help="print the readouts of a probe_states.npz and exit")
    p.add_argument("--stream", type=int, default=None,
                   help="with --analyse: the stream of a states file that records none")
    p.add_argument("--check-pool", action="store_true",
                   help="print why the pool <run-id> no longer stands for its parts "
                        "(pool_problems) and exit 1 if it does not")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    seeds = (None if args.protocol_seeds is None
             else [int(s) for s in args.protocol_seeds.split(",")])
    if args.analyse:
        with np.load(args.analyse) as z:
            arrays = {k: z[k] for k in z.files}
        print(json.dumps(analyse(arrays, n_train=args.train_lifetimes,
                                 n_perm=args.permutations, stream=args.stream,
                                 primary=args.primary, gain_test_on=args.gain_test),
                         indent=1, default=float))
        return 0
    if args.check_pool:
        if not args.run_id:
            raise SystemExit("--check-pool needs --run-id")
        problems = pool_problems(args.run_id)
        print("\n".join(problems) if problems else f"{args.run_id}: its parts are unchanged")
        return 1 if problems else 0
    if args.pool:
        if not args.run_id:
            raise SystemExit("--pool needs --run-id")
        t0 = time.time()
        m = pool_run(args.run_id, protocol_seeds=seeds, log=args.log)
    else:
        if not (args.run_id and args.episodes):
            raise SystemExit("--run-id and --episodes are required")
        from .incontext_adapter import parse_episodes
        t0 = time.time()
        m = probe_run(args.run_id, schedule=parse_episodes(args.episodes),
                      protocol_seeds=seeds, n_arenas=args.n_arenas,
                      n_lifetimes=args.lifetimes, n_train=args.train_lifetimes,
                      n_perm=args.permutations, checkpoint=args.checkpoint,
                      pretraining=args.pretraining, device=args.device, log=args.log,
                      primary=args.primary, gain_test_on=args.gain_test)
    res = json.loads((paths.run_dir(m["run_id"]) / RESULT).read_text())
    print(f"[probe] {m['run_id']}  {m['status']}  wall={time.time() - t0:.1f}s  "
          f"primary={json.dumps(res['result']['primary'], default=float)}  "
          f"counts={res.get('counts')}  gpu={res.get('gpu')}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
