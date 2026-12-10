"""Goal-vector decoding on revisits: why does a revisit of a found goal fail? (B21)

The in-context main arm rarely returns to a goal it has found. This diagnostic
splits each failed revisit three ways:

- not stored: the vector to the found goal does not decode from the state;
- stored but not used: it decodes, but the actions do not follow it;
- swapped: the decoded vector points at another arena's found goal.

**Lifetimes.** Each test (or tuning) set gets ``lifetimes`` lifetimes of the
decoder's own, played as the arena-identity probe plays its own
(``ictx_probe.play_rows``): one carried state per lifetime, store-allowed
episodes only, capped at ``protocol.STORE_CAP``, sampled actions, the
protocol's episode start rule. Lifetime l of set P plays ``n_arenas`` of the
set's arenas, the first ones of a permutation seeded by ``ORDER_TAG``, on the
``schedule`` (default k10pass, the training structure: 10 trials in each new
arena, then one trial in each earlier arena). Trial t (1-based) in arena a
has the key (stream, P, store, t, a, ``EPISODE_BASE`` + l), which no protocol
or probe episode uses (they use episodes below 2000).

**Steps.** A revisit trial is a trial in an arena whose goal an earlier trial
of the lifetime reached; a follow-up if the trial before it was in the same
arena, else a return. Pre-find steps are every step in an arena before its
first arrival (the finding trial's steps before the arrival included). The
arrival step (inside the goal radius) is left out of every statistic. Steps
are kept at a stride on the step index (``stride``). At each kept step the
adapter gives the state after the forward pass (the state the action is
drawn from), the input, the action, the policy's mean direction, the
position and the heading.

**Targets.** The allocentric goal vector (goal minus position, arena cells),
the egocentric one (rotated by the heading: forward, right), the goal's
arena-local cell and the agent's own arena-local position. A decoder that
knows the position but not the goal still predicts part of the vector (the
mean goal minus the position), so the vector's R^2 and angle error have no
zero chance line. The position-only reference gives that line: it predicts
(the fit fold's mean goal) minus the true position, rotated by the true
heading. The goal cell's and the position's chance R^2 is 0. The position
target says whether the state places the agent in arena-local coordinates
that carry across arenas; the vector needs that as well as the goal.

**Decoder.** Ridge regression with an intercept on features standardised by
the fit split's mean and standard deviation, with lambda = the number of
features (the arena-identity probe's estimator, ``ictx_probe.standardise``
and ``ridge_predict``, solved in the primal because the samples outnumber
the features; a test checks that the two agree), with one change: a scale
below ``SD_FLOOR_FRAC`` of the median scale is raised to it. Without the
floor, a GRU unit nearly saturated on the fit arenas (a float16 state
quantises it further) is divided by a tiny scale and blows up on the scored
arenas; the 2048-wide pilot's tuning run gave R^2 of -800. Fit and score are
**arena-disjoint**: the sets split into two folds (tuning: 9001 | 9002; test:
0-3 | 4-7); each fold's steps are scored by the decoder fit on the other
fold. Goals are drawn per arena, so on unseen arenas the input cannot name
the goal; the arena-identity probe could not fail because it trained and
scored on the same arenas.

**Decoders.** ``state`` (the whole state), each block of the state
(``state_blocks``, e.g. the GRU's layers; the last one is what the action
head reads), and the controls through the same pipeline: ``input`` (the
policy's input at that step alone), ``zero_state`` (the network's state
after one pass from the zero state on that input, when the adapter has one),
``prefind`` (the state decoder fit and scored on pre-find steps), and the
position-only reference. ``succfit`` (and ``succfit_top``, the top block)
is the state decoder fit on succeeded revisits only, scored on the other
fold's steps: the code the state holds when the agent does return, looked
for on the failed revisits. A model may also carry a fixed linear readout of
the vector, trained with the model (``DecodeAdapter.readouts``; the aided
arm's ``goal_disp_head``). It is applied as it is, with no fit and so no
split, and shows what a readout trained on many arenas gets from the same
recorded states. A decode fit where the agent moves to the goal can be no
more than the intended move; the angle between the mean direction and each
decode on pre-find steps (where the goal is unknown) shows that: a decode
that is only the intended move tracks the mean direction there too.

**Behaviour.** Per revisit step: the angle between the policy's mean
direction and the decoded vector (``follow_mean``), and between the mean
direction and the true vector (``align_mean``); Agent-HaSH's exploit
diagnostic calls the cosines of these follow_q and align_true
(``analysis/nav_tri/behavior_probe.py``). The same with the sampled action
(``follow``, ``align``). The headline uses the mean direction: the sampled
action adds the policy's own spread, which on the in-context arms puts even
successful revisits 70 to 75 degrees off the goal at the median. Per revisit
trial: the median of each angle over its kept steps. A failed revisit trial
**decodes** if its median decode error is at most the threshold and
**follows** if its median follow angle is (the 2 x 2). The same 2 x 2 is
counted with each control's decode in place of the state's, which gives the
count a goal-blind decoder reaches in each cell. A trial is
**swap-consistent** if the decoded vector's median angle to another found
goal's vector (that goal's arena-local cell minus the current position) is at
most the threshold and below its median error to its own goal. Swaps are
counted beside the 2 x 2 (and, as a variant, carved out before it), against
a chance count from foil goals: as many goal cells as the trial has other
found goals, from arenas of the other fold (never in the lifetime). The
thresholds are a grid (``THRESHOLDS_DEG``; the headline at
``HEADLINE_DEG``). Movement: the speed between consecutive kept steps of a
trial (cells per step) and the share of steps below ``STUCK_SPEED``.

**Adapters.** ``DecodeAdapter`` is all the analysis needs from a model:
``play`` the lifetime plans and report each kept step (``StepBatch``), the
state's feature blocks, and optionally the zero-state control and fixed
readouts.
``InContextDecodeAdapter`` implements it for the in-context agent on top of
``ictx_probe.play_rows``.

    python -m analysis.paper_memory.goal_decode \\
        --training T4-ictx-gru512-noxi-s42 --label final --sets tune
"""
from __future__ import annotations

import abc
import argparse
import dataclasses
import hashlib
import json
import math
import os
import socket
import sys
import time
from pathlib import Path

import numpy as np

from . import paths, store, testsets, xi_tables
from . import protocol as P

VERSION = 2
ORDER_TAG = "pm.goal_decode.order.v1"
FOIL_TAG = "pm.goal_decode.foil.v1"
#: The episode field of every key is EPISODE_BASE + the lifetime index.
EPISODE_BASE = 2000
DEFAULT_SCHEDULE = P.K10PASS
DEFAULT_N_ARENAS = 10
DEFAULT_LIFETIMES = 16
DEFAULT_STRIDE = 4
#: lambda = LAMBDA_PER_FEATURE x the number of features (the probe's rule).
LAMBDA_PER_FEATURE = 1.0
#: The whole-state decoder is also fit at these multiples of lambda.
LAMBDA_SENSITIVITY = (100.0, 10000.0)
#: A feature's scale is at least this fraction of the median scale (gram).
SD_FLOOR_FRAC = 0.1
THRESHOLDS_DEG = (30.0, 45.0, 60.0)
HEADLINE_DEG = 45.0
#: Arena-disjoint folds by protocol seed.
FOLDS = {"tune": (tuple(testsets.TUNE_SEEDS[:1]), tuple(testsets.TUNE_SEEDS[1:2])),
         "test": (tuple(testsets.TEST_SEEDS[:4]), tuple(testsets.TEST_SEEDS[4:8]))}
#: Step-index bins for the decode by time within a trial: [lo, hi).
T_BINS = (0, 1, 5, 20, 50, 100, P.STORE_CAP + 1)
#: Columns of the target matrix.
TARGETS = {"allo": (0, 2), "ego": (2, 4), "goal": (4, 6), "pos": (6, 8)}
#: Targets scored by distance in cells; the others by angle.
CELL_TARGETS = ("goal", "pos")
#: Speed below which a step counts as stuck (cells per step).
STUCK_SPEED = 0.05
OUT_SUBDIR = "goal_decode"
SUMMARY = "summary.json"
TABLE_MD = "summary.md"
TRIALS = "trials.npz"
CHUNK = 65536
#: Elements per chunk of the ridge passes (2 GB in float64).
CHUNK_ELEMENTS = 1 << 28


class DecodeError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# What a model gives the analysis
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class TrialPlan:
    """One store-allowed trial. ``arena`` has ``index``, ``goal`` (the
    arena-local goal cell), ``goal_radius`` and, for a real model,
    ``new_env()`` (``protocol.Arena``). ``update`` is the key's update field,
    the 1-based index of the trial in its lifetime."""
    arena: object
    update: int
    cap: int


@dataclasses.dataclass
class LifetimePlan:
    """One lifetime: its set, its trials in order, the key parts and the xi
    tables of its set (None for a model that reads no xi)."""
    set_index: int
    protocol_seed: int
    lifetime: int
    episode: int
    order: list
    trials: list
    keys: object
    xi: object | None = None


@dataclasses.dataclass
class StepBatch:
    """The kept steps of one forward pass, one entry per row.

    ``trial`` is 0-based within the row's lifetime; ``t`` is the number of
    moves made in the trial before this step; ``pos`` the arena-local
    position the forward pass read (float, cells); ``heading`` radians
    clockwise from north; ``action`` the move drawn (allocentric dx, dy);
    ``mean_dir`` the unit vector of the policy's mean direction (NaN if the
    model has none); ``at_goal`` whether the step is inside the goal radius
    (the trial's arrival); ``state`` the state after the forward pass, (n, D);
    ``obs`` the policy's input at the step, (n, Din)."""
    rows: np.ndarray
    trial: np.ndarray
    t: np.ndarray
    pos: np.ndarray
    heading: np.ndarray
    action: np.ndarray
    mean_dir: np.ndarray
    at_goal: np.ndarray
    state: np.ndarray
    obs: np.ndarray


class DecodeAdapter(abc.ABC):
    """What the goal decoder needs from a model (B21).

    ``play`` runs every plan's trials in order, each lifetime on its own
    carried state or learner, with no evaluation episodes in between, and
    calls ``on_steps`` with the kept steps (``t % stride == 0``) of every
    forward pass. It returns, per plan, one result per trial with ``reached``
    and ``steps`` (``protocol.EpisodeResult``). ``state_blocks`` names
    feature ranges of the state; the last is the block the action reads.
    ``zero_state`` is the network's state after one pass from its initial
    state on each input row, or None when the model has no such control.
    ``readouts`` are linear readouts of the allocentric goal vector that the
    model carries: name -> {"block": a name of ``state_blocks`` or "state",
    "weight": (2, width), "bias": (2,), "scale": cells per output unit,
    "what": text}.
    """
    name = "adapter"

    @abc.abstractmethod
    def describe(self) -> dict:
        ...

    @abc.abstractmethod
    def state_blocks(self) -> dict:
        ...

    @abc.abstractmethod
    def play(self, plans: list, *, stride: int, on_steps) -> list:
        ...

    def zero_state(self, obs: np.ndarray) -> np.ndarray | None:
        return None

    def readouts(self) -> dict:
        return {}


class InContextDecodeAdapter(DecodeAdapter):
    """The in-context agent (``incontext_adapter.InContextModel``), played
    by ``ictx_probe.play_rows`` with every lifetime as one row of one batch.
    The state is the GRU's state, every layer, layer-major (as the probe
    flattens it); the blocks are its layers."""
    name = "incontext"

    def __init__(self, model):
        self.model = model
        self.layers = int(model.cfg.agent.num_rnn_layers)
        self.hidden = int(model.cfg.agent.hidden_size)

    def describe(self) -> dict:
        from .incontext_adapter import reads_xi
        return {"name": self.name, "checkpoint": self.model.checkpoint,
                "checkpoint_sha256": self.model.checkpoint_sha256,
                "weights_sha256": self.model.weights_sha256,
                "layers": self.layers, "hidden": self.hidden,
                "reads_xi": bool(reads_xi(self.model.cfg)),
                "state": "the GRU state after the step's forward pass, every layer, "
                         "layer-major",
                "player": "ictx_probe.play_rows (one row per lifetime), on_forward hook"}

    def state_blocks(self) -> dict:
        H = self.hidden
        return {f"layer{i}": (i * H, (i + 1) * H) for i in range(self.layers)}

    def play(self, plans, *, stride: int, on_steps) -> list:
        import torch
        from hopfield_nav.evaluation.protocols import env_xy_float
        from hopfield_nav.policy.polar_head import PolarMove

        from .ictx_probe import Episode, play_rows

        queues, keys, xi = [], [], []
        for pl in plans:
            q = []
            for i, tp in enumerate(pl.trials):
                if int(tp.update) != i + 1:
                    raise DecodeError(f"trial {i} of lifetime {pl.lifetime} has update "
                                      f"{tp.update}, not its 1-based index {i + 1}")
                q.append(Episode(arena=tp.arena, phase=P.PHASE_STORE, update=int(tp.update),
                                 episode=int(pl.episode), cap=int(tp.cap), mode=P.STORE))
            queues.append(q)
            keys.append(pl.keys)
            xi.append(pl.xi)
        use_xi = None if all(x is None for x in xi) else xi
        stride = int(stride)

        def hook(rows, obs, x, out, acts):
            t = np.array([o.t for o in obs], dtype=np.int64)
            keep = np.flatnonzero(t % stride == 0)
            if not len(keep):
                return
            n = len(obs)
            kt = torch.as_tensor(keep, dtype=torch.long, device=x.device)
            st = out[3][:, kt].permute(1, 0, 2).reshape(len(keep), -1)
            move = out[0]
            if isinstance(move, PolarMove):
                th = move.theta.reshape(n, -1)[:, 0].double().cpu().numpy()[keep]
                md = np.stack([np.cos(th), np.sin(th)], 1)
            else:
                mu = move.mean.reshape(n, -1)[:, :2].double().cpu().numpy()[keep]
                md = mu / np.maximum(np.linalg.norm(mu, axis=1, keepdims=True), 1e-12)
            on_steps(StepBatch(
                rows=np.asarray(rows, dtype=np.int64)[keep],
                trial=np.array([int(obs[i].key[3]) - 1 for i in keep], dtype=np.int64),
                t=t[keep],
                pos=np.stack([env_xy_float(obs[i].env) for i in keep]).astype(np.float64),
                heading=np.array([float(obs[i].heading) for i in keep], dtype=np.float64),
                action=np.asarray(acts, dtype=np.float32)[keep],
                mean_dir=md.astype(np.float32),
                at_goal=np.array([bool(obs[i].at_goal) for i in keep]),
                state=st.float().cpu().numpy(),
                obs=x[kt, 0].float().cpu().numpy()))

        out = play_rows(self.model, queues, keys, use_xi, on_forward=hook)
        self.counts = {"forward_passes": int(out["forward_passes"]),
                       "env_steps": int(out["env_steps"])}
        return out["results"]

    def readouts(self) -> dict:
        """The aided arm's ``goal_disp_head``: linear on the top layer's
        output (``head_mlp_layers`` 0), fit in training to the collector's
        goal_disp / 10 (``updates/sup.py``) and in decode pretraining to the
        synthetic goal vector / 10."""
        agent = self.model.agent
        head = getattr(agent, "goal_disp_head", None)
        if head is None:
            return {}
        if getattr(agent, "head_mlp", None) is not None:
            raise DecodeError("goal_disp_head reads head_mlp's output, not the GRU state")
        return {"goal_disp_head": {
            "block": f"layer{self.layers - 1}",
            "weight": head.weight.detach().double().cpu().numpy(),
            "bias": head.bias.detach().double().cpu().numpy(), "scale": 10.0,
            "what": "the aided arm's decode head (an output the action never reads), "
                    "times 10"}}

    def zero_state(self, obs: np.ndarray) -> np.ndarray:
        from .ictx_probe import zero_state_states
        out = np.zeros((len(obs), self.layers * self.hidden), dtype=np.float16)
        step = _chunk(self.layers * self.hidden)
        for a in range(0, len(obs), step):
            out[a:a + step] = zero_state_states(
                self.model, np.asarray(obs[a:a + step], dtype=np.float32))
        return out


# ---------------------------------------------------------------------------
# Sets and lifetime plans
# ---------------------------------------------------------------------------

def _seed(*parts) -> int:
    payload = "\x1f".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=16).digest(), "big")


def lifetime_order(stream: int, protocol_seed: int, lifetime: int, n_set: int) -> np.ndarray:
    """A permutation of the set's arena indices for one lifetime."""
    rng = np.random.Generator(np.random.PCG64(
        _seed(ORDER_TAG, int(stream), int(protocol_seed), int(lifetime), int(n_set))))
    return rng.permutation(int(n_set))


@dataclasses.dataclass
class DecodeSet:
    """One set's arenas (all of them, file order) and xi tables."""
    protocol_seed: int
    arenas: list
    xi: object | None = None


def plan_lifetimes(sets: list, *, stream: int, n_lifetimes: int, n_arenas: int,
                   schedule=DEFAULT_SCHEDULE, cap: int = P.STORE_CAP) -> list:
    """``n_lifetimes`` plans per set: arrival order = the first ``n_arenas``
    of ``lifetime_order``, trials by ``ictx_probe.lifetime_trials``, keys
    with episode ``EPISODE_BASE`` + lifetime."""
    from .ictx_probe import lifetime_trials
    plans = []
    for si, s in enumerate(sets):
        if not 1 <= int(n_arenas) <= len(s.arenas):
            raise DecodeError(f"set {s.protocol_seed} has {len(s.arenas)} arenas, asked "
                              f"for {n_arenas}")
        for lt in range(int(n_lifetimes)):
            order = [int(a) for a in lifetime_order(stream, s.protocol_seed, lt,
                                                    len(s.arenas))[:int(n_arenas)]]
            trials = [TrialPlan(arena=s.arenas[a], update=t, cap=int(cap))
                      for t, (_, a) in enumerate(lifetime_trials(order, schedule), start=1)]
            plans.append(LifetimePlan(set_index=si, protocol_seed=int(s.protocol_seed),
                                      lifetime=lt, episode=EPISODE_BASE + lt, order=order,
                                      trials=trials, keys=P.Keys(int(stream),
                                                                 int(s.protocol_seed)),
                                      xi=s.xi))
    return plans


class Recorder:
    """Collects ``StepBatch``es; states as float16 (a GRU state lies in
    [-1, 1]), inputs as float32 (raw xi values are small)."""

    def __init__(self):
        self.parts: list = []

    def __call__(self, b: StepBatch) -> None:
        self.parts.append(dataclasses.replace(
            b, state=np.asarray(b.state, dtype=np.float16),
            obs=np.asarray(b.obs, dtype=np.float32)))

    def arrays(self) -> dict:
        if not self.parts:
            raise DecodeError("no steps were recorded")
        return {f.name: np.concatenate([getattr(p, f.name) for p in self.parts])
                for f in dataclasses.fields(StepBatch)}


def collect(adapter: DecodeAdapter, plans: list, *, stride: int) -> tuple[list, dict]:
    """Play the plans; return the per-plan trial results and the kept steps."""
    rec = Recorder()
    results = adapter.play(plans, stride=stride, on_steps=rec)
    if len(results) != len(plans):
        raise DecodeError(f"{len(results)} result lists for {len(plans)} plans")
    for pl, res in zip(plans, results):
        if len(res) != len(pl.trials):
            raise DecodeError(f"lifetime {pl.lifetime} of set {pl.protocol_seed}: "
                              f"{len(res)} results for {len(pl.trials)} trials")
    return results, rec.arrays()


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

def ego(v: np.ndarray, heading: np.ndarray) -> np.ndarray:
    """Allocentric (dx, dy) to egocentric (forward, right); the heading is
    clockwise from north, forward = (sin h, cos h)."""
    s, c = np.sin(heading), np.cos(heading)
    return np.stack([v[:, 0] * s + v[:, 1] * c, v[:, 0] * c - v[:, 1] * s], 1)


def allo(e: np.ndarray, heading: np.ndarray) -> np.ndarray:
    """The inverse of ``ego``."""
    s, c = np.sin(heading), np.cos(heading)
    return np.stack([e[:, 0] * s + e[:, 1] * c, e[:, 0] * c - e[:, 1] * s], 1)


def angles(a: np.ndarray, b: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Row-wise angle between 2-vectors in degrees; NaN where either is ~0."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    na, nb = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
    c = (a * b).sum(-1) / np.maximum(na * nb, eps)
    out = np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))
    out[(na <= eps) | (nb <= eps)] = np.nan
    return out


def r2(yhat: np.ndarray, y: np.ndarray) -> float:
    """1 - SSE / SST over every column, SST about the scored targets' mean."""
    y = np.asarray(y, dtype=np.float64)
    if len(y) < 2:
        return float("nan")
    sse = float(((np.asarray(yhat, dtype=np.float64) - y) ** 2).sum())
    sst = float(((y - y.mean(0)) ** 2).sum())
    return 1.0 - sse / sst if sst > 0 else float("nan")


def _nanmedian(a) -> float:
    a = np.asarray(a, dtype=np.float64)
    a = a[np.isfinite(a)]
    return float(np.median(a)) if len(a) else float("nan")


def _nanmean(a) -> float:
    a = np.asarray(a, dtype=np.float64)
    a = a[np.isfinite(a)]
    return float(a.mean()) if len(a) else float("nan")


# ---------------------------------------------------------------------------
# Ridge, standardised on the fit split, in the primal
# ---------------------------------------------------------------------------

def _chunk(width: int) -> int:
    return max(1024, min(CHUNK, CHUNK_ELEMENTS // max(int(width), 1)))


def _device(device):
    import torch
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device)


def gram(X: np.ndarray, Y: np.ndarray, rows: np.ndarray, device="cpu",
         sd_floor: float = SD_FLOOR_FRAC) -> dict:
    """Sufficient statistics of ridge on ``X[rows]`` standardised by their
    own mean and standard deviation (ddof 0, a constant feature keeps scale
    1, as ``ictx_probe.standardise``), and ``Y[rows]`` centred: the
    standardised Gram matrix, X^T (Y - mean Y), the means and the scales.
    A scale below ``sd_floor`` x the median scale of the non-constant
    features is raised to that (``n_floored`` counts them): a unit nearly
    constant on the fit arenas would otherwise blow up on the scored ones.
    ``sd_floor`` 0 is the probe's estimator exactly."""
    import torch
    dev = _device(device)
    rows = np.asarray(rows, dtype=np.int64)
    D, k = X.shape[1], Y.shape[1]
    n = len(rows)
    if n < 2:
        raise DecodeError(f"{n} rows to fit")
    f64 = torch.float64
    s1 = torch.zeros(D, dtype=f64, device=dev)
    xx = torch.zeros(D, D, dtype=f64, device=dev)
    xy = torch.zeros(D, k, dtype=f64, device=dev)
    ys = torch.zeros(k, dtype=f64, device=dev)
    step = _chunk(D)
    for a in range(0, n, step):
        r = rows[a:a + step]
        x = torch.from_numpy(np.asarray(X[r], dtype=np.float32)).to(dev, f64)
        y = torch.from_numpy(np.asarray(Y[r], dtype=np.float64)).to(dev)
        s1 += x.sum(0)
        xx += x.T @ x
        xy += x.T @ y
        ys += y.sum(0)
    mu, ybar = s1 / n, ys / n
    cov = xx / n - torch.outer(mu, mu)
    var = torch.diagonal(cov).clone()
    tiny = 1e-10 * torch.clamp(mu * mu, min=1.0)
    ok = var > tiny
    sd = torch.where(ok, torch.sqrt(torch.clamp(var, min=0.0)), torch.ones_like(var))
    n_floored = 0
    if sd_floor > 0 and bool(ok.any()):
        floor = float(sd_floor) * torch.median(sd[ok])
        low = ok & (sd < floor)
        n_floored = int(low.sum())
        sd = torch.where(low, floor, sd)
    G = n * cov / torch.outer(sd, sd)
    xyc = (xy - n * torch.outer(mu, ybar)) / sd[:, None]
    return {"G": G, "xy": xyc, "mu": mu, "sd": sd, "ybar": ybar, "n": n, "D": D,
            "n_floored": n_floored}


def solve(g: dict, lo: int = 0, hi: int | None = None,
          lam_scale: float = LAMBDA_PER_FEATURE) -> dict:
    """Ridge weights on features [lo, hi) of a ``gram``, lambda = lam_scale x
    the number of those features."""
    import torch
    hi = g["D"] if hi is None else int(hi)
    d = hi - lo
    G = g["G"][lo:hi, lo:hi]
    lam = float(lam_scale) * d
    W = torch.linalg.solve(G + lam * torch.eye(d, dtype=G.dtype, device=G.device),
                           g["xy"][lo:hi])
    return {"W": W, "mu": g["mu"][lo:hi], "sd": g["sd"][lo:hi], "ybar": g["ybar"],
            "lo": lo, "hi": hi, "lam": lam}


def predict(dec: dict, X: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """The decoder's prediction on ``X[rows]``, (len(rows), k) float64."""
    import torch
    rows = np.asarray(rows, dtype=np.int64)
    W = dec["W"]
    out = np.zeros((len(rows), W.shape[1]), dtype=np.float64)
    lo, hi = dec["lo"], dec["hi"]
    step = _chunk(hi - lo)
    for a in range(0, len(rows), step):
        r = rows[a:a + step]
        x = torch.from_numpy(np.asarray(X[r, lo:hi], dtype=np.float32)).to(
            W.device, W.dtype)
        out[a:a + len(r)] = (((x - dec["mu"]) / dec["sd"]) @ W + dec["ybar"]).cpu().numpy()
    return out


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------

def trial_table(plans: list, results: list, folds: tuple) -> dict:
    """One row per trial of every plan: its lifetime row, index, set, fold,
    arena, goal, outcome, whether it is a revisit (and of which type), and
    the other arenas found before it."""
    seed_fold = {int(p): f for f, seeds in enumerate(folds) for p in seeds}
    cols = {k: [] for k in ("row", "trial", "set_index", "protocol_seed", "fold", "arena",
                            "goal_x", "goal_y", "goal_radius", "reached", "steps",
                            "revisit", "rtype", "n_found_before")}
    others, base = [], []
    for r, (pl, res) in enumerate(zip(plans, results)):
        if int(pl.protocol_seed) not in seed_fold:
            raise DecodeError(f"set {pl.protocol_seed} is in no fold {folds}")
        base.append(len(cols["row"]))
        found: dict = {}
        prev_arena = None
        for i, (tp, er) in enumerate(zip(pl.trials, res)):
            a = int(tp.arena.index)
            if int(er.arena) != a:
                raise DecodeError(f"lifetime {pl.lifetime} trial {i}: result for arena "
                                  f"{er.arena}, planned {a}")
            g = tuple(float(v) for v in tp.arena.goal)
            rev = a in found
            cols["row"].append(r)
            cols["trial"].append(i)
            cols["set_index"].append(int(pl.set_index))
            cols["protocol_seed"].append(int(pl.protocol_seed))
            cols["fold"].append(seed_fold[int(pl.protocol_seed)])
            cols["arena"].append(a)
            cols["goal_x"].append(g[0])
            cols["goal_y"].append(g[1])
            cols["goal_radius"].append(float(tp.arena.goal_radius))
            cols["reached"].append(bool(er.reached))
            cols["steps"].append(int(er.steps))
            cols["revisit"].append(rev)
            cols["rtype"].append(-1 if not rev else (0 if prev_arena == a else 1))
            oth = [found[b] for b in sorted(found) if b != a]
            cols["n_found_before"].append(len(oth))
            others.append(np.array(oth, dtype=np.float64).reshape(-1, 2))
            if er.reached and a not in found:
                found[a] = g
            prev_arena = a
    out = {k: np.array(v) for k, v in cols.items()}
    out["base"] = np.array(base, dtype=np.int64)
    out["others"] = others
    return out


def step_labels(tt: dict, steps: dict) -> dict:
    """Per kept step: its trial row in ``tt``, fold, the targets and the
    masks (``valid``: outside the goal radius, not the arrival step)."""
    tid = tt["base"][steps["rows"]] + steps["trial"]
    if np.any(tt["row"][tid] != steps["rows"]) or np.any(tt["trial"][tid] != steps["trial"]):
        raise DecodeError("a step names a trial its plan does not have")
    goal = np.stack([tt["goal_x"][tid], tt["goal_y"][tid]], 1)
    v = goal - steps["pos"]
    dist = np.linalg.norm(v, axis=1)
    valid = (~steps["at_goal"].astype(bool)) & (dist > tt["goal_radius"][tid])
    Y = np.concatenate([v, ego(v, steps["heading"]), goal, steps["pos"]], 1)
    return {"tid": tid, "fold": tt["fold"][tid], "goal": goal, "v": v, "Y": Y,
            "dist": dist, "valid": valid,
            "revisit": valid & tt["revisit"][tid],
            "prefind": valid & ~tt["revisit"][tid],
            "reached": tt["reached"][tid], "rtype": tt["rtype"][tid]}


# ---------------------------------------------------------------------------
# Cross-fitted decoding
# ---------------------------------------------------------------------------

def crossfit(X: np.ndarray, Y: np.ndarray, fold: np.ndarray, fit_mask: np.ndarray,
             score_mask: np.ndarray, blocks: dict, *, device="cpu",
             sensitivity: dict | None = None) -> dict:
    """For each block name -> (lo, hi) of X, every scored step's prediction
    from the decoder fit on the other fold, at lambda = the block's width,
    and for a block in ``sensitivity`` (name -> scales) also at those
    multiples. Returns {(block, scale): (n_steps, k) with NaN off the scored
    steps}, and the fit counts under ``"_n_fit"``."""
    sensitivity = sensitivity or {}
    out: dict = {(name, s): np.full((len(X), Y.shape[1]), np.nan)
                 for name in blocks for s in (LAMBDA_PER_FEATURE, *sensitivity.get(name, ()))}
    n_fit = {}
    for f in (0, 1):
        fit = np.flatnonzero(fit_mask & (fold == f))
        sc = np.flatnonzero(score_mask & (fold == 1 - f))
        n_fit[f] = int(len(fit))
        if len(fit) < 2 or not len(sc):
            continue
        g = gram(X, Y, fit, device)
        n_fit[f"floored_{f}"] = int(g["n_floored"])
        for name, (lo, hi) in blocks.items():
            for s in (LAMBDA_PER_FEATURE, *sensitivity.get(name, ())):
                out[(name, s)][sc] = predict(solve(g, lo, hi, s), X, sc)
        del g
    out["_n_fit"] = n_fit
    return out


def reference(Y: np.ndarray, pos: np.ndarray, heading: np.ndarray, fold: np.ndarray,
              fit_mask: np.ndarray, score_mask: np.ndarray) -> np.ndarray:
    """The position-only reference: the fit fold's mean goal minus the true
    position, rotated by the true heading for the egocentric columns; the fit
    fold's mean goal and mean position for the cell targets."""
    out = np.full(Y.shape, np.nan)
    for f in (0, 1):
        fit = fit_mask & (fold == f)
        sc = np.flatnonzero(score_mask & (fold == 1 - f))
        if not fit.any() or not len(sc):
            continue
        gbar = Y[fit, 4:6].mean(0)
        pbar = Y[fit, 6:8].mean(0)
        v = gbar[None, :] - pos[sc]
        out[sc] = np.concatenate([v, ego(v, heading[sc]), np.repeat(gbar[None], len(sc), 0),
                                  np.repeat(pbar[None], len(sc), 0)], 1)
    return out


def decode_metrics(pred: np.ndarray, Y: np.ndarray, mask: np.ndarray) -> dict:
    """R^2 of each target, the angle error of the vector targets (mean and
    median, degrees) and the median error of the cell targets (cells), over
    the steps of ``mask`` where the target's prediction is finite (a fixed
    readout predicts only the vectors)."""
    out = {"n": int((mask & np.all(np.isfinite(pred[:, 0:2]), axis=1)).sum())}
    for name, (a, b) in TARGETS.items():
        m = mask & np.all(np.isfinite(pred[:, a:b]), axis=1)
        if m.sum() < 2:
            continue
        out[f"r2_{name}"] = r2(pred[m, a:b], Y[m, a:b])
        if name in CELL_TARGETS:
            out[f"{name}_err_cells_median"] = _nanmedian(
                np.linalg.norm(pred[m, a:b] - Y[m, a:b], axis=1))
        else:
            ang = angles(pred[m, a:b], Y[m, a:b])
            out[f"ang_{name}_mean"] = _nanmean(ang)
            out[f"ang_{name}_median"] = _nanmedian(ang)
    return out


def apply_readout(r: dict, X: np.ndarray, blocks: dict, heading: np.ndarray) -> np.ndarray:
    """A fixed readout's predictions on every step: the allocentric vector,
    its egocentric rotation, NaN for the cell targets."""
    lo, hi = blocks[r["block"]]
    W = np.asarray(r["weight"], dtype=np.float64)
    b = np.asarray(r["bias"], dtype=np.float64)
    if W.shape != (2, hi - lo) or b.shape != (2,):
        raise DecodeError(f"readout weight {W.shape} and bias {b.shape} do not fit block "
                          f"{r['block']} of width {hi - lo}")
    v = np.empty((len(X), 2))
    step = _chunk(hi - lo)
    for a in range(0, len(X), step):
        v[a:a + step] = (np.asarray(X[a:a + step, lo:hi], dtype=np.float64) @ W.T + b) \
            * float(r["scale"])
    out = np.full((len(X), max(e for _, e in TARGETS.values())), np.nan)
    out[:, 0:2] = v
    out[:, 2:4] = ego(v, heading)
    return out


# ---------------------------------------------------------------------------
# Trials: follow, swap, classification
# ---------------------------------------------------------------------------

def _foil_goals(fold_goals: dict, fold: int, n: int, row: int, trial: int) -> np.ndarray:
    pool = fold_goals[1 - fold]
    if n == 0 or not len(pool):
        return np.zeros((0, 2))
    rng = np.random.Generator(np.random.PCG64(_seed(FOIL_TAG, int(row), int(trial))))
    return pool[rng.choice(len(pool), size=n, replace=len(pool) < n)]


def _best_other(vhat: np.ndarray, pos: np.ndarray, goals: np.ndarray) -> tuple[float, int]:
    """The smallest median angle between the decoded vectors and the vectors
    to each of ``goals`` (arena-local cells), and its index (-1 if none)."""
    best, arg = float("nan"), -1
    for j, g in enumerate(goals):
        m = _nanmedian(angles(vhat, g[None, :] - pos))
        if np.isfinite(m) and not (m >= best):
            best, arg = m, j
    return best, arg


CONTROLS = ("ref", "input", "zero_state", "top")


def trial_rows(tt: dict, lab: dict, steps: dict, preds: dict, fold_goals: dict,
               controls: tuple = CONTROLS) -> dict:
    """Per revisit trial with a valid kept step: the median angles that
    classify it. ``preds`` holds the cross-fitted predictions under names
    (the state's, and each of ``controls``); for each control, its decode
    error (the column named after it) and the mean direction's angle to its
    decode (``follow_mean_{name}``)."""
    sel = np.flatnonzero(lab["revisit"])
    tid = lab["tid"][sel]
    order = np.argsort(tid, kind="stable")
    sel, tid = sel[order], tid[order]
    cuts = np.flatnonzero(np.diff(tid)) + 1
    groups = np.split(sel, cuts)
    fields = ("tid", "reached", "rtype", "fold", "n_steps", "n_found_before", "dec", "dec_ego",
              "follow", "follow_ego", "follow_mean_ego", "align", "follow_mean", "align_mean",
              "other_best", "own_other_sep", "foil_best", "other_best_ego", "foil_best_ego",
              *controls, *(f"follow_mean_{c}" for c in controls))
    out = {k: [] for k in fields}
    a_act, a_mean = steps["action"], steps["mean_dir"]
    for g in groups:
        if not len(g):
            continue
        t = int(lab["tid"][g[0]])
        v, pos, hd = lab["v"][g], steps["pos"][g], steps["heading"][g]
        vhat = preds["state"][g, 0:2]
        ehat = preds["state"][g, 2:4]
        others = tt["others"][t]
        ob, oj = _best_other(vhat, pos, others)
        foils = _foil_goals(fold_goals, int(tt["fold"][t]), len(others), int(tt["row"][t]),
                            int(tt["trial"][t]))
        fb, _ = _best_other(vhat, pos, foils)
        ehat_allo = allo(ehat, hd)
        out["other_best_ego"].append(_best_other(ehat_allo, pos, others)[0])
        out["foil_best_ego"].append(_best_other(ehat_allo, pos, foils)[0])
        out["tid"].append(t)
        out["reached"].append(bool(tt["reached"][t]))
        out["rtype"].append(int(tt["rtype"][t]))
        out["fold"].append(int(tt["fold"][t]))
        out["n_steps"].append(len(g))
        out["n_found_before"].append(len(others))
        out["dec"].append(_nanmedian(angles(vhat, v)))
        out["dec_ego"].append(_nanmedian(angles(ehat, lab["Y"][g, 2:4])))
        out["follow"].append(_nanmedian(angles(a_act[g], vhat)))
        out["follow_ego"].append(_nanmedian(angles(a_act[g], ehat_allo)))
        out["follow_mean_ego"].append(_nanmedian(angles(a_mean[g], ehat_allo)))
        out["align"].append(_nanmedian(angles(a_act[g], v)))
        out["follow_mean"].append(_nanmedian(angles(a_mean[g], vhat)))
        out["align_mean"].append(_nanmedian(angles(a_mean[g], v)))
        out["other_best"].append(ob)
        out["own_other_sep"].append(_nanmedian(angles(v, others[oj][None, :] - pos))
                                    if oj >= 0 else float("nan"))
        out["foil_best"].append(fb)
        for name in controls:
            p = preds.get(name)
            out[name].append(_nanmedian(angles(p[g, 0:2], v)) if p is not None
                             else float("nan"))
            out[f"follow_mean_{name}"].append(_nanmedian(angles(a_mean[g], p[g, 0:2]))
                                              if p is not None else float("nan"))
    return {k: np.array(v) for k, v in out.items()}


CATEGORIES = ("swap", "decodes_follows", "decodes_not_follows", "not_decodes_follows",
              "not_decodes_not_follows")


def classify(tr: dict, sel: np.ndarray, thr: float, *, dec: str = "dec",
             follow: str = "follow_mean", swaps: bool = False, other: str = "other_best",
             foil: str = "foil_best") -> dict:
    """Counts of the categories over the trials ``sel`` at threshold ``thr``
    (degrees): the 2 x 2 of decodes x follows, after carving out swaps first
    when ``swaps``. NaN medians count as not passing. ``other`` and ``foil``
    name the columns of the decode's best angle to another found goal and to
    a foil goal."""
    d = np.nan_to_num(tr[dec][sel], nan=np.inf) <= thr
    f = np.nan_to_num(tr[follow][sel], nan=np.inf) <= thr
    ob = np.nan_to_num(tr[other][sel], nan=np.inf)
    sw = (ob <= thr) & (ob < np.nan_to_num(tr[dec][sel], nan=np.inf)) if swaps \
        else np.zeros(len(d), bool)
    rest = ~sw
    out = {"n": int(len(d)),
           "swap": int(sw.sum()),
           "decodes_follows": int((rest & d & f).sum()),
           "decodes_not_follows": int((rest & d & ~f).sum()),
           "not_decodes_follows": int((rest & ~d & f).sum()),
           "not_decodes_not_follows": int((rest & ~d & ~f).sum())}
    if swaps:
        fb = np.nan_to_num(tr[foil][sel], nan=np.inf)
        out["swap_foil_chance"] = int(((fb <= thr)
                                       & (fb < np.nan_to_num(tr[dec][sel], nan=np.inf))).sum())
        out["n_with_other_found_goals"] = int((tr["n_found_before"][sel] > 0).sum())
    return out


def swap_overlay(tr: dict, sel: np.ndarray, thr: float, *, dec: str = "dec",
                 other: str = "other_best", foil: str = "foil_best") -> dict:
    """Swap-consistent trials among ``sel`` (the decode's median angle to
    another found goal at most ``thr`` and below its error to its own goal),
    with the count that foil goals reach, over all of ``sel`` and over the
    trials that do not decode."""
    d = np.nan_to_num(tr[dec][sel], nan=np.inf)
    ob = np.nan_to_num(tr[other][sel], nan=np.inf)
    fb = np.nan_to_num(tr[foil][sel], nan=np.inf)
    sw = (ob <= thr) & (ob < d)
    fw = (fb <= thr) & (fb < d)
    nd = d > thr
    return {"n": int(len(d)), "n_with_other_found_goals": int((tr["n_found_before"][sel]
                                                                > 0).sum()),
            "swap": int(sw.sum()), "swap_foil_chance": int(fw.sum()),
            "n_not_decodes": int(nd.sum()), "swap_among_not_decodes": int((sw & nd).sum()),
            "foil_among_not_decodes": int((fw & nd).sum())}


def control_pass_rates(tr: dict, sel: np.ndarray, thr: float,
                       controls: tuple = CONTROLS) -> dict:
    """The share of trials ``sel`` whose median decode error is at most
    ``thr`` for the state and for each control (the rate a goal-blind
    decoder passes the 'decodes' rule)."""
    out = {}
    for name in ("dec", "dec_ego", *controls):
        v = tr[name][sel]
        out["state" if name == "dec" else "state_ego" if name == "dec_ego" else name] = (
            float(np.mean(np.nan_to_num(v, nan=np.inf) <= thr)) if len(v) else float("nan"))
    return out


# ---------------------------------------------------------------------------
# The analysis
# ---------------------------------------------------------------------------

def behaviour(tt: dict) -> dict:
    """Success of the decoder's own lifetimes: first trials in a new arena
    (search), follow-ups and returns, and searches after a miss."""
    rev, rt, ok = tt["revisit"], tt["rtype"], tt["reached"]
    first = np.zeros(len(rev), bool)
    seen = set()
    for i, (r, a) in enumerate(zip(tt["row"], tt["arena"])):
        if (r, a) not in seen:
            first[i] = True
            seen.add((r, a))

    def rate(m):
        return {"n": int(m.sum()), "success": float(ok[m].mean()) if m.any() else None}
    return {"first_trial_in_arena": rate(first), "unfound_later_trials": rate(~rev & ~first),
            "revisits": rate(rev), "follow_ups": rate(rev & (rt == 0)),
            "returns": rate(rev & (rt == 1)),
            "revisit_mean_steps": float(tt["steps"][rev].mean()) if rev.any() else None}


def fold_overlap(sets: list, folds: tuple, size: int | None = None) -> dict:
    """Arena-disjointness of the folds: arenas of one fold whose spec equals
    one of the other's (must be none), and pairs whose goals sit at the same
    absolute scaffold cell (offset + goal, within 2 cells, without the
    scaffold's wrap; the one way xi alone could carry a goal across folds)."""
    by_fold = {0: [], 1: []}
    seed_fold = {int(p): f for f, seeds in enumerate(folds) for p in seeds}
    for s in sets:
        f = seed_fold[int(s.protocol_seed)]
        for a in s.arenas:
            spec = getattr(a, "spec", None)
            off = tuple(int(v) for v in (getattr(spec, "offset", None) or (0, 0)))
            by_fold[f].append((json.dumps(spec.to_json(), sort_keys=True)
                               if spec is not None and hasattr(spec, "to_json") else None,
                               np.add(off, a.goal)))
    same_spec = sum(1 for k, _ in by_fold[1] if k is not None
                    and k in {k0 for k0, _ in by_fold[0]})
    g0 = np.array([g for _, g in by_fold[0]], dtype=np.float64).reshape(-1, 2)
    g1 = np.array([g for _, g in by_fold[1]], dtype=np.float64).reshape(-1, 2)
    shared = 0
    if len(g0) and len(g1):
        d = np.linalg.norm(g1[:, None, :] - g0[None, :, :], axis=2)
        shared = int((d.min(1) <= 2.0).sum())
    return {"identical_arenas": int(same_spec), "fold1_arenas_sharing_an_absolute_goal_"
            "cell_with_fold0_within_2": shared, "n_arenas": [len(by_fold[0]),
                                                             len(by_fold[1])]}


def movement(steps: dict, lab: dict) -> np.ndarray:
    """Per kept step, the speed since the trial's previous kept step (cells
    per step), NaN on a trial's first kept step."""
    order = np.lexsort((steps["t"], lab["tid"]))
    speed = np.full(len(order), np.nan)
    if len(order) < 2:
        return speed
    a, b = order[:-1], order[1:]
    dt = steps["t"][b] - steps["t"][a]
    ok = (lab["tid"][b] == lab["tid"][a]) & (dt > 0)
    d = np.linalg.norm(steps["pos"][b] - steps["pos"][a], axis=1)
    speed[b[ok]] = d[ok] / dt[ok]
    return speed


def analyse(plans: list, results: list, steps: dict, *, folds: tuple, blocks: dict,
            zero: np.ndarray | None = None, readouts: dict | None = None,
            device="cpu") -> tuple[dict, dict]:
    """Every readout from the played lifetimes. Returns the summary and the
    per-trial table (``trials.npz``)."""
    tt = trial_table(plans, results, folds)
    lab = step_labels(tt, steps)
    Y, fold = lab["Y"], lab["fold"]
    X = steps["state"]
    D = X.shape[1]
    names = list(blocks)
    top = names[-1]
    state_blocks = {"state": (0, D), **{n: tuple(blocks[n]) for n in names}}
    rv, pf = lab["revisit"], lab["prefind"]
    fail = rv & ~lab["reached"]
    succ = rv & lab["reached"]

    preds: dict = {}
    cf = crossfit(X, Y, fold, rv, rv | pf, state_blocks, device=device,
                  sensitivity={"state": LAMBDA_SENSITIVITY})
    n_fit = {"state_revisit": cf.pop("_n_fit")}
    for (name, s), arr in cf.items():
        if s == LAMBDA_PER_FEATURE:
            preds[name] = arr
    preds["top"] = preds.get(top)
    Xi = steps["obs"]
    ci = crossfit(Xi, Y, fold, rv, rv, {"input": (0, Xi.shape[1])}, device=device)
    n_fit["input_revisit"] = ci.pop("_n_fit")
    preds["input"] = ci.get(("input", LAMBDA_PER_FEATURE))
    if zero is not None:
        cz = crossfit(zero, Y, fold, rv, rv, {"zero_state": (0, zero.shape[1])},
                      device=device)
        n_fit["zero_state_revisit"] = cz.pop("_n_fit")
        preds["zero_state"] = cz.get(("zero_state", LAMBDA_PER_FEATURE))
    cp = crossfit(X, Y, fold, pf, pf, {"prefind": (0, D)}, device=device)
    n_fit["state_prefind"] = cp.pop("_n_fit")
    pre = cp.get(("prefind", LAMBDA_PER_FEATURE))
    ref_rv = reference(Y, steps["pos"], steps["heading"], fold, rv, rv)
    ref_pf = reference(Y, steps["pos"], steps["heading"], fold, pf, pf)
    preds["ref"] = ref_rv
    # fit on succeeded revisits only: the code the state holds when the
    # agent does return, scored on the other fold's failed ones
    cs = crossfit(X, Y, fold, succ, rv | pf, {"succfit": (0, D), "succfit_top": blocks[top]},
                  device=device)
    n_fit["state_succeeded"] = cs.pop("_n_fit")
    preds["succfit"] = cs[("succfit", LAMBDA_PER_FEATURE)]
    preds["succfit_top"] = cs[("succfit_top", LAMBDA_PER_FEATURE)]
    ro_names = []
    for rname, r in (readouts or {}).items():
        key = f"readout_{rname}"
        preds[key] = apply_readout(r, X, state_blocks, steps["heading"])
        ro_names.append(key)
    alt = ("succfit", "succfit_top", *ro_names)
    controls = (*CONTROLS, *alt)

    def dm(p, mask):
        return decode_metrics(p, Y, mask) if p is not None else None

    decode = {"revisit": {}, "revisit_failed": {}, "revisit_succeeded": {}}
    for name in ["state", *names, "input", "zero_state", *alt, "ref"]:
        p = preds.get(name)
        key = "position_reference" if name == "ref" else name
        decode["revisit"][key] = dm(p, rv)
        decode["revisit_failed"][key] = dm(p, fail)
        decode["revisit_succeeded"][key] = dm(p, succ)
    decode["revisit"]["state_lambda_sensitivity"] = {
        f"x{s:g}": dm(cf.get(("state", s)), rv) for s in LAMBDA_SENSITIVITY}
    decode["prefind"] = {"state_fit_on_prefind": dm(pre, pf),
                         "state_fit_on_revisits": dm(preds["state"], pf),
                         "position_reference": dm(ref_pf, pf),
                         **{name: dm(preds[name], pf) for name in alt}}
    decode["revisit_by_type"] = {
        typ: {"state": dm(preds["state"], rv & (lab["rtype"] == code)),
              "position_reference": dm(ref_rv, rv & (lab["rtype"] == code)),
              **{name: dm(preds[name], rv & (lab["rtype"] == code)) for name in alt}}
        for typ, code in (("follow_up", 0), ("return", 1))}
    by_t = []
    for lo, hi in zip(T_BINS[:-1], T_BINS[1:]):
        m = rv & (steps["t"] >= lo) & (steps["t"] < hi)
        row = {"t": [int(lo), int(hi)], "state": dm(preds["state"], m),
               "position_reference": dm(ref_rv, m),
               **{name: dm(preds[name], m) for name in alt}}
        # split by outcome: is the vector there at the start of a failed
        # revisit and lost, or never there?
        for tag, mo in (("failed", fail), ("succeeded", succ)):
            row[tag] = {("position_reference" if name == "ref" else name):
                        dm(preds[name], m & mo) for name in ("state", "top", *alt, "ref")
                        if preds.get(name) is not None}
        by_t.append(row)
    decode["revisit_by_step"] = by_t

    # behaviour per revisit step, pooled
    vhat = preds["state"][:, 0:2]
    step_beh = {}
    for tag, m in (("revisit", rv), ("revisit_failed", fail), ("revisit_succeeded", succ)):
        m = m & np.all(np.isfinite(vhat), axis=1)
        step_beh[tag] = {
            "n": int(m.sum()),
            "follow_median": _nanmedian(angles(steps["action"][m], vhat[m])),
            "align_median": _nanmedian(angles(steps["action"][m], lab["v"][m])),
            "follow_mean_dir_median": _nanmedian(angles(steps["mean_dir"][m], vhat[m])),
            "align_mean_dir_median": _nanmedian(angles(steps["mean_dir"][m], lab["v"][m])),
            "follow_cos_mean": _nanmean(np.cos(np.radians(
                angles(steps["action"][m], vhat[m])))),
            "align_cos_mean": _nanmean(np.cos(np.radians(
                angles(steps["action"][m], lab["v"][m])))),
            "follow_mean_dir_cos_mean": _nanmean(np.cos(np.radians(
                angles(steps["mean_dir"][m], vhat[m])))),
            "align_mean_dir_cos_mean": _nanmean(np.cos(np.radians(
                angles(steps["mean_dir"][m], lab["v"][m])))),
            "decode_cos_mean": _nanmean(np.cos(np.radians(angles(vhat[m], lab["v"][m]))))}
    # How closely the mean direction tracks each decode where the goal is
    # not known yet: a decode that is only the intended move tracks it here
    # as well as on revisits.
    md = steps["mean_dir"]
    for tag, m in (("prefind", pf), ("revisit_failed", fail), ("revisit_succeeded", succ)):
        step_beh.setdefault(tag, {"n": int(m.sum())})
        step_beh[tag]["align_mean_dir_median"] = _nanmedian(angles(md[m], lab["v"][m]))
        step_beh[tag]["mean_dir_vs_decode_median"] = {
            name: _nanmedian(angles(md[m], preds[name][m, 0:2]))
            for name in ("state", "top", *alt) if preds.get(name) is not None}
    speed = movement(steps, lab)
    moves = {}
    for tag, m in (("revisit_failed", fail), ("revisit_succeeded", succ), ("prefind", pf)):
        sp = speed[m & np.isfinite(speed)]
        moves[tag] = {"n": int(len(sp)), "speed_median": _nanmedian(sp),
                      "speed_mean": _nanmean(sp),
                      "stuck_share": float(np.mean(sp < STUCK_SPEED)) if len(sp) else None}

    fold_goals = {f: np.unique(np.stack([tt["goal_x"][tt["fold"] == f],
                                         tt["goal_y"][tt["fold"] == f]], 1), axis=0)
                  for f in (0, 1)}
    tr = trial_rows(tt, lab, steps, preds, fold_goals, controls)
    failed = ~tr["reached"] if len(tr["tid"]) else np.zeros(0, bool)
    classes = {}
    for thr in THRESHOLDS_DEG:
        k = f"{thr:g}"
        fsel, ssel = np.flatnonzero(failed), np.flatnonzero(~failed)
        classes[k] = {
            "failed": classify(tr, fsel, thr),
            "failed_controls": {name: classify(tr, fsel, thr, dec=name,
                                               follow=f"follow_mean_{name}")
                                for name in controls},
            "swap_overlay": swap_overlay(tr, fsel, thr),
            "swap_overlay_egocentric": swap_overlay(tr, fsel, thr, dec="dec_ego",
                                                    other="other_best_ego",
                                                    foil="foil_best_ego"),
            "failed_sampled_action": classify(tr, fsel, thr, follow="follow"),
            "failed_egocentric_decode": classify(tr, fsel, thr, dec="dec_ego",
                                                 follow="follow_mean_ego"),
            "failed_swap_first": classify(tr, fsel, thr, swaps=True),
            "succeeded": classify(tr, ssel, thr),
            "succeeded_controls": {name: classify(tr, ssel, thr, dec=name,
                                                  follow=f"follow_mean_{name}")
                                   for name in controls},
            "decodes_pass_rate_failed": control_pass_rates(tr, fsel, thr, controls),
            "decodes_pass_rate_succeeded": control_pass_rates(tr, ssel, thr, controls),
            "by_type": {typ: {"failed": classify(tr, sel, thr),
                              "swap_overlay": swap_overlay(tr, sel, thr),
                              "decodes_pass_rate": control_pass_rates(tr, sel, thr, controls)}
                        for typ, sel in (
                            ("follow_up", np.flatnonzero(failed & (tr["rtype"] == 0))),
                            ("return", np.flatnonzero(failed & (tr["rtype"] == 1))))},
        }
    trial_summary = {}
    for tag, m in (("failed", failed), ("succeeded", ~failed)):
        trial_summary[tag] = {
            "n": int(m.sum()),
            **{f"{k}_median_of_trial_medians": _nanmedian(tr[k][m])
               for k in ("dec", "dec_ego", "follow", "align", "follow_mean", "align_mean",
                         "other_best", "foil_best", *controls,
                         *(f"follow_mean_{c}" for c in controls))}}
    summary = {
        "n_steps_kept": int(len(X)), "n_valid": int(lab["valid"].sum()),
        "n_revisit_steps": int(rv.sum()), "n_prefind_steps": int(pf.sum()),
        "n_trials": int(len(tt["row"])), "n_revisit_trials_scored": int(len(tr["tid"])),
        "n_fit": n_fit, "features": {"state": int(D), "input": int(Xi.shape[1]),
                                     "zero_state": None if zero is None
                                     else int(zero.shape[1])},
        "blocks": {k: list(v) for k, v in blocks.items()}, "top_block": top,
        "readouts": {name: {k: v for k, v in r.items() if k not in ("weight", "bias")}
                     for name, r in (readouts or {}).items()},
        "controls": list(controls),
        "behaviour": behaviour(tt), "decode": decode, "step_behaviour": step_beh,
        "movement": moves, "trial_medians": trial_summary, "classification": classes,
    }
    table = {k: v for k, v in tt.items() if k not in ("others", "base")}
    table.update({f"rev_{k}": v for k, v in tr.items()})
    return summary, table


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def _clean(o):
    """JSON-safe: numpy scalars to Python, NaN and inf to None."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        f = float(o)
        return f if math.isfinite(f) else None
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def _f(v, nd=2):
    return "n/a" if v is None or (isinstance(v, float) and not math.isfinite(v)) \
        else f"{v:.{nd}f}"


def markdown(s: dict) -> str:
    """A short table of the headline numbers."""
    c = s["config"]
    lines = [f"# Goal decode: {c['training']}@{c['label']} on {c['sets']} sets",
             "",
             f"Sets {c['protocol_seeds']} (folds {c['folds']}), {c['lifetimes_per_set']} "
             f"lifetimes per set, {c['n_arenas']} arenas, schedule {c['schedule']}, "
             f"stride {c['stride']}. Checkpoint {c['checkpoint']}.",
             ""]
    b = s["result"]["behaviour"]
    lines += ["Success in these lifetimes: first trial in a new arena "
              f"{_f(b['first_trial_in_arena']['success'])}, follow-ups "
              f"{_f(b['follow_ups']['success'])} (n {b['follow_ups']['n']}), returns "
              f"{_f(b['returns']['success'])} (n {b['returns']['n']}).", ""]
    r = s["result"]
    ro = list(r.get("readouts") or {})
    if ro:
        lines += ["Fixed readouts (applied as trained, no fit): "
                  + "; ".join(f"readout_{k}: {v.get('what')}" for k, v in r["readouts"].items())
                  + ".", ""]
    lines += ["## Decode on revisit steps (scored on the other fold's arenas)", "",
              "| decoder | n | R2 allo | angle allo (median) | R2 ego | angle ego (median) "
              "| R2 goal cell | R2 position |", "|---|---|---|---|---|---|---|---|"]
    d = r["decode"]
    rows = [(k, d["revisit"].get(k)) for k in d["revisit"] if k != "state_lambda_sensitivity"]
    rows += [(f"state, lambda {k}", v)
             for k, v in d["revisit"].get("state_lambda_sensitivity", {}).items()]
    rows.append(("prefind (fit and scored on pre-find steps)",
                 d["prefind"]["state_fit_on_prefind"]))
    rows.append(("position reference on pre-find steps",
                 d["prefind"]["position_reference"]))
    for name, m in rows:
        if not m or m.get("n", 0) < 2:
            continue
        lines.append(f"| {name} | {m['n']} | {_f(m.get('r2_allo'))} | "
                     f"{_f(m.get('ang_allo_median'), 1)} | {_f(m.get('r2_ego'))} | "
                     f"{_f(m.get('ang_ego_median'), 1)} | {_f(m.get('r2_goal'))} | "
                     f"{_f(m.get('r2_pos'))} |")
    lines += ["", "## Failed against succeeded revisit steps, and pre-find steps", "",
              "Median angle error of the allocentric vector, then R2 of the goal cell; and "
              "the median angle between the policy's mean direction and the decode.", "",
              "| decoder | failed: angle | failed: R2 goal | succeeded: angle | succeeded: R2 "
              "goal | mean dir vs decode: failed | succeeded | pre-find |",
              "|---|---|---|---|---|---|---|---|"]
    sb = r["step_behaviour"]
    for name in ("state", r["top_block"], "succfit", "succfit_top",
                 *(f"readout_{k}" for k in ro), "position_reference"):
        mf, ms = d["revisit_failed"].get(name), d["revisit_succeeded"].get(name)
        if not mf or not ms:
            continue
        key = "top" if name == r["top_block"] else name

        def mdv(tag, key=key):
            return (sb.get(tag, {}).get("mean_dir_vs_decode_median") or {}).get(key)
        lines.append(f"| {name} | {_f(mf.get('ang_allo_median'), 1)} | {_f(mf.get('r2_goal'))} "
                     f"| {_f(ms.get('ang_allo_median'), 1)} | {_f(ms.get('r2_goal'))} | "
                     f"{_f(mdv('revisit_failed'), 1)} | {_f(mdv('revisit_succeeded'), 1)} | "
                     f"{_f(mdv('prefind'), 1)} |")
    keys = ["position_reference", "state", "succfit_top", *(f"readout_{k}" for k in ro)]
    lines += ["", "## Median angle error by step within the revisit trial", "",
              "| steps | " + " | ".join(f"failed: {k}" for k in keys) + " | "
              + " | ".join(f"succeeded: {k}" for k in keys) + " |",
              "|---|" + "---|" * (2 * len(keys))]
    for b in d.get("revisit_by_step", []):
        cells = []
        for tag in ("failed", "succeeded"):
            for k in keys:
                m = (b.get(tag) or {}).get(k) or {}
                cells.append(f"{_f(m.get('ang_allo_median'), 1)} ({m.get('n', 0)})")
        lines.append(f"| {b['t'][0]} to {b['t'][1] - 1} | " + " | ".join(cells) + " |")
    lines += ["", "## Behaviour on revisit trials (median of trial medians, degrees)", "",
              "| trials | n | decode error | mean direction vs decoded | mean direction vs "
              "true | action vs decoded | action vs true |", "|---|---|---|---|---|---|---|"]
    tm = r["trial_medians"]
    for tag in ("failed", "succeeded"):
        m = tm[tag]
        lines.append(f"| {tag} | {m['n']} | "
                     f"{_f(m['dec_median_of_trial_medians'], 1)} | "
                     f"{_f(m['follow_mean_median_of_trial_medians'], 1)} | "
                     f"{_f(m['align_mean_median_of_trial_medians'], 1)} | "
                     f"{_f(m['follow_median_of_trial_medians'], 1)} | "
                     f"{_f(m['align_median_of_trial_medians'], 1)} |")
    mv = r.get("movement") or {}
    if mv:
        lines += ["", "Speed (cells per step, median; share of steps below "
                  f"{STUCK_SPEED:g}): " + "; ".join(
                      f"{k} {_f(v.get('speed_median'))} ({_f(v.get('stuck_share'))})"
                      for k, v in mv.items()) + "."]
    cl = r["classification"][f"{HEADLINE_DEG:g}"]
    lines += ["", f"## Failed revisit trials at {HEADLINE_DEG:g} degrees", "",
              "Decodes: the median decode error is at most the threshold. Follows: the "
              "median angle between the policy's mean direction and that decode is. Each "
              "control row puts its decode in place of the state's.", "",
              "| decode from | decodes, follows | decodes, not follows | not decodes, follows "
              "| not decodes, not follows | n |", "|---|---|---|---|---|---|"]
    for name, f in [("state", cl["failed"]), *cl.get("failed_controls", {}).items()]:
        lines.append(f"| {'position_reference' if name == 'ref' else name} | "
                     f"{f['decodes_follows']} | {f['decodes_not_follows']} | "
                     f"{f['not_decodes_follows']} | {f['not_decodes_not_follows']} | {f['n']} |")
    so = cl["swap_overlay"]
    lines += ["", f"Swap-consistent failed trials: {so['swap']} of {so['n']} "
              f"({so['n_with_other_found_goals']} with another found goal); foil goals reach "
              f"{so['swap_foil_chance']}. Among the {so['n_not_decodes']} that do not decode: "
              f"{so['swap_among_not_decodes']}, foil {so['foil_among_not_decodes']}."]
    pr = cl["decodes_pass_rate_failed"]
    lines += ["", "Share of failed revisit trials passing the 'decodes' rule: "
              + ", ".join(f"{k} {_f(v)}" for k, v in pr.items()) + ".", ""]
    return "\n".join(lines) + "\n"


def out_dir_for(training: str, label: str, sets: str) -> Path:
    return paths.diagnostics_dir() / OUT_SUBDIR / f"{training}@{label}" / sets


def check_out_dir(out: Path) -> Path:
    """Inside the store's root, only under diagnostics/goal_decode."""
    out = Path(out).resolve()
    root = paths.root().resolve()
    allowed = (paths.diagnostics_dir() / OUT_SUBDIR).resolve()
    if (out == root or root in out.parents) and not (out == allowed or allowed in out.parents):
        raise DecodeError(f"{out} is inside the store {root} but not under {allowed}; the "
                          "goal decoder writes nothing else in the store")
    return out


def _write_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(_clean(obj), indent=1, sort_keys=True) + "\n")
    os.replace(tmp, path)


def _write_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    tmp.write_text(text)
    os.replace(tmp, path)


def _write_npz(path: Path, arrays: dict) -> None:
    tmp = path.with_name(path.name + f".tmp{os.getpid()}.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# One checkpoint, end to end
# ---------------------------------------------------------------------------

def load_sets(stream: int, seeds, model) -> tuple[list, dict]:
    """Every arena of each set, built as the protocol builds them, with its
    xi tables for a xi model; and each set file's sha256."""
    from .incontext_adapter import reads_xi
    sets, shas = [], {}
    for p in seeds:
        kind = testsets.kind_of(p)
        specs = testsets.load(stream, p, kind)
        arenas = P.build_arenas(specs, model.cfg.env, model.cfg.agent.movement_mode,
                                P.GOAL_RADIUS)
        tables = None
        if reads_xi(model.cfg):
            tables = xi_tables.load(stream, kind, p)
            xi_tables.check_xi_scaffold(model.cfg, tables)
            for a in arenas:
                if tables.arenas[a.index] != a.spec:
                    raise DecodeError(f"set {p}, arena {a.index}: the xi table holds another "
                                      "arena")
        sets.append(DecodeSet(protocol_seed=int(p), arenas=arenas, xi=tables))
        shas[str(p)] = testsets.set_sha256(stream, p, kind)
    return sets, shas


def run(training: str, label: str, sets_kind: str, *, n_lifetimes: int = DEFAULT_LIFETIMES,
        n_arenas: int = DEFAULT_N_ARENAS, schedule=DEFAULT_SCHEDULE,
        stride: int = DEFAULT_STRIDE, device: str = "cuda", out: Path | None = None,
        overwrite: bool = False) -> dict:
    """Decode the goal vector on one in-context checkpoint's own lifetimes
    on its stream's tuning or test sets, and write ``summary.json``,
    ``summary.md`` and ``trials.npz``. Reads the store; writes only ``out``
    (default ``diagnostics/goal_decode/{training}@{label}/{sets}``)."""
    import torch

    from .incontext_adapter import InContextModel, check_arm

    if sets_kind not in FOLDS:
        raise DecodeError(f"sets {sets_kind!r}: one of {sorted(FOLDS)}")
    out = check_out_dir(out if out is not None else out_dir_for(training, label, sets_kind))
    if (out / SUMMARY).exists() and not overwrite:
        raise DecodeError(f"{out / SUMMARY} exists; pass --overwrite to replace it")
    t0 = time.time()
    numerics = P.set_numerics()
    rid = store.parse_run_id(training)
    if rid.shape != "training" or store.model_family(rid.model) != "ictx":
        raise DecodeError(f"{training} is not an in-context training id")
    if rid.arm == "grid":
        # B23: the decoder builds no grid-code input; refuse before loading.
        raise DecodeError(f"{training}: the goal decoder does not run the grid arm (it "
                          "feeds no grid code)")
    prefix =f"{rid.kind}--" if rid.kind in store.NONPAPER_KINDS else ""
    parent = P.resolve_parent(f"{prefix}{training}@{label}--1x1--p0")
    model = InContextModel.load(parent.path, device=device)
    if model.checkpoint_sha256 != parent.sha256:
        raise DecodeError(f"{parent.path} has sha256 {model.checkpoint_sha256}, the "
                          f"training recorded {parent.sha256}")
    check_arm(model.cfg, rid.arm)
    stream = int(rid.seed)
    folds = FOLDS[sets_kind]
    seeds = tuple(p for f in folds for p in f)
    sets, shas = load_sets(stream, seeds, model)
    plans = plan_lifetimes(sets, stream=stream, n_lifetimes=n_lifetimes, n_arenas=n_arenas,
                           schedule=schedule)
    adapter = InContextDecodeAdapter(model)
    model.check_weights("the decoder's start")
    t1 = time.time()
    results, steps = collect(adapter, plans, stride=stride)
    play_s = time.time() - t1
    model.check_weights("the decoder's end of play")
    zero = adapter.zero_state(steps["obs"])
    t2 = time.time()
    summary, table = analyse(plans, results, steps, folds=folds,
                             blocks=adapter.state_blocks(), zero=zero,
                             readouts=adapter.readouts(), device=device)
    analyse_s = time.time() - t2
    gpu = None
    if model.device.type == "cuda":
        gpu = {"name": torch.cuda.get_device_name(model.device),
               "max_allocated_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 3)}
    cfg = {"version": VERSION, "training": training, "label": label,
           "stream": stream, "sets": sets_kind, "protocol_seeds": list(seeds),
           "folds": [list(f) for f in folds], "testset_sha256": shas,
           "lifetimes_per_set": int(n_lifetimes), "n_arenas": int(n_arenas),
           "schedule": schedule, "stride": int(stride), "store_cap": P.STORE_CAP,
           "goal_radius": P.GOAL_RADIUS, "order_tag": ORDER_TAG, "foil_tag": FOIL_TAG,
           "episode_base": EPISODE_BASE, "lambda_per_feature": LAMBDA_PER_FEATURE,
           "lambda_sensitivity": list(LAMBDA_SENSITIVITY),
           "thresholds_deg": list(THRESHOLDS_DEG), "headline_deg": HEADLINE_DEG,
           "checkpoint": parent.path, "checkpoint_sha256": parent.sha256,
           "checkpoint_meta": model.meta, "training_status": parent.manifest.get("status"),
           "adapter": adapter.describe(), "fold_overlap": fold_overlap(sets, folds),
           "code": P.git_code(), **numerics}
    s = {"config": cfg, "result": summary,
         "counts": {**getattr(adapter, "counts", {}), "play_s": round(play_s, 1),
                    "analyse_s": round(analyse_s, 1), "wall_s": round(time.time() - t0, 1)},
         "host": socket.gethostname(), "job": os.environ.get("SLURM_JOB_ID"), "gpu": gpu}
    out.mkdir(parents=True, exist_ok=True)
    _write_npz(out / TRIALS, {k: np.asarray(v) for k, v in table.items()})
    _write_json(out / SUMMARY, s)
    _write_text(out / TABLE_MD, markdown(_clean(s)))
    return s


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m analysis.paper_memory.goal_decode",
        description="Decode the vector to a found goal from an in-context agent's state "
                    "on revisits, arena-disjoint, with controls; classify failed "
                    "revisits. Reads the store (PM_ROOT overrides its root) and writes "
                    "only under diagnostics/goal_decode.")
    p.add_argument("--training", required=True, help="the training id, e.g. "
                   "T4-ictx-gru512-noxi-s42")
    p.add_argument("--label", required=True, help="final or a step target such as 128M")
    p.add_argument("--sets", choices=sorted(FOLDS), required=True)
    p.add_argument("--lifetimes", type=int, default=DEFAULT_LIFETIMES,
                   help="lifetimes per set")
    p.add_argument("--n-arenas", type=int, default=DEFAULT_N_ARENAS)
    p.add_argument("--schedule", default=str(DEFAULT_SCHEDULE),
                   help="trials per arena, or k10pass")
    p.add_argument("--stride", type=int, default=DEFAULT_STRIDE)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=None, help="output directory (default under "
                   "diagnostics/goal_decode in the store)")
    p.add_argument("--overwrite", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    sch = args.schedule if args.schedule == P.K10PASS else int(args.schedule)
    s = run(args.training, args.label, args.sets, n_lifetimes=args.lifetimes,
            n_arenas=args.n_arenas, schedule=sch, stride=args.stride, device=args.device,
            out=None if args.out is None else Path(args.out), overwrite=args.overwrite)
    print(markdown(_clean(s)))
    print(f"[goal_decode] counts={s['counts']} gpu={s['gpu']}", flush=True)
    return 0


__all__ = ["DecodeAdapter", "InContextDecodeAdapter", "StepBatch", "TrialPlan",
           "LifetimePlan", "DecodeSet", "plan_lifetimes", "collect", "analyse", "run",
           "main"]

if __name__ == "__main__":
    sys.exit(main())
