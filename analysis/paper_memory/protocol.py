"""The protocol driver and the adapter interface (B6; runbook §3.3, plan §2.6).

One implementation of the continual protocol, shared by every model. The
driver owns the arena order, the start cells, the step caps, the action noise,
the scoring inputs and the records. An adapter only acts: it turns what the
driver shows it into an action, and in store-allowed episodes it may store or
learn when the episode ends.

The schedule, for K arenas and E store-allowed episodes per arena (the
schedule). Updates are counted t = 1 .. K * E; block k (0-based) holds updates
k * E + 1 .. (k + 1) * E and brings in arena k.

- Each update: one store-allowed episode in arena k (cap ``STORE_CAP``, 200
  steps), then one evaluation episode in every arena j <= k (cap
  ``EVAL_CAP``, 100 steps), run as one batch with one forward pass per step.
- After block k: ``adapter.block_boundary(k)``, then 20 evaluation episodes in
  every arena j <= k, also one batch.
- Around every evaluation batch the driver reads ``adapter.fingerprint()``
  before and after. A difference means the adapter stored or learned while it
  was being evaluated, and the run fails (``FingerprintChanged``).

Keys. Every episode has the key (stream, protocol seed, phase, update, arena,
episode). ``phase`` is ``store``, ``update_eval`` or ``blockend``
(``testsets.PHASES``); ``arena`` is the arena's index in its test-set file,
which is also its arrival order; ``episode`` counts episodes within one
(phase, update, arena) from 0. Store-allowed and per-update evaluation
episodes have update t and episode 0. Block-end episodes after block k have
update (k + 1) * E, the block's last update, and episodes 0 to 19. The key
gives the start cell (``testsets.start_cell``) and the episode's own random
stream for action noise (``episode_rng``), so an episode's actions do not
depend on which other episodes share its batch, and two models see the same
start in every episode.

Episodes. An episode starts with the agent on its start cell facing north.
The driver zeroes, for every adapter, the inputs a step reads from the step
before: the heading (0 rad, north), the previous displacement (0, 0), the
previous action (0, 0) and the previous reward (0). The old protocol carried
the env's last move over from its previous episode. Anything else a model
carries between episodes (a recurrent state, a memory) is the adapter's. At
step t the driver checks whether the agent is within the goal radius, builds
the observation (``Obs``: the view, this step's reward and the previous
step's action, reward and displacement), and asks the adapter for an action.
The view after a move is the one the env's ``step`` returned, so the driver
casts the rays once per move. If the agent is at the goal
the episode ends there, reached at step t, and the action is not taken; the
adapter still sees that last observation, so a model whose state carries
across episodes sees the goal reward. Otherwise the env takes the action. An
episode that never arrives ends after ``cap`` actions. This is the old
protocol's ENDS_ON_ARRIVAL contract (``world/episode.py``,
``evaluation/protocols.run_mini_episode``).

The k10pass schedule (B14; plan §2.6, one-variable test 2). The in-context
agent's training lifetime structure run out to K arenas: block i is 10
store-allowed trials in the new arena i, then one in each earlier arena in
arrival order, with no per-update evaluation, then the block-end evaluation
as above (``run_k10pass``, ``K10PASS_TRIAL_RULE``). Only an adapter that sets
``supports_k10pass`` runs it.

Numerics. Before it builds a config or plays an episode, the driver turns
TF32 off in cuDNN and in CUDA matmuls and keeps cuDNN's autotuner off
(``set_numerics``; runbook 0.4), and the config records those flags and the
torch and cuDNN versions. With cuDNN's TF32 on (torch's default), Agent-HaSH's
first-step action for the same episode differed by up to 1.1e-3 between a
batch of 3 and a batch of 1 on an A100, 132 of 210 evaluation episodes then
had an action off by more than 1e-3, and block-end success differed per
episode; with it off the first-step difference was 1e-6, 5 episodes differed
by more than 1e-3 and success matched per episode (job 31391811,
``smoke/pm_build/B6/diag_a4_a100/diag_a4.json``).

Records (``store.py``'s schemas). ``steps`` is the number of moves made: the
arrival step for a reached episode, the cap otherwise. ``path_len`` is the
summed length of the moves made (``evaluation.protocols.env_xy_float``), in
cells. ``optimal_len`` is the shortest path from the start cell's centre to
the edge of the goal disc: max(|start - goal| - goal radius, 0), in cells
(``evaluation.rnn.optimal_path_to_goal``). The arena is an open
size x size box whose four walls are its boundary (``GridEnv``: walls are
segments on the boundary and carry the bar code, positions are clipped to
[0, size - 1]); the box is convex, so the straight segment is attainable and
the length is exact. Start cells lie outside the goal radius, so it is
positive.

Checkpoints. A run reads only a checkpoint its parent training recorded
(``resolve_parent``): the parent is the training ``--pretraining`` names
(``{training id}@{label}``) or else the run id's own, it is in the store, and
the file is the one it recorded for the run id's label, still with the
recorded sha256. Agent-HaSH's trainings finished before the store and are
registered after the fact (``scripts/pm register-finished <dir>``).
``plan_fields`` builds the manifest fields from the store and the files alone,
so the launcher plans a run with the config the driver plans again.

    python -m analysis.paper_memory.protocol --run-id T1-agenthash-noxi-s42@final--10x10--p0 \\
        --pretraining T1-agenthash-noxi-s42@final --stream 42 --protocol-seed 0 \\
        --n-arenas 10 --episodes 10

writes ``paths.run_dir(run_id)``: the manifest (through ``store``), a
heartbeat, ``arenas.json`` (each arena's spec and the digest of its built walls
and panorama), ``blockend.npz`` and ``per_update.npz``. ``--regression fig3``
runs Cosyne Fig 3's arenas and settings instead, as a run outside the contract
under a ``regression--`` id; test runs use ``smoke--`` ids.
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import hashlib
import json
import os
import signal
import socket
import sys
import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

from . import contract, paths, store, testsets

PROTOCOL_VERSION = 1
STORE = "store"                 # store-allowed episode: the adapter may store or learn at its end
EVAL = "eval"                   # evaluation episode: nothing stores, nothing learns
MODES = (STORE, EVAL)
PHASE_STORE, PHASE_UPDATE_EVAL, PHASE_BLOCKEND = testsets.PHASES
ACTION_RNG_TAG = "pm.action_rng.v1"

# The contract's evaluation settings (contract_v1.json, "evaluation").
STORE_CAP = 200
EVAL_CAP = 100
BLOCKEND_EPISODES = 20
GOAL_RADIUS = 1.0

# Cosyne Fig 3 (cosyne2027/run_agenthash_heldout.sh, job 31281724): 5 arenas
# built from --env_seed, 200 store-allowed episodes per arena, goal radius 0.5,
# the same caps. Its start cells came from RandomState(3000 + seed), so a
# regression run agrees with it in distribution, not episode by episode.
FIG3 = {"n_arenas": 5, "schedule": 200, "goal_radius": 0.5,
        "store_cap": 200, "eval_cap": 100}

FIG3_ARENA_RULE = ("analysis/continual/agenthash.py --env_seed s: make_env(cfg.env, seed="
                   "RandomState(s).randint(0, 10_000_000)) per arena in order, goal the "
                   "env's own draw; place_envs(n, size, Npos, RandomState(s), 'spread')")
BLOCKEND_UPDATE_RULE = ("block-end episodes after block k take update (k + 1) * schedule, "
                        "the block's last update, and episodes 0 to blockend_episodes - 1")
OPTIMAL_LEN_RULE = ("max(L2(start cell centre, goal cell centre) - goal_radius, 0) in cells "
                    "(evaluation.rnn.optimal_path_to_goal): the arena is a convex open box "
                    "whose walls are its boundary, so the straight segment is attainable")
STEPS_RULE = ("moves made: the arrival step if reached (the action at the arrival step "
              "is not taken), else the cap")
EPISODE_START_RULE = ("start cell from testsets.start_cell; the driver zeroes, for every "
                      "adapter, the heading (0 rad, north), the previous displacement (0, 0), "
                      "the previous action (0, 0) and the previous reward (0), and the first "
                      "view is from the start cell facing north; a recurrent state or memory "
                      "carried between episodes is the adapter's")

# The in-context agent's training structure run out to many arenas (B14; plan
# §2.6, one-variable test 2; contract evaluation.k10pass). A named schedule,
# run by ``run_k10pass`` instead of ``run_protocol``.
K10PASS = "k10pass"
SCHEDULE_NAMES = (K10PASS,)
K10PASS_TRIALS_PER_NEW_ARENA = 10
K10PASS_TRIAL_RULE = (
    "block i: trials_per_new_arena trials in the new arena i, then one trial in each "
    "earlier arena 0 .. i-1 in arrival order (hopfield_nav.rollout.lifetime.block_order); "
    "every trial is a store-allowed episode capped at store_cap; trial t (1-based, counted "
    "over the run) has the key (store, t, arena, 0); no per-update evaluation, so "
    "per_update.npz holds one row per trial with its eval arrays at their fill values")
K10PASS_BLOCKEND_RULE = ("block-end episodes after block i take update = the 1-based index "
                         "of block i's last trial, and episodes 0 to blockend_episodes - 1")


class ProtocolError(RuntimeError):
    """The protocol cannot run as asked, or an adapter broke a rule."""


class FingerprintChanged(ProtocolError):
    """An adapter's fingerprint changed across an evaluation batch."""


class ParentChanged(ProtocolError):
    """The parent file was written again between the model's load and the
    move to running (round 12 item 4b): a parent-side race, so the run ends
    failed with cause ``parent_changed``, as a ParentRetired end is
    ``parent_retired``. The store raises store.ParentChanged for the file
    written again before the move, with the same cause (round 14 item 10)."""


NUMERICS_KEYS = ("cudnn_allow_tf32", "cuda_matmul_allow_tf32", "cudnn_benchmark",
                 "torch_version", "cudnn_version")


def set_numerics() -> dict:
    """Turn TF32 off in cuDNN and CUDA matmuls and cuDNN's autotuner off, for
    every model in this process, and return the flags as read back and the
    torch and cuDNN versions (the config's ``NUMERICS_KEYS``). See the module
    docstring."""
    import torch

    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    v = torch.backends.cudnn.version()
    return {"cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
            "cuda_matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
            "torch_version": str(torch.__version__),
            "cudnn_version": None if v is None else int(v)}


# ---------------------------------------------------------------------------
# Arenas, observations, results
# ---------------------------------------------------------------------------

@dataclass
class Arena:
    """One arena of a run, built once from its spec.

    ``index`` is the arena's index in its test-set file and its arrival order.
    ``env`` is a template, never stepped: each episode plays on
    ``new_env()``, a shallow copy whose position, heading and last move are
    its own while the wall code, panorama and goal are shared.
    """
    index: int
    spec: Any                      # ArenaSpec
    env: Any                       # GridEnv / ContinuousGridEnv
    movement_mode: str

    @property
    def offset(self) -> tuple[int, int]:
        return (int(self.spec.offset[0]), int(self.spec.offset[1]))

    @property
    def goal(self) -> tuple[int, int]:
        g = self.env.goal_location
        return (int(g[0]), int(g[1]))

    @property
    def goal_radius(self) -> float:
        return float(self.env.goal_radius)

    def new_env(self):
        return copy.copy(self.env)

    def record(self) -> dict:
        from hopfield_nav.world.arena_stream import content_digest
        return {"index": self.index, "spec": self.spec.to_json(),
                "goal_radius": self.goal_radius,
                "content_digest": content_digest([self.env])}


def build_arenas(specs: Sequence, env_cfg, movement_mode: str, goal_radius: float,
                 indices: Sequence[int] | None = None) -> list[Arena]:
    """Build each ``ArenaSpec`` the way every model builds it.

    ``spec.env_config(env_cfg)`` refuses a config with another wall
    resolution or panorama; the goal radius is the protocol's.
    """
    from hopfield_nav.world.generate import build_envs

    out = []
    for n, spec in enumerate(specs):
        cfg = dataclasses.replace(spec.env_config(env_cfg), goal_radius=float(goal_radius))
        env = build_envs([spec.to_env_spec()], cfg, movement_mode)[0]
        if tuple(env.goal_location) != tuple(spec.goal):
            raise ProtocolError(f"arena {n}: built goal {env.goal_location} != spec {spec.goal}")
        out.append(Arena(index=int(indices[n]) if indices is not None else n,
                         spec=spec, env=env, movement_mode=movement_mode))
    return out


def fig3_arena_specs(cfg, env_seed: int, n: int = FIG3["n_arenas"]) -> list:
    """Cosyne Fig 3's arenas for one seed, as specs.

    ``analysis/continual/agenthash.py`` with ``--env_seed s`` builds
    ``make_env(cfg.env, ..., seed=RandomState(s).randint(0, 10_000_000))``
    for each arena, in order, and places them with
    ``place_envs(n, size, Npos, np.random, placement="spread")`` after
    ``np.random.seed(s)``. The goal is the env's own draw. A spec built from
    those envs rebuilds them exactly (``build_envs`` sets the same goal and
    draws nothing else).
    """
    from hopfield_nav.world.arena_stream import ArenaSpec
    from hopfield_nav.world.env import make_env
    from hopfield_nav.world.scaffold import VectorHash, place_envs

    env_rng = np.random.RandomState(int(env_seed))
    envs = [make_env(cfg.env, cfg.agent.movement_mode,
                     seed=int(env_rng.randint(0, 10_000_000))) for _ in range(n)]
    npos = VectorHash(cfg.vectorhash).Npos
    offsets = place_envs(n, cfg.env.size, npos, np.random.RandomState(int(env_seed)),
                         placement="spread")
    return [ArenaSpec.from_env(e, off) for e, off in zip(envs, offsets)]


@dataclass
class Obs:
    """What an adapter sees at one step of one episode.

    The policy inputs: ``view`` is the env's observation from where the agent
    stands, facing ``heading`` (radians clockwise from north). ``reward`` is
    the env's reward for this step, goal reward at the goal and minus the time
    penalty elsewhere, the current-reward input. ``prev_action`` (float32,
    shape (2,), the action as the adapter returned it), ``prev_reward`` and
    ``prev_displacement`` (the move the env made, shape (2,)) are the previous
    step's, and all zero at t = 0 (``EPISODE_START_RULE``). An adapter reads
    them here rather than keeping them itself. ``env`` is the episode's own
    env, for its snapped cell (``env.current_location``) and geometry; an
    adapter never steps it.

    ``at_goal`` is the oracle store's trigger and ``arena.goal`` the teacher's
    and the oracle store's target; neither is a policy input. ``rng`` is the
    episode's action-noise stream (``episode_rng``): an adapter draws every
    random number of its action from it and from nothing else.
    """
    env: Any
    arena: Arena
    t: int
    at_goal: bool
    reward: float
    view: np.ndarray
    heading: float
    prev_action: np.ndarray
    prev_reward: float
    prev_displacement: np.ndarray
    rng: np.random.Generator
    mode: str
    key: tuple


@dataclass
class EpisodeResult:
    arena: int
    phase: str
    update: int
    episode: int
    mode: str
    start: tuple[int, int]
    reached: bool
    steps: int
    path_len: float
    optimal_len: float
    final_cell: tuple[int, int]
    stored: bool = False


@dataclass
class Row:
    """One episode to play: its arena and key."""
    arena: Arena
    phase: str
    update: int
    episode: int
    start: tuple[int, int]
    key: tuple


def episode_rng(stream: int, protocol_seed: int, phase: str, update: int,
                arena: int, episode: int) -> np.random.Generator:
    """The episode's action-noise stream, keyed like ``testsets.start_cell``.

    A 128-bit blake2b hash of ``ACTION_RNG_TAG`` and the key seeds a PCG64
    generator. Each episode has its own, so batched and one-at-a-time
    evaluation draw the same numbers for the same episode.
    """
    if phase not in testsets.PHASES:
        raise ValueError(f"phase is one of {testsets.PHASES}, got {phase!r}")
    parts = [ACTION_RNG_TAG, int(stream), int(protocol_seed), phase, int(update),
             int(arena), int(episode)]
    payload = "\x1f".join(str(p) for p in parts).encode("utf-8")
    seed = int.from_bytes(hashlib.blake2b(payload, digest_size=16).digest(), "big")
    return np.random.Generator(np.random.PCG64(seed))


def optimal_len(start, goal, goal_radius: float, movement_mode: str) -> float:
    """See the module docstring and ``OPTIMAL_LEN_RULE``."""
    from hopfield_nav.evaluation.rnn import optimal_path_to_goal
    return float(optimal_path_to_goal(np.asarray([start], dtype=np.float64), goal,
                                      float(goal_radius), movement_mode)[0])


# ---------------------------------------------------------------------------
# The adapter interface
# ---------------------------------------------------------------------------

class Adapter:
    """What every model implements to run the protocol (runbook §3.3).

    Episodes run one at a time through ``begin_episode`` / ``act`` /
    ``end_episode``: every store-allowed episode, and evaluation episodes when
    the driver runs unbatched. Evaluation episodes run batched through
    ``begin_eval_batch`` / ``act_batch`` / ``end_eval_batch``: one row per
    episode, rows in different arenas, one forward pass per step for every
    row still going. Rows are numbered in the order ``begin_eval_batch`` got
    them; ``act_batch`` gets the observations of the rows still going and
    their numbers. Batched and one-at-a-time evaluation must give the same
    actions for the same episode up to float rounding: each row keeps its own
    state, and every random draw comes from ``obs.rng``. On a GPU a row's
    forward pass rounds differently in a batch than alone, so an episode can
    still take a different path when a rounding difference tips a draw or a
    cell boundary (Agent-HaSH: 5 of 210 episodes, see its adapter).

    In ``EVAL`` mode nothing may store or learn. The driver checks this by
    comparing ``fingerprint()`` before and after every evaluation batch. The
    fingerprint must hash everything that could carry learning across an
    evaluation batch: the weights and their ``.grad``, optimizer state, replay
    buffers, running normalisers, EWC or SI statistics, memories, and any
    state carried between episodes, with the scalars and config that set how
    they are used. Anything left out is a channel the check cannot see.
    Hashing a frozen part only when it changed is allowed if the result is
    exactly the full hash (see ``agenthash_adapter.TensorDigest``).

    Per-step inputs the driver owns (``Obs``): an adapter reads the view, the
    reward and the previous step's action, reward and displacement there and
    keeps none of them itself, so every model starts every episode from the
    same zeroed inputs.
    """

    name = "adapter"
    supports_batch = True
    #: Optional per_update arrays (``store.PER_UPDATE_FIELDS`` marked
    #: optional) this adapter fills, one value per store-allowed episode,
    #: from ``store_values()``. None by default, so a record holds the
    #: required arrays only. B25's in-weights cloning learner under a label
    #: mode other than oracle names ``store_labelled``.
    per_update_fields: tuple[str, ...] = ()

    def describe(self) -> dict:
        """Settings the run's config records (name, version, store rules)."""
        return {"name": self.name}

    def run_record(self) -> dict:
        """What the run directory's ``adapter.json`` keeps beside the config:
        what this process loaded that the config cannot name in advance
        (Agent-HaSH: the scaffold cache and its meta). JSON-serialisable."""
        return {}

    def begin_block(self, k: int, arena: Arena) -> None:
        """Block k, which brings in ``arena``, is about to start."""

    def begin_episode(self, arena: Arena, start: tuple[int, int], mode: str) -> None:
        raise NotImplementedError

    def act(self, obs: Obs) -> np.ndarray:
        """The action, a float array of shape (2,), for one step."""
        raise NotImplementedError

    def end_episode(self, mode: str, result: EpisodeResult) -> bool:
        """The episode ended. Returns whether the adapter stored a goal in it."""
        raise NotImplementedError

    def store_values(self) -> dict:
        """The values of ``per_update_fields`` for the store-allowed episode
        that just ended, by name. {} by default."""
        return {}

    def block_boundary(self, k: int) -> None:
        """Block k's last update is done; its block-end evaluation comes next."""

    def finish(self) -> None:
        """The last block-end evaluation is done and the records come next.
        An adapter may check here that nothing it holds changed during the
        run (B14's in-context adapter: its weights against their digest at
        the load). Nothing by default."""

    def fingerprint(self) -> str:
        raise NotImplementedError

    def begin_eval_batch(self, arenas: list[Arena], starts: list[tuple[int, int]]) -> None:
        raise NotImplementedError

    def act_batch(self, obs: list[Obs], rows: np.ndarray) -> np.ndarray:
        """Actions, shape (len(rows), 2), for the rows still going."""
        raise NotImplementedError

    def end_eval_batch(self, results: list[EpisodeResult]) -> None:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Playing episodes
# ---------------------------------------------------------------------------

@dataclass
class Keys:
    """What every episode key holds besides its phase, update, arena, episode."""
    stream: int
    protocol_seed: int

    def row(self, arena: Arena, phase: str, update: int, episode: int) -> Row:
        start = testsets.start_cell(self.stream, self.protocol_seed, phase, update,
                                    arena.index, episode, where=arena.env)
        return Row(arena=arena, phase=phase, update=update, episode=episode,
                   start=(int(start[0]), int(start[1])),
                   key=(self.stream, self.protocol_seed, phase, update, arena.index, episode))


class ActionLog:
    """Every action asked for, in order, for tests of the driver.

    One entry per (row, step): the key, the step, the action, and whether the
    env took it (the arrival step's action is not taken).
    """

    def __init__(self):
        self.entries: list[tuple] = []

    def add(self, key, t, action, taken) -> None:
        self.entries.append((tuple(key), int(t), np.asarray(action, dtype=np.float32).copy(),
                             bool(taken)))

    def by_key(self) -> dict:
        out: dict = {}
        for key, t, a, taken in self.entries:
            out.setdefault(key, []).append((t, a, taken))
        return out


def _play(adapter: Adapter, rows: list[Row], cap: int, mode: str, *, batch: bool,
          action_log: ActionLog | None = None) -> list[EpisodeResult]:
    """Play ``rows`` to arrival or ``cap`` moves; see the module docstring."""
    from hopfield_nav.evaluation.protocols import env_xy_float
    from hopfield_nav.world import episode as episode_contracts
    from hopfield_nav.world.env import at_goal

    episode_contracts.require_single_env_support(episode_contracts.ENDS_ON_ARRIVAL,
                                                 "paper_memory.protocol")
    if mode not in MODES:
        raise ValueError(f"mode is one of {MODES}, got {mode!r}")
    if not batch and len(rows) != 1:
        raise ValueError("one-at-a-time play takes one row")
    if batch and mode != EVAL:
        raise ValueError("only evaluation episodes run batched")
    B = len(rows)
    envs = [r.arena.new_env() for r in rows]
    for env, r in zip(envs, rows):
        env.set_position(r.start)
        env._heading_rad = 0.0                       # EPISODE_START_RULE
        if hasattr(env, "_last_displacement"):
            env._last_displacement = np.zeros(2, dtype=np.float64)
    rngs = [episode_rng(*r.key) for r in rows]
    views = [env.obs() for env in envs]
    rewards = [float(env.reward()) for env in envs]
    prev_action = [np.zeros(2, dtype=np.float32) for _ in rows]
    prev_reward = [0.0] * B
    prev_disp = [np.zeros(2, dtype=np.float64) for _ in rows]
    if batch:
        adapter.begin_eval_batch([r.arena for r in rows], [r.start for r in rows])
    else:
        adapter.begin_episode(rows[0].arena, rows[0].start, mode)

    reached = np.zeros(B, dtype=bool)
    steps = np.full(B, int(cap), dtype=np.int64)
    path = np.zeros(B, dtype=np.float64)
    prev_xy = [env_xy_float(e) for e in envs]
    final = [None] * B
    active = list(range(B))
    for t in range(int(cap)):
        if not active:
            break
        obs = []
        for i in active:
            env = envs[i]
            obs.append(Obs(env=env, arena=rows[i].arena, t=t, at_goal=bool(at_goal(env)),
                           reward=rewards[i], view=views[i], heading=float(env.heading),
                           prev_action=prev_action[i].copy(), prev_reward=prev_reward[i],
                           prev_displacement=prev_disp[i].copy(), rng=rngs[i], mode=mode,
                           key=rows[i].key))
        if batch:
            acts = np.asarray(adapter.act_batch(obs, np.asarray(active, dtype=np.int64)))
        else:
            acts = np.asarray(adapter.act(obs[0]))[None]
        if acts.shape != (len(active), 2):
            raise ProtocolError(f"{adapter.name}: actions have shape {acts.shape}, "
                                f"expected {(len(active), 2)}")
        still = []
        for n, i in enumerate(active):
            if action_log is not None:
                action_log.add(rows[i].key, t, acts[n], not obs[n].at_goal)
            if obs[n].at_goal:
                reached[i] = True
                steps[i] = t
                final[i] = tuple(int(v) for v in envs[i].current_location)
                continue
            state = envs[i].step(acts[n])
            xy = env_xy_float(envs[i])
            path[i] += float(np.linalg.norm(xy - prev_xy[i]))
            prev_disp[i] = (np.array(envs[i]._last_displacement, dtype=np.float64)
                            if hasattr(envs[i], "_last_displacement")
                            else np.asarray(xy - prev_xy[i], dtype=np.float64))
            prev_xy[i] = xy
            prev_action[i] = np.array(acts[n], dtype=np.float32)
            prev_reward[i] = rewards[i]
            views[i] = state.obs
            rewards[i] = float(state.reward)
            still.append(i)
        active = still
    for i in active:
        final[i] = tuple(int(v) for v in envs[i].current_location)

    results = []
    for i, r in enumerate(rows):
        a = r.arena
        results.append(EpisodeResult(
            arena=a.index, phase=r.phase, update=r.update, episode=r.episode, mode=mode,
            start=r.start, reached=bool(reached[i]), steps=int(steps[i]),
            path_len=float(path[i]),
            optimal_len=optimal_len(r.start, a.goal, a.goal_radius, a.movement_mode),
            final_cell=final[i]))
    if batch:
        adapter.end_eval_batch(results)
    else:
        results[0].stored = bool(adapter.end_episode(mode, results[0]))
    return results


def evaluate(adapter: Adapter, rows: list[Row], cap: int, *, batched: bool,
             action_log: ActionLog | None = None) -> list[EpisodeResult]:
    """Evaluation episodes, checked: the fingerprint must not change."""
    before = adapter.fingerprint()
    if batched:
        if not adapter.supports_batch:
            raise ProtocolError(f"{adapter.name} does not support batched evaluation")
        results = _play(adapter, rows, cap, EVAL, batch=True, action_log=action_log)
    else:
        results = []
        for r in rows:
            results += _play(adapter, [r], cap, EVAL, batch=False, action_log=action_log)
    after = adapter.fingerprint()
    if after != before:
        r0 = rows[0]
        raise FingerprintChanged(
            f"{adapter.name}'s fingerprint changed across an evaluation batch "
            f"({r0.phase}, update {r0.update}, {len(rows)} episodes): "
            f"{before[:16]} -> {after[:16]}. Evaluation must not store or learn.")
    if any(r.stored for r in results):
        raise ProtocolError(f"{adapter.name} reported a store in an evaluation episode")
    return results


# ---------------------------------------------------------------------------
# The protocol
# ---------------------------------------------------------------------------

def _store_values(adapter: Adapter, extra: tuple[str, ...], pu: dict, row: int) -> None:
    """Write the adapter's ``store_values()`` for the store-allowed episode
    of ``row`` into the optional per_update arrays ``extra`` names; each
    must be an integer, and the adapter must give exactly those names."""
    vals = adapter.store_values()
    if set(vals) != set(extra):
        raise ProtocolError(f"{adapter.name} gave per_update values {sorted(vals)}, but "
                            f"fills {sorted(extra)}")
    for name, v in vals.items():
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
            raise ProtocolError(f"{adapter.name}: per_update {name} {v!r} at update "
                                f"{row + 1} is not an integer")
        pu[name][row] = int(v)


def run_protocol(adapter: Adapter, arenas: list[Arena], *, schedule: int, keys: Keys,
                 store_cap: int = STORE_CAP, eval_cap: int = EVAL_CAP,
                 blockend_episodes: int = BLOCKEND_EPISODES, batched: bool = True,
                 on_update: Callable[[dict], None] | None = None,
                 action_log: ActionLog | None = None) -> dict:
    """Run the whole protocol and return its records.

    Returns ``{"blockend": arrays, "per_update": arrays, "env_steps": int,
    "n_stored": int}``, the arrays in ``store.py``'s schemas with K =
    len(arenas), T = K * schedule and E = blockend_episodes.
    """
    set_numerics()
    K, E, S = len(arenas), int(blockend_episodes), int(schedule)
    if K < 1 or S < 1 or E < 1:
        raise ValueError("need at least one arena, one update per block and one "
                         "block-end episode")
    if [a.index for a in arenas] != sorted({a.index for a in arenas}):
        raise ProtocolError("arenas must come in file order with distinct indices")
    T = K * S
    extra = tuple(getattr(adapter, "per_update_fields", ()) or ())
    pu = store.empty_record(store.PER_UPDATE, K, T=T, optional=extra)
    missing = sorted(set(extra) - set(pu))
    if missing:
        raise ProtocolError(f"{adapter.name} fills per_update arrays {missing}, which the "
                            "schema has no optional field for")
    be = store.empty_record(store.BLOCKEND, K, E=E)
    be["arena_ids"][:] = [a.index for a in arenas]
    env_steps = 0
    n_stored = 0
    t = 0
    for k in range(K):
        adapter.begin_block(k, arenas[k])
        for _ in range(S):
            t += 1
            row = t - 1
            pu["block"][row] = k
            res = _play(adapter, [keys.row(arenas[k], PHASE_STORE, t, 0)], store_cap,
                        STORE, batch=False, action_log=action_log)[0]
            pu["store_reached"][row] = res.reached
            pu["store_steps"][row] = res.steps
            pu["store_stored"][row] = res.stored
            pu["store_start_cell"][row] = res.start
            if extra:
                _store_values(adapter, extra, pu, row)
            env_steps += res.steps
            n_stored += int(res.stored)
            rows = [keys.row(arenas[j], PHASE_UPDATE_EVAL, t, 0) for j in range(k + 1)]
            for j, r in enumerate(evaluate(adapter, rows, eval_cap, batched=batched,
                                           action_log=action_log)):
                pu["eval_reached"][row, j] = r.reached
                pu["eval_steps"][row, j] = r.steps
                pu["eval_path_len"][row, j] = r.path_len
                pu["eval_optimal_len"][row, j] = r.optimal_len
                pu["eval_start_cell"][row, j] = r.start
                env_steps += r.steps
            if on_update is not None:
                on_update({"update": t, "block": k, "env_steps": env_steps,
                           "n_stored": n_stored})
        adapter.block_boundary(k)
        cells = [(j, e) for j in range(k + 1) for e in range(E)]
        rows = [keys.row(arenas[j], PHASE_BLOCKEND, t, e) for j, e in cells]
        for (j, e), res in zip(cells, evaluate(adapter, rows, eval_cap, batched=batched,
                                               action_log=action_log)):
            be["reached"][k, j, e] = res.reached
            be["steps"][k, j, e] = res.steps
            be["path_len"][k, j, e] = res.path_len
            be["optimal_len"][k, j, e] = res.optimal_len
            be["start_cell"][k, j, e] = res.start
            env_steps += res.steps
    adapter.finish()
    return {"blockend": be, "per_update": pu, "env_steps": int(env_steps),
            "n_stored": int(n_stored)}


def k10pass_trials(n_arenas: int, k: int = K10PASS_TRIALS_PER_NEW_ARENA
                   ) -> list[tuple[int, int]]:
    """``(block, arena)`` of every trial of a k10pass run, in order: block i
    is ``k`` trials in arena i, then one in each of 0 .. i-1
    (``lifetime.block_order``, whose arena sequence this is)."""
    out: list[tuple[int, int]] = []
    for i in range(int(n_arenas)):
        out += [(i, i)] * int(k)
        out += [(i, j) for j in range(i)]
    return out


def run_k10pass(adapter: Adapter, arenas: list[Arena], *, keys: Keys,
                store_cap: int = STORE_CAP, eval_cap: int = EVAL_CAP,
                blockend_episodes: int = BLOCKEND_EPISODES, batched: bool = True,
                trials_per_new_arena: int = K10PASS_TRIALS_PER_NEW_ARENA,
                on_update: Callable[[dict], None] | None = None,
                action_log: ActionLog | None = None) -> dict:
    """The k10pass schedule (``K10PASS_TRIAL_RULE``): every trial a
    store-allowed episode, no per-update evaluation, the protocol's
    block-end evaluation after each block (``K10PASS_BLOCKEND_RULE``).

    Returns ``run_protocol``'s dict plus ``trial_arena`` (the arena index of
    every trial) and ``n_updates`` (the trial count, the per_update record's
    T). Only an adapter that sets ``supports_k10pass`` runs it: a store-allowed
    episode in an earlier arena makes sense only for a model whose state
    carries across episodes (the in-context agent)."""
    set_numerics()
    if not getattr(adapter, "supports_k10pass", False):
        raise ProtocolError(f"{adapter.name} does not run the {K10PASS} schedule (a "
                            "store-allowed episode in an earlier arena)")
    if getattr(adapter, "per_update_fields", ()):
        raise ProtocolError(f"{adapter.name} fills optional per_update arrays, which the "
                            f"{K10PASS} schedule does not record")
    K, E = len(arenas), int(blockend_episodes)
    if K < 1 or E < 1 or int(trials_per_new_arena) < 1:
        raise ValueError("need at least one arena, one trial per new arena and one "
                         "block-end episode")
    if [a.index for a in arenas] != sorted({a.index for a in arenas}):
        raise ProtocolError("arenas must come in file order with distinct indices")
    trials = k10pass_trials(K, trials_per_new_arena)
    T = len(trials)
    pu = store.empty_record(store.PER_UPDATE, K, T=T)
    be = store.empty_record(store.BLOCKEND, K, E=E)
    be["arena_ids"][:] = [a.index for a in arenas]
    env_steps = 0
    n_stored = 0
    t = 0
    for k in range(K):
        adapter.begin_block(k, arenas[k])
        for _, j in (tr for tr in trials if tr[0] == k):
            t += 1
            row = t - 1
            pu["block"][row] = k
            res = _play(adapter, [keys.row(arenas[j], PHASE_STORE, t, 0)], store_cap,
                        STORE, batch=False, action_log=action_log)[0]
            pu["store_reached"][row] = res.reached
            pu["store_steps"][row] = res.steps
            pu["store_stored"][row] = res.stored
            pu["store_start_cell"][row] = res.start
            env_steps += res.steps
            n_stored += int(res.stored)
            if on_update is not None:
                on_update({"update": t, "block": k, "env_steps": env_steps,
                           "n_stored": n_stored})
        adapter.block_boundary(k)
        cells = [(j, e) for j in range(k + 1) for e in range(E)]
        rows = [keys.row(arenas[j], PHASE_BLOCKEND, t, e) for j, e in cells]
        for (j, e), res in zip(cells, evaluate(adapter, rows, eval_cap, batched=batched,
                                               action_log=action_log)):
            be["reached"][k, j, e] = res.reached
            be["steps"][k, j, e] = res.steps
            be["path_len"][k, j, e] = res.path_len
            be["optimal_len"][k, j, e] = res.optimal_len
            be["start_cell"][k, j, e] = res.start
            env_steps += res.steps
    adapter.finish()
    return {"blockend": be, "per_update": pu, "env_steps": int(env_steps),
            "n_stored": int(n_stored), "n_updates": T,
            "trial_arena": np.asarray([arenas[j].index for _, j in trials], dtype=np.int32)}


def k10pass_store_problems(fields: dict) -> list[str]:
    """What the store refuses in the per_update record a k10pass run with
    these planned manifest fields writes; [] if it accepts the record.

    The record is the one ``run_k10pass`` writes: one row per trial
    (``k10pass_trials``) and every eval entry at its fill value. The store
    checks it as ``store.write_record`` checks the real record, with
    ``store.record_problems`` under ``store.record_dims`` of the fields. A
    driver's plan calls this so that a record the store would refuse at the
    run's end (a store without B4/B5 round 15's k10pass change, or a later
    change to either side) refuses the run before its GPU time."""
    K = int(fields["n_arenas"])
    k = int((fields.get("config") or {}).get("trials_per_new_arena",
                                             K10PASS_TRIALS_PER_NEW_ARENA))
    trials = k10pass_trials(K, k)
    rec = store.empty_record(store.PER_UPDATE, K, T=len(trials))
    rec["block"][:] = [b for b, _ in trials]
    return store.record_problems(store.PER_UPDATE, rec, **store.record_dims(fields))


# ---------------------------------------------------------------------------
# The checkpoint a run reads
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Parent:
    """The checkpoint a protocol run reads, as its parent training recorded it."""
    training: str           # the store training
    label: str              # the run id's checkpoint label
    path: str               # the file the training recorded
    sha256: str             # the sha256 it recorded, which the file still has
    manifest: dict          # the training's manifest

    @property
    def pretraining(self) -> str:
        """``{training id}@{label}``, as the config and the tranche file name it."""
        return f"{self.training}@{self.label}"


def resolve_parent(run_id: str, *, pretraining: str | None = None,
                   checkpoint: str | None = None) -> Parent:
    """The checkpoint ``run_id`` reads, from its parent training's record.

    The parent is the training ``pretraining`` names (``{training id}@{label}``,
    the label being the run id's), or else the run id's own training. A named
    parent is the run id's own training whenever the store has that one, and
    otherwise has the id's thread, model, arm and seed (the store adds its
    naming rule for paper runs, ``store._lineage_problems``). It must
    be in the store (``PM_ROOT``), running or complete (not planned, failed or
    killed), and complete if the label is ``final``. The file is the one it recorded for the label
    (``store.recorded_checkpoint``: a registered training's checkpoint_sha256,
    a store training's ``checkpoints``), and it must still have the recorded
    sha256. ``checkpoint``, if given, must be that file. A file the parent
    never recorded is refused, as the store refuses it at plan time
    (``store._parent_problems``), for smoke and regression ids too.
    """
    rid = store.parse_run_id(run_id)
    if rid.shape != "protocol":
        raise ProtocolError(f"{run_id} is a {rid.shape} id, not a protocol run's")
    if pretraining is None:
        training, label = rid.training_id, rid.checkpoint
    else:
        if not (isinstance(pretraining, str) and pretraining.count("@") == 1):
            raise ProtocolError(f"{run_id}: pretraining {pretraining!r} is not "
                                "{training id}@{label}")
        training, label = pretraining.split("@")
        if label != rid.checkpoint:
            raise ProtocolError(f"{run_id}: pretraining {pretraining} reads @{label}, but "
                                f"the run id reads @{rid.checkpoint}")
    try:
        t = store.parse_run_id(training)
    except store.StoreError as exc:
        raise ProtocolError(f"{run_id}: the parent {training!r}: {exc}") from None
    if t.shape != "training":
        raise ProtocolError(f"{run_id}: the parent {training} is a {t.shape} id, not a "
                            "training's")
    if training != rid.training_id:
        own = (paths.run_dir(rid.training_id) / store.MANIFEST).exists()
        differ = [f"{what} {a!r}" for what, a, b in (
            ("thread", t.thread, rid.thread),
            ("model", store.model_family(t.model), store.model_family(rid.model)),
            ("arm", t.arm, rid.arm), ("seed", t.seed, rid.seed)) if a != b]
        if own or differ:
            raise ProtocolError(
                f"{run_id}: pretraining {pretraining} is not the run id's training "
                + (f"{rid.training_id}, which the store has and which is the parent"
                   if own else f"lineage ({', '.join(differ)}, where the id says "
                   f"{rid.thread}, {store.model_family(rid.model)}, {rid.arm}, "
                   f"s{rid.seed})"))
    name = store.checkpoint_file(label, t.thread)
    if name is None:
        raise ProtocolError(f"{run_id}: @{label} names no checkpoint file (final, a step "
                            "target such as 16M, or u<N> in thread T1)")
    try:
        pm = store.read_manifest(training)
    except store.StoreError:
        raise ProtocolError(
            f"{run_id}: the store ({paths.root()}) has no training {training}. A protocol "
            "run reads only a checkpoint its parent training recorded: register a "
            "finished Agent-HaSH training with `scripts/pm register-finished <dir>`, or "
            "name the parent with --pretraining <training id>@<label>") from None
    status = pm.get("status")
    if status in store.STOPPED:
        raise ProtocolError(f"{run_id}: the parent training {training} is {status} "
                            f"({str(pm.get('reason'))[:200]}); its checkpoints are not tested")
    if status not in ("running", "complete"):
        # A training planned again after it stopped still lists the checkpoints
        # it recorded before; B4/B5 round 10's plan_run refuses it as a parent.
        raise ProtocolError(f"{run_id}: the parent training {training} is {status}; a "
                            "protocol run reads a running or complete training")
    if label == "final" and status != "complete":
        raise ProtocolError(f"{run_id}: @final reads a complete training, and {training} "
                            f"is {status}")
    rec = store.recorded_checkpoint(pm, name)
    if rec is None:
        raise ProtocolError(
            f"{run_id}: the parent training {training} recorded no {name}. A protocol run "
            "reads only a checkpoint its parent recorded (registration's checkpoint_sha256, "
            "or the checkpoints the trainer records as it writes them)")
    path, sha = str(rec[0]), rec[1]
    if checkpoint is not None and os.path.realpath(checkpoint) != os.path.realpath(path):
        raise ProtocolError(f"{run_id}: --checkpoint {checkpoint} is not {path}, the file "
                            f"{training} recorded for @{label}")
    got = store.file_sha256(path) if os.path.isfile(path) else None
    if got != sha:
        raise ProtocolError(f"{run_id}: {path} "
                            + ("does not exist" if got is None else f"has sha256 {got}")
                            + f", but {training} recorded sha256 {sha} for it")
    return Parent(training=training, label=label, path=path, sha256=sha, manifest=pm)


# ---------------------------------------------------------------------------
# Configs and runs in the store
# ---------------------------------------------------------------------------

def protocol_config(*, stream: int, protocol_seed: int, n_arenas: int, schedule: int,
                    train_config: dict, checkpoint: str, adapter: dict,
                    batched: bool = True, regression: str | None = None,
                    checkpoint_sha256: str | None = None, train_kind: str | None = None,
                    pretraining: str | None = None,
                    testset_kind: str | None = None) -> dict:
    """The run's config: every key ``contract.check`` reads for protocol kinds,
    plus how this driver keys and records episodes.

    For a contract run the test set is the stream's ``test`` or ``tune`` set
    of ``protocol_seed``, or the set ``testset_kind`` names (``test_same``,
    the trained-region set, which a run id ending ``--same`` reads:
    ``store.set_kind_of``): its hash comes from the store's ``sha256.json``
    and ``testset_file`` is its path. ``arenas.kind`` records the kind. ``regression="fig3"`` is Cosyne Fig 3's
    arenas and settings: no test set, goal radius 0.5, and never a contract
    run. ``train_config``, ``train_kind`` and ``pretraining`` say which model
    runs: the parent training's config and contract kind, and
    ``{training id}@{label}`` (``plan_fields`` takes all three from the
    parent's record). ``checkpoint_sha256`` defaults to the file's hash.

    ``schedule`` is a number of store-allowed episodes per arena or a named
    schedule (``SCHEDULE_NAMES``). ``k10pass`` adds the contract's
    evaluation.k10pass keys the driver owns (``trials_per_new_arena``,
    ``pass_over_earlier``) and its trial rule, and its block-end update rule
    replaces ``BLOCKEND_UPDATE_RULE``; the adapter's ``config_keys`` give the
    rest (``carry_state``, ``blockend_from_state_copies``).
    """
    if regression not in (None, "fig3"):
        raise ValueError(f"unknown regression {regression!r}")
    if regression is not None and testset_kind is not None:
        raise ValueError(f"the {regression} regression reads no test set, so it takes no "
                         f"testset_kind ({testset_kind!r})")
    if isinstance(schedule, str) and schedule not in SCHEDULE_NAMES:
        raise ValueError(f"schedule {schedule!r} is a number or one of {SCHEDULE_NAMES}")
    if schedule == K10PASS and regression is not None:
        raise ValueError(f"the {regression} regression has no {K10PASS} schedule")
    numerics = set_numerics()
    if regression == "fig3":
        sha, final, testset_file = None, False, None
        goal_radius = FIG3["goal_radius"]
        arenas = {"source": "fig3 --env_seed", "env_seed": int(protocol_seed),
                  "rule": FIG3_ARENA_RULE}
    else:
        kind = testsets.kind_of(protocol_seed) if testset_kind is None else testset_kind
        testsets.file_name(kind, protocol_seed)       # refuses a kind that does not fit the seed
        sha = testsets.set_sha256(stream, protocol_seed, kind)
        final = kind in contract.FINAL_SET_KINDS
        testset_file = str(testsets.testset_path(stream, protocol_seed, kind))
        goal_radius = GOAL_RADIUS
        arenas = {"source": "testset", "kind": kind,
                  "file": testsets.file_name(kind, protocol_seed),
                  "first_n": int(n_arenas)}
    cfg = {
        "goal_radius": goal_radius,
        "sampled": True,
        "store_cap": STORE_CAP,
        "eval_cap": EVAL_CAP,
        "blockend_episodes": BLOCKEND_EPISODES,
        "ends_on_arrival": True,
        "start_cells": "testsets.start_cell",
        "n_arenas": int(n_arenas),
        "schedule": schedule if schedule in SCHEDULE_NAMES else int(schedule),
        "stream": int(stream),
        "protocol_seed": int(protocol_seed),
        "testset_hash": sha,
        "testset_file": testset_file,
        "final": final,
        "train_config": train_config,
        "train_kind": train_kind,
        "pretraining": pretraining,
        "learner": "none",
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": (checkpoint_sha256 if checkpoint_sha256 is not None
                              else store.file_sha256(checkpoint)),
        "adapter": {k: v for k, v in adapter.items() if k != "config_keys"},
        "arenas": arenas,
        "batched_eval": bool(batched),
        "regression": regression,
        "protocol_version": PROTOCOL_VERSION,
        "start_cell_tag": testsets.START_CELL_TAG,
        "action_rng_tag": ACTION_RNG_TAG,
        "blockend_update_rule": BLOCKEND_UPDATE_RULE,
        "optimal_len_rule": OPTIMAL_LEN_RULE,
        "steps_rule": STEPS_RULE,
        "episode_start_rule": EPISODE_START_RULE,
        **numerics,
    }
    if schedule == K10PASS:
        cfg.update({"trials_per_new_arena": K10PASS_TRIALS_PER_NEW_ARENA,
                    "pass_over_earlier": True, "trial_rule": K10PASS_TRIAL_RULE,
                    "blockend_update_rule": K10PASS_BLOCKEND_RULE})
    cfg.update(adapter.get("config_keys", {}))
    return cfg


def protocol_fields(config: dict, *, contract_kind: str | None, model: str,
                    method: str | None = None, note: str | None = None,
                    parent_checkpoint: str | None = None) -> dict:
    """``store.plan_run``'s fields for a run with this config. The parent
    checkpoint defaults to the config's ``checkpoint``."""
    return {"config": config, "model": model, "method": method,
            "stream": config["stream"], "protocol_seed": config["protocol_seed"],
            "schedule": config["schedule"], "n_arenas": config["n_arenas"],
            "parent_checkpoint": (parent_checkpoint if parent_checkpoint is not None
                                  else config.get("checkpoint")),
            "testset_hash": config.get("testset_hash"),
            "final": bool(config.get("final")), "contract_kind": contract_kind,
            "note": note}


def _driver_parser(**kw) -> argparse.ArgumentParser:
    """The flags beside the launcher's fixed ones (``--run-id``, ``--checkpoint``,
    ``--pretraining``, ``--stream``, ``--protocol-seed``, ``--n-arenas``,
    ``--episodes``, ``--log``): what a tranche's ``driver_args`` may hold."""
    p = argparse.ArgumentParser(add_help=False, **kw)
    p.add_argument("--regression", choices=["fig3"], default=None,
                   help="Cosyne Fig 3's arenas (--env_seed = protocol seed) and "
                        "settings; a run outside the contract, under a regression-- id")
    p.add_argument("--unbatched", action="store_true",
                   help="evaluation episodes one at a time (same actions, slower)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--scaffold-cache", default=None,
                   help="prep_scaffold directory; default: the content-addressed "
                        "cache under $CLS_RUNS/scaffold_cache")
    return p


def _driver_opts(driver_args) -> argparse.Namespace:
    args = [str(a) for a in driver_args]
    try:
        opts, rest = _driver_parser(exit_on_error=False).parse_known_args(args)
    except argparse.ArgumentError as exc:
        raise ProtocolError(f"driver args {args}: {exc}") from None
    if rest:
        raise ProtocolError(f"driver args {args}: {rest} are not this driver's flags "
                            "(--regression, --unbatched, --device, --scaffold-cache)")
    return opts


def _plan(run_id: str, *, checkpoint: str | None, pretraining: str | None, stream: int,
          protocol_seed: int, n_arenas: int, episodes: int,
          driver_args=()) -> tuple[dict, Parent]:
    from .agenthash_adapter import describe_model

    opts = _driver_opts(driver_args)
    rid = store.parse_run_id(run_id)
    if rid.shape != "protocol":
        raise ProtocolError(f"{run_id} is a {rid.shape} id, not a protocol run's")
    if store.model_family(rid.model) != "agenthash":
        raise ProtocolError(f"{run_id}: this driver runs Agent-HaSH, not "
                            f"{store.model_family(rid.model)!r}")
    if isinstance(episodes, bool) or not isinstance(episodes, int):
        raise ProtocolError(f"{run_id}: episodes {episodes!r}; this driver runs a number "
                            "of store-allowed episodes per arena")
    said = {"stream": (int(stream), rid.seed), "protocol seed": (protocol_seed, rid.protocol_seed),
            "arena count": (n_arenas, rid.n_arenas), "schedule": (episodes, rid.schedule)}
    wrong = [f"{k} {a!r} (the run id says {b!r})" for k, (a, b) in said.items() if a != b]
    if wrong:
        raise ProtocolError(f"{run_id}: " + "; ".join(wrong) + ". A model is tested on its "
                            "own stream, and the id names the run")
    if opts.regression == "fig3":
        if rid.kind != "regression":
            raise ProtocolError(f"{run_id}: the fig3 regression runs under a regression-- id")
        if rid.testset is not None:
            raise ProtocolError(f"{run_id}: the fig3 regression runs Fig 3's arenas, not a "
                                f"test set, so its id takes no --{rid.testset}")
        if n_arenas != FIG3["n_arenas"] or episodes != FIG3["schedule"]:
            raise ProtocolError(f"the fig3 regression is {FIG3['n_arenas']} arenas x "
                                f"{FIG3['schedule']} episodes")
    parent = resolve_parent(run_id, pretraining=pretraining, checkpoint=checkpoint)
    train_config = parent.manifest.get("config")
    if not isinstance(train_config, dict):
        raise ProtocolError(f"{run_id}: the parent training {parent.training}'s manifest "
                            "holds no config")
    cfg = protocol_config(
        stream=stream, protocol_seed=protocol_seed, n_arenas=n_arenas, schedule=episodes,
        train_config=train_config, checkpoint=parent.path,
        adapter=describe_model(train_config, parent.path), batched=not opts.unbatched,
        regression=opts.regression, checkpoint_sha256=parent.sha256,
        train_kind=(parent.manifest.get("contract") or {}).get("kind"),
        pretraining=parent.pretraining,
        testset_kind=None if opts.regression else store.set_kind_of(rid))
    if opts.regression == "fig3":
        fields = protocol_fields(
            cfg, contract_kind=None, model="agenthash", method="regression-fig3",
            note=("regression run (Cosyne Fig 3's arenas and settings, runbook 3.3 "
                  "acceptance 1); not a contract run"), parent_checkpoint=parent.path)
    else:
        fields = protocol_fields(cfg, contract_kind="agenthash-protocol", model="agenthash",
                                 parent_checkpoint=parent.path)
    return fields, parent


def plan_fields(run_id: str, *, checkpoint: str | None = None,
                pretraining: str | None = None, stream: int, protocol_seed: int,
                n_arenas: int, episodes: int, driver_args=()) -> dict:
    """The manifest fields this driver plans for an Agent-HaSH run, so the
    launcher (B7) plans the run with the config the driver will plan again.

    Built from the store and the files alone, without the scaffold, the
    weights or a GPU. The checkpoint is the one the parent training recorded
    (``resolve_parent``); ``train_config`` and ``train_kind`` are the parent's
    config and contract kind, and ``pretraining`` names it, so a run planned
    with ``pretraining`` given and one left to the run id's own training get
    the same config. ``driver_args`` may hold ``--regression fig3``,
    ``--unbatched``, ``--device`` and ``--scaffold-cache``; the first two
    change the config.
    """
    return _plan(run_id, checkpoint=checkpoint, pretraining=pretraining, stream=stream,
                 protocol_seed=protocol_seed, n_arenas=n_arenas, episodes=episodes,
                 driver_args=driver_args)[0]


def _git_code() -> dict:
    import run_manifest
    st = run_manifest._git_state() or {}
    return {"sha": st.get("sha"), "snapshot": st.get("snapshot"),
            "dirty": st.get("dirty")}


class _Killed(BaseException):
    pass


def _sigterm_handler(stopping: dict):
    """SIGTERM's handler for one run (``execute``). The first signal raises
    _Killed, which ends the run killed. Every later one is ignored (counted
    in ``stopping["ignored"]``), and so is any signal once the run's end is
    being written (``stopping["ending"]``): a second SIGTERM while the
    driver writes "killed" (a worker's stop, then Slurm's, 0 to 50 ms apart),
    "failed" or "complete" cannot interrupt the write and leave the process
    exiting 1 with the manifest still running (round 13 item 4)."""
    def on_sigterm(signum, frame):
        if stopping.get("signal") is not None or stopping.get("ending"):
            stopping["ignored"] = stopping.get("ignored", 0) + 1
            return
        stopping["signal"] = signum
        raise _Killed(f"signal {signum} (Slurm time limit or scancel)")
    return on_sigterm


# Public names for other drivers (B14 round 4: the probe ends its runs as
# execute does). Each calls the private one when called, so a test that
# patches the private name (``_git_code``, say) patches the public one too.
Killed = _Killed


def git_code() -> dict:
    """The process's code: sha, snapshot and dirty (``_git_code``)."""
    return _git_code()


def sigterm_handler(stopping: dict):
    """SIGTERM's handler for one run (``_sigterm_handler``)."""
    return _sigterm_handler(stopping)


def stop(d, status: str, reason: str, env_steps: int, cause: str,
         exc: BaseException | None = None) -> None:
    """Mark a run that has not finished failed or killed (``_stop``)."""
    return _stop(d, status, reason, env_steps, cause, exc)


def play(adapter: Adapter, rows: list[Row], cap: int, mode: str, *, batch: bool,
         action_log: ActionLog | None = None) -> list[EpisodeResult]:
    """Play ``rows`` to arrival or ``cap`` moves (``_play``)."""
    return _play(adapter, rows, cap, mode, batch=batch, action_log=action_log)


def check_arenas(arenas: list[Arena], config: dict) -> None:
    """The arenas are the ones the config names, before anything runs: its
    arena count, in arrival order, at its goal radius, each env built from
    its own spec (walls and panorama by content digest,
    ``arena_stream.spec_content_digest``, and the goal), and the specs of its
    test set (``testset_file``, which must be the registered path of the
    stream's set and hash to ``testset_hash``) or of the Fig 3 rule
    (``regression``, rebuilt from ``train_config``). A config with neither
    (a smoke run on arenas a test builds) is checked for everything but the
    source of the specs; every paper run has a test set (the contract)."""
    n = config["n_arenas"]
    if len(arenas) != n:
        raise ProtocolError(f"{len(arenas)} arenas, but the config says n_arenas {n}")
    order = [a.index for a in arenas]
    if order != list(range(n)):
        raise ProtocolError(f"arena indices {order}, not 0 .. {n - 1} in arrival order")
    radii = sorted({a.goal_radius for a in arenas})
    if radii != [float(config["goal_radius"])]:
        raise ProtocolError(f"arena goal radii {radii}, but the config says "
                            f"{config['goal_radius']}")
    from hopfield_nav.world.arena_stream import spec_content_digest
    built = [i for i, a in enumerate(arenas)
             if a.record()["content_digest"] != spec_content_digest([a.spec])
             or a.goal != (int(a.spec.goal[0]), int(a.spec.goal[1]))]
    if built:
        raise ProtocolError(f"arenas {built}: the built walls, panorama or goal are not "
                            "their spec's")
    if config.get("testset_file"):
        stream, pseed = int(config["stream"]), int(config["protocol_seed"])
        kind = config_set_kind(config)
        path = testsets.testset_path(stream, pseed, kind)
        if os.path.realpath(config["testset_file"]) != os.path.realpath(path):
            raise ProtocolError(f"testset_file {config['testset_file']} is not {path}, the "
                                f"{kind} set of stream {stream}, protocol seed {pseed}")
        sha = config.get("testset_hash")
        if sha is not None and store.file_sha256(path) != sha:
            raise ProtocolError(f"{path} does not hash to the config's testset_hash {sha}")
        want, source = testsets.load(stream, pseed, kind, n), str(path)
    elif config.get("regression") == "fig3":
        from hopfield_nav.evaluation.checkpoint_io import cfg_from_checkpoint
        cfg = cfg_from_checkpoint(copy.deepcopy(dict(config["train_config"])))
        want = fig3_arena_specs(cfg, int(config["protocol_seed"]), n)
        source = f"the Fig 3 rule (env seed {config['protocol_seed']})"
    elif config.get("regression") is not None:
        raise ProtocolError(f"unknown regression {config['regression']!r}")
    else:
        return
    bad = [i for i, (a, s) in enumerate(zip(arenas, want)) if a.spec != s]
    if bad:
        raise ProtocolError(f"arenas {bad} are not the specs of {source}")


def config_set_kind(config: dict) -> str:
    """The kind of set a config reads: ``arenas.kind`` as protocol_config
    records it, else (a config built by hand, as tests build them) the
    protocol seed's own kind."""
    kind = (config.get("arenas") or {}).get("kind")
    return kind if kind is not None else testsets.kind_of(int(config["protocol_seed"]))


def check_set_kind(run_id: str, config: dict) -> None:
    """A config that reads a set reads the kind its run id names
    (``store.set_kind_of``: ``--same`` reads the trained-region set, else the
    protocol seed's own kind), so no run reads a set its id does not name."""
    if not config.get("testset_file"):
        return
    want = store.set_kind_of(store.parse_run_id(run_id))
    have = config_set_kind(config)
    if have != want:
        raise ProtocolError(f"{run_id} reads a {want} set, but its config reads the "
                            f"{have} set {config['testset_file']}")


def end_cause_of(exc: BaseException | None, status: str = "failed") -> str:
    """The store's END_CAUSES entry for a protocol run that ``exc`` ended:
    ParentChanged (the parent file written again after the load) is
    ``parent_changed``; any other ProtocolError (a check refused the run) is
    ``refused``; anything else as ``store.end_cause_of`` reads it (so the
    store's ParentChanged, the file written again before the move to
    running, is ``parent_changed`` too)."""
    if isinstance(exc, ParentChanged):
        return "parent_changed"
    if isinstance(exc, ProtocolError):
        return "refused"
    return store.end_cause_of(exc, status)


def _stop(d, status: str, reason: str, env_steps: int, cause: str,
          exc: BaseException | None = None) -> None:
    """Mark a running run that has not finished failed or killed, with its
    ``cause`` (store.END_CAUSES). A run still planned did not start: its
    move to running raised or was interrupted, so nothing ran. If the store
    found the parent file written again (store.ParentChanged, cause
    ``parent_changed``), the run ends failed with that cause, as it does
    when the file changed after the model's load (round 14 item 10). If a
    check refused the move (``exc`` a StoreError or ContractError, cause
    ``refused``, not RunBusy), the refusal is logged in the history
    (``store.refuse_start``) and counted, and the run stays planned for the
    next start until START_REFUSALS refusals came in a row; the next one
    ends it failed with cause ``refused``. An interrupted or busy start, or
    any other error, leaves it planned with nothing logged. Anything else
    was decided already."""
    now = store.read_manifest(d)["status"]
    if now == "running" or (now == "planned" and cause == "parent_changed"):
        store.set_status(d, status, reason=reason[:2000], env_steps=env_steps, cause=cause)
        if now == "planned":
            print(f"protocol: {d.name} did not start and ended failed: "
                  f"{reason.splitlines()[0][:300]}", file=sys.stderr, flush=True)
    elif now == "planned":
        first = reason.splitlines()[0][:300]
        if cause == "refused" and not isinstance(exc, store.RunBusy):
            try:
                after = store.refuse_start(d, reason, job=os.environ.get("SLURM_JOB_ID"))
            except (store.StoreError, OSError) as log_exc:
                print(f"protocol: {d.name} did not start ({first}), and its refusal could "
                      f"not be logged: {log_exc}", file=sys.stderr, flush=True)
                return
            if after["status"] == "failed":
                print(f"protocol: {d.name} did not start and ended failed: "
                      f"{after['reason'][:300]}", file=sys.stderr, flush=True)
                return
            first = (f"{first} (refusal {store.start_refusals(after)} of "
                     f"{store.START_REFUSALS} in a row)")
        print(f"protocol: {d.name} did not start and stays planned: {first}",
              file=sys.stderr, flush=True)


def end_if_parent_changed_since_plan(run_id: str, config: dict, *,
                                     parent: str | None = None) -> None:
    """End a planned run failed with cause ``parent_changed`` when its parent
    recorded a different file since the plan: the planned config's
    ``checkpoint_sha256`` is not ``config``'s, which the driver built from
    the parent's record now. Without this, ``execute``'s plan_run would
    refuse the changed config before the run's try block, and the run would
    stay planned with nothing logged, a start every worker retries; a
    ``parent_changed`` end is one the launcher plans again (round 15 item
    6d, for every adapter: B11's driver had its own copy, B6's Agent-HaSH
    path had none). ``parent`` names the training in the reason (default:
    the manifest's recorded parent). A run that is not planned, or a config
    either side of which holds no ``checkpoint_sha256``, is left to the
    store's checks. Raises store.ParentChanged after the end."""
    d = paths.run_dir(run_id)
    if not (d / store.MANIFEST).exists():
        return
    m0 = store.read_manifest(d)
    if m0.get("status") != "planned":
        return
    was = (m0.get("config") or {}).get("checkpoint_sha256")
    now = config.get("checkpoint_sha256")
    if was is None or now is None or was == now:
        return
    file = config.get("checkpoint") or m0.get("parent_checkpoint")
    who = parent or m0.get("parent") or "its parent training"
    reason = (f"{run_id}: planned on {file} with sha256 {was}, but {who} records sha256 "
              f"{now} for it now: the file was written again after the plan, so the run "
              "ends failed (cause parent_changed) before it starts, and the launcher plans "
              "it again")
    store.set_status(d, "failed", reason=reason, env_steps=0, cause="parent_changed")
    raise store.ParentChanged(reason)


def execute(run_id: str, adapter: Adapter, arenas: list[Arena], config: dict, *,
            contract_kind: str | None, model: str, method: str | None = None,
            note: str | None = None, parent_checkpoint: str | None = None,
            batched: bool = True, log: str | None = None,
            action_log: ActionLog | None = None,
            loaded_sha256: str | None = None) -> dict:
    """Run one protocol run into the store and return its manifest.

    Before the store hears of it: the config records this process's numerics
    (``protocol_config`` writes them; ``set_numerics``), ``batched`` is its
    ``batched_eval``, the arenas are the ones it names (``check_arenas``),
    the contract holds (for a contract kind, with the run id's model), and a
    paper protocol run's code is a clean commit (a snapshot). A run that
    failed or was killed is never planned again here: whoever decides to rerun
    it does so with ``pm plan --rerun`` (runbook §9: a code failure is
    reported, not resubmitted). A planned run whose parent recorded another
    file since the plan ends failed, cause ``parent_changed``
    (``end_if_parent_changed_since_plan``). Then it plans the run under the run id's kind
    (a no-op if a launcher planned it with the same config; a run planned
    with no code gets this process's code, ``store.record_code``), moves it
    to running, writes heartbeats, ``arenas.json``, ``adapter.json``
    (``Adapter.run_record``) and both records, and marks it complete. An
    error marks it failed, and SIGTERM or SIGINT marks it killed, with the
    reason and the cause (``signal``, or ``end_cause_of`` the error); a run
    whose move to running itself raised stays planned (``_stop``), unless
    the store found the parent file written again (store.ParentChanged:
    then it ends failed, cause ``parent_changed``), and a
    refused move is logged and counted (``store.refuse_start``: the run ends
    failed, cause ``refused``, at the refusal after START_REFUSALS in a row).

    ``loaded_sha256`` is the sha256 of the parent file the adapter's weights
    came from (``AgentHashModel.checkpoint_sha256``). After the move to
    running it must equal the manifest's ``parent_checkpoint_sha256``, the
    file the store checked against the parent's record; otherwise the file
    was written again after the load, and the run ends failed rather than
    run weights the store no longer records.
    """
    numerics = set_numerics()
    wrong = {k: (config.get(k, "missing"), v) for k, v in numerics.items()
             if config.get(k, "missing") != v}
    if wrong:
        raise ProtocolError(f"config numerics differ from this process's "
                            f"(config, process): {wrong}; build it with protocol_config")
    rid = store.parse_run_id(run_id)
    if rid.shape != "protocol":
        raise ProtocolError(f"{run_id} is a {rid.shape} id, not a protocol run's")
    if config.get("batched_eval", "missing") != bool(batched):
        raise ProtocolError(f"batched={batched}, but the config's batched_eval is "
                            f"{config.get('batched_eval', 'missing')!r}")
    check_arenas(arenas, config)
    check_set_kind(run_id, config)
    if contract_kind is not None:
        contract.check(contract_kind, rid.arm, config, run_model=store.model_family(rid.model))
    code = _git_code()
    if rid.kind == "protocol" and not (code.get("sha") and code.get("dirty") is False):
        raise ProtocolError(f"{run_id}: a paper protocol run runs from a clean commit "
                            f"(scripts/snapshot_code.sh), not code {code}")
    d = paths.run_dir(run_id)
    if (d / store.MANIFEST).exists():
        old = store.read_manifest(d)
        if old["status"] in store.STOPPED:
            why = (str(old.get("reason") or "").splitlines() or ["no reason"])[0][:300]
            raise ProtocolError(
                f"{run_id} is {old['status']} ({why}); the driver "
                "does not run it again. A code failure is reported, not resubmitted "
                f"(runbook §9); to rerun it, `pm plan --rerun {run_id} --reason TEXT`")
        end_if_parent_changed_since_plan(run_id, config)
    fields = protocol_fields(config, contract_kind=contract_kind, model=model, method=method,
                             note=note, parent_checkpoint=parent_checkpoint)
    fields["code"] = code
    m = store.plan_run(run_id, rid.kind, fields)
    if code.get("sha") and not (m.get("code") or {}).get("sha"):
        # Planned before this code's snapshot existed and not recorded since
        # (the launcher records it when it submits): the code that runs it.
        store.record_code(run_id, code)
    if log:
        store.link_log(d, log)
    hb = store.Heartbeat(d)
    stopping: dict = {}
    old_handler = signal.signal(signal.SIGTERM, _sigterm_handler(stopping))
    t0 = time.time()
    state = {"env_steps": 0}
    try:
        started = store.set_status(d, "running", job=os.environ.get("SLURM_JOB_ID"),
                                   host=socket.gethostname(), gpu=store.GPU().name())
        if (loaded_sha256 is not None
                and started.get("parent_checkpoint_sha256") != loaded_sha256):
            raise ParentChanged(
                f"{run_id}: the model's weights came from {parent_checkpoint} with sha256 "
                f"{loaded_sha256}, but at the move to running that file has sha256 "
                f"{started.get('parent_checkpoint_sha256')}, which the store records now: "
                "it was written again after the load, so this run would run weights the "
                "store no longer records. It ends failed; load the model again and rerun "
                f"it (`pm plan --rerun {run_id} --reason TEXT`)")
        hb.beat(update=0, env_steps=0, force=True, phase="start")
        store.atomic_write_json(d / "arenas.json", {
            "run_id": run_id, "arenas": [a.record() for a in arenas]})
        store.atomic_write_json(d / "adapter.json", {
            "run_id": run_id, "adapter": adapter.describe(), "record": adapter.run_record()})

        def on_update(info):
            state["env_steps"] = info["env_steps"]
            hb.beat(update=info["update"], env_steps=info["env_steps"],
                    block=info["block"], n_stored=info["n_stored"],
                    elapsed_s=round(time.time() - t0, 1))

        if config["schedule"] == K10PASS:
            rec = run_k10pass(adapter, arenas,
                              keys=Keys(config["stream"], config["protocol_seed"]),
                              store_cap=config["store_cap"], eval_cap=config["eval_cap"],
                              blockend_episodes=config["blockend_episodes"],
                              trials_per_new_arena=config["trials_per_new_arena"],
                              batched=batched, on_update=on_update, action_log=action_log)
        else:
            rec = run_protocol(adapter, arenas, schedule=config["schedule"],
                               keys=Keys(config["stream"], config["protocol_seed"]),
                               store_cap=config["store_cap"], eval_cap=config["eval_cap"],
                               blockend_episodes=config["blockend_episodes"],
                               batched=batched, on_update=on_update, action_log=action_log)
        state["env_steps"] = rec["env_steps"]
        store.write_record(d, store.PER_UPDATE, rec["per_update"])
        store.write_record(d, store.BLOCKEND, rec["blockend"])
        hb.beat(update=rec.get("n_updates", len(arenas) * config["schedule"]),
                env_steps=rec["env_steps"],
                force=True, phase="done", n_stored=rec["n_stored"],
                elapsed_s=round(time.time() - t0, 1))
        stopping["ending"] = True          # a SIGTERM from here on waits for the record
        return store.set_status(d, "complete", env_steps=rec["env_steps"])
    except _Killed as exc:
        stopping["ending"] = True
        _stop(d, "killed", str(exc), state["env_steps"], "signal")
        raise SystemExit(143)
    except KeyboardInterrupt:
        stopping["ending"] = True
        _stop(d, "killed", "SIGINT (KeyboardInterrupt)", state["env_steps"], "signal")
        raise
    except BaseException as exc:
        stopping["ending"] = True
        reason = f"{type(exc).__name__}: {exc}\n" + traceback.format_exc()[-1500:]
        _stop(d, "failed", reason, state["env_steps"], end_cause_of(exc), exc)
        raise
    finally:
        signal.signal(signal.SIGTERM, old_handler)


# ---------------------------------------------------------------------------
# One Agent-HaSH run, as the launcher's workers call it
# ---------------------------------------------------------------------------

def check_model_is_planned(model, config: dict, parent: Parent) -> None:
    """The loaded model is the one the config planned: its file is the parent
    checkpoint, its config is the config's ``train_config`` (up to the
    parent's recorded derived fields, ``store.config_changes``), and its
    adapter describes itself as the config says."""
    from .agenthash_adapter import AgentHashAdapter

    if os.path.realpath(model.checkpoint) != os.path.realpath(parent.path):
        raise ProtocolError(f"the loaded model is {model.checkpoint}, not {parent.path}, "
                            f"the file {parent.training} recorded")
    changed = store.config_changes(config["train_config"], model.raw_config,
                                   parent.manifest.get("derived"))
    if changed:
        raise ProtocolError(f"the checkpoint {parent.path}'s config differs from "
                            f"{parent.training}'s recorded config in {changed[:6]}")
    live = AgentHashAdapter(model).describe()
    keys = live.pop("config_keys")
    planned = dict(config["adapter"])
    live.pop("checkpoint")                  # the files agree (realpath, above)
    planned.pop("checkpoint", None)
    if live != planned or any(config.get(k) != v for k, v in keys.items()):
        raise ProtocolError(f"the adapter describes itself as {live} with {keys}, but the "
                            f"config planned {planned}")


def agenthash_run(run_id: str, *, checkpoint: str | None = None,
                  pretraining: str | None = None, stream: int, protocol_seed: int,
                  n_arenas: int, episodes: int, regression: str | None = None,
                  batched: bool = True, device: str = "cuda",
                  scaffold_cache: str | None = None, model=None,
                  log: str | None = None) -> dict:
    """Plan and run one Agent-HaSH protocol run; see ``plan_fields`` and
    ``execute``.

    The checkpoint is the one the parent training recorded (``resolve_parent``;
    ``checkpoint``, if given, must be it). ``model`` reuses a loaded
    ``AgentHashModel`` (its scaffold and weights) across runs in one process;
    each run gets a fresh memory. The model must carry the sha256 of the
    bytes its weights came from (``checkpoint_sha256``, which
    ``AgentHashModel.load`` sets); ``execute`` compares it with the file the
    run's move to running records.
    """
    from .agenthash_adapter import AgentHashAdapter, AgentHashModel

    set_numerics()
    driver_args = ((["--regression", regression] if regression else [])
                   + ([] if batched else ["--unbatched"]))
    fields, parent = _plan(run_id, checkpoint=checkpoint, pretraining=pretraining,
                           stream=stream, protocol_seed=protocol_seed, n_arenas=n_arenas,
                           episodes=episodes, driver_args=driver_args)
    cfg = fields["config"]
    if model is None:
        model = AgentHashModel.load(parent.path, device=device, scaffold_cache=scaffold_cache)
    check_model_is_planned(model, cfg, parent)
    if getattr(model, "checkpoint_sha256", None) is None:
        raise ProtocolError(f"{run_id}: the model records no sha256 of the bytes its weights "
                            "came from; load it with AgentHashModel.load")
    adapter = AgentHashAdapter(model)
    if regression == "fig3":
        specs = fig3_arena_specs(model.cfg, protocol_seed, n_arenas)
    else:
        specs = testsets.load(stream, protocol_seed, config_set_kind(cfg), n_arenas)
    arenas = build_arenas(specs, model.cfg.env, model.cfg.agent.movement_mode,
                          cfg["goal_radius"])
    return execute(run_id, adapter, arenas, cfg, contract_kind=fields["contract_kind"],
                   model=fields["model"], method=fields["method"], note=fields["note"],
                   parent_checkpoint=fields["parent_checkpoint"], batched=batched, log=log,
                   loaded_sha256=model.checkpoint_sha256)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m analysis.paper_memory.protocol", parents=[_driver_parser()],
        description="Run one Agent-HaSH protocol run into the results store "
                    "(PM_ROOT overrides the store's root).")
    p.add_argument("--run-id", required=True)
    p.add_argument("--checkpoint", default=None,
                   help="the checkpoint file; default: the one the parent training "
                        "recorded for the run id's label, which this must be if given")
    p.add_argument("--pretraining", default=None,
                   help="the parent as <training id>@<label>, as the run id and the "
                        "tranche name it; default: the run id's own training")
    p.add_argument("--stream", type=int, required=True)
    p.add_argument("--protocol-seed", type=int, required=True)
    p.add_argument("--n-arenas", type=int, required=True)
    p.add_argument("--episodes", type=int, required=True,
                   help="store-allowed episodes per arena (the schedule)")
    p.add_argument("--log", default=None, help="Slurm log to link as the run's log")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    t0 = time.time()
    m = agenthash_run(args.run_id, checkpoint=args.checkpoint, pretraining=args.pretraining,
                      stream=args.stream, protocol_seed=args.protocol_seed,
                      n_arenas=args.n_arenas, episodes=args.episodes,
                      regression=args.regression, batched=not args.unbatched,
                      device=args.device, scaffold_cache=args.scaffold_cache, log=args.log)
    gpu = ""
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        gpu = (f"  gpu={torch.cuda.get_device_name()}  max_allocated="
               f"{torch.cuda.max_memory_allocated() / 2 ** 30:.3f}GB  max_reserved="
               f"{torch.cuda.max_memory_reserved() / 2 ** 30:.3f}GB")
    print(f"[protocol] {m['run_id']}  {m['status']}  env_steps={m['env_steps']}  "
          f"wall={time.time() - t0:.1f}s{gpu}  dir={paths.run_dir(m['run_id'])}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
