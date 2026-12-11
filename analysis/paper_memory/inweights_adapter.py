"""The in-weights agent at test: its adapter and test-time learners (B11).

Runbook §3.3 and §4.2, plan §2.3 and §2.5. The in-weights agent is B9's
``NavAgent`` with memory off and the polar head, loaded from a checkpoint its
parent training recorded (``T2-iw-pre-<arm>-s42``, B9's native pretraining,
or ``T2-iw-ahc-<arm>-s42``, B12's transplant). At test its recurrent state
resets to zeros at every episode, as in pretraining, and after each
store-allowed episode it takes one learning update:

- cloning (``CloneLearner``): one ``CloneRunner.learn`` of B10 with the
  method's hooks, the method and its optimizer knobs being one configuration
  of B10's grid (``method_grid.runner_for``). An episode with no labelled step
  takes no update (``CloneRunner.learn`` would still take an Adam step on an
  empty loss plus the method's penalty).
- PPO (``PPOLearner``), naive or EWC: ``updates.ppo.ppo_update`` on the
  episode as one trajectory, the update Agent-HaSH's trainer runs, with
  ``OnlineEWC.penalty`` added at every gradient step through ``ppo_update``'s
  ``prior`` hook and the method's block hooks at the boundaries. The reward is
  the contract's shaped reward (``ppo_returns``), computed here as
  ``rollout/collector.py`` computes it, from the parent's config. The knobs
  runbook §7.4 lets the tuner move come from one configuration of the
  in-weights PPO grid (``grids/iw_ppo_grid_v1.json``, one knob at a time
  around Agent-HaSH's run, ``AGENTHASH_PPO``; c13 is in
  ``grids/iw_ppo_grid_v2.json``), named by a tuning id's --gNN or by
  --grid-config cNN; only a smoke run may set them by flags. The
  discount and GAE lambda are the parent's, which the contract pins. The lr
  is constant (Agent-HaSH's run had no warmup), and freeze_spread means what
  train_navigate's freeze_log_std means: the spread's global parameters stop
  learning and a state-dependent spread head does not, so the flag is
  refused for the contract's parents, whose spread is such a head.

At each block boundary the method's block hooks run (``CloneRunner.block_end``
or ``ContinualMethod.on_block_end``). Evaluation episodes never learn.

**The labelled-step rule** (cloning; ``LABEL_RULE``). The labels are the
teacher's of B9's goal mode (``rollout/collector.py``, ``teacher_mode
goal``): at every step of a store-allowed episode the label is the unit
vector from the agent's float position to the goal cell, times
``lo + label_speed_frac (hi - lo)`` (0.95 cells at Agent-HaSH's 0.5 to 1).
A step is labelled when the agent stands outside the goal radius; the
arrival step, whose action the driver does not take, is unlabelled. A
store-allowed episode therefore has every step it moved on labelled. Labels
enter only the loss: the policy input of a store-allowed step is the input
of an evaluation step (view, current and previous reward, previous action
and displacement, and xi in the xi arm), and the goal is read from
``Obs.arena.goal`` only to make the label. PPO uses no labels.

**Label modes** (B25; plan §2.3 and §7 decision 3). The rule above is the
``oracle`` mode, the default, which every run before B25 used: its specs,
configs, records and learner lines are as they were. Two other modes change
which steps of a cloning run are labelled, and nothing else:

- ``after_find`` (``AFTER_FIND_RULE``): the oracle's labels, with the loss
  masked in each arena until the agent's first arrival at the goal in a
  store-allowed episode of that arena. The episode of that arrival counts in
  full: the update after it trains on its steps taken outside the goal
  radius, labelled in hindsight (the episode ends on the arrival, whose step
  has no label, so nothing of it comes after). Every later store-allowed
  episode in the arena is labelled as in the oracle mode, reached or not.
  Arrivals in evaluation episodes do not count: evaluation never changes
  the learner. The labels of a kept episode are made at its end, from the
  positions it recorded, so the goal enters no label before the arrival.
- ``self_imitation`` (``SELF_IMITATION_RULE``): no teacher. In a
  store-allowed episode that reached the goal, the label of each step taken
  is the move the agent sampled there; an episode that did not reach the
  goal has no labelled step. ``label`` is never called.

A masked or failed episode has no labelled step, so it takes no update
(``CloneLearner.learn`` skips it): it reaches no method's hooks, so no
replay buffer, EWC Fisher sample or DER++ target ever holds a step from it,
and the methods train only on steps labelled after a find (or on successes).
An arena where nothing is labelled yet takes no update at all; there is no
fallback to the oracle. The run id names the mode by a token after the
method token (``contract.LABEL_MODE_TOKENS``):
``T2-iw-er-af-pre-xi-s42@final--10x100--p3`` (after_find) and
``T2-iw-er-sil-pre-xi-s42@...`` (self_imitation); the grid point and
``--grid-config`` keep their meaning. The spec records ``label_mode`` and
``label_rule`` only for these modes (``labels`` is None under
self_imitation), so an oracle run's config hashes as before. Such a run also
writes per_update's ``store_labelled``, the labelled steps each update
trained on from its episode (0 when it took none), and its learner lines
hold ``labelled`` (and, under after_find, ``found``). A PPO learner takes no
label mode. A meta-learned start's test takes after_find but not
self_imitation (contract ``labels.test_time``). Since 12-10 after_find is
the main panels' rule (plan §7 decision 3 changed). The adapter applies it
through ``label_modes.after_find_mask``, the function meta's inner loop
calls too, and ``label_mode_tranche`` copies a tranche with every run under
a label mode.

**Inputs.** The adapter builds the channels ``channel_specs`` gives for the
checkpoint's config from the driver's ``Obs``; xi comes from B18's per-arena
tables (``xi_tables``) at the env's float64 position, which is the cell the
collector reads (``xi_tables.xi_at``), and in the grid arm (B23) the grid code
comes from B23's tables (``grid_tables``) by the same rule. Configurations
with any other channel are refused (``check_supported``).

**Randomness.** Actions are drawn from ``Obs.rng`` alone
(``agenthash_adapter.sample_actions``; epsilon, if a PPO run asks for it,
draws from the same stream). Every learning update and block hook runs under
torch generators seeded from ``blake2b(LEARNER_SEED_TAG, stream, protocol
seed, what, n)`` and restored afterwards, with cuDNN's deterministic mode on,
so a seeded run repeats exactly in one process and across processes, and the
methods' own generators are seeded with the protocol seed (B10's grid,
``fixed.method_seed``).

**The fingerprint** hashes the policy's tensors, gradients and requires-grad
flags, its train/eval mode, the optimizer's state and hyperparameters, the
method's whole state (buffers, Fisher and anchors, SI's accumulators, LwF's
snapshot, numpy and torch generator states, counters; ``_state_items``), the
learner's counters and the run's spec. ``StateDigest`` hashes every tensor
outside a replay store in full at each call, on its device, with no copy; a
replay store (gigabytes in a 30 x 200 xi run) has no copy either, and an
item's digest is reused while its tensors' version counters stand, with a
rolling audit of the stored bytes behind them at each call and a full one
after each block-end evaluation (``StateDigest``'s docstring says what that
guarantees).

**The learner record** (``learner.jsonl`` in the run directory, written as
the run goes, since the directory goes read-only when the run completes).
One line per store-allowed episode: whether the weights took an update and
the learner's stats (PPO: ``ppo_update``'s, among them approx_kl, clip_frac,
move_entropy, value_loss and epochs_run; cloning: ``CloneRunner.learn``'s).
One line per evaluation batch (per episode when evaluation runs unbatched),
with the number of rows that reached the goal. Every line carries the motion
of its episodes (``_Motion``): runbook D7's wall-pinning measure with
``train_navigate``'s definitions (pin_frac per episode, pin_step_frac per
step). Each attempt's file starts with a header line naming it (Slurm job
id, host, pid, start time); a record an earlier attempt left is renamed to
``learner.jsonl.<UTC time>``, and every line is flushed as it is written. A
PPO block may not end until each of its store lines holds KL, clip fraction,
movement entropy, value loss, success and both pin shares
(``check_ppo_record``), so a PPO run without them ends failed. The store
does not read the record; the run's results are the driver's records.

    python -m analysis.paper_memory.inweights_adapter \\
        --run-id T2-iw-ewc-pre-noxi-s42@final--10x200--p3 \\
        --pretraining T2-iw-pre-noxi-s42@final --stream 42 --protocol-seed 3 \\
        --n-arenas 10 --episodes 200 --grid-config C_ewc_lam100

Run ids (§6). The model part is ``iw-<method>-<parent name>``, the method
token being the grid configuration's (``clone_token``: naive, er, clear,
derpp, ewc, si, lwf, multihead, xdg, xdgsi) or ``ppo-naive`` / ``ppo-ewc``.
A tuning id's grid point ``--gNN`` is the configuration's 0-based index in
the grid file's ``configs``, two digits; a final run names its configuration
with ``--grid-config``. The grid file is the method's: B10's cloning grid
(``inweights_methods_grid_v2.json``, ids like C_ewc_lam100) for a cloning
token, the PPO grid (``iw_ppo_grid_v1.json``, ids c00 to c12) for a PPO
token, so an id of the other grid is refused. The PPO grid's v2
(``iw_ppo_grid_v2.json``) holds v1's 13 configurations and c13, which
divides the advantages by their sd without subtracting their mean
(``PPOConfig.adv_center`` off); it was added on 12-08, after c00 to c12 ran
under v1. A c13 run names v2 with ``--grid``, and the selection reads v2.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import dataclasses
import hashlib
import inspect
import io
import json
import math
import operator
import os
import socket
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from . import contract, method_grid, paths, store, testsets
from . import protocol as P
from .label_modes import after_find_mask
from .agenthash_adapter import sample_actions
from .protocol import EVAL, STORE, Adapter, Arena, EpisodeResult, Obs

ADAPTER_VERSION = 1
LEARNER_SEED_TAG = "pm.iw.learner.v1"
MODEL = "iw"
#: The model families this driver tests: the in-weights agent's own
#: pretrainings and B17's meta-trained starts (``analysis.paper_memory.meta``
#: adds its checks and runs this driver). A run plans under contract kind
#: ``<family>-protocol``.
FAMILIES = (MODEL, "meta")

#: The run-id token of each B10 method on the plain agent.
CLONE_TOKENS = {"none": "naive", "er": "er", "clear": "clear", "derpp": "derpp",
                "online_ewc": "ewc", "si": "si", "lwf": "lwf"}
#: The PPO learners' run-id tokens and the method each runs.
PPO_TOKENS = {"ppo-naive": "none", "ppo-ewc": "online_ewc"}
#: The policy inputs this adapter builds (contract ``inputs``, every arm;
#: ``grid_code`` is the grid arm's, B23).
INPUT_CHANNELS = frozenset({"current_reward", "prev_reward", "prev_action",
                            "prev_displacement", "sensory", "encoded_state",
                            "grid_code"})
#: The grid configuration's fields a run's config records.
CONFIG_FIELDS = ("id", "family", "method", "method_args", "arch", "xdg_gating",
                 "lr", "epochs", "n_minibatches", "reset_optimizer_each_block",
                 "given_arena_id")
#: The PPO knobs a run may set (runbook §7.4), as driver flags.
PPO_FLAGS = {"lr": "--ppo-lr", "ppo_epochs": "--ppo-epochs", "clip_coef": "--ppo-clip",
             "ent_coef": "--ppo-ent", "vf_coef": "--ppo-vf",
             "n_minibatches": "--ppo-minibatches", "max_grad_norm": "--ppo-max-grad-norm",
             "target_kl": "--ppo-target-kl"}
#: Those knobs' values when no flag sets them: Agent-HaSH's run, the starting
#: point runbook §7.4 names (``agent_ckpts/navigate_embw_E4a95m2p_gseh_s42/
#: run.json``, ``config.ppo``; ``run_nav_p2.sh``). A parent's own ``ppo`` block
#: holds its pretraining's optimizer (B9 and B12: lr 3e-4, clip 0.2, 4 epochs).
AGENTHASH_PPO = {"lr": 1e-4, "ppo_epochs": 10, "clip_coef": 0.15, "ent_coef": 0.005,
                 "vf_coef": 0.5, "n_minibatches": 8, "max_grad_norm": 1.0,
                 "target_kl": 0.1}
#: The in-weights PPO grid (round 2) and the PPO knobs its configurations set.
PPO_GRID_PATH = Path(__file__).resolve().parent / "grids" / "iw_ppo_grid_v1.json"
PPO_GRID_KNOBS = ("lr", "ppo_epochs", "clip_coef", "ent_coef", "vf_coef")
#: The PPO grid's v2: v1's 13 configurations and c13, std-only advantages
#: (knob ``adv_center``). c00 to c12 ran under v1, whose file stays as it was,
#: so their runs keep its sha256; a c13 run names this file with --grid, and
#: ``select_ppo_config`` reads it by default.
PPO_GRID_V2_PATH = PPO_GRID_PATH.with_name("iw_ppo_grid_v2.json")
#: The learner record a run directory gets (``InWeightsAdapter.log``).
LEARNER_LOG = "learner.jsonl"
#: The motion summary's fields (``rollout/diagnostics.RegimeDiagnostics``).
MOTION_FIELDS = ("steps", "edge_frac", "clip_frac", "pin_frac", "pin_step_frac",
                 "cmd_mag", "realized_mag")
#: What every store line of a PPO run's learner record must hold before its
#: block may end (round 2 item 4): ppo_update's KL, clip fraction, movement
#: entropy and value loss, the episode's success, and the pin shares.
PPO_RECORD_STATS = ("approx_kl", "clip_frac", "move_entropy", "value_loss")
PPO_RECORD_MOTION = ("pin_frac", "pin_step_frac")
#: torch's intra-op threads in a run whose model computes on the CPU
#: (iw_run sets them for the run): a reduction's rounding depends on how
#: many threads split it. A CPU run repeats on hosts with the same CPU
#: capability (``torch.backends.cpu.get_cpu_capability()``), not on any
#: host: at 1 thread all 12 learners' digests differ between AVX2 and
#: AVX512 hosts (the round 2 review). The run records its host's capability
#: (``cpu_record``). GPU runs do not depend on it.
CPU_THREADS = 1


def cpu_record() -> dict:
    """The host's CPU as a CPU run's results depend on it: torch's CPU
    capability (the vector instruction set its kernels use), the intra-op
    threads now, and the machine. Written to adapter.json's record and to
    learner.jsonl's header line, not to the config: the launcher plans the
    config on another host, and the config does not say which device the
    run computes on."""
    import platform

    return {"capability": torch.backends.cpu.get_cpu_capability(),
            "threads": torch.get_num_threads(), "machine": platform.machine()}

LABEL_RULE = (
    "store-allowed episodes only: at a step taken from outside the goal radius the "
    "label is the unit vector from the agent's float position to the goal cell times "
    "lo + label_speed_frac (hi - lo); the arrival step (its action is not taken) is "
    "unlabelled; evaluation episodes are never labelled; labels enter only the loss "
    "(rollout/collector.py, teacher_mode goal)")
#: The cloning learner's label modes (B25) and their rules, as a non-oracle
#: run's spec records them (``label_rule``). The modes and their run-id
#: tokens live in ``contract`` (LABEL_MODES, LABEL_MODE_TOKENS).
LABEL_MODES = contract.LABEL_MODES
AFTER_FIND_RULE = (
    "after_find: the oracle rule's labels, with the loss masked in each arena until the "
    "agent's first arrival at the goal in a store-allowed episode of that arena. The "
    "episode of that arrival counts in full: the update after it trains on its steps "
    "taken outside the goal radius, labelled in hindsight from the positions it recorded "
    "(the arrival step has no label and ends the episode). Every later store-allowed "
    "episode in the arena is labelled, reached or not. A masked episode takes no update "
    "and reaches no method's hooks or buffers; arrivals in evaluation episodes do not "
    "count")
SELF_IMITATION_RULE = (
    "self_imitation: no teacher. In a store-allowed episode that reached the goal, the "
    "label of each step taken from outside the goal radius is the move the agent sampled "
    "there; the arrival step has no label. An episode that did not reach the goal has no "
    "labelled step, takes no update and reaches no method's hooks or buffers, so an arena "
    "takes no update until its first success there; the oracle is never consulted")
LABEL_MODE_RULES = {"after_find": AFTER_FIND_RULE, "self_imitation": SELF_IMITATION_RULE}


# ---------------------------------------------------------------------------
# What a configuration must be
# ---------------------------------------------------------------------------

def _train_cfg(train_config):
    """A TrainConfig from a config mapping (a copy; defaults filled)."""
    from hopfield_nav.evaluation.checkpoint_io import cfg_from_checkpoint
    if dataclasses.is_dataclass(train_config):
        return copy.deepcopy(train_config)
    return cfg_from_checkpoint(copy.deepcopy(dict(train_config)))


def check_supported(cfg) -> None:
    """Refuse a checkpoint config this adapter does not run exactly: anything
    but an in-weights agent (``check_inweights_cfg``), movement other than
    continuous, a recurrent state of more than one tensor, an input channel
    outside ``INPUT_CHANNELS``, or a training-only input dropout."""
    from hopfield_nav.policy import channels
    from hopfield_nav.training.clone_methods import check_inweights_cfg

    check_inweights_cfg(cfg)
    problems = []
    a = cfg.agent
    if a.movement_mode != "continuous":
        problems.append(f"movement_mode {a.movement_mode!r}")
    if getattr(a, "rnn_cell", "gru") not in ("rnn", "gru"):
        problems.append(f"rnn_cell {a.rnn_cell!r} (the state is one tensor)")
    try:
        names = {s.name for s in channels.channel_specs(a, 1, cfg.env.observation_size)}
    except ValueError as exc:
        names = set()
        problems.append(f"input channels: {exc}")
    extra = sorted(names - INPUT_CHANNELS)
    if extra:
        problems.append(f"input channels {extra}")
    if getattr(a, "input_grid_code", False) and not getattr(a, "grid_code_unit_var",
                                                            False):
        # B23: the grid arm reads the code at unit variance (contract arm grid)
        problems.append("input_grid_code without grid_code_unit_var (the grid arm "
                        "reads the grid code at unit variance)")
    drops = {"obs_dropout": getattr(cfg, "obs_dropout", 0.0),
             "hopfield.place_dropout": getattr(cfg.hopfield, "place_dropout", 0.0),
             "hopfield.heading_dropout": getattr(cfg.hopfield, "heading_dropout", 0.0)}
    for k, v in drops.items():
        if float(v or 0.0) > 0:
            problems.append(f"{k} {v} (a training-only input dropout)")
    if problems:
        raise ValueError("the in-weights adapter does not implement: " + "; ".join(problems))


def _arm_of(cfg) -> str:
    """noxi, xi or (B23) grid, from the config's inputs. A config with both
    xi and the grid code is no arm of this model and reads as ``xi+grid``,
    which no run id names."""
    xi = bool(cfg.agent.input_encoded_state)
    grid = bool(getattr(cfg.agent, "input_grid_code", False))
    if xi and grid:
        return "xi+grid"
    return "xi" if xi else ("grid" if grid else "noxi")


def clone_token(config: dict) -> str:
    """The run-id token of a grid configuration."""
    arch, method = config["arch"], config["method"]
    if arch == "multihead":
        if method != "none":
            raise P.ProtocolError(f"{config['id']}: multihead with method {method!r}")
        return "multihead"
    if arch == "xdg":
        return "xdg" if method == "none" else "xdg" + CLONE_TOKENS[method]
    if arch != "rnn" or method not in CLONE_TOKENS:
        raise P.ProtocolError(f"{config['id']}: no token for arch {arch!r}, method "
                              f"{method!r}")
    return CLONE_TOKENS[method]


def _labels(tc) -> dict:
    lo = float(tc.env.min_action_norm or 0.0)
    hi = float(tc.env.max_action_norm or 1.0)
    frac = float(getattr(tc, "label_speed_frac", 0.9))
    return {"rule": LABEL_RULE, "teacher_mode": "goal", "speed_frac": frac,
            "lo": lo, "hi": hi, "speed": lo + frac * (hi - lo)}


def _shaping(tc) -> dict:
    """The shaped reward's terms, from the parent's config (contract
    ``ppo_returns``). Settings the collector has and this adapter does not
    reproduce are refused."""
    h = tc.hopfield
    bad = []
    if getattr(h, "persistence_realized", False):
        bad.append("hopfield.persistence_realized")
    if int(getattr(h, "revisit_anneal_updates", 0) or 0):
        bad.append("hopfield.revisit_anneal_updates")
    if float(h.store_cost or 0) or float(h.store_bonus or 0):
        bad.append("hopfield.store_cost / store_bonus")
    if getattr(tc, "novelty_anneal", False):
        bad.append("novelty_anneal")
    if getattr(tc, "explore_steps", None) is not None:
        bad.append("explore_steps")
    if bad:
        raise P.ProtocolError(f"the PPO learner does not reproduce {bad}")
    return {"novelty_reward": float(h.novelty_reward),
            "novelty_scale_remaining": bool(h.novelty_scale_remaining),
            "novelty_scale_cap": float(h.novelty_scale_cap),
            "revisit_penalty": float(h.revisit_penalty),
            "wall_penalty": float(h.wall_penalty),
            "persistence_bonus": float(h.persistence_bonus),
            "persistence_one_sided": bool(getattr(h, "persistence_one_sided", False)),
            "base": "the env's reward at the step (goal reward at the goal, minus the "
                    "time penalty elsewhere); no shaping on the arrival step",
            "gamma": float(tc.ppo.gamma), "gae_lambda": float(tc.ppo.gae_lambda)}


# ---------------------------------------------------------------------------
# The learner a run uses (a static spec, the run's config records it)
# ---------------------------------------------------------------------------

def _grid_index(token: str, n: int) -> int:
    if not (token.isdigit() and len(token) == 2):
        raise P.ProtocolError(f"grid point --g{token}: two digits, the configuration's "
                              "0-based index in the grid file")
    idx = int(token)
    if idx >= n:
        raise P.ProtocolError(f"grid point --g{token}: the grid holds {n} configurations")
    return idx


def _clone_spec(token: str, opts, rid, protocol_seed: int, n_arenas: int) -> dict:
    from hopfield_nav.continual.policy_io import SPEED_WEIGHT

    grid = method_grid.load(Path(opts.grid) if opts.grid else method_grid.GRID_PATH)
    configs = grid["configs"]
    if rid.grid is not None:
        idx = _grid_index(rid.grid, len(configs))
        if opts.grid_config is not None and opts.grid_config != configs[idx]["id"]:
            raise P.ProtocolError(f"--grid-config {opts.grid_config}, but --g{rid.grid} "
                                  f"is {configs[idx]['id']}")
    else:
        if opts.grid_config is None:
            raise P.ProtocolError("a cloning run names its grid configuration: "
                                  "--grid-config ID (or a tuning id's --gNN)")
        hits = [i for i, c in enumerate(configs) if c["id"] == opts.grid_config]
        if len(hits) != 1:
            raise P.ProtocolError(f"--grid-config {opts.grid_config}: {len(hits)} "
                                  f"configurations of {grid['name']} have that id")
        idx = hits[0]
    config = configs[idx]
    if not config["ported"]:
        raise P.ProtocolError(f"{config['id']} is not ported: {config.get('why')}")
    want = clone_token(config)
    if token != want:
        raise P.ProtocolError(f"the run id's method {token!r}, but {config['id']} is "
                              f"{want!r}")
    for flag, v in vars(opts).items():
        if flag.startswith("ppo_") and v is not None:
            raise P.ProtocolError(f"--{flag.replace('_', '-')} is a PPO knob; this is a "
                                  "cloning run")
    if opts.method_args or opts.epsilon or opts.epsilon_anneal or opts.freeze_spread \
            is not None or opts.init_log_kappa is not None:
        raise P.ProtocolError("--method-args, --epsilon, --epsilon-anneal, "
                              "--freeze-spread and --init-log-kappa are PPO knobs; a "
                              "cloning run takes its method from the grid")
    return {"learner": "cloning", "method_token": token,
            "grid": method_grid.grid_record(grid, config["id"]), "grid_point": idx,
            "config": {k: config.get(k) for k in CONFIG_FIELDS},
            "max_grad_norm": float(grid["fixed"]["max_grad_norm"]),
            "speed_weight": float(SPEED_WEIGHT), "method_seed": int(protocol_seed),
            "n_tasks": int(n_arenas),
            "update": "training.clone_methods.CloneRunner.learn after each store-allowed "
                      "episode with a labelled step; none after an episode without one"}


def _grid_file(path: str | os.PathLike) -> Path:
    """A grid file's path. A relative one is from the repository root, the
    form a run records (``ppo_grid_record``)."""
    p = Path(path)
    return p if p.is_absolute() else method_grid.REPO / p


def load_ppo_grid(path: str | os.PathLike | None = None) -> dict:
    """The in-weights PPO grid (``grids/iw_ppo_grid_v1.json`` by default),
    checked: its configs must be ``ppo_grid.ofat`` of its axes, as B16's
    grid is. A grid that names a base in ``extends`` (v2 extends v1) must
    also pass ``_extension_problems``."""
    from .ppo_grid import ofat

    path = _grid_file(path) if path is not None else PPO_GRID_PATH
    grid = json.loads(path.read_text())
    grid["_path"] = str(path.resolve())
    if grid.get("configs") != ofat(grid["axes"]):
        raise P.ProtocolError(f"{path}: its configs are not the one-at-a-time expansion "
                              "of its axes")
    if "extends" in grid:
        problems = _extension_problems(grid)
        if problems:
            raise P.ProtocolError(f"{path}: " + "; ".join(problems))
    return grid


def _extension_problems(grid: dict) -> list[str]:
    """How a grid breaks the rule for extending its base (``extends``: the
    base's file and sha256). The base file must still have that sha256, and
    the grid must start with the base's axes and hold its held knobs and
    selection numbers unchanged. Its configurations are then the base's, at
    the same index and id, each with the added knobs at their centers,
    followed by the new ones. A base configuration run under the base file
    is then the same learner as under the grid, and the grid's selection
    can take its scores."""
    ext = grid["extends"]
    base_path = _grid_file(ext["file"])
    if method_grid.file_sha256(base_path) != ext["sha256"]:
        return [f"its base {ext['file']} no longer has the sha256 it extends "
                f"({ext['sha256']})"]
    base = load_ppo_grid(base_path)
    out = []
    n = len(base["axes"])
    if grid["axes"][:n] != base["axes"]:
        out.append(f"its first {n} axes are not {base['name']}'s")
    if grid["held"] != base["held"]:
        out.append(f"its held knobs are not {base['name']}'s")
    for k in ("usable_p", "fallback_margin"):
        if grid["selection"][k] != base["selection"][k]:
            out.append(f"its selection's {k} is not {base['name']}'s")
    return out


#: Runbook 4.2 step 2: the current-arena success a configuration needs.
SELECT_USABLE_P = 0.5
#: FOR JACK AT R3: when no configuration reaches SELECT_USABLE_P, those
#: within this much of the highest current-arena success tie.
SELECT_FALLBACK_MARGIN = 0.02
_SELECT_EPS = 1e-9


def select_config(scores: dict, *, center: str | None = None,
                  usable_p: float = SELECT_USABLE_P,
                  margin: float = SELECT_FALLBACK_MARGIN) -> tuple[str, str]:
    """The tuning selection over ``scores`` ({config id: {"p": current-arena
    success, "retention": mean retention on the earlier arenas}}, each
    averaged over schedules and tuning seeds), and which rule chose:
    ``("<id>", "step2")`` or ``("<id>", "fallback")``.

    Step 2 (runbook 4.2): among configurations with p at least ``usable_p``,
    the best retention. The fallback (FOR JACK AT R3), when none reaches
    ``usable_p``: the configurations within ``margin`` of the highest p, and
    among them the best retention. Either way, retention ties (exact) go to
    ``center`` if it is among them, then to the lowest id as a string. The
    same rule serves the cloning grid (no center) and the PPO grid
    (``select_ppo_config``)."""
    if not scores:
        raise P.ProtocolError("nothing to select from")
    for i, sc in scores.items():
        for k in ("p", "retention"):
            v = sc.get(k) if isinstance(sc, dict) else None
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                raise P.ProtocolError(f"configuration {i}: {k} = {v!r} is not a finite number")
    pool = [i for i in scores if scores[i]["p"] >= usable_p]
    rule = "step2"
    if not pool:
        top = max(sc["p"] for sc in scores.values())
        pool = [i for i in scores if scores[i]["p"] >= top - margin - _SELECT_EPS]
        rule = "fallback"
    best = max(scores[i]["retention"] for i in pool)
    tied = sorted(i for i in pool if scores[i]["retention"] == best)
    return (center if center in tied else tied[0]), rule


def select_ppo_config(scores: dict, grid: dict | None = None) -> tuple[str, str]:
    """``select_config`` with the PPO grid's registered selection: its
    usable_p, its fallback_margin and its center (``configs[0]``). The grid
    is v2 by default (``PPO_GRID_V2_PATH``), so c13 competes with c00 to c12.
    v2 holds v1's selection and center, so without a c13 score it selects
    what v1 selects."""
    grid = load_ppo_grid(PPO_GRID_V2_PATH) if grid is None else grid
    sel = grid["selection"]
    known = {c["id"] for c in grid["configs"]}
    unknown = sorted(set(scores) - known)
    if unknown:
        raise P.ProtocolError(f"scores for configurations the grid does not hold: {unknown}")
    return select_config(scores, center=grid["configs"][0]["id"],
                         usable_p=float(sel["usable_p"]),
                         margin=float(sel["fallback_margin"]))


def ppo_grid_record(grid: dict, config_id: str) -> dict:
    """What a PPO run records about its grid: name, version, file, sha256 and
    the configuration id (``method_grid.grid_record``'s fields)."""
    path = Path(grid["_path"])
    return {"name": grid["name"], "version": int(grid["version"]),
            "file": (str(path.relative_to(method_grid.REPO))
                     if path.is_relative_to(method_grid.REPO) else str(path)),
            "sha256": method_grid.file_sha256(path), "config_id": config_id}


def _pick(configs: list, rid, opts, name: str) -> int:
    """The configuration a run names: a tuning id's --gNN (its index), or
    ``--grid-config`` (its id); both must agree when both are given."""
    if rid.grid is not None:
        idx = _grid_index(rid.grid, len(configs))
        if opts.grid_config is not None and opts.grid_config != configs[idx]["id"]:
            raise P.ProtocolError(f"--grid-config {opts.grid_config}, but --g{rid.grid} "
                                  f"is {configs[idx]['id']}")
        return idx
    hits = [i for i, c in enumerate(configs) if c["id"] == opts.grid_config]
    if len(hits) != 1:
        raise P.ProtocolError(f"--grid-config {opts.grid_config}: {len(hits)} "
                              f"configurations of {name} have that id")
    return hits[0]


def _ppo_spec(token: str, opts, rid, tc, protocol_seed: int) -> dict:
    from hopfield_nav.continual.base import build_method, parse_method_args

    if not tc.freeze_store:
        raise P.ProtocolError("freeze_store is off in the parent's config; Agent-HaSH's "
                              "PPO update ran with the store head frozen")
    method = PPO_TOKENS[token]
    ppo = {**dataclasses.asdict(tc.ppo), **AGENTHASH_PPO, "lr_warmup_updates": 0}
    knob_flags = [flag for flag in PPO_FLAGS.values()
                  if getattr(opts, flag[2:].replace("-", "_")) is not None]
    named = rid.grid is not None or opts.grid_config is not None
    grid_rec = idx = None
    if named:
        grid = load_ppo_grid(opts.grid)
        idx = _pick(grid["configs"], rid, opts, grid["name"])
        c = grid["configs"][idx]
        given = knob_flags + [f for f, v in (
            ("--method-args", opts.method_args), ("--epsilon", opts.epsilon),
            ("--epsilon-anneal", opts.epsilon_anneal),
            ("--init-log-kappa", opts.init_log_kappa),
            ("--freeze-spread", opts.freeze_spread)) if v is not None]
        if given:
            raise P.ProtocolError(f"{' '.join(given)}: a run of {grid['name']} takes its "
                                  f"knobs from its configuration ({c['id']})")
        held = {k: h["value"] for k, h in grid["held"].items()}
        v = c["values"]
        ppo.update({k: v[k] for k in PPO_GRID_KNOBS})
        ppo.update({k: held[k] for k in ("n_minibatches", "max_grad_norm", "target_kl",
                                         "lr_warmup_updates", "adv_norm_real_steps")})
        if "adv_center" in v:                       # v2's knob; v1 keeps the default
            ppo["adv_center"] = bool(v["adv_center"])
        init_log_kappa, eps = v["init_log_kappa"], float(v["epsilon"])
        anneal = int(held["epsilon_anneal_episodes"]) if eps > 0 else 0
        args = dict(held["ppo_ewc_method_args"]) if method != "none" else {}
        grid_rec = ppo_grid_record(grid, c["id"])
    else:
        if rid.kind not in store.NONPAPER_KINDS:
            raise P.ProtocolError("a PPO run names its configuration of the PPO grid: a "
                                  "tuning id's --gNN or --grid-config cNN")
        if opts.grid is not None:
            raise P.ProtocolError("--grid names a grid file; name the configuration too "
                                  "(--grid-config)")
        for field, flag in PPO_FLAGS.items():
            val = getattr(opts, flag[2:].replace("-", "_"))
            if val is not None:
                ppo[field] = val
        init_log_kappa = opts.init_log_kappa
        eps = float(opts.epsilon or 0.0)
        anneal = int(opts.epsilon_anneal or 0)
        args = parse_method_args(opts.method_args)
        if method == "none" and args:
            raise P.ProtocolError("--method-args for ppo-naive")
    # PPOConfig.adv_center came after runs were planned. The spec records it
    # only when off, so a configuration that keeps the default records the
    # spec it recorded before the field existed (store.ADDED_CONFIG_FIELDS
    # applies to a TrainConfig's own keys, not to learner_config).
    if not bool(ppo.pop("adv_center", True)):
        ppo["adv_center"] = False
    if ppo.get("adaptive_kl") is not None:
        raise P.ProtocolError("ppo.adaptive_kl is a trainer schedule this learner does "
                              "not run")
    # train_navigate warms the lr up over lr_warmup_updates; ppo_update does
    # not, and Agent-HaSH's run had none (run.json ppo.lr_warmup_updates 0),
    # so the learner runs a constant lr and the spec says 0.
    if int(ppo.get("lr_warmup_updates") or 0) != 0:
        raise P.ProtocolError("ppo.lr_warmup_updates is a trainer schedule this learner "
                              "does not run")
    if not 0.0 <= eps <= 1.0:
        raise P.ProtocolError(f"epsilon {eps}")
    # train_navigate's meaning of freeze_log_std: the spread's global
    # parameters stop learning; a state-dependent spread head always learns.
    freeze_spread = bool(tc.agent.freeze_log_std)
    if opts.freeze_spread is not None:
        if tc.agent.state_dependent_std:
            raise P.ProtocolError("--freeze-spread does nothing here: the parent's spread "
                                  "is a head of the state (state_dependent_std), which "
                                  "freeze_log_std leaves learning in train_navigate too")
        freeze_spread = bool(opts.freeze_spread)
    typed = {}
    if method != "none":
        m = build_method(method, seed=int(protocol_seed), speed_weight=1.0, **args)
        names = [n for n in inspect.signature(type(m).__init__).parameters
                 if n not in ("self", "seed", "speed_weight")]
        typed = {n: getattr(m, n) for n in names}
    return {"learner": "ppo", "method_token": token, "method": method,
            "method_args": typed, "method_seed": int(protocol_seed), "speed_weight": 1.0,
            "ppo": ppo, "freeze_store": True, "freeze_spread": freeze_spread,
            "init_log_kappa": None if init_log_kappa is None else float(init_log_kappa),
            "epsilon": eps, "epsilon_anneal_episodes": anneal,
            "shaping": _shaping(tc), "grid": grid_rec, "grid_point": idx,
            "update": "updates.ppo.ppo_update on the store-allowed episode as one "
                      "trajectory, Adam over the trainable parameters with fresh moments "
                      "and a constant lr; EWC's penalty at every gradient step"}


def learner_spec(run_id: str, train_config, *, protocol_seed: int, n_arenas: int,
                 driver_args=(), parent_name: tuple[str, ...] | None = None) -> dict:
    """The learner ``run_id`` asks for, as the run's config records it.

    The method token is the run id's model part between ``iw-`` and the
    parent's name (``parent_name``, the parent training's model part after
    its family, as ``iw-pre`` gives ``("pre",)``)."""
    rid = store.parse_run_id(run_id)
    opts = _driver_opts(driver_args)
    parts = rid.model.split("-")
    if parts[0] not in FAMILIES:
        raise P.ProtocolError(f"{run_id}: this driver runs the in-weights agent, not "
                              f"{parts[0]!r}")
    name = list(parent_name) if parent_name is not None else []
    if name and parts[-len(name):] != name:
        raise P.ProtocolError(f"{run_id}: the model part {rid.model!r} must end in the "
                              f"parent's name -{'-'.join(name)}")
    token = "-".join(parts[1:len(parts) - len(name)])
    if not token:
        raise P.ProtocolError(f"{run_id}: the model part {rid.model!r} names no method")
    tc = _train_cfg(train_config)
    check_supported(tc)
    if _arm_of(tc) != rid.arm:
        raise P.ProtocolError(f"{run_id}: the arm is {rid.arm}, but the parent's "
                              f"config is the {_arm_of(tc)} arm")
    # B25: a label-mode token after the method (er-af, er-sil) picks the
    # cloning learner's label mode; without one the mode is oracle, and the
    # spec is built exactly as before B25.
    method, mode = contract.split_label_mode(token)
    if method in PPO_TOKENS:
        if mode != "oracle":
            raise P.ProtocolError(f"{run_id}: the method {token!r} gives the PPO learner "
                                  f"label mode {mode!r}; PPO takes no labels")
        spec = _ppo_spec(method, opts, rid, tc, protocol_seed)
        spec["labels"] = None
    elif mode == "oracle":
        spec = _clone_spec(method, opts, rid, protocol_seed, n_arenas)
        spec["labels"] = _labels(tc)
    else:
        kind = f"{parts[0]}-protocol"
        allowed = contract.load()["labels"]["test_time"]["modes"].get(kind, ["oracle"])
        if mode not in allowed:
            raise P.ProtocolError(f"{run_id}: label mode {mode!r} is not one a {kind} run "
                                  f"takes ({', '.join(allowed)}; contract labels.test_time)")
        spec = _clone_spec(method, opts, rid, protocol_seed, n_arenas)
        spec["method_token"] = token
        spec["label_mode"] = mode
        spec["label_rule"] = LABEL_MODE_RULES[mode]
        spec["labels"] = _labels(tc) if mode == "after_find" else None
    spec["arm"] = rid.arm
    return spec


def describe_model(train_config, checkpoint, spec: dict) -> dict:
    """What ``InWeightsAdapter.describe()`` gives for a checkpoint whose config
    is ``train_config``, run with ``spec``: built without the weights, so the
    launcher can plan the run. ``config_keys`` go to the config's top level."""
    from hopfield_nav.policy import channels

    tc = _train_cfg(train_config)
    check_supported(tc)
    if _arm_of(tc) != spec["arm"]:
        raise P.ProtocolError(f"the spec is the {spec['arm']} arm, the config the "
                              f"{_arm_of(tc)} arm")
    xi = spec["arm"] == "xi"
    # B23: the grid arm names its tables; the other arms' records are as they
    # were before the key existed.
    grid = ({"grid_source": "grid_tables (B23) at the env's float64 position"}
            if spec["arm"] == "grid" else {})
    return {"name": InWeightsAdapter.name, "version": ADAPTER_VERSION,
            "checkpoint": str(checkpoint),
            "inputs": [s.name for s in channels.channel_specs(
                tc.agent, 1, tc.env.observation_size)],
            "xi_source": ("xi_tables (B18) at the env's float64 position" if xi
                          else None),
            **grid,
            "state": "the controller's state resets to zeros at every episode",
            "sampling": "numpy Generator.vonmises / .beta per episode stream",
            "learner_rng": (f"torch generators seeded per update and block hook from "
                            f"blake2b({LEARNER_SEED_TAG!r}, stream, protocol seed, what, "
                            "n), cuDNN deterministic; method generators seeded with the "
                            "protocol seed"),
            "evaluation": "never learns; the fingerprint covers weights, grads, "
                          "optimizer, method state and learner counters",
            "cpu_threads": CPU_THREADS,
            "config_keys": {"learner": spec["learner"], "method": spec["method_token"],
                            "grid_point": spec["grid_point"], "arm": spec["arm"],
                            "learner_config": spec}}


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------

class InWeightsModel:
    """A loaded in-weights checkpoint: its config and the agent as loaded.

    Learners train copies, so one model serves several runs in a process,
    each starting from the checkpoint's weights."""

    def __init__(self, *, cfg, agent, device, raw_config=None, checkpoint="",
                 embed_dim: int | None = None, checkpoint_sha256: str | None = None):
        check_supported(cfg)
        self.cfg = cfg
        self.agent = agent.eval()
        self.device = torch.device(device)
        self.raw_config = raw_config
        self.checkpoint = str(checkpoint)
        # The sha256 of the bytes the weights came from (``load`` sets it).
        # iw_run checks it against the parent's record and passes it to
        # protocol.execute as ``loaded_sha256``, which ends the run with cause
        # parent_changed if the file was written again after the load.
        self.checkpoint_sha256 = checkpoint_sha256
        if embed_dim is None:
            embed_dim = (int(cfg.agent.encoded_state_dim or 0)
                         if cfg.agent.input_encoded_state else 0)
        self.embed_dim = int(embed_dim)

    @classmethod
    def load(cls, checkpoint, device: str = "cuda") -> "InWeightsModel":
        """The checkpoint through ``load_inweights_agent`` (its own config
        and nothing else). The file is read once, and ``checkpoint_sha256``
        is the sha256 of exactly the bytes the weights came from."""
        from hopfield_nav.training.clone_methods import load_inweights_agent

        dev = torch.device(device if str(device) == "cpu" or torch.cuda.is_available()
                           else "cpu")
        data = Path(checkpoint).read_bytes()
        cfg, agent, ck = load_inweights_agent(io.BytesIO(data), dev)
        return cls(cfg=cfg, agent=agent, device=dev, raw_config=ck["config"],
                   checkpoint=checkpoint, checkpoint_sha256=hashlib.sha256(data).hexdigest())


# ---------------------------------------------------------------------------
# Randomness and the fingerprint
# ---------------------------------------------------------------------------

def derived_seed(*parts) -> int:
    payload = "\x1f".join(str(p) for p in (LEARNER_SEED_TAG,) + parts).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "big") >> 1


@contextlib.contextmanager
def seeded_torch(seed: int, device: torch.device):
    """Torch's CPU generator and ``device``'s CUDA generator seeded with
    ``seed``, cuDNN deterministic, all restored afterwards (every CUDA
    device's state is forked once CUDA is up)."""
    devices = (list(range(torch.cuda.device_count()))
               if torch.cuda.is_available() and torch.cuda.is_initialized() else [])
    old = torch.backends.cudnn.deterministic
    with torch.random.fork_rng(devices=devices):
        torch.default_generator.manual_seed(int(seed))
        if device.type == "cuda":
            with torch.cuda.device(device):
                torch.cuda.manual_seed(int(seed))
        torch.backends.cudnn.deterministic = True
        try:
            yield
        finally:
            torch.backends.cudnn.deterministic = old


def _u8(t: torch.Tensor) -> torch.Tensor:
    return t.detach().contiguous().reshape(-1).view(torch.uint8)


def _bytes_digest(t: torch.Tensor) -> str:
    """sha256 of a tensor's bytes (SHA-NI makes it about twice blake2b's speed)."""
    return hashlib.sha256(_u8(t).cpu().numpy()).hexdigest()


_M32 = 0xFFFFFFFF
#: Words per batch of ``_word_hashes`` (int64 temporaries of 32 MB each).
_WORD_BATCH = 2**22


def _mul32(x: torch.Tensor, c: int) -> torch.Tensor:
    """(x * c) mod 2**32 for int64 x in [0, 2**32), exact: no product
    reaches 2**49, so nothing overflows int64."""
    return (x * (c & 0xFFFF) + (((x * (c >> 16)) & 0xFFFF) << 16)) & _M32


def _lowbias32(x: torch.Tensor) -> torch.Tensor:
    """A bijection of 32-bit words (C. Wellons's lowbias32), on int64."""
    x = x ^ (x >> 16)
    x = _mul32(x, 0x7FEB352D)
    x = x ^ (x >> 15)
    x = _mul32(x, 0x846CA68B)
    return x ^ (x >> 16)


def _word_hashes(tensors: list) -> list:
    """A 128-bit hash of each tensor's bytes, computed on the tensors' own
    device (all of ``tensors`` share one) in a few batched integer ops.

    The bytes, zero-padded to whole 32-bit words, are XORed with a mix of
    each word's position in its tensor, passed through ``_lowbias32``, and
    summed, twice with different position mixes. Integer sums are exact and
    do not depend on order, so the result is the same on any device and in
    any process. A change confined to one word always changes both sums
    (the mix is a bijection); it is not a cryptographic hash, which an
    accidental write does not need. StateDigest uses it for GPU tensors: on
    the CPU its int64 passes cost more than sha256."""
    out: list = []
    i = 0
    while i < len(tensors):
        group, words = [], 0
        while i < len(tensors) and (not group or words < _WORD_BATCH):
            u = _u8(tensors[i])
            group.append(u)
            words += (u.numel() + 3) // 4
            i += 1
        dev = group[0].device
        lens = [u.numel() for u in group]
        counts = [(n + 3) // 4 for n in lens]
        flat = torch.cat([torch.nn.functional.pad(u, (0, (-n) % 4)) if n % 4 else u
                          for u, n in zip(group, lens)])
        w = flat.view(torch.int32).to(torch.int64) & _M32
        c = torch.tensor(counts, device=dev, dtype=torch.int64)
        seg = torch.repeat_interleave(torch.arange(len(group), device=dev), c)
        pos = torch.arange(w.numel(), device=dev) - (torch.cumsum(c, 0) - c)[seg]
        x1 = _lowbias32(w ^ ((pos * 0x9E3779B1) & _M32))
        x2 = _lowbias32(w ^ ((pos * 0x85EBCA77) & _M32) ^ 0x5BD1E995)
        # Each tensor's sums, from running sums over the batch (exact in int64:
        # 2**31 words of under 2**32 each would be needed to overflow).
        ends = torch.cumsum(c, 0)
        zero = torch.zeros(1, device=dev, dtype=torch.int64)
        cs = [torch.cat([zero, torch.cumsum(x, 0)]) for x in (x1, x2)]
        sums = torch.stack([x[ends] - x[ends - c] for x in cs], 1).tolist()
        out += [f"{n}:{a:016x}{b:016x}" for n, (a, b) in zip(lens, sums)]
    return out


#: A list, tuple or deque this long or longer is a store (a replay buffer,
#: DER++'s targets, a Fisher reservoir): StateDigest hashes it item by item
#: and keeps no copy of it.
STORE_MIN = 16
#: Bytes of stored items StateDigest hashes again at each call, in turn, to
#: check that no stored byte changed behind its tensor's version counter.
#: An item counts as at least AUDIT_ITEM_FLOOR bytes, for its fixed cost.
AUDIT_BYTES = 2**20
AUDIT_ITEM_FLOOR = 2**14
_SCALARS = (bool, int, float, str)


class _Store:
    """A long sequence in the learner state (``_state_items`` marks it),
    which StateDigest hashes item by item."""

    __slots__ = ("seq",)

    def __init__(self, seq):
        self.seq = seq


class StateDigestAudit(RuntimeError):
    """A stored item's bytes changed while its tensors kept their version
    counters: something wrote to it through ``.data`` or a numpy view."""


_NOT_FLAT = (torch.nn.Module, np.random.RandomState, np.random.Generator)


def _item_parts(item):
    """``(keys, values)`` of a stored item that may be flat, or None.

    A flat item is a tensor, or a tuple, list or plain object whose values
    are tensors, None or plain scalars (``CloneBatch``, a DER++ target)."""
    if isinstance(item, torch.Tensor):
        return None, (item,)
    t = type(item)
    if t is tuple:
        return None, item
    if t is list:
        return None, tuple(item)
    d = getattr(item, "__dict__", None)
    if d is None or isinstance(item, _NOT_FLAT):
        return None
    return tuple(d), tuple(d.values())


def flatten_rnns(module: torch.nn.Module) -> int:
    """``flatten_parameters()`` on every recurrent module ``module`` holds
    (a wrapper's base included); returns how many. A deep copy leaves an
    RNN's weights in separate tensors, and cuDNN then copies them into one
    chunk at every forward pass (its "not part of single contiguous chunk"
    warning). Flattening moves them into one chunk once; the values do not
    change, so the outputs are the same bit for bit. On the CPU it does
    nothing."""
    rnns = [m for m in module.modules() if isinstance(m, torch.nn.RNNBase)]
    for m in rnns:
        m.flatten_parameters()
    return len(rnns)


def _versions(tensors) -> list:
    return [t._version for t in tensors]


class StateDigest:
    """A digest of named tensors, stores and a repr of scalars that always
    equals a fresh StateDigest's on the same state.

    A tensor outside a store (weights, gradients, optimizer moments, method
    statistics: bytes in proportion to the parameters) is hashed in full at
    every call with no copy kept: on the GPU where it lives
    (``_word_hashes``, one sync), on the CPU by sha256.

    A store (``_Store``: replay buffers and the like, whose bytes grow with
    the run to gigabytes in the xi arm) has no copy. It is hashed item by
    item, and an item's digest is reused while the item, its tensors and
    their version counters are the ones of the last call: every in-place
    write through torch bumps a tensor's counter. A write that bypasses the
    counter (through ``.data`` or a numpy view) would pass that gate, so each
    call also rehashes ``audit_bytes`` of stored items in turn, and
    ``audit_all`` rehashes every held item; both raise ``StateDigestAudit``
    when an item no longer matches its digest. No learner code writes a
    stored tensor at all (B11 build notes).

    What is guaranteed, then: any change to a tensor outside a store, by
    any route, and any torch write, replacement, insertion or removal in a
    store, changes the next call's digest. A counter-bypassing write to a
    stored item is caught by the next ``audit_all`` (the adapter runs one at
    each block end), unless a torch write to the same item comes first and
    makes the item's bytes its digest again."""

    def __init__(self, audit_bytes: int | None = None):
        self._items: dict[int, tuple] = {}
        self._audit_at = 0
        self.audit_bytes = AUDIT_BYTES if audit_bytes is None else int(audit_bytes)

    def __call__(self, named, scalars) -> str:
        by_device: dict = {}
        for j, (_, t) in enumerate(named):
            if t is not None and not isinstance(t, _Store):
                by_device.setdefault(t.device, []).append(j)
        hashes = {}
        for dev, idx in by_device.items():
            group = [named[j][1] for j in idx]
            hashes.update(zip(idx, _word_hashes(group) if dev.type == "cuda"
                              else [_bytes_digest(t) for t in group]))
        h = hashlib.blake2b(digest_size=32)
        h.update(repr(scalars).encode())
        items: dict = {}
        for j, (name, t) in enumerate(named):
            if t is None:
                h.update(f"{name}=None;".encode())
            elif isinstance(t, _Store):
                self._store(h, name, t.seq, items)
            else:
                h.update(f"{name}|{t.dtype}|{tuple(t.shape)}|{hashes[j]};".encode())
        self._items = items
        self._audit()
        return h.hexdigest()

    def _store(self, h, name: str, seq, items: dict) -> None:
        """A store's items in order. An item's cache entry is ``(item, keys,
        values, tensors, versions, digest, nbytes)``; it is reused while the
        item is the same object with the same keys, the same value objects
        and the same version counters. The entry keeps the values alive, so
        no new tensor can take an old one's id."""
        h.update(f"{name}|store|{len(seq)};".encode())
        if all(x is None or type(x) in _SCALARS for x in seq):
            h.update(("scalars" + repr([(type(x).__name__, x) for x in seq])).encode())
            return
        prev, is_ = self._items, operator.is_
        for item in seq:
            parts = _item_parts(item)
            if parts is None:
                h.update(self._item_digest(item, items)[0])
                continue
            keys, vals = parts
            key = id(item)
            old = items.get(key) or prev.get(key)
            if (old is None or old[0] is not item or old[1] != keys
                    or len(old[2]) != len(vals) or not all(map(is_, old[2], vals))
                    or _versions(old[3]) != old[4]):
                old = self._entry(item, keys, vals, items)
                if old is None:
                    h.update(self._item_digest(item, items)[0])
                    continue
            items[key] = old
            h.update(old[5])

    def _entry(self, item, keys, vals, items: dict):
        """A flat item's cache entry, or None if it is not flat or holds an
        inference tensor (which keeps no version counter)."""
        tensors = []
        for v in vals:
            if isinstance(v, torch.Tensor):
                tensors.append(v)
            elif not (v is None or type(v) in _SCALARS):
                return None
        try:
            versions = _versions(tensors)
        except RuntimeError:
            return None
        d, nbytes = self._item_digest(item, items)
        return (item, keys, vals, tensors, versions, d, nbytes)

    def _item_digest(self, item, items: dict) -> tuple[bytes, int]:
        """An item's digest from all its bytes, and their number."""
        named, scalars = [], []
        _state_items(item, "", named, scalars, {})
        h = hashlib.blake2b(digest_size=32)
        h.update(repr(scalars).encode())
        nbytes = 0
        for name, t in named:
            if t is None:
                h.update(f"{name}=None;".encode())
            elif isinstance(t, _Store):
                self._store(h, name, t.seq, items)
            else:
                h.update(f"{name}|{t.dtype}|{tuple(t.shape)}|{_bytes_digest(t)};".encode())
                nbytes += t.numel() * t.element_size()
        return h.digest(), nbytes

    def _check(self, entry) -> int:
        """Rehash one held item; raise StateDigestAudit if it no longer
        matches its digest. Returns its bytes."""
        item, d, nbytes = entry[0], entry[5], entry[6]
        if self._item_digest(item, {})[0] != d:
            raise StateDigestAudit(
                f"a stored {type(item).__name__}'s bytes changed while its "
                "tensors' version counters did not: something wrote to it "
                "through .data or a numpy view")
        return nbytes

    def _audit(self) -> None:
        entries = list(self._items.values())
        if not entries or self.audit_bytes <= 0:
            return
        i, spent = self._audit_at % len(entries), 0
        for _ in range(len(entries)):
            spent += max(self._check(entries[i]), AUDIT_ITEM_FLOOR)
            i = (i + 1) % len(entries)
            if spent >= self.audit_bytes:
                break
        self._audit_at = i

    def audit_all(self) -> int:
        """Rehash every stored item the last call held and compare it with
        its digest (``StateDigestAudit`` on the first that differs). Returns
        the bytes hashed."""
        return sum(self._check(e) for e in list(self._items.values()))


def _state_items(obj, prefix: str, tensors: list, scalars: list, seen: dict,
                 depth: int = 0) -> None:
    """Every tensor and scalar ``obj`` holds, by path. Objects already seen
    (the policy, shared references) are recorded by path only."""
    if depth > 12:
        raise RuntimeError(f"{prefix}: state nested deeper than 12 levels")
    if torch.is_tensor(obj):
        tensors.append((prefix, obj))
        return
    if obj is None or isinstance(obj, (bool, int, float, str, bytes, np.generic)):
        scalars.append((prefix, repr(obj)))
        return
    if isinstance(obj, np.ndarray):
        tensors.append((prefix, torch.from_numpy(np.ascontiguousarray(obj))))
        return
    if id(obj) in seen:
        scalars.append((prefix, "ref", seen_name(seen, obj)))
        return
    seen[id(obj)] = prefix
    if isinstance(obj, np.random.RandomState):
        st = obj.get_state()
        tensors.append((prefix + ".mt", torch.from_numpy(np.asarray(st[1]).copy())))
        scalars.append((prefix, st[0], int(st[2]), int(st[3]), float(st[4])))
    elif isinstance(obj, np.random.Generator):
        scalars.append((prefix, repr(obj.bit_generator.state)))
    elif isinstance(obj, torch.Generator):
        tensors.append((prefix, obj.get_state()))
    elif isinstance(obj, torch.nn.Module):
        for n, t in obj.state_dict(keep_vars=True).items():
            tensors.append((f"{prefix}.{n}", t))
        for n, p in obj.named_parameters():
            tensors.append((f"{prefix}.{n}.grad", p.grad))
            scalars.append((f"{prefix}.{n}.requires_grad", bool(p.requires_grad)))
        scalars.append((f"{prefix}.training", [m.training for m in obj.modules()]))
        # Plain attributes beside the parameters, buffers and submodules
        # (state_dict has those); torch's own bookkeeping is private.
        for n, v in vars(obj).items():
            if n.startswith("_") or callable(v):
                continue
            _state_items(v, f"{prefix}.{n}", tensors, scalars, seen, depth + 1)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _state_items(v, f"{prefix}[{k!r}]", tensors, scalars, seen, depth + 1)
    elif isinstance(obj, (list, tuple)) or type(obj).__name__ == "deque":
        scalars.append((prefix, type(obj).__name__, len(obj)))
        if len(obj) >= STORE_MIN:
            tensors.append((prefix, _Store(obj)))
            return
        for i, v in enumerate(obj):
            _state_items(v, f"{prefix}[{i}]", tensors, scalars, seen, depth + 1)
    elif isinstance(obj, (set, frozenset)):
        scalars.append((prefix, sorted(repr(v) for v in obj)))
    elif dataclasses.is_dataclass(obj):
        for f in dataclasses.fields(obj):
            _state_items(getattr(obj, f.name), f"{prefix}.{f.name}", tensors, scalars,
                         seen, depth + 1)
    elif callable(obj) and not hasattr(obj, "__dict__"):
        scalars.append((prefix, repr(obj)))
    elif hasattr(obj, "__dict__"):
        scalars.append((prefix, type(obj).__name__))
        for k, v in vars(obj).items():
            _state_items(v, f"{prefix}.{k}", tensors, scalars, seen, depth + 1)
    else:
        scalars.append((prefix, repr(obj)))


def seen_name(seen: dict, obj) -> str:
    return seen.get(id(obj), "?")


def _optimizer_items(opt, policy, prefix: str, tensors: list, scalars: list) -> None:
    names = {id(p): n for n, p in policy.named_parameters()}
    for g in opt.param_groups:
        scalars.append((prefix + ".group", repr({k: v for k, v in g.items()
                                                  if k != "params"}),
                        [names.get(id(p), "?") for p in g["params"]]))
    for p, st in opt.state.items():
        for k, v in st.items():
            name = f"{prefix}.state[{names.get(id(p), '?')}].{k}"
            if torch.is_tensor(v):
                tensors.append((name, v))
            else:
                scalars.append((name, repr(v)))


# ---------------------------------------------------------------------------
# Learners
# ---------------------------------------------------------------------------

def _load_grid(record: dict) -> dict:
    """The grid file a spec names, checked against its recorded sha256."""
    f = Path(record["file"])
    path = f if f.is_absolute() else method_grid.REPO / f
    grid = method_grid.load(path)
    rec = method_grid.grid_record(grid, record["config_id"], record.get("lr_override"))
    if rec != record:
        raise P.ProtocolError(f"the grid file {path} is now {rec}, the run planned "
                              f"{record}")
    return grid


class CloneLearner:
    """B10's cloning update with one grid configuration's method and knobs."""

    kind = "cloning"

    def __init__(self, agent, spec: dict, device: torch.device):
        grid = _load_grid(spec["grid"])
        config = grid["configs"][spec["grid_point"]]
        if config["id"] != spec["grid"]["config_id"] or \
                {k: config.get(k) for k in CONFIG_FIELDS} != spec["config"]:
            raise P.ProtocolError(f"grid point {spec['grid_point']} is {config['id']}, "
                                  f"the run planned {spec['config']['id']}")
        self.policy, self.runner = method_grid.runner_for(
            config, agent, seed=spec["method_seed"], n_tasks=spec["n_tasks"], grid=grid)
        flatten_rnns(self.policy)
        if self.runner.describe()["grid"] != spec["grid"]:
            raise P.ProtocolError("the runner's grid record is not the planned one")
        self.policy.eval()
        self.optimizer = self.runner.optimizer
        self.method = self.runner.method
        self.needs_task = getattr(self.policy, "set_task", None) is not None
        if self.needs_task != bool(config["given_arena_id"]):
            raise P.ProtocolError(
                f"{config['id']}: given_arena_id is {config['given_arena_id']}, but the "
                f"policy B10 builds for it {'takes' if self.needs_task else 'takes no'} "
                "arena id")
        self.n_updates = 0
        self.n_skipped = 0
        self.last_stats: dict = {}

    def set_task(self, task) -> None:
        self.runner.set_task(task)

    def block_start(self, k: int) -> None:
        self.runner.block_start(k)

    def learn(self, batch, k: int) -> bool:
        from hopfield_nav.continual.cost import COUNTER

        if float(batch.move_label_mask.sum()) == 0.0:
            self.n_skipped += 1
            return False
        before = COUNTER.snapshot()
        stats = dict(self.runner.learn(batch, k))
        # CloneRunner.learn reports COUNTER's running totals for the whole
        # process; the record keeps this update's trunk steps, so it does not
        # depend on what ran earlier in the process.
        for key, total in COUNTER.snapshot().items():
            stats[key] = float(total - before[key])
        self.last_stats = stats
        self.n_updates += 1
        return True

    def block_end(self, k: int) -> None:
        self.runner.block_end(k)

    def state(self, tensors: list, scalars: list, seen: dict) -> None:
        _optimizer_items(self.optimizer, self.policy, "optimizer", tensors, scalars)
        _state_items(self.method, "method", tensors, scalars, seen)
        scalars.append(("runner.block", self.runner.block))
        scalars.append(("learner", self.n_updates, self.n_skipped))


class _MethodPrior:
    """A continual method's penalty in ``ppo_update``'s prior slot: added to
    the loss at every gradient step, recomputed from the current weights."""

    active = True

    def __init__(self, method):
        self.method = method

    def begin_update(self, obs) -> None:
        pass

    def loss(self, agent, idx, move_dist, mb_search):
        pen = self.method.penalty(agent)
        if pen is None:
            return None, {}
        return pen, {"prior_penalty": float(pen.detach())}


class PPOLearner:
    """Agent-HaSH's PPO update on each store-allowed episode, with the
    method's penalty and block hooks (naive: none).

    Adam starts with fresh moments and keeps a constant lr: train_navigate's
    lr warmup is its own schedule, which Agent-HaSH's run did not use
    (run.json ppo.lr_warmup_updates 0), and the spec records 0."""

    kind = "ppo"

    def __init__(self, agent, spec: dict, device: torch.device):
        from hopfield_nav.config import PPOConfig
        from hopfield_nav.continual.base import build_method
        from hopfield_nav.training.world_setup import set_phase_freeze

        self.policy = copy.deepcopy(agent)
        flatten_rnns(self.policy)
        polar = getattr(self.policy, "polar_head", None)
        if spec["init_log_kappa"] is not None:
            polar.reset_spread(spec["init_log_kappa"])
        set_phase_freeze(self.policy, freeze_move=False, freeze_store=spec["freeze_store"],
                         freeze_value=False, freeze_rnn=False)
        # train_navigate's freeze_log_std: it stops the spread's global
        # parameters (PolarHead._spread_param) and leaves a state-dependent
        # spread head learning, as here.
        for p in (polar.log_kappa, getattr(polar, "speed_nu", None)):
            if isinstance(p, torch.nn.Parameter):
                p.requires_grad_(not spec["freeze_spread"])
        self.policy.eval()
        self.ppo_cfg = PPOConfig(**spec["ppo"])
        self.optimizer = torch.optim.Adam(
            [p for p in self.policy.parameters() if p.requires_grad], lr=self.ppo_cfg.lr)
        self.method = build_method(spec["method"], seed=spec["method_seed"],
                                   speed_weight=1.0, **spec["method_args"]) \
            if spec["method"] != "none" else None
        self.prior = _MethodPrior(self.method) if self.method is not None else None
        self.needs_task = False
        self.n_updates = 0
        self.last_stats: dict = {}

    def set_task(self, task) -> None:
        pass

    def block_start(self, k: int) -> None:
        if self.method is not None:
            self.method.on_block_start(k, self.policy, None)

    def learn(self, rollout, k: int) -> bool:
        from hopfield_nav.updates.ppo import ppo_update

        self.policy.train()
        try:
            self.last_stats = ppo_update(self.policy, [rollout], self.ppo_cfg,
                                         self.optimizer, prior=self.prior)
        finally:
            self.policy.eval()
        if self.method is not None:
            self.method.after_update(rollout, k, self.policy)
        self.n_updates += 1
        return True

    def block_end(self, k: int) -> None:
        if self.method is not None:
            self.method.on_block_end(k, self.policy, None)

    def state(self, tensors: list, scalars: list, seen: dict) -> None:
        _optimizer_items(self.optimizer, self.policy, "optimizer", tensors, scalars)
        _state_items(self.method, "method", tensors, scalars, seen)
        scalars.append(("learner", self.n_updates))


# ---------------------------------------------------------------------------
# The adapter
# ---------------------------------------------------------------------------

class _Motion:
    """The moves of one episode or one evaluation batch, summarised by
    ``rollout/diagnostics.RegimeDiagnostics``, the statistics
    ``train_navigate`` logs: ``clip_frac`` is the share of moves the env made
    shorter than 0.9 of the commanded move, ``pin_frac`` the share of
    episodes with runbook D7's wall-pin signature (EXPERIMENTS_NAV_P2 §18.7:
    clip_frac above 0.5 and a mean realized move below 0.5), ``edge_frac``
    the share of moves that end on a perimeter cell. The commanded move is
    the action the adapter returned, before the env's step bounds."""

    def __init__(self, n_rows: int):
        from hopfield_nav.rollout.diagnostics import RegimeDiagnostics

        self.n = int(n_rows)
        self.diag = RegimeDiagnostics(self.n)

    def moves(self, rows, commanded, realized, envs) -> None:
        """One move for each of ``rows``: the action returned, the move the
        env made and the env after it."""
        from hopfield_nav.rollout.diagnostics import on_perimeter

        if not len(rows):
            return
        B, rows = self.n, np.asarray(rows, dtype=np.int64)
        a, r = np.zeros((B, 2)), np.zeros((B, 2))
        edge, alive = np.zeros(B, dtype=bool), np.zeros(B, dtype=bool)
        a[rows] = np.asarray(commanded, dtype=np.float64).reshape(-1, 2)
        r[rows] = np.asarray(realized, dtype=np.float64).reshape(-1, 2)
        for i, env in zip(rows, envs):
            edge[i] = on_perimeter(np.array([env.current_location]), int(env.size))[0]
        alive[rows] = True
        self.diag.observe(q=np.zeros((B, 2)), action=a, realized=r, at_edge=edge,
                          alive=alive)

    def final(self, rows, results, last_actions, envs) -> None:
        """The last move of each row that ran out of steps, which no later
        step reports (an arrival's last move came in with the arrival)."""
        out = [(i, last_actions[i], envs[i]) for i in rows
               if not results[i].reached and results[i].steps > 0]
        for i, a, env in out:
            disp = getattr(env, "_last_displacement", None)
            if disp is None:
                raise P.ProtocolError("the env keeps no last displacement; the motion "
                                      "record reads the move the env made from it")
            self.moves([i], [a], [disp], [env])

    def summary(self) -> dict:
        s = self.diag.summary()
        return {k: float(s[k]) for k in MOTION_FIELDS}


def _finite(stats: dict) -> dict:
    """A learner's stats as strict JSON: floats, non-finite ones as None."""
    out = {}
    for k, v in sorted(stats.items()):
        v = float(v)
        out[k] = v if np.isfinite(v) else None
    return out


@dataclasses.dataclass
class _Episode:
    arena: Arena
    mode: str
    h: torch.Tensor
    motion: _Motion
    env: Any = None
    last: Any = None
    last_action: Any = None
    xs: list = dataclasses.field(default_factory=list)
    actions: list = dataclasses.field(default_factory=list)
    at_goal: list = dataclasses.field(default_factory=list)
    labels: list = dataclasses.field(default_factory=list)
    lmask: list = dataclasses.field(default_factory=list)
    # after_find (B25): the float position of each step, for labels made at
    # the episode's end
    pos: list = dataclasses.field(default_factory=list)
    logps: list = dataclasses.field(default_factory=list)
    values: list = dataclasses.field(default_factory=list)
    store_lps: list = dataclasses.field(default_factory=list)
    from_policy: list = dataclasses.field(default_factory=list)
    rewards: list = dataclasses.field(default_factory=list)
    visited: set = dataclasses.field(default_factory=set)
    pending: Any = None


class InWeightsAdapter(Adapter):
    """One protocol run of the in-weights agent: a learner around a copy of
    the model's agent. See the module docstring."""

    name = "inweights"

    def __init__(self, model: InWeightsModel, spec: dict, *, stream: int,
                 protocol_seed: int, xi=None, log_path: str | os.PathLike | None = None,
                 grid=None):
        from hopfield_nav.policy import channels

        self.model = model
        self.log: list[dict] = []
        self.log_path = None if log_path is None else Path(log_path)
        self._log_file = None
        self.cfg = model.cfg
        self.spec = spec
        self.stream, self.protocol_seed = int(stream), int(protocol_seed)
        self.device = model.device
        if _arm_of(self.cfg) != spec["arm"]:
            raise P.ProtocolError(f"the model is the {_arm_of(self.cfg)} arm, the spec "
                                  f"the {spec['arm']} arm")
        if spec["arm"] == "xi" and xi is None:
            raise P.ProtocolError("the xi arm needs its xi tables")
        self.xi = xi if spec["arm"] == "xi" else None
        if spec["arm"] == "grid" and grid is None:
            raise P.ProtocolError("the grid arm needs its grid tables")
        self.grid = grid if spec["arm"] == "grid" else None
        self.specs = channels.channel_specs(self.cfg.agent, model.embed_dim,
                                            self.cfg.env.observation_size)
        learner_cls = CloneLearner if spec["learner"] == "cloning" else PPOLearner
        with seeded_torch(derived_seed(self.stream, self.protocol_seed, "init", 0),
                          self.device):
            self.learner = learner_cls(model.agent, spec, self.device)
        self.policy = self.learner.policy
        if int(self.policy.rnn.input_size) != sum(s.width for s in self.specs):
            raise P.ProtocolError(f"the policy reads {self.policy.rnn.input_size} inputs, "
                                  f"the channels give {sum(s.width for s in self.specs)}")
        self.n_layers = int(self.cfg.agent.num_rnn_layers)
        self.hidden = int(self.cfg.agent.hidden_size)
        # B25: the cloning learner's label mode (oracle unless the spec says
        # otherwise; a PPO spec never does). ``found`` holds the arenas whose
        # goal the agent reached in a store-allowed episode (after_find).
        self.label_mode = spec.get("label_mode", "oracle")
        if self.label_mode not in LABEL_MODES or (self.label_mode != "oracle"
                                                  and spec["learner"] != "cloning"):
            raise P.ProtocolError(f"label mode {self.label_mode!r} for the "
                                  f"{spec['learner']} learner")
        if spec["learner"] == "cloning" and self.label_mode != "self_imitation":
            self.label_speed = float(spec["labels"]["speed"])
        self.found: set[int] = set()
        self.per_update_fields = ("store_labelled",) if self.label_mode != "oracle" else ()
        self._labelled: int | None = None
        self.block: int | None = None
        self.n_store = 0
        self._ep: _Episode | None = None
        self._batch = None
        self._digest = StateDigest()
        # fingerprint calls since block_boundary; the second is the after-call
        # of the block-end evaluation, which runs StateDigest.audit_all
        self._calls_since_boundary: int | None = None

    # -- what the run records -------------------------------------------

    def describe(self) -> dict:
        return describe_model(self.model.raw_config if self.model.raw_config is not None
                              else self.cfg, self.model.checkpoint, self.spec)

    def run_record(self) -> dict:
        out = {"checkpoint": self.model.checkpoint, "arm": self.spec["arm"],
               "learner": self.spec["learner"], "method": self.spec["method_token"]}
        if self.label_mode != "oracle":
            out["label_mode"] = self.label_mode
        if self.xi is not None:
            meta = dict(getattr(self.xi, "meta", {}) or {})
            meta.pop("arenas", None)
            out["xi_tables"] = meta
        if self.grid is not None:
            meta = dict(getattr(self.grid, "meta", {}) or {})
            meta.pop("arenas", None)
            out["grid_tables"] = meta
        out["device"] = str(self.device)
        out["cpu"] = cpu_record()
        return out

    def open_log(self) -> None:
        """Start this attempt's learner record at ``log_path``: a record an
        earlier attempt left is renamed aside to ``learner.jsonl.<UTC time>``
        (never deleted), and the new file starts with a header line naming
        the attempt (Slurm job id, host, pid, start time)."""
        if self.log_path is None or self._log_file is not None:
            return
        aside = None
        if self.log_path.exists():
            stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
            dst, n = self.log_path.with_name(f"{self.log_path.name}.{stamp}"), 1
            while dst.exists():
                dst, n = self.log_path.with_name(f"{self.log_path.name}.{stamp}.{n}"), n + 1
            os.rename(self.log_path, dst)
            aside = dst.name
        self._log_file = open(self.log_path, "x")
        job = os.environ.get("SLURM_JOB_ID")
        task = os.environ.get("SLURM_ARRAY_TASK_ID")
        self._write_line({"attempt": {
            "job_id": job if task is None else f"{job}_{task}",
            "host": socket.gethostname(), "pid": os.getpid(),
            "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "earlier_record": aside, "device": str(self.device), "cpu": cpu_record()},
            "adapter": {"name": self.name, "version": ADAPTER_VERSION},
            "learner": self.spec["learner"], "method": self.spec["method_token"]})

    def _write_line(self, rec: dict) -> None:
        self._log_file.write(json.dumps(rec, sort_keys=True, allow_nan=False) + "\n")
        self._log_file.flush()

    def _emit(self, rec: dict) -> None:
        """One line of the learner record: kept in ``log`` and, given a
        ``log_path``, written and flushed there as it happens (the run
        directory goes read-only when the run completes)."""
        self.log.append(rec)
        if self.log_path is None:
            return
        self.open_log()
        self._write_line(rec)

    def check_ppo_record(self, k: int) -> None:
        """A PPO run's learner record must hold, for every store-allowed
        episode of block ``k``, ppo_update's KL, clip fraction, movement
        entropy and value loss, the episode's success and its pin shares;
        ``block_boundary`` checks it, so a run without them ends failed."""
        lines = [r for r in self.log if r.get("block") == k and "learned" in r]
        if not lines:
            raise P.ProtocolError(f"block {k}: the learner record has no store line")
        for r in lines:
            missing = [f"stats.{key}" for key in PPO_RECORD_STATS
                       if not r["learned"] or r["stats"].get(key) is None]
            missing += [f"motion.{key}" for key in PPO_RECORD_MOTION
                        if r["motion"].get(key) is None]
            if not isinstance(r.get("reached"), bool):
                missing.append("reached")
            if missing:
                raise P.ProtocolError(
                    f"block {k}, update {r['update']}: the PPO learner record lacks "
                    f"{missing}")

    def close(self) -> None:
        if self._log_file is not None:
            self._log_file.close()
            self._log_file = None

    def fingerprint(self) -> str:
        tensors, scalars = [], []
        seen = {id(self.policy): "policy"}
        state_items_policy(self.policy, tensors, scalars)
        self.learner.state(tensors, scalars, seen)
        scalars.append(("adapter", self.block, self.n_store))
        if self.label_mode != "oracle":
            # B25: which arenas' goals were found decides later updates
            scalars.append(("labels", self.label_mode, sorted(self.found)))
        scalars.append(("spec", json.dumps(self.spec, sort_keys=True, default=str)))
        digest = self._digest(tensors, scalars)
        if self._calls_since_boundary is not None:
            self._calls_since_boundary += 1
            if self._calls_since_boundary == 2:
                # protocol.evaluate reads the fingerprint before and after each
                # batch: this is the block-end batch's after-call. Every stored
                # item is hashed again, so a write that bypassed a version
                # counter in any evaluation of the block (this one included)
                # fails the run here.
                self._calls_since_boundary = None
                self._digest.audit_all()
        return digest

    # -- inputs -------------------------------------------------------------

    def policy_input(self, obs: list) -> torch.Tensor:
        """x, (B, 1, input_dim), from the driver's ``Obs``."""
        from hopfield_nav.evaluation.protocols import env_xy_float
        from hopfield_nav.policy import channels

        dev, B, f32 = self.device, len(obs), torch.float32
        prev_action = np.stack([np.asarray(o.prev_action, dtype=np.float32) for o in obs])
        if prev_action.shape != (B, 2):
            raise ValueError(f"prev_action has shape {prev_action.shape}, the policy reads "
                             f"{(B, 2)}")
        disp = np.stack([np.asarray(o.prev_displacement, dtype=np.float32) for o in obs])
        values = {
            "current_reward": torch.tensor([[o.reward] for o in obs], device=dev, dtype=f32),
            "prev_reward": torch.tensor([[o.prev_reward] for o in obs], device=dev,
                                        dtype=f32),
            "prev_action": torch.from_numpy(prev_action).to(dev),
            "prev_displacement": torch.from_numpy(disp).view(B, 2).to(dev),
            "sensory": torch.from_numpy(np.stack([o.view for o in obs])).float().to(dev),
        }
        if self.xi is not None:
            values["encoded_state"] = torch.from_numpy(np.stack(
                [self.xi.at(o.arena.index, env_xy_float(o.env)) for o in obs])
            ).float().to(dev)
        if self.grid is not None:
            values["grid_code"] = torch.from_numpy(np.stack(
                [self.grid.at(o.arena.index, env_xy_float(o.env)) for o in obs])
            ).float().to(dev)
        return channels.build_policy_input(self.specs, values, batch_size=B).unsqueeze(1)

    def _zeros(self, B: int) -> torch.Tensor:
        return torch.zeros(self.n_layers, B, self.hidden, device=self.device)

    # -- blocks ---------------------------------------------------------------

    def begin_block(self, k: int, arena: Arena) -> None:
        if self.xi is not None:
            have = self.xi.arenas[arena.index] if arena.index < len(self.xi) else None
            if have != arena.spec:
                raise P.ProtocolError(f"arena {arena.index}: the xi table holds another "
                                      "arena")
        if self.grid is not None:
            have = self.grid.arenas[arena.index] if arena.index < len(self.grid) else None
            if have != arena.spec:
                raise P.ProtocolError(f"arena {arena.index}: the grid table holds another "
                                      "arena")
        self.block = int(k)
        with seeded_torch(derived_seed(self.stream, self.protocol_seed, "block_start", k),
                          self.device):
            self.learner.block_start(k)

    def block_boundary(self, k: int) -> None:
        self._calls_since_boundary = 0
        if self.spec["learner"] == "ppo":
            self.check_ppo_record(k)
        with seeded_torch(derived_seed(self.stream, self.protocol_seed, "block_end", k),
                          self.device):
            self.learner.block_end(k)

    # -- one episode at a time ----------------------------------------------

    def begin_episode(self, arena: Arena, start, mode: str) -> None:
        if mode == STORE and (self.block is None or arena.index != self.block):
            raise P.ProtocolError(f"a store-allowed episode in arena {arena.index} "
                                  f"during block {self.block}")
        if self.learner.needs_task:
            self.learner.set_task(int(arena.index))
        self._ep = _Episode(arena=arena, mode=mode, h=self._zeros(1), motion=_Motion(1))

    def _epsilon(self) -> float:
        eps = float(self.spec.get("epsilon") or 0.0)
        n = int(self.spec.get("epsilon_anneal_episodes") or 0)
        if eps > 0 and n > 0:
            eps *= max(0.0, 1.0 - self.n_store / n)
        return eps

    @torch.no_grad()
    def act(self, obs: Obs) -> np.ndarray:
        ep = self._ep
        if ep.mode != obs.mode:
            raise P.ProtocolError(f"an {obs.mode} step in a {ep.mode} episode")
        if ep.pending is not None:
            self._finish_reward(ep, obs.env)
        x = self.policy_input([obs])
        move, store_dist, value, h_next = self.policy(x, ep.h)
        a = sample_actions(move, [obs.rng])[0]
        ep.h = h_next
        if obs.t > 0:
            ep.motion.moves([0], [obs.prev_action], [obs.prev_displacement], [obs.env])
        ep.env, ep.last = obs.env, obs
        if ep.mode != STORE:
            ep.last_action = a
            return a
        chosen = not obs.at_goal
        if self.spec["learner"] == "ppo":
            eps = self._epsilon()
            if eps > 0 and obs.rng.random() < eps:
                th = obs.rng.uniform(0.0, 2.0 * np.pi)
                a = np.array([np.cos(th), np.sin(th)], dtype=np.float32)
                chosen = False
            at = torch.from_numpy(a).to(self.device).view(1, 1, 2)
            ep.logps.append(move.log_prob(at).sum(-1).reshape(()))
            ep.values.append(value.reshape(()))
            ep.store_lps.append(store_dist.log_prob(
                torch.zeros_like(store_dist.logits)).reshape(()))
        ep.last_action = a
        ep.xs.append(x)
        ep.actions.append(a)
        ep.at_goal.append(bool(obs.at_goal))
        ep.from_policy.append(1.0 if chosen else 0.0)
        if self.spec["learner"] == "cloning":
            if self.label_mode == "oracle":
                ep.labels.append(self.label(obs))
            elif self.label_mode == "after_find":
                from hopfield_nav.evaluation.protocols import env_xy_float
                ep.pos.append(env_xy_float(obs.env))
            else:
                ep.labels.append(np.array(a, dtype=np.float32))
            ep.lmask.append(0.0 if obs.at_goal else 1.0)
        else:
            if not ep.visited:
                ep.visited.add(tuple(int(v) for v in obs.env.current_location))
            ep.rewards.append(np.array([obs.reward], dtype=np.float32))
            if not obs.at_goal:
                ep.pending = (len(ep.actions) - 1, a, np.asarray(obs.prev_action,
                                                                 dtype=np.float32))
        return a

    def label(self, obs: Obs) -> np.ndarray:
        """The teacher's label at this step (``rollout/collector.py``,
        ``teacher_mode goal``): the unit vector from the agent's float
        position to the goal cell, times the label speed. float32 (2,)."""
        from hopfield_nav.evaluation.protocols import env_xy_float

        return self.goal_label(env_xy_float(obs.env), obs.arena.goal)

    def goal_label(self, pos, goal) -> np.ndarray:
        """``label``'s value at float position ``pos`` (the env's float64
        position) for goal cell ``goal``; after_find makes a kept episode's
        labels with it at the episode's end (B25)."""
        pos_c = np.asarray(pos)[None, :]
        to_goal = np.asarray(goal, dtype=np.float32)[None, :] - pos_c
        g_unit = to_goal / np.maximum(np.linalg.norm(to_goal, axis=1, keepdims=True), 1e-6)
        return (g_unit.astype(np.float32) * self.label_speed)[0]

    def _finish_reward(self, ep: _Episode, env) -> None:
        """The shaped reward of the step ``ep.pending`` names, now that the
        env has taken it (``rollout/collector.py``'s shaping, one row)."""
        from hopfield_nav.rollout.diagnostics import on_perimeter

        i, a, prev = ep.pending
        ep.pending = None
        sh = self.spec["shaping"]
        r = ep.rewards[i]
        cell = tuple(int(v) for v in env.current_location)
        size = int(env.size)
        if sh["novelty_reward"] > 0 or sh["revisit_penalty"] > 0:
            nv = np.array([cell not in ep.visited], dtype=np.float32)
            if sh["novelty_reward"] > 0:
                if sh["novelty_scale_remaining"]:
                    total = float(size * size)
                    n_pre = np.array([len(ep.visited)], dtype=np.float32)
                    n_rem = np.maximum(1.0, total - n_pre)
                    scale = np.minimum(sh["novelty_scale_cap"], total / n_rem).astype(
                        np.float32)
                    r += sh["novelty_reward"] * nv * scale
                else:
                    r += sh["novelty_reward"] * nv
            if sh["revisit_penalty"] > 0:
                r -= sh["revisit_penalty"] * (1.0 - nv).astype(np.float32)
            ep.visited.add(cell)
        if sh["wall_penalty"] > 0:
            edge = on_perimeter(np.array([cell]), size).astype(np.float32)
            r -= sh["wall_penalty"] * edge
        if sh["persistence_bonus"] > 0:
            a_t = torch.from_numpy(np.asarray(a, dtype=np.float32)).to(self.device).view(1, 2)
            p_t = torch.from_numpy(prev).to(self.device).view(1, 2)
            a_n = a_t.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            p_n = p_t.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            cos = ((a_t / a_n) * (p_t / p_n)).sum(-1).cpu().numpy().astype(np.float32)
            if sh["persistence_one_sided"]:
                cos = np.maximum(cos, 0.0)
            r += sh["persistence_bonus"] * cos

    def end_episode(self, mode: str, result: EpisodeResult) -> bool:
        """Store-allowed: one learning update on the episode (none for a
        cloning episode without a labelled step). Returns whether the
        weights took an update."""
        ep, self._ep = self._ep, None
        if ep is None or ep.mode != mode:
            raise P.ProtocolError("end_episode without its episode")
        ep.motion.final([0], [result], [ep.last_action], [ep.env])
        if mode != STORE:
            self._emit({"phase": result.phase, "update": int(result.update),
                        "block": self.block, "rows": 1, "n_reached": int(result.reached),
                        "motion": ep.motion.summary()})
            return False
        n = int(result.steps) + (1 if result.reached else 0)
        if len(ep.actions) != n or (n and ep.at_goal[-1] != bool(result.reached)):
            raise P.ProtocolError(f"the adapter saw {len(ep.actions)} steps, the driver "
                                  f"reports {result.steps} (reached {result.reached})")
        if ep.pending is not None:
            self._finish_reward(ep, ep.env)
        found_after = False
        if self.spec["learner"] != "cloning":
            batch = self._rollout(ep, result)
        elif self.label_mode == "oracle":
            batch = self._clone_batch(ep)
        else:
            lmask, found_after = self._labelled_mask(ep, result)
            batch = self._clone_batch(ep, lmask)
        k = self.block
        with seeded_torch(derived_seed(self.stream, self.protocol_seed, "update",
                                       self.n_store), self.device):
            learned = self.learner.learn(batch, k)
        self.n_store += 1
        rec = {"phase": result.phase, "update": int(result.update), "block": k,
               "rows": 1, "reached": bool(result.reached), "steps": int(result.steps),
               "learned": bool(learned), "learner": self.spec["learner"],
               "stats": _finite(self.learner.last_stats) if learned else {},
               "motion": ep.motion.summary()}
        if self.label_mode != "oracle":
            # B25: the arena's find is noted after the update, which trained on
            # the find episode in full; the record keeps the episode's
            # labelled steps the update trained on
            if self.label_mode == "after_find" and found_after:
                self.found.add(int(ep.arena.index))
            self._labelled = (int(round(float(batch.move_label_mask.sum())))
                              if learned else 0)
            rec["labelled"] = self._labelled
            if self.label_mode == "after_find":
                rec["found"] = int(ep.arena.index) in self.found
        self._emit(rec)
        return bool(learned)

    def store_values(self) -> dict:
        """per_update's store_labelled for the store-allowed episode that just
        ended (B25; only under a label mode other than oracle)."""
        if not self.per_update_fields:
            return {}
        if self._labelled is None:
            raise P.ProtocolError("store_values before a store-allowed episode ended")
        n, self._labelled = self._labelled, None
        return {"store_labelled": n}

    def _labelled_mask(self, ep: _Episode, result: EpisodeResult):
        """(step mask, found after) of a store-allowed episode under a label
        mode other than oracle (B25). after_find is
        ``label_modes.after_find_mask`` on the oracle's step mask, the same
        function meta's inner loop calls; self_imitation keeps the mask of
        an episode that reached the goal and zeroes any other."""
        m = np.asarray(ep.lmask, dtype=np.float32)
        if self.label_mode == "self_imitation":
            return (m if result.reached else np.zeros_like(m)), False
        kept, found_after = after_find_mask(m, bool(result.reached),
                                            int(ep.arena.index) in self.found)
        return kept, bool(found_after)

    def _clone_batch(self, ep: _Episode, lmask=None):
        """The cloning batch of a store-allowed episode. ``lmask`` None: the
        oracle's batch, built as before B25. Otherwise ``lmask`` is the
        step mask (``_labelled_mask``): a zero mask gets zero labels, and
        the learner takes no update on it; after_find makes a kept
        episode's labels here, from the positions it recorded."""
        from hopfield_nav.continual.policy_io import CloneBatch

        dev = self.device
        if lmask is None:
            labels, mask = np.stack(ep.labels), [ep.lmask]
        else:
            mask = np.asarray(lmask, dtype=np.float32)[None]
            if not mask.any():
                labels = np.zeros((mask.shape[1], 2), dtype=np.float32)
            elif self.label_mode == "after_find":
                labels = np.stack([self.goal_label(p, ep.arena.goal) for p in ep.pos])
            else:
                labels = np.stack(ep.labels)
        return CloneBatch(
            obs=torch.cat(ep.xs, dim=1),
            teacher_move_action=torch.from_numpy(labels).to(dev).unsqueeze(0),
            move_label_mask=torch.tensor(mask, dtype=torch.float32, device=dev),
            initial_h=None)

    @torch.no_grad()
    def _bootstrap(self, ep: _Episode) -> torch.Tensor:
        """V at the state after the last move of an episode that ran out of
        steps, as the collector bootstraps a truncated row."""
        env, last = ep.env, ep.last
        disp = getattr(env, "_last_displacement", None)
        fin = Obs(env=env, arena=ep.arena, t=last.t + 1, at_goal=False,
                  reward=float(env.reward()), view=env.obs(), heading=float(env.heading),
                  prev_action=np.asarray(ep.actions[-1], dtype=np.float32),
                  prev_reward=float(last.reward),
                  prev_displacement=(np.zeros(2) if disp is None
                                     else np.asarray(disp, dtype=np.float64)),
                  rng=last.rng, mode=STORE, key=last.key)
        _m, _s, value, _h = self.policy(self.policy_input([fin]), ep.h)
        return value.reshape(1)

    def _rollout(self, ep: _Episode, result: EpisodeResult):
        from hopfield_nav.rollout.types import RolloutBatch

        dev, T = self.device, len(ep.actions)
        boot = (torch.zeros(1, device=dev) if result.reached else self._bootstrap(ep))
        ones = torch.ones(1, T, device=dev)
        return RolloutBatch(
            obs=torch.cat(ep.xs, dim=1),
            move_actions=torch.from_numpy(np.stack(ep.actions)).to(dev).unsqueeze(0),
            store_actions=torch.zeros(1, T, device=dev),
            move_log_probs=torch.stack(ep.logps).view(1, T),
            store_log_probs=torch.stack(ep.store_lps).view(1, T),
            values=torch.stack(ep.values).view(1, T),
            rewards=torch.from_numpy(np.concatenate(ep.rewards)).to(dev).view(1, T),
            bootstrap_value=boot,
            goal_reached=torch.tensor([ep.at_goal], dtype=torch.float32, device=dev),
            explore_mask=ones.clone(),
            alive_mask=ones.clone(),
            policy_action_mask=torch.tensor([ep.from_policy], dtype=torch.float32,
                                            device=dev))

    # -- batched evaluation -----------------------------------------------

    def begin_eval_batch(self, arenas, starts) -> None:
        n = len(arenas)
        self._batch = {"h": self._zeros(n), "tasks": [int(a.index) for a in arenas],
                       "motion": _Motion(n), "envs": [None] * n, "last": [None] * n}

    @torch.no_grad()
    def act_batch(self, obs: list, rows: np.ndarray) -> np.ndarray:
        if any(o.mode != EVAL for o in obs):
            raise P.ProtocolError("batched steps are evaluation steps")
        idx = torch.as_tensor(rows, dtype=torch.long, device=self.device)
        if self.learner.needs_task:
            self.learner.set_task([self._batch["tasks"][int(r)] for r in rows])
        h = self._batch["h"][:, idx].contiguous()
        move, _s, _v, h_next = self.policy(self.policy_input(obs), h)
        acts = sample_actions(move, [o.rng for o in obs])
        self._batch["h"][:, idx] = h_next
        b = self._batch
        moved = [n for n, o in enumerate(obs) if o.t > 0]
        b["motion"].moves([int(rows[n]) for n in moved], [obs[n].prev_action for n in moved],
                          [obs[n].prev_displacement for n in moved],
                          [obs[n].env for n in moved])
        for n, r in enumerate(rows):
            b["envs"][int(r)] = obs[n].env
            b["last"][int(r)] = np.array(acts[n], dtype=np.float32)
        return acts

    def end_eval_batch(self, results) -> None:
        b, self._batch = self._batch, None
        b["motion"].final(range(len(results)), results, b["last"], b["envs"])
        r0 = results[0]
        self._emit({"phase": r0.phase, "update": int(r0.update), "block": self.block,
                    "rows": len(results), "n_reached": sum(int(r.reached) for r in results),
                    "motion": b["motion"].summary()})


def state_items_policy(policy, tensors: list, scalars: list) -> None:
    """Append a policy's fingerprint items: every state-dict entry, every
    parameter's gradient, and the requires_grad and training flags. Public
    because B14's in-context adapter fingerprints its policy the same way."""
    for n, t in policy.state_dict(keep_vars=True).items():
        tensors.append((f"policy.{n}", t))
    params = list(policy.named_parameters())
    for n, p in params:
        tensors.append((f"policy.{n}.grad", p.grad))
    scalars.append(("policy.requires_grad", [bool(p.requires_grad) for _, p in params]))
    scalars.append(("policy.training", [m.training for m in policy.modules()]))


# ---------------------------------------------------------------------------
# Planning and running one run
# ---------------------------------------------------------------------------

def _driver_parser(**kw) -> argparse.ArgumentParser:
    """The flags beside the launcher's fixed ones: what a tranche's
    ``driver_args`` may hold for an in-weights run."""
    p = argparse.ArgumentParser(add_help=False, **kw)
    p.add_argument("--unbatched", action="store_true",
                   help="evaluation episodes one at a time (same actions, slower)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--grid", default=None,
                   help="the grid file (default: B10's v2 for cloning, iw_ppo_grid_v1 "
                        "for PPO; a PPO grid's relative path is from the repository "
                        "root)")
    p.add_argument("--grid-config", default=None,
                   help="cloning: the configuration id (a tuning id's --gNN names it)")
    p.add_argument("--method-args", default=None,
                   help="ppo-ewc: the method's arguments, key=value,...")
    for flag in PPO_FLAGS.values():
        p.add_argument(flag, type=(int if flag in ("--ppo-epochs", "--ppo-minibatches")
                                   else float), default=None)
    p.add_argument("--init-log-kappa", type=float, default=None,
                   help="ppo: reset the heading spread to this before the run")
    p.add_argument("--freeze-spread", action=argparse.BooleanOptionalAction,
                   default=None, help="ppo, smoke runs: freeze the spread's global "
                                      "parameters, as train_navigate's freeze_log_std "
                                      "does (default: the parent's); refused for a "
                                      "state-dependent spread, which it cannot freeze")
    p.add_argument("--epsilon", type=float, default=None,
                   help="ppo: chance per store-allowed step of a random heading at speed 1")
    p.add_argument("--epsilon-anneal", type=int, default=None,
                   help="ppo: anneal epsilon linearly to 0 over this many episodes")
    return p


def _driver_opts(driver_args) -> argparse.Namespace:
    args = [str(a) for a in driver_args]
    try:
        opts, rest = _driver_parser(exit_on_error=False).parse_known_args(args)
    except argparse.ArgumentError as exc:
        raise P.ProtocolError(f"driver args {args}: {exc}") from None
    if rest:
        raise P.ProtocolError(f"driver args {args}: {rest} are not this driver's flags")
    return opts


def _parent_name(parent: P.Parent) -> tuple[str, ...]:
    return tuple(store.parse_run_id(parent.training).model.split("-")[1:])


def _plan(run_id: str, *, checkpoint: str | None, pretraining: str | None, stream: int,
          protocol_seed: int, n_arenas: int, episodes: int, driver_args=()):
    opts = _driver_opts(driver_args)
    rid = store.parse_run_id(run_id)
    if rid.shape != "protocol":
        raise P.ProtocolError(f"{run_id} is a {rid.shape} id, not a protocol run's")
    family = store.model_family(rid.model)
    if family not in FAMILIES:
        raise P.ProtocolError(f"{run_id}: this driver runs the in-weights agent, not "
                              f"{family!r}")
    if isinstance(episodes, bool) or not isinstance(episodes, int):
        raise P.ProtocolError(f"{run_id}: episodes {episodes!r}; this driver runs a "
                              "number of store-allowed episodes per arena")
    said = {"stream": (int(stream), rid.seed), "protocol seed": (protocol_seed,
                                                                 rid.protocol_seed),
            "arena count": (n_arenas, rid.n_arenas), "schedule": (episodes, rid.schedule)}
    wrong = [f"{k} {a!r} (the run id says {b!r})" for k, (a, b) in said.items() if a != b]
    if wrong:
        raise P.ProtocolError(f"{run_id}: " + "; ".join(wrong))
    if pretraining is None:
        raise P.ProtocolError(f"{run_id}: an in-weights test names its parent: "
                              "--pretraining <training id>@<label>")
    parent = P.resolve_parent(run_id, pretraining=pretraining, checkpoint=checkpoint)
    train_config = parent.manifest.get("config")
    if not isinstance(train_config, dict):
        raise P.ProtocolError(f"{run_id}: the parent training {parent.training}'s "
                              "manifest holds no config")
    spec = learner_spec(run_id, train_config, protocol_seed=protocol_seed,
                        n_arenas=n_arenas, driver_args=driver_args,
                        parent_name=_parent_name(parent))
    cfg = P.protocol_config(
        stream=stream, protocol_seed=protocol_seed, n_arenas=n_arenas, schedule=episodes,
        train_config=train_config, checkpoint=parent.path,
        adapter=describe_model(train_config, parent.path, spec), batched=not opts.unbatched,
        checkpoint_sha256=parent.sha256,
        train_kind=(parent.manifest.get("contract") or {}).get("kind"),
        pretraining=parent.pretraining, testset_kind=store.set_kind_of(rid))
    paper = rid.kind not in store.NONPAPER_KINDS
    fields = P.protocol_fields(
        cfg, contract_kind=f"{family}-protocol" if paper else None, model=family,
        method=spec["method_token"], parent_checkpoint=parent.path,
        note=None if paper else "smoke run: no contract check")
    return fields, parent


def plan_fields(run_id: str, *, checkpoint: str | None = None,
                pretraining: str | None = None, stream: int, protocol_seed: int,
                n_arenas: int, episodes: int, driver_args=()) -> dict:
    """The manifest fields this driver plans for an in-weights run, built
    from the store and the files alone (no weights, no GPU), so the launcher
    plans the config the driver plans again. ``driver_args`` may hold the
    flags of ``_driver_parser``; all but ``--device`` change the config."""
    return _plan(run_id, checkpoint=checkpoint, pretraining=pretraining, stream=stream,
                 protocol_seed=protocol_seed, n_arenas=n_arenas, episodes=episodes,
                 driver_args=driver_args)[0]


def label_mode_tranche(t, mode: str = "after_find", *, tranche: str | None = None,
                       note: str | None = None) -> dict:
    """A copy of tranche ``t`` (a loaded tranche mapping) whose protocol runs
    use label mode ``mode`` (B25): each run's ``method`` gains the mode's
    token (``er`` becomes ``er-af``), and nothing else changes, so every
    run keeps its parent, checkpoint, schedules, arenas, protocol seeds and
    its configuration (``--grid-config`` or ``grid_points``). The copy is
    named ``tranche`` (default: the source's name plus ``-af`` or
    ``-sil``) and carries no ``hold``: its run ids are not the source's.
    Raises ValueError on a run that is not an iw or meta protocol run, has
    no method, has a PPO method, already names a label mode, or asks a
    mode its kind does not take (contract ``labels.test_time``)."""
    import copy as _copy

    tokens = {v: k for k, v in contract.LABEL_MODE_TOKENS.items()}
    if mode not in tokens:
        raise ValueError(f"label mode {mode!r}: one of {sorted(tokens)}")
    modes = contract.load()["labels"]["test_time"]["modes"]
    out = {k: _copy.deepcopy(v) for k, v in t.items() if k not in ("hold", "runs")}
    out["tranche"] = tranche or f"{t['tranche']}-{tokens[mode]}"
    out["note"] = note or (f"{t.get('note') or t['tranche']}, under label mode {mode} "
                           f"(B25; copy of {t['tranche']})")
    runs = []
    for i, r in enumerate(t["runs"]):
        where = f"{t['tranche']} run {i}"
        if "pretraining" not in r:
            raise ValueError(f"{where}: not a protocol run")
        family = r.get("model") or store.model_family(
            store.parse_run_id(str(r["pretraining"]).split("@", 1)[0]).model)
        method = r.get("method")
        if not isinstance(method, str) or not method:
            raise ValueError(f"{where}: no method to add the label mode to")
        if method in PPO_TOKENS or method.startswith("ppo-"):
            raise ValueError(f"{where}: {method} is a PPO method; PPO takes no labels")
        if contract.split_label_mode(method)[1] != "oracle":
            raise ValueError(f"{where}: {method} already names a label mode")
        if mode not in modes.get(f"{family}-protocol", ["oracle"]):
            raise ValueError(f"{where}: a {family}-protocol run takes no label mode {mode}")
        r2 = _copy.deepcopy(r)
        r2["method"] = f"{method}-{tokens[mode]}"
        runs.append(r2)
    out["runs"] = runs
    return out


def label_mode_tranche_text(path, mode: str = "after_find", **kw) -> str:
    """``label_mode_tranche`` of the tranche file ``path``, as the text of
    a tranche file: a comment naming the source file and its sha256, then
    the YAML. Write it beside the source:

        python -c "from analysis.paper_memory import inweights_adapter as IW; import sys; \\
        sys.stdout.write(IW.label_mode_tranche_text(sys.argv[1]))" \\
        analysis/paper_memory/tranches/T2-iw-panelB-cloning.yaml \\
        > analysis/paper_memory/tranches/T2-iw-panelB-cloning-af.yaml
    """
    import hashlib
    from pathlib import Path

    import yaml

    raw = Path(path).read_bytes()
    t = yaml.safe_load(raw)
    new = label_mode_tranche(t, mode, **kw)
    head = (f"# {new['tranche']}: {Path(path).name} (sha256 "
            f"{hashlib.sha256(raw).hexdigest()[:16]}) with every run under label mode "
            f"{mode}\n# (B25; plan §7 decision 3, changed 12-10). Each run keeps the "
            f"source's configuration;\n# only the method token gains its label-mode token. "
            f"See the source for why each\n# configuration was chosen.\n")
    return head + yaml.safe_dump(new, sort_keys=False, default_flow_style=None, width=100)


def check_iw_model_is_planned(model: InWeightsModel, config: dict, parent: P.Parent,
                              adapter: InWeightsAdapter) -> None:
    """The loaded model and the adapter are the ones the config planned: the
    file is the parent checkpoint, the model kept the sha256 of the bytes its
    weights came from, its config is the parent's recorded config (up to its
    derived fields), and the adapter describes itself as ``config`` says.
    ``iw_run`` passes the store manifest's config when the run is planned,
    so the adapter is checked against what the store holds.

    A sha256 that differs from the parent's record (the file written again
    after the load) is not refused here: a refusal before ``P.execute``
    would leave a planned run planned, which the launcher reads as refused
    and does not plan again. ``P.execute`` compares ``loaded_sha256`` with
    the sha256 the store records at the move to running and ends the run
    failed with cause parent_changed, which the launcher plans again."""
    if os.path.realpath(model.checkpoint) != os.path.realpath(parent.path):
        raise P.ProtocolError(f"the loaded model is {model.checkpoint}, not {parent.path}, "
                              f"the file {parent.training} recorded")
    if model.checkpoint_sha256 is None:
        raise P.ProtocolError("the model keeps no sha256 of the bytes its weights came "
                              "from; load it with InWeightsModel.load")
    changed = store.config_changes(config["train_config"], model.raw_config,
                                   parent.manifest.get("derived"))
    if changed:
        raise P.ProtocolError(f"the checkpoint {parent.path}'s config differs from "
                              f"{parent.training}'s recorded config in {changed[:6]}")
    live = adapter.describe()
    keys = live.pop("config_keys")
    planned = dict(config["adapter"])
    live.pop("checkpoint")
    planned.pop("checkpoint", None)
    bad = [k for k, v in keys.items() if config.get(k) != v]
    if live != planned or bad:
        raise P.ProtocolError(f"the adapter describes itself as {live} (differing keys "
                              f"{bad}), but the config planned {planned}")


def _end_if_parent_changed_since_plan(run_id: str, m0: dict | None, cfg: dict,
                                      parent: P.Parent) -> None:
    """End a planned run failed with cause parent_changed when its parent
    recorded a different file since the plan (the planned config's
    checkpoint_sha256 is not the parent's record now). Since round 15 item
    6d ``P.execute`` runs the same check for every adapter
    (``P.end_if_parent_changed_since_plan``); this driver runs it first,
    before the model load, the xi scaffold check and
    ``check_iw_model_is_planned``, any of which would refuse it first (B14
    round 4). Raises store.ParentChanged after the end."""
    if m0 is None or m0.get("status") != "planned":
        return
    P.end_if_parent_changed_since_plan(run_id, cfg, parent=parent.training)


def iw_run(run_id: str, *, checkpoint: str | None = None, pretraining: str | None = None,
           stream: int, protocol_seed: int, n_arenas: int, episodes: int,
           driver_args=(), model: InWeightsModel | None = None, xi=None,
           log: str | None = None, grid=None) -> dict:
    """Plan and run one in-weights protocol run into the store; see
    ``plan_fields`` and ``protocol.execute``. ``model`` reuses a loaded model
    across runs in one process (each run trains its own copy); ``xi`` the xi
    tables (default: ``xi_tables.load`` for the run's set); ``grid`` the grid
    arm's tables (default: ``grid_tables.load``, B23)."""
    P.set_numerics()
    fields, parent = _plan(run_id, checkpoint=checkpoint, pretraining=pretraining,
                           stream=stream, protocol_seed=protocol_seed, n_arenas=n_arenas,
                           episodes=episodes, driver_args=driver_args)
    cfg = fields["config"]
    d = paths.run_dir(run_id)
    m0 = store.read_manifest(d) if (d / store.MANIFEST).exists() else None
    planned = m0.get("config") if m0 is not None else None
    # First, before the model load, the xi load and the scaffold check, any
    # of which would refuse a parent written again with another config or
    # scaffold before the run could end parent_changed (B14 round 4).
    _end_if_parent_changed_since_plan(run_id, m0, cfg, parent)
    opts = _driver_opts(driver_args)
    if model is None:
        model = InWeightsModel.load(parent.path, device=opts.device)
    kind = P.config_set_kind(cfg)
    if cfg["arm"] == "xi" and xi is None:
        from . import xi_tables
        xi = xi_tables.load(stream, kind, protocol_seed, n_arenas)
    if cfg["arm"] == "xi":
        # Tables passed in are checked too (B14 round 3, S1).
        from . import xi_tables
        xi_tables.check_xi_scaffold(model.cfg, xi)
    if cfg["arm"] == "grid":
        # B23: the grid arm's tables, checked as xi's are.
        from . import grid_tables
        if grid is None:
            grid = grid_tables.load(stream, kind, protocol_seed, n_arenas)
        grid_tables.check_grid_scaffold(model.cfg, grid)
    adapter = InWeightsAdapter(model, cfg["learner_config"], stream=stream,
                               protocol_seed=protocol_seed, xi=xi,
                               log_path=paths.run_dir(run_id) / LEARNER_LOG, grid=grid)
    check_iw_model_is_planned(model, planned if planned is not None else cfg, parent,
                              adapter)
    specs = testsets.load(stream, protocol_seed, kind, n_arenas)
    arenas = P.build_arenas(specs, model.cfg.env, model.cfg.agent.movement_mode,
                            cfg["goal_radius"])
    threads = torch.get_num_threads()
    if model.device.type == "cpu":
        torch.set_num_threads(cfg["adapter"]["cpu_threads"])
    try:
        return P.execute(run_id, adapter, arenas, cfg, contract_kind=fields["contract_kind"],
                         model=fields["model"], method=fields["method"], note=fields["note"],
                         parent_checkpoint=fields["parent_checkpoint"],
                         batched=not opts.unbatched, log=log,
                         loaded_sha256=model.checkpoint_sha256)
    finally:
        adapter.close()
        torch.set_num_threads(threads)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m analysis.paper_memory.inweights_adapter",
        parents=[_driver_parser()],
        description="Run one in-weights protocol run into the results store "
                    "(PM_ROOT overrides the store's root).")
    p.add_argument("--run-id", required=True)
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--pretraining", required=True,
                   help="the parent as <training id>@<label>")
    p.add_argument("--stream", type=int, required=True)
    p.add_argument("--protocol-seed", type=int, required=True)
    p.add_argument("--n-arenas", type=int, required=True)
    p.add_argument("--episodes", type=int, required=True)
    p.add_argument("--log", default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args, _ = build_parser().parse_known_args(argv)
    family = store.model_family(store.parse_run_id(args.run_id).model)
    if family == "meta":
        # B17: a meta-protocol run goes through meta.py's driver, which checks
        # the parent and fills in its inner learner before calling iw_run.
        raise P.ProtocolError(f"{args.run_id}: this command line runs {MODEL!r} tests; a "
                              "meta test runs as python -m analysis.paper_memory.meta")
    fixed = {"--run-id", "--checkpoint", "--pretraining", "--stream", "--protocol-seed",
             "--n-arenas", "--episodes", "--log"}
    driver_args, i = [], 0
    while i < len(argv):
        a = argv[i]
        key = a.split("=", 1)[0]
        if key in fixed:
            i += 1 if "=" in a else 2
            continue
        driver_args.append(a)
        i += 1
    t0 = time.time()
    m = iw_run(args.run_id, checkpoint=args.checkpoint, pretraining=args.pretraining,
               stream=args.stream, protocol_seed=args.protocol_seed,
               n_arenas=args.n_arenas, episodes=args.episodes, driver_args=driver_args,
               log=args.log)
    gpu = ""
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        gpu = (f"  gpu={torch.cuda.get_device_name()}  max_allocated="
               f"{torch.cuda.max_memory_allocated() / 2 ** 30:.3f}GB  max_reserved="
               f"{torch.cuda.max_memory_reserved() / 2 ** 30:.3f}GB")
    print(f"[inweights] {m['run_id']}  {m['status']}  env_steps={m['env_steps']}  "
          f"wall={time.time() - t0:.1f}s{gpu}  dir={paths.run_dir(m['run_id'])}",
          flush=True)
    return 0


__all__ = ["ADAPTER_VERSION", "AFTER_FIND_RULE", "AGENTHASH_PPO", "CLONE_TOKENS",
           "CloneLearner", "INPUT_CHANNELS", "InWeightsAdapter", "InWeightsModel",
           "LABEL_MODES", "LABEL_MODE_RULES", "LABEL_RULE", "SELF_IMITATION_RULE",
           "after_find_mask", "label_mode_tranche", "label_mode_tranche_text",
           "CPU_THREADS", "LEARNER_LOG", "LEARNER_SEED_TAG", "MOTION_FIELDS", "PPOLearner",
           "PPO_RECORD_MOTION", "PPO_RECORD_STATS", "PPO_TOKENS",
           "STORE_MIN", "StateDigest", "StateDigestAudit", "check_iw_model_is_planned",
           "check_supported", "clone_token", "cpu_record", "derived_seed",
           "describe_model", "flatten_rnns", "iw_run",
           "learner_spec", "load_ppo_grid", "main", "plan_fields", "seeded_torch",
           "select_config", "select_ppo_config"]

if __name__ == "__main__":
    sys.exit(main())
