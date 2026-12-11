"""The in-context agent at test: its protocol adapter (B14).

Runbook §3.3 (the in-context column) and §4.4, plan §2.6. The in-context agent
is B13's ``NavAgent`` with memory off, the polar head and a 3-layer GRU,
trained on lifetimes (``rollout/lifetime.py``): its recurrent state runs
through every trial of a lifetime and is the only place a goal can live. At
test its weights are frozen and the state carries across the protocol:

- ``begin_episode``: a store-allowed episode runs on the true state; an
  evaluation episode runs on a copy of it.
- ``end_episode``: a store-allowed episode's final state becomes the true
  state; an evaluation episode's copy is dropped. Nothing is ever "stored"
  (``end_episode`` returns False), since there is no memory module.
- ``block_boundary``: the weights are checked against their digest at the
  load (``InContextModel.weights_sha256``), as at ``begin_block`` and at the
  run's end (``finish``).
- batched evaluation (per update: one episode per seen arena; after a block:
  20 per seen arena) starts every row from its own copy of the true state, in
  one forward pass per step, and the protocol continues from the true state.
- ``fingerprint``: the true state, and the weights, their gradients, their
  requires-grad flags, train/eval mode and the plain attributes of every
  submodule (the polar head's spread clamps), as B11 guards them.

The state is None before the first store-allowed step, as a lifetime starts
(``run_lifetime(h0=None)``), and the GRU reads None as zeros.

**Inputs, exactly as B13's training lifetimes build them** (the acceptance
test, ``tests/test_b14_incontext.py``, and the GPU job in the build notes).
At every step the policy input is ``channels.build_policy_input`` over the
channels ``channel_specs`` gives for the checkpoint's config, from the
driver's ``Obs``: the current reward (goal reward at the goal by the env's
L2 predicate, minus the time penalty elsewhere), the previous reward, the
previous action as the env took it, the previous realised displacement
(float64 cast to float32), the view, and in the ξ arms ξ at the env's
snapped cell (``xi_tables``, B18) with no scaling: ``NavAgent.forward``
multiplies the ξ slice by its ``encoded_state_scale`` buffer (B13's unit
variance) as it does in training. At every trial start the driver zeroes the
previous reward, action and displacement and faces the agent north, as
``collect_rollout`` does at the start of every rollout, and the state is
carried, as ``run_lifetime`` passes ``h_rnn = h_final`` of the trial before.
A trial ends at the goal with that step's forward pass taken into the state
and its action not taken, as ``freeze_done_state`` freezes a row after its
at-goal step under the ends-on-goal contract (no teleport, no state reset:
``--no-reset_state_on_teleport``); a trial that does not arrive ends after
the cap's last action, and the truncation bootstrap's forward pass is not
taken into the state, in training or here.

What differs from training, by design: start cells come from
``testsets.start_cell`` (training draws them from the vec env's generator),
actions are sampled from the episode's own numpy stream
(``agenthash_adapter.sample_actions``; training samples with torch), and
evaluation episodes are capped at 100 steps. Training-only knobs do not run
at test: the teacher (``teacher_beta``), the PPO arm's ε-greedy exploration
(``epsilon_explore``) and the aided arm's decode head, which is an
auxiliary output the action never reads (``goal_disp_head``); it is loaded,
and the fingerprint covers it.

The arms (contract ``ictx-protocol``'s train kinds): the main arms (noxi and
ξ, any width; ``ictx-train``), the aided arm (``xi-aided``,
``ictx-aided-train``) and the PPO arm (``ictx-ppo-train``, and
``ictx-ppo-tune`` on the tuning sets). B23 adds the grid arm (``grid``,
``ictx-train``): the grid code the encoder reads, from B23's per-arena
tables (``grid_tables``) at the env's snapped cell, unscaled, in place of ξ;
``NavAgent.forward`` multiplies its slice by ``grid_code_scale``.
``check_supported`` refuses anything
this adapter does not run exactly: a memory, the grid-code input beside ξ or
an auxiliary loss (D6's grid-aided fallback), an input channel outside
``INPUT_CHANNELS``, a
training-only input dropout, a recurrent state of more than one tensor, an
annealed spread clamp, and movement other than continuous.

Store integration mirrors B11 (``inweights_adapter``): ``plan_fields`` builds
the manifest fields from the store and the files alone for the launcher; the
run reads the checkpoint its parent training recorded for the run id's label
(a step target such as ``16M``, or ``final``); a run whose parent recorded a
different file since the plan ends failed with cause ``parent_changed``
before it starts, and one whose file changed after the load ends the same way
(``P.execute``'s ``loaded_sha256``); every other end carries its cause.

    python -m analysis.paper_memory.incontext_adapter \\
        --run-id T4-ictx-gru512-xi-s42@final--30x200--p3 --stream 42 \\
        --protocol-seed 3 --n-arenas 30 --episodes 200

``--episodes k10pass`` runs the training structure out to the run's arenas
(``protocol.run_k10pass``, plan §2.6 one-variable test 2).
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import hashlib
import io
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from . import contract, paths, store, testsets, xi_tables
from . import protocol as P
from .agenthash_adapter import sample_actions
from .inweights_adapter import StateDigest, flatten_rnns, state_items_policy
from .protocol import EVAL, STORE, Adapter, Arena, EpisodeResult, Obs

ADAPTER_VERSION = 1
MODEL = "ictx"
#: The policy inputs this adapter builds (the contract's inputs, every arm;
#: ``grid_code`` is the grid arm's, B23).
INPUT_CHANNELS = frozenset({"current_reward", "prev_reward", "prev_action",
                            "prev_displacement", "sensory", "encoded_state",
                            "grid_code"})
#: The arms of the run id and whether each reads xi.
ARM_READS_XI = {"noxi": False, "xi": True, "xi-aided": True, "grid": False}
STATE_RULE = ("one recurrent state for the whole run, None (zeros) before the first "
              "store-allowed step: a store-allowed episode runs on it and its final "
              "state is kept; every evaluation episode runs on its own copy, which is "
              "dropped; the arrival step's forward pass is taken into the state, the "
              "truncation bootstrap's is not (run_lifetime with freeze_done_state)")
INPUT_RULE = ("channels.build_policy_input over channel_specs(checkpoint config) from "
              "the driver's Obs: current reward, previous reward, previous action, "
              "previous displacement (float64 to float32), the view, and xi from the "
              "xi tables at the env's snapped cell, unscaled (NavAgent.forward applies "
              "encoded_state_scale); the driver zeroes the previous inputs at every "
              "episode start, as collect_rollout does at every trial start")
#: B23: the grid arm's input rule. The other arms keep INPUT_RULE, which
#: their planned configs record.
INPUT_RULE_GRID = ("channels.build_policy_input over channel_specs(checkpoint config) "
                   "from the driver's Obs: current reward, previous reward, previous "
                   "action, previous displacement (float64 to float32), the view, and "
                   "the grid code from the grid tables (B23) at the env's snapped cell, "
                   "unscaled (NavAgent.forward applies grid_code_scale); the driver "
                   "zeroes the previous inputs at every episode start, as "
                   "collect_rollout does at every trial start")
NOT_AT_TEST = ("teacher (teacher_beta), epsilon-greedy exploration (epsilon_explore) and "
               "the decode head (goal_disp_head, an output the action never reads) are "
               "training-only and do not run")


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
    """Refuse a checkpoint config this adapter does not run exactly; every
    problem in one ValueError."""
    from hopfield_nav.memory import backend as memory_backend
    from hopfield_nav.policy import channels

    a = cfg.agent
    problems = []
    if not memory_backend.is_none(cfg):
        problems.append(f"memory backend {a.memory_backend!r} (the in-context agent has "
                        "no memory module)")
    if not getattr(a, "action_polar", False):
        problems.append("agent.action_polar is off (the in-context agent has the polar "
                        "head)")
    if a.movement_mode != "continuous":
        problems.append(f"movement_mode {a.movement_mode!r}")
    if getattr(a, "rnn_cell", "gru") not in ("rnn", "gru"):
        problems.append(f"rnn_cell {a.rnn_cell!r} (the state is one tensor)")
    if getattr(a, "input_grid_code", False) and (
            a.input_encoded_state or float(a.aux_disp_weight or 0.0) > 0
            or float(a.aux_goal_weight or 0.0) > 0):
        # B23 runs the grid arm, the grid code alone; D6's grid-aided
        # fallback (with xi or an auxiliary loss) is not run.
        problems.append("input_grid_code beside xi or an auxiliary loss (D6's "
                        "grid-aided fallback is not run)")
    if getattr(a, "input_grid_code", False) and not getattr(a, "grid_code_unit_var",
                                                            False):
        # B23: the grid arm reads the code at unit variance (contract arm grid)
        problems.append("input_grid_code without grid_code_unit_var (the grid arm "
                        "reads the grid code at unit variance)")
    if getattr(a, "recurrent_memory_checkpoint", "") or getattr(a, "trainable_memory",
                                                                 False):
        problems.append("a recurrent or trainable memory")
    if (getattr(a, "log_kappa_max_end", None) is not None
            or int(getattr(a, "log_kappa_anneal_updates", 0) or 0) > 0):
        problems.append("an annealed spread clamp (log_kappa_max_end, "
                        "log_kappa_anneal_updates): the clamp at the checkpoint's update "
                        "is not in its weights")
    try:
        names = {s.name for s in channels.channel_specs(a, 1, cfg.env.observation_size)}
    except ValueError as exc:
        names = set()
        problems.append(f"input channels: {exc}")
    extra = sorted(names - INPUT_CHANNELS)
    if extra:
        problems.append(f"input channels {extra}")
    drops = {"obs_dropout": getattr(cfg, "obs_dropout", 0.0),
             "hopfield.place_dropout": getattr(cfg.hopfield, "place_dropout", 0.0),
             "hopfield.heading_dropout": getattr(cfg.hopfield, "heading_dropout", 0.0)}
    for k, v in drops.items():
        if float(v or 0.0) > 0:
            problems.append(f"{k} {v} (a training-only input dropout)")
    if int(getattr(cfg.hopfield, "alias_mod", 0) or 0) != 0:
        problems.append(f"hopfield.alias_mod {cfg.hopfield.alias_mod} (the xi tables "
                        "assume 0)")
    if problems:
        raise ValueError("the in-context adapter does not implement: " + "; ".join(problems))


def reads_xi(cfg) -> bool:
    return bool(cfg.agent.input_encoded_state)


def reads_grid(cfg) -> bool:
    """B23: the grid arm's checkpoint reads the grid code."""
    return bool(getattr(cfg.agent, "input_grid_code", False))


def check_arm(cfg, arm: str) -> None:
    """The run id's arm and the checkpoint agree: noxi reads no xi, xi and
    xi-aided read it, only xi-aided has a decode head, and only grid (B23)
    reads the grid code."""
    if arm not in ARM_READS_XI:
        raise P.ProtocolError(f"arm {arm!r}: this adapter runs {sorted(ARM_READS_XI)}")
    if ARM_READS_XI[arm] != reads_xi(cfg):
        raise P.ProtocolError(f"the run id is the {arm} arm, but the checkpoint "
                              f"{'reads' if reads_xi(cfg) else 'does not read'} xi")
    if (arm == "grid") != reads_grid(cfg):
        raise P.ProtocolError(f"the run id is the {arm} arm, but the checkpoint "
                              f"{'reads' if reads_grid(cfg) else 'does not read'} the "
                              "grid code")
    if arm == "grid" and not getattr(cfg.agent, "grid_code_unit_var", False):
        raise P.ProtocolError("the run id is the grid arm, but the checkpoint reads the "
                              "grid code without its unit-variance scale "
                              "(grid_code_unit_var is off)")
    aided = float(getattr(cfg.agent, "aux_disp_weight", 0.0) or 0.0) > 0
    if aided != (arm == "xi-aided"):
        raise P.ProtocolError(f"the run id is the {arm} arm, but the checkpoint's "
                              f"aux_disp_weight is {cfg.agent.aux_disp_weight}")


def describe_model(train_config, checkpoint) -> dict:
    """What ``InContextAdapter.describe()`` gives for a checkpoint whose
    config is ``train_config``, built without the weights so the launcher can
    plan the run. ``config_keys`` go to the config's top level."""
    from hopfield_nav.policy import channels

    tc = _train_cfg(train_config)
    check_supported(tc)
    xi = reads_xi(tc)
    a = tc.agent
    # B23: the grid arm names its tables; the other arms' records are as they
    # were before the key existed.
    grid = ({"grid_source": "grid_tables (B23) at the env's float64 position"}
            if reads_grid(tc) else {})
    return {"name": InContextAdapter.name, "version": ADAPTER_VERSION,
            "checkpoint": str(checkpoint),
            "inputs": [s.name for s in channels.channel_specs(
                a, int(a.encoded_state_dim or 0) if xi else 0, tc.env.observation_size)],
            "xi_source": ("xi_tables (B18) at the env's float64 position" if xi
                          else None),
            **grid,
            "network": {"cell": getattr(a, "rnn_cell", "gru"),
                        "layers": int(a.num_rnn_layers), "hidden": int(a.hidden_size)},
            "state": STATE_RULE,
            "input_rule": INPUT_RULE_GRID if reads_grid(tc) else INPUT_RULE,
            "not_at_test": NOT_AT_TEST,
            "sampling": "numpy Generator.vonmises / .beta per episode stream",
            "evaluation": "every evaluation episode from a copy of the true state; the "
                          "fingerprint covers the state and the weights",
            "config_keys": {"carry_state": True, "blockend_from_state_copies": True}}


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------

class InContextModel:
    """A loaded in-context checkpoint: its config and the agent, frozen
    (eval mode, no gradients). One model serves several runs in a process:
    each adapter keeps its own state and never changes the weights."""

    def __init__(self, *, cfg, agent, device, raw_config=None, checkpoint="",
                 embed_dim: int | None = None, checkpoint_sha256: str | None = None,
                 meta: dict | None = None):
        check_supported(cfg)
        self.cfg = cfg
        self.agent = agent.eval()
        for p in self.agent.parameters():
            p.requires_grad_(False)
        flatten_rnns(self.agent)
        self.device = torch.device(device)
        self.raw_config = raw_config
        self.checkpoint = str(checkpoint)
        self.checkpoint_sha256 = checkpoint_sha256
        if embed_dim is None:
            embed_dim = int(cfg.agent.encoded_state_dim or 0) if reads_xi(cfg) else 0
        self.embed_dim = int(embed_dim)
        self.meta = dict(meta or {})
        #: sha256 of the weights as loaded (``weights_digest``); every run
        #: checks the weights against it at each block start and boundary and
        #: at its end (``check_weights``; round 2, S7).
        self.weights_sha256 = weights_digest(self.agent)

    def check_weights(self, where: str) -> None:
        """Raise ``protocol.FingerprintChanged`` if the weights are not the
        ones loaded."""
        now = weights_digest(self.agent)
        if now != self.weights_sha256:
            raise P.FingerprintChanged(
                f"{where}: the in-context agent's weights changed since the load "
                f"(sha256 {self.weights_sha256[:16]} at the load, {now[:16]} now)")

    @classmethod
    def load(cls, checkpoint, device: str = "cuda") -> "InContextModel":
        """The checkpoint's own config and weights (``load_agent``). The file
        is read once, and ``checkpoint_sha256`` is the sha256 of exactly the
        bytes the weights came from."""
        from hopfield_nav.evaluation.checkpoint_io import cfg_from_checkpoint, load_agent

        dev = torch.device(device if str(device) == "cpu" or torch.cuda.is_available()
                           else "cpu")
        data = Path(checkpoint).read_bytes()
        ck = torch.load(io.BytesIO(data), map_location="cpu", weights_only=False)
        cfg = cfg_from_checkpoint(copy.deepcopy(ck["config"]))
        check_supported(cfg)
        embed = int(cfg.agent.encoded_state_dim or 0) if reads_xi(cfg) else 0
        if reads_xi(cfg) and embed <= 0:
            raise ValueError(f"{checkpoint}: a xi arm whose config records no xi width")
        agent = load_agent(cfg, ck["agent_state_dict"], embed, dev)
        meta = {k: ck.get(k) for k in ("step_target", "cum_env_steps", "cum_episodes",
                                       "update") if ck.get(k) is not None}
        return cls(cfg=cfg, agent=agent, device=dev, raw_config=ck["config"],
                   checkpoint=checkpoint, embed_dim=embed,
                   checkpoint_sha256=hashlib.sha256(data).hexdigest(), meta=meta)


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def policy_input(specs, obs: list, xi, device, grid=None) -> torch.Tensor:
    """x, (B, 1, input_dim), from the driver's ``Obs`` (``INPUT_RULE``).

    ``xi`` is one set's xi tables, or a list of them with one entry per row
    (the arena-identity probe batches lifetimes of several sets). ``grid``
    is the grid arm's tables (B23), one set's or a list as ``xi``."""
    from hopfield_nav.evaluation.protocols import env_xy_float
    from hopfield_nav.policy import channels

    B, f32 = len(obs), torch.float32
    prev_action = np.stack([np.asarray(o.prev_action, dtype=np.float32) for o in obs])
    if prev_action.shape != (B, 2):
        raise ValueError(f"prev_action has shape {prev_action.shape}, the policy reads "
                         f"{(B, 2)}")
    disp = np.stack([np.asarray(o.prev_displacement, dtype=np.float32) for o in obs])
    values = {
        "current_reward": torch.tensor([[o.reward] for o in obs], device=device, dtype=f32),
        "prev_reward": torch.tensor([[o.prev_reward] for o in obs], device=device,
                                    dtype=f32),
        "prev_action": torch.from_numpy(prev_action).to(device),
        "prev_displacement": torch.from_numpy(disp).view(B, 2).to(device),
        "sensory": torch.from_numpy(np.stack([o.view for o in obs])).float().to(device),
    }
    if xi is not None:
        tables = list(xi) if isinstance(xi, (list, tuple)) else [xi] * B
        if len(tables) != B:
            raise ValueError(f"{len(tables)} xi tables for {B} rows")
        values["encoded_state"] = torch.from_numpy(np.stack(
            [t.at(o.arena.index, env_xy_float(o.env)) for t, o in zip(tables, obs)])
        ).float().to(device)
    if grid is not None:
        tables = list(grid) if isinstance(grid, (list, tuple)) else [grid] * B
        if len(tables) != B:
            raise ValueError(f"{len(tables)} grid tables for {B} rows")
        values["grid_code"] = torch.from_numpy(np.stack(
            [t.at(o.arena.index, env_xy_float(o.env)) for t, o in zip(tables, obs)])
        ).float().to(device)
    return channels.build_policy_input(specs, values, batch_size=B).unsqueeze(1)


def weights_digest(module: torch.nn.Module) -> str:
    """sha256 over the module's state dict: every entry's name, dtype, shape
    and bytes, in the state dict's order."""
    h = hashlib.sha256()
    for name, t in module.state_dict().items():
        t = t.detach()
        h.update(f"{name}\x1f{t.dtype}\x1f{tuple(t.shape)}\x1e".encode())
        h.update(t.cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
                 if t.numel() else b"")
    return h.hexdigest()


def _module_scalars(module: torch.nn.Module) -> list:
    """The plain scalar attributes of every submodule (the polar head's
    spread clamps and speed range live there, outside the state dict)."""
    out = []
    for name, m in module.named_modules():
        for k, v in sorted(vars(m).items()):
            if not k.startswith("_") and (v is None or type(v) in (bool, int, float, str)):
                out.append((f"{name}.{k}", repr(v)))
    return out


# ---------------------------------------------------------------------------
# The adapter
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class _Episode:
    arena: Arena
    mode: str
    h: torch.Tensor | None


class InContextAdapter(Adapter):
    """One protocol run of the in-context agent. See the module docstring."""

    name = "incontext"
    supports_batch = True
    supports_k10pass = True

    def __init__(self, model: InContextModel, *, xi=None, grid=None):
        from hopfield_nav.policy import channels

        self.model = model
        self.cfg = model.cfg
        self.device = model.device
        self.policy = model.agent
        if reads_xi(self.cfg) and xi is None:
            raise P.ProtocolError("a xi arm needs its xi tables")
        self.xi = xi if reads_xi(self.cfg) else None
        if reads_grid(self.cfg) and grid is None:
            raise P.ProtocolError("the grid arm needs its grid tables")
        self.grid = grid if reads_grid(self.cfg) else None
        self.specs = channels.channel_specs(self.cfg.agent, model.embed_dim,
                                            self.cfg.env.observation_size)
        if int(self.policy.rnn.input_size) != sum(s.width for s in self.specs):
            raise P.ProtocolError(f"the policy reads {self.policy.rnn.input_size} inputs, "
                                  f"the channels give {sum(s.width for s in self.specs)}")
        self.n_layers = int(self.cfg.agent.num_rnn_layers)
        self.hidden = int(self.cfg.agent.hidden_size)
        self.h: torch.Tensor | None = None      # the true state (None: zeros)
        self.block: int | None = None
        self.n_store = 0                         # store-allowed episodes played
        self.n_state_steps = 0                   # forward passes taken into the state
        self._ep: _Episode | None = None
        self._batch: dict | None = None
        self._digest = StateDigest()

    # -- what the run records -------------------------------------------

    def describe(self) -> dict:
        return describe_model(self.model.raw_config if self.model.raw_config is not None
                              else self.cfg, self.model.checkpoint)

    def run_record(self) -> dict:
        out = {"checkpoint": self.model.checkpoint, "device": str(self.device),
               "checkpoint_meta": self.model.meta}
        if self.device.type == "cuda":
            out["gpu"] = torch.cuda.get_device_name(self.device)
        if self.xi is not None:
            meta = dict(getattr(self.xi, "meta", {}) or {})
            meta.pop("arenas", None)
            out["xi_tables"] = meta
        if self.grid is not None:
            meta = dict(getattr(self.grid, "meta", {}) or {})
            meta.pop("arenas", None)
            out["grid_tables"] = meta
        return out

    def fingerprint(self) -> str:
        tensors, scalars = [], []
        state_items_policy(self.policy, tensors, scalars)
        tensors.append(("state.h", self.h))
        scalars += _module_scalars(self.policy)
        scalars.append(("adapter", self.block, self.n_store, self.n_state_steps))
        return self._digest(tensors, scalars)

    # -- the state ------------------------------------------------------

    def state(self) -> torch.Tensor | None:
        """A copy of the true state, (layers, 1, hidden), or None before the
        first store-allowed step (for tests and the probe)."""
        return None if self.h is None else self.h.detach().clone()

    def _copies(self, n: int) -> torch.Tensor:
        if self.h is None:
            return torch.zeros(self.n_layers, n, self.hidden, device=self.device)
        return self.h.expand(self.n_layers, n, self.hidden).clone()

    # -- blocks ---------------------------------------------------------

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
        self.model.check_weights(f"block {k}'s start")
        self.block = int(k)

    def block_boundary(self, k: int) -> None:
        """The in-context agent has no block hooks; the weights are checked
        against their digest at the load (S7)."""
        self.model.check_weights(f"block {k}'s boundary")

    def finish(self) -> None:
        """The weights are still the ones loaded (S7)."""
        self.model.check_weights("the run's end")

    # -- one episode at a time ------------------------------------------

    def begin_episode(self, arena: Arena, start, mode: str) -> None:
        if mode == STORE:
            if self.block is None or arena.index > self.block:
                raise P.ProtocolError(f"a store-allowed episode in arena {arena.index} "
                                      f"during block {self.block}")
            self._ep = _Episode(arena=arena, mode=mode, h=self.h)
        else:
            self._ep = _Episode(arena=arena, mode=mode,
                                h=None if self.h is None else self.h.clone())

    def _forward(self, x: torch.Tensor, h):
        """The policy's forward pass: (move, store, value, h_next)."""
        return self.policy(x, h)

    def _input(self, obs: list) -> torch.Tensor:
        """``policy_input`` for these steps; the grid arm passes its tables
        (B23), the other arms call it as before B23."""
        if self.grid is None:
            return policy_input(self.specs, obs, self.xi, self.device)
        return policy_input(self.specs, obs, self.xi, self.device, grid=self.grid)

    def _sample(self, move, obs: list) -> np.ndarray:
        return sample_actions(move, [o.rng for o in obs])

    @torch.no_grad()
    def act(self, obs: Obs) -> np.ndarray:
        ep = self._ep
        if ep is None or ep.mode != obs.mode:
            raise P.ProtocolError(f"an {obs.mode} step outside an {obs.mode} episode")
        x = self._input([obs])
        out = self._forward(x, ep.h)
        ep.h = out[3]
        if ep.mode == STORE:
            self.n_state_steps += 1
        return self._sample(out[0], [obs])[0]

    def end_episode(self, mode: str, result: EpisodeResult) -> bool:
        ep, self._ep = self._ep, None
        if ep is None or ep.mode != mode:
            raise P.ProtocolError(f"an {mode} episode ended that did not begin")
        if mode == STORE:
            self.h = ep.h
            self.n_store += 1
        return False

    # -- batched evaluation ---------------------------------------------

    def begin_eval_batch(self, arenas, starts) -> None:
        self._batch = {"h": self._copies(len(arenas))}

    @torch.no_grad()
    def act_batch(self, obs: list, rows: np.ndarray) -> np.ndarray:
        if any(o.mode != EVAL for o in obs):
            raise P.ProtocolError("batched steps are evaluation steps")
        idx = torch.as_tensor(rows, dtype=torch.long, device=self.device)
        h = self._batch["h"][:, idx].contiguous()
        out = self._forward(self._input(obs), h)
        self._batch["h"][:, idx] = out[3]
        return self._sample(out[0], obs)

    def end_eval_batch(self, results) -> None:
        self._batch = None


# ---------------------------------------------------------------------------
# Planning and running one run
# ---------------------------------------------------------------------------

def _driver_parser(**kw) -> argparse.ArgumentParser:
    """The flags beside the launcher's fixed ones: what a tranche's
    ``driver_args`` may hold for an in-context run."""
    p = argparse.ArgumentParser(add_help=False, **kw)
    p.add_argument("--unbatched", action="store_true",
                   help="evaluation episodes one at a time (same actions up to float "
                        "rounding, slower)")
    p.add_argument("--device", default="cuda")
    return p


def _driver_opts(driver_args) -> argparse.Namespace:
    args = [str(a) for a in driver_args]
    try:
        opts, rest = _driver_parser(exit_on_error=False).parse_known_args(args)
    except argparse.ArgumentError as exc:
        raise P.ProtocolError(f"driver args {args}: {exc}") from None
    if rest:
        raise P.ProtocolError(f"driver args {args}: {rest} are not this driver's flags "
                              "(--unbatched, --device)")
    return opts


def parse_episodes(v) -> int | str:
    """A schedule as the launcher passes it: a positive number of
    store-allowed episodes per arena, or a schedule name (``k10pass``)."""
    if isinstance(v, bool):
        raise P.ProtocolError(f"episodes {v!r}")
    if isinstance(v, int):
        return v
    s = str(v)
    if s.isdigit() and not s.startswith("0"):
        return int(s)
    if s in P.SCHEDULE_NAMES:
        return s
    raise P.ProtocolError(f"episodes {v!r} is neither a positive number nor one of "
                          f"{P.SCHEDULE_NAMES}")


def protocol_train_kinds() -> tuple[str, ...]:
    return tuple(contract.load()["kinds"]["ictx-protocol"]["train_kinds"])


def _plan(run_id: str, *, checkpoint: str | None, pretraining: str | None, stream: int,
          protocol_seed: int, n_arenas: int, episodes, driver_args=()):
    opts = _driver_opts(driver_args)
    rid = store.parse_run_id(run_id)
    if rid.shape != "protocol":
        raise P.ProtocolError(f"{run_id} is a {rid.shape} id, not a protocol run's")
    if store.model_family(rid.model) != MODEL:
        raise P.ProtocolError(f"{run_id}: this driver runs the in-context agent, not "
                              f"{store.model_family(rid.model)!r}")
    episodes = parse_episodes(episodes)
    said = {"stream": (int(stream), rid.seed),
            "protocol seed": (protocol_seed, rid.protocol_seed),
            "arena count": (n_arenas, rid.n_arenas), "schedule": (episodes, rid.schedule)}
    wrong = [f"{k} {a!r} (the run id says {b!r})" for k, (a, b) in said.items() if a != b]
    if wrong:
        raise P.ProtocolError(f"{run_id}: " + "; ".join(wrong) + ". A model is tested on "
                              "its own stream, and the id names the run")
    parent = P.resolve_parent(run_id, pretraining=pretraining, checkpoint=checkpoint)
    parent_model = store.parse_run_id(parent.training).model
    if parent_model != rid.model:
        # The store lets a method test (iw-ewc-pre) read a training named after
        # its family (iw-pre); the in-context agent has no method (round 2, S9).
        raise P.ProtocolError(f"{run_id}: the model part {rid.model!r} is not the parent "
                              f"{parent.training}'s {parent_model!r}. The in-context agent "
                              "takes no method, so a test reads its own training's model")
    train_config = parent.manifest.get("config")
    if not isinstance(train_config, dict):
        raise P.ProtocolError(f"{run_id}: the parent training {parent.training}'s "
                              "manifest holds no config")
    train_kind = (parent.manifest.get("contract") or {}).get("kind")
    paper = rid.kind not in store.NONPAPER_KINDS
    if paper and train_kind not in protocol_train_kinds():
        raise P.ProtocolError(f"{run_id}: the parent {parent.training} trained under "
                              f"{train_kind!r}, not one of {protocol_train_kinds()}")
    check_arm(_train_cfg(train_config), rid.arm)
    cfg = P.protocol_config(
        stream=stream, protocol_seed=protocol_seed, n_arenas=n_arenas, schedule=episodes,
        train_config=train_config, checkpoint=parent.path,
        adapter=describe_model(train_config, parent.path), batched=not opts.unbatched,
        checkpoint_sha256=parent.sha256, train_kind=train_kind,
        pretraining=parent.pretraining, testset_kind=store.set_kind_of(rid))
    fields = P.protocol_fields(
        cfg, contract_kind="ictx-protocol" if paper else None, model=MODEL,
        parent_checkpoint=parent.path,
        note=None if paper else "smoke run: no contract check")
    if episodes == P.K10PASS:
        problems = P.k10pass_store_problems(fields)
        if problems:
            raise P.ProtocolError(
                f"{run_id}: the store refuses the per_update record a {P.K10PASS} run "
                "writes (one row per trial, no per-update evaluation), so the run would "
                "fail at its end, after its GPU time. The store says:\n  "
                + "\n  ".join(problems))
    return fields, parent


def plan_fields(run_id: str, *, checkpoint: str | None = None,
                pretraining: str | None = None, stream: int, protocol_seed: int,
                n_arenas: int, episodes, driver_args=()) -> dict:
    """The manifest fields this driver plans for an in-context run, built
    from the store and the files alone (no weights, no GPU), so the launcher
    plans the config the driver plans again. ``episodes`` is a number of
    store-allowed episodes per arena or ``k10pass``; ``driver_args`` may hold
    ``--unbatched`` (it changes the config) and ``--device``."""
    return _plan(run_id, checkpoint=checkpoint, pretraining=pretraining, stream=stream,
                 protocol_seed=protocol_seed, n_arenas=n_arenas, episodes=episodes,
                 driver_args=driver_args)[0]


def check_ictx_model_is_planned(model: InContextModel, config: dict, parent: P.Parent,
                                adapter: InContextAdapter) -> None:
    """The loaded model and the adapter are the ones the config planned: the
    file is the parent checkpoint, the model kept the sha256 of the bytes its
    weights came from, its config is the parent's recorded config (up to its
    derived fields), and the adapter describes itself as ``config`` says. A
    sha256 that differs from the parent's record is left to ``P.execute``
    (cause parent_changed), as B11 leaves it."""
    if os.path.realpath(model.checkpoint) != os.path.realpath(parent.path):
        raise P.ProtocolError(f"the loaded model is {model.checkpoint}, not {parent.path}, "
                              f"the file {parent.training} recorded")
    if model.checkpoint_sha256 is None:
        raise P.ProtocolError("the model keeps no sha256 of the bytes its weights came "
                              "from; load it with InContextModel.load")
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


def ictx_run(run_id: str, *, checkpoint: str | None = None, pretraining: str | None = None,
             stream: int, protocol_seed: int, n_arenas: int, episodes, driver_args=(),
             model: InContextModel | None = None, xi=None, log: str | None = None,
             grid=None) -> dict:
    """Plan and run one in-context protocol run into the store; see
    ``plan_fields`` and ``protocol.execute``. ``model`` reuses a loaded model
    across runs in one process (each run has its own state); ``xi`` the xi
    tables (default: ``xi_tables.load`` for the run's set); ``grid`` the grid
    arm's tables (default: ``grid_tables.load``, B23)."""
    P.set_numerics()
    fields, parent = _plan(run_id, checkpoint=checkpoint, pretraining=pretraining,
                           stream=stream, protocol_seed=protocol_seed, n_arenas=n_arenas,
                           episodes=episodes, driver_args=driver_args)
    cfg = fields["config"]
    # P.execute runs the same check before it plans (round 15 item 6d). This
    # runs it first, before the model load, the xi load, the scaffold check
    # and check_ictx_model_is_planned, each of which would refuse a parent
    # written again with another config (or scaffold) before execute could
    # end the run parent_changed (rounds 3 and 4).
    P.end_if_parent_changed_since_plan(run_id, cfg, parent=parent.training)
    opts = _driver_opts(driver_args)
    if model is None:
        model = InContextModel.load(parent.path, device=opts.device)
    kind = P.config_set_kind(cfg)
    if reads_xi(model.cfg) and xi is None:
        xi = xi_tables.load(stream, kind, protocol_seed, n_arenas)
    if reads_xi(model.cfg):
        xi_tables.check_xi_scaffold(model.cfg, xi)
    if reads_grid(model.cfg):
        from . import grid_tables
        if grid is None:
            grid = grid_tables.load(stream, kind, protocol_seed, n_arenas)
        grid_tables.check_grid_scaffold(model.cfg, grid)
    adapter = InContextAdapter(model, xi=xi, grid=grid)
    d = paths.run_dir(run_id)
    m0 = store.read_manifest(d) if (d / store.MANIFEST).exists() else None
    planned = m0.get("config") if m0 is not None else None
    check_ictx_model_is_planned(model, planned if planned is not None else cfg, parent,
                                adapter)
    specs = testsets.load(stream, protocol_seed, kind, n_arenas)
    arenas = P.build_arenas(specs, model.cfg.env, model.cfg.agent.movement_mode,
                            cfg["goal_radius"])
    return P.execute(run_id, adapter, arenas, cfg, contract_kind=fields["contract_kind"],
                     model=fields["model"], method=fields["method"], note=fields["note"],
                     parent_checkpoint=fields["parent_checkpoint"],
                     batched=not opts.unbatched, log=log,
                     loaded_sha256=model.checkpoint_sha256)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m analysis.paper_memory.incontext_adapter",
        parents=[_driver_parser()],
        description="Run one in-context protocol run into the results store "
                    "(PM_ROOT overrides the store's root).")
    p.add_argument("--run-id", required=True)
    p.add_argument("--checkpoint", default=None,
                   help="the checkpoint file; default: the one the parent training "
                        "recorded for the run id's label, which this must be if given")
    p.add_argument("--pretraining", default=None,
                   help="the parent as <training id>@<label>; default: the run id's own "
                        "training")
    p.add_argument("--stream", type=int, required=True)
    p.add_argument("--protocol-seed", type=int, required=True)
    p.add_argument("--n-arenas", type=int, required=True)
    p.add_argument("--episodes", required=True,
                   help="store-allowed episodes per arena, or k10pass")
    p.add_argument("--log", default=None, help="Slurm log to link as the run's log")
    return p


FIXED_FLAGS = ("--run-id", "--checkpoint", "--pretraining", "--stream", "--protocol-seed",
               "--n-arenas", "--episodes", "--log")


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args, _ = build_parser().parse_known_args(argv)
    driver_args, i = [], 0
    while i < len(argv):
        a = argv[i]
        if a.split("=", 1)[0] in FIXED_FLAGS:
            i += 1 if "=" in a else 2
            continue
        driver_args.append(a)
        i += 1
    t0 = time.time()
    m = ictx_run(args.run_id, checkpoint=args.checkpoint, pretraining=args.pretraining,
                 stream=args.stream, protocol_seed=args.protocol_seed,
                 n_arenas=args.n_arenas, episodes=parse_episodes(args.episodes),
                 driver_args=driver_args, log=args.log)
    gpu = ""
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        gpu = (f"  gpu={torch.cuda.get_device_name()}  max_allocated="
               f"{torch.cuda.max_memory_allocated() / 2 ** 30:.3f}GB  max_reserved="
               f"{torch.cuda.max_memory_reserved() / 2 ** 30:.3f}GB")
    print(f"[incontext] {m['run_id']}  {m['status']}  env_steps={m['env_steps']}  "
          f"wall={time.time() - t0:.1f}s{gpu}  dir={paths.run_dir(m['run_id'])}",
          flush=True)
    return 0


__all__ = ["ADAPTER_VERSION", "ARM_READS_XI", "INPUT_CHANNELS", "INPUT_RULE",
           "InContextAdapter", "InContextModel", "MODEL", "NOT_AT_TEST", "STATE_RULE",
           "check_arm", "check_ictx_model_is_planned", "check_supported", "describe_model",
           "ictx_run", "main", "parse_episodes", "plan_fields", "policy_input",
           "protocol_train_kinds", "reads_grid", "reads_xi"]

if __name__ == "__main__":
    sys.exit(main())
