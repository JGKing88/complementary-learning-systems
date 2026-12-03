"""Parameter-isolation policies: a head per task, and gated units per task.

The third family in the plan (section 4.3). Where replay changes *what the
update is trained on* and regularisation changes *how far parameters may
move*, isolation changes *which parameters a task uses at all*. Both policies
here need to be told which task they are in, at training time and at
evaluation time, which is a real cost and is recorded as one -- the Hopfield
store needs neither.

  `MultiHeadRNNAgent`  one shared recurrent trunk, one movement head per task.
  `XdGRNNAgent`        one shared everything, with a fixed random subset of
                       hidden units active per task (Masse et al., PNAS 2018).

The same two policies for paper memory's in-weights agent (B10), a `NavAgent`
with `--memory_backend none` and the polar movement head:

  `MultiHeadNavAgent`  one movement head (heading Linear and polar head) per
                       arena; trunk, value head and store head shared.
  `XdGNavAgent`        the same masks as `XdGRNNAgent` on the 1024 hidden
                       units, applied as masked rows of the RNN's weights.

`isolate_nav` builds either around a loaded agent. Both take one task id or
one per row, since the protocol evaluates every seen arena in one batch.

Neither is expected to win outright, and that is why they are worth running.
Multi-head bounds the family from one direction: its heads cannot interfere at
all, so whatever it fails to retain is forgetting in the shared trunk, and no
amount of head isolation will fix it. XdG bounds it from the other: it isolates
inside the trunk, at the price of giving each task a fraction of the units.
Between them they say how much of this problem is even addressable by allocating
parameters, which is the question the plan asks of the whole family.
"""
from __future__ import annotations

import copy
import warnings

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Bernoulli, Categorical, Normal
from torch.func import functional_call

from ..config import RNNAgentConfig
from .agent import NavAgent
from .agent_rnn import RNNAgent, act_from_forward
from .polar_head import PolarMove
from .recurrent import build_recurrent_core


class _MovementHead(nn.Module):
    """The output half of `RNNAgent`, on its own so there can be several.

    Deliberately mirrors `RNNAgent.__init__`'s head construction rather than
    generalising it: the parameter *names* have to stay `movement_head` /
    `movement_mean` / `movement_log_std` so a pretrained checkpoint's head
    tensors can be copied in by name, and so `HEAD_PREFIXES` in the driver keeps
    meaning what it says.
    """

    def __init__(self, cfg: RNNAgentConfig) -> None:
        super().__init__()
        self.cfg = cfg
        if cfg.movement_mode == "discrete":
            self.movement_head = nn.Linear(cfg.hidden_size, 4)
        else:
            self.movement_mean = nn.Linear(cfg.hidden_size, 2)
            self.movement_log_std = nn.Parameter(
                torch.full((2,), cfg.init_log_std))
            if cfg.freeze_log_std:
                self.movement_log_std.requires_grad = False

    def forward(self, features: torch.Tensor):
        if self.cfg.movement_mode == "discrete":
            return Categorical(logits=self.movement_head(features))
        mean = self.movement_mean(features)
        return Normal(mean, self.movement_log_std.exp().expand_as(mean))


def _head_tensors(state_dict: dict) -> dict:
    """The movement-head entries of an `RNNAgent` checkpoint.

    Raises rather than returning an empty dict, because an empty head loads
    without complaint into a `_MovementHead` with `strict=False` semantics
    nowhere in sight -- and a warm start that silently skipped the head would
    leave the policy at its random init while the run reported itself as
    pretrained.
    """
    head = {k: v for k, v in state_dict.items()
            if k.startswith(("movement_head", "movement_mean",
                             "movement_log_std"))}
    if not head:
        raise KeyError(
            "checkpoint has no movement head to copy; keys look like "
            f"{sorted(state_dict)[:6]}")
    return head


class _TaskConditioned(nn.Module):
    """Shared task bookkeeping: `set_task`, and the refusal to guess.

    Both policies below are useless without a task id and dangerous with the
    wrong one -- evaluating every env under task 0's head produces a curve that
    looks exactly like catastrophic forgetting, and nothing downstream could
    tell the difference. So there is no default: an agent asked to act before
    `set_task` raises.
    """

    def __init__(self, cfg: RNNAgentConfig, n_tasks: int) -> None:
        super().__init__()
        if n_tasks < 1:
            raise ValueError(f"n_tasks must be >= 1, got {n_tasks}")
        self.cfg = cfg
        self.n_tasks = int(n_tasks)
        self._task: int | None = None

    def set_task(self, task: int) -> None:
        if not 0 <= task < self.n_tasks:
            raise IndexError(
                f"task {task} out of range for {self.n_tasks} tasks")
        self._task = int(task)

    @property
    def task(self) -> int:
        if self._task is None:
            raise RuntimeError(
                f"{type(self).__name__} has no active task: call set_task(i) "
                "before acting. Defaulting to 0 would evaluate every env under "
                "one task's parameters, which is indistinguishable from "
                "forgetting.")
        return self._task

    @torch.no_grad()
    def act(
        self,
        x: torch.Tensor,
        h: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> dict:
        return act_from_forward(self, x, h, deterministic)


class MultiHeadRNNAgent(_TaskConditioned):
    """Shared GRU trunk, one movement head per task, selected by task id.

    The cheapest possible member of the isolation family, and the informative
    one precisely because it is partial. The heads are perfectly protected --
    task j's head receives no gradient while task i is training -- so any
    retention this fails to deliver is forgetting in the trunk, which every
    richer isolation scheme also has to solve. If a free task id plus perfect
    head isolation does not retain here, head-level isolation is not the answer
    and the family's remaining hope is isolation *inside* the trunk.

    The heads are tiny against the trunk: 258 parameters each against 73,728,
    so five tasks cost 2% more parameters than the baseline.
    """

    def __init__(self, cfg: RNNAgentConfig, input_dim: int,
                 n_tasks: int) -> None:
        super().__init__(cfg, n_tasks)
        self.rnn = build_recurrent_core(cfg, input_dim)
        self.heads = nn.ModuleList([_MovementHead(cfg) for _ in range(n_tasks)])

    #: For `freeze_trunk_params`, which otherwise looks for `movement_*` at the
    #: top level and would freeze every parameter this agent has.
    head_prefixes = ("heads.",)

    def forward(self, x: torch.Tensor, h: torch.Tensor | None = None) -> tuple:
        features, h_next = self.rnn(x, h)
        return self.heads[self.task](features), h_next

    def warm_start_from(self, state_dict: dict) -> None:
        """Load an `RNNAgent` checkpoint: trunk as-is, head copied to all tasks.

        Every task therefore begins from the same pretrained policy, which is
        what the single-head controls do and the only way the arms compare.
        """
        # Head first: a checkpoint that is not an `RNNAgent`'s fails both
        # loads, and "no movement head" names the actual problem where a GRU
        # shape mismatch only describes a symptom of it.
        head = _head_tensors(state_dict)
        trunk = {k[len("rnn."):]: v for k, v in state_dict.items()
                 if k.startswith("rnn.")}
        self.rnn.load_state_dict(trunk)
        for h in self.heads:
            h.load_state_dict(head)

    def describe(self) -> dict:
        n_head = sum(p.numel() for p in self.heads[0].parameters())
        return {
            "arch": "multihead",
            "n_tasks": self.n_tasks,
            "trunk_params": sum(p.numel() for p in self.rnn.parameters()),
            "head_params_each": n_head,
            "trainable_params": sum(p.numel() for p in self.parameters()
                                    if p.requires_grad),
        }


class XdGRNNAgent(_TaskConditioned):
    """Context-dependent gating: a fixed random subset of units per task.

    Masse et al. (PNAS 2018). Each task draws one binary mask over the hidden
    units, fixed for the run, with `1 - gating` of them active; the mask is
    applied to the recurrent state at *every* timestep, so a task's units are
    the only ones that carry its state and the only ones its head reads. Masks
    are drawn independently per task, so they overlap by chance rather than
    being carved disjointly -- that is the published scheme, and the overlap is
    what makes it a soft isolation rather than a hard partition.

    Applying the mask inside the recurrence is what makes this XdG rather than
    a masked readout, and it costs a Python loop over timesteps, because a
    cuDNN GRU cannot be interrupted between steps. The cost lands only on the
    BC update: rollout and evaluation already step the recurrence one
    observation at a time, so their loop is the same length it always was.

    One caveat that belongs next to the numbers rather than in a footnote: the
    pretrained checkpoint was trained with every unit available, so gating away
    80% of them hands this arm a broken policy at step 0, where the single-head
    controls start from a working one. That is inherent to combining XdG with a
    warm start rather than a flaw in either, and it is why the gating fraction
    is swept from mild to severe instead of being set at the paper's value.
    """

    def __init__(self, cfg: RNNAgentConfig, input_dim: int, n_tasks: int,
                 *, gating: float = 0.8, seed: int = 0) -> None:
        super().__init__(cfg, n_tasks)
        if not 0.0 <= gating < 1.0:
            raise ValueError(
                f"gating is the fraction of units held OFF and must be in "
                f"[0, 1), got {gating}")
        self.gating = float(gating)
        self.rnn = build_recurrent_core(cfg, input_dim)
        self.head = _MovementHead(cfg)

        # A dedicated generator, so the masks are a function of `seed` alone.
        # Drawing from the global RNG would make them depend on how many draws
        # the env construction happened to make first, and two runs that differ
        # only in an unrelated flag would get different masks.
        g = torch.Generator().manual_seed(int(seed))
        h = cfg.hidden_size
        n_active = max(1, int(round((1.0 - self.gating) * h)))
        masks = torch.zeros(n_tasks, h)
        for t in range(n_tasks):
            idx = torch.randperm(h, generator=g)[:n_active]
            masks[t, idx] = 1.0
        self.register_buffer("masks", masks)
        self.n_active = n_active

    head_prefixes = ("head.",)

    def forward(self, x: torch.Tensor, h: torch.Tensor | None = None) -> tuple:
        if x.dim() != 3:
            raise ValueError(
                f"XdGRNNAgent expects (B, T, input_dim), got {tuple(x.shape)}")
        mask = self.masks[self.task].view(1, 1, -1)     # broadcast over (L, B, H)
        B, T, _ = x.shape
        if h is None:
            h = x.new_zeros(self.rnn.num_layers, B, self.rnn.hidden_size)
        h = h * mask

        feats = []
        for t in range(T):
            _, h = self.rnn(x[:, t:t + 1], h)
            h = h * mask
            feats.append(h[-1])                         # top layer's state
        features = torch.stack(feats, dim=1)            # (B, T, hidden)
        return self.head(features), h

    def warm_start_from(self, state_dict: dict) -> None:
        """Load an `RNNAgent` checkpoint straight in; the mask does the rest."""
        head = _head_tensors(state_dict)
        trunk = {k[len("rnn."):]: v for k, v in state_dict.items()
                 if k.startswith("rnn.")}
        self.rnn.load_state_dict(trunk)
        self.head.load_state_dict(head)

    def describe(self) -> dict:
        overlap = float((self.masks @ self.masks.t()).fill_diagonal_(0).sum()
                        / max(1, self.n_tasks * (self.n_tasks - 1))
                        ) if self.n_tasks > 1 else 0.0
        return {
            "arch": "xdg",
            "n_tasks": self.n_tasks,
            "gating": self.gating,
            "units_active_per_task": self.n_active,
            "hidden_size": self.cfg.hidden_size,
            "mean_pairwise_overlap_units": overlap,
            "trainable_params": sum(p.numel() for p in self.parameters()
                                    if p.requires_grad),
        }


def warm_start(agent, state_dict: dict) -> None:
    """Load an `RNNAgent` checkpoint into whichever policy this is.

    `RNNAgent` takes it directly; the task-conditioned policies have to fan the
    head out or route around a hypernetwork, so they carry their own method.
    One function so the driver has one call site and cannot forget a case.
    """
    fn = getattr(agent, "warm_start_from", None)
    if fn is not None:
        fn(state_dict)
        return
    if isinstance(agent, RNNAgent):
        agent.load_state_dict(state_dict)
        return
    raise TypeError(
        f"{type(agent).__name__} has no warm_start_from and is not an "
        "RNNAgent; a checkpoint cannot be loaded into it.")


# ---------------------------------------------------------------------------
# Paper memory B10: the same two policies on the in-weights NavAgent
# ---------------------------------------------------------------------------
#
# The in-weights agent (runbook 4.2) is `NavAgent` with memory off: one ReLU
# RNN layer of 1024 units, the polar movement head (`movement_mean` gives the
# heading, `polar_head` its concentration and the speed's Beta), a value head
# and an unused store head. The wrappers below take a loaded agent (a B9
# checkpoint), copy it, and rebuild its forward with the task's parameters.
# They keep `NavAgent`'s interface -- `forward(x, h, return_features)` returning
# `(move_dist, store_dist, values, h_next)`, `get_action_and_value`, `.rnn`,
# `.cfg` -- so the rollout collector and the cloning update need no branch.
#
# Each takes its task id as an int (training, and evaluating one arena) or as
# one id per row (the protocol driver evaluates every seen arena in one
# batched forward pass, runbook 3.3).

ISOLATION_ARCHS: tuple[str, ...] = ("rnn", "multihead", "xdg")


def _check_inweights_agent(agent) -> None:
    """Refuse an agent whose forward the wrappers would not reproduce."""
    if not isinstance(agent, NavAgent):
        raise TypeError(f"expected a NavAgent, got {type(agent).__name__}")
    if agent.cfg.movement_mode != "continuous" or agent.polar_head is None:
        raise ValueError("the isolation wrappers need the polar movement head "
                         "(--action_polar), as every paper memory model has")
    if agent.polar_head.speed_const is not None:
        raise ValueError("the isolation wrappers do not support a frozen speed")
    if agent.head_mlp is not None:
        raise ValueError("the isolation wrappers do not support head_mlp_layers")
    if getattr(agent, "has_trainable_memory", False):
        raise ValueError("the isolation wrappers are for agents without memory")


def _scale_inputs(agent: NavAgent, x: torch.Tensor) -> torch.Tensor:
    """`NavAgent.forward`'s first step: xi at unit variance (B13), when on.

    Restated here because the wrappers run the trunk themselves. The tests
    pin each wrapper, at its starting point, to the wrapped agent's outputs
    bit for bit with and without xi, which is what would catch a drift."""
    sl = getattr(agent, "_xi_slice", None)
    if sl is None:
        return x
    a, b = sl
    return torch.cat([x[..., :a], x[..., a:b] * agent.encoded_state_scale,
                      x[..., b:]], dim=-1)


def _nav_heads(base: NavAgent, features: torch.Tensor):
    """The store distribution and the value, as `NavAgent.forward` makes them."""
    store = Bernoulli(logits=base.store_head(features).squeeze(-1))
    values = base.value_head(features).squeeze(-1)
    return store, values


class _NavTaskConditioned(nn.Module):
    """Task bookkeeping for the NavAgent wrappers: one id, or one per row.

    As `_TaskConditioned` above, there is no default task: acting before
    `set_task` raises, because evaluating every arena under one task's
    parameters looks exactly like forgetting.
    """

    def __init__(self, n_tasks: int) -> None:
        super().__init__()
        if n_tasks < 1:
            raise ValueError(f"n_tasks must be >= 1, got {n_tasks}")
        self.n_tasks = int(n_tasks)
        self._task: int | torch.Tensor | None = None

    def set_task(self, task) -> None:
        """An int for every row, or a sequence or tensor of one id per row."""
        if isinstance(task, bool):
            raise TypeError("a task id is an int, not a bool")
        if isinstance(task, (int, np.integer)):
            if not 0 <= int(task) < self.n_tasks:
                raise IndexError(
                    f"task {task} out of range for {self.n_tasks} tasks")
            self._task = int(task)
            return
        rows = torch.as_tensor(task, dtype=torch.long).flatten()
        if rows.numel() == 0:
            raise ValueError("an empty list of row tasks")
        if int(rows.min()) < 0 or int(rows.max()) >= self.n_tasks:
            raise IndexError(
                f"row tasks {rows.tolist()} out of range for {self.n_tasks} tasks")
        self._task = rows

    @property
    def task(self):
        if self._task is None:
            raise RuntimeError(
                f"{type(self).__name__} has no active task: call set_task "
                "before acting. Defaulting to 0 would evaluate every arena "
                "under one task's parameters, which is indistinguishable from "
                "forgetting.")
        return self._task

    def _row_tasks(self, batch: int, device) -> torch.Tensor:
        rows = self.task.to(device)
        if rows.numel() != batch:
            raise ValueError(f"{rows.numel()} row tasks for a batch of {batch}")
        return rows

    @property
    def rnn(self):
        """The trunk, for readers of `agent.rnn.input_size` (the collector)."""
        return self.base.rnn

    def get_action_and_value(self, *args, **kwargs) -> dict:
        """`NavAgent.get_action_and_value`, through this forward."""
        return NavAgent.get_action_and_value(self, *args, **kwargs)


class _PolarMovementHead(nn.Module):
    """One task's movement head: `NavAgent`'s `movement_mean` (the heading)
    and `polar_head` (concentration and speed), under the same names."""

    def __init__(self, movement_mean: nn.Module, polar_head: nn.Module) -> None:
        super().__init__()
        self.movement_mean = movement_mean
        self.polar_head = polar_head

    def forward(self, features: torch.Tensor) -> PolarMove:
        return self.polar_head(features, self.movement_mean(features))


class MultiHeadNavAgent(_NavTaskConditioned):
    """The in-weights agent with one movement head per task (arena).

    The trunk (the 1024-unit ReLU RNN), the value head and the store head are
    shared. The movement head is copied once per task from the loaded agent,
    so every task starts from the pretrained policy, as the old suite's
    multi-head arm did. In the B9 checkpoint that head is the heading's
    Linear (2 outputs) and the polar head's three state-dependent Linears
    (kappa, speed mu, speed nu), 5 x 1025 parameters. The wrapped agent's own
    movement head is removed, so no parameter sits unused.
    """

    head_prefixes = ("heads.",)

    def __init__(self, agent: NavAgent, n_tasks: int) -> None:
        _check_inweights_agent(agent)
        super().__init__(n_tasks)
        base = copy.deepcopy(agent)
        self.heads = nn.ModuleList([
            _PolarMovementHead(copy.deepcopy(base.movement_mean),
                               copy.deepcopy(base.polar_head))
            for _ in range(n_tasks)])
        base.movement_mean = None
        base.polar_head = None
        self.base = base
        self.cfg = base.cfg
        self.action_bounds = base.action_bounds
        self._lo, self._hi = self.heads[0].polar_head.lo, self.heads[0].polar_head.hi

    def _move(self, features: torch.Tensor) -> PolarMove:
        task = self.task
        if isinstance(task, int):
            return self.heads[task](features)
        rows = self._row_tasks(features.shape[0], features.device)
        shape = features.shape[:-1]
        parts = {k: features.new_empty(shape)
                 for k in ("theta", "kappa", "speed_mu", "speed_nu", "dir_norm")}
        for t in torch.unique(rows).tolist():
            sel = rows == t
            pm = self.heads[t](features[sel])
            for k in parts:
                parts[k][sel] = getattr(pm, k)
        return PolarMove(parts["theta"], parts["kappa"], parts["speed_mu"],
                         parts["speed_nu"], lo=self._lo, hi=self._hi,
                         dir_norm=parts["dir_norm"])

    def forward(self, x: torch.Tensor, h: torch.Tensor | None = None,
                return_features: bool = False) -> tuple:
        features, h_next = self.base.rnn(_scale_inputs(self.base, x), h)
        move = self._move(features)
        store, values = _nav_heads(self.base, features)
        if return_features:
            return move, store, values, h_next, features
        return move, store, values, h_next

    def describe(self) -> dict:
        return {
            "arch": "multihead",
            "n_tasks": self.n_tasks,
            "trunk_params": sum(p.numel() for p in self.base.rnn.parameters()),
            "head_params_each": sum(p.numel() for p in self.heads[0].parameters()),
            "trainable_params": sum(p.numel() for p in self.parameters()
                                    if p.requires_grad),
        }


class XdGNavAgent(_NavTaskConditioned):
    """Context-dependent gating (Masse et al. 2018) on the in-weights agent.

    As `XdGRNNAgent`: each task draws one fixed random subset of the hidden
    units, `1 - gating` of them active, from a generator seeded by `seed`
    alone; the mask multiplies the recurrent state at every step, so a task's
    units are the only ones that carry its state and the only ones the heads
    read.

    On a one-layer `nn.RNN` (ReLU or tanh, as the in-weights agent is) masking
    the state after each step is the same as running the cuDNN RNN with the
    masked units' rows of `weight_ih`, `weight_hh` and both biases set to
    zero: those units' pre-activations are then zero, and relu(0) = tanh(0)
    = 0, while the other units read only unmasked states. So a single task
    runs the whole sequence in one cuDNN call with masked weights
    (`torch.func.functional_call`), and its gradient reaches only the active
    units' rows, as in the step loop. Per-row tasks, and any other core, run
    the old step loop. A test pins the two paths to each other and to the
    step-by-step definition.

    The old caveat stands: the pretrained agent used every unit, so gating
    away most of them hands this arm a damaged policy at step 0.
    """

    def __init__(self, agent: NavAgent, n_tasks: int, *, gating: float = 0.8,
                 seed: int = 0) -> None:
        _check_inweights_agent(agent)
        super().__init__(n_tasks)
        if not 0.0 <= gating < 1.0:
            raise ValueError(
                f"gating is the fraction of units held OFF and must be in "
                f"[0, 1), got {gating}")
        self.gating = float(gating)
        self.base = copy.deepcopy(agent)
        self.cfg = self.base.cfg
        self.action_bounds = self.base.action_bounds
        # The masks exactly as XdGRNNAgent draws them, so a seed means the
        # same subsets in both.
        g = torch.Generator().manual_seed(int(seed))
        hidden = int(self.cfg.hidden_size)
        n_active = max(1, int(round((1.0 - self.gating) * hidden)))
        masks = torch.zeros(n_tasks, hidden)
        for t in range(n_tasks):
            idx = torch.randperm(hidden, generator=g)[:n_active]
            masks[t, idx] = 1.0
        self.register_buffer("masks", masks.to(next(self.base.parameters()).device))
        self.n_active = n_active
        rnn = self.base.rnn
        self.fused = (type(rnn) is nn.RNN and rnn.num_layers == 1
                      and rnn.nonlinearity in ("relu", "tanh"))

    head_prefixes = ("base.movement_mean.", "base.polar_head.")

    def _trunk(self, x: torch.Tensor, h: torch.Tensor | None):
        rnn = self.base.rnn
        B, T, _ = x.shape
        task = self.task
        if isinstance(task, int):
            m = self.masks[task]                            # (H,)
            mh = m.view(1, 1, -1)
        else:
            m = self.masks[self._row_tasks(B, x.device)]    # (B, H)
            mh = m.unsqueeze(0)
        if h is None:
            h = x.new_zeros(rnn.num_layers, B, rnn.hidden_size)
        h = h * mh
        if isinstance(task, int) and self.fused:
            masked = {name: (p * m[:, None] if p.dim() == 2 else p * m)
                      for name, p in rnn.named_parameters()}
            with warnings.catch_warnings():
                # cuDNN copies weights that are not one flat buffer, and says
                # so on every call; the copy is the point here.
                warnings.filterwarnings(
                    "ignore", message=".*not part of single contiguous chunk.*")
                return functional_call(rnn, masked, (x, h))
        feats = []
        for t in range(T):
            _, h = rnn(x[:, t:t + 1], h)
            h = h * mh
            feats.append(h[-1])
        return torch.stack(feats, dim=1), h

    def forward(self, x: torch.Tensor, h: torch.Tensor | None = None,
                return_features: bool = False) -> tuple:
        if x.dim() != 3:
            raise ValueError(
                f"XdGNavAgent expects (B, T, input_dim), got {tuple(x.shape)}")
        features, h_next = self._trunk(_scale_inputs(self.base, x), h)
        base = self.base
        move = base.polar_head(features, base.movement_mean(features))
        store, values = _nav_heads(base, features)
        if return_features:
            return move, store, values, h_next, features
        return move, store, values, h_next

    def describe(self) -> dict:
        overlap = float((self.masks @ self.masks.t()).fill_diagonal_(0).sum()
                        / max(1, self.n_tasks * (self.n_tasks - 1))
                        ) if self.n_tasks > 1 else 0.0
        return {
            "arch": "xdg",
            "n_tasks": self.n_tasks,
            "gating": self.gating,
            "units_active_per_task": self.n_active,
            "hidden_size": int(self.cfg.hidden_size),
            "mean_pairwise_overlap_units": overlap,
            "fused_trunk": self.fused,
            "trainable_params": sum(p.numel() for p in self.parameters()
                                    if p.requires_grad),
        }


def isolate_nav(agent: NavAgent, arch: str, n_tasks: int, *,
                gating: float = 0.8, seed: int = 0):
    """The in-weights policy `arch` asks for, built around a copy of a loaded
    agent.

    Every arch trains a copy and leaves `agent` as loaded: 'rnn' is a deep
    copy, and 'multihead' and 'xdg' copy it inside. So a driver that loads a
    checkpoint once and builds several runs from it starts every run from the
    checkpoint's weights. 'multihead' and 'xdg' need the number of tasks
    (arenas in the protocol run) and are told the task at every update and
    evaluation (`set_task`)."""
    if arch == "rnn":
        return copy.deepcopy(agent)
    if arch == "multihead":
        return MultiHeadNavAgent(agent, n_tasks)
    if arch == "xdg":
        return XdGNavAgent(agent, n_tasks, gating=gating, seed=seed)
    raise ValueError(f"unknown arch {arch!r}; known: {list(ISOLATION_ARCHS)}")


__all__ = ["ISOLATION_ARCHS", "MultiHeadNavAgent", "MultiHeadRNNAgent",
           "XdGNavAgent", "XdGRNNAgent", "isolate_nav", "warm_start"]
