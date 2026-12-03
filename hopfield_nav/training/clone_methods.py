"""Continual-learning methods on the in-weights agent: the hook sequence (B10).

Paper memory runbook 4.2 and 3.3. After each store-allowed episode the
in-weights agent takes one cloning update with its method's hooks, and at each
block boundary the method's block hooks run. `CloneRunner` is that sequence,
written once, so every method is called the same way by whatever drives it
(B11's adapter, the smoke in `analysis/paper_memory/methods_smoke.py`, the
tests):

    runner = CloneRunner(agent, method, lr=1e-3, epochs=1)
    for k, arena in enumerate(arenas):
        runner.block_start(k)
        for each store-allowed episode in arena k:
            runner.set_task(k)        # a multi-head or XdG agent acts as arena k
            rollout = collector.collect_rollout(..., teacher_beta=0.0)
            losses = runner.learn(rollout, k)
        runner.block_end(k)

and for evaluation episodes, `runner.set_task(arena ids, one per row)` (only
task-conditioned agents need it; `needs_task_id` says which).

Inside `learn`, in the old suite's order (`training/rnn_sequential.py`):
`extra_batches` is asked for before `after_update` stores the new episode, so
a replayed episode is always older than the one driving the update; the
penalty and auxiliary terms are recomputed at every optimizer step from the
current parameters; `after_step` runs after every step (SI).

`load_inweights_agent` loads a B9 or B12 checkpoint and refuses any
architecture field the caller states that the checkpoint does not have, so a
command-line flag can neither be dropped nor override the checkpoint quietly
(the old `restore_arch_from_ckpt` pitfall, runbook 4.2).
"""
from __future__ import annotations

from collections import defaultdict

import torch

from ..continual.base import ContinualMethod, NoMethod, check_compatible
from ..continual.cost import COUNTER
from ..continual.policy_io import SPEED_WEIGHT, as_clone_batch
from ..policy.agent_rnn import set_agent_task
from ..updates.clone_inweights import clone_update


class CloneRunner:
    """One agent, one method, one optimizer, and the order of their hooks.

    The optimizer is Adam over the trainable parameters with fresh moments,
    as the old suite started every arm from its checkpoint.
    `reset_optimizer_each_block` clears Adam's moments at each boundary after
    the first (the old suite's tier-1 knob).
    `grid` is the record of the grid configuration the runner was built from
    (`analysis.paper_memory.method_grid.runner_for` sets it: the grid's name,
    version, file sha256 and the configuration id); `describe()` reports it,
    so a run's config says which grid version it used.
    """

    def __init__(self, agent, method: ContinualMethod | None = None, *,
                 lr: float, epochs: int = 1, n_minibatches: int = 1,
                 max_grad_norm: float = 1.0,
                 reset_optimizer_each_block: bool = False,
                 speed_weight: float = SPEED_WEIGHT,
                 grid: dict | None = None) -> None:
        self.agent = agent
        self.method = method or NoMethod()
        check_compatible(self.method, agent)
        sw = getattr(self.method, "speed_weight", speed_weight)
        if float(sw) != float(speed_weight):
            raise ValueError(
                f"method {self.method.name!r} weights the speed term by {sw} and "
                f"the cloning loss by {speed_weight}; they must agree, or the "
                "method's term is on another scale than the loss it guards")
        self.lr = float(lr)
        self.epochs = int(epochs)
        self.n_minibatches = int(n_minibatches)
        self.max_grad_norm = float(max_grad_norm)
        self.reset_optimizer_each_block = bool(reset_optimizer_each_block)
        self.speed_weight = float(speed_weight)
        self.grid = dict(grid) if grid is not None else None
        self.optimizer = torch.optim.Adam(
            [p for p in agent.parameters() if p.requires_grad], lr=self.lr)
        self.block: int | None = None

    def set_task(self, task) -> bool:
        """Tell a task-conditioned agent its task (an int, or one per row).
        Returns whether the agent is task-conditioned."""
        return set_agent_task(self.agent, task)

    def block_start(self, block: int) -> None:
        self.block = int(block)
        self.set_task(block)
        self.method.on_block_start(block, self.agent, None)
        if self.reset_optimizer_each_block and block > 0:
            # In place, so the parameter groups and the lr survive; only the
            # moment history goes (training/rnn_sequential.py).
            self.optimizer.state = defaultdict(dict)

    def learn(self, rollout, block: int) -> dict[str, float]:
        """One cloning update on `rollout` (a collector `RolloutBatch` or a
        `CloneBatch`) with the method's hooks."""
        if self.block != int(block):
            raise RuntimeError(f"learn(block={block}) without block_start({block})")
        self.set_task(block)
        agent, method = self.agent, self.method
        batch = as_clone_batch(rollout)
        extra = method.extra_batches(batch, block)
        losses = clone_update(
            agent, [batch] + list(extra), self.optimizer,
            epochs=self.epochs, n_minibatches=self.n_minibatches,
            max_grad_norm=self.max_grad_norm, speed_weight=self.speed_weight,
            penalty_fn=lambda: method.penalty(agent),
            aux_loss_fn=lambda: method.aux_loss(agent, batch, extra),
            on_step=lambda: method.after_step(agent))
        method.after_update(batch, block, agent)
        losses["n_replay_batches"] = float(len(extra))
        losses.update(COUNTER.snapshot())
        return losses

    def block_end(self, block: int) -> None:
        # The task again, as in block_start and learn: a batched evaluation
        # in between leaves one task id per row, and a method that runs a
        # forward here (EWC's Fisher) must run under this block's task.
        if self.block != int(block):
            raise RuntimeError(f"block_end({block}) without block_start({block})")
        self.set_task(block)
        self.method.on_block_end(block, self.agent, None)

    def describe(self) -> dict:
        arch = (self.agent.describe() if hasattr(self.agent, "describe")
                else {"arch": "rnn"})
        return {"method": self.method.describe(), "arch": arch,
                "lr": self.lr, "epochs": self.epochs,
                "n_minibatches": self.n_minibatches,
                "max_grad_norm": self.max_grad_norm,
                "reset_optimizer_each_block": self.reset_optimizer_each_block,
                "speed_weight": self.speed_weight,
                "grid": self.grid}


def _cfg_value(cfg, path: str):
    obj = cfg
    for part in path.split("."):
        if not hasattr(obj, part):
            raise KeyError(f"the checkpoint's config has no field {path!r}")
        obj = getattr(obj, part)
    return obj


def check_inweights_cfg(cfg, expect: dict | None = None) -> None:
    """Refuse a checkpoint config that is not an in-weights agent, or that
    differs from any architecture field the caller states.

    `expect` maps config paths (`"agent.hidden_size"`,
    `"agent.input_encoded_state"`, ...) to the values a caller was asked for,
    typically the flags typed on its command line. Every mismatch is listed in
    one error; nothing is taken from either side quietly."""
    from ..memory import backend as memory_backend
    bad = []
    if not memory_backend.is_none(cfg):
        bad.append(f"agent.memory_backend is {cfg.agent.memory_backend!r}, "
                   "not 'none' (an in-weights agent has no memory)")
    if not getattr(cfg.agent, "action_polar", False):
        bad.append("agent.action_polar is off (the in-weights agent has the "
                   "polar head)")
    for path, want in (expect or {}).items():
        have = _cfg_value(cfg, path)
        if have != want:
            bad.append(f"{path}: the checkpoint has {have!r}, asked for {want!r}")
    if bad:
        raise ValueError("checkpoint does not match:\n  " + "\n  ".join(bad))


def load_inweights_agent(path: str, device, *, expect: dict | None = None,
                         embed_dim: int | None = None):
    """`(cfg, agent, ckpt)` for a B9 or B12 checkpoint, in eval mode.

    The architecture comes from the checkpoint's own config and nowhere else;
    `expect` only checks it (`check_inweights_cfg`). `embed_dim` is xi's
    width, needed only by a xi arm whose config does not record it."""
    from ..evaluation.checkpoint_io import cfg_from_checkpoint, load_agent
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = cfg_from_checkpoint(ck["config"])
    check_inweights_cfg(cfg, expect)
    a = cfg.agent
    if a.input_encoded_state:
        recorded = int(getattr(a, "encoded_state_dim", 0) or 0)
        if embed_dim is None:
            if recorded <= 0:
                raise ValueError("a xi arm whose config does not record xi's "
                                 "width: pass embed_dim")
            embed_dim = recorded
        elif recorded and int(embed_dim) != recorded:
            raise ValueError(f"embed_dim {embed_dim} but the checkpoint records "
                             f"xi of width {recorded}")
    agent = load_agent(cfg, ck["agent_state_dict"], int(embed_dim or 0), device)
    return cfg, agent, ck


__all__ = ["CloneRunner", "check_inweights_cfg", "load_inweights_agent"]
