"""The in-weights agent's cloning update, with continual-learning hooks (B10).

Paper memory runbook 4.2: after each store-allowed episode the in-weights
agent takes one learning update, "the method's loss on the episode's labelled
steps, with its hooks". This is that update for `NavAgent` (memory off, the
polar head) and its task-conditioned wrappers in `policy/isolate.py`. It is
`bc_rnn_update`'s shape on the new agent:

    loss = cloning NLL on the episode (and any replayed episodes)
           + penalty_fn()        parameter-space terms (EWC, SI)
           + aux_loss_fn()       output-space terms (CLEAR, DER++, LwF)
    after each optimizer step: on_step()        (SI's path integral)

The cloning NLL is the pretraining's action term (`updates/sup.py`): the
heading's negative log-likelihood under the polar head plus `speed_weight`
(0.2) times the speed's, averaged over labelled alive steps. The value head is
not fitted: a cloning label is a move, and a value target is not a label (B10
decision; the PPO learner of B11 trains the critic). Each sequence runs from
the state it started in, which for an in-weights episode is zero.

Like `bc_rnn_update` it takes plain callables, so it imports no method; the
caller (`training/clone_methods.py`) composes the two.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Callable

import torch
import torch.nn as nn

from ..continual.cost import COUNTER
from ..continual.policy_io import (
    SPEED_WEIGHT, collate, forward_dist, masked_mean, step_logp)


def clone_nll(agent, obs, labels, mask, h0=None,
              speed_weight: float = SPEED_WEIGHT) -> torch.Tensor:
    """The cloning loss on a collated batch: masked mean over labelled steps
    of -(log p(heading) + speed_weight log p(speed))."""
    dist = forward_dist(agent, obs, h0)
    return -masked_mean(step_logp(dist, labels, speed_weight), mask)


def clone_update(
    agent: nn.Module,
    batches: list,
    optimizer: torch.optim.Optimizer,
    *,
    epochs: int = 1,
    n_minibatches: int = 1,
    max_grad_norm: float = 1.0,
    speed_weight: float = SPEED_WEIGHT,
    penalty_fn: Callable[[], torch.Tensor | None] | None = None,
    aux_loss_fn: Callable[[], torch.Tensor | None] | None = None,
    on_step: Callable[[], None] | None = None,
) -> dict[str, float]:
    """`epochs` passes over `batches` (the current episode first, then any
    replayed ones) in `n_minibatches` minibatches of sequences.

    Replayed sequences are concatenated with the current one, so a replayed
    episode weighs in by its number of labelled steps, as in the old suite.
    Returns the per-step means of each term, the loss at the first step
    (before any parameter moved) and the number of steps.

    The update runs with the agent in training mode, and the agent's mode is
    restored afterwards. The collector leaves the agent in eval mode, and
    cuDNN refuses an RNN backward in eval mode; `train_navigate` sets
    training mode before its update for the same reason. The in-weights
    agent has no dropout, so the mode changes no output.
    """
    was_training = agent.training
    agent.train()
    try:
        return _clone_update(agent, batches, optimizer, epochs=epochs,
                             n_minibatches=n_minibatches,
                             max_grad_norm=max_grad_norm,
                             speed_weight=speed_weight, penalty_fn=penalty_fn,
                             aux_loss_fn=aux_loss_fn, on_step=on_step)
    finally:
        agent.train(was_training)


def _clone_update(agent, batches, optimizer, *, epochs, n_minibatches,
                  max_grad_norm, speed_weight, penalty_fn, aux_loss_fn,
                  on_step) -> dict[str, float]:
    obs, labels, mask, h0 = collate(batches)
    if labels is None:
        raise ValueError("clone_update needs teacher labels on every batch "
                         "(collect with teacher_beta set)")
    N = obs.shape[0]
    n_mb = max(1, min(int(n_minibatches), N))
    mb = max(1, N // n_mb)
    params = [p for p in agent.parameters() if p.requires_grad]

    totals: dict[str, float] = defaultdict(float)
    first = None
    n_steps = 0
    for _ in range(int(epochs)):
        perm = torch.randperm(N, device=obs.device)
        for s in range(0, N, mb):
            idx = perm[s:s + mb]
            if idx.numel() == 0:
                continue
            mb_h0 = h0[:, idx].contiguous().detach() if h0 is not None else None
            COUNTER.add(obs[idx], backward=True)
            nll = clone_nll(agent, obs[idx], labels[idx], mask[idx], mb_h0,
                            speed_weight)
            loss = nll
            pen = penalty_fn() if penalty_fn is not None else None
            if pen is not None:
                loss = loss + pen
                totals["penalty"] += float(pen.detach())
            aux = aux_loss_fn() if aux_loss_fn is not None else None
            if aux is not None:
                loss = loss + aux
                totals["aux_loss"] += float(aux.detach())
            if first is None:
                first = float(loss.detach())
                totals["clone_nll_first"] = float(nll.detach())

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gn = nn.utils.clip_grad_norm_(params, max_grad_norm)
            optimizer.step()
            if on_step is not None:
                on_step()
            totals["clone_nll"] += float(nll.detach())
            totals["grad_norm"] += float(gn)
            n_steps += 1

    out = {k: (v if k == "clone_nll_first" else v / max(n_steps, 1))
           for k, v in totals.items()}
    out["loss_first"] = float(first) if first is not None else float("nan")
    out["clone_steps"] = float(n_steps)
    out["n_sequences"] = float(N)
    out["n_labelled"] = float(mask.sum())
    return out


__all__ = ["clone_nll", "clone_update"]
