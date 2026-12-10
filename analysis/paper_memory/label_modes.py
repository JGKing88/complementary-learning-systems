"""The after_find label rule, for every cloning learner that tests or
meta-trains the in-weights agents (B25).

Plan §7 decision 3, changed 2026-12-10 (runbook §0.4): a cloning learner
trains on the oracle's labels only after the agent's own first arrival at
the goal in each arena. Before that the loss is masked, and no masked step
enters a replay buffer. The in-weights protocol driver applies it
(``inweights_adapter``, label mode ``after_find``, run-id method ``<m>-af``),
and the meta-learned agents' inner loop applies the same function, so the
two cannot drift apart. This module imports neither torch nor the store:
``meta.py`` can call it from the training loop.

``after_find_mask(mask, reached, found)`` decides one store-allowed episode
per row. Its contract:

- Inputs. ``mask`` is the oracle rule's step mask of the episodes, shape
  (R, L) (one row per episode) or (L,) (one episode), a torch tensor or a
  numpy array. It is 1 at each labelled step, a step taken from outside
  the goal radius. It is 0 at the arrival step, the observation within the
  radius, where the episode ends and no move is taken, and 0 at any padding
  after a row ended. ``reached`` is (R,) bool, or one bool for an (L,)
  mask: whether each episode ended on arrival at the goal, not at the step
  cap. ``found`` is (R,) bool, or None for no row: whether the row's agent
  arrived at this arena's goal in an earlier episode that could update it.
- The first find counts in the episode it happens in. That episode keeps
  every labelled step, from its first step to the one before the arrival,
  and so does every later episode in the arena, reached or not. An episode
  before the first find keeps none.
- The arrival step keeps its 0. The function only zeroes whole rows; it
  never adds a labelled step and never changes a kept row.
- Returns ``(kept, found_after)``: ``kept`` is ``mask`` with each row
  zeroed whose agent neither found the goal earlier nor reached it now (a
  new array or tensor of the same type, dtype, shape and device);
  ``found_after`` is ``found | reached`` (a bool array or tensor of the
  rows), which the caller keeps for the row's next episode in the arena.
- The caller keeps ``found`` per row and per arena, starts it at None (or
  all False) in each arena's first episode, and passes only episodes that
  may update the learner. An evaluation episode must not change it. In
  meta's lifetimes a RETURN trial takes no inner step and comes after the
  arena's FIRST and FOLLOW_UP trials, so whether it updates ``found``
  changes no inner step.
- A row whose kept mask sums to 0 must take no update and reach no
  method's buffer or hook. ``CloneLearner.learn`` returns before the runner
  on a zero mask. Meta's ``inner_step`` makes a row with ``mask.sum(1) == 0``
  inactive, so RowAdam does not step it.
- Labels can be computed at any time: they enter only the loss, and a
  zeroed row's labels enter nothing.
"""
from __future__ import annotations

import numpy as np


def _is_torch(x) -> bool:
    return type(x).__module__.split(".", 1)[0] == "torch"


def after_find_mask(mask, reached, found=None):
    """B25's after_find rule for one store-allowed episode per row; see the
    module docstring for the contract. Returns ``(kept, found_after)``."""
    if _is_torch(mask):
        import torch

        reached_t = torch.as_tensor(reached, device=mask.device).to(torch.bool)
        if found is None:
            found_t = torch.zeros_like(reached_t)
        else:
            found_t = torch.as_tensor(found, device=mask.device).to(torch.bool)
        if found_t.shape != reached_t.shape:
            raise ValueError(f"found has shape {tuple(found_t.shape)}, reached "
                             f"{tuple(reached_t.shape)}")
        if mask.dim() != reached_t.dim() + 1 or mask.shape[:-1] != reached_t.shape:
            raise ValueError(f"mask has shape {tuple(mask.shape)}; it needs one row of "
                             f"steps per episode of reached {tuple(reached_t.shape)}")
        keep = found_t | reached_t
        kept = torch.where(keep.unsqueeze(-1), mask, torch.zeros_like(mask))
        return kept, keep
    mask = np.asarray(mask)
    reached_a = np.asarray(reached, dtype=bool)
    found_a = np.zeros_like(reached_a) if found is None else np.asarray(found, dtype=bool)
    if found_a.shape != reached_a.shape:
        raise ValueError(f"found has shape {found_a.shape}, reached {reached_a.shape}")
    if mask.ndim != reached_a.ndim + 1 or mask.shape[:-1] != reached_a.shape:
        raise ValueError(f"mask has shape {mask.shape}; it needs one row of steps per "
                         f"episode of reached {reached_a.shape}")
    keep = found_a | reached_a
    kept = np.where(keep[..., None], mask, np.zeros_like(mask))
    return kept, keep


__all__ = ["after_find_mask"]
