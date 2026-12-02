"""Supervised update for idea 3 (GRID_MLP_NAV_PLAN §7.6).

The collector's teacher (``collect_rollout(teacher_beta=...)``) labels every
step with its move -- search before the goal is found, straight at it after --
and records the vector to the goal. This replays each sequence whole (a joined
visit sequence or a packed lifetime) from a zero state and fits:

- the policy to the teacher's move: negative log-likelihood under the policy's
  own distribution (the polar head's heading, plus its speed at
  ``speed_weight``), on labelled steps (not at the goal, alive);
- the displacement head (``AgentConfig.aux_disp_weight``) to the vector to the
  goal, in tens of cells, on steps where the goal was already known -- the
  dense signal that teaches the GRU to hold the goal and turn it, with the
  current grid code, into a direction;
- the value head to the rollout's own discounted returns, so a later PPO
  fine-tune starts from a critic of this policy.

Backpropagation runs through each whole sequence, so the error at every step
after a find reaches the step where the goal was seen.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from ..rollout.types import RolloutBatch
from .ppo import compute_gae


def sup_update(agent: nn.Module, rollouts: list[RolloutBatch], cfg,
               optimizer: torch.optim.Optimizer, *, epochs: int = 2,
               n_minibatches: int = 8, speed_weight: float = 0.2,
               value_weight: float = 0.5, accum_chunks: int = 1,
               value_lambda: float = 1.0) -> dict[str, float]:
    """``accum_chunks`` > 1 (B13) splits each minibatch's sequences into that
    many chunks and accumulates their gradients into one optimizer step, with
    every loss normalised by the whole minibatch's masks, so the step is the
    minibatch's own up to summation order. It bounds the memory of
    backpropagation through long lifetimes. 1 is the original path.

    ``value_lambda`` (B9) is the GAE lambda of the value head's targets. 1
    (default) is the discounted return every run so far trained on; B9 passes
    PPO's ``gae_lambda``, so the targets are PPO's own returns."""
    if int(accum_chunks) > 1:
        return _sup_update_accumulated(
            agent, rollouts, cfg, optimizer, epochs=epochs,
            n_minibatches=n_minibatches, speed_weight=speed_weight,
            value_weight=value_weight, accum_chunks=int(accum_chunks),
            value_lambda=value_lambda)
    for r in rollouts:
        if r.teacher_move_action is None or r.goal_disp is None:
            raise ValueError("sup_update needs the supervised teacher's labels "
                             "(collect_rollout(teacher_beta=...))")
    disp_w = float(getattr(agent, "aux_disp_weight", 0.0))

    def cat(name):
        return torch.cat([getattr(r, name) for r in rollouts], dim=0)

    obs = cat("obs")
    label = cat("teacher_move_action")
    lmask = cat("move_label_mask")
    gdisp = cat("goal_disp") / 10.0
    gknown = cat("goal_known")
    alive = torch.cat([r.alive_mask if r.alive_mask is not None
                       else torch.ones_like(r.rewards) for r in rollouts], dim=0)
    returns = torch.cat([compute_gae(r.rewards, r.values, r.bootstrap_value,
                                     cfg.gamma, float(value_lambda),
                                     alive=r.alive_mask)[1]
                         for r in rollouts], dim=0)
    lmask = lmask * alive
    dmask = gknown * alive

    N = obs.shape[0]
    mb = max(1, N // max(1, min(n_minibatches, N)))
    tot = {"act_nll": 0.0, "disp_loss": 0.0, "value_loss": 0.0,
           "dir_err_known_deg": 0.0, "dir_err_search_deg": 0.0, "grad_norm": 0.0}
    n_steps = 0
    for _ in range(int(epochs)):
        perm = torch.randperm(N, device=obs.device)
        for s in range(0, N, mb):
            idx = perm[s:s + mb]
            dist, _, values, _, feats = agent(obs[idx], return_features=True)
            lp = dist.log_prob(label[idx])
            if lp.dim() == 3:
                # Polar head: [heading, speed]; a Cartesian head: [x, y].
                lp = (lp[..., 0] + speed_weight * lp[..., 1]
                      if hasattr(dist, "theta") else lp.sum(-1))
            m = lmask[idx]
            act = -(lp * m).sum() / m.sum().clamp_min(1.0)
            vloss = (((values - returns[idx]) ** 2) * alive[idx]).sum() / alive[idx].sum().clamp_min(1.0)
            loss = act + value_weight * vloss
            if disp_w > 0 and agent.goal_disp_head is not None:
                dm = dmask[idx]
                derr = ((agent.goal_disp_head(feats) - gdisp[idx]) ** 2).sum(-1)
                dloss = (derr * dm).sum() / dm.sum().clamp_min(1.0)
                loss = loss + disp_w * dloss
            else:
                dloss = torch.zeros((), device=obs.device)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gn = nn.utils.clip_grad_norm_(agent.parameters(), cfg.max_grad_norm)
            optimizer.step()
            with torch.no_grad():
                # The policy's mean heading against the label, on steps where
                # the goal was known (returning) and where it was not (search).
                theta = getattr(dist, "theta", None)
                if theta is not None:
                    lab = torch.atan2(label[idx][..., 1], label[idx][..., 0])
                    err = torch.remainder(theta - lab + math.pi, 2 * math.pi) - math.pi
                    err = err.abs() * (180.0 / math.pi)
                    for key, w in (("dir_err_known_deg", m * gknown[idx]),
                                   ("dir_err_search_deg", m * (1 - gknown[idx]))):
                        tot[key] += float((err * w).sum() / w.sum().clamp_min(1.0))
            tot["act_nll"] += float(act.detach())
            tot["disp_loss"] += float(dloss.detach())
            tot["value_loss"] += float(vloss.detach())
            tot["grad_norm"] += float(gn)
            n_steps += 1
    out = {k: v / max(n_steps, 1) for k, v in tot.items()}
    out["sup_steps"] = float(n_steps)
    return out


def _sup_update_accumulated(agent, rollouts, cfg, optimizer, *, epochs,
                            n_minibatches, speed_weight, value_weight,
                            accum_chunks, value_lambda=1.0):
    """``sup_update`` with each minibatch run in ``accum_chunks`` pieces."""
    for r in rollouts:
        if r.teacher_move_action is None or r.goal_disp is None:
            raise ValueError("sup_update needs the supervised teacher's labels "
                             "(collect_rollout(teacher_beta=...))")
    disp_w = float(getattr(agent, "aux_disp_weight", 0.0))
    use_disp = disp_w > 0 and agent.goal_disp_head is not None

    def cat(name):
        return torch.cat([getattr(r, name) for r in rollouts], dim=0)

    obs = cat("obs")
    label = cat("teacher_move_action")
    gdisp = cat("goal_disp") / 10.0
    gknown = cat("goal_known")
    alive = torch.cat([r.alive_mask if r.alive_mask is not None
                       else torch.ones_like(r.rewards) for r in rollouts], dim=0)
    returns = torch.cat([compute_gae(r.rewards, r.values, r.bootstrap_value,
                                     cfg.gamma, float(value_lambda),
                                     alive=r.alive_mask)[1]
                         for r in rollouts], dim=0)
    lmask = cat("move_label_mask") * alive
    dmask = gknown * alive

    N = obs.shape[0]
    mb = max(1, N // max(1, min(n_minibatches, N)))
    tot = {"act_nll": 0.0, "disp_loss": 0.0, "value_loss": 0.0,
           "dir_err_known_deg": 0.0, "dir_err_search_deg": 0.0, "grad_norm": 0.0}
    n_steps = 0
    for _ in range(int(epochs)):
        perm = torch.randperm(N, device=obs.device)
        for s in range(0, N, mb):
            idx = perm[s:s + mb]
            # Denominators of the whole minibatch, so the chunks' gradients
            # sum to the minibatch's gradient.
            den_a = lmask[idx].sum().clamp_min(1.0)
            den_v = alive[idx].sum().clamp_min(1.0)
            den_d = dmask[idx].sum().clamp_min(1.0)
            w_known = (lmask[idx] * gknown[idx]).sum().clamp_min(1.0)
            w_search = (lmask[idx] * (1 - gknown[idx])).sum().clamp_min(1.0)
            act_s = v_s = d_s = 0.0
            err_k = err_s = 0.0
            optimizer.zero_grad(set_to_none=True)
            for c in torch.tensor_split(idx, min(accum_chunks, len(idx))):
                dist, _, values, _, feats = agent(obs[c], return_features=True)
                lp = dist.log_prob(label[c])
                if lp.dim() == 3:
                    lp = (lp[..., 0] + speed_weight * lp[..., 1]
                          if hasattr(dist, "theta") else lp.sum(-1))
                m = lmask[c]
                act = -(lp * m).sum() / den_a
                vloss = (((values - returns[c]) ** 2) * alive[c]).sum() / den_v
                loss = act + value_weight * vloss
                if use_disp:
                    derr = ((agent.goal_disp_head(feats) - gdisp[c]) ** 2).sum(-1)
                    dloss = (derr * dmask[c]).sum() / den_d
                    loss = loss + disp_w * dloss
                    d_s += float(dloss.detach())
                loss.backward()
                act_s += float(act.detach())
                v_s += float(vloss.detach())
                with torch.no_grad():
                    theta = getattr(dist, "theta", None)
                    if theta is not None:
                        lab = torch.atan2(label[c][..., 1], label[c][..., 0])
                        err = torch.remainder(theta - lab + math.pi, 2 * math.pi) - math.pi
                        err = err.abs() * (180.0 / math.pi)
                        err_k += float((err * m * gknown[c]).sum())
                        err_s += float((err * m * (1 - gknown[c])).sum())
            gn = nn.utils.clip_grad_norm_(agent.parameters(), cfg.max_grad_norm)
            optimizer.step()
            tot["act_nll"] += act_s
            tot["value_loss"] += v_s
            tot["disp_loss"] += d_s
            tot["dir_err_known_deg"] += err_k / float(w_known)
            tot["dir_err_search_deg"] += err_s / float(w_search)
            tot["grad_norm"] += float(gn)
            n_steps += 1
    out = {k: v / max(n_steps, 1) for k, v in tot.items()}
    out["sup_steps"] = float(n_steps)
    out["accum_chunks"] = float(accum_chunks)
    return out


__all__ = ["sup_update"]
