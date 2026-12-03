"""How a continual-learning method reads a policy and a rollout (paper memory B10).

The methods in this package were written for the RNN baseline: `RNNAgent`,
whose forward returns `(dist, h)` with a Gaussian or categorical movement head,
trained on `RNNRolloutBatch`es. Paper memory's in-weights agent (runbook 4.2)
is `NavAgent` with memory off. Its forward returns `(move_dist, store_dist,
values, h)`, its movement head is the polar head (`PolarMove`: heading from a
von Mises, speed from a Beta on the step range), and the collector hands back a
`RolloutBatch` whose steps after an arrival are marked not alive. This module
holds the few places where the two differ, so that each method reads both the
same way.

The old suite's behaviour is not unchanged, and its numbers would change if
rerun. EWC draws a seed from its own generator at each block end and samples
the true Fisher's actions under a forked torch state seeded with it, so the
global stream after a Fisher pass differs from the old runs'. LwF, CLEAR,
DER++ and EWC now pass an `RNNRolloutBatch`'s `initial_h` to their forwards
(`distill.py`, `regularize.py`), where they used to start from a zero state,
so an old in-context rollout that carries a state into its episode gets
different targets and penalties.

`CloneBatch` is what the in-weights cloning loss needs from one episode, and
nothing else: the inputs, the teacher's labels, the mask of labelled alive
steps, and the recurrent state the episode started from (`None` for a zero
state, which is every in-weights episode: the state resets each episode). Its
field names are `RNNRolloutBatch`'s, so code that reads `obs`,
`teacher_move_action`, `move_label_mask` and `initial_h` reads either.

The speed weight. The in-weights cloning loss is the pretraining's action term
(`updates/sup.py`): the heading's negative log-likelihood plus 0.2 times the
speed's. Every method that compares two polar distributions, or takes a
log-likelihood of one, weights the speed factor the same way, so a method's
term stays on the scale of the loss it is added to (`SPEED_WEIGHT`).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.distributions import Beta, Normal, kl_divergence

from ..policy.polar_head import PolarMove, vonmises_kl
from ..rollout.types import RolloutBatch

#: The cloning loss's weight on the speed log-likelihood, relative to the
#: heading's: `sup_update`'s `speed_weight` default, which B9's pretraining ran.
SPEED_WEIGHT = 0.2


@dataclass
class CloneBatch:
    """One episode (or several, as rows) in the form the cloning loss reads.

    Shapes are (B, T, ...) with T trimmed to the last alive step of any row.
    `move_label_mask` is already the product of the teacher's label mask and
    the alive mask, so a reader never needs the alive mask separately.
    `teacher_move_action` is None for a rollout without teacher labels (a PPO
    rollout); the true-Fisher estimate of EWC needs no labels.
    """
    obs: torch.Tensor
    teacher_move_action: torch.Tensor | None
    move_label_mask: torch.Tensor
    initial_h: torch.Tensor | None = None

    @property
    def device(self) -> torch.device:
        return self.obs.device

    def to(self, device) -> "CloneBatch":
        def mv(t):
            return None if t is None else t.to(device)
        return CloneBatch(mv(self.obs), mv(self.teacher_move_action),
                          mv(self.move_label_mask), mv(self.initial_h))

    def nbytes(self) -> int:
        total = 0
        for t in (self.obs, self.teacher_move_action, self.move_label_mask,
                  self.initial_h):
            if torch.is_tensor(t):
                total += t.numel() * t.element_size()
        return total


def as_clone_batch(rollout, initial_h: torch.Tensor | None = None):
    """A `RolloutBatch` as a `CloneBatch`; anything else unchanged.

    A `CloneBatch` and the old suite's `RNNRolloutBatch` already have the
    fields the methods read, so they pass through as they are (the old suite's
    buffers keep holding the objects they always held). A `RolloutBatch` from
    the NavAgent collector is trimmed to its last alive step, detached, and
    its mask becomes labelled-and-alive; without teacher labels the mask is
    the alive mask. `initial_h` is the state the episode started from; the
    in-weights protocol resets the state every episode, so it is None.
    """
    if not isinstance(rollout, RolloutBatch):
        return rollout
    obs = rollout.obs.detach()
    B, T = obs.shape[:2]
    alive = (rollout.alive_mask if rollout.alive_mask is not None
             else torch.ones(B, T, device=obs.device)).detach().float()
    labels = rollout.teacher_move_action
    lmask = rollout.move_label_mask
    if labels is not None and lmask is None:
        raise ValueError("a rollout with teacher labels but no label mask")
    mask = alive if lmask is None else lmask.detach().float() * alive
    live = alive.sum(0) > 0
    L = int(torch.nonzero(live).max().item()) + 1 if bool(live.any()) else 1
    return CloneBatch(
        obs=obs[:, :L].contiguous(),
        teacher_move_action=(None if labels is None
                             else labels.detach()[:, :L].contiguous()),
        move_label_mask=mask[:, :L].contiguous(),
        initial_h=None if initial_h is None else initial_h.detach())


def stored_copy(rollout):
    """What a buffer keeps: a `CloneBatch` on the CPU, or the old suite's
    rollout object as it was.

    Kept on the CPU because an unbounded buffer over a 30-arena protocol at
    200 episodes per arena holds 6,000 episodes, which would otherwise sit on
    the GPU beside every other run sharing it. `restored` moves a sampled
    episode back to the device of the update that replays it."""
    r = as_clone_batch(rollout)
    return r.to("cpu") if isinstance(r, CloneBatch) else r


def restored(item, like):
    """`item` on the device of `like` (a rollout or batch of this update)."""
    if not isinstance(item, CloneBatch):
        return item
    dev = getattr(like, "obs", None)
    return item.to(dev.device) if torch.is_tensor(dev) else item


def batch_bytes(item) -> int:
    """Bytes a stored item occupies."""
    if isinstance(item, CloneBatch):
        return item.nbytes()
    total = 0
    for name in ("obs", "teacher_move_action", "move_label_mask",
                 "rewards", "goal_reached", "student_move_action"):
        t = getattr(item, name, None)
        if torch.is_tensor(t):
            total += t.numel() * t.element_size()
    return total


def collate(batches) -> tuple:
    """`(obs, labels, mask, h0)` with every batch padded to the longest T.

    The padding is zero input with zero mask at the END of each sequence, so
    it cannot change the outputs of a causal recurrent network on the real
    steps before it. h0 is all-or-nothing, as in `bc_rnn_update`: a mix of
    carried and fresh states would need per-row zeros that no caller has.
    """
    batches = [as_clone_batch(b) for b in batches]
    if not batches:
        raise ValueError("collate needs at least one batch")
    T = max(int(b.obs.shape[1]) for b in batches)

    def pad(t):
        if t is None or t.shape[1] == T:
            return t
        shape = list(t.shape)
        shape[1] = T - shape[1]
        return torch.cat([t, t.new_zeros(shape)], dim=1)

    obs = torch.cat([pad(b.obs) for b in batches], dim=0)
    mask = torch.cat([pad(b.move_label_mask.float()) for b in batches], dim=0)
    labs = [b.teacher_move_action for b in batches]
    labels = None if any(x is None for x in labs) else torch.cat(
        [pad(x) for x in labs], dim=0)
    h0s = [getattr(b, "initial_h", None) for b in batches]
    if any(h is not None for h in h0s):
        if any(h is None for h in h0s):
            raise ValueError(
                "some batches carry an initial state and some do not; "
                "concatenating them would train the carried ones from zero")
        h0 = torch.cat(h0s, dim=1)
    else:
        h0 = None
    return obs, labels, mask, h0


def forward_dist(agent, obs: torch.Tensor, h0: torch.Tensor | None = None):
    """The movement distribution on `obs`. `RNNAgent` returns `(dist, h)` and
    `NavAgent` (and its task-conditioned wrappers) `(dist, store, value, h)`;
    the distribution comes first in both."""
    return agent(obs, h0)[0]


def batch_dist(agent, batch):
    """`forward_dist` on one batch, from the state it started in."""
    return forward_dist(agent, batch.obs, getattr(batch, "initial_h", None))


def step_logp(dist, action: torch.Tensor,
              speed_weight: float = SPEED_WEIGHT) -> torch.Tensor:
    """Per-step log-likelihood, (B, T).

    Polar head: heading plus `speed_weight` times speed, the cloning loss's
    weighting. Gaussian head: summed over the two action axes, as the old
    suite did. Categorical: as it is."""
    lp = dist.log_prob(action)
    if isinstance(dist, PolarMove):
        return lp[..., 0] + float(speed_weight) * lp[..., 1]
    if isinstance(dist, Normal):
        return lp.sum(-1)
    return lp


def _speed_beta(d: PolarMove):
    if d.speed_const is not None:
        return None
    return Beta(d.speed_mu * d.speed_nu, (1.0 - d.speed_mu) * d.speed_nu)


def step_kl(old, new, speed_weight: float = SPEED_WEIGHT) -> torch.Tensor:
    """Per-step KL(old || new), (B, T).

    Polar head: the heading's von Mises KL plus `speed_weight` times the
    speed's Beta KL. `torch.distributions` registers no KL for a von Mises,
    so `polar_head.vonmises_kl` supplies it. Gaussian: torch's KL summed over
    the two axes; categorical: torch's KL, both as the old suite computed."""
    if isinstance(old, PolarMove) != isinstance(new, PolarMove):
        raise TypeError("step_kl: one distribution is polar and one is not")
    if isinstance(old, PolarMove):
        kl = vonmises_kl(old.theta, old.kappa, new.theta, new.kappa)
        bo, bn = _speed_beta(old), _speed_beta(new)
        if (bo is None) != (bn is None):
            raise ValueError("step_kl: one speed is constant and the other "
                             "is a Beta; the KL between them is infinite")
        if bo is not None:
            kl = kl + float(speed_weight) * kl_divergence(bo, bn)
        return kl
    kl = kl_divergence(old, new)
    if isinstance(old, Normal):
        kl = kl.sum(-1)
    return kl


#: Names of the polar parameters `polar_params` returns, in order.
POLAR_PARAMS = ("cos_heading", "sin_heading", "log_kappa", "speed_mu",
                "log_speed_nu")


def polar_params(dist: PolarMove) -> torch.Tensor:
    """The polar head's distribution parameters, (B, T, 5), in the order of
    `POLAR_PARAMS`, still attached to the graph.

    The heading as a unit vector rather than an angle, so a squared
    difference is 2 - 2 cos(delta) and has no wrap at +-pi. The effective
    concentration (after the head's softening and floor) as a log, the
    speed's Beta mean mu (in [0.05, 0.95]) as it is, and its concentration nu
    (in [2, 200]) as a log, so each is of order 1. A frozen speed (not used by
    any paper memory model) contributes zeros."""
    theta = dist.theta
    parts = [torch.cos(theta), torch.sin(theta), torch.log(dist.kappa)]
    if dist.speed_const is None:
        parts += [dist.speed_mu, torch.log(dist.speed_nu)]
    else:
        z = torch.zeros_like(theta)
        parts += [z, z]
    return torch.stack(parts, dim=-1)


def polar_param_weights(speed_weight: float, like: torch.Tensor) -> torch.Tensor:
    """Per-parameter weights for a squared error on `polar_params`: 1 for the
    heading's three, `speed_weight` for the speed's two."""
    w = like.new_ones(len(POLAR_PARAMS))
    w[3:] = float(speed_weight)
    return w


def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean of (B, T) `x` over the steps where `mask` is set."""
    return (x * mask).sum() / mask.sum().clamp_min(1.0)


__all__ = [
    "CloneBatch", "POLAR_PARAMS", "SPEED_WEIGHT", "as_clone_batch",
    "batch_bytes", "batch_dist", "collate", "forward_dist", "masked_mean",
    "polar_param_weights", "polar_params", "restored", "step_kl", "step_logp",
    "stored_copy",
]
