"""Online EWC -- a diagonal Fisher penalty with a single decayed running estimate.

Schwarz et al. 2018. At the end of each block, estimate the diagonal Fisher of
the current policy on that block's data, fold it into a running estimate, and
anchor the parameters. Thereafter penalise movement away from the anchor,
weighted by importance:

    L += (lam / 2) * sum_k  F_k * (theta_k - theta*_k)^2

Two things this implementation is careful about, because both are places EWC
routinely gets strawmanned:

**The Fisher is the true Fisher, not the empirical one.** The diagonal Fisher is
`E_s E_{a ~ pi}[ (d log pi(a|s) / d theta)^2 ]` -- the actions are sampled from
the *model*. The thing that usually gets computed instead is the squared
gradient of the training loss, whose actions come from the *teacher*; that is
the empirical Fisher, it is a different quantity, and it is a worse importance
estimate exactly when the policy has converged and the two distributions have
separated. `fisher="empirical"` is available as an ablation so the difference
can be measured rather than assumed.

**The estimator is trajectory-level, and says so.** The exact per-timestep
diagonal Fisher needs one backward pass per timestep, which for T=200 and a
recurrent trunk is a few hundred thousand backward passes per block. What is
computed here instead is the Fisher of the *trajectory* log-likelihood: one
backward per trajectory, squared, averaged over trajectories. For a recurrent
policy this is arguably the more natural object anyway -- the per-timestep terms
are not independent given the recurrence, so squaring them separately would
throw away the correlations the recurrence creates. It is stated here rather
than buried because "we used a cheap Fisher" is a legitimate thing for a
referee to ask about.

`gamma` is the running-estimate decay. `gamma=1.0` accumulates Fishers without
decay against a single latest anchor -- the no-decay online variant, which is
*not* the same as per-task-anchor vanilla EWC, and is not claimed to be.

**On the in-weights agent (paper memory B10).** The per-step log-likelihood is
the polar head's heading term plus `speed_weight` times its speed term
(`policy_io.step_logp`), the cloning loss's own weighting (0.2), where the old
suite summed a Gaussian's two axes; a PPO learner passes `speed_weight=1`,
since PPO's surrogate uses the joint log-probability. The mask is the
labelled alive steps, or the alive steps of a rollout without labels (PPO).
The true Fisher's actions are drawn under a forked torch generator seeded from
the method's own generator, so they are a function of the method's seed and
leave the run's global random stream untouched.

SI needs no change of form: its importance is the path integral of the
gradient the update actually took, so it is on the cloning loss's scale by
construction. It now refuses to run before `on_block_start`, where it used to
skip every parameter silently and act as no method at all.
"""
from __future__ import annotations

import numpy as np
import torch

from .cost import COUNTER
import torch.nn as nn

from .base import ContinualMethod
from .policy_io import SPEED_WEIGHT, batch_dist, masked_mean, step_logp, stored_copy


def _forked_devices() -> list[int]:
    """CUDA devices whose generator state `fork_rng` must save and restore:
    all of them once CUDA is initialised, whatever device the agent is on.
    Before CUDA is initialised there is no CUDA state to restore, and
    `_seed_sampler` seeds no CUDA generator."""
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        return list(range(torch.cuda.device_count()))
    return []


def _seed_sampler(seed: int, device: torch.device) -> None:
    """Seed only the generator that samples on `device`: the CPU's, or that
    one CUDA device's. `torch.manual_seed` would also seed every CUDA
    generator, and before CUDA is initialised it queues that seeding for
    whenever CUDA starts, which no fork restores."""
    if device.type == "cuda":
        with torch.cuda.device(device):
            torch.cuda.manual_seed(seed)
    else:
        torch.default_generator.manual_seed(seed)


class OnlineEWC(ContinualMethod):
    """Diagonal-Fisher elastic weight consolidation with one running estimate."""

    name = "online_ewc"
    #: It has to be told when a task ends, because that is when the Fisher is
    #: estimated and the anchor is set. Recorded honestly: ER and CLEAR do not
    #: need this and should get credit for it in the results table.
    needs_task_boundaries = True
    needs_task_id = False

    def __init__(
        self,
        lam: float = 100.0,
        gamma: float = 1.0,
        fisher: str = "true",
        fisher_trajectories: int = 32,
        normalize_fisher: bool = False,
        seed: int = 0,
        speed_weight: float = SPEED_WEIGHT,
    ) -> None:
        if fisher not in ("true", "empirical"):
            raise ValueError(
                f"fisher must be 'true' or 'empirical', got {fisher!r}")
        self.lam = float(lam)
        self.gamma = float(gamma)
        self.fisher = fisher
        self.fisher_trajectories = int(fisher_trajectories)
        self.normalize_fisher = bool(normalize_fisher)
        #: The polar head's speed weight in the log-likelihood: the cloning
        #: loss's 0.2, or 1 under PPO (module docstring). Unused by the old
        #: suite's Gaussian and categorical heads.
        self.speed_weight = float(speed_weight)
        # Its own generator. The first version reached for the `random` module,
        # whose global state neither `torch.manual_seed` nor `np.random.seed`
        # touches -- so EWC runs were not reproducible, silently, while every
        # other method in the suite was.
        self.rng = np.random.RandomState(seed)

        self._fisher: dict[str, torch.Tensor] = {}
        self._anchor: dict[str, torch.Tensor] = {}
        #: Rollouts from the block currently being trained, kept only until the
        #: block ends. This is NOT a replay buffer -- it never survives a block
        #: boundary and is never trained on. It exists because the Fisher has to
        #: be estimated on the task that is being consolidated, and by the time
        #: `on_block_end` fires the collector has moved on.
        self._block_rollouts: list = []
        self._block_seen = 0
        self._blocks_consolidated = 0

    # -- hooks ------------------------------------------------------------

    def on_block_start(self, block: int, agent, envs) -> None:
        self._block_rollouts = []
        self._block_seen = 0

    def after_update(self, rollout, block: int, agent) -> None:
        """Keep a uniform sample of this block's rollouts, bounded in memory.

        The Fisher should describe the policy that finished the block, on the
        states the block actually visited -- and the last N updates alone visit
        a narrower set than the block as a whole, so a uniform sample is the
        right thing to estimate on.

        Getting that requires a real reservoir, which the first version was
        not: it drew `j` in `[0, k]` against the *buffer size* rather than the
        number of items seen, giving a constant replacement probability of
        `k/(k+1)` -- about 0.97. The buffer therefore held approximately the
        last 32 rollouts, precisely the thing the comment said it avoided.
        Drawing against `_block_seen` makes the acceptance decay as `k/n`,
        which is what makes the sample uniform over the block.

        A NavAgent rollout is kept as a `policy_io.CloneBatch` on the CPU
        (inputs, labels, mask, start state); the old suite's rollouts as they
        were.
        """
        self._block_seen += 1
        if len(self._block_rollouts) < self.fisher_trajectories:
            self._block_rollouts.append(stored_copy(rollout))
            return
        j = self.rng.randint(self._block_seen)
        if j < self.fisher_trajectories:
            self._block_rollouts[j] = stored_copy(rollout)

    def penalty(self, agent) -> torch.Tensor | None:
        if not self._fisher:
            return None
        total = None
        for name, p in agent.named_parameters():
            f = self._fisher.get(name)
            a = self._anchor.get(name)
            if f is None or a is None or not p.requires_grad:
                continue
            term = (f * (p - a).pow(2)).sum()
            total = term if total is None else total + term
        if total is None:
            return None
        return 0.5 * self.lam * total

    def on_block_end(self, block: int, agent, envs) -> None:
        new_fisher = self._estimate_fisher(agent)
        if not new_fisher:
            return
        # Decay *every* existing entry, then add the new one. Decaying only the
        # keys the new estimate happens to contain would leave any parameter
        # missing from it -- a frozen one, say -- pinned at its old importance
        # forever while everything around it decayed.
        for name in self._fisher:
            self._fisher[name] = self.gamma * self._fisher[name]
        for name, f in new_fisher.items():
            if name in self._fisher:
                self._fisher[name] = self._fisher[name] + f
            else:
                self._fisher[name] = f.clone()
        # One anchor, updated each block: the online variant. Everything the
        # penalty pulls toward is where the policy stood at the end of the most
        # recent block, weighted by the accumulated importance of all of them.
        self._anchor = {n: p.detach().clone()
                        for n, p in agent.named_parameters() if p.requires_grad}
        self._blocks_consolidated += 1
        self._block_rollouts = []
        self._block_seen = 0

    # -- the Fisher -------------------------------------------------------

    def _estimate_fisher(self, agent) -> dict[str, torch.Tensor]:
        """One backward per trajectory; square; average. See the module docstring."""
        if not self._block_rollouts:
            return {}

        params = {n: p for n, p in agent.named_parameters() if p.requires_grad}
        acc = {n: torch.zeros_like(p) for n, p in params.items()}
        device = next(iter(params.values())).device
        n_traj = 0

        # The true Fisher's actions come from a generator of their own: a
        # forked torch state, seeded from this method's generator, so the
        # samples depend on the method's seed alone and the run's global
        # stream (the collector's sampling, the update's permutations) is the
        # same with EWC as without it.
        sample_seed = (int(self.rng.randint(2 ** 31 - 1))
                       if self.fisher == "true" else None)

        # Eval mode, so no dropout enters the Fisher. cuDNN refuses an RNN
        # backward in eval mode, so on the GPU the pass runs without cuDNN
        # (torch's own RNN kernels; on the CPU the flag changes nothing). The
        # old suite ran on the CPU and never met this.
        was_training = agent.training
        agent.eval()
        try:
            with torch.random.fork_rng(devices=_forked_devices()), \
                    torch.backends.cudnn.flags(enabled=False):
                if sample_seed is not None:
                    _seed_sampler(sample_seed, device)
                for stored in self._block_rollouts:
                    rollout = (stored.to(device) if hasattr(stored, "to")
                               else stored)
                    obs = rollout.obs                       # (B, T, D)
                    mask = rollout.move_label_mask          # (B, T)
                    h0 = getattr(rollout, "initial_h", None)
                    for b in range(obs.shape[0]):
                        ob = obs[b:b + 1]
                        mk = mask[b:b + 1]
                        if float(mk.sum()) == 0:
                            continue                        # nothing supervised here

                        # One sequence, forward and backward, per stored
                        # trajectory. This is the whole of EWC's cost and none
                        # of it happens during an update -- it lands at the
                        # block boundary, which is why the running total steps
                        # rather than sloping there.
                        COUNTER.add(ob, backward=True)
                        hb = None if h0 is None else h0[:, b:b + 1]
                        dist = agent(ob, hb)[0]
                        if self.fisher == "true":
                            # Actions from the MODEL -- this is what makes it
                            # the Fisher rather than the empirical Fisher.
                            action = dist.sample().detach()
                        else:
                            if rollout.teacher_move_action is None:
                                raise ValueError(
                                    "fisher='empirical' needs teacher labels; "
                                    "this rollout has none")
                            action = rollout.teacher_move_action[b:b + 1]

                        # Masked mean, matching how the cloning update weights
                        # timesteps, so importance is on the same scale as the
                        # loss it guards. `step_logp` sums a Gaussian's axes
                        # and weights a polar head's speed by `speed_weight`.
                        ll = masked_mean(
                            step_logp(dist, action, self.speed_weight), mk)

                        agent.zero_grad(set_to_none=True)
                        ll.backward()
                        for n, p in params.items():
                            if p.grad is not None:
                                acc[n] += p.grad.detach().pow(2)
                        n_traj += 1
        finally:
            agent.zero_grad(set_to_none=True)
            if was_training:
                agent.train()

        if n_traj == 0:
            return {}
        out = {n: (v / n_traj) for n, v in acc.items()}

        if self.normalize_fisher:
            # Scale so the largest importance is 1. Makes `lam` comparable
            # across blocks and architectures, at the cost of discarding the
            # absolute scale -- off by default because the plan sweeps lam over
            # decades anyway and the sweep is the more honest instrument.
            m = max((float(v.max()) for v in out.values()), default=0.0)
            if m > 0:
                out = {n: v / m for n, v in out.items()}
        return out

    # -- reporting --------------------------------------------------------

    def state_bytes(self) -> int:
        b = 0
        for d in (self._fisher, self._anchor):
            for t in d.values():
                b += t.numel() * t.element_size()
        return b

    def describe(self) -> dict:
        d = super().describe()
        d.update({
            "lam": self.lam,
            "gamma": self.gamma,
            "fisher": self.fisher,
            "fisher_trajectories": self.fisher_trajectories,
            "normalize_fisher": self.normalize_fisher,
            "speed_weight": self.speed_weight,
            "blocks_consolidated": self._blocks_consolidated,
        })
        return d


class SynapticIntelligence(ContinualMethod):
    """Zenke et al. 2017. Importance accumulated along the optimisation path.

    The contrast with EWC is where the importance comes from. EWC stops at a
    task boundary and asks a curvature question about the endpoint. SI never
    stops: it watches each optimiser step and credits every parameter with the
    loss reduction it personally produced,

        omega_k  +=  -g_k * delta_theta_k

    summed over the block, then normalises by how far the parameter actually
    travelled,

        Omega_k  +=  omega_k / ( (theta_k - theta_k^old)^2 + xi )

    so a parameter that moved a long way for a small gain is not credited the
    same as one that moved slightly for a large gain. `xi` is the usual damping
    that keeps a parameter which barely moved from acquiring huge importance.

    Two practical consequences worth having in the suite next to EWC:

    - It needs **no separate Fisher pass**, so it costs essentially nothing on
      top of training, where EWC pays a backward pass per trajectory per block.
    - The accumulation itself needs no task boundary. Only the fold-in does,
      and that could be done on a schedule instead -- which is why SI is the
      cheap counterweight to online EWC in the boundary-free column.

    On this benchmark's ancestor -- domain-incremental permuted MNIST -- SI beat
    EWC (95.3 vs 94.3), and on split MNIST too (65.4 vs 64.0).
    """

    name = "si"
    #: Only to fold omega into Omega and re-anchor. The path integral itself
    #: runs continuously and needs nothing.
    needs_task_boundaries = True
    needs_task_id = False

    def __init__(self, lam: float = 1.0, xi: float = 0.1) -> None:
        self.lam = float(lam)
        self.xi = float(xi)
        self._omega: dict[str, torch.Tensor] = {}      # running path integral
        self._importance: dict[str, torch.Tensor] = {}  # folded-in Omega
        self._anchor: dict[str, torch.Tensor] = {}
        self._block_start: dict[str, torch.Tensor] = {}
        self._prev: dict[str, torch.Tensor] = {}
        self._blocks_consolidated = 0

    def on_block_start(self, block: int, agent, envs) -> None:
        params = {n: p for n, p in agent.named_parameters() if p.requires_grad}
        self._omega = {n: torch.zeros_like(p) for n, p in params.items()}
        self._block_start = {n: p.detach().clone() for n, p in params.items()}
        self._prev = {n: p.detach().clone() for n, p in params.items()}

    def after_step(self, agent) -> None:
        """The path integral. `p.grad` still holds this step's gradient here --
        `bc_rnn_update` zeroes it at the *start* of the next iteration, not the
        end of this one -- and `p` already holds the post-step value, so the
        delta is against the copy kept from last time.

        Before `on_block_start` there is no copy to take a delta against, and
        this used to skip every parameter, so a driver that forgot the hook
        ran plain SGD labelled as SI. It refuses instead."""
        if not self._prev:
            raise RuntimeError(
                "SynapticIntelligence.after_step before on_block_start: call "
                "on_block_start(0, agent, envs) before the first update, or "
                "the path integral never starts")
        for n, p in agent.named_parameters():
            if not p.requires_grad or n not in self._prev:
                continue
            if p.grad is not None:
                delta = p.detach() - self._prev[n]
                self._omega[n] -= p.grad.detach() * delta
            self._prev[n] = p.detach().clone()

    def penalty(self, agent) -> torch.Tensor | None:
        if not self._importance:
            return None
        total = None
        for n, p in agent.named_parameters():
            imp, anc = self._importance.get(n), self._anchor.get(n)
            if imp is None or anc is None or not p.requires_grad:
                continue
            term = (imp * (p - anc).pow(2)).sum()
            total = term if total is None else total + term
        return None if total is None else self.lam * total

    def on_block_end(self, block: int, agent, envs) -> None:
        for n, p in agent.named_parameters():
            if not p.requires_grad or n not in self._omega:
                continue
            travelled = (p.detach() - self._block_start[n]).pow(2) + self.xi
            contrib = (self._omega[n] / travelled).clamp_min(0.0)
            if n in self._importance:
                self._importance[n] = self._importance[n] + contrib
            else:
                self._importance[n] = contrib
        self._anchor = {n: p.detach().clone()
                        for n, p in agent.named_parameters() if p.requires_grad}
        self._blocks_consolidated += 1

    def state_bytes(self) -> int:
        b = 0
        for d in (self._importance, self._anchor):
            for t in d.values():
                b += t.numel() * t.element_size()
        return b

    def describe(self) -> dict:
        d = super().describe()
        d.update({"lam": self.lam, "xi": self.xi,
                  "blocks_consolidated": self._blocks_consolidated})
        return d


__all__ = ["OnlineEWC", "SynapticIntelligence"]
