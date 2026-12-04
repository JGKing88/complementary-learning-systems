"""B10: the continual-learning methods on the in-weights agent (CPU).

Runbook 4.2: every ported method gets a test that its extra loss has a
nonzero gradient on the agent's weights (DER++ once trained nothing because
its target side was the live side, detached), and a test that a seeded run
repeats exactly (EWC's sampler was once unseeded). The old
`restore_arch_from_ckpt` pitfall, a typed architecture flag overridden by the
checkpoint with only a NOTE, gets tests here too.

The agent is a small in-weights NavAgent (memory off, polar head with
state-dependent spread, one-layer ReLU RNN), without and with xi. Each
method is built from its configuration in the committed default grid
(`grids/inweights_methods_grid_v2.json`, v1 with every lr times 128/1024) by
`method_grid.runner_for`, the path a tuning run takes.
"""
from __future__ import annotations

import copy
import math
import random
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

from analysis.paper_memory import method_grid as mg
from hopfield_nav.config import RNNTrainConfig, TrainConfig
from hopfield_nav.continual.base import build_method, check_compatible
from hopfield_nav.continual.policy_io import (
    CloneBatch, SPEED_WEIGHT, as_clone_batch, collate, polar_params,
    step_kl, step_logp)
from hopfield_nav.policy.action_head import action_bounds_from
from hopfield_nav.policy.agent import NavAgent, compute_input_dim
from hopfield_nav.policy.isolate import (
    MultiHeadNavAgent, XdGNavAgent, isolate_nav)
from hopfield_nav.policy.polar_head import PolarMove
from hopfield_nav.training import rnn_setup
from hopfield_nav.training.clone_methods import (
    CloneRunner, check_inweights_cfg, load_inweights_agent)
from hopfield_nav.updates.clone_inweights import clone_nll

REPO_ROOT = Path(__file__).resolve().parents[3]
EMBED = 8
HIDDEN = 16

#: One grid configuration per ported method, as a tuning run builds it.
REPRESENTATIVE = {
    "none": "R_none",
    "naive_reset_ep4": "A_lr1e-3_rst1_ep4",
    "er": "B_er_bufinf_rb4",
    "er_reservoir": "B_er_buf10_rb1",
    "online_ewc": "C_ewc_lam100",
    "si": "F_si_lam10",
    "clear": "D_clear_cc1.0",
    "derpp": "E_derpp_a1",
    "lwf": "G_lwf_a1",
    "multihead": "M_multihead",
    "xdg": "N_xdg_g0.5",
    "xdg_si": "N2_xdgsi_g0.5_lam100",
}
#: Methods whose result depends on their seed (an RNG of their own, or XdG's
#: masks); the others must not depend on it at all.
SEEDED = {"er", "er_reservoir", "online_ewc", "clear", "derpp", "xdg", "xdg_si"}
#: The extra term each method adds: "replay" (more episodes in the cloning
#: loss), "penalty", "aux", or None.
EXTRA = {"none": None, "naive_reset_ep4": None, "er": "replay",
         "er_reservoir": "replay", "online_ewc": "penalty", "si": "penalty",
         "clear": "aux", "derpp": "aux", "lwf": "aux", "multihead": None,
         "xdg": None, "xdg_si": "penalty"}


# ---------------------------------------------------------------------------
# A small in-weights agent and synthetic episodes
# ---------------------------------------------------------------------------

def _cfg(xi: bool) -> TrainConfig:
    """Shaped like B9's in-weights agent: memory off, the polar head with
    state-dependent spread, a one-layer ReLU RNN, xi last at unit variance."""
    cfg = TrainConfig()
    cfg.encoder_checkpoint = "enc.pt"
    cfg.env.size, cfg.env.observation_size = 20, 12
    cfg.env.movement_mode = "continuous"
    cfg.env.min_action_norm, cfg.env.max_action_norm = 0.5, 1.0
    cfg.env.continuous_normalize = False
    a = cfg.agent
    a.memory_backend = "none"
    a.hidden_size, a.num_rnn_layers = HIDDEN, 1
    a.rnn_cell, a.rnn_nonlinearity = "rnn", "relu"
    a.movement_mode = a.hopfield_mode = "continuous"
    a.action_polar, a.state_dependent_std = True, True
    a.log_kappa_max = 2.5
    a.input_hopfield_signal = a.input_hopfield_raw = False
    a.input_hopfield_multistep = []
    a.input_goal_in_memory = False
    a.input_prev_reward = a.input_prev_action = True
    a.input_prev_displacement = a.input_sensory = True
    a.input_encoded_state = bool(xi)
    if xi:
        a.encoded_state_unit_var, a.encoded_state_last = True, True
        a.encoded_state_dim = EMBED
    return cfg


def _agent(xi: bool, seed: int = 0) -> NavAgent:
    cfg = _cfg(xi)
    dim = compute_input_dim(cfg.agent, EMBED, cfg.env.observation_size)
    torch.manual_seed(seed)
    agent = NavAgent(cfg.agent, dim, action_bounds=action_bounds_from(cfg.env))
    if xi:
        with torch.no_grad():
            agent.encoded_state_scale.copy_(torch.linspace(0.5, 4.0, EMBED))
    return agent


def _dim(agent) -> int:
    return int(agent.rnn.input_size)


def _episode(dim: int, T: int, seed: int) -> CloneBatch:
    """One labelled episode: random inputs, goal-mode-like labels (speed 0.95
    in a random heading), and a mask with the last steps unlabelled."""
    g = torch.Generator().manual_seed(seed)
    obs = torch.randn(1, T, dim, generator=g)
    ang = torch.rand(1, T, generator=g) * 2 * math.pi - math.pi
    labels = 0.95 * torch.stack([ang.cos(), ang.sin()], dim=-1)
    mask = torch.ones(1, T)
    mask[:, -2:] = 0.0
    return CloneBatch(obs, labels, mask, None)


def _data(dim: int, n_blocks: int = 2, per_block: int = 3) -> list[list[CloneBatch]]:
    return [[_episode(dim, 8 + 2 * i, seed=100 * k + i) for i in range(per_block)]
            for k in range(n_blocks)]


def _grid_config(cid: str) -> dict:
    return next(c for c in mg.load()["configs"] if c["id"] == cid)


def _runner(key: str, xi: bool, *, seed: int = 1, n_tasks: int = 2):
    agent = _agent(xi)
    return mg.runner_for(_grid_config(REPRESENTATIVE[key]), agent, seed=seed,
                         n_tasks=n_tasks)


def _grads(module) -> dict[str, torch.Tensor]:
    return {n: (p.grad.detach().clone() if p.grad is not None
                else torch.zeros_like(p))
            for n, p in module.named_parameters()}


def _trunk_and_head(grads: dict[str, torch.Tensor]) -> tuple[float, float]:
    trunk = sum(float(g.abs().sum()) for n, g in grads.items()
                if n.endswith("rnn.weight_hh_l0"))
    head = sum(float(g.abs().sum()) for n, g in grads.items()
               if "movement_mean" in n or "polar_head" in n)
    return trunk, head


# ---------------------------------------------------------------------------
# Each method's extra loss reaches the agent's weights
# ---------------------------------------------------------------------------

def _into_block_1(key: str, xi: bool):
    """Block 0 with three updates, then one update of block 1, so every
    anchor and snapshot is behind the current parameters. Returns the
    policy, the runner and a fresh block-1 episode."""
    policy, runner = _runner(key, xi)
    data = _data(_dim(policy))
    runner.block_start(0)
    for b in data[0]:
        runner.learn(b, 0)
    runner.block_end(0)
    runner.block_start(1)
    runner.learn(data[1][0], 1)
    return policy, runner, data[1][1]


@pytest.mark.parametrize("xi", [False, True], ids=["noxi", "xi"])
@pytest.mark.parametrize("key", sorted(REPRESENTATIVE))
def test_the_extra_loss_has_a_gradient_on_the_agents_weights(key, xi):
    policy, runner, batch = _into_block_1(key, xi)
    method = runner.method
    extra = method.extra_batches(batch, 1)
    pen = method.penalty(policy)
    aux = method.aux_loss(policy, batch, extra)
    kind = EXTRA[key]
    if kind is None:
        assert extra == [] and pen is None and aux is None
        # The cloning loss itself still trains trunk and head.
        policy.zero_grad(set_to_none=True)
        o, l, m, h = collate([batch])
        clone_nll(policy, o, l, m, h).backward()
        trunk, head = _trunk_and_head(_grads(policy))
        assert trunk > 0 and head > 0
        return
    if kind == "replay":
        assert len(extra) >= 1 and pen is None and aux is None
        term = clone_nll(policy, *collate(extra))
    elif kind == "penalty":
        assert pen is not None and aux is None
        term = pen
    else:
        assert aux is not None and pen is None
        term = aux
    assert torch.isfinite(term) and float(term.detach()) > 0, float(term.detach())
    assert term.requires_grad, f"{key}: the extra term is detached"
    policy.zero_grad(set_to_none=True)
    term.backward()
    trunk, head = _trunk_and_head(_grads(policy))
    assert trunk > 0, f"{key}: no gradient on the recurrent weights"
    assert head > 0, f"{key}: no gradient on the movement head"


@pytest.mark.parametrize("xi", [False, True], ids=["noxi", "xi"])
def test_derpp_stores_detached_targets_and_compares_live_parameters(xi):
    policy, runner, batch = _into_block_1("derpp", xi)
    m = runner.method
    assert m._targets and all(not t.requires_grad for t in m._targets if t is not None)
    assert all(t.device.type == "cpu" for t in m._targets if t is not None)
    # Each stored target is the polar parameters of its stored episode under
    # the parameters of the update that stored it, so the first one (stored
    # after block 0's first update) differs from the current outputs.
    first = m._buf[0]
    with torch.no_grad():
        now = polar_params(policy(first.obs)[0])
    assert m._targets[0].shape == now.shape
    assert float((m._targets[0] - now).abs().max()) > 0


def test_derpp_targets_stay_in_their_episodes_slots_under_eviction():
    """A reservoir of 2 over 8 episodes evicts; with the agent held fixed,
    every stored target must be its own slot's episode's polar parameters."""
    agent = _agent(False)
    m = build_method("derpp", seed=3, buffer_size=2, alpha=1.0)
    eps = [_episode(_dim(agent), 6, seed=s) for s in range(8)]
    for e in eps:
        m.after_update(e, 0, agent)
    assert m._seen == 8 and len(m._buf) == 2 == len(m._targets)
    kept = [next(i for i, e in enumerate(eps) if torch.equal(e.obs, b.obs))
            for b in m._buf]
    assert kept != [0, 1], "nothing was evicted; pick another seed"
    with torch.no_grad():
        for b, t in zip(m._buf, m._targets):
            assert torch.equal(t, polar_params(agent(b.obs)[0]))


def test_er_replays_exactly_the_episode_it_stored():
    agent = _agent(False)
    m = build_method("er", seed=0, buffer_size="inf", replay_batches=1)
    e = _episode(_dim(agent), 7, seed=5)
    m.after_update(e, 0, agent)
    (r,) = m.extra_batches(_episode(_dim(agent), 4, seed=6), 0)
    assert r is not e and r.initial_h is None
    for f in ("obs", "teacher_move_action", "move_label_mask"):
        assert torch.equal(getattr(r, f), getattr(e, f)), f
    assert m.state_bytes() == e.nbytes()


@pytest.mark.parametrize("xi", [False, True], ids=["noxi", "xi"])
def test_ewc_and_si_build_nonzero_importance(xi):
    _, runner, _ = _into_block_1("online_ewc", xi)
    f = runner.method._fisher
    assert f and sum(float(v.sum()) for v in f.values()) > 0
    assert all(bool(torch.isfinite(v).all()) for v in f.values())
    _, runner, _ = _into_block_1("si", xi)
    om = runner.method._importance
    assert om and sum(float(v.abs().sum()) for v in om.values()) > 0


def test_ewc_fisher_sampling_leaves_the_global_torch_stream_alone():
    policy, runner = _runner("online_ewc", False)
    data = _data(_dim(policy))
    runner.block_start(0)
    for b in data[0]:
        runner.learn(b, 0)
    torch.manual_seed(7)
    before = torch.random.get_rng_state()
    runner.block_end(0)                        # estimates the true Fisher
    assert torch.equal(torch.random.get_rng_state(), before)


def test_ewc_fisher_on_the_cpu_seeds_no_cuda_generator(monkeypatch):
    """`torch.manual_seed` would seed every CUDA generator (or queue that
    seeding until CUDA starts), which the fork does not restore for a CPU
    agent. The Fisher pass seeds only the CPU generator."""
    policy, runner = _runner("online_ewc", False)
    data = _data(_dim(policy))
    runner.block_start(0)
    for b in data[0]:
        runner.learn(b, 0)
    calls = []
    for name in ("manual_seed", "manual_seed_all"):
        monkeypatch.setattr(torch.cuda, name,
                            lambda *a, _n=name, **k: calls.append(_n))
    runner.block_end(0)                            # the true Fisher's pass
    assert calls == []
    assert sum(float(v.sum()) for v in runner.method._fisher.values()) > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("on", ["cpu", "cuda"])
def test_ewc_fisher_leaves_every_generator_alone_with_cuda_initialised(on):
    """With CUDA initialised, the Fisher pass of an agent on the CPU or on
    the GPU leaves the CPU generator and every CUDA generator as it found
    them, and the samples still depend only on the method's seed."""
    torch.zeros(1, device="cuda")                  # initialise CUDA
    device = torch.device(on)

    def fisher():
        agent = _agent(False).to(device)
        _, runner = mg.runner_for(_grid_config(REPRESENTATIVE["online_ewc"]),
                                  agent, seed=1, n_tasks=2)
        runner.block_start(0)
        for b in _data(_dim(agent))[0]:
            runner.learn(b.to(device), 0)
        torch.manual_seed(7)
        cpu, cuda = torch.random.get_rng_state(), torch.cuda.get_rng_state_all()
        with torch.backends.cudnn.flags(enabled=False):
            runner.block_end(0)
        assert torch.equal(torch.random.get_rng_state(), cpu)
        after = torch.cuda.get_rng_state_all()
        assert len(after) == len(cuda)
        assert all(torch.equal(a, b) for a, b in zip(after, cuda))
        return {n: v.detach().cpu() for n, v in runner.method._fisher.items()}

    one, two = fisher(), fisher()
    assert all(torch.equal(one[n], two[n]) for n in one)


def test_ewc_empirical_fisher_uses_the_labels_and_true_fisher_does_not_need_them():
    policy = _agent(False)
    data = _data(_dim(policy))
    unlabelled = [CloneBatch(b.obs, None, b.move_label_mask) for b in data[0]]
    true = build_method("online_ewc", seed=0, fisher="true")
    emp = build_method("online_ewc", seed=0, fisher="empirical")
    for m in (true, emp):
        m.on_block_start(0, policy, None)
    for b in unlabelled:
        true.after_update(b, 0, policy)
        emp.after_update(b, 0, policy)
    true.on_block_end(0, policy, None)
    assert sum(float(v.sum()) for v in true._fisher.values()) > 0
    with pytest.raises(ValueError, match="label"):
        emp.on_block_end(0, policy, None)


# ---------------------------------------------------------------------------
# A seeded run repeats exactly
# ---------------------------------------------------------------------------

def _seeded_run(key: str, xi: bool, *, seed: int, scramble: int):
    """Two blocks of three updates. Python's and numpy's global generators
    are seeded by `scramble` and drawn from between updates, so the run can
    depend on them only by mistake. torch's global seed is the run's own
    (`clone_update`'s minibatch permutation draws from it, as the old
    suite's update did), fixed here as a run would fix it."""
    random.seed(scramble)
    np.random.seed(scramble)
    torch.manual_seed(0)
    policy, runner = _runner(key, xi, seed=seed)
    data = _data(_dim(policy))
    losses = []
    for k in range(2):
        runner.block_start(k)
        for b in data[k]:
            random.random()
            np.random.rand()
            out = runner.learn(b, k)
            losses.append((out["clone_nll"], out.get("penalty", 0.0),
                           out.get("aux_loss", 0.0)))
        runner.block_end(k)
    state = {n: t.detach().clone() for n, t in policy.state_dict().items()}
    return state, losses


def _same(a, b) -> bool:
    return a[1] == b[1] and a[0].keys() == b[0].keys() and all(
        torch.equal(a[0][n], b[0][n]) for n in a[0])


@pytest.mark.parametrize("xi", [False, True], ids=["noxi", "xi"])
@pytest.mark.parametrize("key", sorted(REPRESENTATIVE))
def test_a_seeded_run_repeats_exactly(key, xi):
    a = _seeded_run(key, xi, seed=1, scramble=0)
    b = _seeded_run(key, xi, seed=1, scramble=12345)
    assert _same(a, b), f"{key}: the same seed gave a different run"
    c = _seeded_run(key, xi, seed=2, scramble=0)
    if key in SEEDED:
        assert not _same(a, c), f"{key}: the method's seed changed nothing"
    else:
        assert _same(a, c), f"{key}: has no RNG but depends on the seed"


# ---------------------------------------------------------------------------
# The isolation wrappers
# ---------------------------------------------------------------------------

def _outputs(agent, x, h=None):
    with torch.no_grad():
        move, store, v, hn = agent(x, h)
    return {"theta": move.theta, "kappa": move.kappa, "speed_mu": move.speed_mu,
            "speed_nu": move.speed_nu, "store": store.logits, "value": v,
            "h": hn}


@pytest.mark.parametrize("xi", [False, True], ids=["noxi", "xi"])
def test_multihead_starts_as_the_agent_bit_for_bit(xi):
    agent = _agent(xi)
    mh = MultiHeadNavAgent(agent, 3)
    x = torch.randn(3, 9, _dim(agent))
    ref = _outputs(agent, x)
    for k in range(3):
        mh.set_task(k)
        got = _outputs(mh, x)
        assert all(torch.equal(got[n], ref[n]) for n in ref), k
    rows = [2, 0, 1]
    mh.set_task(rows)
    got = _outputs(mh, x)
    # One task id per row: the trunk runs on the whole batch, as the agent's
    # does, and each head on its own rows only. A GEMM's rounding depends on
    # the batch's shape (about 5e-7 apart on Intel hosts, equal on AMD), so
    # each routed row is compared bit for bit with its task's head applied
    # to the same sub-batch, and the trunk's outputs with the agent's. The
    # int task ids above show every head starts as the agent's head.
    for n in ("store", "value", "h"):
        assert torch.equal(got[n], ref[n]), n
    with torch.no_grad():
        features = mh(x, return_features=True)[4]
        task = torch.tensor(rows)
        for t in range(3):
            sel = task == t
            pm = mh.heads[t](features[sel])
            for n in ("theta", "kappa", "speed_mu", "speed_nu"):
                assert torch.equal(got[n][sel], getattr(pm, n)), (t, n)
    assert mh.base.movement_mean is None and mh.base.polar_head is None


@pytest.mark.parametrize("xi", [False, True], ids=["noxi", "xi"])
def test_multihead_routes_each_row_to_its_own_head(xi):
    """With every head perturbed differently, one task id per row gives each
    row what the per-task forward gives it (at construction every head is
    the same copy, so routing there proves nothing)."""
    agent = _agent(xi)
    mh = MultiHeadNavAgent(agent, 3)
    g = torch.Generator().manual_seed(5)
    with torch.no_grad():
        for k, head in enumerate(mh.heads):
            for p in head.parameters():
                p.add_(0.3 * (k + 1) * torch.randn(p.shape, generator=g))
    x = torch.randn(3, 9, _dim(agent))
    per_task = []
    for k in range(3):
        mh.set_task(k)
        per_task.append(_outputs(mh, x))
    assert not torch.allclose(per_task[0]["theta"], per_task[1]["theta"])
    rows = [2, 0, 1]
    mh.set_task(rows)
    got = _outputs(mh, x)
    for name in ("theta", "kappa", "speed_mu", "speed_nu", "store", "value", "h"):
        want = torch.stack([per_task[t][name][i] if name != "h"
                            else per_task[t][name][:, i]
                            for i, t in enumerate(rows)],
                           dim=0 if name != "h" else 1)
        assert torch.allclose(got[name], want, atol=1e-6, rtol=0), name


@pytest.mark.parametrize("xi", [False, True], ids=["noxi", "xi"])
def test_xdg_with_every_unit_active_is_the_agent(xi):
    """Equal to float32 rounding, not bit for bit: the fused path hands the
    RNN new weight tensors (the masked copies), and on the CPU torch then
    takes a kernel that rounds differently from the one it runs on the
    module's own flat weights (measured: 4e-7 on h, 8e-7 on theta)."""
    agent = _agent(xi)
    xdg = XdGNavAgent(agent, 2, gating=0.0, seed=0)
    assert xdg.fused and float(xdg.masks.min()) == 1.0
    x = torch.randn(2, 9, _dim(agent))
    ref = _outputs(agent, x)
    xdg.set_task(1)
    got = _outputs(xdg, x)                     # the fused path
    assert all(torch.allclose(got[n], ref[n], rtol=0, atol=1e-5) for n in ref)
    xdg.set_task([0, 1])                       # the step loop
    got = _outputs(xdg, x)
    assert all(torch.allclose(got[n], ref[n], rtol=0, atol=1e-5) for n in ref)


def _xdg_reference(xdg: XdGNavAgent, x: torch.Tensor, task: int) -> torch.Tensor:
    """The definition: h_t = mask * relu(W_ih x_t + b_ih + W_hh h_{t-1} + b_hh)."""
    from hopfield_nav.policy.isolate import _scale_inputs
    rnn = xdg.base.rnn
    m = xdg.masks[task]
    x = _scale_inputs(xdg.base, x)
    h = x.new_zeros(x.shape[0], rnn.hidden_size)
    out = []
    for t in range(x.shape[1]):
        h = torch.relu(x[:, t] @ rnn.weight_ih_l0.T + rnn.bias_ih_l0
                       + h @ rnn.weight_hh_l0.T + rnn.bias_hh_l0) * m
        out.append(h)
    return torch.stack(out, dim=1)


@pytest.mark.parametrize("xi", [False, True], ids=["noxi", "xi"])
def test_xdg_fused_path_matches_the_step_loop_and_the_definition(xi):
    agent = _agent(xi)
    xdg = XdGNavAgent(agent, 3, gating=0.5, seed=4)
    assert xdg.n_active == HIDDEN // 2
    x = torch.randn(3, 11, _dim(agent))
    with torch.no_grad():
        per_task = {}
        for k in range(3):
            xdg.set_task(k)
            feats, _ = xdg._trunk(_scale_inputs_of(xdg, x), None)
            ref = _xdg_reference(xdg, x, k)
            assert torch.allclose(feats, ref, atol=1e-5), k
            per_task[k] = _outputs(xdg, x)
        xdg.set_task([0, 1, 2])                # one task per row: step loop
        rows = _outputs(xdg, x)
    for n in rows:
        for b in range(3):
            assert torch.allclose(rows[n][..., b, :] if n == "h" else rows[n][b],
                                  per_task[b][n][..., b, :] if n == "h"
                                  else per_task[b][n][b], atol=1e-5), (n, b)


def _scale_inputs_of(xdg, x):
    from hopfield_nav.policy.isolate import _scale_inputs
    return _scale_inputs(xdg.base, x)


def test_multihead_trains_only_the_active_head():
    agent = _agent(False)
    mh = MultiHeadNavAgent(agent, 3)
    b = _data(_dim(agent))[0][0]
    mh.set_task(1)
    clone_nll(mh, *collate([b])).backward()
    g = _grads(mh)
    for k in range(3):
        s = sum(float(v.abs().sum()) for n, v in g.items()
                if n.startswith(f"heads.{k}."))
        assert (s > 0) == (k == 1), (k, s)
    assert float(g["base.rnn.weight_hh_l0"].abs().sum()) > 0


def test_xdg_trains_only_the_active_units():
    agent = _agent(False)
    xdg = XdGNavAgent(agent, 2, gating=0.5, seed=0)
    b = _data(_dim(agent))[0][0]
    xdg.set_task(0)
    clone_nll(xdg, *collate([b])).backward()
    m = xdg.masks[0].bool()
    for name in ("weight_ih_l0", "weight_hh_l0", "bias_ih_l0", "bias_hh_l0"):
        g = getattr(xdg.base.rnn, name).grad
        assert float(g[~m].abs().sum()) == 0.0, name
        assert float(g[m].abs().sum()) > 0.0, name


def test_xdg_masks_are_xdgrnnagents_masks():
    """The same seed gives the same subsets as the old suite's XdG."""
    from hopfield_nav.config import RNNAgentConfig
    from hopfield_nav.policy.isolate import XdGRNNAgent
    old = XdGRNNAgent(RNNAgentConfig(hidden_size=HIDDEN, movement_mode="continuous"),
                      10, 4, gating=0.8, seed=3)
    new = XdGNavAgent(_agent(False), 4, gating=0.8, seed=3)
    assert torch.equal(old.masks, new.masks)


def test_wrappers_refuse_an_agent_they_would_not_reproduce():
    agent = _agent(False)
    cfg = _cfg(False)
    cfg.agent.action_polar = False
    plain = NavAgent(cfg.agent, _dim(agent), action_bounds=action_bounds_from(cfg.env))
    with pytest.raises(ValueError, match="polar"):
        isolate_nav(plain, "xdg", 2)
    with pytest.raises(TypeError):
        isolate_nav(torch.nn.Linear(2, 2), "multihead", 2)
    with pytest.raises(RuntimeError, match="set_task"):
        MultiHeadNavAgent(agent, 2)(torch.randn(1, 3, _dim(agent)))


def test_a_replay_method_refuses_a_task_conditioned_policy():
    for arch in ("multihead", "xdg"):
        policy = isolate_nav(_agent(False), arch, 2)
        for name in ("er", "clear", "derpp"):
            with pytest.raises(ValueError, match="task-conditioned"):
                check_compatible(build_method(name, seed=0), policy)
            with pytest.raises(ValueError, match="task-conditioned"):
                CloneRunner(policy, build_method(name, seed=0), lr=1e-3)
        check_compatible(build_method("si"), policy)


def test_runner_refuses_a_method_on_another_speed_scale():
    with pytest.raises(ValueError, match="speed"):
        CloneRunner(_agent(False), build_method("lwf", speed_weight=1.0), lr=1e-3)


def test_runner_refuses_learning_outside_a_block():
    policy, runner = _runner("si", False)
    b = _data(_dim(policy))[0][0]
    with pytest.raises(RuntimeError, match="block_start"):
        runner.learn(b, 0)
    runner.block_start(0)
    with pytest.raises(RuntimeError, match="block_start"):
        runner.learn(b, 1)
    with pytest.raises(RuntimeError, match="block_start"):
        runner.block_end(1)


def _multihead_ewc_fisher(detour: bool) -> dict[str, torch.Tensor]:
    """Two blocks of a multi-head agent under EWC. With `detour`, a batched
    evaluation (one task id per row) sits between block 1's last update and
    its end, as a protocol run evaluates there."""
    from hopfield_nav.training.clone_methods import CloneRunner
    agent = _agent(False)
    policy = MultiHeadNavAgent(agent, 3)
    runner = CloneRunner(policy, build_method("online_ewc", seed=0), lr=1e-3)
    data = _data(_dim(policy))
    for k in range(2):
        runner.block_start(k)
        for b in data[k]:
            runner.learn(b, k)
        if detour and k == 1:
            runner.set_task([0, 1, 2])
            with torch.no_grad():
                policy(torch.randn(3, 4, _dim(policy)))
        runner.block_end(k)
    return {n: v.clone() for n, v in runner.method._fisher.items()}


def test_block_end_runs_the_method_under_the_blocks_task():
    clean = _multihead_ewc_fisher(False)
    after_eval = _multihead_ewc_fisher(True)
    assert clean.keys() == after_eval.keys()
    assert all(torch.equal(clean[n], after_eval[n]) for n in clean)
    # Block 1's head has a Fisher of its own; the third head was never used.
    assert float(clean["heads.1.movement_mean.weight"].sum()) > 0
    assert float(clean["heads.2.movement_mean.weight"].abs().sum()) == 0


@pytest.mark.parametrize("key", ["xdg_si", "lwf", "online_ewc"])
def test_the_update_runs_in_training_mode_and_restores_the_mode(key):
    """cuDNN refuses an RNN backward in eval mode (GPU smoke, job 31424304),
    and the collector leaves the agent in eval mode. Every forward with a
    backward behind it (the cloning loss, the penalty, the aux term) must
    see training mode; the agent comes back in the mode it was in. EWC's
    Fisher pass stays in eval mode and runs without cuDNN instead."""
    policy, runner = _runner(key, False)
    data = _data(_dim(policy))
    seen = []
    method = runner.method
    pen, aux = method.penalty, method.aux_loss
    method.penalty = lambda a: (seen.append(a.training), pen(a))[1]
    method.aux_loss = lambda a, r, e: (seen.append(a.training), aux(a, r, e))[1]
    for k in range(2):
        runner.block_start(k)
        for b in data[k]:
            policy.eval()
            runner.learn(b, k)
            assert policy.training is False
        runner.block_end(k)
    assert seen and all(seen)


def test_si_refuses_to_run_without_on_block_start():
    m = build_method("si", lam=1.0)
    with pytest.raises(RuntimeError, match="on_block_start"):
        m.after_step(_agent(False))


def test_reset_optimizer_each_block_clears_adams_moments_only_after_block_0():
    policy, runner = _runner("naive_reset_ep4", False)
    data = _data(_dim(policy))
    runner.block_start(0)
    runner.learn(data[0][0], 0)
    assert len(runner.optimizer.state) > 0
    runner.block_end(0)
    runner.block_start(1)
    assert len(runner.optimizer.state) == 0
    assert runner.optimizer.param_groups[0]["lr"] == 1.25e-4


# ---------------------------------------------------------------------------
# The polar head's terms
# ---------------------------------------------------------------------------

def test_polar_kl_is_zero_on_itself_and_weights_the_speed_by_0_2():
    agent = _agent(False)
    x = torch.randn(2, 5, _dim(agent))
    d = agent(x)[0]
    assert float(step_kl(d, d).detach().abs().max()) < 1e-5
    other = copy.deepcopy(agent)
    with torch.no_grad():
        for p in other.parameters():
            p.add_(0.1 * torch.randn_like(p))
    e = other(x)[0]
    full = step_kl(d, e, 1.0)
    head = step_kl(d, e, 0.0)
    part = step_kl(d, e, SPEED_WEIGHT)
    assert torch.allclose(part, head + SPEED_WEIGHT * (full - head), atol=1e-6)
    lab = 0.95 * torch.nn.functional.normalize(torch.randn(2, 5, 2), dim=-1)
    lp = d.log_prob(lab)
    assert torch.allclose(step_logp(d, lab), lp[..., 0] + SPEED_WEIGHT * lp[..., 1])


def test_as_clone_batch_masks_labels_by_alive_and_trims():
    from hopfield_nav.rollout.types import RolloutBatch
    import dataclasses
    B, T, D = 2, 6, 4
    fields = {f.name: None for f in dataclasses.fields(RolloutBatch)}
    r = RolloutBatch.__new__(RolloutBatch)
    for k in fields:
        setattr(r, k, None)
    r.obs = torch.randn(B, T, D, requires_grad=True)
    r.alive_mask = torch.tensor([[1, 1, 1, 0, 0, 0], [1, 1, 0, 0, 0, 0]], dtype=torch.float)
    r.teacher_move_action = torch.randn(B, T, 2)
    r.move_label_mask = torch.tensor([[1, 0, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]], dtype=torch.float)
    c = as_clone_batch(r)
    assert c.obs.shape == (B, 3, D) and not c.obs.requires_grad
    assert torch.equal(c.move_label_mask, torch.tensor([[1., 0., 1.], [1., 1., 0.]]))
    assert c.initial_h is None


# ---------------------------------------------------------------------------
# Loading a checkpoint: no flag is dropped or overridden quietly
# ---------------------------------------------------------------------------

def _saved_rnn_ckpt(**agent):
    base = {"movement_mode": "continuous", "hidden_size": 128,
            "num_rnn_layers": 1, "input_prev_action": True}
    base.update(agent)
    return {"cfg": {"agent": base}}


def test_restore_arch_refuses_every_typed_flag_that_differs():
    cfg = RNNTrainConfig()
    cfg.agent.hidden_size = 64
    cfg.agent.input_prev_action = False
    cfg.agent.movement_mode = "continuous"
    with pytest.raises(ValueError) as e:
        rnn_setup.restore_arch_from_ckpt(
            cfg, _saved_rnn_ckpt(),
            explicit={"hidden_size", "input_prev_action"})
    msg = str(e.value)
    assert "--hidden_size 64" in msg and "128" in msg
    assert "--input_prev_action False" in msg


def test_restore_arch_accepts_a_typed_flag_that_agrees_and_restores_untyped_ones():
    cfg = RNNTrainConfig()
    cfg.agent.hidden_size = 128
    cfg.agent.input_prev_action = False
    cfg.agent.movement_mode = "continuous"
    rnn_setup.restore_arch_from_ckpt(cfg, _saved_rnn_ckpt(),
                                     explicit={"hidden_size", "movement_mode"})
    assert cfg.agent.hidden_size == 128
    assert cfg.agent.input_prev_action is True      # untyped: the checkpoint's


def test_typed_dests_reads_what_was_typed():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--hidden_size", type=int, default=128)
    p.add_argument("--input_prev_action", action=argparse.BooleanOptionalAction)
    p.add_argument("--seed", type=int)
    p.add_argument("--lambdas", type=int, nargs="+")
    td = rnn_setup.typed_dests
    assert td(p, ["--hidden_size=64", "--no-input_prev_action", "--seed", "3"]) == \
        {"hidden_size", "input_prev_action", "seed"}
    assert td(p, ["--hidden", "64"]) == {"hidden_size"}
    assert td(p, ["--lambdas", "11", "12"]) == {"lambdas"}
    assert td(p, ["--seed", "-3"]) == {"seed"}
    assert td(p, []) == set()


def test_baseline_refuses_a_checkpoint_that_contradicts_a_typed_flag(tmp_path):
    ck = tmp_path / "ck.pt"
    torch.save(_saved_rnn_ckpt(), ck)
    cmd = [sys.executable, "-m", "analysis.continual.baseline",
           "--out", str(tmp_path / "out.json"), "--load_checkpoint", str(ck),
           "--hidden_size", "64", "--movement_mode", "continuous",
           "--device", "cpu", "--no-world_spec"]
    r = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True,
                       timeout=300)
    assert r.returncode != 0
    assert "differs from flags typed on the command line" in r.stderr
    assert "--hidden_size 64" in r.stderr


def _save_inweights(tmp_path, xi: bool) -> Path:
    cfg = _cfg(xi)
    agent = _agent(xi)
    path = tmp_path / f"iw_{int(xi)}.pt"
    torch.save({"config": asdict(cfg), "agent_state_dict": agent.state_dict()}, path)
    return path


@pytest.mark.parametrize("xi", [False, True], ids=["noxi", "xi"])
def test_load_inweights_agent_takes_the_checkpoints_architecture(tmp_path, xi):
    path = _save_inweights(tmp_path, xi)
    cfg, agent, _ = load_inweights_agent(
        str(path), "cpu", expect={"agent.hidden_size": HIDDEN,
                                  "agent.input_encoded_state": xi})
    ref = _agent(xi)
    x = torch.randn(1, 4, _dim(ref))
    a, b = _outputs(agent, x), _outputs(ref, x)
    assert all(torch.equal(a[n], b[n]) for n in a)
    with pytest.raises(ValueError, match="agent.hidden_size"):
        load_inweights_agent(str(path), "cpu", expect={"agent.hidden_size": 1024})
    with pytest.raises(KeyError):
        load_inweights_agent(str(path), "cpu", expect={"agent.no_such_field": 1})


def test_check_inweights_cfg_refuses_a_memory_agent():
    cfg = _cfg(False)
    cfg.agent.memory_backend = "hopfield"
    with pytest.raises(ValueError, match="memory_backend"):
        check_inweights_cfg(cfg)


# ---------------------------------------------------------------------------
# The grid
# ---------------------------------------------------------------------------

def test_the_grid_file_is_the_old_scripts_grid():
    grid = mg.load(mg.GRID_V1_PATH)
    assert grid["source"]["lines_sha256"] == mg.old_lines_sha256()
    old = mg.expand_old_grid()
    cfgs = grid["configs"]
    assert [c["old_tag"] for c in cfgs] == [r["old_tag"] for r in old]
    assert [c["old_args"] for c in cfgs] == [r["old_args"] for r in old]
    for c in cfgs:
        sem = mg.semantics(c["old_args"])
        assert {k: c[k] for k in sem} == sem, c["id"]
        assert c["family"] == mg.family_of(c["id"])
    n = grid["counts"]
    assert n == {"old": 58, "ported": 55, "ported_distinct": 54}
    assert len(cfgs) == n["old"]
    assert len(mg.configs(grid)) == n["ported"]
    assert len(mg.configs(grid, dedupe=True)) == n["ported_distinct"]
    assert {c["id"] for c in cfgs if not c["ported"]} == \
        {"J_hnet_b10000", "J_hnet_b100000", "J_hnet_b1000000"}
    assert grid["fixed"]["speed_weight"] == SPEED_WEIGHT


def test_the_default_grid_is_v2():
    assert mg.GRID_PATH == mg.GRID_V2_PATH
    grid = mg.load()
    assert grid["name"] == "inweights_methods_grid_v2" and grid["version"] == 2


def test_v2_is_v1_with_every_lr_times_128_over_1024():
    v1, v2 = mg.load(mg.GRID_V1_PATH), mg.load(mg.GRID_V2_PATH)
    d = v2["derived_from"]
    assert d["sha256"] == mg.file_sha256(mg.GRID_V1_PATH)
    assert d["file"] == "analysis/paper_memory/grids/inweights_methods_grid_v1.json"
    assert d["lr_scale"] == mg.LR_SCALE_V2 == 128 / 1024 == 0.125
    # Every lr exactly: 0.125 is a power of two, so the product is exact.
    pairs = {(a["lr"], b["lr"]) for a, b in zip(v1["configs"], v2["configs"])}
    assert pairs == {(3e-4, 3.75e-5), (1e-3, 1.25e-4), (3e-3, 3.75e-4)}
    assert len(v1["configs"]) == len(v2["configs"])
    for a, b in zip(v1["configs"], v2["configs"]):
        assert b["lr"] == a["lr"] * 0.125
        assert {**b, "lr": a["lr"]} == a, a["id"]
    assert v2["counts"] == v1["counts"]
    # Nothing else moved: the top level differs only in the fields that
    # name v2 and say how it was derived, and the lr entry of the knob map.
    own = {"name", "version", "note", "edge_rule", "derived_from", "configs",
           "knob_map", "registration", "_path"}
    assert set(v2) - set(v1) == {"version", "edge_rule", "derived_from",
                                 "registration"}
    assert {k: v for k, v in v1.items() if k not in own} == \
        {k: v for k, v in v2.items() if k not in own}
    assert {k: v for k, v in v1["knob_map"].items() if k != "--lr"} == \
        {k: v for k, v in v2["knob_map"].items() if k != "--lr"}
    rule = ("if the naive method's selected lr is the lowest or highest of its "
            "three values, every method's configurations are rerun at that lr "
            "before the panel B set")
    assert v2["edge_rule"] == rule and rule in v2["note"]
    for job in ("31425609", "31426109", "31427209"):
        assert job in v2["note"]
    # Its own registration: the date and runbook 0.4's row (commit 6547383).
    assert v2["registration"]["date"] == v2["registered"] == "2026-12-02"
    assert v2["registration"]["runbook_commit"] == "6547383"
    assert "6547383" in v2["note"] and "Registered 2026-12-02" in v2["note"]


@pytest.mark.parametrize("xi", [False, True], ids=["noxi", "xi"])
def test_a_runner_records_its_grid_in_describe(xi):
    agent = _agent(xi)
    c = _grid_config("A_lr1e-3_rst1_ep4")
    _, runner = mg.runner_for(c, agent, seed=0, n_tasks=3)
    rec = runner.describe()["grid"]
    assert rec == {"name": "inweights_methods_grid_v2", "version": 2,
                   "file": "analysis/paper_memory/grids/inweights_methods_grid_v2.json",
                   "sha256": mg.file_sha256(mg.GRID_V2_PATH),
                   "config_id": "A_lr1e-3_rst1_ep4", "lr_override": None}
    _, ro = mg.runner_for(c, agent, seed=0, n_tasks=3, lr_override=1e-5)
    assert ro.lr == 1e-5 and ro.describe()["grid"]["lr_override"] == 1e-5
    # A v1 configuration is not v2's: it needs its own grid, and then the
    # runner says v1.
    v1 = mg.load(mg.GRID_V1_PATH)
    c1 = next(x for x in v1["configs"] if x["id"] == "A_lr1e-3_rst1_ep4")
    with pytest.raises(ValueError, match="not in grid"):
        mg.runner_for(c1, agent, seed=0, n_tasks=3)
    _, r1 = mg.runner_for(c1, agent, seed=0, n_tasks=3, grid=v1)
    assert r1.describe()["grid"]["version"] == 1 and r1.lr == 1e-3
    assert r1.describe()["grid"]["sha256"] == mg.file_sha256(mg.GRID_V1_PATH)


@pytest.mark.parametrize("cid", ["A_lr1e-3_rst0_ep1", "M_multihead", "N_xdg_g0.5"])
def test_runs_built_from_one_loaded_agent_all_start_from_its_weights(cid):
    """A driver that loads the checkpoint once and builds several runs from
    it: training the first run's policy leaves the loaded agent as it was,
    so the second run starts from the checkpoint's weights too."""
    agent = _agent(False)
    loaded = {n: p.detach().clone() for n, p in agent.state_dict().items()}
    c = _grid_config(cid)
    policy1, runner1 = mg.runner_for(c, agent, seed=0, n_tasks=2)
    data = _data(_dim(agent))
    runner1.block_start(0)
    for b in data[0]:
        runner1.learn(b, 0)
    runner1.block_end(0)
    assert all(torch.equal(agent.state_dict()[n], v) for n, v in loaded.items())
    policy2, _ = mg.runner_for(c, agent, seed=0, n_tasks=2)
    assert policy2 is not agent and policy1 is not agent
    fresh, _ = mg.runner_for(c, _agent(False), seed=0, n_tasks=2)
    s2, sf = policy2.state_dict(), fresh.state_dict()
    assert s2.keys() == sf.keys()
    assert all(torch.equal(s2[n], sf[n]) for n in sf)
    s1 = policy1.state_dict()
    assert any(not torch.equal(s1[n], sf[n]) for n in sf)


def test_r_none_is_a_duplicate_of_its_a_configuration():
    by_id = {c["id"]: c for c in mg.load()["configs"]}
    r, a = by_id["R_none"], by_id[by_id["R_none"]["duplicate_of"]]
    keys = mg.semantics(r["old_args"]).keys()
    assert {k: r[k] for k in keys} == {k: a[k] for k in keys}


@pytest.mark.parametrize("xi", [False, True], ids=["noxi", "xi"])
def test_every_ported_configuration_builds(xi):
    agent = _agent(xi)
    for c in mg.configs():
        policy, runner = mg.runner_for(c, agent, seed=0, n_tasks=3)
        assert runner.lr == c["lr"] and runner.epochs == c["epochs"]
        assert runner.describe()["grid"]["config_id"] == c["id"]
        if c["arch"] == "xdg":
            assert policy.gating == c["xdg_gating"]
        if c["method"] != "none":
            assert runner.method.name == c["method"]
    with pytest.raises(ValueError, match="not ported"):
        mg.runner_for(_grid_config("J_hnet_b10000"), agent, seed=0, n_tasks=3)


# ---------------------------------------------------------------------------
# End to end on the collector: every method over two arenas
# ---------------------------------------------------------------------------

def _collector_cfg(xi: bool):
    from hopfield_nav.tests.fixtures import make_stub_cfg
    cfg = make_stub_cfg(movement_mode="continuous", input_hopfield_signal=False,
                        input_prev_reward=True, input_prev_action=True,
                        input_sensory=True, batch_envs=1, steps_per_rollout=25)
    src = _cfg(xi)
    cfg.agent = copy.deepcopy(src.agent)
    cfg.agent.input_hopfield_signal = False
    cfg.env.size = 10
    cfg.env.distal_amp = 1.0
    cfg.env.goal_radius = 1.0
    cfg.env.min_action_norm, cfg.env.max_action_norm = 0.5, 1.0
    cfg.teacher_mode = "goal"
    cfg.label_speed_frac = 0.9
    return cfg


@pytest.mark.parametrize("xi", [False, True], ids=["noxi", "xi"])
@pytest.mark.parametrize("key", sorted(REPRESENTATIVE))
def test_each_method_runs_on_collected_episodes_over_two_arenas(key, xi):
    from hopfield_nav.rollout.collector import RolloutCollector
    from hopfield_nav.tests.fixtures import StubVectorHash
    from hopfield_nav.world.env import make_env
    cfg = _collector_cfg(xi)
    collector = RolloutCollector(StubVectorHash(Npos=16, embed_dim=EMBED), cfg,
                                 EMBED, torch.device("cpu"))
    torch.manual_seed(0)
    np.random.seed(0)
    dim = compute_input_dim(cfg.agent, EMBED, cfg.env.observation_size)
    agent = NavAgent(cfg.agent, dim, action_bounds=action_bounds_from(cfg.env))
    policy, runner = mg.runner_for(_grid_config(REPRESENTATIVE[key]), agent,
                                   seed=0, n_tasks=2)
    start = {n: p.detach().clone() for n, p in policy.named_parameters()}
    envs = []
    for k, goal in enumerate([(7, 2), (2, 7)]):
        env = make_env(cfg.env, "continuous", seed=11 + k)
        env.set_goal(goal)
        envs.append(env)
    logs = []
    for k, env in enumerate(envs):
        runner.block_start(k)
        for _ in range(3):
            runner.set_task(k)
            r = collector.collect_rollout(
                env, policy, [None], allow_store=True, h_rnn=None,
                env_offset=(3, 4), task_mode=True, store_fired_init=None,
                ends_on_goal=True, freeze_done_state=True, teacher_beta=0.0)
            assert r.teacher_move_action is not None
            logs.append(runner.learn(r, k))
        runner.block_end(k)
    for out in logs:
        assert all(math.isfinite(v) for v in out.values()), out
        assert out["n_labelled"] > 0
    if EXTRA[key] == "replay":
        assert logs[-1]["n_replay_batches"] >= 1
    if EXTRA[key] in ("penalty", "aux"):
        name = "penalty" if EXTRA[key] == "penalty" else "aux_loss"
        assert any(out.get(name, 0.0) > 0 for out in logs[3:]), key
    moved = sum(float((p.detach() - start[n]).abs().sum())
                for n, p in policy.named_parameters())
    assert moved > 0
    # Evaluation: every arena in one batch, one task id per row.
    runner.set_task([0, 1])
    x = torch.randn(2, 4, dim)
    with torch.no_grad():
        d = policy(x)[0]
    assert isinstance(d, PolarMove) and d.theta.shape == (2, 4)


def test_the_gpu_smoke_runs_each_method_on_the_stub_world():
    """`methods_smoke.run_method`, on the CPU stub world, for every method
    the GPU smoke runs (only `main`'s checkpoint and world loading differ)."""
    from analysis.paper_memory import methods_smoke
    from hopfield_nav.rollout.collector import RolloutCollector
    from hopfield_nav.tests.fixtures import StubVectorHash
    from hopfield_nav.world.env import make_env
    cfg = _collector_cfg(True)
    collector = RolloutCollector(StubVectorHash(Npos=16, embed_dim=EMBED), cfg,
                                 EMBED, torch.device("cpu"))
    dim = compute_input_dim(cfg.agent, EMBED, cfg.env.observation_size)
    torch.manual_seed(0)
    agent = NavAgent(cfg.agent, dim, action_bounds=action_bounds_from(cfg.env))
    envs = []
    for k, goal in enumerate([(7, 2), (2, 7)]):
        env = make_env(cfg.env, "continuous", seed=11 + k)
        env.set_goal(goal)
        env.goals_active = True
        envs.append(env)
    for cid in methods_smoke.METHODS:
        res = methods_smoke.run_method(cid, agent, cfg, collector, envs,
                                       [(3, 4), (3, 4)], updates=2, seed=0,
                                       device=torch.device("cpu"))
        assert len(res["updates"]) == 4, cid
        assert res["grid"]["version"] == 2 and res["grid"]["config_id"] == cid
        assert all(r["param_change_l2"] > 0 for r in res["updates"]), cid
        x = res["xdg_fused_vs_loop"]
        assert (x is not None) == cid.startswith("N")
        if x is not None:
            assert x["xdg_fused_vs_loop"] < 1e-4 and x["agent_full_vs_step"] < 1e-4
    res = methods_smoke.run_method("E_derpp_a1", agent, cfg, collector, envs,
                                   [(3, 4), (3, 4)], updates=1, seed=0,
                                   device=torch.device("cpu"), lr_override=1e-4)
    assert res["lr"] == 1e-4 and res["lr_override"] == 1e-4
    assert res["grid"]["lr_override"] == 1e-4
    rows = methods_smoke.probe_lr(agent, collector, envs[0], (3, 4),
                                  [1e-3, 1e-4], seed=0)
    assert [r["lr"] for r in rows] == [1e-3, 1e-4]
    for r in rows:
        # Adam's first step is lr x sign(gradient) in every entry, so its top
        # singular value is at most lr x hidden size.
        assert 0 < r["dW_hh_sigma_max_over_lr_x_hidden"] <= 1.0 + 1e-4
        assert r["first_nonfinite_step"] is None and r["nll_after"] is not None


def test_a_survival_run_stops_at_the_first_diverged_update():
    from analysis.paper_memory import methods_smoke
    from hopfield_nav.rollout.collector import RolloutCollector
    from hopfield_nav.tests.fixtures import StubVectorHash
    from hopfield_nav.world.env import make_env
    cfg = _collector_cfg(False)
    collector = RolloutCollector(StubVectorHash(Npos=16, embed_dim=EMBED), cfg,
                                 EMBED, torch.device("cpu"))
    dim = compute_input_dim(cfg.agent, EMBED, cfg.env.observation_size)
    torch.manual_seed(0)
    agent = NavAgent(cfg.agent, dim, action_bounds=action_bounds_from(cfg.env))
    with torch.no_grad():
        agent.rnn.weight_hh_l0.mul_(0.5)
    env = make_env(cfg.env, "continuous", seed=11)
    env.set_goal((7, 2))
    env.goals_active = True
    calm = methods_smoke.run_method("R_none", agent, cfg, collector, [env],
                                    [(3, 4)], updates=3, seed=0,
                                    device=torch.device("cpu"), lr_override=1e-5,
                                    stop_on_divergence=True)
    assert calm["diverged"] is None and len(calm["updates"]) == 3
    assert all(r["h_abs_max"] < methods_smoke.DIVERGED_H for r in calm["updates"])
    old = methods_smoke.DIVERGED_H
    try:
        # A threshold below the state's size: the first update is a divergence.
        methods_smoke.DIVERGED_H = 0.0
        hot = methods_smoke.run_method("R_none", agent, cfg, collector, [env],
                                       [(3, 4)], updates=3, seed=0,
                                       device=torch.device("cpu"),
                                       lr_override=1e-5, stop_on_divergence=True)
    finally:
        methods_smoke.DIVERGED_H = old
    assert hot["diverged"] == {"block": 0, "update": 0, **{
        k: hot["diverged"][k] for k in ("h_abs_max", "first_nonfinite_step")}}
    assert hot["updates"] == []
    # Four optimizer steps per update at a huge lr: the state blows up between
    # two of them and the next forward refuses NaN parameters; a survival run
    # records that as a divergence inside the update (job 31426109, xi arm).
    torch.manual_seed(0)
    fresh = NavAgent(cfg.agent, dim, action_bounds=action_bounds_from(cfg.env))
    inside = methods_smoke.run_method("A_lr1e-3_rst1_ep4", fresh, cfg, collector,
                                      [env], [(3, 4)], updates=3, seed=0,
                                      device=torch.device("cpu"), lr_override=30.0,
                                      stop_on_divergence=True)
    assert inside["diverged"]["inside_update"] is True
    assert inside["diverged"]["update"] == 0
    with pytest.raises(ValueError, match="invalid values"):
        torch.manual_seed(0)
        fresh = NavAgent(cfg.agent, dim, action_bounds=action_bounds_from(cfg.env))
        methods_smoke.run_method("A_lr1e-3_rst1_ep4", fresh, cfg, collector,
                                 [env], [(3, 4)], updates=3, seed=0,
                                 device=torch.device("cpu"), lr_override=30.0)


def test_survival_grid_runs_every_distinct_ported_configuration_at_its_own_lr(
        tmp_path, monkeypatch):
    """`main --survival_grid` on the CPU stub world, with a two-configuration
    grid file: the checkpoint and world loading are replaced by the stub."""
    import json
    from analysis.paper_memory import methods_smoke
    from hopfield_nav.tests.fixtures import StubVectorHash
    from hopfield_nav.world.env import make_env
    cfg = _collector_cfg(False)
    dim = compute_input_dim(cfg.agent, EMBED, cfg.env.observation_size)
    torch.manual_seed(0)
    agent = NavAgent(cfg.agent, dim, action_bounds=action_bounds_from(cfg.env))
    env = make_env(cfg.env, "continuous", seed=11)
    env.set_goal((7, 2))
    env.goals_active = True
    seen = {}

    def fake_world(c, ckpt, n, device, world=None):
        seen["world"] = world
        return StubVectorHash(Npos=16, embed_dim=EMBED), EMBED, [env], [(3, 4)], "stub"

    monkeypatch.setattr(methods_smoke, "load_inweights_agent",
                        lambda path, device, expect=None: (cfg, agent, None))
    monkeypatch.setattr(methods_smoke, "_world", fake_world)
    v2 = json.loads(mg.GRID_V2_PATH.read_text())
    keep = {"R_none", "A_lr3e-4_rst0_ep1", "C_ewc_lam100", "J_hnet_b10000"}
    v2["configs"] = [c for c in v2["configs"] if c["id"] in keep]
    gpath = tmp_path / "grid.json"
    gpath.write_text(json.dumps(v2))
    out = tmp_path / "s.json"
    methods_smoke.main(["--ckpt", "x.pt", "--out", str(out), "--arenas", "1",
                        "--updates", "2", "--device", "cpu", "--skip_methods",
                        "--survival_grid", "--grid", str(gpath),
                        "--world", "w.json"])
    res = json.loads(out.read_text())
    assert seen["world"] == "w.json"
    assert res["grid"]["name"] == "inweights_methods_grid_v2"
    assert res["grid"]["sha256"] == mg.file_sha256(gpath)
    rows = {r["id"]: r for r in res["survival_grid"]}
    # R_none is a duplicate and the hypernetwork is not ported.
    assert set(rows) == {"A_lr3e-4_rst0_ep1", "C_ewc_lam100"}
    assert rows["A_lr3e-4_rst0_ep1"]["lr"] == 3.75e-5
    assert rows["C_ewc_lam100"]["lr"] == 1.25e-4
    for r in rows.values():
        assert r["lr_override"] is None and r["updates_done"] == 2
        assert len(r["nll_before"]) == len(r["param_change_l2"]) == 2


def test_trunk_stats_measure_a_blown_up_state_instead_of_raising():
    from analysis.paper_memory import methods_smoke
    agent = _agent(False)
    with torch.no_grad():
        agent.rnn.weight_hh_l0.mul_(50.0)
    obs = torch.randn(1, 60, _dim(agent)) * 10
    s = methods_smoke._trunk_stats(agent, obs)
    assert s["first_nonfinite_step"] is not None and s["first_nonfinite_step"] > 0
    from torch.distributions import Distribution
    assert Distribution._validate_args is True
