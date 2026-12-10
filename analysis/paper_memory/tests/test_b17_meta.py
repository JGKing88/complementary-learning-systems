"""B17: the meta-learned in-weights agents (analysis/paper_memory/meta.py).

The fast tests run on CPU at width 16 with a stub field. The slow tests train
a tiny meta-training end to end through train_navigate (CPU, about a minute
in all). Gate G1 on real arenas at the paper's width runs in a GPU job
(``meta_jobs g1``); here it runs at width 16, through B11's learner and
through B11's whole adapter.
"""
from __future__ import annotations

import copy
import dataclasses
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from analysis.paper_memory import contract, launcher, store
from analysis.paper_memory import inweights_adapter as IW
from analysis.paper_memory import meta as M
from analysis.paper_memory import protocol as P
from analysis.paper_memory.tests.fake_agenthash import OBS, SIZE, fake_specs
from analysis.paper_memory.tests.fixtures_b4b5 import (  # noqa: F401 (fixture)
    iw_config, make_parent, repo_contract, train_config)

REPO_ROOT = Path(__file__).resolve().parents[3]
HIDDEN = 16
EMBED = 8
NPOS = 60
T_TRIAL = 30
LR = 1.25e-4                       # R_none's lr


# ---------------------------------------------------------------------------
# A small in-weights agent and its lifetimes
# ---------------------------------------------------------------------------

def small_cfg(arm: str = "noxi", rows: int = 4):
    from hopfield_nav.evaluation.checkpoint_io import cfg_from_checkpoint

    cfg = cfg_from_checkpoint(iw_config(arm))
    cfg.env = dataclasses.replace(cfg.env, size=SIZE, observation_size=OBS, goal_radius=1.0)
    cfg.agent = dataclasses.replace(cfg.agent, hidden_size=HIDDEN)
    if arm == "xi":
        cfg.agent = dataclasses.replace(cfg.agent, encoded_state_dim=EMBED,
                                        encoded_state_last=True)
    cfg.steps_per_rollout = T_TRIAL
    cfg.batch_envs = rows
    cfg.device = "cpu"
    cfg.teacher_mode = "goal"
    cfg.label_speed_frac = 0.9
    cfg.lifetime_order = "stream"
    cfg.meta_inner_config = M.DEFAULT_INNER_CONFIG
    return cfg


def small_agent(cfg, seed: int = 0):
    from hopfield_nav.evaluation.checkpoint_io import load_agent

    embed = EMBED if cfg.agent.input_encoded_state else 0
    torch.manual_seed(seed)
    agent = load_agent(cfg, None, embed, torch.device("cpu"))
    if embed:
        with torch.no_grad():
            agent.encoded_state_scale.copy_(torch.linspace(0.5, 2.0, EMBED))
    # train_navigate freezes the store head (--freeze_store)
    agent.store_head.weight.requires_grad_(False)
    agent.store_head.bias.requires_grad_(False)
    return agent


def stub_vh():
    from hopfield_nav.tests.fixtures import StubVectorHash
    return StubVectorHash(Npos=NPOS, embed_dim=EMBED)


def collector_for(cfg):
    from hopfield_nav.rollout.collector import RolloutCollector
    embed = EMBED if cfg.agent.input_encoded_state else 0
    return RolloutCollector(stub_vh(), cfg, embed, torch.device("cpu"))


def arenas_for(cfg, n: int = 2, seed: int = 0):
    return P.build_arenas(fake_specs(n, seed), cfg.env, "continuous", 1.0)


def with_row(agent, theta: dict, r: int, dtype=None):
    """A copy of ``agent`` holding row ``r`` of ``theta``."""
    a = copy.deepcopy(agent)
    if dtype is not None:
        a = a.to(dtype)
    with torch.no_grad():
        named = dict(a.named_parameters())
        for n, v in theta.items():
            named[n].copy_(v[r])
    return a


def perturbed(policy, rows: int, scale: float = 0.05, dtype=None, seed: int = 3):
    g = torch.Generator().manual_seed(seed)
    theta = policy.stack(rows, dtype)
    for n in theta:
        theta[n] = theta[n] + scale * torch.randn(theta[n].shape, generator=g,
                                                  dtype=theta[n].dtype)
    return theta


def run_lifetime(trainer, cfg, *, n: int = 2, k: int = 2, seed: int = 0, starts=None):
    """One lifetime of the trainer's rows over ``n`` small arenas in block
    order; ``starts``, a list, gets each trial's start cells (R, 2)."""
    from hopfield_nav.rollout import collector as collector_mod

    arenas = arenas_for(cfg, n, seed)
    envs = [copy.deepcopy(a.env) for a in arenas]
    for i, e in enumerate(envs):
        e.rng = np.random.RandomState(100 * seed + i)
    collector = collector_for(cfg)
    base = collector_mod.ContinuousVecEnv
    if starts is not None:
        class Recording(base):
            def reset_all(self):
                super().reset_all()
                starts.append(self._pos_f.copy())
        collector_mod.ContinuousVecEnv = Recording
    torch.manual_seed(seed)
    np.random.seed(seed)
    try:
        rollouts, order = trainer.run_lifetime(
            collector, trainer.policy.agent, envs, [a.offset for a in arenas], n_envs=n,
            iters=None, epsilon=0.0, teacher_beta=0.0, k=k)
    finally:
        collector_mod.ContinuousVecEnv = base
    return arenas, rollouts, order


def lifetime_trainer(arm="noxi", rows=4, inner=None, per_weight=False, seed=0):
    cfg = small_cfg(arm, rows)
    cfg.meta_per_weight_lr = per_weight
    agent = small_agent(cfg, seed)
    t = M.MetaTrainer(cfg, agent, inner=inner)
    t.records = []
    return cfg, agent, t


# ---------------------------------------------------------------------------
# The stacked forward
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("arm", ["noxi", "xi"])
def test_the_stacked_forward_is_navagents_forward_row_by_row(arm):
    """Each row's movement distribution, values and final state equal a
    NavAgent holding that row's weights (the xi arm scales xi as the agent
    does), and RowsAgent's one-step forward from a given state equals the
    agent's."""
    cfg = small_cfg(arm)
    agent = small_agent(cfg)
    pol = M.StackedPolicy(agent)
    theta = perturbed(pol, 3)
    D = agent.rnn.input_size
    x = torch.randn(3, 2, 7, D, generator=torch.Generator().manual_seed(1))
    torch.set_grad_enabled(False)
    feats, h = pol.trunk(theta, x)
    mv = pol.move(theta, feats)
    _, val = pol.store_value(feats)
    h1 = torch.randn(1, 3, HIDDEN)
    rows = M.RowsAgent(pol, theta)
    mv1, _, val1, hn1 = rows(x[:, 0, :1], h1)
    worst = 0.0
    for r in range(3):
        a = with_row(agent, theta, r)
        for n in range(2):
            md, _, v, hn = a(x[r, n:n + 1])
            for f in ("theta", "kappa", "speed_mu", "speed_nu"):
                worst = max(worst, float((getattr(md, f)[0] - getattr(mv, f)[r, n]).abs().max()))
            worst = max(worst, float((v[0] - val[r, n]).abs().max()),
                        float((hn[0, 0] - h[r, n]).abs().max()))
        md, _, v, hn = a(x[r, :1, :1], h1[:, r:r + 1])
        worst = max(worst, float((md.kappa[0] - mv1.kappa[r]).abs().max()),
                    float((md.theta[0] - mv1.theta[r]).abs().max()),
                    float((v[0] - val1[r]).abs().max()),
                    float((hn[0, 0] - hn1[0, r]).abs().max()))
    torch.set_grad_enabled(True)
    assert worst < 1e-5, worst


def test_the_stacked_forward_refuses_another_network():
    cfg = small_cfg()
    cfg.agent = dataclasses.replace(cfg.agent, rnn_nonlinearity="tanh")
    with pytest.raises(ValueError, match="ReLU RNN"):
        M.StackedPolicy(small_agent(cfg))
    agent = small_agent(small_cfg())
    agent.store_head.weight.requires_grad_(True)
    M.StackedPolicy(agent)                      # B11's learner leaves it trainable
    agent.movement_mean.weight.requires_grad_(False)
    with pytest.raises(ValueError, match="trainable parameters"):
        M.StackedPolicy(agent)


# ---------------------------------------------------------------------------
# The inner step: B11's clip and Adam, per row
# ---------------------------------------------------------------------------

def test_row_adam_is_clip_grad_norm_then_torchs_adam_for_each_row():
    """Three rows, four steps, some rows inactive on some steps, gradients
    that the clip cuts on odd steps: each row's weights and step count are
    those of clip_grad_norm_(1.0) and torch.optim.Adam on that row alone."""
    g = torch.Generator().manual_seed(0)
    shapes = {"a": (4, 3), "b": (5,)}
    R = 3
    theta = {n: torch.randn(R, *s, generator=g, dtype=torch.float64) for n, s in shapes.items()}
    opt = M.RowAdam(theta, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, max_grad_norm=1.0)
    refs = []
    for r in range(R):
        ps = [theta[n][r].clone().requires_grad_(True) for n in shapes]
        refs.append((ps, torch.optim.Adam(ps, lr=1e-3)))
    pattern = [[1, 1, 1], [1, 0, 1], [0, 0, 1], [1, 1, 1]]
    for t, act in enumerate(pattern):
        scale = 5.0 if t % 2 else 0.1
        grads = {n: scale * torch.randn(R, *s, generator=g, dtype=torch.float64)
                 for n, s in shapes.items()}
        theta, norms = opt.step(theta, grads, torch.tensor(act, dtype=torch.bool))
        for r in range(R):
            want = math.sqrt(sum(float((grads[n][r] ** 2).sum()) for n in shapes))
            assert float(norms[r]) == pytest.approx(want, rel=1e-12)
            if not act[r]:
                continue
            ps, o = refs[r]
            for p, n in zip(ps, shapes):
                p.grad = grads[n][r].clone()
            torch.nn.utils.clip_grad_norm_(ps, 1.0)
            o.step()
    assert opt.steps.tolist() == [3, 2, 4]
    for r in range(R):
        for p, n in zip(refs[r][0], shapes):
            assert torch.allclose(theta[n][r], p.detach(), rtol=0, atol=1e-15), (r, n)


def _trial_tensors(D, R=2, L=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    obs = torch.randn(R, L, D, generator=g)
    th = torch.rand(R, L, generator=g) * 2 * math.pi
    labels = torch.stack([th.cos(), th.sin()], -1) * 0.95
    return obs, labels


def test_a_row_whose_trial_has_no_labelled_step_takes_no_step():
    """CloneLearner skips an episode without a labelled step: the row keeps
    its weights, moments and step count; the other rows step."""
    cfg, agent, t = lifetime_trainer(rows=2)
    theta = t.policy.stack(2)
    opt = t.new_optimizer(theta)
    obs, labels = _trial_tensors(agent.rnn.input_size)
    mask = torch.tensor([[1.0] * 6, [0.0] * 6])
    n_alive = torch.tensor([6, 6])
    new, st = t.inner_step(theta, opt, (obs, labels, mask, n_alive))
    assert st["active"].tolist() == [True, False] and opt.steps.tolist() == [1, 0]
    for n in M.ADAPTED:
        assert torch.equal(new[n][1], theta[n][1]), n
        assert torch.equal(opt.m[n][1], torch.zeros_like(opt.m[n][1])), n
    assert any(not torch.equal(new[n][0], theta[n][0]) for n in M.ADAPTED)
    same, st = t.inner_step(new, opt, (obs, labels, torch.zeros(2, 6), n_alive))
    assert same is new and opt.steps.tolist() == [1, 0] and not st["active"].any()


def test_the_inner_loss_is_the_masked_mean_nll_and_its_norm_is_taken_before_the_clip():
    """Adam hides a loss's scale from the weights, so the step's own record
    says which loss it took: per row, the mean over labelled steps of
    -(log p(heading) + 0.2 log p(speed)) (CloneLearner's), and the norm of
    its gradient before the clip, which decides whether the clip acts."""
    from hopfield_nav.continual.policy_io import step_logp

    cfg, agent, t = lifetime_trainer(rows=2)
    agent64 = copy.deepcopy(agent).double()
    t64 = M.MetaTrainer(cfg, agent64)
    theta = perturbed(t64.policy, 2, dtype=torch.float64)
    obs, labels = _trial_tensors(agent.rnn.input_size, L=8)
    mask = torch.tensor([[1.0] * 8, [1.0] * 3 + [0.0] * 5])
    n_alive = torch.tensor([8, 4])
    _, st = t64.inner_step(theta, t64.new_optimizer(theta), (obs, labels, mask, n_alive))
    for r in range(2):
        a = with_row(agent64, theta, r)
        params = [dict(a.named_parameters())[n] for n in M.ADAPTED]
        md, _, _, _ = a(obs[r:r + 1].double())
        lp = step_logp(md, labels[r:r + 1].double(), 0.2)
        loss = -(lp * mask[r:r + 1].double()).sum() / mask[r].sum()
        g = torch.autograd.grad(loss, params)
        norm = math.sqrt(sum(float((x ** 2).sum()) for x in g))
        assert float(st["loss"][r]) == pytest.approx(float(loss), rel=1e-10)
        assert float(st["grad_norm"][r]) == pytest.approx(norm, rel=1e-9)


def test_a_finished_rows_padding_reaches_neither_the_state_nor_the_loss():
    """A row that finished early holds its state over the rest of the
    trial, as the collector's freeze_done_state does. Here the recurrent
    weights double the state each step, so 300 steps of padding would reach
    inf (G2's first run failed so, at a fresh init of width 1024). The inner
    step and the outer loss stay finite and equal the ones on the rows cut
    to their alive steps."""
    cfg, agent, t = lifetime_trainer(rows=2)
    D, H = agent.rnn.input_size, HIDDEN
    theta = t.policy.stack(2)
    theta["rnn.weight_hh_l0"] = 2.0 * torch.eye(H).expand(2, H, H).clone()
    theta["rnn.bias_hh_l0"] = torch.full((2, H), 0.1)
    obs, labels = _trial_tensors(D, R=2, L=300)
    n_alive = torch.tensor([5, 7])
    mask = M._alive(n_alive, 300).float()
    mask[:, -1] = 0.0
    feats, _ = t.policy.trunk(theta, obs.unsqueeze(1))
    assert not torch.isfinite(feats).all()          # unfrozen, the padding overflows
    new, st = t.inner_step(theta, t.new_optimizer(theta), (obs, labels, mask, n_alive))
    assert all(torch.isfinite(v).all() for v in new.values())
    assert torch.isfinite(st["loss"]).all() and st["active"].all()
    for r in range(2):
        n = int(n_alive[r])
        one = {k: v[r:r + 1] for k, v in theta.items()}
        cut = (obs[r:r + 1, :n], labels[r:r + 1, :n], mask[r:r + 1, :n], n_alive[r:r + 1])
        ref, _ = t.inner_step(one, t.new_optimizer(one), cut)
        for k in M.ADAPTED:
            # float32 rounding of weights near 2.0 (one ulp is 2e-3 of a step)
            assert torch.allclose(new[k][r], ref[k][0], rtol=1e-6, atol=1e-3 * LR), (r, k)
    trial = (obs, labels, mask, n_alive)
    out = t.outer_gradient(theta, [trial], [0], t.new_optimizer(theta))
    assert torch.isfinite(out["loss"]).all()
    assert all(torch.isfinite(v).all() for v in t.acc.values())


def test_pass_trials_take_no_step_and_each_trial_runs_on_the_weights_so_far():
    """Inner steps follow the FIRST and FOLLOW_UP trials only, and each
    trial is collected with the row's weights after the steps before it:
    the collector's log-probabilities of the actions it took equal the
    stacked policy's at those weights (a large inner lr makes the weights
    move enough to tell)."""
    from hopfield_nav.rollout.lifetime import RETURN, trial_kinds

    inner = {**M.inner_learner(M.DEFAULT_INNER_CONFIG), "lr": 3e-2}
    cfg, agent, t = lifetime_trainer(inner=inner)
    called = []
    real = t.inner_step

    def spy(theta, opt, trial, skip=None):
        called.append(len(t._collected))
        return real(theta, opt, trial, skip=skip)

    t._collected = []
    orig_trial = M._trial

    def counting_trial(r):
        t._collected.append(r)
        return orig_trial(r)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(M, "_trial", counting_trial)
        mp.setattr(t, "inner_step", spy)
        _, rollouts, order = run_lifetime(t, cfg, n=2, k=2)
    kinds = trial_kinds(order)
    assert order == [0, 0, 1, 1, 0]
    assert called == [i + 1 for i, kd in enumerate(kinds) if int(kd) != RETURN] == [1, 2, 3, 4]
    rec = t.records[0]
    assert not rec["diverged"].any()
    theta = {n: v.clone() for n, v in rec["theta0"].items()}
    opt = t.new_optimizer(theta)
    gap_from_start = 0.0
    for i, (r, kd) in enumerate(zip(rollouts, kinds)):
        L = rec["trials"][i][0].shape[1]
        alive = r.alive_mask[:, :L] > 0
        feats, _ = t.policy.trunk(theta, r.obs[:, :L].unsqueeze(1))
        lp = t.policy.move(theta, feats).log_prob(r.move_actions[:, :L].unsqueeze(1)).sum(-1)[:, 0]
        assert float((lp - r.move_log_probs[:, :L]).abs()[alive].max()) < 1e-4, i
        f0, _ = t.policy.trunk(rec["theta0"], r.obs[:, :L].unsqueeze(1))
        lp0 = t.policy.move(rec["theta0"], f0).log_prob(
            r.move_actions[:, :L].unsqueeze(1)).sum(-1)[:, 0]
        gap_from_start = max(gap_from_start, float((lp0 - lp).abs()[alive].max()))
        if int(kd) != RETURN:
            theta, _ = t.inner_step(theta, opt, rec["trials"][i])
    assert gap_from_start > 1e-2
    for n in M.ADAPTED:
        assert torch.equal(theta[n], rec["theta"][n]), n


# ---------------------------------------------------------------------------
# Gate G1 at width 16 (the GPU job runs it at the paper's width)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("arm", ["noxi", "xi"])
def test_g1_the_inner_loop_ends_where_b11s_learner_does(arm):
    """A 2-arena lifetime (k = 3: 6 inner steps per row, 4 rows): the inner
    loop replayed in float64 ends within 1e-6 of a step of B11's learner
    (method_grid.runner_for, R_none) in float64 on the same batches; the live
    float32 run is within 5% of a step of B11's learner in float32; and
    every row moved by more than a step, so the comparison is not empty."""
    cfg, agent, t = lifetime_trainer(arm)
    run_lifetime(t, cfg, n=2, k=3)
    rows = M.g1_rows(t, t.records[0])
    assert len(rows) == 4
    for r in rows:
        assert r["steps"] >= 3
        assert r["replay_vs_b11"]["max_over_lr"] < 1e-6, r
        assert r["live_vs_b11"]["max_over_lr"] < 5e-2, r
        assert r["live_vs_replay"]["max_over_lr"] < 5e-2, r
        # the yardstick: rounding alone, B11's learner in float32 against float64
        assert 0 < r["b11_live_vs_b11"]["max_over_lr"] < 5e-2, r
        assert r["moved"]["max_over_lr"] > 1.0, r


def _replay_through_the_adapter(monkeypatch, arm, cfg, agent, t, arenas, order, starts,
                                row):
    """Drive B11's InWeightsAdapter (naive, R_none) through the lifetime's
    new-arena trials for one row: each a store-allowed episode through the
    protocol driver from the trial's start cell, its sampler replaced by the
    actions the collector took. Returns the adapter's adapted weights."""
    from analysis.paper_memory.tests.test_b11_inweights_adapter import _ReplayRng
    from analysis.paper_memory.xi_tables import XiTables, _scaffold_of, arena_table
    from hopfield_nav.rollout.lifetime import RETURN, trial_kinds

    rec = t.records[0]
    start_agent = with_row(agent, rec["theta0"], row)
    embed = EMBED if arm == "xi" else 0
    model = IW.InWeightsModel(cfg=cfg, agent=start_agent, device="cpu",
                              raw_config=dataclasses.asdict(cfg), checkpoint="stub",
                              embed_dim=embed)
    spec = IW.learner_spec(f"smoke--T2-iw-naive-pre-{arm}-s42@final--2x2--p0",
                           dataclasses.asdict(cfg), protocol_seed=0, n_arenas=2,
                           driver_args=["--grid-config", M.DEFAULT_INNER_CONFIG],
                           parent_name=("pre",))
    xi = None
    if embed:
        specs = [a.spec for a in arenas]
        xi = XiTables(xi=np.stack([arena_table(stub_vh(), s) for s in specs]),
                      arenas=tuple(specs), meta={"stub": True, "scaffold": _scaffold_of(cfg)})
    ad = IW.InWeightsAdapter(model, spec, stream=42, protocol_seed=0, xi=xi)
    polar = start_agent.polar_head
    current = {}
    monkeypatch.setattr(P, "episode_rng", lambda *k: current["rng"])
    begun = -1
    for i, (j, kd) in enumerate(zip(order, trial_kinds(order))):
        if int(kd) == RETURN:
            continue
        if j != begun:
            ad.begin_block(j, arenas[j])
            begun = j
        n = int(rec["trials"][i][3][row])
        acts = t._rollouts[i].move_actions[row, :n].numpy()
        current["rng"] = _ReplayRng(list(acts), float(polar.lo), float(polar.hi - polar.lo))
        start = tuple(int(v) for v in np.rint(starts[i][row]))
        prow = P.Row(arena=arenas[j], phase=P.PHASE_STORE, update=i + 1, episode=0,
                     start=start, key=(42, 0, P.PHASE_STORE, i + 1, arenas[j].index, 0))
        res = P._play(ad, [prow], T_TRIAL, P.STORE, batch=False)[0]
        assert res.steps + int(res.reached) == n, i
    named = dict(ad.policy.named_parameters())
    return {nm: named[nm].detach().clone() for nm in M.ADAPTED}


@pytest.mark.parametrize("arm", ["noxi", "xi"])
def test_g1_through_b11s_adapter_a_lifetime_ends_at_the_adapters_weights(arm, monkeypatch):
    """The whole of B11's path: the adapter, driven through the protocol
    driver along each row's new-arena trials, builds its own batches from
    its own inputs and labels and takes R_none's steps. Its weights at the
    end equal the row's adapted weights to float32 tolerance (1% of a step;
    the inputs agree to rounding, test_b11's collector test)."""
    cfg, agent, t = lifetime_trainer(arm, rows=3)
    starts = []
    real = t.run_lifetime

    def keep(*a, **kw):
        rs, order = real(*a, **kw)
        t._rollouts = rs
        return rs, order

    t.run_lifetime = keep
    arenas, _, order = run_lifetime(t, cfg, n=2, k=3, starts=starts)
    assert len(starts) == len(order) == 7
    rec = t.records[0]
    for row in range(3):
        got = _replay_through_the_adapter(monkeypatch, arm, cfg, agent, t, arenas, order,
                                          starts, row)
        live = {n: v[row] for n, v in rec["theta"].items()}
        cmp = M.compare_weights(got, live, LR)
        moved = M.compare_weights(live, {n: v[row] for n, v in rec["theta0"].items()}, LR)
        assert cmp["max_over_lr"] < 1e-2, (row, cmp)
        assert moved["max_over_lr"] > 1.0, (row, moved)


# ---------------------------------------------------------------------------
# The outer loss and its first-order gradient
# ---------------------------------------------------------------------------

def test_arena_weights_weigh_each_arena_equally_and_drop_an_unlabelled_one():
    order = [0, 0, 1, 1, 0]
    msum = [[2, 3, 4, 0, 5], [0, 0, 3, 1, 0]]
    trials = [(None, None, torch.tensor([[1.0] * msum[0][i] + [0.0] * (6 - msum[0][i]),
                                         [1.0] * msum[1][i] + [0.0] * (6 - msum[1][i])]))
              for i in range(5)]
    w = M.MetaTrainer.arena_weights(trials, order)
    a0, a1 = 1 / (10 * 2), 1 / (4 * 2)
    assert torch.allclose(w[0], torch.tensor([a0, a0, a1, a1, a0], dtype=torch.float64))
    assert torch.allclose(w[1], torch.tensor([0, 0, 0.25, 0.25, 0], dtype=torch.float64))


def _outer_loss_by_hand(agent, theta, trials, order, r, speed_weight=0.2):
    """Row r's outer loss at ``theta`` through a float64 NavAgent copy: per
    arena the masked mean NLL over its trials' labelled steps, then the mean
    over arenas. Returns (loss, grads)."""
    from hopfield_nav.continual.policy_io import step_logp

    a = with_row(agent, theta, r, dtype=torch.float64)
    params = [dict(a.named_parameters())[n] for n in M.ADAPTED]
    per = {}
    for (obs, lab, mask, _), j in zip(trials, order):
        md, _, _, _ = a(obs[r:r + 1].double())
        nll = -(step_logp(md, lab[r:r + 1].double(), speed_weight) * mask[r:r + 1].double())
        s, c = per.get(int(j), (0.0, 0.0))
        per[int(j)] = (s + nll.sum(), c + float(mask[r].sum()))
    terms = [s / c for s, c in per.values() if c > 0]
    loss = sum(terms) / len(terms)
    return loss, torch.autograd.grad(loss, params)


@pytest.mark.parametrize("chunk", [M.OUTER_CHUNK, 2])
def test_the_outer_gradient_is_the_mean_arena_loss_gradient_at_the_adapted_weights(chunk):
    """The update's gradient is the sum over rows of each row's outer loss
    gradient at its adapted weights (first order), whatever the chunking;
    outer_step takes the mean over rows, steps only the adapted weights and
    resets for the next update."""
    cfg, agent, t = lifetime_trainer()
    run_lifetime(t, cfg, n=2, k=2)
    rec = t.records[0]
    t._reset()
    theta = {n: v.double() for n, v in rec["theta"].items()}
    agent64 = copy.deepcopy(agent).double()
    t64 = M.MetaTrainer(cfg, agent64)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(M, "OUTER_CHUNK", chunk)
        out = t64.outer_gradient(theta, rec["trials"], rec["order"],
                                 t64.new_optimizer(theta))
    want = {n: torch.zeros_like(theta[n][0]) for n in M.ADAPTED}
    for r in range(4):
        loss, grads = _outer_loss_by_hand(agent, theta, rec["trials"], rec["order"], r)
        assert float(out["loss"][r]) == pytest.approx(float(loss), rel=1e-10)
        for n, g in zip(M.ADAPTED, grads):
            want[n] += g
    for n in M.ADAPTED:
        assert torch.allclose(t64.acc[n], want[n], rtol=1e-9, atol=1e-12), n
    assert t64.rows == 4
    t64.max_grad_norm = 1e12
    named = dict(agent64.named_parameters())
    before = {n: p.detach().clone() for n, p in named.items()}
    opt = torch.optim.SGD([p for p in agent64.parameters() if p.requires_grad], lr=1.0)
    stats = t64.outer_step(opt)
    for n, p in named.items():
        if n in M.ADAPTED:
            assert torch.allclose(before[n] - p.detach(), want[n] / 4, rtol=1e-9,
                                  atol=1e-12), n
        else:
            assert torch.equal(before[n], p.detach()), n
    assert stats["rows_kept"] == stats["rows_total"] == 4.0
    assert stats["rows_diverged"] == stats["outer_skipped"] == stats["dead_updates"] == 0.0
    assert t64.rows == 0 and t64.acc is None
    with pytest.raises(RuntimeError, match="before any lifetime"):
        t64.outer_step(opt)


def test_outer_step_clips_at_the_trainers_max_grad_norm_and_reports_the_losses():
    """The lifetime's outer gradient is taken at its adapted weights (not
    its starting ones); outer_step clips the mean at max_grad_norm and
    reports the update's losses."""
    cfg, agent, t = lifetime_trainer()
    run_lifetime(t, cfg)
    rec = t.records[0]
    at = M.MetaTrainer(cfg, agent)
    at.outer_gradient(rec["theta"], rec["trials"], rec["order"], at.new_optimizer(rec["theta"]))
    for n in M.ADAPTED:
        assert torch.equal(t.acc[n], at.acc[n]), n
    loss = list(t.stats["outer"])
    t.max_grad_norm = 1e-3
    named = dict(agent.named_parameters())
    before = {n: named[n].detach().clone() for n in M.ADAPTED}
    stats = t.outer_step(torch.optim.SGD([named[n] for n in M.ADAPTED], lr=1.0))
    step = math.sqrt(sum(float(((before[n] - named[n].detach()) ** 2).sum())
                         for n in M.ADAPTED))
    assert stats["grad_norm"] > 1e-3 and step == pytest.approx(1e-3, rel=1e-3)
    # 4 rows, 4 inner steps each (block order [0, 0, 1, 1, 0])
    assert stats["outer_loss_surv"] == pytest.approx(float(np.mean(loss)), rel=1e-12)
    assert stats["inner_steps_surv"] + stats["inner_skipped_surv"] / 4 == 4.0
    for k in M.SURVIVOR_MEANS:
        assert math.isfinite(stats[k]) and stats[k] > 0, k
    # the mean arena loss is the mean of the last arena's and the earlier one's
    assert stats["outer_loss_surv"] == pytest.approx(
        (stats["outer_last_arena_surv"] + stats["outer_earlier_arenas_surv"]) / 2, rel=1e-6)


# ---------------------------------------------------------------------------
# A row that diverges
# ---------------------------------------------------------------------------

def _exploding_row(monkeypatch, trainer, r: int = 0, gain: float = 1e8):
    """Row ``r`` of every stacked start gets ``gain`` times the identity as
    its recurrent weights, so its ReLU state overflows within a trial."""
    stack = trainer.policy.stack

    def exploding(rows, dtype=None):
        theta = stack(rows, dtype)
        w = theta["rnn.weight_hh_l0"]
        w[r] = gain * torch.eye(w.shape[-1], dtype=w.dtype)
        return theta
    monkeypatch.setattr(trainer.policy, "stack", exploding)


def _nan_at_step(monkeypatch, at: int, rows):
    """RowAdam's step number ``at`` (from 0) returns NaN weights for ``rows``."""
    orig = M.RowAdam.step
    calls = []

    def step(self, theta, grads, active):
        new, norms = orig(self, theta, grads, active)
        if len(calls) == at:
            new = dict(new)
            new["movement_mean.bias"] = new["movement_mean.bias"].clone()
            new["movement_mean.bias"][list(rows)] = float("nan")
        calls.append(1)
        return new, norms
    monkeypatch.setattr(M.RowAdam, "step", step)


def _named_sgd(agent):
    named = dict(agent.named_parameters())
    return named, torch.optim.SGD([named[n] for n in M.ADAPTED], lr=1.0)


def test_a_row_whose_state_overflows_is_set_aside_and_the_others_are_b11s(monkeypatch):
    """A row whose ReLU state overflows during a trial is set aside: every
    action stays finite, the row holds its starting weights, takes no step
    and is left out of the outer gradient and the update's mean. The other
    rows end where B11's learner does on their own batches."""
    cfg, agent, t = lifetime_trainer()
    _exploding_row(monkeypatch, t, r=0)
    _, rollouts, _ = run_lifetime(t, cfg)
    rec = t.records[0]
    assert rec["diverged"].tolist() == [True, False, False, False]
    for r in rollouts:
        assert torch.isfinite(r.move_actions).all() and torch.isfinite(r.obs).all()
    assert not any(bool(st["active"][0]) for st in rec["steps"])
    for n in M.ADAPTED:
        assert torch.equal(rec["theta"][n][0], rec["theta0"][n][0]), n
        assert torch.isfinite(t.acc[n]).all(), n
    assert t.rows == 3
    for r in (1, 2, 3):
        t0r = {n: v[r] for n, v in rec["theta0"].items()}
        ref = M.b11_adapted(agent, t.inner, M.row_batches(rec, r), theta0_row=t0r,
                            dtype=torch.float32)
        live = {n: v[r] for n, v in rec["theta"].items()}
        assert M.compare_weights(live, ref, LR)["max_over_lr"] < 5e-2, r
        assert M.compare_weights(live, t0r, LR)["max_over_lr"] > 1.0, r
    named, opt = _named_sgd(agent)
    stats = t.outer_step(opt)
    assert (stats["rows_total"], stats["rows_kept"], stats["rows_diverged"]) == (4.0, 3.0, 1.0)
    assert stats["outer_skipped"] == 0.0
    for k in (*M.SURVIVOR_MEANS, "grad_norm"):
        assert math.isfinite(stats[k]), k
    assert all(torch.isfinite(named[n]).all() for n in M.ADAPTED)


def test_a_row_whose_step_gives_weights_that_are_not_finite_is_set_aside(monkeypatch):
    """One arena (k = 3, no pass): row 1's last inner step gives NaN weights,
    and no trial follows to show it. The step's check sets the row aside, so
    the outer gradient and the update's mean leave it out."""
    cfg, agent, t = lifetime_trainer()
    _nan_at_step(monkeypatch, at=2, rows=[1])
    run_lifetime(t, cfg, n=1, k=3)
    rec = t.records[0]
    assert rec["diverged"].tolist() == [False, True, False, False]
    assert bool(rec["steps"][-1]["diverged"][1])
    for n in M.ADAPTED:
        assert torch.equal(rec["theta"][n][1], rec["theta0"][n][1]), n
        assert torch.isfinite(t.acc[n]).all(), n
    assert t.rows == 3


def test_a_row_whose_outer_loss_is_not_finite_is_left_out_of_the_update(monkeypatch):
    """A row that ran its lifetime but whose outer loss is not finite (its
    adapted weights blow up on an earlier trial's replay; here row 2's
    outer sums are made NaN) is dropped from the update and counted; the
    other rows' gradients are the same as without it."""
    cfg, agent, t = lifetime_trainer()
    run_lifetime(t, cfg)
    rec = t.records[0]
    ref = M.MetaTrainer(cfg, agent)
    ref.outer_gradient(rec["theta"], rec["trials"], rec["order"],
                       ref.new_optimizer(rec["theta"]),
                       keep=torch.tensor([True, True, False, True]))
    orig = M.StackedPolicy.nll_sums

    def nan_row_2(self, params, obs, *a, **kw):
        sums = orig(self, params, obs, *a, **kw)
        if obs.shape[1] > 1:                       # the outer loss's call
            sums = sums * torch.tensor([1.0, 1.0, float("nan"), 1.0]).view(-1, 1)
        return sums
    monkeypatch.setattr(M.StackedPolicy, "nll_sums", nan_row_2)
    at = M.MetaTrainer(cfg, agent)
    out = at.outer_gradient(rec["theta"], rec["trials"], rec["order"],
                            at.new_optimizer(rec["theta"]))
    assert out["dropped"] == 1 and at.rows == 3 and len(out["loss"]) == 3
    for n in M.ADAPTED:
        assert torch.allclose(at.acc[n], ref.acc[n], rtol=1e-6, atol=1e-12), n
    at._note(rec["steps"], out)
    stats = at.outer_step(_named_sgd(agent)[1])
    assert stats["rows_diverged"] == 1.0 and math.isfinite(stats["outer_loss_surv"])
    assert stats["rows_kept"] == 3.0 and stats["rows_total"] == 4.0


def test_an_update_whose_rows_were_all_set_aside_takes_no_step(monkeypatch):
    cfg, agent, t = lifetime_trainer()
    _nan_at_step(monkeypatch, at=2, rows=[0, 1, 2, 3])
    run_lifetime(t, cfg, n=1, k=3)
    assert t.rows == 0 and t.records[0]["diverged"].all()
    named, opt = _named_sgd(agent)
    before = {n: named[n].detach().clone() for n in M.ADAPTED}
    stats = t.outer_step(opt)
    assert stats["outer_skipped"] == 1.0 and stats["rows_diverged"] == 4.0
    assert stats["rows_kept"] == 0.0 and stats["dead_updates"] == 1.0
    assert stats["grad_norm"] == 0.0
    assert all(math.isnan(stats[k]) for k in M.SURVIVOR_MEANS)
    assert all(torch.equal(before[n], named[n]) for n in M.ADAPTED)
    with pytest.raises(RuntimeError, match="before any lifetime"):
        t.outer_step(opt)


def _nan_steps_while(monkeypatch, on: dict):
    """While ``on["nan"]``, every RowAdam step gives every row NaN weights."""
    orig = M.RowAdam.step

    def step(self, theta, grads, active):
        new, norms = orig(self, theta, grads, active)
        if on["nan"]:
            new = dict(new)
            new["movement_mean.bias"] = torch.full_like(new["movement_mean.bias"],
                                                        float("nan"))
        return new, norms
    monkeypatch.setattr(M.RowAdam, "step", step)


def test_updates_in_a_row_without_a_step_fail_the_run_and_a_step_resets_the_count(
        monkeypatch):
    """An update with every row set aside takes no step and leaves the start
    as it was. DEAD_UPDATES such updates in a row fail the run with a
    FloatingPointError; an update with a step in between starts the count
    again, and a continuation carries the count."""
    assert M.DEAD_UPDATES == 3
    on = {"nan": True}
    _nan_steps_while(monkeypatch, on)
    cfg, agent, t = lifetime_trainer()
    named, opt = _named_sgd(agent)

    def update():
        run_lifetime(t, cfg, n=1, k=2)
        stats = t.outer_step(opt)
        t.raise_if_dead()
        return stats

    assert update()["dead_updates"] == 1.0
    assert update()["dead_updates"] == 2.0
    on["nan"] = False
    stats = update()
    assert stats["outer_skipped"] == 0.0 and stats["dead_updates"] == 0.0
    on["nan"] = True
    assert update()["dead_updates"] == 1.0
    assert update()["dead_updates"] == 2.0
    saved = t.state_dict()
    assert saved["dead_updates"] == 2
    t2 = M.MetaTrainer(cfg, agent)
    t2.records = []
    t2.load_state_dict(saved)
    assert t2.dead_updates == 2
    run_lifetime(t2, cfg, n=1, k=2)
    assert t2.outer_step(opt)["dead_updates"] == 3.0
    with pytest.raises(FloatingPointError, match="last 3 updates was set aside"):
        t2.raise_if_dead()
    with pytest.raises(FloatingPointError, match="no outer step was taken"):
        update()
    # a resume point from before this round has no count: it starts at 0
    t3 = M.MetaTrainer(cfg, agent)
    t3.load_state_dict({k: v for k, v in saved.items() if k != "dead_updates"})
    assert t3.dead_updates == 0


def test_each_update_is_recorded_with_its_surviving_rows(monkeypatch, tmp_path, capsys):
    """end_update prints the update's line, appends its record to
    <save_dir>/meta.jsonl and returns what the heartbeat carries: the
    surviving rows beside the means over them, and the dead count."""
    cfg, agent, t = lifetime_trainer()
    _exploding_row(monkeypatch, t, r=0)
    run_lifetime(t, cfg)
    named, opt = _named_sgd(agent)
    losses = {**t.outer_step(opt), "lr": 3e-4}
    beat = t.end_update(str(tmp_path / "ckpts"), update=7, cum_env_steps=900, env_steps=120,
                        arenas=2, losses=losses)
    assert beat == {"meta_rows_kept": 3, "meta_rows_total": 4, "meta_rows_diverged": 1,
                    "meta_outer_skipped": 0, "meta_dead_updates": 0}
    line = capsys.readouterr().out
    assert "u7 meta: arenas=2 rows kept 3 of 4 (set aside 1)" in line
    assert "means over the 3 surviving rows: outer_loss=" in line
    # Round 4 (the round 3 review's N6): the file is meta.jsonl, beside and
    # never in place of B16's lifetime_ppo.jsonl.
    assert M.RECORD_NAME == "meta.jsonl"
    assert [f.name for f in (tmp_path / "ckpts").iterdir()] == ["meta.jsonl"]
    recs = M.read(tmp_path / "ckpts" / "meta.jsonl")
    assert len(recs) == 1
    rec = recs[0]
    assert (rec["update"], rec["cum_env_steps"], rec["env_steps"], rec["n_arenas"]) == (
        7, 900, 120, 2)
    assert rec["rows_kept"] == 3.0 and rec["rows_total"] == 4.0 and rec["lr"] == 3e-4
    for k in M.SURVIVOR_MEANS:
        assert rec[k] == pytest.approx(losses[k]), k
    # a skipped update says so on its line and in the heartbeat
    skipped = dict(rec, rows_kept=0.0, rows_diverged=4.0, outer_skipped=1.0, dead_updates=2.0)
    assert "outer step: SKIPPED, no row left (2 updates in a row)" in M.format_line(skipped)
    assert M.heartbeat(skipped) == {"meta_rows_kept": 0, "meta_rows_total": 4,
                                    "meta_rows_diverged": 4, "meta_outer_skipped": 1,
                                    "meta_dead_updates": 2}


def test_a_resumed_links_rerun_updates_are_read_once_with_the_last_record(tmp_path):
    """Round 4 (the review's nit 6): a link that starts from a resume point
    runs the updates after it again and appends their records again, so
    meta.jsonl holds those updates twice. ``M.read`` returns each update
    once, in update order, with the record written last, as B16's
    ``lifetime_ppo.read`` does."""
    save = str(tmp_path / "ckpts")
    cfg, agent, t = lifetime_trainer()
    _named, opt = _named_sgd(agent)

    def update(trainer, u, cum):
        run_lifetime(trainer, cfg)
        losses = {**trainer.outer_step(opt), "lr": 3e-4}
        trainer.end_update(save, update=u, cum_env_steps=cum, env_steps=100, arenas=2,
                           losses=losses)

    resume = None
    for u in (1, 2, 3, 4):              # link 1: a resume point after u2, gone after u4
        update(t, u, 100 * u)
        if u == 2:
            resume = copy.deepcopy(t.state_dict())
    t2 = M.MetaTrainer(cfg, agent)
    t2.load_state_dict(resume)
    for u in (3, 4, 5):                 # link 2, from the resume point
        update(t2, u, 100 * u + 7)
    path = tmp_path / "ckpts" / "meta.jsonl"
    raw = [json.loads(x) for x in path.read_text().splitlines()]
    assert [r["update"] for r in raw] == [1, 2, 3, 4, 3, 4, 5]
    recs = M.read(path)
    assert [r["update"] for r in recs] == [1, 2, 3, 4, 5]
    assert [r["cum_env_steps"] for r in recs] == [100, 200, 307, 407, 507]
    assert recs == raw[:2] + raw[4:]


def test_a_row_set_aside_after_its_steps_ends_at_the_starting_weights(monkeypatch):
    """Row 1 takes its steps in arena 0, then its state stops being finite
    during arena 1's first trial: it ends the lifetime at the lifetime's
    starting weights, not at the weights it had stepped to, and takes no
    later step."""
    cfg, agent, t = lifetime_trainer()
    orig_trunk = M.StackedPolicy.trunk
    orig_step = M.MetaTrainer.inner_step
    armed = {"on": False, "steps": 0}

    def trunk(self, params, x, h0=None, alive=None):
        feats, h = orig_trunk(self, params, x, h0, alive)
        if armed["on"] and alive is None:              # the collector's forward
            feats = feats.clone()
            feats[1] = float("nan")
        return feats, h

    def inner_step(self, theta, opt, trial, skip=None):
        out = orig_step(self, theta, opt, trial, skip=skip)
        armed["steps"] += 1
        armed["on"] = armed["steps"] >= 2               # after arena 0's two steps
        return out
    monkeypatch.setattr(M.StackedPolicy, "trunk", trunk)
    monkeypatch.setattr(M.MetaTrainer, "inner_step", inner_step)
    run_lifetime(t, cfg, n=2, k=2)
    rec = t.records[0]
    assert rec["diverged"].tolist() == [False, True, False, False]
    assert [bool(st["active"][1]) for st in rec["steps"]] == [True, True, False, False]
    for n in M.ADAPTED:
        assert torch.equal(rec["theta"][n][1], rec["theta0"][n][1]), n
    assert t.rows == 3

# ---------------------------------------------------------------------------
# The penalty on recurrent weight growth (round 5)
# ---------------------------------------------------------------------------

def penalty_trainer(end=0.0, start=0.0, sigma_max=0.0, rows=4, seed=0):
    cfg = small_cfg("noxi", rows)
    cfg.meta_whh_end_coef = end
    cfg.meta_whh_start_coef = start
    cfg.meta_whh_sigma_max = sigma_max
    agent = small_agent(cfg, seed)
    t = M.MetaTrainer(cfg, agent)
    t.records = []
    return cfg, agent, t


def _hinge_grads(w, coef, sigma_max):
    """coef * relu(sigma - sigma_max)^2 per matrix of ``w`` and its gradient,
    by autograd through torch's spectral norm in float64."""
    leaf = w.detach().double().clone().requires_grad_(True)
    pen = coef * torch.relu(torch.linalg.matrix_norm(leaf, ord=2) - sigma_max) ** 2
    (g,) = torch.autograd.grad(pen.sum(), leaf)
    return pen.detach(), g


def test_the_penalty_is_the_squared_hinge_on_the_largest_singular_value():
    g = torch.Generator().manual_seed(0)
    w = torch.randn(4, 6, 6, generator=g, dtype=torch.float64)
    sig = torch.linalg.matrix_norm(w, ord=2)
    tau = float(sig.sort().values[1:3].mean())          # two matrices below, two above
    ref, gref = _hinge_grads(w, 3.0, tau)
    pen, grad, sigma = M.whh_penalty(w, 3.0, tau)
    assert torch.allclose(sigma, sig, rtol=1e-12)
    assert torch.allclose(pen, ref, rtol=1e-10, atol=0)
    assert torch.allclose(grad, gref, rtol=1e-8, atol=1e-12)
    below = sig <= tau
    assert int(below.sum()) == 2
    assert (pen[below] == 0).all() and (grad[below] == 0).all()
    assert (grad[~below].abs().sum((1, 2)) > 0).all()
    # off: sigma only
    pen0, grad0, sigma0 = M.whh_penalty(w, 0.0, tau)
    assert (pen0 == 0).all() and (grad0 == 0).all()
    assert torch.allclose(sigma0, sig, rtol=1e-12)
    # one matrix, as the start's
    p1, g1, s1 = M.whh_penalty(w[3], 3.0, tau)
    assert torch.allclose(p1, pen[3]) and torch.allclose(g1, grad[3]) and s1.dim() == 0
    # a matrix that is not finite carries no direction
    w[0, 1, 2] = float("inf")
    for coef in (3.0, 0.0):
        pen, grad, sigma = M.whh_penalty(w, coef, 0.0)
        assert math.isnan(float(sigma[0])) and float(pen[0]) == 0.0
        assert torch.isfinite(grad).all() and (grad[0] == 0).all()
        assert torch.allclose(sigma[1:], sig[1:], rtol=1e-12)


def test_off_by_default_the_update_is_unchanged_and_sigma_is_logged(tmp_path, capsys):
    """Without the penalty the outer step is the cloning gradient's mean over
    the surviving rows, as before round 5, and the update still logs the
    start's sigma and every row's sigma at the lifetime's end."""
    cfg, agent, t = lifetime_trainer()
    assert (t.whh_end_coef, t.whh_start_coef, t.whh_sigma_max) == (0.0, 0.0, 0.0)
    assert "recurrent-weight penalty off" in t.describe()
    run_lifetime(t, cfg)
    rec = t.records[0]
    assert t.pen_acc is None and t.pen_rows == 4
    assert torch.equal(rec["whh_end"], rec["theta"][M.WHH])
    sig_end = torch.linalg.matrix_norm(rec["theta"][M.WHH], ord=2)
    assert torch.allclose(rec["whh_sigma_end"], sig_end, rtol=1e-6)
    want = {n: (t.acc[n] / t.rows) for n in M.ADAPTED}
    t.max_grad_norm = 1e12
    named, opt = _named_sgd(agent)
    before = {n: named[n].detach().clone() for n in M.ADAPTED}
    stats = t.outer_step(opt)
    for n in M.ADAPTED:
        assert torch.equal(named[n].detach(), before[n] - want[n].to(before[n].dtype)), n
    assert stats["whh_penalty"] == 0.0
    assert stats["whh_sigma_start"] == pytest.approx(
        float(torch.linalg.matrix_norm(before[M.WHH], ord=2)), rel=1e-6)
    assert stats["whh_sigma_end_mean"] == pytest.approx(float(sig_end.mean()), rel=1e-6)
    assert stats["whh_sigma_end_max"] == pytest.approx(float(sig_end.max()), rel=1e-6)
    losses = {**stats, "lr": 3e-4}
    t.end_update(str(tmp_path), update=3, cum_env_steps=10, env_steps=10, arenas=2,
                 losses=losses)
    line = capsys.readouterr().out
    assert "| W_hh sigma: start=" in line and "end over all 4 rows mean=" in line
    rec = M.read(tmp_path / "meta.jsonl")[0]
    for k in M.WHH_STATS:
        assert rec[k] == pytest.approx(stats[k]), k


def test_the_end_penalty_steps_the_start_by_its_gradient_at_each_rows_end_weights():
    """The end penalty is taken at each row's adapted recurrent matrix, its
    gradient is averaged over every row of the update and added to the
    cloning gradient's mean on the recurrent matrix only (first order)."""
    cfg, agent, t = penalty_trainer(end=2.0, sigma_max=0.5)
    assert "penalty 2 at the lifetime's end and 0 at the start" in t.describe()
    run_lifetime(t, cfg)
    rec = t.records[0]
    assert not rec["diverged"].any()
    ref, g = _hinge_grads(rec["theta"][M.WHH], 2.0, 0.5)
    assert (ref > 0).all()
    assert torch.allclose(t.pen_acc, g.sum(0), rtol=1e-4, atol=1e-7)
    assert t.pen_rows == 4
    clone = {n: t.acc[n] / t.rows for n in M.ADAPTED}
    t.max_grad_norm = 1e12
    named, opt = _named_sgd(agent)
    before = {n: named[n].detach().clone() for n in M.ADAPTED}
    stats = t.outer_step(opt)
    for n in M.ADAPTED:
        step = (before[n] - named[n].detach()).double()
        want = clone[n] + (g.sum(0) / 4 if n == M.WHH else 0.0)
        assert torch.allclose(step, want, rtol=1e-4, atol=1e-6), n
    assert stats["whh_penalty"] == pytest.approx(float(ref.mean()), rel=1e-4)
    assert stats["outer_skipped"] == 0.0 and stats["rows_kept"] == 4.0


def test_the_start_penalty_steps_the_start_on_its_own_top_singular_direction():
    cfg, agent, t = penalty_trainer(start=0.5, sigma_max=0.1)
    run_lifetime(t, cfg)
    assert t.pen_acc is None
    clone = {n: t.acc[n] / t.rows for n in M.ADAPTED}
    t.max_grad_norm = 1e12
    named, opt = _named_sgd(agent)
    before = {n: named[n].detach().clone() for n in M.ADAPTED}
    ref, g0 = _hinge_grads(before[M.WHH], 0.5, 0.1)
    stats = t.outer_step(opt)
    for n in M.ADAPTED:
        step = (before[n] - named[n].detach()).double()
        want = clone[n] + (g0 if n == M.WHH else 0.0)
        assert torch.allclose(step, want, rtol=1e-4, atol=1e-6), n
    assert stats["whh_penalty"] == pytest.approx(float(ref), rel=1e-4)
    assert stats["whh_sigma_start"] == pytest.approx(
        float(torch.linalg.matrix_norm(before[M.WHH], ord=2)), rel=1e-6)


def test_the_penalty_enters_the_outer_gradient_before_the_clip():
    """The clip bounds the sum of the cloning gradient and both penalties'
    gradients: with a clip that binds, every weight steps by that sum scaled
    to the clip's norm, and the norm returned is the sum's. Adding the
    penalty after the clip (the round 5 review's surviving mutant P10)
    would scale the cloning gradient by its own norm instead."""
    cfg, agent, t = penalty_trainer(end=10.0, start=10.0, sigma_max=0.0)
    run_lifetime(t, cfg)
    rec = t.records[0]
    assert not rec["diverged"].any()
    named, opt = _named_sgd(agent)
    before = {n: named[n].detach().clone() for n in M.ADAPTED}
    _, g_end = _hinge_grads(rec["theta"][M.WHH], 10.0, 0.0)
    _, g0 = _hinge_grads(before[M.WHH], 10.0, 0.0)
    clone = {n: (t.acc[n] / t.rows).double() for n in M.ADAPTED}
    want = dict(clone)
    want[M.WHH] = clone[M.WHH] + g_end.sum(0) / 4 + g0
    total = float(torch.sqrt(sum((v ** 2).sum() for v in want.values())))
    clone_norm = float(torch.sqrt(sum((v ** 2).sum() for v in clone.values())))
    assert total > 1.5 * clone_norm          # the two clips differ by more than 1.5x
    t.max_grad_norm = 0.1 * clone_norm       # binds on either sum
    stats = t.outer_step(opt)
    assert stats["grad_norm"] == pytest.approx(total, rel=1e-4)
    scale = t.max_grad_norm / total
    for n in M.ADAPTED:
        step = (before[n] - named[n].detach()).double()
        ref = want[n] * scale
        # float32 weights: compare each tensor's step by its relative L2 error
        assert float((step - ref).norm()) <= 1e-3 * float(ref.norm()) + 1e-6, n


def test_a_row_set_aside_in_a_trial_counts_in_the_penalty_at_its_last_finite_weights(
        monkeypatch):
    """Row 1 takes its steps in arena 0, then its state stops being finite
    in arena 1's first trial. It still ends at the starting weights and
    leaves the cloning gradient, but the end penalty takes its recurrent
    matrix as it was when it was set aside, not the start's."""
    cfg, agent, t = penalty_trainer(end=1.0, sigma_max=0.0)
    orig_trunk = M.StackedPolicy.trunk
    orig_step = M.MetaTrainer.inner_step
    orig_aside = M.RowsAgent.set_aside
    armed = {"on": False, "steps": 0}
    seen = {}

    def trunk(self, params, x, h0=None, alive=None):
        feats, h = orig_trunk(self, params, x, h0, alive)
        if armed["on"] and alive is None:
            feats = feats.clone()
            feats[1] = float("nan")
        return feats, h

    def inner_step(self, theta, opt, trial, skip=None):
        out = orig_step(self, theta, opt, trial, skip=skip)
        armed["steps"] += 1
        armed["on"] = armed["steps"] >= 2
        return out

    def set_aside(self, bad):
        seen.setdefault("w", self.params[M.WHH].detach().clone())
        return orig_aside(self, bad)
    monkeypatch.setattr(M.StackedPolicy, "trunk", trunk)
    monkeypatch.setattr(M.MetaTrainer, "inner_step", inner_step)
    monkeypatch.setattr(M.RowsAgent, "set_aside", set_aside)
    run_lifetime(t, cfg, n=2, k=2)
    rec = t.records[0]
    assert rec["diverged"].tolist() == [False, True, False, False]
    assert torch.equal(rec["theta"][M.WHH][1], rec["theta0"][M.WHH][1])
    assert torch.equal(rec["whh_end"][1], seen["w"][1])
    assert not torch.equal(seen["w"][1], rec["theta0"][M.WHH][1])
    for r in (0, 2, 3):
        assert torch.equal(rec["whh_end"][r], rec["theta"][M.WHH][r]), r
    _, g = _hinge_grads(rec["whh_end"], 1.0, 0.0)
    assert torch.allclose(t.pen_acc, g.sum(0), rtol=1e-4, atol=1e-7)
    assert t.rows == 3 and t.pen_rows == 4


def test_a_row_whose_step_is_not_finite_counts_in_the_penalty_at_its_weights_before_it(
        monkeypatch):
    cfg, agent, t = penalty_trainer(end=1.0, sigma_max=0.0)
    orig = M.RowAdam.step
    before_step = []

    def step(self, theta, grads, active):
        new, norms = orig(self, theta, grads, active)
        before_step.append(theta[M.WHH].clone())
        if len(before_step) == 3:
            new = dict(new)
            new["movement_mean.bias"] = new["movement_mean.bias"].clone()
            new["movement_mean.bias"][1] = float("nan")
        return new, norms
    monkeypatch.setattr(M.RowAdam, "step", step)
    run_lifetime(t, cfg, n=1, k=3)
    rec = t.records[0]
    assert rec["diverged"].tolist() == [False, True, False, False]
    for n in M.ADAPTED:
        assert torch.equal(rec["theta"][n][1], rec["theta0"][n][1]), n
    assert torch.equal(rec["whh_end"][1], before_step[2][1])
    assert not torch.equal(before_step[2][1], rec["theta0"][M.WHH][1])
    assert torch.equal(rec["whh_end"][0], rec["theta"][M.WHH][0])


def _adam(agent):
    named = dict(agent.named_parameters())
    return named, torch.optim.Adam([named[n] for n in M.ADAPTED], lr=1e-3)


def test_an_update_with_every_row_set_aside_steps_on_the_penalty_alone(monkeypatch):
    """With the penalty on, an update whose rows were all set aside steps only
    the start's recurrent matrix, on the penalty's gradient at the rows' last
    finite weights. The other weights get no gradient, so the outer Adam,
    which would still move a weight with a zero gradient on its stored
    momentum, leaves them and their moments as they were (the reviewer's
    S1, round 6). It still counts as a dead update. Above every sigma the
    penalty has no gradient and nothing steps, as without it."""
    on = {"nan": False}
    _nan_steps_while(monkeypatch, on)
    cfg, agent, t = penalty_trainer(end=1.0, sigma_max=0.0)
    t.max_grad_norm = 1e12
    named, opt = _adam(agent)
    # one normal update first, so every adapted weight has Adam moments
    run_lifetime(t, cfg, n=1, k=3)
    assert t.rows == 4
    t.outer_step(opt)
    for n in M.ADAPTED:
        assert float(opt.state[named[n]]["exp_avg"].abs().sum()) > 0, n
    on["nan"] = True
    run_lifetime(t, cfg, n=1, k=3)
    rec = t.records[-1]
    assert t.rows == 0 and rec["diverged"].all()
    # set aside at their first step, so at the start's recurrent matrix
    assert torch.equal(rec["whh_end"], rec["theta0"][M.WHH])
    _, g = _hinge_grads(rec["whh_end"], 1.0, 0.0)
    before = {n: named[n].detach().clone() for n in M.ADAPTED}
    moments = {n: {k: v.clone() for k, v in opt.state[named[n]].items()}
               for n in M.ADAPTED}
    seen = {}
    orig_step = opt.step

    def step(*a, **kw):
        for n in M.ADAPTED:
            gr = named[n].grad
            seen[n] = None if gr is None else gr.detach().clone()
        return orig_step(*a, **kw)
    opt.step = step
    t.dead_updates = 2
    stats = t.outer_step(opt)
    assert stats["outer_skipped"] == 0.0 and stats["rows_kept"] == 0.0
    assert stats["dead_updates"] == 3.0 and stats["whh_penalty"] > 0
    assert torch.allclose(seen[M.WHH].double(), g.sum(0) / 4, rtol=1e-4, atol=1e-7)
    assert not torch.equal(before[M.WHH], named[M.WHH].detach())
    for n in M.ADAPTED:
        if n != M.WHH:
            assert seen[n] is None, n
            assert torch.equal(before[n], named[n].detach()), n
            for k, v in moments[n].items():
                assert torch.equal(opt.state[named[n]][k], v), (n, k)
    with pytest.raises(FloatingPointError, match="only the recurrent-weight penalty stepped"):
        t.raise_if_dead()
    cfg, agent, t = penalty_trainer(end=1.0, start=1.0, sigma_max=1e6)
    run_lifetime(t, cfg, n=1, k=3)
    named, opt = _adam(agent)
    before = {n: named[n].detach().clone() for n in M.ADAPTED}
    stats = t.outer_step(opt)
    assert stats["outer_skipped"] == 1.0 and stats["whh_penalty"] == 0.0
    assert stats["grad_norm"] == 0.0
    assert all(torch.equal(before[n], named[n].detach()) for n in M.ADAPTED)


def test_train_navigate_maps_the_penalty_flags_and_refuses_them_without_an_inner_learner():
    import hopfield_nav.train_navigate as tn
    from hopfield_nav.config import TrainConfig

    class Refused(Exception):
        pass

    def fail(msg):
        raise Refused(msg)

    assert M.PENALTY_FIELDS == ("meta_whh_end_coef", "meta_whh_start_coef",
                                "meta_whh_sigma_max")
    # a fork that drops the meta-training drops these (round 6, N2)
    assert set(tn.META_ONLY_FIELDS) == {"meta_per_weight_lr", "meta_label_mode",
                                        *M.PENALTY_FIELDS}
    for k in M.PENALTY_FIELDS:
        assert getattr(TrainConfig(), k) == 0.0
        assert store.ADDED_CONFIG_FIELDS[k] == 0.0
        assert tn.CFG_FIELDS[k] == (k,)
        cfg = small_cfg()
        cfg.meta_inner_config = ""
        setattr(cfg, k, 1.0)
        with pytest.raises(Refused, match=f"--{k} needs --meta_inner_config"):
            tn._check_b17(cfg, _stages(), fail)
        cfg.meta_inner_config = "R_none"
        if k == "meta_whh_sigma_max":
            # a threshold with both coefficients 0 does nothing (round 6, N3)
            with pytest.raises(Refused, match="with both penalty coefficients 0"):
                tn._check_b17(cfg, _stages(), fail)
            cfg.meta_whh_end_coef = 1.0
        tn._check_b17(cfg, _stages(), fail)
    args = tn.build_parser().parse_args([])
    assert all(getattr(args, k) is None for k in M.PENALTY_FIELDS)
    args = tn.build_parser().parse_args(["--meta_whh_end_coef", "2", "--meta_whh_start_coef",
                                         "0.5", "--meta_whh_sigma_max", "1.5"])
    assert (args.meta_whh_end_coef, args.meta_whh_start_coef, args.meta_whh_sigma_max) == (
        2.0, 0.5, 1.5)
    # every config planned before round 5 hashes as before; a penalty does not
    base = dataclasses.asdict(TrainConfig())
    old = {k: v for k, v in base.items() if k not in M.PENALTY_FIELDS}
    assert store.config_hash(base) == store.config_hash(old)
    assert store.config_hash({**base, "meta_whh_end_coef": 1.0}) != store.config_hash(old)


# ---------------------------------------------------------------------------
# The after_find labels (round 6)
# ---------------------------------------------------------------------------

def after_find_trainer(rows=4, seed=0):
    cfg = small_cfg("noxi", rows)
    cfg.meta_label_mode = "after_find"
    agent = small_agent(cfg, seed)
    t = M.MetaTrainer(cfg, agent)
    t.records = []
    return cfg, agent, t


def test_reached_is_goal_reached_on_an_alive_step():
    from types import SimpleNamespace
    gr = torch.tensor([[0, 0, 1, 0], [0, 0, 0, 0], [0, 0, 0, 1], [1, 0, 0, 0]],
                      dtype=torch.float32)
    alive = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1], [1, 1, 1, 0], [1, 1, 0, 0]],
                         dtype=torch.bool)
    got = M._reached(SimpleNamespace(goal_reached=gr, alive_mask=alive))
    assert got.tolist() == [True, False, False, True]


def test_oracle_labels_by_default_step_on_every_new_arena_trial():
    cfg, agent, t = lifetime_trainer()
    assert (cfg.meta_label_mode, t.label_mode, t.after_find) == ("oracle", "oracle", False)
    assert "inner labels oracle" in t.describe()
    run_lifetime(t, cfg, n=2, k=2)
    rec = t.records[0]
    assert len(rec["inner_masks"]) == len(rec["trials"])
    for tr, m, it in zip(rec["trials"], rec["inner_masks"], M.inner_trials(rec)):
        assert torch.equal(tr[2], m) and torch.equal(it[2], m)
    stats = t.outer_step(_named_sgd(agent)[1])
    assert "arenas_found_surv" not in stats


def test_after_find_masks_each_rows_inner_steps_until_its_own_first_arrival(monkeypatch):
    """Under --meta_label_mode after_find, a row's new-arena trials in an
    arena step on no label until its own first arrival at that arena's goal
    (B25's after_find_mask, with found kept per arena beside fired): the
    arrival's trial and every later new-arena trial there keep the oracle's
    mask, the others are zeroed and take no step. The pass takes no step and
    is not masked. The outer loss reads the oracle's masks, and gate G1
    replays the masks the inner steps read."""
    from hopfield_nav.rollout.lifetime import RETURN, trial_kinds

    # arrivals in the four new-arena trials (arena 0 twice, then arena 1)
    script = [[True, False, False, False], [False, True, False, False],
              [False, False, False, True], [False, False, False, False]]
    calls = []

    def reached(r):
        calls.append(1)
        return torch.tensor(script[len(calls) - 1])
    monkeypatch.setattr(M, "_reached", reached)
    cfg, agent, t = after_find_trainer()
    assert "inner labels after_find" in t.describe()
    _, rollouts, order = run_lifetime(t, cfg, n=2, k=2)
    rec = t.records[0]
    assert [int(k) == RETURN for k in trial_kinds(order)] == [False] * 4 + [True]
    assert len(calls) == 4
    keep = {0: [True, False, False, False], 1: [True, True, False, False],
            2: [False, False, False, True], 3: [False, False, False, True]}
    for i, r in enumerate(rollouts):
        oracle = M._trial(r)[2].detach().cpu()
        assert torch.equal(rec["trials"][i][2], oracle), i
        want = oracle
        if i in keep:
            want = oracle * torch.tensor(keep[i], dtype=oracle.dtype).unsqueeze(1)
        assert torch.equal(rec["inner_masks"][i], want), i
    assert len(rec["steps"]) == 4
    for i, st in enumerate(rec["steps"]):
        assert st["active"].tolist() == (rec["inner_masks"][i].sum(1) > 0).tolist(), i
    assert any(bool(rec["trials"][i][2][2].sum() > 0) for i in keep)
    # row 2 never arrived: it took no step and ends at the start
    for n in M.ADAPTED:
        assert torch.equal(rec["theta"][n][2], rec["theta0"][n][2]), n
    rows = M.g1_rows(t, rec)
    assert rows[2]["steps"] == 0 and rows[0]["steps"] >= 1 and rows[3]["steps"] >= 1
    for row in rows:
        assert row["replay_vs_b11"]["max_over_lr"] < 1e-6, row
        assert row["live_vs_b11"]["max_over_lr"] < 5e-2, row
    # the first and last inner losses are at each row's first and last
    # active slots, over the rows that stepped (row 2 took none)
    act = torch.stack([st["active"] for st in rec["steps"]], 1)
    loss = torch.stack([st["loss"] for st in rec["steps"]], 1)
    firsts = [float(loss[r, int(torch.nonzero(act[r])[0])]) for r in range(4) if act[r].any()]
    lasts = [float(loss[r, int(torch.nonzero(act[r])[-1])]) for r in range(4) if act[r].any()]
    assert len(firsts) == 3
    stats = t.outer_step(_named_sgd(agent)[1])
    assert stats["inner_loss_first_surv"] == pytest.approx(float(np.mean(firsts)), rel=1e-6)
    assert stats["inner_loss_last_surv"] == pytest.approx(float(np.mean(lasts)), rel=1e-6)
    # arenas found per row: 1 of 2, 1 of 2, 0, 1 of 2
    assert stats["arenas_found_surv"] == pytest.approx(0.375)
    assert stats["rows_kept"] == 4.0


def test_train_navigate_maps_the_label_mode_flag_and_refuses_it_without_an_inner_learner():
    import hopfield_nav.train_navigate as tn
    from hopfield_nav.config import TrainConfig

    class Refused(Exception):
        pass

    def fail(msg):
        raise Refused(msg)

    assert M.LABEL_MODES == ("oracle", "after_find")
    assert TrainConfig().meta_label_mode == "oracle"
    assert store.ADDED_CONFIG_FIELDS["meta_label_mode"] == "oracle"
    assert tn.CFG_FIELDS["meta_label_mode"] == ("meta_label_mode",)
    assert tn.build_parser().parse_args([]).meta_label_mode is None
    args = tn.build_parser().parse_args(["--meta_label_mode", "after_find"])
    assert args.meta_label_mode == "after_find"
    with pytest.raises(SystemExit):
        tn.build_parser().parse_args(["--meta_label_mode", "self_imitation"])
    cfg = small_cfg()
    cfg.meta_inner_config = ""
    cfg.meta_label_mode = "after_find"
    with pytest.raises(Refused, match="--meta_label_mode needs --meta_inner_config"):
        tn._check_b17(cfg, _stages(), fail)
    cfg.meta_inner_config = "R_none"
    tn._check_b17(cfg, _stages(), fail)
    # every config planned before round 6 hashes as before; after_find does not
    base = dataclasses.asdict(TrainConfig())
    old = {k: v for k, v in base.items() if k != "meta_label_mode"}
    assert store.config_hash(base) == store.config_hash(old)
    assert store.config_hash({**base, "meta_label_mode": "after_find"}) != store.config_hash(old)


# ---------------------------------------------------------------------------
# Per-weight inner learning rates
# ---------------------------------------------------------------------------

def test_per_weight_lrs_at_the_inner_lr_take_the_plain_steps():
    cfg, agent, t = lifetime_trainer()
    run_lifetime(t, cfg, n=2, k=2)
    rec = t.records[0]
    from hopfield_nav.rollout.lifetime import trial_kinds
    kinds = trial_kinds(rec["order"])
    theta0 = {n: v.double() for n, v in rec["theta0"].items()}
    agent64 = copy.deepcopy(agent).double()
    cfg_a = copy.deepcopy(cfg)
    cfg_a.meta_per_weight_lr = True
    plain = M.MetaTrainer(cfg, agent64).run_inner(theta0, rec["trials"], kinds)[0]
    ta = M.MetaTrainer(cfg_a, agent64)
    assert float(ta.alpha()[M.ADAPTED[0]].max()) == pytest.approx(LR, rel=1e-12)
    withalpha = ta.run_inner(theta0, rec["trials"], kinds)[0]
    for n in M.ADAPTED:
        assert torch.allclose(plain[n], withalpha[n], rtol=0, atol=1e-12 * LR), n


def test_the_log_alpha_gradient_is_first_order_through_the_summed_directions():
    """With the Adam directions held fixed, the adapted weights are theta0 -
    alpha * (their sum), so d(outer loss)/d(log alpha) is -alpha * g * sum:
    autograd through that expression gives the trainer's gradient. Then
    outer_step moves log alpha, and the trainer's state round-trips."""
    from hopfield_nav.rollout.lifetime import trial_kinds

    cfg, agent, t = lifetime_trainer()
    run_lifetime(t, cfg, n=2, k=2)
    rec = t.records[0]
    kinds = trial_kinds(rec["order"])
    cfg_a = copy.deepcopy(cfg)
    cfg_a.meta_per_weight_lr = True
    agent64 = copy.deepcopy(agent).double()
    ta = M.MetaTrainer(cfg_a, agent64)
    with torch.no_grad():
        for n, la in ta.log_alpha.items():
            la.add_(0.3 * torch.randn(la.shape, generator=torch.Generator().manual_seed(7),
                                      dtype=la.dtype))
    theta0 = {n: v.double() for n, v in rec["theta0"].items()}
    theta_f, _, opt = ta.run_inner(theta0, rec["trials"], kinds)
    la = {n: ta.log_alpha[n].detach().clone().requires_grad_(True) for n in M.ADAPTED}
    th = {n: theta0[n] - la[n].exp() * opt.dir_sum[n] for n in M.ADAPTED}
    for n in M.ADAPTED:
        assert torch.allclose(th[n].detach(), theta_f[n], rtol=0, atol=1e-15), n
    w = M.MetaTrainer.arena_weights(rec["trials"], rec["order"])
    total = 0.0
    for i, (obs, lab, mask, n_alive) in enumerate(rec["trials"]):
        s = ta.policy.nll_sums(th, obs.unsqueeze(1), lab.unsqueeze(1), mask.unsqueeze(1), 0.2,
                               alive=M._alive(n_alive, obs.shape[1]).unsqueeze(1))
        total = total + (s[:, 0] * w[:, i]).sum()
    grads = torch.autograd.grad(total, [la[n] for n in M.ADAPTED])
    ta.outer_gradient(theta_f, rec["trials"], rec["order"], opt)
    for n, g in zip(M.ADAPTED, grads):
        assert torch.allclose(ta.alpha_acc[n].reshape(g.shape), g, rtol=1e-9,
                              atol=1e-14), n
    before = {n: v.detach().clone() for n, v in ta.log_alpha.items()}
    stats = ta.outer_step(torch.optim.Adam(
        [p for p in agent64.parameters() if p.requires_grad], lr=1e-3))
    assert stats["alpha_grad_norm"] > 0 and math.isfinite(stats["log_alpha_mean"])
    assert any(not torch.equal(before[n], ta.log_alpha[n]) for n in M.ADAPTED)
    other = M.MetaTrainer(cfg_a, copy.deepcopy(agent).double())
    other.load_state_dict(ta.state_dict())
    for n in M.ADAPTED:
        assert torch.equal(other.log_alpha[n], ta.log_alpha[n]), n
    assert other.alpha_opt.state_dict()["state"].keys() == ta.alpha_opt.state_dict()["state"].keys()
    with pytest.raises(ValueError, match="per_weight_lr"):
        M.MetaTrainer(cfg, copy.deepcopy(agent)).load_state_dict(ta.state_dict())
    st = ta.state_dict()
    st["inner"] = {**st["inner"], "lr": 1.0}
    with pytest.raises(ValueError, match="inner learner"):
        other.load_state_dict(st)


# ---------------------------------------------------------------------------
# What a meta-training must be
# ---------------------------------------------------------------------------

def _stages(text="lifetime:20000,envs=10,k=10,sup=1,beta=0"):
    from hopfield_nav.training.stages import parse_schedule
    return parse_schedule(text)


def test_the_inner_learner_is_one_plain_cloning_step_of_the_grid():
    inner = M.inner_learner("R_none")
    assert inner["lr"] == LR and inner["max_grad_norm"] == 1.0
    assert inner["speed_weight"] == 0.2 and inner["betas"] == [0.9, 0.999]
    assert inner["eps"] == 1e-8 and inner["grid"]["config_id"] == "R_none"
    # grid v2's naive reference: A_lr1e-3_rst0_ep1 under its v1 name, same lr
    assert M.inner_learner("A_lr1e-3_rst0_ep1")["lr"] == LR
    for bad, match in (("A_lr1e-3_rst1_ep4", "reset_optimizer_each_block"),
                       # R_none but four passes over each trial
                       ("A_lr1e-3_rst0_ep4", r"epochs 4 \(not 1\)"),
                       ("B_er_bufinf_rb4", "method"), ("C_ewc_lam100", "method"),
                       ("no_such_id", "0 configurations")):
        with pytest.raises(ValueError, match=match):
            M.inner_learner(bad)


@pytest.mark.parametrize("change,match", [
    (lambda c: setattr(c, "agent", dataclasses.replace(c.agent, rnn_cell="gru")), "rnn_cell"),
    (lambda c: setattr(c, "agent", dataclasses.replace(c.agent, num_rnn_layers=2)),
     "num_rnn_layers"),
    (lambda c: setattr(c, "agent", dataclasses.replace(c.agent, action_polar=False)),
     "action_polar"),
    (lambda c: setattr(c, "agent", dataclasses.replace(c.agent, memory_backend="hopfield")),
     "memory_backend"),
    (lambda c: setattr(c, "teacher_mode", "search_then_goal"), "teacher_mode"),
    (lambda c: setattr(c, "lifetime_order", "random"), "lifetime_order"),
    (lambda c: setattr(c, "obs_dropout", 0.1), "obs_dropout"),
    (lambda c: setattr(c, "ewc_lambda", 10.0), "ewc_lambda"),
    (lambda c: setattr(c, "prior_kl_coef", 0.1), "prior_kl_coef"),
    (lambda c: setattr(c, "synth_rehearsal_steps", 2), "synth_rehearsal_steps"),
    (lambda c: setattr(c, "hopfield", dataclasses.replace(c.hopfield, place_dropout=0.1)),
     "hopfield.place_dropout"),
    (lambda c: setattr(c, "hopfield", dataclasses.replace(c.hopfield, heading_dropout=0.1)),
     "hopfield.heading_dropout"),
    (lambda c: setattr(c, "sup_epochs", 4), "sup_epochs 4"),
    (lambda c: setattr(c, "sup_value_targets", "ppo"), "sup_value_targets 'ppo'"),
    (lambda c: setattr(c, "sup_accum_chunks", 2), "sup_accum_chunks 2"),
    (lambda c: setattr(c, "meta_inner_config", "C_ewc_lam100"), "method"),
    (lambda c: setattr(c, "meta_inner_config", "A_lr1e-3_rst0_ep4"), "epochs 4"),
    (lambda c: setattr(c, "meta_whh_end_coef", -1.0), "meta_whh_end_coef -1.0"),
    (lambda c: setattr(c, "meta_whh_start_coef", float("inf")), "meta_whh_start_coef inf"),
    (lambda c: setattr(c, "meta_whh_sigma_max", float("nan")), "meta_whh_sigma_max nan"),
    (lambda c: (setattr(c, "meta_per_weight_lr", True), setattr(c, "meta_whh_end_coef", 1.0)),
     "--meta_per_weight_lr with a recurrent-weight penalty"),
    (lambda c: setattr(c, "meta_whh_sigma_max", 1.25),
     "meta_whh_sigma_max 1.25 with both penalty coefficients 0"),
    (lambda c: setattr(c, "meta_label_mode", "self_imitation"),
     "meta_label_mode 'self_imitation'"),
])
def test_a_config_the_inner_loop_cannot_run_is_refused(change, match):
    cfg = small_cfg()
    assert M.problems(cfg, _stages()) == []
    change(cfg)
    bad = M.problems(cfg, _stages())
    assert any(match in b for b in bad), bad


@pytest.mark.parametrize("schedule,match", [
    ("lifetime:5,envs=10,k=10,sup=1,beta=0.5", "beta"),
    ("lifetime:5,envs=10,k=10", "sup=1"),
    ("lifetime:5,envs=10,sup=1,beta=0", "without k"),
    ("lifetime:5,envs=10,k=10,sup=1,beta=0;lifetime:5,envs=10,k=10,sup=1,beta=0", "2 stages"),
])
def test_a_schedule_the_inner_loop_cannot_run_is_refused(schedule, match):
    bad = M.problems(small_cfg(), _stages(schedule))
    assert any(match in b for b in bad), bad


def test_train_navigate_refuses_per_weight_lrs_without_an_inner_learner():
    import hopfield_nav.train_navigate as tn

    class Refused(Exception):
        pass

    def fail(msg):
        raise Refused(msg)

    cfg = small_cfg()
    cfg.meta_inner_config = ""
    tn._check_b17(cfg, _stages(), fail)                 # off: nothing to check
    cfg.meta_per_weight_lr = True
    with pytest.raises(Refused, match="needs --meta_inner_config"):
        tn._check_b17(cfg, _stages(), fail)
    cfg.meta_inner_config = "R_none"
    tn._check_b17(cfg, _stages(), fail)
    # a supervised-update flag given at its default does nothing either
    for k in M.SUPERVISED_FLAGS:
        with pytest.raises(Refused, match=f"--{k} was given"):
            tn._check_b17(cfg, _stages(), fail, typed={k, "lr"})
    tn._check_b17(cfg, _stages(), fail, typed={"lr", "meta_inner_config"})
    # a fork (--load_checkpoint) inherits T2's --sup_value_targets ppo: the
    # default value given resets it, and the inherited value is refused with
    # that hint
    tn._check_b17(cfg, _stages(), fail, typed={"sup_value_targets"}, forking=True)
    cfg.sup_value_targets = "ppo"
    with pytest.raises(Refused, match="a fork inherits it from --load_checkpoint, so pass "
                                      "--sup_value_targets mc"):
        tn._check_b17(cfg, _stages(), fail, forking=True)
    cfg.sup_value_targets = "mc"
    cfg.teacher_mode = "search_then_goal"
    with pytest.raises(Refused, match="cannot be meta-trained"):
        tn._check_b17(cfg, _stages(), fail)
    assert tn.CFG_FIELDS["meta_inner_config"] == ("meta_inner_config",)
    assert tn.CFG_FIELDS["meta_per_weight_lr"] == ("meta_per_weight_lr",)
    args = tn.build_parser().parse_args([])
    assert args.meta_inner_config is None and args.meta_per_weight_lr is None


# ---------------------------------------------------------------------------
# The meta-protocol driver and the launcher
# ---------------------------------------------------------------------------

META = "T3-meta-naive-pre-noxi-s42@final--10x10--p0"
PARENT = "T3-meta-pre-noxi-s42"
CLEAN = {"sha": "0123456789abcdef", "snapshot": "/snapshots/x", "dirty": False}


def meta_parent_config(**over) -> dict:
    cfg = train_config("meta", "noxi")
    cfg.update({"meta_inner_config": "R_none", "meta_per_weight_lr": False, **over})
    return cfg


def _registered_fake_set(n: int = 10):
    from analysis.paper_memory.tests.fixtures_b4b5 import mint_fake_testset
    specs = fake_specs(n)
    body = json.dumps({"stream": 42, "kind": "test", "protocol_seed": 0, "n": n,
                       "arenas": [s.to_json() for s in specs]})
    contract.install()
    mint_fake_testset(42, "test", 0, 30, body=body)
    contract.register_testsets(42)
    return specs


def _args(ckpt, **over):
    return {**dict(pretraining=f"{PARENT}@final", checkpoint=ckpt, stream=42,
                   protocol_seed=0, n_arenas=10, episodes=10, driver_args=["--device", "cpu"]),
            **over}


@pytest.mark.usefixtures("repo_contract")
def test_a_meta_protocol_run_end_to_end_with_the_parents_inner_learner(monkeypatch):
    """A naive test of a meta-trained start plans under meta-protocol with
    the parent's inner learner filled in, runs through B11's driver with a
    stand-in for the parent's weights, and validates."""
    _registered_fake_set()
    ckpt = make_parent(PARENT, "final", kind="meta-train", cfg=meta_parent_config())
    fields = M.plan_fields(META, **_args(ckpt))
    assert fields["contract_kind"] == "meta-protocol" and fields["method"] == "naive"
    cfg = fields["config"]
    assert cfg["train_kind"] == "meta-train" and cfg["learner"] == "cloning"
    assert cfg["learner_config"]["grid"]["config_id"] == "R_none"
    assert cfg["pretraining"] == f"{PARENT}@final"
    store.plan_run(META, "protocol", fields)
    raw = store.read_manifest(PARENT)["config"]
    from analysis.paper_memory.tests.test_b11_inweights_adapter import small_model
    stand_in = small_model(raw_config=raw, checkpoint=ckpt)
    monkeypatch.setattr(P, "_git_code", lambda: dict(CLEAN))
    args = _args(ckpt)
    args["driver_args"] = M.driver_args_for(META, checkpoint=ckpt,
                                            pretraining=args["pretraining"],
                                            driver_args=args["driver_args"])
    m = IW.iw_run(META, model=stand_in, **args)
    assert m["status"] == "complete" and m["parent"] == PARENT
    v = store.validate(META)
    assert v.valid, v.problems


@pytest.mark.usefixtures("repo_contract")
def test_the_driver_refuses_what_b11s_learner_cannot_test(monkeypatch):
    _registered_fake_set()
    ckpt = make_parent(PARENT, "final", kind="meta-train", cfg=meta_parent_config())
    a = _args(ckpt)
    kw = dict(checkpoint=ckpt, pretraining=a["pretraining"])
    assert M.driver_args_for(META, **kw) == ["--grid-config", "R_none"]
    assert M.driver_args_for(META, driver_args=["--grid-config", "R_none"], **kw) == [
        "--grid-config", "R_none"]
    with pytest.raises(P.ProtocolError, match="plain steps at test"):
        M.driver_args_for(META, driver_args=["--grid-config", "A_lr1e-3_rst0_ep1"], **kw)
    ewc = "T3-meta-ewc-pre-noxi-s42@final--10x10--p0"
    assert M.driver_args_for(ewc, driver_args=["--grid-config", "C_ewc_lam100"], **kw) == [
        "--grid-config", "C_ewc_lam100"]
    with pytest.raises(P.ProtocolError, match="names its parent"):
        M.driver_args_for(META, checkpoint=ckpt, pretraining=None)
    with pytest.raises(P.ProtocolError, match="not 'iw'"):
        M.driver_args_for("T2-iw-naive-pre-noxi-s42@final--10x10--p0", **kw)
    tune = "T3-meta-naive-pre-noxi-s42@final--10x100--p9001--g05"
    with pytest.raises(P.ProtocolError, match="not a grid point"):
        M.driver_args_for(tune, **kw)


@pytest.mark.usefixtures("repo_contract")
@pytest.mark.parametrize("over,match", [({"meta_inner_config": ""}, "was not meta-trained"),
                                        ({"meta_per_weight_lr": True}, "per-weight")])
def test_the_driver_refuses_a_parent_it_cannot_test(over, match):
    contract.install()
    # meta-train does not pin either field, so the contract passes both
    # parents and the driver is what refuses them
    ckpt = make_parent(PARENT, "final", kind="meta-train", cfg=meta_parent_config(**over))
    with pytest.raises(P.ProtocolError, match=match):
        M.driver_args_for(META, checkpoint=ckpt, pretraining=f"{PARENT}@final")


AF = "T3-meta-naive-af-pre-noxi-s42@final--10x10--p0"


@pytest.mark.usefixtures("repo_contract")
@pytest.mark.parametrize("parent_mode,run_id,ok", [("oracle", META, True),
                                                   ("oracle", AF, False),
                                                   ("after_find", META, False),
                                                   ("after_find", AF, True)])
def test_a_naive_test_runs_the_label_mode_its_parent_meta_trained_with(parent_mode, run_id,
                                                                       ok):
    """Round 6: a naive test's plain steps are the inner learner's, its
    labels included. B25's af token after the method (naive-af) tests under
    after_find, no token under the oracle; the parent's meta_label_mode must
    be the same."""
    contract.install()
    ckpt = make_parent(PARENT, "final", kind="meta-train",
                       cfg=meta_parent_config(meta_label_mode=parent_mode))
    kw = dict(checkpoint=ckpt, pretraining=f"{PARENT}@final")
    if ok:
        assert M.driver_args_for(run_id, **kw) == ["--grid-config", "R_none"]
    else:
        with pytest.raises(P.ProtocolError, match=f"meta-trained its inner loop under "
                                                  f"'{parent_mode}'"):
            M.driver_args_for(run_id, **kw)


def test_the_launcher_runs_meta_protocol_runs_with_this_driver():
    d = launcher.DRIVERS["meta"]
    assert d.module == "analysis.paper_memory.meta" and d.models == ("meta",)
    assert launcher.DEFAULT_DRIVER["meta"] == "meta"
    assert callable(M.plan_fields) and callable(M.main)
    assert store.model_family(store.parse_run_id(META).model) == "meta"
    assert IW.FAMILIES == ("iw", "meta")


# ---------------------------------------------------------------------------
# The tranche
# ---------------------------------------------------------------------------

TRANCHE = REPO_ROOT / "analysis/paper_memory/tranches/T3-meta-train.yaml"
E4 = Path("/orcd/pool/003/jackking/cls_runs/encoders/ideal_threshold/"
          "E4_r7.5_t0.64_n1024/encoder_final.pt")


def test_the_tranche_names_t3s_four_trainings():
    t, _ = launcher.load_tranche(TRANCHE)
    specs = launcher.expand(t)
    assert sorted(s.run_id for s in specs) == sorted(
        f"T3-meta-pre-{a}-s{s}" for a in ("noxi", "xi") for s in (42, 43))
    assert {s.contract_kind for s in specs} == {"meta-train"}
    assert {s.profile for s in specs} == {"train-ictx"}
    for s in specs:
        args = list(s.args)
        assert args[args.index("--meta_inner_config") + 1] == "R_none"
        assert args[args.index("--schedule") + 1] == "lifetime:20000,envs=10,k=10,sup=1,beta=0"
        assert "--meta_per_weight_lr" not in args
        assert args[args.index("--seed") + 1] == str(store.parse_run_id(s.run_id).seed)


def test_the_tranche_is_held_and_pm_plan_and_pm_launch_refuse_it(tmp_path, capsys):
    """Round 3 item 2: the committed tranche holds T3 until Jack decides its
    method (the divergence without xi; the options in the 2026-12-04 daily
    note under Waiting on Jack). pm plan and pm launch --dry-run, called
    directly and on pm's command line, refuse it with that text and write
    nothing to the store (conftest's scratch store). A copy with the hold
    taken out is refused too, naming the committed file, which still holds
    it."""
    import yaml

    from analysis.paper_memory import cli, paths

    t, _ = launcher.load_tranche(TRANCHE)
    text = launcher.tranche_hold(t, TRANCHE)
    assert text is not None, "the committed T3 tranche has no hold"
    assert text.startswith("T3's method waits for Jack's decision. Without xi the "
                           "meta-training diverges")
    for words in ("2026-12-04 daily note", "under Waiting on Jack", "job 31692935",
                  "job 31704519", "a lower outer lr", "a start from T2's pretraining",
                  "the set-aside rule", "the curriculum gate", "the float32 G1 gate",
                  "the in-sample newest arena", "R_none against T2's naive configuration",
                  "the missing NaN guard in B11's learner"):
        assert words in text, words

    def everything():
        root = paths.root()
        return sorted(str(p) for p in root.rglob("*")) if root.exists() else []

    def held(where):
        return f'tranche T3-meta-train is held: {where} says "{text}"' + launcher.HELD_TAIL

    before = everything()
    copy = tmp_path / "T3-meta-train.yaml"
    raw = yaml.safe_load(TRANCHE.read_text())
    del raw["hold"]
    copy.write_text(yaml.safe_dump(raw))
    for path, where in ((TRANCHE, TRANCHE),
                        (copy, launcher.COMMITTED_TRANCHES / "T3-meta-train.yaml")):
        with pytest.raises(launcher.LaunchError) as exc:
            launcher.plan(path, out=lambda _line: None)
        assert str(exc.value) == held(where)
        with pytest.raises(launcher.LaunchError) as exc:
            launcher.launch(str(path), dry_run=True, out=lambda _line: None)
        assert str(exc.value) == held(where)
        capsys.readouterr()
        assert cli.main(["plan", str(path)]) == 1
        assert capsys.readouterr().err == f"pm plan: {held(where)}\n"
        assert cli.main(["launch", str(path), "--dry-run"]) == 1
        assert capsys.readouterr().err == f"pm launch: {held(where)}\n"
    assert everything() == before
    assert not launcher.tranches_dir().exists()


#: Every flag where a T3 s42 run differs from T2's pretraining run of its arm
#: (the tranche's header lists them): (T2's value, T3's), None for absent.
T3_FROM_T2 = {
    "--schedule": ("lifetime:200000,envs=1,k=1,sup=1,beta=0",
                   "lifetime:20000,envs=10,k=10,sup=1,beta=0"),
    "--steps_per_rollout": ("100", "200"),
    "--lifetime_gate": (None, "0.9"),
    "--lifetime_gate_window": (None, "200"),
    "--lifetime_gate_start": (None, "2"),
    "--meta_inner_config": (None, "R_none"),
    "--eval_every": ("250", "25"),
    "--print_every": ("10", "1"),
    "--sup_epochs": ("2", None),
    "--sup_value_targets": ("ppo", None),
}


def _flags(args) -> dict:
    """A run's flags as {flag: its values joined by spaces}."""
    import shlex
    toks = shlex.split(args) if isinstance(args, str) else list(args)
    out, i = {}, 0
    while i < len(toks):
        k, vals = toks[i], []
        i += 1
        while i < len(toks) and not toks[i].startswith("--"):
            vals.append(toks[i])
            i += 1
        assert k not in out, f"{k} given twice"
        out[k] = " ".join(vals)
    return out


def test_t3_differs_from_t2_only_in_the_documented_flags():
    """Each s42 run of T3 is T2's pretraining run of its arm with exactly the
    flags of T3_FROM_T2 changed, each s43 run is its s42 run with another
    seed and stream file, and every run steps the start with Adam at 3e-4."""
    import yaml

    def runs(name):
        t = yaml.safe_load((TRANCHE.parent / name).read_text())
        return {r["training"]: _flags(r["args"]) for r in t["runs"]}

    t2, t3 = runs("T2-iw-pretrain-s42.yaml"), runs("T3-meta-train.yaml")
    for arm in ("noxi", "xi"):
        a, b = t2[f"T2-iw-pre-{arm}-s42"], t3[f"T3-meta-pre-{arm}-s42"]
        diff = {k: (a.get(k), b.get(k)) for k in set(a) | set(b) if a.get(k) != b.get(k)}
        assert diff == T3_FROM_T2, arm
        c = t3[f"T3-meta-pre-{arm}-s43"]
        diff = {k for k in set(b) | set(c) if b.get(k) != c.get(k)}
        assert diff == {"--seed", "--arena_stream"}, arm
        assert c["--seed"] == "43" and c["--arena_stream"].endswith("stream_43.jsonl.gz")
    for name, f in t3.items():
        assert f["--lr"] == "3e-4", name                # the outer Adam's lr


def test_b11s_command_line_refuses_a_meta_test():
    """A meta test goes through meta.py's driver, which checks the parent
    and fills in its inner learner; B11's own command line refuses one
    before reading anything."""
    with pytest.raises(P.ProtocolError, match="python -m analysis.paper_memory.meta"):
        IW.main(["--run-id", META, "--pretraining", f"{PARENT}@final", "--stream", "42",
                 "--protocol-seed", "0", "--n-arenas", "10", "--episodes", "10",
                 "--device", "cpu"])


@pytest.mark.skipif(not E4.exists(), reason="E4 is not here")
def test_every_tranche_run_passes_the_meta_train_check():
    """Each run's flags, its arena_stream pointed at this store's stream file
    for its seed (the launcher's store is the real one), build a config
    that passes meta.check and the contract's meta-train check."""
    from hopfield_nav import train_navigate as tn

    t, _ = launcher.load_tranche(TRANCHE)
    for s in launcher.expand(t):
        args = list(s.args)
        seed = store.parse_run_id(s.run_id).seed
        args[args.index("--arena_stream") + 1] = str(contract.stream_path(seed))
        link = launcher.link_flags(launcher.PROFILES[s.profile], 1)
        cfg, stages = tn.build_run([*args, "--device", "cpu", "--save_dir", "/nonexistent",
                                    *link])[:2]
        assert M.problems(cfg, stages) == [], s.run_id
        assert cfg.batch_envs == 8 and cfg.steps_per_rollout == 200
        assert (cfg.lifetime_gate, cfg.lifetime_gate_window, cfg.lifetime_gate_start) == (
            0.9, 200, 2)
        rid = store.parse_run_id(s.run_id)
        assert contract.check("meta-train", rid.arm, dataclasses.asdict(cfg), "meta") == \
            contract.sha256()


# ---------------------------------------------------------------------------
# The measurement jobs (meta_jobs.py)
# ---------------------------------------------------------------------------

def test_g1_and_g3_refuse_a_test_set_before_reading_anything():
    from analysis.paper_memory import meta_jobs as J

    with pytest.raises(ValueError, match="G1 reads tuning sets only"):
        J.g1("/nonexistent.pt", arm="noxi", fresh=False, stream=42, protocol_seed=0,
             n_arenas=2, k=10, rows=8, device="cpu", inner="R_none")
    with pytest.raises(ValueError, match="G3 reads tuning sets only"):
        J.g3_run("/nonexistent.pt", stream=42, protocol_seed=3, n_arenas=10, episodes=10,
                 inner="R_none", device="cpu")
    with pytest.raises(ValueError, match="G3 reads tuning sets only"):
        J.g3("/a.pt", "/b.pt", stream=42, protocol_seeds=[0], n_arenas=10, episodes=10,
             inner="R_none", device="cpu")


def test_the_timing_run_is_the_tranches_own_flags_from_ten_arenas(tmp_path):
    from analysis.paper_memory import meta_jobs as J

    argv = J.g2_args(str(TRANCHE), "T3-meta-pre-xi-s43", save_dir="/scratch/g2",
                     stream_copy="/scratch/stream_43.jsonl.gz", updates=3)
    t, _ = launcher.load_tranche(TRANCHE)
    orig = next(s for s in launcher.expand(t) if s.run_id == "T3-meta-pre-xi-s43").args

    def val(a, flag):
        return a[len(a) - 1 - a[::-1].index(flag) + 1]

    assert argv[0] == "hopfield_nav.train_navigate"
    a = argv[1:]
    assert val(a, "--schedule") == "lifetime:3,envs=10,k=10,sup=1,beta=0"
    assert val(a, "--lifetime_gate_start") == "10"
    assert val(a, "--arena_stream") == "/scratch/stream_43.jsonl.gz"
    assert val(a, "--save_dir") == "/scratch/g2" and val(a, "--device") == "cuda"
    assert a.count("--ckpt_every") == 1 and val(a, "--ckpt_every") == "0"
    changed = {"--schedule", "--lifetime_gate_start", "--arena_stream", "--eval_every",
               "--ckpt_every"}
    for i, tok in enumerate(orig):
        if tok.startswith("--") and tok not in changed:
            j = a.index(tok)
            k = i + 1
            while k < len(orig) and not orig[k].startswith("--"):
                assert a[j + k - i] == orig[k], tok
                k += 1
    bad = tmp_path / "t.yaml"
    bad.write_text(TRANCHE.read_text().replace("--meta_inner_config R_none",
                                               "--meta_inner_config R_none --device cpu"))
    with pytest.raises(ValueError, match="sets --device"):
        J.g2_args(str(bad), "T3-meta-pre-xi-s43", save_dir="x", stream_copy="y")
    with pytest.raises(ValueError, match="0 trainings"):
        J.g2_args(str(TRANCHE), "T3-meta-pre-xi-s44", save_dir="x", stream_copy="y")


def test_paired_differences_skip_the_first_arenas_empty_earlier_score():
    from analysis.paper_memory import meta_jobs as J

    out = J.paired([0.5, 0.75, float("nan")], [0.25, 0.25, float("nan")])
    assert out["n_pairs"] == 2 and out["mean_diff"] == pytest.approx(0.375)
    assert out["se"] == pytest.approx(np.std([0.25, 0.5], ddof=1) / math.sqrt(2))


# ---------------------------------------------------------------------------
# End to end through train_navigate (slow, CPU)
# ---------------------------------------------------------------------------

def _run(args, env, timeout=900, check=True):
    proc = subprocess.run([sys.executable, "-m", *args], cwd=REPO_ROOT,
                          env={k: v for k, v in env.items() if not k.startswith("_")},
                          capture_output=True, text=True, timeout=timeout)
    if check and proc.returncode != 0:
        pytest.fail(f"`{' '.join(args[:1])}` exited {proc.returncode}\n"
                    f"{proc.stdout[-4000:]}\n{proc.stderr[-4000:]}")
    return proc


def _train_args(enc, save, schedule="lifetime:5,envs=2,k=2,sup=1,beta=0", *extra):
    return ["hopfield_nav.train_navigate", "--encoder_checkpoint", str(enc),
            "--lambdas", "3", "4", "--Np", "40", "--size", "4", "--observation_size", "16",
            "--batch_envs", "2", "--steps_per_rollout", "10", "--schedule", schedule,
            "--env_repeats", "1", "--envs_per_world", "4", "--num_worlds", "1",
            "--num_val_envs", "2", "--eval_every", "4", "--eval_scope", "task",
            "--n_train_distractors_min", "0", "--n_train_distractors_max", "0",
            "--val_distractors", "0", "--input_sensory", "--input_prev_displacement",
            "--input_prev_reward", "--input_prev_action", "--action_polar",
            "--state_dependent_std", "--log_kappa_max", "2.5",
            "--movement_mode", "continuous", "--max_action_norm", "1.0",
            "--min_action_norm", "0.5", "--goal_radius", "1.0", "--hidden_size", "16",
            "--rnn_cell", "rnn", "--rnn_nonlinearity", "relu", "--num_rnn_layers", "1",
            "--device", "cpu", "--static-vectorhash", "--seed", "7", "--distal_amp", "1.0",
            "--memory_backend", "none", "--no-input_hopfield_signal", "--ckpt_every", "0",
            "--resume_every", "2", "--input_encoded_state", "--encoded_state_unit_var",
            "--encoded_state_last", "--lifetime_order", "stream", "--lifetime_gate", "0.0",
            "--lifetime_gate_window", "2", "--lifetime_gate_start", "1",
            "--ckpt_step_targets", "40", "80", "--place_region", "rect:0,0,20,40",
            "--print_every", "1", "--teacher_mode", "goal", "--label_speed_frac", "0.9",
            "--meta_inner_config", "R_none", "--save_dir", str(save), *extra]


def _base_env(root):
    return {**{k: v for k, v in os.environ.items() if not k.startswith("SLURM_")},
            "CLS_RUNS": str(root), "WANDB_MODE": "disabled", "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "PYTHONPATH": str(REPO_ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")}


def _encoder(root, env):
    enc = root / "enc.pt"
    _run(["encoder_training.save_untrained_encoder", "--encoder-type", "mlp",
          "--out-dim", "8", "--hidden-dim", "32", "--num-hidden-layers", "2",
          "--gain", "5.0", "--lambdas", "3", "4", "--seed", "0", "--out", str(enc)], env)
    return enc


def _ck(path):
    return torch.load(path, map_location="cpu", weights_only=False)


@pytest.fixture(scope="module")
def meta_runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("b17")
    env = _base_env(root)
    enc = _encoder(root, env)
    out = {"root": root}

    def near():
        # A link whose job ends in a minute, inside the 5 minute margin: it
        # stops after u1. Read the clock when the link starts.
        return dict(env, SLURM_JOB_END_TIME=str(int(time.time()) + 60))

    out["ref"] = _run(_train_args(enc, root / "ref"), env)
    out["link1"] = _run(_train_args(enc, root / "link", "lifetime:5,envs=2,k=2,sup=1,beta=0",
                                    "--exit_before_slurm_end_min", "5"), near())
    far = dict(env, SLURM_JOB_END_TIME=str(int(time.time()) + 10 ** 6))
    out["link2"] = _run(["hopfield_nav.train_navigate", "--continue_from",
                         str(root / "link" / "resume" / "latest.pt")], far)
    sched = "lifetime:3,envs=2,k=2,sup=1,beta=0"
    out["alpha"] = _run(_train_args(enc, root / "alpha", sched, "--meta_per_weight_lr"), env)
    out["alpha1"] = _run(_train_args(enc, root / "alpha_link", sched, "--meta_per_weight_lr",
                                     "--exit_before_slurm_end_min", "5"), near())
    out["alpha2"] = _run(["hopfield_nav.train_navigate", "--continue_from",
                          str(root / "alpha_link" / "resume" / "latest.pt")], far)
    out["bad"] = _run(_train_args(enc, root / "bad", sched, "--teacher_mode",
                                  "search_then_goal"), env, check=False)
    out["bad_alpha"] = _run(
        [a for a in _train_args(enc, root / "bad_alpha", sched, "--meta_per_weight_lr")
         if a not in ("--meta_inner_config", "R_none")], env, check=False)
    # A start from a T2-like pretraining (B9's one-trial lifetimes with
    # --sup_value_targets ppo, no meta-training): a fork inherits ppo, so the
    # meta-training must reset it to mc.
    out["t2like"] = _run(
        [a for a in _train_args(enc, root / "t2like", "lifetime:2,envs=1,k=1,sup=1,beta=0",
                                "--sup_value_targets", "ppo")
         if a not in ("--meta_inner_config", "R_none")], env)
    parent = str(root / "t2like" / "navigate_final.pt")
    out["fork"] = _run(_train_args(enc, root / "fork", sched, "--load_checkpoint", parent,
                                   "--sup_value_targets", "mc"), env)
    out["fork_bad"] = _run(_train_args(enc, root / "fork_bad", sched, "--load_checkpoint",
                                       parent), env, check=False)
    # Round 5: the recurrent-weight penalty, uninterrupted and as two links.
    five = "lifetime:5,envs=2,k=2,sup=1,beta=0"
    out["pen"] = _run(_train_args(enc, root / "pen", five, *PEN_FLAGS), env)
    out["pen1"] = _run(_train_args(enc, root / "pen_link", five, *PEN_FLAGS,
                                   "--exit_before_slurm_end_min", "5"), near())
    out["pen2"] = _run(["hopfield_nav.train_navigate", "--continue_from",
                        str(root / "pen_link" / "resume" / "latest.pt")], far)
    # Round 6 (N2): a fork of the penalised parent without a meta-training.
    pen_parent = str(root / "pen" / "navigate_final.pt")

    def no_meta(save, *extra):
        args = [a for a in _train_args(enc, root / save, "lifetime:2,envs=1,k=1,sup=1,beta=0",
                                       "--load_checkpoint", pen_parent, *extra)
                if a not in ("--meta_inner_config", "R_none")]
        return args + ["--meta_inner_config", ""]
    # Round 6: the after_find labels, with the recipe's penalty.
    out["af"] = _run(_train_args(enc, root / "af", five, *PEN_FLAGS, "--meta_label_mode",
                                 "after_find"), env, check=False)
    out["pen_fork"] = _run(no_meta("pen_fork"), env, check=False)
    out["pen_fork_bad"] = _run(no_meta("pen_fork_bad", "--meta_whh_end_coef", "1.0"), env,
                               check=False)
    return out


PEN_FLAGS = ("--meta_whh_end_coef", "1.0", "--meta_whh_start_coef", "0.5",
             "--meta_whh_sigma_max", "0.25")


def _same_weights(a, b, what):
    assert a.keys() == b.keys(), what
    for k in a:
        assert torch.equal(a[k], b[k]), (what, k)


@pytest.mark.slow
def test_e2e_a_meta_training_trains_the_start_and_writes_its_checkpoints(meta_runs):
    root, out = meta_runs["root"], meta_runs["ref"].stdout
    assert "meta-training: inner R_none (lr 0.000125" in out
    assert "per-weight lr off" in out
    assert "MOVED 1 -> 2" in out
    assert "TRAINING_DONE reason=schedule_end u=5" in out
    # the eval at --eval_every 4 plays the start without inner steps
    assert "[navigate_u4_unadapted] samples=" in out and "[navigate_u4]" not in out
    assert "[after_navigate_unadapted]" in out
    for u in range(1, 6):
        assert f"  u{u} meta: arenas=" in out, u
    recs = M.read(root / "ref" / "meta.jsonl")
    assert [r["update"] for r in recs] == [1, 2, 3, 4, 5]
    for r in recs:
        # 2 rows (--batch_envs 2) in each of 2 lifetimes (4 envs in blocks of 2)
        assert r["rows_total"] == 4.0 and r["rows_kept"] + r["rows_diverged"] == 4.0
        assert {"outer_skipped", "dead_updates", "lr", *M.SURVIVOR_MEANS} <= r.keys()
    for lab in ("40", "80"):
        assert out.count(f"step target {lab} reached") == 1, lab
        ck = _ck(root / "ref" / f"navigate_s{lab}.pt")
        assert ck["meta"]["inner"]["config_id"] == "R_none"
        assert ck["meta"]["per_weight_lr"] is False
    final = _ck(root / "ref" / "navigate_final.pt")
    assert final["meta"]["inner"] == M.inner_learner("R_none")
    assert final["config"]["meta_inner_config"] == "R_none"
    resume = _ck(root / "ref" / "resume" / "latest.pt")
    assert resume["update"] == 4 and resume["meta"]["inner"]["config_id"] == "R_none"
    s40 = _ck(root / "ref" / "navigate_s40.pt")["agent_state_dict"]
    moved = [k for k in M.ADAPTED if not torch.equal(s40[k], final["agent_state_dict"][k])]
    assert moved == list(M.ADAPTED)
    for k in ("store_head.weight", "value_head.weight"):
        assert torch.equal(s40[k], final["agent_state_dict"][k]), k
    # B11's driver loads a meta-trained checkpoint as it loads a pretraining
    m = IW.InWeightsModel.load(str(root / "ref" / "navigate_s80.pt"), device="cpu")
    assert m.raw_config["meta_inner_config"] == "R_none"
    s80 = _ck(root / "ref" / "navigate_s80.pt")["agent_state_dict"]
    for k, v in m.agent.state_dict().items():
        assert torch.equal(v, s80[k]), k


@pytest.mark.slow
def test_e2e_a_link_continuation_is_the_uninterrupted_run_bit_for_bit(meta_runs):
    root = meta_runs["root"]
    assert "LINK_DONE u=1 " in meta_runs["link1"].stdout
    assert "TRAINING_DONE reason=schedule_end u=5" in meta_runs["link2"].stdout
    a, b = _ck(root / "ref" / "resume" / "latest.pt"), _ck(root / "link" / "resume" / "latest.pt")
    assert a["update"] == b["update"] == 4
    _same_weights(a["agent_state_dict"], b["agent_state_dict"], "resume")
    sa, sb = a["optimizer_state_dict"]["state"], b["optimizer_state_dict"]["state"]
    assert sa.keys() == sb.keys()
    for i in sa:
        for k in sa[i]:
            assert torch.equal(sa[i][k], sb[i][k]), (i, k)
    assert a["meta"] == b["meta"]
    for key in ("lifetime_gate", "step_targets_saved", "cum_env_steps"):
        assert a[key] == b[key], key
    _same_weights(_ck(root / "ref" / "navigate_final.pt")["agent_state_dict"],
                  _ck(root / "link" / "navigate_final.pt")["agent_state_dict"], "final")
    for p in sorted((root / "ref").glob("navigate_s*.pt")):
        _same_weights(_ck(p)["agent_state_dict"],
                      _ck(root / "link" / p.name)["agent_state_dict"], p.name)
    # Round 4: the two links' meta.jsonl, read, is the uninterrupted run's.
    ref, link = M.read(root / "ref" / "meta.jsonl"), M.read(root / "link" / "meta.jsonl")
    assert [r["update"] for r in link] == [1, 2, 3, 4, 5] and link == ref


@pytest.mark.slow
def test_e2e_per_weight_lrs_train_and_continue_bit_for_bit(meta_runs):
    root = meta_runs["root"]
    assert "per-weight lr on" in meta_runs["alpha"].stdout
    assert "TRAINING_DONE reason=schedule_end u=3" in meta_runs["alpha2"].stdout
    a = _ck(root / "alpha" / "navigate_final.pt")["meta"]
    b = _ck(root / "alpha_link" / "navigate_final.pt")["meta"]
    assert a["per_weight_lr"] and b["per_weight_lr"]
    lr0 = math.log(LR)
    assert any(float((v - lr0).abs().max()) > 0 for v in a["log_alpha"].values())
    for n in M.ADAPTED:
        assert torch.equal(a["log_alpha"][n], b["log_alpha"][n]), n
    sa, sb = a["alpha_opt"]["state"], b["alpha_opt"]["state"]
    assert sa.keys() == sb.keys()
    for i in sa:
        for k in sa[i]:
            assert torch.equal(torch.as_tensor(sa[i][k]), torch.as_tensor(sb[i][k])), (i, k)
    _same_weights(_ck(root / "alpha" / "navigate_final.pt")["agent_state_dict"],
                  _ck(root / "alpha_link" / "navigate_final.pt")["agent_state_dict"], "final")


@pytest.mark.slow
def test_e2e_the_recurrent_weight_penalty_trains_is_recorded_and_continues_bit_for_bit(
        meta_runs):
    """Round 5: the penalty's flags reach the config, the checkpoint and the
    trainer, every update logs the recurrent matrix's sigma and the penalty,
    the start ends elsewhere than without the penalty, and a link
    continuation keeps the penalty and is the uninterrupted run bit for
    bit."""
    root = meta_runs["root"]
    out = meta_runs["pen"].stdout
    assert ("recurrent-weight penalty 1 at the lifetime's end and 0.5 at the start, "
            "times relu(sigma - 0.25)^2") in out
    assert "recurrent-weight penalty off" in meta_runs["ref"].stdout
    assert "TRAINING_DONE reason=schedule_end u=5" in out
    for u in range(1, 6):
        assert f"  u{u} meta: arenas=" in out and "| W_hh sigma: start=" in out, u
    recs = M.read(root / "pen" / "meta.jsonl")
    assert [r["update"] for r in recs] == [1, 2, 3, 4, 5]
    for r in recs:
        assert r["whh_penalty"] > 0 and r["whh_sigma_start"] > 0.25
        assert r["whh_sigma_end_max"] >= r["whh_sigma_end_mean"] > 0.25
    for r in M.read(root / "ref" / "meta.jsonl"):
        assert r["whh_penalty"] == 0.0 and r["whh_sigma_start"] > 0
    final = _ck(root / "pen" / "navigate_final.pt")
    assert (final["config"]["meta_whh_end_coef"], final["config"]["meta_whh_start_coef"],
            final["config"]["meta_whh_sigma_max"]) == (1.0, 0.5, 0.25)
    ref = _ck(root / "ref" / "navigate_final.pt")
    assert all(ref["config"][k] == 0.0 for k in M.PENALTY_FIELDS)
    assert not torch.equal(final["agent_state_dict"][M.WHH], ref["agent_state_dict"][M.WHH])
    assert "LINK_DONE u=1 " in meta_runs["pen1"].stdout
    assert "TRAINING_DONE reason=schedule_end u=5" in meta_runs["pen2"].stdout
    link = _ck(root / "pen_link" / "navigate_final.pt")
    assert link["config"]["meta_whh_end_coef"] == 1.0
    _same_weights(final["agent_state_dict"], link["agent_state_dict"], "final")
    assert M.read(root / "pen_link" / "meta.jsonl") == recs


@pytest.mark.slow
def test_e2e_train_navigate_refuses_a_meta_training_it_cannot_run(meta_runs):
    bad = meta_runs["bad"]
    assert bad.returncode == 2 and "cannot be meta-trained" in bad.stderr
    assert "teacher_mode 'search_then_goal'" in bad.stderr
    bad = meta_runs["bad_alpha"]
    assert bad.returncode == 2 and "--meta_per_weight_lr needs --meta_inner_config" in bad.stderr


@pytest.mark.slow
def test_e2e_a_meta_training_forks_a_t2_like_start_once_its_value_targets_are_reset(meta_runs):
    """T2's pretraining has --sup_value_targets ppo, which a fork inherits.
    The meta-training refuses the inherited value and says to pass the
    default; with --sup_value_targets mc given, the fork meta-trains."""
    root = meta_runs["root"]
    assert _ck(root / "t2like" / "navigate_final.pt")["config"]["sup_value_targets"] == "ppo"
    bad = meta_runs["fork_bad"]
    assert bad.returncode == 2 and "cannot be meta-trained" in bad.stderr
    assert "so pass --sup_value_targets mc" in bad.stderr
    out = meta_runs["fork"].stdout
    assert "TRAINING_DONE reason=schedule_end u=3" in out and "  u3 meta: arenas=" in out
    # Round 4 (the round 3 review's N10): the fork's u0 eval plays the start
    # before any update, and the eval's own records carry the tag, not just
    # the samples line printed before it.
    assert "  [navigate_u0_unadapted] samples=" in out
    assert "  [navigate_u0_unadapted] expl=" in out
    assert "  [navigate_u0_unadapted] eval_seconds=" in out
    assert "[navigate_u0]" not in out
    final = _ck(root / "fork" / "navigate_final.pt")
    assert final["config"]["sup_value_targets"] == "mc"
    assert final["config"]["meta_inner_config"] == "R_none"


@pytest.mark.slow
def test_e2e_an_after_find_meta_training_trains_and_logs_the_arenas_found(meta_runs):
    """Round 6: --meta_label_mode after_find trains, says so, records the
    mode in its config and logs each update's share of arenas found."""
    root, proc = meta_runs["root"], meta_runs["af"]
    assert proc.returncode == 0, proc.stderr[-3000:]
    out = proc.stdout
    assert "inner labels after_find" in out
    assert "TRAINING_DONE reason=schedule_end u=5" in out
    assert out.count("| after_find: arenas found=") == 5
    final = _ck(root / "af" / "navigate_final.pt")
    assert final["config"]["meta_label_mode"] == "after_find"
    recs = M.read(root / "af" / M.RECORD_NAME)
    assert [r["update"] for r in recs] == [1, 2, 3, 4, 5]
    assert all(0.0 <= r["arenas_found_surv"] <= 1.0 for r in recs)
    ref = M.read(root / "pen" / M.RECORD_NAME)
    assert all("arenas_found_surv" not in r for r in ref)


@pytest.mark.slow
def test_e2e_a_fork_without_a_meta_training_drops_the_parents_penalty(meta_runs):
    """Round 6 (the round 5 review's N2): a fork of a penalised meta parent
    with --meta_inner_config "" drops the penalty it would inherit, which
    only a meta-training reads, and trains; a penalty flag given in such a
    fork is still refused."""
    root = meta_runs["root"]
    parent = _ck(root / "pen" / "navigate_final.pt")["config"]
    assert (parent["meta_whh_end_coef"], parent["meta_whh_sigma_max"]) == (1.0, 0.25)
    fork = meta_runs["pen_fork"]
    assert fork.returncode == 0, fork.stderr[-3000:]
    assert "TRAINING_DONE reason=schedule_end u=2" in fork.stdout
    final = _ck(root / "pen_fork" / "navigate_final.pt")["config"]
    assert final["meta_inner_config"] == ""
    assert all(final[k] == 0.0 for k in M.PENALTY_FIELDS)
    assert final["meta_per_weight_lr"] is False
    bad = meta_runs["pen_fork_bad"]
    assert bad.returncode == 2
    assert "--meta_whh_end_coef needs --meta_inner_config" in bad.stderr


# A person's finish and the heartbeat, through the store (slow, CPU)

@pytest.fixture
def store_env(tmp_path, pm_root):
    e = dict(_base_env(tmp_path / "cls_runs"), PM_ROOT=str(pm_root), SLURM_JOB_ID="777")
    e["_ENC"] = str(_encoder(tmp_path, e))
    return e


@pytest.mark.slow
@pytest.mark.usefixtures("repo_contract")
def test_e2e_a_persons_finish_ends_a_meta_training_and_the_heartbeat_has_n_arenas(store_env):
    """A planned smoke meta-training run with --pm_run_dir: its heartbeats
    carry the lifetime's arena count, and a finish request ends it at the
    next update boundary, complete, with the meta state in the final
    checkpoint."""
    import hopfield_nav.train_navigate as tn

    contract.install()
    rid = "smoke--T3-meta-pre-xi-s7"
    d = store.run_path(rid)
    argv = _train_args(store_env["_ENC"], d / "ckpts",
                       "lifetime:40,envs=2,k=2,sup=1,beta=0",
                       "--pm_run_dir", str(d), "--resume_every", "1")
    cfg = dataclasses.asdict(tn.build_run(argv[1:])[0])
    store.plan_run(rid, store.parse_run_id(rid).kind, {"config": cfg})
    latest = d / "ckpts" / "resume" / "latest.pt"
    proc = subprocess.Popen([sys.executable, "-m", *argv], cwd=REPO_ROOT,
                            env={k: v for k, v in store_env.items() if not k.startswith("_")},
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    deadline = time.time() + 300
    while not latest.exists() and proc.poll() is None and time.time() < deadline:
        time.sleep(0.05)
    assert proc.poll() is None, "the link ended before its first resume point"
    req = store.request_finish(rid, who="jack", reason="flat (test)")
    out, err = proc.communicate(timeout=600)
    assert proc.returncode == 0, err[-3000:]
    m = store.read_manifest(rid)
    hb = json.loads((d / store.HEARTBEAT).read_text())
    assert m["status"] == "complete" and m["finish"]["who"] == "jack"
    assert hb["state"] == "complete" and hb["n_arenas"] == 2
    assert hb["meta_rows_total"] == 4 and hb["meta_rows_kept"] + hb["meta_rows_diverged"] == 4
    assert hb["meta_outer_skipped"] in (0, 1) and "meta_dead_updates" in hb
    assert 1 <= m["finish"]["update"] < 40
    assert f"TRAINING_DONE reason=finish_requested u={m['finish']['update']} " in out
    assert req["status_at_request"] == "running"
    final = _ck(d / "ckpts" / "navigate_final.pt")
    assert final["meta"]["inner"]["config_id"] == "R_none"
    assert store.validate(rid).valid


@pytest.mark.slow
@pytest.mark.usefixtures("repo_contract")
def test_e2e_a_meta_training_whose_start_diverges_fails_with_the_reason(store_env):
    """An outer lr of 1e6 makes the start itself diverge: every row of
    every later update is set aside, no outer step follows, and after
    DEAD_UPDATES such updates in a row the run fails, with the reason in
    the store's manifest, the counts in its last heartbeat, and each update
    in meta.jsonl."""
    import hopfield_nav.train_navigate as tn

    contract.install()
    rid = "smoke--T3-meta-pre-xi-s8"
    d = store.run_path(rid)
    argv = _train_args(store_env["_ENC"], d / "ckpts", "lifetime:20,envs=2,k=2,sup=1,beta=0",
                       "--pm_run_dir", str(d), "--lr", "1e6", "--eval_every", "1000")
    cfg = dataclasses.asdict(tn.build_run(argv[1:])[0])
    store.plan_run(rid, store.parse_run_id(rid).kind, {"config": cfg})
    proc = _run(argv, {k: v for k, v in store_env.items() if not k.startswith("_")},
                check=False)
    assert proc.returncode != 0
    assert "FloatingPointError: meta-training: every row of the last 3 updates" in proc.stderr
    m = store.read_manifest(rid)
    assert m["status"] == "failed"
    assert "FloatingPointError: meta-training: every row of the last 3 updates" in str(
        m["history"][-1])
    hb = json.loads((d / store.HEARTBEAT).read_text())
    assert hb["state"] == "failed" and hb["meta_dead_updates"] == 3
    assert hb["meta_rows_kept"] == 0 and hb["meta_rows_total"] == 4
    assert hb["meta_outer_skipped"] == 1
    recs = M.read(d / "ckpts" / "meta.jsonl")
    assert [r["outer_skipped"] for r in recs[-3:]] == [1.0, 1.0, 1.0]
    assert [r["dead_updates"] for r in recs[-3:]] == [1.0, 2.0, 3.0]
    assert recs[0]["outer_skipped"] == 0.0 and len(recs) < 20
    assert "outer step: SKIPPED, no row left (3 updates in a row)" in proc.stdout
