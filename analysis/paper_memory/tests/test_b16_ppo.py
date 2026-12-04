"""B16: the in-context agent's lifetime PPO arm (runbook 4.4, 7.4, D7).

Fast tests on CPU: the returns PPO trains on run across trials and equal
``ppo.py``'s GAE on each row's packed lifetime bit for bit; the recurrent
state carries across trials and arenas, so re-forwarding a packed lifetime
from a zero state reproduces what the collector recorded; no teacher label
is computed or read; the wall measure; the per-update record; the tuning
grid loads, resolves its lr axis from the lr probe, expands, passes
train_navigate's validator and, where contract v1 is installed beside this
package, each stage's check (ictx-ppo-tune where the contract has it); the
selection rule, the per-axis edge rule and stage 2; scores from the store.
One GPU test checks that the replay check draws no CUDA random number.

Slow tests train a tiny PPO lifetime model end to end through
``train_navigate`` on CPU: a continuation and a link exit reproduce the
uninterrupted run bit for bit, the step targets fire, the env-step budget
stops a tuning run, and the stream order holds under PPO.
"""
from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from hopfield_nav.rollout import lifetime
from hopfield_nav.rollout.diagnostics import RegimeDiagnostics, merge
from hopfield_nav.rollout.types import RolloutBatch
from hopfield_nav.training import lifetime_ppo
from hopfield_nav.updates.ppo import (_pool_rollouts, compute_gae, normalize_advantages,
                                      ppo_update)

REPO_ROOT = Path(__file__).resolve().parents[3]
GAMMA, LAM = 0.99, 0.95


# ---------------------------------------------------------------------------
# Returns across trials (synthetic trials, exact)
# ---------------------------------------------------------------------------

def _trial(B, T, ends, rng):
    """A trial rollout of B rows: row b is alive for its first ends[b] steps
    (T for a row that ran out of steps), the collector's layout."""
    alive = torch.zeros(B, T)
    for b, e in enumerate(ends):
        alive[b, :e] = 1.0
    r = torch.from_numpy(rng.normal(size=(B, T)).astype(np.float32)) * alive
    v = torch.from_numpy(rng.normal(size=(B, T)).astype(np.float32)) * alive
    z = torch.zeros(B, T)
    return RolloutBatch(
        obs=torch.from_numpy(rng.normal(size=(B, T, 3)).astype(np.float32)),
        move_actions=torch.from_numpy(rng.normal(size=(B, T, 2)).astype(np.float32)),
        store_actions=z.clone(), move_log_probs=v.clone() * 0.1,
        store_log_probs=z.clone(), values=v, rewards=r,
        # A trial's own bootstrap: packing must drop it.
        bootstrap_value=torch.from_numpy(rng.normal(size=B).astype(np.float32)),
        goal_reached=z.clone(), explore_mask=torch.ones(B, T),
        alive_mask=alive, policy_action_mask=torch.ones(B, T))


def _trials(seed=0):
    rng = np.random.default_rng(seed)
    B, T = 3, 7
    # Row 0 reaches the goal early in every trial; row 1 runs out of steps in
    # trial 0; row 2 reaches it at the last step of trial 1.
    ends = [[2, 7, 4], [3, 7, 7], [5, 1, 6], [7, 2, 3]]
    return [_trial(B, T, e, rng) for e in ends]


def _row_reference(trials, b):
    """Row b's real steps in order, and compute_gae on that one row with the
    lifetime's end terminal (bootstrap 0)."""
    keep = [t.alive_mask[b] > 0 for t in trials]
    r = torch.cat([t.rewards[b][k] for t, k in zip(trials, keep)]).unsqueeze(0)
    v = torch.cat([t.values[b][k] for t, k in zip(trials, keep)]).unsqueeze(0)
    adv, ret = compute_gae(r, v, torch.zeros(1), GAMMA, LAM,
                           alive=torch.ones_like(r))
    return adv[0], ret[0]


def test_packed_returns_equal_gae_on_each_row_s_concatenated_lifetime():
    """What ppo_update trains on (_pool_rollouts of the packed lifetime) is,
    for each row, compute_gae over that row's real steps of every trial in
    order, with the lifetime's end terminal: equal bit for bit, and zero on
    the padding."""
    trials = _trials()
    packed = lifetime.pack(trials)
    pool = _pool_rollouts(lifetime.pad_common([packed]), GAMMA, LAM)
    for b in range(packed.rewards.shape[0]):
        adv, ret = _row_reference(trials, b)
        n = adv.numel()
        assert torch.equal(pool["advantages"][b, :n], adv), b
        assert torch.equal(pool["returns"][b, :n], ret), b
        assert torch.all(pool["advantages"][b, n:] == 0)
        assert torch.all(pool["returns"][b, n:] == 0)
        assert int(packed.alive_mask[b].sum()) == n
    assert torch.all(packed.bootstrap_value == 0)


def test_returns_cross_trial_boundaries():
    """The return at a trial's last step carries the next trial's rewards: a
    reward in the last trial moves the advantage at the end of the first,
    which per-trial GAE (each trial its own terminal episode) cannot do."""
    trials = _trials()
    b = 1
    end0 = int(trials[0].alive_mask[b].sum()) - 1        # row 1's last step of trial 0
    base = _pool_rollouts([lifetime.pack(trials)], GAMMA, LAM)["advantages"][b, end0]
    bumped = copy.deepcopy(trials)
    bumped[-1].rewards[b, 0] += 10.0
    moved = _pool_rollouts([lifetime.pack(bumped)], GAMMA, LAM)["advantages"][b, end0]
    gap = int(sum(t.alive_mask[b].sum() for t in trials[1:-1]))
    want = 10.0 * (GAMMA * LAM) ** (gap + 1)
    assert float(moved - base) == pytest.approx(want, rel=1e-4)
    # Per trial, the first trial's advantages do not see the last trial at all.
    per_trial = _pool_rollouts([trials[0]], GAMMA, LAM)["advantages"][b, end0]
    per_trial_bumped = _pool_rollouts([bumped[0]], GAMMA, LAM)["advantages"][b, end0]
    assert float(per_trial) == float(per_trial_bumped)
    assert float(per_trial) != float(base)


# ---------------------------------------------------------------------------
# The collector's lifetimes: state carried, packed re-forward, no teacher
# ---------------------------------------------------------------------------

def _ppo_lifetime_cfg(dropout=0.0):
    from hopfield_nav.tests.fixtures import make_stub_cfg
    cfg = make_stub_cfg(movement_mode="continuous", input_hopfield_signal=False,
                        input_prev_reward=True, input_prev_action=True,
                        input_sensory=True, novelty_reward=0.3, wall_penalty=0.1,
                        persistence_bonus=0.2, batch_envs=4, steps_per_rollout=12)
    cfg.agent.memory_backend = "none"
    cfg.agent.input_prev_displacement = True
    cfg.agent.num_rnn_layers = 3
    cfg.agent.rnn_cell = "gru"
    cfg.agent.action_polar = True
    cfg.agent.state_dependent_std = True
    cfg.agent.log_kappa_max = 2.5
    cfg.env.min_action_norm = 0.5
    cfg.env.max_action_norm = 1.0
    cfg.env.distal_amp = 1.0
    cfg.env.goal_radius = 1.0
    cfg.hopfield.novelty_scale_remaining = True
    cfg.hopfield.novelty_scale_cap = 10.0
    cfg.agent.dropout = dropout
    return cfg


def _lifetime_parts(seed=0, dropout=0.0):
    """The config, collector, agent (eval mode) and two arenas of the
    lifetime tests, built as train_navigate builds them."""
    from hopfield_nav.policy.action_head import action_bounds_from
    from hopfield_nav.policy.agent import compute_input_dim
    from hopfield_nav.policy.memory_agent import build_agent
    from hopfield_nav.rollout.collector import RolloutCollector
    from hopfield_nav.tests.fixtures import StubVectorHash
    from hopfield_nav.world.env import make_env
    cfg = _ppo_lifetime_cfg(dropout)
    # make_collector's agent has no action bounds, which the polar head
    # needs; build the collector and agent as train_navigate does.
    collector = RolloutCollector(StubVectorHash(Npos=16, embed_dim=8), cfg, 8,
                                 torch.device("cpu"))
    torch.manual_seed(seed)
    agent = build_agent(cfg, compute_input_dim(cfg.agent, 8,
                                               cfg.env.observation_size),
                        action_bounds=action_bounds_from(cfg.env))
    agent.eval()
    envs = []
    for j, goal in enumerate([(2, 3), (4, 1)]):
        env = make_env(cfg.env, "continuous", seed=5 + j)
        env.set_goal(goal)
        envs.append(env)
    return cfg, collector, agent, envs


def _run_lifetime(seed=0, dropout=0.0):
    cfg, collector, agent, envs = _lifetime_parts(seed, dropout)
    torch.manual_seed(seed)
    np.random.seed(seed)
    rs, order = lifetime.run_lifetime(collector, agent, envs, [(3, 4), (6, 2)],
                                      n_envs=2, iters=1, epsilon=0.2, k=2)
    return cfg, agent, rs, order


def test_state_carries_across_trials_and_the_packed_lifetime_replays_it():
    cfg, agent, rs, order = _run_lifetime()
    assert order == lifetime.block_order(2, 2) == [0, 0, 1, 1, 0]
    # Re-forwarding the packed lifetime from a zero state, as ppo_update
    # does, reproduces every recorded log-probability and value.
    # The check runs where ppo_update would, with the agent in train mode;
    # it leaves the mode as it was and draws no random number.
    agent.train()
    rng = torch.get_rng_state()
    rep = lifetime_ppo.replay_check(agent, lifetime.pad_common([lifetime.pack(rs)]))
    assert agent.training and torch.equal(torch.get_rng_state(), rng)
    agent.eval()
    assert rep["replay_dlogp_max"] < 1e-4 and rep["replay_dvalue_max"] < 1e-4, rep
    assert abs(rep["replay_kl"]) < 1e-8
    # Each later trial starts from the state the trial before it ended in:
    # from that state its own steps replay; from a zero state they do not.
    with torch.no_grad():
        far = []
        for k in range(1, len(rs)):
            alive = rs[k].alive_mask > 0
            if not alive.any():
                continue
            _, _, v_carry, _ = agent(rs[k].obs, rs[k - 1].h_final)
            _, _, v_zero, _ = agent(rs[k].obs)
            assert float((v_carry - rs[k].values).abs()[alive].max()) < 1e-4, k
            far.append(float((v_zero - rs[k].values).abs()[alive].max()))
    assert max(far) > 1e-3, far
    # The found flag carries too, per arena: each trial starts with the flags
    # its arena's previous trial ended with, and a new arena starts unfound.
    started = [r.task["started_stored"] for r in rs]
    assert np.array_equal(started[1], rs[0].store_fired_final)
    assert not started[2].any() and np.array_equal(started[3], rs[2].store_fired_final)
    assert np.array_equal(started[4], rs[1].store_fired_final)


def _cuda_batch(b):
    import dataclasses
    return dataclasses.replace(b, **{f: getattr(b, f).cuda() for f in (
        "obs", "move_actions", "move_log_probs", "alive_mask", "policy_action_mask",
        "values")})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_replay_check_runs_in_eval_mode_and_draws_no_cuda_random_number(monkeypatch):
    """On a GPU, with a recurrent dropout that would draw CUDA random
    numbers in train mode: the replay forwards the agent in eval mode, the
    CUDA generator's state is the same after the check as before it, and
    the agent goes back to train mode. cuDNN is off so the GRU's dropout
    draws from the default CUDA generator on every train-mode forward (the
    control below shows that it does)."""
    _, agent, rs, _ = _run_lifetime(seed=0, dropout=0.3)
    agent.cuda()
    batches = [_cuda_batch(b) for b in lifetime.pad_common([lifetime.pack(rs)])]
    modes = []
    real = agent.forward

    def spy(*a, **k):
        modes.append(agent.training)
        return real(*a, **k)
    monkeypatch.setattr(agent, "forward", spy)
    with torch.backends.cudnn.flags(enabled=False):
        agent.train()
        before = torch.cuda.get_rng_state()
        with torch.no_grad():
            agent(batches[0].obs[:2])                 # the control
        assert not torch.equal(torch.cuda.get_rng_state(), before)
        modes.clear()
        before = torch.cuda.get_rng_state()
        cpu = torch.get_rng_state()
        rep = lifetime_ppo.replay_check(agent, batches)
        assert torch.equal(torch.cuda.get_rng_state(), before)
        assert torch.equal(torch.get_rng_state(), cpu)
    assert modes and not any(modes), modes
    assert agent.training
    assert rep["replay_dlogp_max"] < 1e-3 and rep["replay_dvalue_max"] < 1e-3, rep


def test_no_teacher_label_is_computed_or_read(monkeypatch):
    """A PPO lifetime runs no teacher: the teacher's search label function
    raises if called, no rollout or packed batch carries a label, and
    ppo_update takes the same step whatever the label fields hold."""
    from hopfield_nav.rollout import collector as collector_mod

    def _boom(*a, **k):
        raise AssertionError("the teacher was asked for a label")
    monkeypatch.setattr(collector_mod, "novelty_action_batch_continuous", _boom)
    cfg, agent, rs, _ = _run_lifetime(seed=1)
    for r in rs:
        for name in ("teacher_move_action", "move_label_mask", "goal_disp", "goal_known",
                     "teacher_store_action", "store_label_mask", "trust_hop_mask"):
            assert getattr(r, name) is None, name
    packed = lifetime.pack(rs)
    assert packed.teacher_move_action is None and packed.move_label_mask is None
    # Poisoned labels change nothing in the update.
    poisoned = copy.copy(packed)
    nan = torch.full_like(packed.move_actions, float("nan"))
    poisoned.teacher_move_action = nan
    poisoned.move_label_mask = torch.ones_like(packed.rewards)
    poisoned.goal_disp = nan.clone()
    poisoned.goal_known = torch.ones_like(packed.rewards)
    init = copy.deepcopy(agent.state_dict())
    params = []
    for batch in (packed, poisoned):
        agent.load_state_dict(init)
        agent.train()
        opt = torch.optim.Adam(agent.parameters(), lr=1e-3)
        torch.manual_seed(3)
        ppo_update(agent, [batch], cfg.ppo, opt)
        params.append({k: v.detach().clone() for k, v in agent.named_parameters()})
    for k in params[0]:
        assert torch.equal(params[0][k], params[1][k]), k


# ---------------------------------------------------------------------------
# Advantages normalised over real steps (PPOConfig.adv_norm_real_steps)
# ---------------------------------------------------------------------------

def test_normalize_advantages_over_real_steps_only():
    """The flag takes the mean and sd over the alive steps and leaves the
    padding at 0; the default takes them over the whole pool, padding
    included. With no padding, and with no alive mask, the two agree."""
    pool = _pool_rollouts(lifetime.pad_common([lifetime.pack(_trials())]), GAMMA, LAM)
    a, alive = pool["advantages"], pool["alive_mask"]
    keep = alive > 0
    assert not keep.all()
    real = a[keep]
    got = normalize_advantages(a, alive, real_steps_only=True)
    assert torch.equal(got[keep], (real - real.mean()) / real.std())
    assert torch.all(got[~keep] == 0)
    dflt = normalize_advantages(a, alive)
    assert torch.equal(dflt, (a - a.mean()) / a.std())
    assert not torch.allclose(dflt[keep], got[keep])
    ones = torch.ones_like(alive)
    assert torch.equal(normalize_advantages(a, ones, real_steps_only=True),
                       normalize_advantages(a, ones))
    assert torch.equal(normalize_advantages(a, None, real_steps_only=True),
                       normalize_advantages(a, None))


def _update(agent, init, cfg, batches, real_steps_only):
    agent.load_state_dict(init)
    agent.train()
    opt = torch.optim.Adam(agent.parameters(), lr=1e-3)
    ppo_cfg = copy.deepcopy(cfg.ppo)
    ppo_cfg.adv_norm_real_steps = real_steps_only
    torch.manual_seed(3)
    losses = ppo_update(agent, batches, ppo_cfg, opt)
    return losses, {k: v.detach().clone() for k, v in agent.named_parameters()}


def _same_losses(a, b):
    assert a.keys() == b.keys()
    for k in a:
        assert a[k] == b[k] or (a[k] != a[k] and b[k] != b[k]), (k, a[k], b[k])


def _padded(b, n):
    """``b`` with ``n`` more steps of padding on every row (pad_common pads
    each batch to the longest one it is given)."""
    longer = copy.copy(b)
    longer.obs = torch.cat([b.obs, b.obs.new_zeros(b.obs.shape[0], n, b.obs.shape[2])], 1)
    return lifetime.pad_common([b, longer])[0]


def test_real_step_normalisation_takes_the_same_update_without_padding():
    """A pool with no padding (every step alive, or no alive mask at all):
    the flag changes nothing, bit for bit, in the losses or the weights."""
    cfg, agent, rs, _ = _run_lifetime(seed=2)
    packed = lifetime.pack(rs)
    full = copy.copy(packed)
    full.alive_mask = torch.ones_like(packed.alive_mask)
    no_mask = copy.copy(packed)
    no_mask.alive_mask = None
    init = copy.deepcopy(agent.state_dict())
    for batch in (full, no_mask):
        l0, p0 = _update(agent, init, cfg, [batch], False)
        l1, p1 = _update(agent, init, cfg, [batch], True)
        _same_losses(l0, l1)
        for k in p0:
            assert torch.equal(p0[k], p1[k]), k


def test_real_step_normalisation_makes_the_update_independent_of_padding():
    """More padding moves the default update (its advantage sd shrinks) and,
    with the flag, leaves it where it was up to float rounding."""
    cfg, agent, rs, _ = _run_lifetime(seed=2)
    packed = lifetime.pack(rs)
    assert not bool((packed.alive_mask > 0).all())
    more = _padded(packed, 3 * packed.obs.shape[1])
    init = copy.deepcopy(agent.state_dict())

    def gap(flag):
        _, a = _update(agent, init, cfg, [packed], flag)
        _, b = _update(agent, init, cfg, [more], flag)
        return max(float((a[k] - b[k]).abs().max()) for k in a)
    # Measured: 3e-7 with the flag, 2e-2 without.
    assert gap(True) < 1e-5
    assert gap(False) > 1e-3


def test_a_lifetime_stage_without_sup_trains_by_ppo_with_no_teacher():
    """The trainer's switch: no sup= in the stage means no teacher beta, so
    the collector runs no teacher and the update is ppo_update."""
    from hopfield_nav.config import TrainConfig
    from hopfield_nav.training.stages import Knobs, parse_schedule, resolve
    st = parse_schedule("lifetime:20000,envs=10,k=10")[0]
    knobs = resolve(st, 1, Knobs(lr=1e-4, empty_frac=0, novelty=0.3, eps=0.1,
                                 dist_min=0, dist_max=0, emp_dist_min=0,
                                 emp_dist_max=0))
    assert st.sup is None and not knobs.sup and knobs.k == 10 and knobs.envs == 10
    assert TrainConfig().training_mode == "ppo"      # the collector's BC labels stay off


# ---------------------------------------------------------------------------
# The wall measure (runbook D7)
# ---------------------------------------------------------------------------

def _obs(d, action, realized, alive=None):
    n = len(action)
    d.observe(q=np.zeros((n, 2)), action=np.asarray(action, float),
              realized=np.asarray(realized, float), at_edge=np.ones(n, bool),
              alive=alive)


def test_pin_step_frac_counts_steps_a_wall_cuts_under_half_a_cell():
    d = RegimeDiagnostics(4)
    # Pushed into a wall (clipped to 0.1); sliding along one (clipped, 0.7
    # realized); parked past the norm clamp (realized 1.0 of 3.0, no wall);
    # free.
    _obs(d, [[0.9, 0], [1.0, 0], [3.0, 0], [0.8, 0]],
         [[0.1, 0], [0.7, 0], [1.0, 0], [0.8, 0]])
    s = d.summary()
    assert s["pin_step_frac"] == pytest.approx(0.25)
    assert s["clip_frac"] == pytest.approx(0.75)
    # Dead rows do not count, and merge weights by live steps.
    d2 = RegimeDiagnostics(2)
    _obs(d2, [[0.9, 0], [0.9, 0]], [[0.1, 0], [0.1, 0]], alive=np.array([True, False]))
    assert d2.summary()["pin_step_frac"] == pytest.approx(1.0)
    m = merge([s, d2.summary()])
    assert m["pin_step_frac"] == pytest.approx((1 + 1) / (4 + 1))
    assert RegimeDiagnostics(3).summary()["pin_step_frac"] == 0.0


def test_wall_stats_splits_search_and_known_steps():
    _, _, rs, _ = _run_lifetime(seed=2)
    w = lifetime_ppo.wall_stats(rs)
    assert w["wall_steps"] == w["wall_steps_search"] + w["wall_steps_known"] > 0
    assert 0.0 <= w["pin_step_frac"] <= 1.0
    parts = [w[f"pin_step_frac_{p}"] * w[f"wall_steps_{p}"] for p in ("search", "known")
             if w[f"wall_steps_{p}"] > 0]
    assert w["pin_step_frac"] == pytest.approx(sum(parts) / w["wall_steps"])


def _spy_diag(monkeypatch):
    """Record each RegimeDiagnostics instance's per-step alive masks, in
    the order the collector first feeds them: per trial, ``diag`` (search)
    then ``diag_post`` (known). Instances are kept so no id is reused."""
    seen = []
    orig = RegimeDiagnostics.observe

    def spy(self, **kw):
        if not any(d is self for d, _ in seen):
            seen.append((self, []))
        next(m for d, m in seen if d is self).append(np.asarray(kw["alive"], bool).copy())
        return orig(self, **kw)
    monkeypatch.setattr(RegimeDiagnostics, "observe", spy)
    return seen


def _check_phases(r, search, known):
    """Search holds only rows that started the trial without the arena's
    goal found, known only rows that started with it; every step either
    counts is an alive step, and the only alive step neither counts is a
    row's last one, the step it starts at the goal (the diagnostics leave
    out a row at the goal, whose displacement is not a move)."""
    started = np.asarray(r.task["started_stored"], bool)
    alive = (r.alive_mask > 0).numpy().T                    # (T, B)
    search, known = np.array(search), np.array(known)       # (T, B)
    assert not search[:, started].any() and not known[:, ~started].any()
    assert not (search & known).any()
    assert not ((search | known) & ~alive).any()
    for b in range(alive.shape[1]):
        left = np.flatnonzero(alive[:, b] & ~(search[:, b] | known[:, b]))
        assert len(left) <= 1 and (len(left) == 0 or left[0] == alive[:, b].nonzero()[0][-1])
    assert (r.diag["steps"], r.diag_post["steps"]) == (float(search.sum()), float(known.sum()))


def test_wall_stats_search_means_before_the_row_found_the_arena_s_goal(monkeypatch):
    """A row that starts a trial with its arena's goal found puts its steps
    in known; a row that has not found it puts its steps in search, and its
    trial ends at the goal. Set directly through the collector's found
    flags, then over a lifetime, where they carry from the arena's previous
    trial."""
    _, collector, agent, envs = _lifetime_parts(seed=3)
    started = np.array([True, False, True, False])
    envs[0].goals_active = True
    seen = _spy_diag(monkeypatch)
    torch.manual_seed(3)
    np.random.seed(3)
    r = collector.collect_rollout(
        envs[0], agent, [None] * 4, allow_store=True, h_rnn=None, env_offset=(3, 4),
        update_idx=0, epsilon_now=0.2, goal_in_memory_init=False, ends_on_goal=True,
        task_mode=True, store_fired_init=started, freeze_done_state=True)
    assert np.array_equal(r.task["started_stored"], started) and len(seen) == 2
    _check_phases(r, seen[0][1], seen[1][1])
    assert r.diag["steps"] > 0 and r.diag_post["steps"] > 0
    w = lifetime_ppo.wall_stats([r])
    assert (w["wall_steps_search"], w["wall_steps_known"]) == (r.diag["steps"],
                                                               r.diag_post["steps"])
    seen.clear()
    _, _, rs, _ = _run_lifetime(seed=2)
    assert len(seen) == 2 * len(rs)
    for k, r in enumerate(rs):
        _check_phases(r, seen[2 * k][1], seen[2 * k + 1][1])
    assert any(r.task["started_stored"].any() for r in rs)
    w = lifetime_ppo.wall_stats(rs)
    assert w["wall_steps_search"] == sum(r.diag["steps"] for r in rs)
    assert w["wall_steps_known"] == sum(r.diag_post["steps"] for r in rs)


# ---------------------------------------------------------------------------
# The per-update record
# ---------------------------------------------------------------------------

def test_record_line_and_jsonl(tmp_path):
    losses = {"approx_kl": 0.01, "kl_final": 0.02, "clip_frac": 0.1, "move_entropy": 1.2,
              "value_loss": 3.0, "epochs_run": 4.0, "grad_steps": 32.0, "act_nll": 9.0}
    walls = {"pin_step_frac": 0.05, "pin_frac": 0.0, "edge_frac": 0.2, "clip_frac": 0.07,
             "realized_mag": 0.9, "wall_steps": 100.0, "pin_step_frac_search": 0.06,
             "wall_steps_search": 80.0, "pin_step_frac_known": 0.01,
             "wall_steps_known": 20.0}
    life = {"first_found": 0.5, "known_reached": 0.4, "known_steps": 30.0,
            "unknown_found": float("nan"), "known_frac": 0.6}
    recs = [lifetime_ppo.record(update=u, cum_env_steps=1000 * u, env_steps=1000,
                                arenas=2, losses=losses, lifetime_summary=life,
                                walls=walls, replay={"replay_kl": 1e-9})
            for u in (1, 2, 3)]
    r = recs[0]
    # PPO's clip fraction and the wall clip fraction keep separate names.
    assert r["clip_frac"] == 0.1 and r["wall_clip_frac"] == 0.07
    assert "act_nll" not in r
    for key in ("approx_kl", "clip_frac", "move_entropy", "value_loss",
                "success_known_reached", "pin_step_frac"):
        assert key in r, key
    line = lifetime_ppo.format_line(r)
    assert line.startswith("  u1 lifetime ppo: arenas=2 kl=0.0100")
    assert "pin_steps=0.050 (search 0.060, known 0.010)" in line
    for rec in recs + [dict(recs[1], value_loss=7.0)]:      # u2 written twice
        path = lifetime_ppo.append(str(tmp_path), rec)
    got = lifetime_ppo.read(path)
    assert [g["update"] for g in got] == [1, 2, 3]
    assert got[1]["value_loss"] == 7.0                          # the last one kept


def test_pool_stats_count_the_padding_pad_common_adds():
    """Rows, common length and alive steps of the pool PPO trains on: the
    padded share is the cells no row was alive in, from packing (each row
    to its lifetime's longest) and from pad_common (each lifetime to the
    update's longest)."""
    trials = _trials()
    short = [_trial(2, 4, e, np.random.default_rng(1)) for e in ([1, 4], [2, 2])]
    batches = lifetime.pad_common([lifetime.pack(trials), lifetime.pack(short)])
    s = lifetime_ppo.pool_stats(batches)
    alive_rows = [int(t) for t in (sum(t.alive_mask[b].sum() for t in trials)
                                   for b in range(3))]
    alive_short = [3, 6]
    L = max(alive_rows)
    assert s["pool_rows"] == 5 and s["pool_len"] == L
    assert s["pool_steps"] == sum(alive_rows) + sum(alive_short)
    assert s["pool_padded_frac"] == pytest.approx(1 - s["pool_steps"] / (5 * L))
    # No alive mask (every non-lifetime stage without ends_on_goal): no padding.
    plain = trials[0]
    plain = RolloutBatch(**{**plain.__dict__, "alive_mask": None})
    s0 = lifetime_ppo.pool_stats([plain, plain])
    assert s0 == {"pool_rows": 6.0, "pool_len": 7.0, "pool_steps": 42.0,
                  "pool_padded_frac": 0.0}
    rec = lifetime_ppo.record(update=1, cum_env_steps=1, env_steps=1, arenas=2,
                              losses={}, lifetime_summary={}, walls={}, replay=None,
                              pool=s)
    assert rec["pool_padded_frac"] == s["pool_padded_frac"]
    assert f"pool rows=5 len={L} padded={s['pool_padded_frac']:.3f}" in (
        lifetime_ppo.format_line(rec))


# ---------------------------------------------------------------------------
# The GPU memory guard
# ---------------------------------------------------------------------------

class _Stage:
    def __init__(self, kind, sup=None):
        self.kind, self.sup = kind, sup


def _guard_cfg(hidden, nmb):
    from types import SimpleNamespace as NS
    return NS(agent=NS(hidden_size=hidden), ppo=NS(n_minibatches=nmb))


def test_gpu_memory_guard_refuses_a_device_below_the_measured_need():
    need = lifetime_ppo.gpu_need_mib
    assert need(2048, 2) == pytest.approx(66003 * 1.1)
    assert need(2048, 16) == pytest.approx(17055 * 1.1)
    assert need(512, 8) == pytest.approx(13781 * 1.1)
    assert need(512, 2) == need(2048, 2)                 # width 2048's bound
    assert need(2048, 1) is None and need(4096, 8) is None and need(64, 2) is None
    check = lifetime_ppo.check_gpu_memory
    ppo = [_Stage("lifetime")]
    gib = 1024.0
    with pytest.raises(lifetime_ppo.GPUMemoryError, match="needs 70.9 GiB.*has 40.0 GiB"):
        check(_guard_cfg(2048, 2), ppo, "cuda", total_mib=40 * gib)
    # An 80 GB card (torch reports about 79.2 GiB) takes every measured point.
    for nmb in (2, 4, 8, 16):
        line = check(_guard_cfg(2048, nmb), ppo, "cuda", total_mib=79.2 * gib)
        assert line.startswith("GPU memory guard: hidden 2048") and "has 79.2 GiB" in line
    # A 40 GB card is too small for 4 minibatches at 2048 (37.0 GiB plus the
    # margin), and large enough for 8.
    with pytest.raises(lifetime_ppo.GPUMemoryError, match="needs 40.7 GiB"):
        check(_guard_cfg(2048, 4), ppo, "cuda", total_mib=40 * gib)
    assert check(_guard_cfg(2048, 8), ppo, "cuda", total_mib=40 * gib)
    # Not applicable: on a CPU, at an unmeasured point, or with no PPO
    # lifetime stage (sup set, or another kind).
    assert check(_guard_cfg(2048, 2), ppo, "cpu", total_mib=1.0) is None
    assert check(_guard_cfg(64, 2), ppo, "cuda", total_mib=1.0) is None
    for stages in ([_Stage("lifetime", sup=1.0)], [_Stage("task")]):
        assert check(_guard_cfg(2048, 2), stages, "cuda", total_mib=1.0) is None


# ---------------------------------------------------------------------------
# The tuning grid
# ---------------------------------------------------------------------------

from analysis.paper_memory import ppo_grid  # noqa: E402
from analysis.paper_memory.stream import source_run_dir  # noqa: E402

# Agent-HaSH's seed-42 run (read only), whose PPO settings are the grid's
# center on four axes, and the encoder the grid's runs read.
AGENTHASH_RUN = source_run_dir(42) / "run.json"
E4 = Path(ppo_grid.load()["encoder"])
# The grid resolved at Agent-HaSH's lr, one of the lr probe's candidates,
# for the tests that need numbers on the lr axis.
LR = 1e-4


def _grid(lr=LR):
    return ppo_grid.resolve(ppo_grid.load(), lr)


def test_grid_loads_and_expands_one_knob_at_a_time():
    g = ppo_grid.load()
    cs = ppo_grid.configs(g)
    assert len(cs) == 11 and len({c["id"] for c in cs}) == 11
    assert cs[0]["id"] == "c00" and cs[0]["axis"] is None
    assert cs[0]["values"] == g["center"] == {
        "lr": "{lr_center}", "ent_coef": 0.005, "n_minibatches": 8, "epsilon": 0.1,
        "init_log_kappa": 1.85}
    for c in cs[1:]:
        diff = {k for k in g["center"] if c["values"][k] != g["center"][k]}
        assert diff == {c["axis"]}, c
    per_axis = {a["knob"]: {c["values"][a["knob"]] for c in cs if c["axis"] == a["knob"]}
                for a in g["axes"]}
    for a in g["axes"]:
        assert per_axis[a["knob"]] == {a["levels"][0], a["levels"][2]}
        assert a["reason"] and len(a["reason"]) > 100
        assert a["config"]
    for name, h in g["held"].items():
        assert h["reason"], name
    assert g["counts"]["configs"] == 11 and g["budget"]["env_steps"] == "16M"
    # Both arms are tuned, each up to 11 + one extension per axis + stage 2's.
    assert g["arms"] == ["noxi", "xi"]
    assert g["counts"]["extensions_per_arm_at_most"] == 5
    assert g["counts"]["trainings_per_arm_at_most"] == 17
    assert g["counts"]["trainings_at_most"] == 34
    assert g["counts"]["protocol_runs_at_most"] == 4 * 34
    assert g["counts"]["probe_runs"] == 2 * len(g["lr_probe"]["candidates"]) == 12
    assert g["counts"]["probe_updates_each"] == g["lr_probe"]["updates"] == 4
    assert g["lr_probe"]["judged_updates"] == [2, 3, 4]
    # Tuning at seed 44 on stream 44's tuning sets; the finals are 42 and 43.
    assert g["training_seeds"] == [44] and g["tuning_sets"]["stream"] == 44
    assert g["tuning_sets"]["protocol_seeds"] == [9001, 9002]
    assert g["tuning_sets"]["n_arenas"] == 10 and g["runs"]["final_seeds"] == [42, 43]
    assert g["contract_kind"] == {"tuning": "ictx-ppo-tune", "final": "ictx-ppo-train"}
    assert g["selection"]["order"] == list(ppo_grid.ORDER)
    assert "repeats its tuning run" not in g["seeds_reason"]
    assert "fresh run" in g["seeds_reason"]
    assert "overrides" in g["not_knobs"]["freeze_log_std"]
    reg = g["registration"]["before_results"]
    for job in ("31501621", "31501622", "31505352", "31542165", "31543270", "31551244"):
        assert job in reg
    assert "none scored on tuning or test sets" in reg
    probes = g["registration"]["probe_runs"]
    assert "pre-registered measurements" in probes and "no rule reads" in probes
    # The lr reason gives each arm's smoke: only xi stopped early at every update.
    lr_reason = next(a for a in g["axes"] if a["knob"] == "lr")["reason"]
    assert "every update stopped after its second minibatch" not in lr_reason
    assert "noxi" in lr_reason and "updates 2 to 5" in lr_reason


def test_the_lr_axis_resolves_on_the_ladder():
    g = ppo_grid.load()
    assert ppo_grid.has_placeholders(g)
    assert g["lr_probe"]["candidates"] == [1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4]
    assert ppo_grid.ladder_levels(1e-5) == {"lr_ext_low": 1e-6, "lr_low": 3e-6,
                                            "lr_center": 1e-5, "lr_high": 3e-5,
                                            "lr_ext_high": 1e-4}
    assert ppo_grid.ladder_levels(3e-4)["lr_ext_high"] == 3e-3
    assert ppo_grid.ladder_levels(1e-6)["lr_ext_low"] == 1e-7
    for c in g["lr_probe"]["candidates"]:
        r = ppo_grid.resolve(g, c)
        lr = next(a for a in r["axes"] if a["knob"] == "lr")
        lv = ppo_grid.ladder_levels(c)
        assert lr["levels"] == [lv["lr_low"], c, lv["lr_high"]] and lr["center"] == c
        assert lr["extend"] == {"low": lv["lr_ext_low"], "high": lv["lr_ext_high"]}
        assert r["center"]["lr"] == c and not ppo_grid.has_placeholders(r)
        assert r["configs"] == ppo_grid.ofat(r["axes"])
        assert ppo_grid.resolve(r, c) is r
    # The file itself is unchanged by resolving, and a resolved grid cannot
    # move to another center.
    assert ppo_grid.has_placeholders(g)
    with pytest.raises(ppo_grid.GridError, match="already resolved"):
        ppo_grid.resolve(ppo_grid.resolve(g, 1e-5), 3e-5)
    with pytest.raises(ppo_grid.GridError, match="candidates"):
        ppo_grid.resolve(g, 1e-3)
    with pytest.raises(ppo_grid.GridError, match="ladder"):
        ppo_grid.ladder_index(2e-5)
    # Without a center there are no run arguments.
    with pytest.raises(ppo_grid.GridError, match="placeholder"):
        ppo_grid.train_args(g, "c00", hidden=512, arm="xi", seed=44, save_dir="x")
    with pytest.raises(ppo_grid.GridError, match="lr center"):
        ppo_grid.runs(g, hidden=512)
    with pytest.raises(ppo_grid.GridError, match="lr center"):
        ppo_grid.tuning_plan(g, {})


@pytest.mark.skipif(not AGENTHASH_RUN.exists(), reason="Agent-HaSH's run.json is not here")
def test_grid_center_and_held_values_are_agenthash_s():
    run = json.loads(AGENTHASH_RUN.read_text())["config"]
    g = ppo_grid.load()
    c, h = g["center"], g["held"]
    # The lr center is the probe's; Agent-HaSH's is one of its candidates.
    assert c["lr"] == "{lr_center}" and run["ppo"]["lr"] in g["lr_probe"]["candidates"]
    assert c["ent_coef"] == run["ppo"]["ent_coef"]
    assert c["n_minibatches"] == run["ppo"]["n_minibatches"]
    assert c["epsilon"] == run["epsilon_explore"]
    assert c["init_log_kappa"] == run["agent"]["init_log_kappa"]
    for name, key in (("ppo_epochs", "ppo_epochs"), ("clip_coef", "clip_coef"),
                      ("vf_coef", "vf_coef"), ("max_grad_norm", "max_grad_norm"),
                      ("target_kl", "target_kl"), ("gamma", "gamma"),
                      ("gae_lambda", "gae_lambda")):
        assert h[name]["value"] == run["ppo"][key], name


def test_edge_rule_extensions():
    g = _grid()
    by_axis = {(c["axis"], c["values"].get(c["axis"])): c["id"] for c in g["configs"]}
    assert ppo_grid.extension(g, "c00") is None
    assert ppo_grid.extension(g, by_axis[("lr", 3e-5)])["values"]["lr"] == 1e-5
    assert ppo_grid.extension(g, by_axis[("lr", 3e-4)])["values"]["lr"] == 1e-3
    assert ppo_grid.extension(g, by_axis[("n_minibatches", 4)])["values"]["n_minibatches"] == 2
    assert ppo_grid.extension(g, by_axis[("n_minibatches", 16)]) is None
    assert ppo_grid.extension(g, by_axis[("epsilon", 0.0)]) is None
    assert ppo_grid.extension(g, by_axis[("epsilon", 0.3)])["values"]["epsilon"] == 0.5
    assert ppo_grid.extension(g, by_axis[("init_log_kappa", 2.45)]) is None
    ext = ppo_grid.extension(g, by_axis[("init_log_kappa", 1.25)])
    assert ext["values"] == dict(g["center"], init_log_kappa=0.65)
    # At another lr center the lr axis's extensions move with it.
    g5 = _grid(1e-5)
    assert ppo_grid.extension(g5, "c01")["values"]["lr"] == 1e-6
    assert ppo_grid.extension(g5, "c02")["values"]["lr"] == 1e-4


def test_grid_refuses_a_file_whose_parts_disagree(tmp_path):
    g = json.loads(ppo_grid.GRID_PATH.read_text())
    p = tmp_path / "bad.json"

    def refused(bad, match):
        p.write_text(json.dumps(bad))
        with pytest.raises(ppo_grid.GridError, match=match):
            ppo_grid.load(p)
    bad = copy.deepcopy(g)
    bad["configs"][3]["values"]["lr"] = 5e-4
    refused(bad, "one-at-a-time")
    bad = copy.deepcopy(g)
    bad["base_args"] += ["--lr", "1e-3"]
    refused(bad, "also in base_args")
    for key, value, match in (("stage_2", dict(g["stage_2"], id="c03x"), "stage 2"),
                              ("arms", ["xi", "xi-aided"], "arms"),
                              ("contract_kind", "ictx-ppo-train", "contract_kind"),
                              ("training_seeds", [42], "overlap"),
                              ("tuning_sets", dict(g["tuning_sets"], stream=42), "stream"),
                              ("selection", dict(g["selection"], order=["acc", "p", "pin"]),
                               "order"),
                              ("lr_probe", dict(g["lr_probe"], candidates=[1e-5, 2e-5]),
                               "ladder"),
                              ("lr_probe", dict(g["lr_probe"], candidates=[1e-5, 1e-6]),
                               "increasing"),
                              ("lr_probe", dict(g["lr_probe"], judged_updates=[2, 5]),
                               "judged_updates"),
                              ("lr_probe", dict(g["lr_probe"], judged_updates=[]),
                               "judged_updates"),
                              ("lr_probe", dict(g["lr_probe"],
                                                schedule="lifetime:2,envs=10,k=10"),
                               "schedule"),
                              ("lr_probe", dict(g["lr_probe"], dir=""), "dir")):
        bad = copy.deepcopy(g)
        bad[key] = value
        refused(bad, match)
    bad = copy.deepcopy(g)
    bad["axes"][0]["levels"] = [3e-5, 1e-4, 3e-4]
    refused(bad, "placeholders")
    bad = copy.deepcopy(g)
    del bad["axes"][2]["config"]
    refused(bad, "config key")


def _validated_cfg(args, monkeypatch):
    """train_navigate's parsing and validator on ``args``, without training:
    the TrainConfig a run with these flags would start with."""
    import hopfield_nav.train_navigate as tn
    got = {}

    def _capture(cfg, stages, **kw):
        got["cfg"], got["stages"] = cfg, stages

    for k in list(os.environ):
        if k.startswith("SLURM_"):
            monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(tn, "train_navigate", _capture)
    monkeypatch.setattr(sys, "argv", ["train_navigate", *args])
    tn.main()
    return got["cfg"], got["stages"]


@pytest.mark.skipif(not E4.exists(), reason="E4 is not here")
@pytest.mark.parametrize("arm", ["xi", "noxi"])
def test_grid_arguments_pass_the_validator_and_set_every_knob(arm, monkeypatch, tmp_path):
    g = _grid(1e-5)
    for c in g["configs"]:
        args = ppo_grid.train_args(g, c["id"], hidden=512, arm=arm, seed=44,
                                   save_dir=str(tmp_path / c["id"]))
        cfg, stages = _validated_cfg(args, monkeypatch)
        v = c["values"]
        assert cfg.ppo.lr == v["lr"] and cfg.ppo.ent_coef == v["ent_coef"]
        assert cfg.ppo.n_minibatches == v["n_minibatches"]
        assert cfg.epsilon_explore == v["epsilon"]
        assert cfg.agent.init_log_kappa == v["init_log_kappa"]
        assert (cfg.ppo.ppo_epochs, cfg.ppo.clip_coef, cfg.ppo.vf_coef,
                cfg.ppo.target_kl, cfg.ppo.max_grad_norm) == (10, 0.15, 0.5, 0.1, 1.0)
        assert (cfg.ppo.gamma, cfg.ppo.gae_lambda) == (0.99, 0.95)
        assert cfg.epsilon_anneal_updates == 50
        assert [st.kind for st in stages] == ["lifetime"] and stages[0].sup is None
        assert stages[0].k == 10 and stages[0].envs == 10
        assert cfg.training_mode == "ppo" and cfg.agent.memory_backend == "none"
        assert cfg.stop_at_env_steps == 16_000_000
        assert cfg.ckpt_step_targets == [n * 10 ** 6 for n in (1, 2, 4, 8, 16, 32, 64, 128, 160)]
        assert cfg.agent.input_encoded_state == (arm == "xi")
        assert cfg.agent.encoded_state_unit_var == (arm == "xi")
        assert cfg.ppo.adv_norm_real_steps is True
        assert cfg.seed == 44
        # Each axis's config key reads its value back from the config.
        from analysis.paper_memory import store
        flat = store._flatten(cfg)
        assert {a["knob"]: flat[a["config"]] for a in g["axes"]} == v
    final = ppo_grid.train_args(g, "c00", hidden=2048, arm=arm, seed=43,
                                save_dir=str(tmp_path / "final"), tuning=False)
    cfg, _ = _validated_cfg(final, monkeypatch)
    assert cfg.stop_at_env_steps is None and cfg.agent.hidden_size == 2048 and cfg.seed == 43
    # The arm normalises advantages over real steps, in tuning and final
    # runs alike; without the flag train_navigate keeps the whole pool.
    assert cfg.ppo.adv_norm_real_steps is True
    cfg, _ = _validated_cfg([a for a in final if a != "--adv_norm_real_steps"], monkeypatch)
    assert cfg.ppo.adv_norm_real_steps is False


def test_the_budget_must_be_a_step_target(monkeypatch, tmp_path):
    if not E4.exists():
        pytest.skip("E4 is not here")
    g = _grid()
    args = ppo_grid.train_args(g, "c00", hidden=512, arm="xi", seed=44,
                               save_dir=str(tmp_path / "x"))
    args[args.index("--stop_at_env_steps") + 1] = "12M"
    with pytest.raises(SystemExit) as e:
        _validated_cfg(args, monkeypatch)
    assert e.value.code == 2


def test_the_grid_s_arms_are_arms_of_the_ppo_kinds():
    from analysis.paper_memory import contract
    g = ppo_grid.load()
    kinds = contract.load()["kinds"]
    for stage, kind in g["contract_kind"].items():
        assert set(g["arm_args"]) <= set(kinds[kind]["arms"]), (stage, kind)
    assert kinds[g["contract_kind"]["tuning"]].get("tuning") is True
    assert set(g["arms"]) <= set(g["arm_args"])


@pytest.mark.skipif(not E4.exists(), reason="E4 is not here")
def test_train_navigate_runs_the_gpu_guard_before_it_claims_the_run(monkeypatch, tmp_path):
    """train_navigate asks the GPU memory guard first: a refusal stops the
    run before it claims a store run or loads the encoder."""
    import hopfield_nav.train_navigate as tn
    g = _grid()
    argv = ppo_grid.train_args(g, "c05", hidden=2048, arm="xi", seed=44,
                               save_dir=str(tmp_path / "s"))
    cfg, stages = tn.build_run(argv)[:2]
    seen = []

    def guard(c, st, device):
        seen.append((c.agent.hidden_size, c.ppo.n_minibatches,
                     lifetime_ppo.is_ppo_lifetime(st)))
        raise lifetime_ppo.GPUMemoryError("refused")

    def boom(*a, **k):
        raise AssertionError("reached past the guard")
    monkeypatch.setattr(lifetime_ppo, "check_gpu_memory", guard)
    monkeypatch.setattr(tn, "_pm_run", boom)
    monkeypatch.setattr(tn, "load_encoder", boom)
    with pytest.raises(lifetime_ppo.GPUMemoryError, match="refused"):
        tn.train_navigate(cfg, stages)
    assert seen == [(2048, 4, True)]


# ---------------------------------------------------------------------------
# The lr probe
# ---------------------------------------------------------------------------

def test_probe_runs_are_four_update_measurements_at_each_candidate(tmp_path, monkeypatch):
    g = ppo_grid.load()
    runs = ppo_grid.probe_runs(g, hidden=2048, arm="noxi", save_root=tmp_path)
    assert [r["lr"] for r in runs] == g["lr_probe"]["candidates"]
    tune = ppo_grid.runs(g, hidden=2048, lr_center=1e-5, arms=["noxi"], configs=["c00"])[0]
    for r in runs:
        a = r["argv"]
        assert r["seed"] == 44 and a[a.index("--seed") + 1] == "44"
        assert a[a.index("--arena_stream") + 1] == str(ppo_grid.stream_for(g, 44))
        assert a[a.index("--schedule") + 1] == "lifetime:4,envs=10,k=10"
        assert a[a.index("--lr") + 1] == repr(r["lr"])
        assert a[a.index("--save_dir") + 1] == r["save_dir"]
        assert r["save_dir"] == str(tmp_path / f"gru2048_noxi_lr{r['lr']:g}")
        assert "--pm_run_dir" not in a and "--stop_at_env_steps" not in a
        assert a[a.index("--hidden_size") + 1] == "2048"
        # Everything else is the tuning run's at the center.
        t = tune["argv"][:-2]
        t = t[:t.index("--stop_at_env_steps")]
        for flag in ("--schedule", "--lr", "--save_dir"):
            i, j = a.index(flag), t.index(flag)
            a, t = a[:i] + a[i + 2:], t[:j] + t[j + 2:]
        assert a == t
    assert len({r["save_dir"] for r in runs}) == len(runs)
    # By default the records go to the grid's probe directory in the store.
    monkeypatch.setenv("PM_ROOT", str(tmp_path / "pm"))
    d = ppo_grid.probe_dir(g)
    assert d == tmp_path / "pm" / "probes" / "ictx_ppo_grid_v1" / "lr"
    assert {Path(r["save_dir"]).parent for r in ppo_grid.probe_runs(g, hidden=512,
                                                                     arm="xi")} == {d}


def _probe_recs(lr, steps, rows=16):
    """A probe run's records at candidate ``lr``, one update per entry of
    ``steps`` (its grad_steps), every one judgeable."""
    return [{"update": u + 1, "grad_steps": float(s), "pool_rows": float(rows),
             "epochs_run": 1.0, "approx_kl": 0.5, "lr": lr, "nonfinite_steps": 0.0,
             "replay_dlogp_max": 1e-6} for u, s in enumerate(steps)]


def _probe(steps_by_lr, rows=16):
    return {lr: _probe_recs(lr, s, rows) for lr, s in steps_by_lr.items()}


def test_probe_center_is_the_largest_candidate_with_a_full_epoch_in_updates_2_to_4():
    g = ppo_grid.load()
    # 16 rows in 8 minibatches: 8 steps an epoch. 8 passes (the stop fired
    # on the epoch's last minibatch, which is still applied); 7 fails.
    # Update 1 is not judged, so 1e-5 and 3e-6 pass.
    steps = {1e-6: [80, 80, 80, 80], 3e-6: [3, 80, 41, 80], 1e-5: [2, 8, 12, 8],
             3e-5: [80, 16, 7, 80], 1e-4: [2, 2, 2, 2], 3e-4: [1, 1, 1, 1]}
    res = ppo_grid.probe_center(g, _probe(steps))
    assert res["center"] == 1e-5 and not res["needs_person"]
    assert [t["passed"] for t in res["table"]] == [True, True, True, False, False, False]
    assert res["levels"] == ppo_grid.ladder_levels(1e-5)
    u = res["table"][2]["updates"]
    assert [x["judged"] for x in u] == [False, True, True, True]
    assert u[0]["steps_per_epoch"] == 8 and not u[0]["full_epoch"]
    # A fifth update is not read.
    steps[3e-5] = [80, 16, 9, 8, 1]
    assert ppo_grid.probe_center(g, _probe(steps))["center"] == 3e-5
    # The pool's size sets the epoch. 10 rows in 8 minibatches: minibatches
    # of 1 row, 10 steps an epoch.
    recs = _probe(steps)
    recs[1e-4] = _probe_recs(1e-4, [1, 10, 9, 10], rows=10)
    assert ppo_grid.probe_center(g, recs)["center"] == 3e-5
    recs[1e-4] = _probe_recs(1e-4, [1, 10, 10, 10], rows=10)
    assert ppo_grid.probe_center(g, recs)["center"] == 1e-4
    assert ppo_grid.steps_per_epoch(16, 2) == 2 and ppo_grid.steps_per_epoch(16, 16) == 16
    # Every candidate needs all 4 updates.
    with pytest.raises(ppo_grid.GridError, match="no probe records"):
        ppo_grid.probe_center(g, {1e-5: _probe_recs(1e-5, [8] * 4)})
    with pytest.raises(ppo_grid.GridError, match=r"updates \[4\] are not recorded"):
        ppo_grid.probe_center(g, {**recs, 3e-4: _probe_recs(3e-4, [8, 8, 8])})


def test_a_probe_with_no_center_goes_to_a_person():
    g = ppo_grid.load()
    cands = g["lr_probe"]["candidates"]
    none = _probe({lr: [80, 1, 1, 1] for lr in cands})
    res = ppo_grid.probe_center(g, none)
    assert res["center"] is None and res["levels"] is None and res["needs_person"]
    assert res["reason"].startswith("no candidate passed") and "person" in res["reason"]
    # Only the smallest candidate passing goes to a person too.
    only = {**none, 1e-6: _probe_recs(1e-6, [80, 80, 80, 80])}
    res = ppo_grid.probe_center(g, only)
    assert res["center"] is None and res["needs_person"]
    assert res["reason"].startswith("only the smallest candidate, 1e-06, passed")
    # The next one up is a center.
    only[3e-6] = _probe_recs(3e-6, [80, 8, 8, 8])
    res = ppo_grid.probe_center(g, only)
    assert res["center"] == 3e-6 and not res["needs_person"]


@pytest.mark.parametrize("field, value, match", [
    ("lr", 3e-5, "it ran at lr 3e-05, not its candidate 1e-05"),
    ("nonfinite_steps", 1.0, "1 nonfinite steps"),
    ("replay_dlogp_max", 2e-3, "replay_dlogp_max 0.002 is above 0.001"),
    ("replay_dlogp_max", float("nan"), "replay_dlogp_max nan"),
    ("nonfinite_steps", None, "no nonfinite_steps in the record"),
])
def test_probe_center_refuses_a_record_it_cannot_judge(field, value, match):
    """Update 1 is not judged but its record is checked like the rest."""
    g = ppo_grid.load()
    recs = _probe({lr: [8, 8, 8, 8] for lr in g["lr_probe"]["candidates"]})
    r = recs[1e-5][0]
    if value is None:
        del r[field]
    else:
        r[field] = value
    with pytest.raises(ppo_grid.GridError,
                       match=rf"cannot be judged: lr 1e-05 update 1: {match}"):
        ppo_grid.probe_center(g, recs)


def test_probe_cli_prints_the_runs_and_reads_the_center(tmp_path, capsys):
    g = ppo_grid.load()
    assert ppo_grid._main(["--probe", "--hidden", "512", "--arm", "xi",
                           "--save_root", str(tmp_path)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 6 and all("--schedule lifetime:4,envs=10,k=10" in x for x in lines)

    def write(steps):
        for r in ppo_grid.probe_runs(g, hidden=512, arm="xi", save_root=tmp_path):
            path = Path(r["save_dir"]) / lifetime_ppo.RECORD_NAME
            if path.exists():
                path.unlink()
            for rec in _probe_recs(r["lr"], steps[r["lr"]]):
                lifetime_ppo.append(r["save_dir"], rec)
    center = ["--probe_center", "--hidden", "512", "--arm", "xi", "--save_root", str(tmp_path)]
    write({1e-6: [80] * 4, 3e-6: [2, 8, 8, 8], 1e-5: [8, 8, 2, 8], 3e-5: [2] * 4,
           1e-4: [2] * 4, 3e-4: [1] * 4})
    assert ppo_grid._main(center) == 0
    out = capsys.readouterr().out
    assert "xi center 3e-06" in out
    assert "xi lr=3e-06 pass (u1* 2/8, u2 8/8, u3 8/8, u4 8/8)" in out
    assert "xi lr=1e-05 fail (u1* 8/8, u2 8/8, u3 2/8, u4 8/8)" in out
    # No center: the command says so and exits 1.
    write({lr: [80, 1, 1, 1] for lr in g["lr_probe"]["candidates"]})
    assert ppo_grid._main(center) == 1
    out = capsys.readouterr().out
    assert "xi NO CENTER: no candidate passed" in out and "xi center" not in out


# ---------------------------------------------------------------------------
# Runs, kinds and the contract
# ---------------------------------------------------------------------------

def _stage2_configs(g):
    """An extension and a stage 2 configuration, as tuning_plan makes them,
    on ``g`` resolved at lr 1e-4."""
    ext = ppo_grid.extension(g, "c02")
    cmb = {"id": g["stage_2"]["id"], "axis": None, "stage": 2,
           "values": dict(g["center"], lr=3e-4, ent_coef=0.02)}
    return ext, cmb


def test_runs_name_every_tuning_and_final_training():
    """Each run's id is a T4 ictx training of its arm and seed, distinct from
    every other; tuning ids name the configuration and seed 44, final ids
    do not name a configuration and are seeds 42 and 43; no model part ends
    in another's name or in the main arm's (store._ends_in), so no id can be
    read as a method test of another training. Tuning runs are planned
    under ictx-ppo-tune, final runs under ictx-ppo-train. Each run saves to
    its run directory's ckpts and passes --pm_run_dir."""
    from analysis.paper_memory import paths, store
    raw = ppo_grid.load()
    g = _grid()
    ext, cmb = _stage2_configs(g)
    tun = ppo_grid.runs(g, hidden=512, configs=g["configs"] + [ext, cmb])
    assert tun == ppo_grid.runs(raw, hidden=512, lr_center=LR, configs=g["configs"] + [ext, cmb])
    sel = {"noxi": "c00", "xi": cmb}
    fin = ppo_grid.runs(raw, hidden=512, stage="final", selected=sel, lr_center=LR)
    assert len(tun) == 2 * 13 and len(fin) == 4
    ids = [r["run_id"] for r in tun + fin]
    assert len(set(ids)) == len(ids)
    for r in tun + fin:
        rid = store.validate_run_id(r["run_id"], "training")
        assert (rid.thread, store.model_family(rid.model)) == ("T4", "ictx")
        assert (rid.arm, rid.seed) == (r["arm"], r["seed"])
        assert r["kind"] == ("ictx-ppo-tune" if r in tun else "ictx-ppo-train")
        assert r["seed"] in ((44,) if r in tun else (42, 43))
        assert r["lr_center"] == LR
        a = r["argv"]
        assert a[-2:] == ["--pm_run_dir", str(paths.run_dir(r["run_id"]))]
        assert a[a.index("--save_dir") + 1] == str(paths.run_dir(r["run_id"]) / "ckpts")
        assert ("--stop_at_env_steps" in a) == (r in tun)
        assert a[a.index("--seed") + 1] == str(r["seed"])
        assert a[a.index("--arena_stream") + 1] == str(ppo_grid.stream_for(g, r["seed"]))
        assert a[a.index("--hidden_size") + 1] == "512"
        assert ppo_grid.knob_args(g, r["values"]) == a[a.index("--lr"):a.index("--lr") + 10]
    assert {r["run_id"] for r in fin} == {f"T4-ictx-gru512-ppo-{arm}-s{s}"
                                          for arm in ("noxi", "xi") for s in (42, 43)}
    assert "T4-ictx-gru512-ppo-c02x-xi-s44" in ids and "T4-ictx-gru512-ppo-cmb-noxi-s44" in ids
    assert all(r["values"] == cmb["values"] for r in fin if r["arm"] == "xi")
    models = {store.parse_run_id(i).model for i in ids} | {"ictx-gru512"}
    for i in ids:
        rid = store.parse_run_id(i)
        for other in models - {rid.model}:
            assert not store._ends_in(rid, store._name_after_family(other)), (i, other)
    with pytest.raises(ppo_grid.GridError, match="selected configuration"):
        ppo_grid.runs(g, hidden=512, stage="final", selected={"xi": "c00"})
    # Each arm takes its own lr center.
    per_arm = ppo_grid.runs(raw, hidden=512, lr_center={"noxi": 1e-5, "xi": 3e-6},
                            configs=["c00", "c02"])
    assert [(r["arm"], r["config"], r["values"]["lr"]) for r in per_arm] == [
        ("noxi", "c00", 1e-5), ("noxi", "c02", 3e-5), ("xi", "c00", 3e-6), ("xi", "c02", 1e-5)]
    with pytest.raises(ppo_grid.GridError, match="no lr center for arm xi"):
        ppo_grid.runs(raw, hidden=512, lr_center={"noxi": 1e-5})
    # The tuning protocol runs read the budget's checkpoint on the tuning sets.
    pids = ppo_grid.tuning_protocol_ids(g, tun[0]["run_id"])
    assert len(pids) == 4
    for pid in pids:
        rid = store.validate_run_id(pid, "protocol")
        assert rid.training_id == tun[0]["run_id"] and rid.n_arenas == 10
        assert rid.seed == 44
        assert store.checkpoint_file(rid.checkpoint, rid.thread) == g["budget"]["checkpoint"]
    assert {(store.parse_run_id(x).schedule, store.parse_run_id(x).protocol_seed)
            for x in pids} == {(100, 9001), (100, 9002), (200, 9001), (200, 9002)}


@pytest.mark.parametrize("hidden", [512, 2048])
def test_every_run_id_names_its_own_ppo_kind_to_the_store(hidden):
    """B4/B5 round 13: the store ties a PPO training's model part to its kind
    (store.KIND_MODEL_PARTS). Every id the grid can train, each candidate
    id of the tuning (extensions and cmb included) and each final id,
    passes the store's check under its own kind and fails under the other
    PPO kind and under a non-PPO kind."""
    from analysis.paper_memory import store
    g = _grid()
    kinds = g["contract_kind"]
    ids = {}
    for arm in g["arms"]:
        for cid in ppo_grid.candidate_ids(g):
            ids[ppo_grid.run_id(g, hidden=hidden, arm=arm, seed=44, config_id=cid)] = "tuning"
        for seed in g["runs"]["final_seeds"]:
            ids[ppo_grid.run_id(g, hidden=hidden, arm=arm, seed=seed)] = "final"
    assert len(ids) == 2 * (len(ppo_grid.candidate_ids(g)) + 2)
    for i, stage in ids.items():
        rid = store.validate_run_id(i, "training")
        other = kinds["final" if stage == "tuning" else "tuning"]
        assert store._kind_id_problems(rid, kinds[stage]) == [], i
        assert store._paper_problems(rid, kinds[stage]) == [], i
        assert store._kind_id_problems(rid, other), (i, other)
        assert store._kind_id_problems(rid, "ictx-train"), i


def _every_run(hidden, arm):
    g = _grid()
    ext, cmb = _stage2_configs(g)
    tun = ppo_grid.runs(g, hidden=hidden, arms=[arm], configs=g["configs"] + [ext, cmb])
    fin = ppo_grid.runs(g, hidden=hidden, arms=[arm], stage="final", selected={arm: cmb})
    assert len(tun) == 13 and len(fin) == 2
    return tun, fin


@pytest.mark.skipif(not E4.exists(), reason="E4 is not here")
@pytest.mark.parametrize("hidden", [512, 2048])
@pytest.mark.parametrize("arm", ["xi", "noxi"])
def test_every_final_run_passes_the_ictx_ppo_train_check(hidden, arm):
    """Both final runs, at both sizes and both arms, as ppo_grid.runs gives
    them: the config train_navigate builds from the arguments passes the
    installed contract's check() under ictx-ppo-train, for its id's model.
    The stream path is the store's for the seed (paths.root(), PM_ROOT in
    tests), as the contract requires."""
    from analysis.paper_memory import contract
    _, fin = _every_run(hidden, arm)
    for r in fin:
        assert r["kind"] == "ictx-ppo-train"
        assert r["argv"].count("--adv_norm_real_steps") == 1, r["run_id"]
        assert ppo_grid.check_run(r) == contract.sha256(), r["run_id"]


@pytest.mark.skipif(not E4.exists(), reason="E4 is not here")
@pytest.mark.parametrize("hidden", [512, 2048])
@pytest.mark.parametrize("arm", ["xi", "noxi"])
def test_every_tuning_run_passes_the_ictx_ppo_tune_check(hidden, arm):
    """Every tuning run (the eleven, an extension, a stage 2 configuration)
    passes the installed contract's check() under ictx-ppo-tune (B4/B5
    round 12's kind). A tuning run fails ictx-ppo-train, whose runs have no
    budget, and a final run fails ictx-ppo-tune."""
    from analysis.paper_memory import contract
    tun, fin = _every_run(hidden, arm)
    for r in tun:
        assert r["kind"] == "ictx-ppo-tune"
        assert r["argv"].count("--adv_norm_real_steps") == 1, r["run_id"]
        assert ppo_grid.check_run(r) == contract.sha256(), r["run_id"]
    for r, other in ((tun[0], "ictx-ppo-train"), (fin[0], "ictx-ppo-tune")):
        with pytest.raises(contract.ContractError, match="stop_at_env_steps"):
            ppo_grid.check_run(dict(r, kind=other))


# ---------------------------------------------------------------------------
# Scores, the selection rule, the edge rule and stage 2
# ---------------------------------------------------------------------------

def _values(g, cid, cmb=None):
    if cid == g["stage_2"]["id"]:
        return cmb
    if cid.endswith("x"):
        return ppo_grid.extension(g, cid[:-1])["values"]
    return ppo_grid.config(g, cid)["values"]


def _scores(g=None, cmb_values=None, **kw):
    """Scores by id: each value an (acc, p, svn, pin) tuple, with the
    values of the configuration the id names in ``g`` (stage 2's: ``cmb_values``)."""
    return {i: {"acc": a, "p": p, "svn": s, "pin": pin,
                "values": _values(g, i, cmb_values) if g is not None else {}}
            for i, (a, p, s, pin) in kw.items()}


def test_the_selection_rule():
    g = _grid()
    sel = ppo_grid.select
    assert sel(g, _scores(c00=(0.5, 0.5, 0.5, 0.1), c01=(0.6, 0.1, 0.0, 0.9))) == "c01"
    # Within 0.02 of the best ACC (the margin itself included), P decides.
    assert sel(g, _scores(c00=(0.80, 0.5, 0.5, 0.1), c01=(0.82, 0.4, 0.9, 0.0))) == "c00"
    assert sel(g, _scores(c00=(0.79, 0.9, 0.5, 0.1), c01=(0.82, 0.4, 0.5, 0.0))) == "c01"
    # Within 0.02 of the best P, svn (the held-out mean of success_vs_n)
    # decides when it is more than 0.02 apart, before wall pinning.
    assert sel(g, _scores(c00=(0.8, 0.50, 0.40, 0.0), c03=(0.8, 0.51, 0.43, 0.9))) == "c03"
    assert sel(g, _scores(c00=(0.8, 0.51, 0.43, 0.9), c03=(0.8, 0.50, 0.40, 0.0))) == "c00"
    # A near tie in svn (the margin itself included): the lower pinned
    # share decides, compared exactly.
    assert sel(g, _scores(c00=(0.8, 0.50, 0.40, 0.0), c03=(0.8, 0.51, 0.41, 0.9))) == "c00"
    assert sel(g, _scores(c00=(0.8, 0.51, 0.42, 0.3), c03=(0.8, 0.50, 0.40, 0.2))) == "c03"
    assert sel(g, _scores(c00=(0.8, 0.5, 0.4, 0.2), c03=(0.8, 0.5, 0.4, 0.2 - 1e-6))) == "c03"
    # Then the lowest pin, then the center, then the lowest id as a string.
    assert sel(g, _scores(c00=(0.8, 0.5, 0.4, 0.2), c03=(0.8, 0.51, 0.4, 0.1))) == "c03"
    assert sel(g, _scores(c00=(0.8, 0.5, 0.4, 0.1), c03=(0.8, 0.5, 0.4, 0.1))) == "c00"
    assert sel(g, _scores(c02x=(0.8, 0.5, 0.4, 0.1), cmb=(0.8, 0.5, 0.4, 0.1),
                          c02=(0.8, 0.5, 0.4, 0.1))) == "c02"
    assert sel(g, _scores(c02x=(0.8, 0.5, 0.4, 0.1), cmb=(0.8, 0.5, 0.4, 0.1))) == "c02x"
    # Restricted to ids; missing or non-finite scores are refused.
    assert sel(g, _scores(c00=(0.5, 0.5, 0.5, 0.1), c01=(0.9, 0.9, 0.9, 0.0)), ["c00"]) == "c00"
    with pytest.raises(ppo_grid.GridError, match="no score"):
        sel(g, _scores(c00=(0.5, 0.5, 0.5, 0.1)), ["c00", "c01"])
    for bad in ((float("nan"), 0.5, 0.5, 0.1), (0.5, 0.5, None, 0.1)):
        with pytest.raises(ppo_grid.GridError, match="finite"):
            sel(g, _scores(c00=bad))


def test_training_scores_are_means_over_the_last_tenth_of_updates():
    g = ppo_grid.load()
    recs = [{"update": u, "pin_step_frac": u / 100} for u in range(20, 0, -1)]
    assert ppo_grid.pin_score(recs) == pytest.approx((0.19 + 0.20) / 2)
    assert ppo_grid.pin_score(recs[:5]) == pytest.approx(0.20)    # at least one
    # Training gives the pin only: the third criterion is held out.
    assert ppo_grid.training_scores(g, recs) == pytest.approx({"pin": (0.19 + 0.20) / 2})
    # 30 updates: the last 3, not 4 (0.1 * 30 is 3.0000000000000004).
    r30 = [{"update": u, "pin_step_frac": float(u)} for u in range(1, 31)]
    assert ppo_grid.pin_score(r30) == pytest.approx(29.0)
    with pytest.raises(ppo_grid.GridError):
        ppo_grid.pin_score([])


def _budget_recs(updates, step=1_000_000):
    """Training records whose update u has run u * ``step`` env steps."""
    return [{"update": u, "cum_env_steps": u * step, "pin_step_frac": u / 100}
            for u in updates]


def test_budget_records_are_one_run_from_update_1_to_the_first_past_16m():
    g = ppo_grid.load()
    ok = ppo_grid.budget_record_problems
    assert ok(g, _budget_recs(range(1, 17))) == []            # 16M exactly at update 16
    assert ok(g, _budget_recs(range(1, 6), step=3_300_000)) == []
    assert ok(g, []) == ["no records"]
    (msg,) = ok(g, _budget_recs(range(1, 16)))
    assert "the last update reaches 15000000 env steps, under the budget 16000000" in msg
    (msg,) = ok(g, _budget_recs(range(1, 18)))
    assert "the update before the last already reached 16000000" in msg
    (msg,) = ok(g, _budget_recs([2, *range(3, 17)]))
    assert "do not run contiguously from 1" in msg
    (msg,) = ok(g, _budget_recs([1, 2, 4, *range(5, 17)]))
    assert "do not run contiguously from 1" in msg


def _stage1(g, **override):
    """Stage 1 scores: every configuration at (0.5, 0.5, 0.5, 0.1), but the
    ones given."""
    base = {f"c{i:02d}": (0.5, 0.5, 0.5, 0.1) for i in range(11)}
    base.update(override)
    return _scores(g, **base)


def test_tuning_plan_runs_stage_1_the_extension_and_stage_2():
    g = _grid()
    plan = ppo_grid.tuning_plan
    assert [c["id"] for c in plan(g, {})["run"]] == [f"c{i:02d}" for i in range(11)]
    assert plan(g, _scores(g, c00=(0.5, 0.5, 0.5, 0.1)))["selected"] is None
    # c02 (lr 3e-4, an edge) wins: its axis extends to 1e-3 first.
    s = _stage1(g, c02=(0.7, 0.5, 0.5, 0.1), c04=(0.6, 0.5, 0.5, 0.1))
    p1 = plan(g, s)
    assert [c["id"] for c in p1["run"]] == ["c02x"]
    assert p1["run"][0]["values"] == dict(g["center"], lr=1e-3)
    # The extension loses; stage 2 combines lr 3e-4 with ent_coef 0.02 (c04
    # beat the center on its axis), a configuration not yet run.
    s.update(_scores(g, c02x=(0.3, 0.5, 0.5, 0.1)))
    p2 = plan(g, s)
    assert p2["stage_1"]["id"] == "c02" and [e["id"] for e in p2["extensions"]] == ["c02x"]
    assert [c["id"] for c in p2["run"]] == ["cmb"]
    cmb = p2["run"][0]["values"]
    assert cmb == dict(g["center"], lr=3e-4, ent_coef=0.02)
    assert p2["run"][0]["winners"] == {"lr": "c02", "ent_coef": "c04", "n_minibatches": "c00",
                                       "epsilon": "c00", "init_log_kappa": "c00"}
    # Stage 2 picks between cmb and the one-axis selection, and stops.
    s.update(_scores(g, cmb, cmb=(0.75, 0.5, 0.5, 0.1)))
    p3 = plan(g, s)
    assert p3["run"] == [] and p3["selected"]["id"] == "cmb"
    s.update(_scores(g, cmb, cmb=(0.71, 0.5, 0.5, 0.1)))     # tied all the way: lower id
    assert plan(g, s)["selected"]["id"] == "c02"
    # Another arm where the extension wins: it is the axis's winner, in
    # stage 1 and stage 2.
    s = _stage1(g, c02=(0.7, 0.5, 0.5, 0.1), c04=(0.6, 0.5, 0.5, 0.1))
    s.update(_scores(g, c02x=(0.9, 0.5, 0.5, 0.1)))
    p4 = plan(g, s)
    assert p4["stage_1"]["id"] == "c02x"
    assert p4["combined"]["values"] == dict(g["center"], lr=1e-3, ent_coef=0.02)
    assert [c["id"] for c in p4["run"]] == ["cmb"]       # those values are new


def test_the_edge_rule_extends_each_axis_once_the_reviewer_s_case():
    """c05 (4 minibatches, an edge) is selected and extended; c05x scores
    0.815, which puts c05 out of the ACC margin, and the reselection moves
    to c02, the lr axis's high edge, which is not yet extended, so lr is
    extended too. Back on c02, its axis already extended, the rule ends."""
    g = _grid()
    plan = ppo_grid.tuning_plan
    s = _stage1(g, c02=(0.80, 0.55, 0.5, 0.1), c05=(0.794, 0.60, 0.5, 0.1))
    p = plan(g, s)
    assert [c["id"] for c in p["run"]] == ["c05x"]
    assert p["run"][0]["values"] == dict(g["center"], n_minibatches=2)
    s.update(_scores(g, c05x=(0.815, 0.50, 0.5, 0.1)))
    p = plan(g, s)
    assert [e["id"] for e in p["extensions"]] == ["c05x", "c02x"]
    assert [c["id"] for c in p["run"]] == ["c02x"]
    assert p["run"][0]["values"] == dict(g["center"], lr=1e-3)
    s.update(_scores(g, c02x=(0.70, 0.5, 0.5, 0.1)))
    p = plan(g, s)
    assert p["stage_1"]["id"] == "c02" and len(p["extensions"]) == 2
    assert p["at_unextended_edge"] is False            # c02's own edge ran, as c02x
    # Stage 2: lr's winner is c02, the minibatch axis's is its extension.
    assert [c["id"] for c in p["run"]] == ["cmb"]
    assert p["combined"]["winners"]["lr"] == "c02"
    assert p["combined"]["winners"]["n_minibatches"] == "c05x"
    assert p["run"][0]["values"] == dict(g["center"], lr=3e-4, n_minibatches=2)


def test_the_edge_rule_extends_an_axis_once_not_each_edge():
    """c02 (lr 3e-4, the high edge) is selected and extended; c02x scores
    0.815, which puts c02 out of the ACC margin, and the reselection moves
    to c01, the same axis's low edge. The axis is extended, so the rule
    ends there: no c01x (tracking edges instead of axes would run it). The
    plan says the selection sits at an edge that was never extended."""
    g = _grid()
    plan = ppo_grid.tuning_plan
    s = _stage1(g, c01=(0.80, 0.55, 0.5, 0.1), c02=(0.794, 0.60, 0.5, 0.1))
    p = plan(g, s)
    assert [c["id"] for c in p["run"]] == ["c02x"] and p["at_unextended_edge"] is False
    s.update(_scores(g, c02x=(0.815, 0.50, 0.5, 0.1)))
    p = plan(g, s)
    assert [e["id"] for e in p["extensions"]] == ["c02x"]
    assert "c01x" not in p["known"]
    assert p["stage_1"]["id"] == "c01" and p["at_unextended_edge"] is True
    # lr's winner is c01 and every other axis's the center, so stage 2's
    # configuration is c01 itself: nothing more to run.
    assert p["run"] == [] and p["combined"] is None and p["selected"]["id"] == "c01"
    # An edge with no extension on an extended axis is not flagged: c06 (16
    # minibatches) after c05x ran.
    s = _stage1(g, c05=(0.794, 0.60, 0.5, 0.1), c06=(0.80, 0.55, 0.5, 0.1))
    s.update(_scores(g, c05x=(0.815, 0.40, 0.5, 0.1)))
    p = plan(g, s)
    assert p["stage_1"]["id"] == "c06" and p["at_unextended_edge"] is False
    # Nor is a selection on an extension.
    s.update(_scores(g, c05x=(0.9, 0.40, 0.5, 0.1)))
    p = plan(g, s)
    assert p["stage_1"]["id"] == "c05x" and p["at_unextended_edge"] is False


def test_plan_cli_prints_the_scores_the_selection_and_what_is_left(monkeypatch, capsys):
    g = _grid()
    s = _stage1(g, c01=(0.80, 0.55, 0.5, 0.1), c02=(0.794, 0.60, 0.5, 0.1))
    asked = []

    def scores(grid, *, hidden, arm):
        asked.append((hidden, arm, ppo_grid.has_placeholders(grid)))
        return s
    monkeypatch.setattr(ppo_grid, "store_scores", scores)
    argv = ["--plan", "--arm", "xi", "--lr_center", "1e-4", "--hidden", "2048"]
    assert ppo_grid._main(argv) == 0
    out = capsys.readouterr().out
    assert asked == [(2048, "xi", True)]
    assert "c01   acc=0.8000 p=0.5500 svn=0.5000 pin=0.1000" in out
    assert "to run: c02x" in out and "selected" not in out
    s.update(_scores(g, c02x=(0.815, 0.50, 0.5, 0.1)))
    assert ppo_grid._main(argv) == 0
    out = capsys.readouterr().out
    assert "extensions: c02x" in out
    assert "one-axis selection: c01  (at_unextended_edge" in out
    assert "selected: c01 " in out and "to run" not in out
    with pytest.raises(ppo_grid.GridError, match="needs --arm and --lr_center"):
        ppo_grid._main(["--plan", "--arm", "xi"])


def test_the_edge_rule_can_extend_all_five_axes_and_no_more():
    """Each extension scores just above the margin of the last selection
    but has a low P, so the selection walks to the next axis's edge: five
    extensions, one per axis, then stage 2, which is 17 trainings in all
    (the grid's count); the selection on an extension ends the rule."""
    g = _grid()
    plan = ppo_grid.tuning_plan
    edges = ["c01", "c03", "c05", "c08", "c09"]          # one extendable edge per axis
    s = _stage1(g, **{c: (0.700 + 0.004 * k, 0.9 - 0.1 * k, 0.5, 0.1)
                      for k, c in enumerate(edges)})
    for k, c in enumerate(edges):
        p = plan(g, s)
        assert [x["id"] for x in p["run"]] == [f"{c}x"], (k, p["run"])
        s.update(_scores(g, **{f"{c}x": (0.721 + 0.004 * k, 0.0, 0.5, 0.1)}))
    p = plan(g, s)
    assert [e["id"] for e in p["extensions"]] == [f"{c}x" for c in edges]
    assert p["stage_1"]["id"] == "c01x"
    assert [c["id"] for c in p["run"]] == ["cmb"]
    assert p["combined"]["winners"] == {a["knob"]: f"{c}x" for a, c in zip(g["axes"], edges)}
    trained = len(p["known"])
    assert trained == g["counts"]["trainings_per_arm_at_most"] == 17


def test_tuning_plan_refuses_a_score_for_other_values():
    """Each score carries its configuration's values; a cmb score left from
    before an earlier score changed (so the plan's cmb is now another
    configuration) is refused, as is a score with no values."""
    g = _grid()
    plan = ppo_grid.tuning_plan
    s = _stage1(g, c02=(0.7, 0.5, 0.5, 0.1), c04=(0.6, 0.5, 0.5, 0.1))
    s.update(_scores(g, c02x=(0.3, 0.5, 0.5, 0.1)))
    old = plan(g, s)["run"][0]["values"]                # lr 3e-4, ent_coef 0.02
    s.update(_scores(g, old, cmb=(0.75, 0.5, 0.5, 0.1)))
    assert plan(g, s)["selected"]["id"] == "cmb"
    # ent_coef's winner is now c03, so the plan's cmb is lr 3e-4 with 0.00125.
    s.update(_scores(g, c03=(0.6, 0.5, 0.5, 0.1), c04=(0.4, 0.5, 0.5, 0.1)))
    with pytest.raises(ppo_grid.GridError, match="cmb: the score is for values"):
        plan(g, s)
    s = _stage1(g)
    s["c03"]["values"] = dict(s["c03"]["values"], ent_coef=0.005)
    with pytest.raises(ppo_grid.GridError, match="c03: the score is for values"):
        plan(g, s)
    s = _stage1(g)
    del s["c07"]["values"]
    with pytest.raises(ppo_grid.GridError, match="no values"):
        plan(g, s)
    # A score at another lr center (the grid resolved at 1e-5, the run at 1e-4).
    with pytest.raises(ppo_grid.GridError, match="c00: the score is for values"):
        plan(_grid(1e-5), _stage1(g))


def test_tuning_plan_skips_what_has_already_run():
    g = _grid()
    plan = ppo_grid.tuning_plan
    # The center wins: no extension, every axis's winner is the center, so
    # stage 2's configuration is c00 and is not run.
    p = plan(g, _stage1(g, c00=(0.9, 0.5, 0.5, 0.1)))
    assert p["run"] == [] and p["extensions"] == [] and p["combined"] is None
    assert p["selected"]["id"] == "c00"
    # An edge with no extension (16 minibatches) wins and no other axis
    # moves: stage 2 would be c06 itself.
    p = plan(g, _stage1(g, c06=(0.9, 0.5, 0.5, 0.1)))
    assert p["extensions"] == [] and p["combined"] is None
    assert p["run"] == [] and p["selected"]["id"] == "c06"
    # The same edge with a second axis off the center: stage 2 runs.
    p = plan(g, _stage1(g, c06=(0.9, 0.5, 0.5, 0.1), c09=(0.6, 0.5, 0.5, 0.1)))
    assert p["extensions"] == [] and [c["id"] for c in p["run"]] == ["cmb"]
    assert p["run"][0]["values"] == dict(g["center"], n_minibatches=16, init_log_kappa=1.25)


def _index_rows(g, training, acc, p, svn=None, **override):
    """results.table's rows for a training's tuning protocol runs: ACC, P
    and success_vs_n at N = 1 to 10 (each run's curve in ``svn``, default
    0.5 throughout), with the index columns a tuning run has."""
    from analysis.paper_memory import results, store
    pids = ppo_grid.tuning_protocol_ids(g, training)
    svn = [[0.5] * 10] * len(pids) if svn is None else svn
    rows = []
    for pid, a, pp, curve in zip(pids, acc, p, svn):
        rid = store.parse_run_id(pid)
        ident = {c: None for c in results.ID_COLUMNS}
        ident.update(run_id=pid, thread="T4", model="ictx", arm=rid.arm, seed=44, stream=44,
                     protocol_seed=rid.protocol_seed, schedule=str(rid.schedule),
                     n_arenas=10, checkpoint="16M", training_id=training, grid=None,
                     final=False)
        ident.update(override)
        rows += [dict(ident, metric="ACC", position=None, value=a),
                 dict(ident, metric="P", position=None, value=pp),
                 dict(ident, metric="forgetting", position=None, value=9.0)]
        rows += [dict(ident, metric="success_vs_n", position=n + 1, value=v)
                 for n, v in enumerate(curve)]
    return rows


def _manifest(v, save, kind="ictx-ppo-tune"):
    """A store manifest's parts store_scores reads: the contract kind and
    the planned config with the axes' values and the save dir."""
    return {"contract": {"kind": kind},
            "config": {"ppo": {"lr": v["lr"], "ent_coef": v["ent_coef"],
                               "n_minibatches": v["n_minibatches"]},
                       "epsilon_explore": v["epsilon"],
                       "agent": {"init_log_kappa": v["init_log_kappa"]},
                       "save_dir": str(save)}}


def test_store_scores_read_the_tuning_protocol_runs_and_the_training(tmp_path, monkeypatch):
    import pandas as pd
    from analysis.paper_memory import results, store
    raw = ppo_grid.load()
    g = _grid(1e-5)
    tid = {c: ppo_grid.run_id(g, hidden=512, arm="xi", seed=44, config_id=c)
           for c in ("c00", "c01", "c02x")}
    # c00's four curves: (k + 1) / 10 at N = k + 1, plus 0.01 per run, so
    # each run's svn is 0.55 plus its offset.
    curves = [[(k + 1) / 10 + 0.01 * i for k in range(10)] for i in range(4)]
    rows = (_index_rows(g, tid["c00"], [0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8], curves)
            + _index_rows(g, tid["c01"], [0.9, 0.9, 0.9], [0.9, 0.9, 0.9])     # 3 of 4
            + _index_rows(g, tid["c02x"], [0.5] * 4, [0.5] * 4))
    asked = {}

    def table(**kw):
        asked.update(kw)
        return pd.DataFrame(rows)
    monkeypatch.setattr(results, "table", table)
    configs = {tid["c00"]: (g["center"], tmp_path / "c00"),
               tid["c01"]: (ppo_grid.config(g, "c01")["values"], tmp_path / "c01"),
               tid["c02x"]: (ppo_grid.extension(g, "c02")["values"], tmp_path / "c02x")}
    monkeypatch.setattr(store, "read_manifest", lambda run: _manifest(*configs[run]))
    for name in ("c00", "c02x"):
        for rec in _budget_recs(range(1, 17)):
            lifetime_ppo.append(str(tmp_path / name), rec)
    got = ppo_grid.store_scores(raw, hidden=512, arm="xi")
    assert asked["tuning"] is True
    assert set(asked["run_id"]) == {p for c in ppo_grid.candidate_ids(raw)
                                    for p in ppo_grid.tuning_protocol_ids(
                                        raw, ppo_grid.run_id(raw, hidden=512, arm="xi",
                                                             seed=44, config_id=c))}
    assert set(got) == {"c00", "c02x"}                   # c01 has 3 of its 4 runs
    c00 = got["c00"]
    assert c00["acc"] == pytest.approx(0.25) and c00["p"] == pytest.approx(0.65)
    assert c00["svn"] == pytest.approx(0.55 + 0.015)
    assert c00["pin"] == pytest.approx((0.15 + 0.16) / 2)     # updates 15 and 16 of 16
    assert set(c00) == {"acc", "p", "svn", "pin", "values", "training", "protocol_runs"}
    assert c00["values"] == g["center"] and c00["training"] == tid["c00"]
    assert got["c02x"]["values"] == dict(g["center"], lr=1e-4)
    # The plan reads them: the scored values match the grid resolved at
    # 1e-5, and the other nine are still to run.
    p = ppo_grid.tuning_plan(g, got)
    assert [c["id"] for c in p["run"]] == [f"c{i:02d}" for i in range(1, 11)]
    with pytest.raises(ppo_grid.GridError, match="c00: the score is for values"):
        ppo_grid.tuning_plan(_grid(3e-5), dict(got, **{
            c: {**got["c00"], "values": ppo_grid.config(_grid(3e-5), c)["values"]}
            for c in [f"c{i:02d}" for i in range(1, 11)]}))


@pytest.mark.parametrize("override, match", [
    ({"protocol_seed": 42}, "not a tuning set"),
    ({"final": True}, "final is True"),
    ({"stream": 42}, "stream 42"),
    ({"n_arenas": 20}, "20 arenas"),
    ({"grid": "3"}, "grid point"),
    ({"checkpoint": "8M"}, "checkpoint 8M"),
])
def test_store_scores_refuse_a_run_that_is_not_on_a_tuning_set(override, match, monkeypatch):
    import pandas as pd
    from analysis.paper_memory import results
    g = ppo_grid.load()
    tid = ppo_grid.run_id(g, hidden=512, arm="noxi", seed=44, config_id="c03")
    rows = _index_rows(g, tid, [0.5] * 4, [0.5] * 4)
    rows[0].update(override)
    rows[1].update(override)
    monkeypatch.setattr(results, "table", lambda **kw: pd.DataFrame(rows))
    with pytest.raises(ppo_grid.GridError, match=match):
        ppo_grid.store_scores(g, hidden=512, arm="noxi")


def _first_run(rows, metric, position=None):
    """The index of the first protocol run's row of ``metric``."""
    pid = rows[0]["run_id"]
    return next(i for i, r in enumerate(rows) if r["run_id"] == pid and r["metric"] == metric
                and (position is None or r["position"] == position))


def _drop(rows, metric, position=None):
    i = _first_run(rows, metric, position)
    return rows[:i] + rows[i + 1:]


def _set_value(rows, metric, value, position=None):
    rows = [dict(r) for r in rows]
    rows[_first_run(rows, metric, position)]["value"] = value
    return rows


@pytest.mark.parametrize("edit, kind, updates, match", [
    (lambda rows: rows + [dict(rows[_first_run(rows, "ACC")])], None, None,
     "2 ACC and 1 P rows, not one each"),
    (lambda rows: _drop(rows, "P"), None, None, "1 ACC and 0 P rows, not one each"),
    (lambda rows: _set_value(rows, "ACC", float("nan")), None, None,
     "acc is not finite in every tuning protocol run"),
    (lambda rows: _set_value(rows, "success_vs_n", float("nan"), position=4), None, None,
     "svn is not finite in every tuning protocol run"),
    (lambda rows: _drop(rows, "success_vs_n", position=10), None, None,
     r"success_vs_n at positions \[1, 2, 3, 4, 5, 6, 7, 8, 9\], not 1 to 10"),
    (None, "ictx-ppo-train", None,
     "planned under contract kind 'ictx-ppo-train', not 'ictx-ppo-tune'"),
    (None, None, range(1, 16), "under the budget 16000000"),
    (None, None, range(1, 18), "the update before the last already reached 16000000"),
    (None, None, [1, 2, *range(4, 18)], "do not run contiguously from 1"),
])
def test_store_scores_refuse_what_cannot_be_scored(edit, kind, updates, match, tmp_path,
                                                   monkeypatch):
    """One training, c00, scored from the store: each case breaks one part."""
    import pandas as pd
    from analysis.paper_memory import results, store
    g = _grid()
    tid = ppo_grid.run_id(g, hidden=512, arm="noxi", seed=44, config_id="c00")
    rows = _index_rows(g, tid, [0.5] * 4, [0.5] * 4)
    rows = edit(rows) if edit else rows
    monkeypatch.setattr(results, "table", lambda **kw: pd.DataFrame(rows))
    monkeypatch.setattr(store, "read_manifest", lambda run: _manifest(
        g["center"], tmp_path / "c00", kind or "ictx-ppo-tune"))
    for rec in _budget_recs(range(1, 17) if updates is None else updates):
        lifetime_ppo.append(str(tmp_path / "c00"), rec)
    with pytest.raises(ppo_grid.GridError, match=match):
        ppo_grid.store_scores(ppo_grid.load(), hidden=512, arm="noxi", ids=["c00"])


# ---------------------------------------------------------------------------
# End to end (slow, CPU): continue and link exit bit for bit, step targets,
# the budget, the stream order
# ---------------------------------------------------------------------------

def _run(args, env, timeout=900):
    proc = subprocess.run([sys.executable, "-m", *args], cwd=REPO_ROOT, env=env,
                          capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        pytest.fail(f"`{' '.join(args[:1])}` exited {proc.returncode}\n"
                    f"{proc.stdout[-4000:]}\n{proc.stderr[-4000:]}")
    return proc


def _refused(args, env):
    return subprocess.run([sys.executable, "-m", *args], cwd=REPO_ROOT, env=env,
                          capture_output=True, text=True, timeout=600)


# Agent-HaSH's reward shaping and PPO knobs at a tiny scale, on the
# in-context agent's cell (three-layer GRU) and inputs.
PPO_TINY = ["--num_rnn_layers", "3", "--rnn_cell", "gru",
            "--input_prev_reward", "--input_prev_action",
            "--novelty_reward", "0.3", "--novelty_scale_remaining",
            "--novelty_scale_cap", "10", "--wall_penalty", "0.1",
            "--persistence_bonus", "0.2", "--no-persistence_realized",
            "--epsilon_explore", "0.1", "--epsilon_anneal_updates", "3",
            "--lr", "1e-3", "--ppo_epochs", "2", "--n_minibatches", "2",
            "--target_kl", "0.1", "--ppo_clip_coef", "0.15", "--move_ent_coef", "0.005"]


def _env(root):
    return dict(os.environ, CLS_RUNS=str(root), WANDB_MODE="disabled",
                OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                PYTHONPATH=str(REPO_ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""))


def _encoder(root, env, lambdas=("3", "4")):
    enc = root / "enc.pt"
    _run(["encoder_training.save_untrained_encoder", "--encoder-type", "mlp",
          "--out-dim", "8", "--hidden-dim", "32", "--num-hidden-layers", "2",
          "--gain", "5.0", "--lambdas", *lambdas, "--seed", "0", "--out", str(enc)], env)
    return enc


def _ppo_args(enc, schedule, save):
    from analysis.paper_memory.tests.test_b13_lifetimes import _train_args
    return _train_args(enc, schedule, save) + PPO_TINY


def _ck(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def _set(args, flag, value):
    from analysis.paper_memory.tests.test_b13_lifetimes import _set as b13_set
    return b13_set(args, flag, value)


SCHED = "lifetime:{},envs=2,k=2"


@pytest.fixture(scope="module")
def b16_runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("b16")
    env = _env(root)
    enc = _encoder(root, env)
    out = {"root": root}
    out["ref"] = _run(_ppo_args(enc, SCHED.format(5), root / "ref"), env)
    out["seg"] = _run(_ppo_args(enc, SCHED.format(3), root / "seg"), env)
    out["cont"] = _run(["hopfield_nav.train_navigate", "--continue_from",
                        str(root / "seg" / "resume" / "latest.pt"),
                        "--schedule", SCHED.format(5)], env)
    # A link whose job ends in a minute, inside the 5 minute margin: it stops
    # after u1 and the next link finishes the run.
    near = dict(env, SLURM_JOB_END_TIME=str(int(time.time()) + 60))
    link_args = _set(_ppo_args(enc, SCHED.format(5), root / "link"), "--ckpt_every", "0")
    out["link1"] = _run(link_args + ["--resume_every", "2",
                                     "--exit_before_slurm_end_min", "5"], near)
    far = dict(env, SLURM_JOB_END_TIME=str(int(time.time()) + 10 ** 6))
    out["link2"] = _run(["hopfield_nav.train_navigate", "--continue_from",
                         str(root / "link" / "resume" / "latest.pt"),
                         "--schedule", SCHED.format(5)], far)
    # A tuning run's budget: stop at the step target 80.
    out["budget"] = _run(_ppo_args(enc, SCHED.format(5), root / "budget")
                         + ["--stop_at_env_steps", "80"], env)
    final = root / "budget" / "navigate_final.pt"
    shutil.copy(final, root / "budget_final_first.pt")
    final.unlink()
    out["budget_resumed"] = _run(["hopfield_nav.train_navigate", "--continue_from",
                                  str(root / "budget" / "resume" / "latest.pt")], env)
    out["bad_budget"] = _refused(_ppo_args(enc, SCHED.format(5), root / "bad")
                                 + ["--stop_at_env_steps", "50"], env)
    # The final runs' cap: --stop_at_last_step_target at the target 80.
    from analysis.paper_memory.tests.test_b13_lifetimes import _values
    out["tgt"] = _run(_values(_ppo_args(enc, SCHED.format(5), root / "tgt"),
                              "--ckpt_step_targets", "40", "80")
                      + ["--stop_at_last_step_target"], env)
    return out


@pytest.mark.slow
def test_e2e_ppo_lifetimes_record_every_update(b16_runs):
    root, out = b16_runs["root"], b16_runs["ref"].stdout
    for u in range(1, 6):
        assert f"  u{u} lifetime ppo: arenas=" in out, u
    recs = lifetime_ppo.read(str(root / "ref" / lifetime_ppo.RECORD_NAME))
    assert [r["update"] for r in recs] == [1, 2, 3, 4, 5]
    for r in recs:
        for key in ("approx_kl", "clip_frac", "move_entropy", "value_loss", "epochs_run",
                    "success_known_reached", "pin_step_frac", "pin_step_frac_search",
                    "wall_clip_frac", "replay_kl", "replay_dlogp_max",
                    "pool_rows", "pool_len", "pool_steps", "pool_padded_frac"):
            assert key in r, key
        assert r["replay_dlogp_max"] < 1e-3, r
        # The pool's alive steps are the update's environment steps.
        assert r["pool_steps"] == r["env_steps"], r
    # PPO, not the supervised update, and no epsilon warning.
    assert "act_nll=" not in out and "move_loss=" in out
    assert "is INERT for this schedule" not in out
    ck = _ck(root / "ref" / "navigate_u5.pt")
    assert ck["config"]["training_mode"] == "ppo"
    assert ck["config"]["schedule"] == SCHED.format(5)
    assert ck["config"]["agent"]["aux_goal_weight"] == 0.0
    assert ck["config"]["agent"]["aux_disp_weight"] == 0.0
    assert "MOVED 1 -> 2" in out and ck["lifetime_gate"]["n"] == 2


@pytest.mark.slow
def test_e2e_step_targets_fire_once_each(b16_runs):
    root, out = b16_runs["root"], b16_runs["ref"].stdout
    for lab in ("40", "80", "120", "160"):
        assert out.count(f"step target {lab} reached") == 1, lab
        ck = _ck(root / "ref" / f"navigate_s{lab}.pt")
        assert ck["step_target"] == int(lab) and ck["cum_env_steps"] >= int(lab)


def _same_weights(a, b):
    assert a.keys() == b.keys()
    for k in a:
        assert torch.equal(a[k], b[k]), k


@pytest.mark.slow
def test_e2e_continuation_is_bit_identical(b16_runs):
    root = b16_runs["root"]
    for u in (4, 5):
        a, b = _ck(root / "ref" / f"navigate_u{u}.pt"), _ck(root / "seg" / f"navigate_u{u}.pt")
        assert a["lifetime_gate"] == b["lifetime_gate"] and a["cum_env_steps"] == b["cum_env_steps"]
        _same_weights(a["agent_state_dict"], b["agent_state_dict"])
    ra = lifetime_ppo.read(str(root / "ref" / lifetime_ppo.RECORD_NAME))
    rb = lifetime_ppo.read(str(root / "seg" / lifetime_ppo.RECORD_NAME))
    strip = lambda r: {k: v for k, v in r.items() if k != "replay_seconds"}
    assert [strip(r) for r in ra] == [strip(r) for r in rb]


@pytest.mark.slow
def test_e2e_link_exit_and_continue_are_bit_identical(b16_runs):
    r, root = b16_runs, b16_runs["root"]
    assert "LINK_DONE u=1 " in r["link1"].stdout
    assert "TRAINING_DONE" not in r["link1"].stdout
    assert "TRAINING_DONE reason=schedule_end u=5" in r["link2"].stdout
    a = _ck(root / "ref" / "navigate_final.pt")["agent_state_dict"]
    b = _ck(root / "link" / "navigate_final.pt")["agent_state_dict"]
    _same_weights(a, b)
    for p in sorted((root / "ref").glob("navigate_s*.pt")):
        x, y = _ck(p), _ck(root / "link" / p.name)
        assert x["update"] == y["update"]
        _same_weights(x["agent_state_dict"], y["agent_state_dict"])
    recs = lifetime_ppo.read(str(root / "link" / lifetime_ppo.RECORD_NAME))
    assert [x["update"] for x in recs] == [1, 2, 3, 4, 5]


@pytest.mark.slow
def test_e2e_the_budget_stops_a_tuning_run_at_its_step_target(b16_runs):
    r, root = b16_runs, b16_runs["root"]
    out = r["budget"].stdout
    assert "Env-step budget: the run stops at the update that reaches 80" in out
    rec = lifetime_ppo.read(str(root / "budget" / lifetime_ppo.RECORD_NAME))
    u = rec[-1]["update"]
    assert rec[-1]["cum_env_steps"] >= 80 > rec[-2]["cum_env_steps"]
    assert f"stopping at u{u}: cum_env_steps=" in out
    assert f"TRAINING_DONE reason=env_step_budget u={u}" in out
    assert _ck(root / "budget" / "navigate_s80.pt")["update"] == u
    # The stopping update saves every target it crossed (one update may
    # cross two, B13's rule) and no update follows it.
    cum = rec[-1]["cum_env_steps"]
    for lab in (120, 160, 400):
        p = root / "budget" / f"navigate_s{lab}.pt"
        assert p.exists() == (cum >= lab), lab
        if p.exists():
            assert _ck(p)["update"] == u
    assert not (root / "budget" / f"navigate_u{u + 1}.pt").exists()
    # The job died after the stop wrote the resume point and before
    # navigate_final.pt: the next link writes the final checkpoint from the
    # same weights and trains nothing.
    again = r["budget_resumed"].stdout
    assert "already stopped" in again and "env-step budget 80" in again
    assert f"TRAINING_DONE reason=env_step_budget u={u}" in again
    _same_weights(_ck(root / "budget_final_first.pt")["agent_state_dict"],
                  _ck(root / "budget" / "navigate_final.pt")["agent_state_dict"])
    bad = r["bad_budget"]
    assert bad.returncode == 2 and "must be one of --ckpt_step_targets" in bad.stderr


@pytest.mark.slow
def test_e2e_the_last_step_target_stops_a_ppo_run(b16_runs):
    """The final runs' cap (B13's --stop_at_last_step_target) on the PPO arm:
    training ends at the update that reaches the last target, which saves
    it, and no update follows."""
    root, out = b16_runs["root"], b16_runs["tgt"].stdout
    rec = lifetime_ppo.read(str(root / "tgt" / lifetime_ppo.RECORD_NAME))
    u = rec[-1]["update"]
    assert rec[-1]["cum_env_steps"] >= 80
    assert len(rec) == 1 or rec[-2]["cum_env_steps"] < 80
    assert f"TRAINING_DONE reason=last_step_target u={u}" in out
    assert _ck(root / "tgt" / "navigate_s80.pt")["update"] == u
    assert (root / "tgt" / "navigate_final.pt").exists()
    assert not (root / "tgt" / f"navigate_u{u + 1}.pt").exists()


@pytest.fixture(scope="module")
def b16_stream_run(tmp_path_factory):
    """B13's stream fixture with a PPO schedule: a drawn run, its stream, and
    a PPO run of 4 updates on that stream."""
    from analysis.paper_memory.stream import export, stream_path
    from analysis.paper_memory.tests.test_b13_lifetimes import _stream_args
    root = tmp_path_factory.mktemp("b16_stream")
    env = _env(root)
    enc = _encoder(root, env, lambdas=("11", "12"))
    _run(_stream_args(enc, "lifetime:2,envs=2,k=2,sup=1,beta=0", root / "drawn"), env)
    export(7, root / "streams", run_dir=root / "drawn", n_updates=2)
    path = stream_path(7, root / "streams")
    run = _run(_stream_args(enc, SCHED.format(4), root / "streamed") + PPO_TINY
               + ["--arena_stream", str(path)], env)
    return root, path, run


@pytest.mark.slow
def test_e2e_ppo_lifetimes_follow_the_stream(b16_stream_run):
    from analysis.paper_memory.stream import Stream
    from analysis.paper_memory.tests.test_b13_lifetimes import _STREAM_LINE
    from hopfield_nav.world.arena_stream import specs_hash
    root, path, run = b16_stream_run
    stream = Stream.load(7, path)
    found = {int(m.group(1)): m for m in _STREAM_LINE.finditer(run.stdout)}
    assert sorted(found) == [1, 2, 3, 4], run.stdout[-3000:]
    for u, m in found.items():
        n = int(m.group(3))
        assert int(m.group(2)) == stream.line(u)
        envs = [[int(e) for e in m.group(g).split(",")] for g in (4, 5)]
        assert envs == [list(range(0, n)), list(range(2, 2 + n))], u
        assert [m.group(6), m.group(7)] == [specs_hash(b[:n]) for b in stream.lifetimes(u, 2)]
    assert "lifetime ppo: arenas=" in run.stdout


# ---------------------------------------------------------------------------
# The results store (B5's --pm_run_dir hook) on a PPO lifetime run (slow, CPU)
# ---------------------------------------------------------------------------

from analysis.paper_memory.tests.fixtures_b4b5 import repo_contract  # noqa: E402,F401


@pytest.mark.slow
@pytest.mark.usefixtures("repo_contract")
def test_e2e_a_ppo_lifetime_run_records_its_checkpoints_in_the_store(tmp_path):
    """A PPO lifetime tuning run planned in the store and stopped by its
    env-step budget: the hook records the sha256 of every step-target file
    the run wrote and of navigate_final.pt, and ends the run complete. The
    PPO arm writes its checkpoints through the same code as the other paths;
    this checks that the budget stop also reaches the hook's finish."""
    from dataclasses import asdict

    from analysis.paper_memory import contract, store
    import hopfield_nav.train_navigate as tn

    contract.install()
    env = {k: v for k, v in _env(tmp_path / "cls_runs").items()
           if not k.startswith("SLURM_")}
    env["SLURM_JOB_ID"] = "777"
    enc = _encoder(tmp_path, env)
    rid = "smoke--T0-toy-noxi-s16"
    d = store.run_path(rid)
    args = _ppo_args(enc, SCHED.format(5), d / "ckpts")[1:] + [
        "--pm_run_dir", str(d), "--stop_at_env_steps", "80"]
    store.plan_run(rid, store.parse_run_id(rid).kind,
                   {"config": asdict(tn.build_run(args)[0])})
    run = _run(["hopfield_nav.train_navigate", *args], env)
    assert "TRAINING_DONE reason=env_step_budget" in run.stdout
    m = store.read_manifest(rid)
    assert m["status"] == "complete"
    ckpts = d / "ckpts"
    written = sorted(p.name for p in ckpts.glob("navigate_s*.pt")) + ["navigate_final.pt"]
    assert "navigate_s80.pt" in written
    assert sorted(m["checkpoints"]) == sorted(written)
    for name, e in m["checkpoints"].items():
        assert e["path"] == os.path.realpath(ckpts / name)
        assert e["sha256"] == contract.file_sha256(ckpts / name)
    assert m["env_steps"] == _ck(ckpts / "navigate_s80.pt")["cum_env_steps"]
    assert store.validate(rid).valid
    # B4/B5 round 15 item 3: a lifetime run's heartbeat carries the arenas
    # per lifetime of its last update, for the watchdog (B8).
    import re
    arenas = re.findall(r"lifetime gate: arenas=(\d+)", run.stdout)
    hb = json.loads((d / store.HEARTBEAT).read_text())
    assert arenas and hb["n_arenas"] == int(arenas[-1])
