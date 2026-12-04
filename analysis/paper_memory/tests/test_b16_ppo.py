"""B16: the in-context agent's lifetime PPO arm (runbook 4.4, 7.4, D7).

Fast tests on CPU: the returns PPO trains on run across trials and equal
``ppo.py``'s GAE on each row's packed lifetime bit for bit; the recurrent
state carries across trials and arenas, so re-forwarding a packed lifetime
from a zero state reproduces what the collector recorded; no teacher label
is computed or read; the wall measure; the per-update record; the tuning
grid loads, expands, passes train_navigate's validator and, where contract
v1 is installed beside this package, the ictx-ppo-train check.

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

def _ppo_lifetime_cfg():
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
    return cfg


def _run_lifetime(seed=0):
    from hopfield_nav.policy.action_head import action_bounds_from
    from hopfield_nav.policy.agent import compute_input_dim
    from hopfield_nav.policy.memory_agent import build_agent
    from hopfield_nav.rollout.collector import RolloutCollector
    from hopfield_nav.tests.fixtures import StubVectorHash
    from hopfield_nav.world.env import make_env
    cfg = _ppo_lifetime_cfg()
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
# The tuning grid
# ---------------------------------------------------------------------------

from analysis.paper_memory import ppo_grid  # noqa: E402
from analysis.paper_memory.stream import source_run_dir  # noqa: E402

# Agent-HaSH's seed-42 run (read only), whose PPO settings are the grid's
# center, and the encoder the grid's runs read.
AGENTHASH_RUN = source_run_dir(42) / "run.json"
E4 = Path(ppo_grid.load()["encoder"])


def test_grid_loads_and_expands_one_knob_at_a_time():
    g = ppo_grid.load()
    cs = ppo_grid.configs(g)
    assert len(cs) == 11 and len({c["id"] for c in cs}) == 11
    assert cs[0]["id"] == "c00" and cs[0]["axis"] is None
    assert cs[0]["values"] == g["center"] == {
        "lr": 1e-4, "ent_coef": 0.005, "n_minibatches": 8, "epsilon": 0.1,
        "init_log_kappa": 1.85}
    for c in cs[1:]:
        diff = {k for k in g["center"] if c["values"][k] != g["center"][k]}
        assert diff == {c["axis"]}, c
    per_axis = {a["knob"]: sorted(c["values"][a["knob"]] for c in cs
                                  if c["axis"] == a["knob"]) for a in g["axes"]}
    for a in g["axes"]:
        assert per_axis[a["knob"]] == [a["levels"][0], a["levels"][2]]
        assert a["reason"] and len(a["reason"]) > 100
    for name, h in g["held"].items():
        assert h["reason"], name
    assert g["counts"]["configs"] == 11 and g["budget"]["env_steps"] == "16M"
    # Both arms are tuned, each up to 11 + an extension + stage 2's.
    assert g["arms"] == ["noxi", "xi"]
    assert g["counts"]["trainings_per_arm_at_most"] == 13
    assert g["counts"]["trainings_at_most"] == 26
    assert "repeats its tuning run" not in g["seeds_reason"]
    assert "fresh run" in g["seeds_reason"]
    assert "overrides" in g["not_knobs"]["freeze_log_std"]


@pytest.mark.skipif(not AGENTHASH_RUN.exists(), reason="Agent-HaSH's run.json is not here")
def test_grid_center_and_held_values_are_agenthash_s():
    run = json.loads(AGENTHASH_RUN.read_text())["config"]
    g = ppo_grid.load()
    c, h = g["center"], g["held"]
    assert c["lr"] == run["ppo"]["lr"] and c["ent_coef"] == run["ppo"]["ent_coef"]
    assert c["n_minibatches"] == run["ppo"]["n_minibatches"]
    assert c["epsilon"] == run["epsilon_explore"]
    assert c["init_log_kappa"] == run["agent"]["init_log_kappa"]
    for name, key in (("ppo_epochs", "ppo_epochs"), ("clip_coef", "clip_coef"),
                      ("vf_coef", "vf_coef"), ("max_grad_norm", "max_grad_norm"),
                      ("target_kl", "target_kl"), ("gamma", "gamma"),
                      ("gae_lambda", "gae_lambda")):
        assert h[name]["value"] == run["ppo"][key], name


def test_edge_rule_extensions():
    g = ppo_grid.load()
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


def test_grid_refuses_a_file_whose_parts_disagree(tmp_path):
    g = json.loads(ppo_grid.GRID_PATH.read_text())
    bad = copy.deepcopy(g)
    bad["configs"][3]["values"]["lr"] = 5e-4
    p = tmp_path / "bad.json"
    p.write_text(json.dumps(bad))
    with pytest.raises(ppo_grid.GridError, match="one-at-a-time"):
        ppo_grid.load(p)
    bad = copy.deepcopy(g)
    bad["base_args"] += ["--lr", "1e-3"]
    p.write_text(json.dumps(bad))
    with pytest.raises(ppo_grid.GridError, match="also in base_args"):
        ppo_grid.load(p)
    for key, value, match in (("stage_2", dict(g["stage_2"], id="c03x"), "stage 2"),
                              ("arms", ["xi", "xi-aided"], "arms")):
        bad = copy.deepcopy(g)
        bad[key] = value
        p.write_text(json.dumps(bad))
        with pytest.raises(ppo_grid.GridError, match=match):
            ppo_grid.load(p)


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
    g = ppo_grid.load()
    for c in g["configs"]:
        args = ppo_grid.train_args(g, c["id"], hidden=512, arm=arm, seed=42,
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
    g = ppo_grid.load()
    args = ppo_grid.train_args(g, "c00", hidden=512, arm="xi", seed=42,
                               save_dir=str(tmp_path / "x"))
    args[args.index("--stop_at_env_steps") + 1] = "12M"
    with pytest.raises(SystemExit) as e:
        _validated_cfg(args, monkeypatch)
    assert e.value.code == 2


def test_the_grid_s_arms_are_arms_of_the_ppo_kind():
    from analysis.paper_memory import contract
    g = ppo_grid.load()
    kind_arms = contract.load()["kinds"][g["contract_kind"]]["arms"]
    assert set(g["arm_args"]) <= set(kind_arms) and set(g["arms"]) <= set(g["arm_args"])


def _stage2_configs(g):
    """An extension and a stage 2 configuration, as tuning_plan makes them."""
    ext = ppo_grid.extension(g, "c02")
    cmb = {"id": g["stage_2"]["id"], "axis": None, "stage": 2,
           "values": dict(g["center"], lr=3e-4, ent_coef=0.02)}
    return ext, cmb


def test_runs_name_every_tuning_and_final_training():
    """Each run's id is a T4 ictx training of its arm and seed, distinct from
    every other; tuning ids name the configuration, final ids do not, and no
    model part ends in another's name or in the main arm's (store._ends_in),
    so no id can be read as a method test of another training. Each run
    saves to its run directory's ckpts and passes --pm_run_dir."""
    from analysis.paper_memory import paths, store
    g = ppo_grid.load()
    ext, cmb = _stage2_configs(g)
    tun = ppo_grid.runs(g, hidden=512, configs=g["configs"] + [ext, cmb])
    sel = {"noxi": "c00", "xi": cmb}
    fin = ppo_grid.runs(g, hidden=512, stage="final", selected=sel)
    assert len(tun) == 2 * 13 and len(fin) == 4
    ids = [r["run_id"] for r in tun + fin]
    assert len(set(ids)) == len(ids)
    for r in tun + fin:
        rid = store.validate_run_id(r["run_id"], "training")
        assert (rid.thread, store.model_family(rid.model)) == ("T4", "ictx")
        assert (rid.arm, rid.seed) == (r["arm"], r["seed"])
        assert r["kind"] == "ictx-ppo-train"
        a = r["argv"]
        assert a[-2:] == ["--pm_run_dir", str(paths.run_dir(r["run_id"]))]
        assert a[a.index("--save_dir") + 1] == str(paths.run_dir(r["run_id"]) / "ckpts")
        assert ("--stop_at_env_steps" in a) == (r in tun)
        assert a[a.index("--seed") + 1] == str(r["seed"])
        assert a[a.index("--hidden_size") + 1] == "512"
        assert ppo_grid.knob_args(g, r["values"]) == a[a.index("--lr"):a.index("--lr") + 10]
    assert {r["run_id"] for r in fin} == {f"T4-ictx-gru512-ppo-{arm}-s{s}"
                                          for arm in ("noxi", "xi") for s in (42, 43)}
    assert "T4-ictx-gru512-ppo-c02x-xi-s42" in ids and "T4-ictx-gru512-ppo-cmb-noxi-s42" in ids
    assert all(r["values"] == cmb["values"] for r in fin if r["arm"] == "xi")
    models = {store.parse_run_id(i).model for i in ids} | {"ictx-gru512"}
    for i in ids:
        rid = store.parse_run_id(i)
        for other in models - {rid.model}:
            assert not store._ends_in(rid, store._name_after_family(other)), (i, other)
    with pytest.raises(ppo_grid.GridError, match="selected configuration"):
        ppo_grid.runs(g, hidden=512, stage="final", selected={"xi": "c00"})
    # The tuning protocol runs read the budget's checkpoint.
    pids = ppo_grid.tuning_protocol_ids(g, tun[0]["run_id"])
    assert len(pids) == 4
    for pid in pids:
        rid = store.validate_run_id(pid, "protocol")
        assert rid.training_id == tun[0]["run_id"] and rid.n_arenas == 10
        assert store.checkpoint_file(rid.checkpoint, rid.thread) == g["budget"]["checkpoint"]
    assert {(store.parse_run_id(x).schedule, store.parse_run_id(x).protocol_seed)
            for x in pids} == {(100, 9001), (100, 9002), (200, 9001), (200, 9002)}


@pytest.mark.skipif(not E4.exists(), reason="E4 is not here")
@pytest.mark.parametrize("hidden", [512, 2048])
@pytest.mark.parametrize("arm", ["xi", "noxi"])
def test_every_run_passes_the_ictx_ppo_train_check(hidden, arm):
    """Every tuning run (the eleven, an extension, a stage 2 configuration)
    and both final runs, at both sizes and both arms, as ppo_grid.runs gives
    them: the config train_navigate builds from the arguments passes
    contract v1's check() under the run's kind, for its id's model. The
    stream path is the store's for the seed (paths.root(), PM_ROOT in
    tests), as the contract requires."""
    from analysis.paper_memory import contract
    g = ppo_grid.load()
    ext, cmb = _stage2_configs(g)
    rs = (ppo_grid.runs(g, hidden=hidden, arms=[arm], configs=g["configs"] + [ext, cmb])
          + ppo_grid.runs(g, hidden=hidden, arms=[arm], stage="final", selected={arm: cmb}))
    assert len(rs) == 15
    for r in rs:
        assert r["kind"] == "ictx-ppo-train"
        assert r["argv"].count("--adv_norm_real_steps") == 1, r["run_id"]
        assert ppo_grid.check_run(r) == contract.sha256(), r["run_id"]


def _scores(**kw):
    """Scores by id: each value an (acc, p, pin) triple."""
    return {i: {"acc": a, "p": p, "pin": pin} for i, (a, p, pin) in kw.items()}


def test_the_selection_rule():
    g = ppo_grid.load()
    sel = ppo_grid.select
    assert sel(g, _scores(c00=(0.5, 0.5, 0.1), c01=(0.6, 0.1, 0.9))) == "c01"
    # Within 0.02 of the best ACC (the margin itself included), P decides.
    assert sel(g, _scores(c00=(0.80, 0.5, 0.1), c01=(0.82, 0.4, 0.0))) == "c00"
    assert sel(g, _scores(c00=(0.79, 0.9, 0.1), c01=(0.82, 0.4, 0.0))) == "c01"
    # Then the lowest pin, then the center, then the lowest id as a string.
    assert sel(g, _scores(c00=(0.8, 0.5, 0.2), c03=(0.8, 0.51, 0.1))) == "c03"
    assert sel(g, _scores(c00=(0.8, 0.5, 0.1), c03=(0.8, 0.5, 0.1))) == "c00"
    assert sel(g, _scores(c02x=(0.8, 0.5, 0.1), cmb=(0.8, 0.5, 0.1),
                          c02=(0.8, 0.5, 0.1))) == "c02"
    assert sel(g, _scores(c02x=(0.8, 0.5, 0.1), cmb=(0.8, 0.5, 0.1))) == "c02x"
    # Restricted to ids; missing or non-finite scores are refused.
    assert sel(g, _scores(c00=(0.5, 0.5, 0.1), c01=(0.9, 0.9, 0.0)), ["c00"]) == "c00"
    with pytest.raises(ppo_grid.GridError, match="no score"):
        sel(g, _scores(c00=(0.5, 0.5, 0.1)), ["c00", "c01"])
    with pytest.raises(ppo_grid.GridError, match="finite"):
        sel(g, _scores(c00=(float("nan"), 0.5, 0.1)))


def test_pin_score_is_the_mean_over_the_last_tenth_of_updates():
    recs = [{"update": u, "pin_step_frac": u / 100} for u in range(20, 0, -1)]
    assert ppo_grid.pin_score(recs) == pytest.approx((0.19 + 0.20) / 2)
    assert ppo_grid.pin_score(recs[:5]) == pytest.approx(0.20)    # at least one
    with pytest.raises(ppo_grid.GridError):
        ppo_grid.pin_score([])


def _stage1(**override):
    """Stage 1 scores: every configuration at (0.5, 0.5, 0.1), but the ones
    given."""
    base = {f"c{i:02d}": (0.5, 0.5, 0.1) for i in range(11)}
    base.update(override)
    return _scores(**base)


def test_tuning_plan_runs_stage_1_the_extension_and_stage_2():
    g = ppo_grid.load()
    plan = ppo_grid.tuning_plan
    assert [c["id"] for c in plan(g, {})["run"]] == [f"c{i:02d}" for i in range(11)]
    assert plan(g, _scores(c00=(0.5, 0.5, 0.1)))["selected"] is None
    # c02 (lr 3e-4, an edge) wins: its axis extends to 1e-3 first.
    s = _stage1(c02=(0.7, 0.5, 0.1), c04=(0.6, 0.5, 0.1))
    p1 = plan(g, s)
    assert [c["id"] for c in p1["run"]] == ["c02x"]
    assert p1["run"][0]["values"] == dict(g["center"], lr=1e-3)
    # The extension loses; stage 2 combines lr 3e-4 with ent_coef 0.02 (c04
    # beat the center on its axis), a configuration not yet run.
    s.update(_scores(c02x=(0.3, 0.5, 0.1)))
    p2 = plan(g, s)
    assert p2["stage_1"]["id"] == "c02" and p2["extension"]["id"] == "c02x"
    assert [c["id"] for c in p2["run"]] == ["cmb"]
    assert p2["run"][0]["values"] == dict(g["center"], lr=3e-4, ent_coef=0.02)
    assert p2["run"][0]["winners"] == {"lr": "c02", "ent_coef": "c04", "n_minibatches": "c00",
                                       "epsilon": "c00", "init_log_kappa": "c00"}
    # Stage 2 picks between cmb and the one-axis selection, and stops.
    s.update(_scores(cmb=(0.75, 0.5, 0.1)))
    p3 = plan(g, s)
    assert p3["run"] == [] and p3["selected"]["id"] == "cmb"
    s.update(_scores(cmb=(0.71, 0.5, 0.1)))             # tied on ACC and P: lower id
    assert plan(g, s)["selected"]["id"] == "c02"
    # Another arm where the extension wins: it is the axis's winner, in
    # stage 1 and stage 2.
    s = _stage1(c02=(0.7, 0.5, 0.1), c04=(0.6, 0.5, 0.1))
    s.update(_scores(c02x=(0.9, 0.5, 0.1)))
    p4 = plan(g, s)
    assert p4["stage_1"]["id"] == "c02x"
    assert p4["combined"]["values"] == dict(g["center"], lr=1e-3, ent_coef=0.02)
    assert [c["id"] for c in p4["run"]] == ["cmb"]       # those values are new


def test_tuning_plan_skips_what_has_already_run():
    g = ppo_grid.load()
    plan = ppo_grid.tuning_plan
    # The center wins: no extension, every axis's winner is the center, so
    # stage 2's configuration is c00 and is not run.
    p = plan(g, _stage1(c00=(0.9, 0.5, 0.1)))
    assert p["run"] == [] and p["extension"] is None and p["combined"] is None
    assert p["selected"]["id"] == "c00"
    # An edge with no extension (16 minibatches) wins and no other axis
    # moves: stage 2 would be c06 itself.
    p = plan(g, _stage1(c06=(0.9, 0.5, 0.1)))
    assert p["extension"] is None and p["combined"] is None
    assert p["run"] == [] and p["selected"]["id"] == "c06"
    # The same edge with a second axis off the center: stage 2 runs.
    p = plan(g, _stage1(c06=(0.9, 0.5, 0.1), c09=(0.6, 0.5, 0.1)))
    assert p["extension"] is None and [c["id"] for c in p["run"]] == ["cmb"]
    assert p["run"][0]["values"] == dict(g["center"], n_minibatches=16, init_log_kappa=1.25)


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
