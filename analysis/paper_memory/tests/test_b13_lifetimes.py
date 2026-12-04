"""B13: the in-context agent's lifetimes, curriculum gate, xi scale,
step-target checkpoints and chained Slurm links (runbook sections 4.4, 8.2).

The fast tests run on CPU without a scaffold. The slow tests train a tiny
model end to end through ``train_navigate`` on CPU and check that a continued
run reproduces the uninterrupted one bit for bit, the gate's state included,
whether it was cut by a schedule end or by a link exit near the Slurm end time.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from hopfield_nav.config import AgentConfig
from hopfield_nav.policy import xi_scale
from hopfield_nav.policy.agent import NavAgent, compute_input_dim
from hopfield_nav.rollout import lifetime
from hopfield_nav.rollout.lifetime import block_order, stream_lifetimes
from hopfield_nav.training import link
from hopfield_nav.training import step_targets as st
from hopfield_nav.training.lifetime_gate import LifetimeGate
from hopfield_nav.training.stages import (
    Knobs, ScheduleError, format_schedule, parse_schedule, resolve,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


# ---------------------------------------------------------------------------
# Block order
# ---------------------------------------------------------------------------

def test_block_order_k10_n10_is_145_trials_in_the_stated_order():
    order = block_order(10, 10)
    assert len(order) == 145
    want = []
    for i in range(10):
        want += [i] * 10          # k consecutive trials in the new arena
        want += list(range(i))    # then one trial in each earlier arena, in order
    assert order == want
    # The plan's counts: arena 0 gets 19 trials, arena 9 gets 10.
    counts = np.bincount(order, minlength=10)
    assert counts.tolist() == [19, 18, 17, 16, 15, 14, 13, 12, 11, 10]
    # Spot checks against the definition.
    assert order[:10] == [0] * 10
    assert order[10:21] == [1] * 10 + [0]
    assert order[-19:] == [9] * 10 + list(range(9))


@pytest.mark.parametrize("n,k", [(1, 1), (2, 3), (3, 1), (5, 4)])
def test_block_order_length(n, k):
    assert len(block_order(n, k)) == n * k + n * (n - 1) // 2


# ---------------------------------------------------------------------------
# Stream-order lifetimes
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n", range(2, 11))
def test_stream_lifetimes_are_disjoint_and_in_index_order(n):
    lives = stream_lifetimes(20, 10, n)
    assert lives == [list(range(0, n)), list(range(10, 10 + n))]
    a, b = map(set, lives)
    assert not a & b
    for life in lives:
        assert life == sorted(life)
        assert all(0 <= e < 20 for e in life)


def test_stream_lifetimes_refuse_what_does_not_fit():
    with pytest.raises(ValueError):
        stream_lifetimes(20, 7, 5)       # 7 does not divide 20
    with pytest.raises(ValueError):
        stream_lifetimes(20, 10, 11)     # more arenas than a block
    with pytest.raises(ValueError):
        stream_lifetimes(20, 10, 0)


# ---------------------------------------------------------------------------
# The schedule key
# ---------------------------------------------------------------------------

def test_k_parses_round_trips_and_resolves():
    stages = parse_schedule("lifetime:700,envs=10,k=10,sup=1,beta=0")
    assert stages[0].k == 10 and stages[0].envs == 10
    assert parse_schedule(format_schedule(stages)) == stages
    knobs = resolve(stages[0], 1, Knobs(lr=1, empty_frac=0, novelty=0, eps=0,
                                        dist_min=0, dist_max=0, emp_dist_min=0,
                                        emp_dist_max=0))
    assert knobs.k == 10 and knobs.envs == 10 and knobs.sup


@pytest.mark.parametrize("bad", ["lifetime:5,envs=3,k=2,iters=2",
                                 "task:5,k=2", "lifetime:5,k=0"])
def test_k_refuses_bad_stages(bad):
    with pytest.raises(ScheduleError):
        parse_schedule(bad)


class _Refused(Exception):
    pass


def _refuse(msg):
    raise _Refused(msg)


@pytest.mark.parametrize("schedule", [
    "lifetime:10,envs=10,sup=1,beta=0",
    "lifetime:10,envs=10,iters=2,sup=1,beta=0",
    "lifetime:5,envs=10,k=10,sup=1,beta=0 ; lifetime:5,envs=10,sup=1,beta=0",
])
def test_the_gate_needs_k_in_every_lifetime_stage(schedule):
    """The follow-up and return split reads trials by the k= block order, so
    the validator refuses a gated lifetime stage without k=."""
    from hopfield_nav.config import TrainConfig
    from hopfield_nav.train_navigate import _check_b13
    cfg = TrainConfig()
    cfg.lifetime_gate = 0.9
    with pytest.raises(_Refused, match="give k= in"):
        _check_b13(cfg, parse_schedule(schedule), _refuse)
    _check_b13(cfg, parse_schedule("lifetime:10,envs=10,k=10,sup=1,beta=0"), _refuse)
    cfg.lifetime_gate = None
    _check_b13(cfg, parse_schedule(schedule), _refuse)


# ---------------------------------------------------------------------------
# The curriculum gate. The unit is the row: each row of a block is one
# lifetime in the window (coordinator's decision, 2026-12-02).
# ---------------------------------------------------------------------------

def _block(rows, n_known, n_hit, trials=20):
    """A lifetime block of ``rows`` rows, each with ``n_known`` known trials
    of which ``n_hit`` reached the goal. Its order visits a new arena every
    trial, so no trial is a follow-up or a return and the split stays 0; the
    split has its own test below."""
    known = np.zeros((rows, trials), dtype=bool)
    reached = np.zeros((rows, trials), dtype=bool)
    known[:, :n_known] = True
    reached[:, :n_hit] = True
    # Reached-but-unknown trials (searches that found the goal) must not count.
    reached[:, n_known:n_known + 3] = True
    return {"known": known, "reached": reached, "order": np.arange(trials)}


def _update(n_known, n_hit, blocks=2, rows=8):
    """One update's outcomes: 2 blocks of 8 rows, 16 lifetimes."""
    return [_block(rows, n_known, n_hit) for _ in range(blocks)]


def test_gate_counts_rows_not_blocks():
    g = LifetimeGate(0.9, 200, 2)
    g.observe([_block(8, 10, 7)], n_max=10, update=1)
    assert g.state_dict()["counts"] == [[10, 7, 0, 0, 0, 0]] * 8
    assert "window=8/200 rows" in g.describe()


def test_trial_kinds_on_the_block_order():
    order = block_order(3, 3)          # [0,0,0, 1,1,1,0, 2,2,2,0,1]
    F, U, R = lifetime.FIRST, lifetime.FOLLOW_UP, lifetime.RETURN
    assert lifetime.trial_kinds(order).tolist() == [F, U, U, F, U, U, R,
                                                    F, U, U, R, R]
    # Another order: a return right after a return, and a repeat that is a
    # follow-up even though the arena was found long before.
    assert lifetime.trial_kinds([0, 1, 0, 1, 1]).tolist() == [F, F, R, R, U]


def test_gate_splits_known_success_into_follow_up_and_return_trials():
    """Constructed on block_order(3, 3). Row 0 reaches every goal; row 1
    reaches its follow-ups but no return; row 2 never finds arena 2's goal.
    The pooled rate (what the gate moves on) is unchanged by the split."""
    order = block_order(3, 3)          # [0,0,0, 1,1,1,0, 2,2,2,0,1]
    reached = np.array([
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 0, 0],
        [1, 1, 0, 1, 0, 1, 1, 0, 0, 0, 1, 1],
    ], dtype=bool)
    # known: the row reached this arena's goal on an earlier trial.
    known = np.zeros_like(reached)
    for b in range(3):
        found = set()
        for t, j in enumerate(order):
            known[b, t] = j in found
            if reached[b, t]:
                found.add(j)
    g = LifetimeGate(0.9, 10, 3)
    g.observe([{"known": known, "reached": reached, "order": order}],
              n_max=10, update=7)
    counts = g.state_dict()["counts"]
    # Row 0: follow-ups 6 known 6 hit; returns 3 known 3 hit; 9 known in all.
    assert counts[0] == [9, 9, 6, 6, 3, 3]
    # Row 1: follow-ups 6 of 6; returns 0 of 3.
    assert counts[1] == [9, 6, 6, 6, 3, 0]
    # Row 2: arena 0 found at t0 (t1 hit, t2 miss), arena 1 at t3 (t4 miss,
    # t5 hit), arena 2 never; returns to 0 at t6 and t10 hit, to 1 at t11 hit.
    assert counts[2] == [7, 5, 4, 2, 3, 3]
    assert g.rate() == pytest.approx(20 / 25)
    assert g.rate_follow() == pytest.approx(14 / 16)
    assert g.rate_return() == pytest.approx(6 / 9)
    assert g.history == [{"update": 7, "n": 3, "rows": 3, "known": 25, "hit": 20,
                          "known_follow": 16, "hit_follow": 14,
                          "known_return": 9, "hit_return": 6}]
    assert "(follow-up 0.875, return 0.667)" in g.describe()
    # Saved with the gate and restored exactly.
    h = LifetimeGate(0.9, 10, 3)
    h.load_state_dict(g.state_dict())
    assert h.state_dict() == g.state_dict()
    old = dict(g.state_dict(), fields=["known", "hit"])
    with pytest.raises(ValueError, match="follow-up and return"):
        LifetimeGate(0.9, 10, 3).load_state_dict(old)


def test_gate_window_of_200_fills_in_12_5_updates():
    g = LifetimeGate(0.9, 200, 2)
    for u in range(1, 13):
        # 12 updates are 192 rows: not full, however good.
        assert not g.observe(_update(10, 10), n_max=10, update=u)
    assert g.n == 2 and len(g.state_dict()["counts"]) == 192
    # The 13th brings 208 rows; the window keeps the last 200 and is full.
    assert g.observe(_update(10, 10), n_max=10, update=13)
    assert g.n == 3


@pytest.mark.parametrize("hit,moves", [(9, True), (8, False)])
def test_gate_moves_only_at_or_above_the_threshold(hit, moves):
    # Success exactly 0.9 moves; 0.8 does not, however long it runs.
    g = LifetimeGate(0.9, 200, 2)
    moved = [g.observe(_update(10, hit), n_max=10, update=u) for u in range(1, 41)]
    assert any(moved) == moves
    if moves:
        # Update 13 fills the first window; the window restarts after each
        # move and fills again 13 updates later.
        assert [u + 1 for u, m in enumerate(moved) if m] == [13, 26, 39]
        assert g.n == 5
    else:
        assert g.n == 2


def test_gate_pools_the_last_200_rows():
    """200 rows at 0.5, then rows at 1.0: the pooled rate over the last 200
    reaches 0.9 when 160 of them are new, not before."""
    g = LifetimeGate(0.9, 200, 2)
    for u in range(25):
        assert not g.observe([_block(8, 10, 5)], n_max=10, update=u)
    for j in range(1, 161):
        moved = g.observe([_block(1, 10, 10)], n_max=10, update=100 + j)
        assert moved == (j == 160), j
    assert g.n == 3


def test_gate_starts_a_new_window_after_a_move_and_stops_at_the_ceiling():
    g = LifetimeGate(0.9, 16, 9)
    assert g.observe(_update(4, 4), n_max=10, update=1)
    assert g.n == 10 and g.state_dict()["counts"] == []
    # Still perfect, but already at the stage's envs.
    for u in range(2, 10):
        assert not g.observe(_update(4, 4), n_max=10, update=u)
    assert g.n == 10
    assert g.arenas(10) == 10 and g.arenas(6) == 6
    assert [m["update"] for m in g.moves] == [1]


def test_a_train_store_continuation_takes_its_device_from_the_resume_point(monkeypatch):
    """Paper memory round 12 item 5a: train_store --continue_from takes the
    device from the resume point's config unless --device was typed, so the
    argument's default (cuda) no longer overrides a CPU run on a GPU node.
    The run stops at the encoder load, the first use of the device."""
    import argparse
    from dataclasses import asdict

    import hopfield_nav.train_store as ts
    from hopfield_nav.config import TrainConfig

    class Stop(Exception):
        pass

    seen = []

    def load_encoder(path, device, gain):
        seen.append(device)
        raise Stop

    cfg = TrainConfig()
    cfg.device = "cpu"
    monkeypatch.setattr(ts.resume_io, "load",
                        lambda path, device, kind: {"config": asdict(cfg), "update": 2})
    monkeypatch.setattr(ts, "load_encoder", load_encoder)
    monkeypatch.setattr(ts.torch.cuda, "is_available", lambda: True)   # a GPU node
    for typed in ({"continue_from"}, {"continue_from", "device"}):
        args = argparse.Namespace(continue_from="resume/latest.pt", device="cuda",
                                  _explicit=typed, phase_b_updates=50)
        with pytest.raises(Stop):
            ts.train_store(args)
    assert seen == ["cpu", "cuda"]


def test_gate_never_moves_on_a_window_without_known_trials():
    g = LifetimeGate(0.0, 16, 2)
    for u in range(1, 20):
        assert not g.observe(_update(0, 0), n_max=10, update=u)
    assert g.rate() != g.rate()       # NaN


def test_gate_held_needs_a_full_window_at_the_target():
    g = LifetimeGate(0.9, 32, 10)
    assert not g.held(10)
    g.observe(_update(4, 2), n_max=10, update=1)       # 16 of 32 rows
    assert not g.held(10)
    g.observe(_update(4, 2), n_max=10, update=2)       # 32 of 32
    assert g.held(10) and not g.held(11)
    # The move into the target clears the window, so holding starts over.
    g2 = LifetimeGate(0.0, 16, 9)
    assert g2.observe(_update(4, 4), n_max=10, update=1)
    assert g2.n == 10 and not g2.held(10)
    g2.observe(_update(4, 4), n_max=10, update=2)
    assert g2.held(10)
    # Past the target counts: leaving 3 needed a full window at 3.
    g3 = LifetimeGate(0.0, 16, 3)
    assert g3.observe(_update(4, 4), n_max=10, update=1)
    assert g3.n == 4 and g3.held(3) and not g3.held(4)


def test_gate_state_round_trips_exactly():
    a = LifetimeGate(0.9, 40, 2)
    rng = np.random.default_rng(0)
    for u in range(1, 30):
        k = int(rng.integers(1, 20))
        a.observe([_block(int(rng.integers(1, 9)), k, int(rng.integers(0, k + 1)))],
                  n_max=10, update=u)
    b = LifetimeGate(0.9, 40, 2)
    b.load_state_dict(a.state_dict())
    assert b.state_dict() == a.state_dict()
    for u in range(30, 60):
        o = _update(10, 10)
        assert a.observe(o, n_max=10, update=u) == b.observe(o, n_max=10, update=u)
    assert b.state_dict() == a.state_dict()
    with pytest.raises(ValueError):
        LifetimeGate(0.8, 40, 2).load_state_dict(a.state_dict())


# ---------------------------------------------------------------------------
# Step targets
# ---------------------------------------------------------------------------

def test_step_target_parsing_and_names():
    wave1 = ["1M", "2M", "4M", "8M", "16M", "32M", "64M", "128M", "160M"]
    ts = st.parse_targets(wave1)
    assert ts == [n * 10 ** 6 for n in (1, 2, 4, 8, 16, 32, 64, 128, 160)]
    assert [st.label(t) for t in ts] == wave1
    assert st.filename(16_000_000) == "navigate_s16M.pt"
    assert st.parse_target("500K") == 500_000 and st.label(500_000) == "500K"
    assert st.parse_target("1.5M") == 1_500_000 and st.label(1_500_000) == "1500K"
    assert st.parse_target("1234") == 1234 and st.label(1234) == "1234"
    with pytest.raises(ValueError):
        st.parse_targets(["1M", "1000K"])
    with pytest.raises(ValueError):
        st.parse_target("lots")


def test_each_step_target_is_saved_once_even_when_one_update_crosses_two():
    targets = st.parse_targets(["100", "200", "300", "1000"])
    # Cumulative steps after each update; the third update jumps from 150 to 350
    # across both 200 and 300, and two updates land exactly on a target.
    cum = [0, 100, 150, 350, 900, 1000, 1200]
    saved, written = [], []
    for before, after in zip(cum[:-1], cum[1:]):
        for t in st.crossed(targets, before, after, saved):
            written.append((after, t))
            saved.append(t)
    assert written == [(100, 100), (350, 200), (350, 300), (1000, 1000)]
    assert sorted(saved) == targets and len(set(saved)) == len(saved)
    # A replayed update (a continuation from an earlier resume point) does not
    # write a target again once it is recorded as saved.
    assert st.crossed(targets, 150, 350, saved) == []


# ---------------------------------------------------------------------------
# xi at unit variance
# ---------------------------------------------------------------------------

def test_unit_var_scale_uses_only_the_training_region():
    rng = np.random.default_rng(0)
    npos, d = 40, 6
    phi = np.zeros((npos, npos, d), dtype=np.float32)
    sd = np.array([0.03, 0.5, 2.0, 1.0, 0.1, 0.03], dtype=np.float32)
    phi[:20] = rng.normal(0, 1, (20, npos, d)) * sd     # the training half
    phi[20:] = rng.normal(0, 1, (20, npos, d)) * 50.0   # the held-out half
    scale, info = xi_scale.unit_var_scale(phi, "rect:0,0,20,40")
    assert info["box"] == (0, 20, 0, 40) and info["n_cells"] == 800
    scaled = phi[:20].reshape(-1, d) * scale.numpy()
    assert np.allclose(scaled.std(0), 1.0, atol=1e-4)
    # "anywhere" would include the held-out half, so it is refused (N2).
    with pytest.raises(ValueError, match="training region only"):
        xi_scale.unit_var_scale(phi, "anywhere")


def test_unit_var_scale_floors_a_nearly_silent_element():
    rng = np.random.default_rng(1)
    phi = rng.normal(0, 1, (10, 10, 4)).astype(np.float32)
    phi[..., 3] = 0.0
    scale, info = xi_scale.unit_var_scale(phi, "rect:0,0,10,10")
    assert info["n_floored"] == 1
    med = np.median(phi.reshape(-1, 4).std(0))
    assert float(scale[3]) == pytest.approx(1.0 / (xi_scale.STD_FLOOR * med), rel=1e-5)


def _agent(unit_var: bool, d=8, sensory=5):
    cfg = AgentConfig(hidden_size=16, movement_mode="continuous",
                      hopfield_mode="continuous", input_encoded_state=True,
                      input_hopfield_signal=False, input_prev_reward=True,
                      input_prev_action=True, input_sensory=True,
                      encoded_state_unit_var=unit_var,
                      encoded_state_dim=d if unit_var else 0)
    return NavAgent(cfg, compute_input_dim(cfg, d, sensory)), cfg


def test_the_agent_scales_xi_and_only_xi():
    torch.manual_seed(0)
    plain, _ = _agent(False)
    scaled, _ = _agent(True)
    assert "encoded_state_scale" not in plain.state_dict()
    sd = dict(plain.state_dict())
    s = torch.linspace(0.5, 4.0, 8)
    sd["encoded_state_scale"] = s
    scaled.load_state_dict(sd)
    x = torch.randn(3, 7, compute_input_dim(scaled.cfg, 8, 5))
    # xi sits after current_reward and prev_reward: columns 2..9.
    x_ref = x.clone()
    x_ref[..., 2:10] = x[..., 2:10] * s
    with torch.no_grad():
        _, _, v_scaled, h_scaled = scaled(x)
        _, _, v_ref, h_ref = plain(x_ref)
    assert torch.allclose(v_scaled, v_ref, atol=1e-6)
    assert torch.allclose(h_scaled, h_ref, atol=1e-6)


def test_the_agent_refuses_unit_var_without_xi():
    cfg = AgentConfig(hidden_size=16, input_encoded_state=False,
                      encoded_state_unit_var=True, encoded_state_dim=8)
    with pytest.raises(ValueError, match="encoded_state_unit_var"):
        NavAgent(cfg, 20)


@pytest.mark.parametrize("disp_w", [0.0, 1.0])
def test_accumulated_sup_update_takes_the_same_step(disp_w):
    """Two chunks of 4 rows accumulate to the 8-row minibatch's own step, with
    and without the displacement loss (weight 0 is the B13 setting)."""
    from hopfield_nav.memory import backend as mb
    from hopfield_nav.tests.fixtures import make_collector, make_stub_cfg
    from hopfield_nav.updates.sup import sup_update
    from hopfield_nav.world.env import make_env
    cfg = make_stub_cfg(movement_mode="continuous", input_hopfield_signal=False,
                        input_prev_reward=True, input_prev_action=True,
                        input_sensory=True, novelty_reward=0.3, batch_envs=8,
                        steps_per_rollout=30)
    cfg.agent.memory_backend = "none"
    cfg.agent.input_grid_code = True
    cfg.agent.grid_code_dim = mb.grid_code_dim(cfg)
    cfg.agent.grid_lambdas = list(cfg.vectorhash.lambdas)
    cfg.env.distal_amp = 1.0
    cfg.env.goal_radius = 1.0
    cfg.agent.aux_disp_weight = disp_w
    collector, agent, _ = make_collector(cfg, seed=0)
    env = make_env(cfg.env, "continuous", seed=5)
    env.set_goal((2, 3))
    torch.manual_seed(0)
    np.random.seed(0)
    r = collector.collect_rollout(
        env, agent, [None] * cfg.batch_envs, allow_store=True, h_rnn=None,
        env_offset=(3, 4), task_mode=True, store_fired_init=None,
        teacher_beta=1.0, teacher_noise_deg=0.0)
    init = {k: v.clone() for k, v in agent.state_dict().items()}
    agent.train()
    outs, params = [], []
    for chunks in (1, 2):
        agent.load_state_dict(init)
        opt = torch.optim.SGD(agent.parameters(), lr=0.1)
        torch.manual_seed(1)
        outs.append(sup_update(agent, [r], cfg.ppo, opt, epochs=1,
                               n_minibatches=1, accum_chunks=chunks))
        params.append({k: v.detach().clone() for k, v in agent.named_parameters()})
    for k in params[0]:
        assert torch.allclose(params[0][k], params[1][k], atol=1e-6, rtol=1e-5), k
    for key in ("act_nll", "disp_loss", "value_loss", "grad_norm",
                "dir_err_known_deg", "dir_err_search_deg"):
        assert outs[1][key] == pytest.approx(outs[0][key], rel=1e-5, abs=1e-6), key
    assert outs[1]["accum_chunks"] == 2.0


# ---------------------------------------------------------------------------
# End to end: stream lifetimes, k, the gate, xi scale, step targets, continue
# ---------------------------------------------------------------------------

def _run(args, env, timeout=900):
    proc = subprocess.run([sys.executable, "-m", *args], cwd=REPO_ROOT, env=env,
                          capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        pytest.fail(f"`{' '.join(args[:1])}` exited {proc.returncode}\n"
                    f"{proc.stdout[-4000:]}\n{proc.stderr[-4000:]}")
    return proc


def _train_args(enc, schedule, save):
    from hopfield_nav.tests.golden_task_run import TASK_ARGS
    args = list(TASK_ARGS)
    i = args.index("--input_hopfield_multistep")
    del args[i:i + 2]
    args.remove("--input_hopfield_raw")
    args[args.index("--schedule") + 1] = schedule
    return ["hopfield_nav.train_navigate", "--encoder_checkpoint", str(enc), *args,
            "--distal_amp", "1.0", "--memory_backend", "none",
            "--no-input_hopfield_signal", "--n_train_distractors_max", "0",
            "--envs_per_world", "4", "--env_repeats", "1",
            "--steps_per_rollout", "10", "--eval_every", "1000", "--ckpt_every", "1",
            "--input_encoded_state", "--encoded_state_unit_var",
            "--lifetime_order", "stream", "--lifetime_gate", "0.0",
            "--lifetime_gate_window", "2", "--lifetime_gate_start", "1",
            "--ckpt_step_targets", "40", "80", "120", "160", "400",
            "--place_region", "rect:0,0,20,40",
            "--print_every", "1", "--save_dir", str(save)]


@pytest.fixture(scope="module")
def b13_runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("b13")
    env = dict(os.environ, CLS_RUNS=str(root), WANDB_MODE="disabled",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               PYTHONPATH=str(REPO_ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    enc = root / "enc.pt"
    _run(["encoder_training.save_untrained_encoder", "--encoder-type", "mlp",
          "--out-dim", "8", "--hidden-dim", "32", "--num-hidden-layers", "2",
          "--gain", "5.0", "--lambdas", "3", "4", "--seed", "0", "--out", str(enc)], env)
    sched = "lifetime:{},envs=2,k=2,sup=1,beta=0"
    ref = _run(_train_args(enc, sched.format(5), root / "ref"), env)
    _run(_train_args(enc, sched.format(3), root / "seg"), env)
    cont = _run(["hopfield_nav.train_navigate", "--continue_from",
                 str(root / "seg" / "resume" / "latest.pt"),
                 "--schedule", sched.format(5)], env)
    return root, ref, cont


def _ck(path):
    return torch.load(path, map_location="cpu", weights_only=False)


@pytest.mark.slow
def test_e2e_gate_moves_and_lifetimes_follow_it(b13_runs):
    root, ref, _ = b13_runs
    out = ref.stdout
    assert "MOVED 1 -> 2" in out, out[-3000:]
    assert "u1 lifetime gate: arenas=1" in out
    # Supervised lifetimes ran with no displacement loss and no grid code.
    ck = _ck(root / "ref" / "navigate_u5.pt")
    assert ck["config"]["agent"]["aux_disp_weight"] == 0.0
    assert not ck["config"]["agent"]["input_grid_code"]
    assert ck["lifetime_gate"]["n"] == 2
    assert "encoded_state_scale" in ck["agent_state_dict"]
    assert "xi unit-variance scale over cells" in out


@pytest.mark.slow
def test_e2e_step_targets_are_written_once_each(b13_runs):
    root, ref, _ = b13_runs
    out = ref.stdout
    for lab in ("40", "80", "120", "160"):
        assert out.count(f"step target {lab} reached") == 1, lab
        ck = _ck(root / "ref" / f"navigate_s{lab}.pt")
        assert ck["step_target"] == int(lab)
        assert ck["cum_env_steps"] >= int(lab)


@pytest.mark.slow
def test_e2e_continuation_matches_uninterrupted_weights_and_gate(b13_runs):
    root, _, cont = b13_runs
    assert "Lifetime gate: n=" in cont.stdout
    for u in (4, 5):
        a = _ck(root / "ref" / f"navigate_u{u}.pt")
        b = _ck(root / "seg" / f"navigate_u{u}.pt")
        assert a["lifetime_gate"] == b["lifetime_gate"], u
        assert a["cum_env_steps"] == b["cum_env_steps"]
        for k in a["agent_state_dict"]:
            assert torch.equal(a["agent_state_dict"][k], b["agent_state_dict"][k]), (u, k)
    # The step targets the second segment crossed match the reference's.
    for p in sorted((root / "ref").glob("navigate_s*.pt")):
        a, b = _ck(p), _ck(root / "seg" / p.name)
        assert a["update"] == b["update"]
        for k in a["agent_state_dict"]:
            assert torch.equal(a["agent_state_dict"][k], b["agent_state_dict"][k])


# ---------------------------------------------------------------------------
# Chained Slurm links: cadence, end time, atomic writes (fast)
# ---------------------------------------------------------------------------

def _no_scontrol(*a, **kw):
    raise AssertionError("scontrol must not be called")


NOW = 1_800_000_000.0


def _scontrol(end_text):
    def fake(cmd, **kw):
        return SimpleNamespace(stdout=(
            "JobId=5 JobName=x\n   RunTime=00:01:00 TimeLimit=05:30:00\n"
            f"   StartTime=2026-12-02T10:00:00 EndTime={end_text} Deadline=N/A\n"))
    return fake


def test_due_fires_on_the_cadence_and_never_at_zero():
    assert [u for u in range(1, 11) if link.due(u, 3)] == [3, 6, 9]
    assert not any(link.due(u, 0) for u in range(1, 11))
    assert not any(link.due(u, None) for u in range(1, 11))


def test_link_end_time_takes_a_future_env_var():
    end, src = link.link_end_time(
        {"SLURM_JOB_END_TIME": str(NOW + 600), "SLURM_JOB_ID": "5"},
        run=_no_scontrol, now=NOW)
    assert end == NOW + 600 and src == "SLURM_JOB_END_TIME"


def test_link_end_time_asks_scontrol_without_the_env_var():
    calls = []
    fake = _scontrol("2027-01-15T15:30:00")

    def spy(cmd, **kw):
        calls.append(cmd)
        return fake(cmd, **kw)
    end, src = link.link_end_time({"SLURM_JOB_ID": "5"}, run=spy, now=NOW)
    assert calls == [["scontrol", "show", "job", "5"]]
    assert end == time.mktime(time.strptime("2027-01-15T15:30:00", "%Y-%m-%dT%H:%M:%S"))
    assert "scontrol" in src


@pytest.mark.parametrize("raw", ["0", str(NOW - 1), str(NOW), "nan", "inf", "-inf",
                                 "soon"])
def test_link_end_time_refuses_an_unusable_env_var_inside_slurm(raw):
    """0, past, now, NaN, inf, garbage: none is a finite time in the future.
    Inside a Slurm job with nothing better from scontrol, that fails hard."""
    with pytest.raises(link.LinkEndTimeError, match="no end time in the future"):
        link.link_end_time({"SLURM_JOB_END_TIME": raw}, run=_no_scontrol, now=NOW)
    with pytest.raises(link.LinkEndTimeError):
        link.link_end_time({"SLURM_JOB_END_TIME": raw, "SLURM_JOB_ID": "5"},
                           run=_scontrol("Unknown"), now=NOW)
    # A usable scontrol EndTime rescues a bad env var.
    end, _ = link.link_end_time({"SLURM_JOB_END_TIME": raw, "SLURM_JOB_ID": "5"},
                                run=_scontrol("2027-01-15T15:30:00"), now=NOW)
    assert end > NOW


def test_link_end_time_missing_inside_slurm_fails_hard():
    for fake in (_scontrol("Unknown"), _scontrol("2020-01-01T00:00:00"),
                 lambda cmd, **kw: SimpleNamespace(stdout="")):
        with pytest.raises(link.LinkEndTimeError):
            link.link_end_time({"SLURM_JOB_ID": "5"}, run=fake, now=NOW)

    def broken(cmd, **kw):
        raise FileNotFoundError("scontrol")
    with pytest.raises(link.LinkEndTimeError, match="scontrol show job 5 failed"):
        link.link_end_time({"SLURM_JOB_ID": "5"}, run=broken, now=NOW)


def test_link_end_time_outside_slurm_is_inactive():
    end, why = link.link_end_time({}, run=_no_scontrol, now=NOW)
    assert end is None and "not in a Slurm job" in why


def test_atomic_torch_save_leaves_no_temp(tmp_path):
    # Its own directory: the package's conftest puts a store root in tmp_path.
    d = tmp_path / "ck"
    d.mkdir()
    p = d / "a.pt"
    link.atomic_torch_save({"x": 1}, str(p))
    assert torch.load(p) == {"x": 1}
    assert [f.name for f in d.iterdir()] == ["a.pt"]


def test_atomic_torch_save_writes_the_bytes_of_a_direct_save(tmp_path):
    """torch.save names the zip's entries after the file's base name, so the
    atomic path must keep it (N5): same entry names, same bytes."""
    import zipfile
    obj = {"agent_state_dict": {"w": torch.arange(12.0).reshape(3, 4)},
           "update": 5, "cum_env_steps": 1234}
    (tmp_path / "direct").mkdir()
    (tmp_path / "atomic").mkdir()
    direct = tmp_path / "direct" / "navigate_u5.pt"
    atomic = tmp_path / "atomic" / "navigate_u5.pt"
    torch.save(obj, direct)
    link.atomic_torch_save(obj, str(atomic))
    names = zipfile.ZipFile(direct).namelist()
    assert names == zipfile.ZipFile(atomic).namelist()
    assert names[0].startswith("navigate_u5/")
    assert direct.read_bytes() == atomic.read_bytes()


@pytest.mark.parametrize("exc", [KeyboardInterrupt(), OSError(28, "No space left on device")],
                         ids=["interrupt", "disk_full"])
def test_atomic_torch_save_keeps_the_old_file_and_no_temp_when_a_write_fails(tmp_path, exc):
    d = tmp_path / "ck"
    d.mkdir()
    p = d / "a.pt"
    link.atomic_torch_save({"x": 1}, str(p))

    def fails(obj, f):
        with open(f, "wb") as fh:
            fh.write(b"torn")
        raise exc
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(link.torch, "save", fails)
        with pytest.raises(type(exc)) as got:
            link.atomic_torch_save({"x": 2}, str(p))
    assert got.value is exc                         # the original, raised again
    assert torch.load(p) == {"x": 1}
    assert not (d / ".a.pt.partial").exists()
    assert [f.name for f in d.iterdir()] == ["a.pt"]


def test_atomic_torch_save_reuses_the_temp_a_sigkill_left(tmp_path):
    """A SIGKILL during torch.save runs no cleanup and leaves a torn file in
    the temporary directory; the next save writes over it and removes it."""
    d = tmp_path / "ck"
    d.mkdir()
    p = d / "a.pt"
    link.atomic_torch_save({"x": 1}, str(p))
    (d / ".a.pt.partial").mkdir()
    (d / ".a.pt.partial" / "a.pt").write_bytes(b"torn")
    assert torch.load(p) == {"x": 1}
    link.atomic_torch_save({"x": 3}, str(p))
    assert torch.load(p) == {"x": 3}
    assert [f.name for f in d.iterdir()] == ["a.pt"]


# ---------------------------------------------------------------------------
# End to end: --ckpt_every 0 with --resume_every, the link exit and its
# continuation, and --stop_at_gate_n (slow, CPU)
# ---------------------------------------------------------------------------

def _set(args, flag, value):
    """Set the last ``flag`` in ``args`` (the one argparse keeps)."""
    args = list(args)
    i = len(args) - 1 - args[::-1].index(flag)
    args[i + 1] = value
    return args


def _values(args, flag, *values):
    """Replace the values of the first ``flag`` in ``args`` with ``values``."""
    args = list(args)
    i = args.index(flag) + 1
    j = i
    while j < len(args) and not args[j].startswith("--"):
        j += 1
    return args[:i] + list(values) + args[j:]


def _refused(args, env):
    return subprocess.run([sys.executable, "-m", *args], cwd=REPO_ROOT, env=env,
                          capture_output=True, text=True, timeout=600)


@pytest.fixture(scope="module")
def b13_link_runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("b13_link")
    env = dict(os.environ, CLS_RUNS=str(root), WANDB_MODE="disabled",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               PYTHONPATH=str(REPO_ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    enc = root / "enc.pt"
    _run(["encoder_training.save_untrained_encoder", "--encoder-type", "mlp",
          "--out-dim", "8", "--hidden-dim", "32", "--num-hidden-layers", "2",
          "--gain", "5.0", "--lambdas", "3", "4", "--seed", "0", "--out", str(enc)], env)
    sched = "lifetime:5,envs=2,k=2,sup=1,beta=0"

    def off_args(save):
        a = _train_args(enc, sched, save)
        a = _set(a, "--ckpt_every", "0")
        a = _set(a, "--eval_every", "4")
        return a + ["--resume_every", "2"]

    out = {"root": root}
    out["ref"] = _run(off_args(root / "ref"), env)
    # A link whose job ends in a minute, inside the 5 minute margin: it stops
    # after u1.
    near = dict(env, SLURM_JOB_END_TIME=str(int(time.time()) + 60))
    out["link1"] = _run(off_args(root / "link") + ["--exit_before_slurm_end_min", "5"],
                        near)
    out["link1_files"] = sorted(p.name for p in (root / "link").iterdir())
    far = dict(env, SLURM_JOB_END_TIME=str(int(time.time()) + 10 ** 6))
    out["link2"] = _run(["hopfield_nav.train_navigate", "--continue_from",
                         str(root / "link" / "resume" / "latest.pt"),
                         "--schedule", sched], far)
    out["gate"] = _run(_train_args(enc, sched, root / "gate")
                       + ["--stop_at_gate_n", "2"], env)
    out["tgt"] = _run(_values(_train_args(enc, sched, root / "tgt"),
                              "--ckpt_step_targets", "40", "80")
                      + ["--stop_at_last_step_target"], env)
    # N3: a job that died after the stop wrote the resume point and before
    # navigate_final.pt. Its next link resumes from that point.
    for name in ("gate", "tgt"):
        final = root / name / "navigate_final.pt"
        shutil.copy(final, root / f"{name}_final_first.pt")
        final.unlink()
        out[f"{name}_resumed"] = _run(
            ["hopfield_nav.train_navigate", "--continue_from",
             str(root / name / "resume" / "latest.pt")], env)
    out["bad"] = _refused(_set(_train_args(enc, sched, root / "bad"),
                               "--ckpt_every", "0"), env)
    # N4: inside a Slurm job (the env var is set) with no usable end time.
    out["bad_end"] = _refused(
        _train_args(enc, sched, root / "bad_end") + ["--exit_before_slurm_end_min", "5"],
        dict(env, SLURM_JOB_END_TIME="0", SLURM_JOB_ID=""))
    # N2: xi's scale over a region that is not a rect.
    out["bad_region"] = _refused(
        _set(_train_args(enc, sched, root / "bad_region"), "--place_region", "anywhere"),
        env)
    # The gate's follow-up and return split needs k= in the lifetime stage.
    out["bad_k"] = _refused(_train_args(enc, "lifetime:5,envs=2,sup=1,beta=0",
                                        root / "bad_k"), env)
    return out


@pytest.mark.slow
def test_e2e_ckpt_every_0_keeps_evals_targets_and_the_resume_point(b13_link_runs):
    r = b13_link_runs
    ref = r["root"] / "ref"
    assert not list(ref.glob("navigate_u*.pt"))
    assert sorted(p.name for p in ref.glob("navigate_s*.pt")) == [
        "navigate_s120.pt", "navigate_s160.pt", "navigate_s40.pt", "navigate_s400.pt",
        "navigate_s80.pt"]
    assert "[navigate_u4]" in r["ref"].stdout          # the eval at --eval_every 4
    assert _ck(ref / "resume" / "latest.pt")["update"] == 4   # --resume_every 2
    assert "TRAINING_DONE reason=schedule_end u=5" in r["ref"].stdout
    assert (ref / "navigate_final.pt").exists()
    assert not list(ref.rglob("*.partial"))
    # The gate counts rows: 2 blocks of 2 rows per update.
    assert "u1 lifetime gate: arenas=1 | n=2 window=0/2 rows" in r["ref"].stdout


@pytest.mark.slow
def test_e2e_ckpt_every_0_needs_resume_every(b13_link_runs):
    bad = b13_link_runs["bad"]
    assert bad.returncode == 2
    assert "--ckpt_every 0" in bad.stderr and "--resume_every" in bad.stderr


@pytest.mark.slow
def test_e2e_link_exit_writes_the_resume_point_and_exits_0(b13_link_runs):
    r = b13_link_runs
    out = r["link1"].stdout
    assert "LINK_DONE u=1 " in out and "TRAINING_DONE" not in out
    assert "Link exit: the job ends at" in out
    # No final eval and no final checkpoint: the run is not finished.
    assert "after_navigate" not in out
    assert "navigate_final.pt" not in r["link1_files"]
    assert not [f for f in r["link1_files"] if f.endswith(".partial")]
    assert "TRAINING_DONE reason=schedule_end u=5" in r["link2"].stdout


@pytest.mark.slow
def test_e2e_link_continuation_matches_the_uninterrupted_run(b13_link_runs):
    root = b13_link_runs["root"]
    a = _ck(root / "ref" / "resume" / "latest.pt")
    b = _ck(root / "link" / "resume" / "latest.pt")
    assert a["update"] == b["update"] == 4
    for k in a["agent_state_dict"]:
        assert torch.equal(a["agent_state_dict"][k], b["agent_state_dict"][k]), k
    sa, sb = a["optimizer_state_dict"]["state"], b["optimizer_state_dict"]["state"]
    assert sa.keys() == sb.keys()
    for i in sa:
        for k in sa[i]:
            assert torch.equal(sa[i][k], sb[i][k]), (i, k)
    for key in ("lifetime_gate", "step_targets_saved", "cum_env_steps", "cum_episodes"):
        assert a[key] == b[key], key
    fa, fb = _ck(root / "ref" / "navigate_final.pt"), _ck(root / "link" / "navigate_final.pt")
    for k in fa["agent_state_dict"]:
        assert torch.equal(fa["agent_state_dict"][k], fb["agent_state_dict"][k]), k
    for p in sorted((root / "ref").glob("navigate_s*.pt")):
        x, y = _ck(p), _ck(root / "link" / p.name)
        assert x["update"] == y["update"]
        for k in x["agent_state_dict"]:
            assert torch.equal(x["agent_state_dict"][k], y["agent_state_dict"][k])


@pytest.mark.slow
def test_e2e_stop_at_gate_n_after_one_full_window(b13_link_runs):
    out = b13_link_runs["gate"].stdout
    # The gate moves from 1 to 2 at u1; u2's 4 rows fill the window of 2 at n=2.
    assert "MOVED 1 -> 2" in out
    assert "stopping at u2: the curriculum gate reached 2 arenas" in out
    assert "TRAINING_DONE reason=gate_held_2 u=2" in out
    assert (b13_link_runs["root"] / "gate_final_first.pt").exists()


@pytest.mark.slow
@pytest.mark.parametrize("name,reason,stop_line", [
    ("tgt", "last_step_target",
     "already stopped: cum_env_steps={} at u2 reached the last step target 80"),
    ("gate", "gate_held_2",
     "already stopped: the curriculum gate at u2 held 2 arenas for a full window"),
])
def test_e2e_a_stopped_run_resumed_runs_no_further_update(b13_link_runs, name, reason,
                                                          stop_line):
    """N3: the stop wrote the resume point at u2, then the job died before
    navigate_final.pt. The resumed segment writes the final checkpoint from
    u2's weights and trains no update 3."""
    r, root = b13_link_runs, b13_link_runs["root"]
    first, again = r[name].stdout, r[f"{name}_resumed"].stdout
    assert "stopping at u2:" in first
    assert f"TRAINING_DONE reason={reason} u=2" in first
    resume = _ck(root / name / "resume" / "latest.pt")
    assert resume["update"] == 2
    assert stop_line.format(resume["cum_env_steps"]) in again, again[-3000:]
    assert f"TRAINING_DONE reason={reason} u=2 " in again
    assert "u3(" not in again and "u3 " not in again
    assert not (root / name / "navigate_u3.pt").exists()
    a = _ck(root / f"{name}_final_first.pt")["agent_state_dict"]
    b = _ck(root / name / "navigate_final.pt")["agent_state_dict"]
    assert a.keys() == b.keys()
    for k in a:
        assert torch.equal(a[k], b[k]), k


@pytest.mark.slow
def test_e2e_link_exit_without_a_usable_end_time_inside_slurm_exits_2(b13_link_runs):
    bad = b13_link_runs["bad_end"]
    assert bad.returncode == 2, bad.stdout[-2000:] + bad.stderr[-2000:]
    assert "no end time in the future" in bad.stderr
    assert "SLURM_JOB_END_TIME='0'" in bad.stderr


@pytest.mark.slow
def test_e2e_unit_var_refuses_a_region_that_is_not_a_rect(b13_link_runs):
    bad = b13_link_runs["bad_region"]
    assert bad.returncode == 2, bad.stdout[-2000:] + bad.stderr[-2000:]
    assert "--place_region must be rect:X0,Y0,W,H" in bad.stderr
    assert "'anywhere'" in bad.stderr


@pytest.mark.slow
def test_e2e_the_gate_refuses_a_lifetime_stage_without_k(b13_link_runs):
    bad = b13_link_runs["bad_k"]
    assert bad.returncode == 2, bad.stdout[-2000:] + bad.stderr[-2000:]
    assert "give k= in ['lifetime:5,envs=2,sup=1,beta=0']" in bad.stderr


# ---------------------------------------------------------------------------
# End to end: --lifetime_order stream with --arena_stream (slow, CPU)
# ---------------------------------------------------------------------------

GEN_ARGS = ["--env_generator", "--wall_seeds", "0,10000000", "--place_margin", "1",
            "--goal_val_frac", "0.2", "--refresh_place", "1", "--refresh_wall", "1",
            "--refresh_goal", "1", "--wall_resolution", "1"]


def _stream_args(enc, schedule, save):
    """``_train_args`` on a 132 x 132 scaffold, whose left half holds the
    generator's 4 train and 2 validation arenas of size 4 (the 12 x 12 one
    of lambdas 3 and 4 does not)."""
    a = _values(_train_args(enc, schedule, save), "--lambdas", "11", "12")
    return _set(a, "--place_region", "rect:0,0,66,132") + GEN_ARGS


@pytest.fixture(scope="module")
def b13_stream_runs(tmp_path_factory):
    """A drawn run of 3 updates, its stream, and a 5 update run on that stream,
    so updates 4 and 5 read lines 1 and 2 again."""
    from analysis.paper_memory.stream import export, stream_path
    root = tmp_path_factory.mktemp("b13_stream")
    env = dict(os.environ, CLS_RUNS=str(root), WANDB_MODE="disabled",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               PYTHONPATH=str(REPO_ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    enc = root / "enc.pt"
    _run(["encoder_training.save_untrained_encoder", "--encoder-type", "mlp",
          "--out-dim", "8", "--hidden-dim", "32", "--num-hidden-layers", "2",
          "--gain", "5.0", "--lambdas", "11", "12", "--seed", "0", "--out", str(enc)],
         env)
    sched = "lifetime:{},envs=2,k=2,sup=1,beta=0"
    _run(_stream_args(enc, sched.format(3), root / "drawn"), env)
    export(7, root / "streams", run_dir=root / "drawn", n_updates=3)
    path = stream_path(7, root / "streams")
    run = _run(_stream_args(enc, sched.format(5), root / "streamed")
               + ["--arena_stream", str(path)], env)
    return root, path, run


_STREAM_LINE = re.compile(r"u(\d+) stream lifetimes: line=(\d+) n=(\d+) "
                          r"envs=(\S+) (\S+) hashes=(\w+),(\w+)")


@pytest.mark.slow
def test_e2e_stream_lifetimes_are_the_stream_s_blocks_in_index_order(b13_stream_runs):
    """Item 6: with 4 envs and envs=2, the two lifetimes of each update take
    envs [0, n) and [2, 2 + n), and their arenas are the first n of
    ``Stream.lifetimes(u, 2)``'s two blocks, past the stream's last line too."""
    from analysis.paper_memory.stream import Stream
    from hopfield_nav.world.arena_stream import (ARENA_HASHES_NAME, read_hash_log,
                                                 specs_hash)
    root, path, run = b13_stream_runs
    stream = Stream.load(7, path)
    assert len(stream) == 3
    found = {int(m.group(1)): m for m in _STREAM_LINE.finditer(run.stdout)}
    assert sorted(found) == [1, 2, 3, 4, 5], run.stdout[-3000:]
    for u, m in found.items():
        line, n = int(m.group(2)), int(m.group(3))
        assert line == stream.line(u) == (u - 1) % 3 + 1
        envs = [[int(e) for e in m.group(g).split(",")] for g in (4, 5)]
        assert envs == [list(range(0, n)), list(range(2, 2 + n))], u
        blocks = stream.lifetimes(u, 2)
        assert [m.group(6), m.group(7)] == [specs_hash(b[:n]) for b in blocks], u
    # The gate starts at 1 arena and moves to 2 after u1.
    assert found[1].group(3) == "1" and found[5].group(3) == "2"
    log = read_hash_log(root / "streamed" / ARENA_HASHES_NAME)
    assert sorted(log) == [1, 2, 3, 4, 5]
    for u in log:
        assert log[u]["hash"] == stream.update_hash(u)
        assert log[u]["content"] == stream.content_digest(u)
