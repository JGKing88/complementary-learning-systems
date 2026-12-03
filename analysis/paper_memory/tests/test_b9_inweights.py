"""B9 and B12: the in-weights agents and their two pretrainings (runbook 4.2).

B9 is Agent-HaSH's controller network without memory, pretrained by
``train_navigate``'s supervised stages: one arena and one episode per
lifetime, labels straight at the goal from the first step, the value head on
PPO's own returns. B12 starts the same agent from Agent-HaSH's trained
controller (``policy/controller_transplant.py``).

The fast tests run on CPU without a scaffold. One loads Agent-HaSH's s42
checkpoint from the pool (4.5 MB, no scaffold). The slow tests train a tiny
model end to end through ``train_navigate`` on CPU.
"""
from __future__ import annotations

import copy
import os
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

from hopfield_nav.config import TrainConfig
from hopfield_nav.evaluation.checkpoint_io import cfg_from_checkpoint
from hopfield_nav.policy import channels
from hopfield_nav.policy import controller_transplant as ct
from hopfield_nav.policy.action_head import action_bounds_from
from hopfield_nav.policy.agent import NavAgent, compute_input_dim
from hopfield_nav.rollout import lifetime
from hopfield_nav.training import inweights
from hopfield_nav.training.stages import parse_schedule
from hopfield_nav.updates.ppo import compute_gae

REPO_ROOT = Path(__file__).resolve().parents[3]
S42 = Path("/orcd/pool/003/jackking/cls_runs/agent_ckpts/"
           "navigate_embw_E4a95m2p_gseh_s42/navigate_final.pt")
# float32 rounding of a unit vector times 0.95: a few ulps of 0.95 (6e-8).
LABEL_TOL = 1e-6


# ---------------------------------------------------------------------------
# The teacher's "goal" mode
# ---------------------------------------------------------------------------

def _teacher_cfg(mode: str, *, steps=40, size=10):
    from hopfield_nav.tests.fixtures import make_stub_cfg
    cfg = make_stub_cfg(movement_mode="continuous", input_hopfield_signal=False,
                        input_prev_reward=True, input_prev_action=True,
                        input_sensory=True, novelty_reward=0.3, batch_envs=8,
                        steps_per_rollout=steps)
    cfg.agent.memory_backend = "none"
    cfg.env.size = size
    cfg.env.distal_amp = 1.0
    cfg.env.goal_radius = 1.0
    cfg.env.min_action_norm = 0.5
    cfg.env.max_action_norm = 1.0
    cfg.teacher_mode = mode
    cfg.label_speed_frac = 0.9
    return cfg


def _teacher_rollout(mode: str, *, beta: float, noise: float, goal=(7, 2),
                     seed=0, steps=40, frac=0.9):
    from hopfield_nav.tests.fixtures import make_collector
    from hopfield_nav.world.env import make_env
    cfg = _teacher_cfg(mode, steps=steps)
    cfg.label_speed_frac = frac
    collector, agent, _ = make_collector(cfg, seed=0)
    env = make_env(cfg.env, "continuous", seed=5)
    env.set_goal(goal)
    torch.manual_seed(seed)
    np.random.seed(seed)
    r = collector.collect_rollout(
        env, agent, [None] * cfg.batch_envs, allow_store=True, h_rnn=None,
        env_offset=(3, 4), task_mode=True, store_fired_init=None,
        ends_on_goal=True, freeze_done_state=True,
        teacher_beta=beta, teacher_noise_deg=noise)
    return cfg, r


@pytest.mark.parametrize("frac,speed", [(0.9, 0.95), (0.5, 0.75)])
def test_goal_labels_point_at_the_goal_from_the_first_step(frac, speed):
    """Student driving (beta 0): every labelled step's label is the unit
    vector to the goal times lo + label_speed_frac (hi - lo) cells (0.95 at
    0.9, 0.75 at 0.5, steps of 0.5 to 1), including step 0 and every step
    before the row first touches the goal."""
    cfg, r = _teacher_rollout("goal", beta=0.0, noise=30.0, frac=frac)
    assert cfg.label_speed_frac == frac
    lab = r.teacher_move_action                    # (B, T, 2)
    gd = r.goal_disp                               # (B, T, 2), goal - position
    m = (r.move_label_mask * r.alive_mask) > 0
    assert m[:, 0].all(), "every row's first step is labelled"
    norm = gd.norm(dim=-1, keepdim=True)
    want = speed * gd / norm
    err = (lab - want).norm(dim=-1)[m]
    assert float(err.max()) <= LABEL_TOL, float(err.max())
    length = lab.norm(dim=-1)[m]
    assert float((length - speed).abs().max()) <= LABEL_TOL
    # Steps before the first touch are labelled at the goal too: the rows
    # are never "known" on those steps.
    pre = m & (r.goal_known == 0)
    assert int(pre.sum()) > 0
    assert float((lab - want).norm(dim=-1)[pre].max()) <= LABEL_TOL


def test_search_then_goal_labels_differ_before_the_touch():
    """The old mode searches before the touch, so the new mode is what puts
    the labels at the goal (the comparison above is not vacuous)."""
    _, r = _teacher_rollout("search_then_goal", beta=0.0, noise=30.0)
    gd = r.goal_disp
    want = 0.95 * gd / gd.norm(dim=-1, keepdim=True)
    pre = ((r.move_label_mask * r.alive_mask) > 0) & (r.goal_known == 0)
    off = (r.teacher_move_action - want).norm(dim=-1)[pre]
    assert float(off.max()) > 0.1


def test_teacher_driving_walks_the_straight_line_and_never_meets_a_wall():
    """Teacher driving without noise: each step shortens the distance to the
    goal by exactly 0.95 cells, so no move is clipped by the arena's edge.
    The arena is an open square [0, size-1]^2 and the goal lies inside it,
    so the straight segment from any start to the goal stays inside: the
    teacher has no walls to handle."""
    _, r = _teacher_rollout("goal", beta=1.0, noise=0.0)
    d = r.goal_disp.norm(dim=-1)                   # (B, T)
    alive = r.alive_mask > 0
    both = alive[:, :-1] & alive[:, 1:]
    assert int(both.sum()) > 10
    step = (d[:, :-1] - d[:, 1:])[both]
    # Positions are float32 of magnitude <= 9: one rounding is 1e-6.
    assert float((step - 0.95).abs().max()) <= 2e-6, step
    # Every row arrives once. goal_reached stays set on the frozen steps
    # after the arrival, so count it on alive steps only. The arrival step
    # is the first within the goal radius, and its move is not a label.
    hit = r.goal_reached * r.alive_mask
    assert (hit.sum(1) == 1).all()
    t_hit = hit.argmax(1)
    for b in range(d.shape[0]):
        t = int(t_hit[b])
        assert float(d[b, t]) < 1.0 <= float(d[b, :t].min()) if t else True
        assert r.move_label_mask[b, t] == 0


# ---------------------------------------------------------------------------
# Single-arena episodes, the state reset every episode
# ---------------------------------------------------------------------------

class _RecordingCollector:
    def __init__(self, inner):
        self.inner = inner
        self.B = inner.B
        self.cfg = inner.cfg
        self.device = inner.device
        self.h_in = []

    def collect_rollout(self, *a, **kw):
        self.h_in.append(kw.get("h_rnn"))
        return self.inner.collect_rollout(*a, **kw)


def test_each_lifetime_is_one_episode_in_one_arena_from_a_zero_state():
    from hopfield_nav.tests.fixtures import make_collector
    from hopfield_nav.world.env import make_env
    # 20 stream arenas per update, cut into blocks of one: 20 lifetimes.
    assert lifetime.stream_lifetimes(20, 1, 1) == [[i] for i in range(20)]
    assert lifetime.block_order(1, 1) == [0]
    cfg = _teacher_cfg("goal", steps=12)
    collector, agent, _ = make_collector(cfg, seed=0)
    rec = _RecordingCollector(collector)
    for j in range(3):
        env = make_env(cfg.env, "continuous", seed=10 + j)
        env.set_goal((2 + j, 7))
        rs, order = lifetime.run_lifetime(
            rec, agent, [env], [(3, 4)], n_envs=1, iters=1, epsilon=0.0,
            teacher_beta=0.0, teacher_noise_deg=30.0, k=1)
        assert order == [0] and len(rs) == 1
        r = rs[0]
        # One episode per row: alive is a prefix, at most one arrival, and
        # nothing alive after it.
        alive = r.alive_mask
        assert torch.equal(alive, torch.cummin(alive, dim=1).values)
        # goal_reached stays set on the frozen steps after the arrival.
        g = r.goal_reached * alive
        assert (g.sum(1) <= 1).all()
        for b in range(alive.shape[0]):
            if g[b].any():
                t = int(g[b].argmax())
                assert alive[b, t + 1:].sum() == 0
    # Every lifetime's only trial started from a fresh (zero) state.
    assert rec.h_in == [None, None, None]


def test_the_update_replays_each_episode_from_a_zero_state():
    """sup_update forwards each packed episode from h = 0: that replay
    gives the values the collector saw while it ran the episode."""
    from hopfield_nav.tests.fixtures import make_collector
    from hopfield_nav.world.env import make_env
    cfg = _teacher_cfg("goal", steps=12)
    collector, agent, _ = make_collector(cfg, seed=0)
    env = make_env(cfg.env, "continuous", seed=3)
    env.set_goal((6, 6))
    rs, _ = lifetime.run_lifetime(collector, agent, [env], [(3, 4)], n_envs=1,
                                  iters=1, epsilon=0.0, teacher_beta=0.0, k=1)
    p = lifetime.pack(rs, keep_bootstrap=True)
    with torch.no_grad():
        _, _, v, _ = agent(p.obs)
    a = p.alive_mask > 0
    assert torch.allclose(v[a], p.values[a], atol=1e-5)


# ---------------------------------------------------------------------------
# The value head's targets: PPO's own returns
# ---------------------------------------------------------------------------

def test_pack_keeps_the_bootstrap_only_for_one_trial():
    _, r = _teacher_rollout("goal", beta=0.0, noise=30.0, steps=6)
    assert lifetime.pack([r]).bootstrap_value.abs().sum() == 0
    kept = lifetime.pack([r], keep_bootstrap=True)
    assert torch.equal(kept.bootstrap_value, r.bootstrap_value)
    with pytest.raises(ValueError, match="one trial"):
        lifetime.pack([r, r], keep_bootstrap=True)


def test_ppo_value_targets_equal_ppo_returns_on_the_episode():
    """With keep_bootstrap and PPO's lambda, the targets sup_update fits are
    the returns ppo_update would compute on the same rollout, bit for bit.
    The default ("mc") differs on rows that ran out of steps."""
    cfg, r = _teacher_rollout("goal", beta=0.0, noise=30.0, steps=6)
    gamma, lam = cfg.ppo.gamma, cfg.ppo.gae_lambda
    assert (gamma, lam) == (0.99, 0.95)
    _, ppo_ret = compute_gae(r.rewards, r.values, r.bootstrap_value, gamma, lam,
                             alive=r.alive_mask)
    p = lifetime.pack([r], keep_bootstrap=True)
    _, sup_ret = compute_gae(p.rewards, p.values, p.bootstrap_value, gamma, lam,
                             alive=p.alive_mask)
    a = r.alive_mask > 0
    L = p.obs.shape[1]
    assert torch.equal(sup_ret[a[:, :L]], ppo_ret[a])
    # Some row ran out of steps, and there the old targets differ.
    trunc = r.alive_mask[:, -1] > 0
    assert trunc.any()
    q = lifetime.pack([r])
    _, mc_ret = compute_gae(q.rewards, q.values, q.bootstrap_value, gamma, 1.0,
                            alive=q.alive_mask)
    assert not torch.equal(mc_ret[trunc], sup_ret[trunc])


# ---------------------------------------------------------------------------
# label_speed_frac in the config and the checkpoint
# ---------------------------------------------------------------------------

def test_label_speed_frac_and_teacher_mode_in_the_config():
    from hopfield_nav import train_navigate as tn
    p = tn.build_parser()
    args = p.parse_args(["--encoder_checkpoint", "x.pt", "--teacher_mode", "goal",
                         "--label_speed_frac", "0.9", "--sup_value_targets", "ppo",
                         "--schedule", "lifetime:3,envs=1,k=1,sup=1,beta=0"])
    cfg = TrainConfig()
    tn.apply_args(cfg, args, set(tn.CFG_FIELDS))
    assert (cfg.teacher_mode, cfg.label_speed_frac, cfg.sup_value_targets) == (
        "goal", 0.9, "ppo")
    d = asdict(cfg)                                # what a checkpoint stores
    assert d["label_speed_frac"] == 0.9 and d["teacher_mode"] == "goal"
    back = cfg_from_checkpoint(d)
    assert back.label_speed_frac == 0.9 and back.teacher_mode == "goal"
    assert back.sup_value_targets == "ppo"
    # Defaults change no existing run.
    assert TrainConfig().teacher_mode == "search_then_goal"
    assert TrainConfig().label_speed_frac == 0.9
    assert TrainConfig().sup_value_targets == "mc"


# ---------------------------------------------------------------------------
# The trainer's checks
# ---------------------------------------------------------------------------

class _Fail(Exception):
    pass


def _fail(msg):
    raise _Fail(msg)


def _check(cfg, sched, **kw):
    inweights.check(cfg, parse_schedule(sched), _fail, **kw)


GOOD = "lifetime:3,envs=1,k=1,sup=1,beta=0"


def _b9_cfg():
    cfg = TrainConfig()
    cfg.teacher_mode, cfg.sup_value_targets = "goal", "ppo"
    cfg.agent.input_encoded_state = False      # AgentConfig's default is True
    return cfg


def test_check_accepts_the_b9_settings():
    _check(_b9_cfg(), GOOD)


@pytest.mark.parametrize("frac", [0.0, 1.0, -0.1, 1.5])
def test_check_refuses_a_label_speed_at_the_ends(frac):
    cfg = _b9_cfg()
    cfg.label_speed_frac = frac
    with pytest.raises(_Fail, match="strictly between"):
        _check(cfg, GOOD)


def test_check_refuses_teacher_knobs_without_a_sup_stage():
    with pytest.raises(_Fail, match="--teacher_mode goal, --sup_value_targets ppo: "):
        _check(_b9_cfg(), "lifetime:3,envs=1,k=1")


def test_a_fork_into_a_schedule_without_sup_drops_the_inherited_knobs():
    """A --load_checkpoint fork of a B9 checkpoint into PPO (no sup=1 stage):
    the inherited teacher knobs act on nothing, so they return to their
    defaults; the same knobs typed on the fork's command line are refused."""
    cfg = _b9_cfg()
    cfg.label_speed_frac = 0.5
    _check(cfg, "lifetime:3,envs=1,k=1", load_checkpoint="p.pt", typed=set())
    assert (cfg.teacher_mode, cfg.label_speed_frac, cfg.sup_value_targets) == (
        "search_then_goal", 0.9, "mc")
    with pytest.raises(_Fail, match="--teacher_mode goal: "):
        _check(_b9_cfg(), "lifetime:3,envs=1,k=1", load_checkpoint="p.pt",
               typed={"teacher_mode"})
    # A fork that keeps a sup=1 stage keeps them.
    cfg = _b9_cfg()
    _check(cfg, GOOD, load_checkpoint="p.pt", typed=set())
    assert (cfg.teacher_mode, cfg.sup_value_targets) == ("goal", "ppo")


@pytest.mark.parametrize("sched", ["lifetime:3,envs=2,k=1,sup=1,beta=0",
                                   "lifetime:3,envs=1,k=2,sup=1,beta=0",
                                   "task:3,visits=2,sup=1,beta=0"])
def test_check_refuses_ppo_targets_on_more_than_one_trial(sched):
    with pytest.raises(_Fail, match="one arena and one trial"):
        _check(_b9_cfg(), sched)


def test_check_refuses_xi_last_without_xi():
    cfg = _b9_cfg()
    cfg.agent.encoded_state_last = True
    with pytest.raises(_Fail, match="input_encoded_state"):
        _check(cfg, GOOD)


@pytest.mark.parametrize("aux", ["aux_goal_weight", "aux_disp_weight"])
def test_check_refuses_xi_last_with_the_grid_codes_aux_losses(aux):
    """updates/ppo.py reads the grid code as the last ng input columns for the
    auxiliary goal and displacement losses; xi last would put xi there."""
    cfg = _b9_cfg()
    cfg.agent.input_encoded_state = cfg.agent.encoded_state_last = True
    cfg.agent.input_grid_code = True
    _check(copy.deepcopy(cfg), GOOD)                  # no aux loss: accepted
    setattr(cfg.agent, aux, 0.1)
    with pytest.raises(_Fail, match="read xi"):
        _check(copy.deepcopy(cfg), GOOD)
    cfg.agent.encoded_state_last = False              # xi third: accepted
    _check(cfg, GOOD)


def test_xi_last_puts_xi_after_the_grid_code():
    """Why the refusal above: with the grid code on, xi last is after it."""
    cfg = TrainConfig()
    cfg.agent.memory_backend = "none"
    cfg.agent.input_hopfield_signal = False
    cfg.agent.input_grid_code, cfg.agent.grid_code_dim = True, 12
    cfg.agent.input_encoded_state = cfg.agent.encoded_state_last = True
    names = [sp.name for sp in channels.channel_specs(cfg.agent, EMBED, 60)]
    assert names[-2:] == ["grid_code", "encoded_state"]


def test_check_warm_start(tmp_path):
    cfg = _b9_cfg()
    cfg.warm_start_controller = str(tmp_path / "missing.pt")
    with pytest.raises(_Fail, match="no such file"):
        _check(cfg, GOOD)
    _check(copy.deepcopy(cfg), GOOD, continuing=True)    # its own resume point
    with pytest.raises(_Fail, match="Pass one"):
        _check(copy.deepcopy(cfg), GOOD, load_checkpoint="p.pt",
               typed={"warm_start_controller"})
    # Inherited from a warm-started parent: the parent's weights hold it.
    inherited = copy.deepcopy(cfg)
    _check(inherited, GOOD, load_checkpoint="p.pt", typed=set())
    assert inherited.warm_start_controller is None


def test_check_stores_the_controllers_absolute_path(tmp_path, monkeypatch):
    """A relative --warm_start_controller becomes absolute in the config, so
    the config and controller_transplant.json (whose source is this path)
    never depend on the reader's cwd."""
    (tmp_path / "ctrl.pt").write_bytes(b"")
    monkeypatch.chdir(tmp_path)
    cfg = _b9_cfg()
    cfg.warm_start_controller = "ctrl.pt"
    _check(cfg, GOOD)
    assert cfg.warm_start_controller == str(tmp_path / "ctrl.pt")
    assert os.path.isabs(cfg.warm_start_controller)


@pytest.mark.parametrize("field,value", [("ckpt_step_targets", [40, 80]),
                                         ("stop_at_last_step_target", True)])
def test_check_refuses_step_targets_on_a_warm_start_only_run(tmp_path, field, value):
    """--warm_start_only ends before the first update, so step targets never
    act; the transplant's contract kind requires none."""
    ctrl = tmp_path / "ctrl.pt"
    ctrl.write_bytes(b"")
    cfg = _b9_cfg()
    cfg.warm_start_controller, cfg.warm_start_only = str(ctrl), True
    _check(copy.deepcopy(cfg), GOOD)
    setattr(cfg, field, value)
    with pytest.raises(_Fail, match="would never act"):
        _check(copy.deepcopy(cfg), GOOD)
    # A warm start that trains (no --warm_start_only) keeps its targets.
    trains = copy.deepcopy(cfg)
    trains.warm_start_only = False
    _check(trains, GOOD)
    # So does a fork of the transplant's checkpoint, which trains.
    fork = copy.deepcopy(cfg)
    _check(fork, GOOD, load_checkpoint="final.pt", typed={field})
    assert fork.warm_start_only is False


def test_sup_defaults_are_trainconfigs():
    d = TrainConfig()
    assert inweights.SUP_DEFAULTS == {"teacher_mode": d.teacher_mode,
                                      "label_speed_frac": d.label_speed_frac,
                                      "sup_value_targets": d.sup_value_targets}


def test_the_zero_update_checkpoint_has_no_step_target(tmp_path, capsys):
    """navigate_final.pt of a --warm_start_only run: update 0, 0 env steps
    and episodes, the report inside, and no step_target key (0 is outside
    step_targets' domain: parse_target refuses it)."""
    from hopfield_nav.training import step_targets
    with pytest.raises(ValueError):
        step_targets.parse_target("0")
    cfg = _in_weights(_hash_cfg(), False)
    cfg.save_dir = str(tmp_path / "run")
    agent = _build(cfg)
    rep = {"source": "/x/navigate_final.pt", "source_sha256": "ab"}
    path = inweights.finish_warm_start_only(cfg, agent, {"w": 1}, None, rep)
    assert path == str(tmp_path / "run" / "navigate_final.pt")
    ck = _ck(path)
    assert "step_target" not in ck and "arena_stream" not in ck
    assert (ck["update"], ck["cum_env_steps"], ck["cum_episodes"]) == (0, 0, 0)
    assert ck["controller_transplant"] == rep and ck["world_spec"] == {"w": 1}
    for k, v in agent.state_dict().items():
        assert torch.equal(ck["agent_state_dict"][k], v), k
    assert "TRAINING_DONE reason=warm_start_only u=0 cum_env_steps=0" in capsys.readouterr().out


def test_check_warm_start_only(tmp_path):
    ctrl = tmp_path / "ctrl.pt"
    ctrl.write_bytes(b"")
    cfg = _b9_cfg()
    cfg.warm_start_only = True
    with pytest.raises(_Fail, match="needs --warm_start_controller"):
        _check(copy.deepcopy(cfg), GOOD)
    cfg.warm_start_controller = str(ctrl)
    _check(copy.deepcopy(cfg), GOOD)
    # A fork of a warm-start-only run (its navigate_final.pt, the transplant
    # at update 0) trains.
    fork = copy.deepcopy(cfg)
    _check(fork, GOOD, load_checkpoint="final.pt", typed=set())
    assert fork.warm_start_only is False and fork.warm_start_controller is None
    with pytest.raises(_Fail, match="nothing to transplant"):
        c = copy.deepcopy(cfg)
        c.warm_start_controller = None
        _check(c, GOOD, load_checkpoint="final.pt", typed={"warm_start_only"})


class _FakeStream:
    path, meta, seed = "/x/stream_42.jsonl.gz", {"file_sha256": "abc"}, 42

    def __len__(self):
        return 1000

    def line(self, u):
        return (u - 1) % 1000 + 1


def test_stream_record_names_the_file_and_the_line():
    from types import SimpleNamespace
    assert inweights.stream_record(None, 5) is None
    assert inweights.stream_record(SimpleNamespace(), 5) is None
    ref = SimpleNamespace(stream=_FakeStream())
    r = inweights.stream_record(ref, 2501)
    assert r == {"file": "/x/stream_42.jsonl.gz", "file_sha256": "abc", "seed": 42,
                 "n_lines": 1000, "update": 2501, "line": 501,
                 "passes_completed": 2}
    r0 = inweights.stream_record(ref, 0)
    assert r0["line"] is None and r0["update"] == 0 and r0["passes_completed"] == 0


def test_file_sha256_reads_the_whole_file(tmp_path):
    import hashlib
    f = tmp_path / "x.pt"
    data = bytes(range(256)) * 9000                   # past run_manifest's 1 MB
    f.write_bytes(data)
    assert inweights.file_sha256(str(f)) == hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------------------
# xi last (--encoded_state_last)
# ---------------------------------------------------------------------------

def test_xi_last_moves_only_xi_and_the_agent_scales_the_last_columns():
    from hopfield_nav.config import AgentConfig
    kw = dict(hidden_size=16, movement_mode="continuous", hopfield_mode="continuous",
              input_encoded_state=True, input_hopfield_signal=False,
              input_prev_reward=True, input_prev_action=True,
              input_prev_displacement=True, input_sensory=True)
    third = AgentConfig(**kw)
    last = AgentConfig(**kw, encoded_state_last=True)
    n3 = [s.name for s in channels.channel_specs(third, 8, 5)]
    nl = [s.name for s in channels.channel_specs(last, 8, 5)]
    assert nl == [n for n in n3 if n != "encoded_state"] + ["encoded_state"]
    scaled_cfg = AgentConfig(**kw, encoded_state_last=True,
                             encoded_state_unit_var=True, encoded_state_dim=8)
    dim = compute_input_dim(last, 8, 5)
    torch.manual_seed(0)
    plain = NavAgent(last, dim)
    scaled = NavAgent(scaled_cfg, dim)
    sd = dict(plain.state_dict())
    s = torch.linspace(0.5, 4.0, 8)
    sd["encoded_state_scale"] = s
    scaled.load_state_dict(sd)
    x = torch.randn(3, 7, dim)
    x_ref = x.clone()
    x_ref[..., -8:] = x[..., -8:] * s
    with torch.no_grad():
        _, _, v1, h1 = scaled(x)
        _, _, v2, h2 = plain(x_ref)
    assert torch.equal(v1, v2) and torch.equal(h1, h2)


def test_the_collector_assembles_xi_last():
    """The first step's input (before the agent acts) is the same vector with
    xi moved to the end."""
    from hopfield_nav.tests.fixtures import make_collector
    from hopfield_nav.world.env import make_env
    obs = {}
    for xi_last in (False, True):
        cfg = _teacher_cfg("goal", steps=3)
        cfg.agent.input_encoded_state = True
        cfg.agent.encoded_state_last = xi_last
        collector, agent, _ = make_collector(cfg, seed=0)
        env = make_env(cfg.env, "continuous", seed=5)
        env.set_goal((7, 2))
        torch.manual_seed(0)
        np.random.seed(0)
        r = collector.collect_rollout(
            env, agent, [None] * cfg.batch_envs, allow_store=True, h_rnn=None,
            env_offset=(3, 4), task_mode=True, store_fired_init=None,
            ends_on_goal=True, freeze_done_state=True, teacher_beta=0.0)
        lay, _, _ = ct._layout(cfg.agent, EMBED, cfg.env.observation_size)
        obs[xi_last] = (r.obs[:, 0], lay)
    (o3, l3), (ol, ll) = obs[False], obs[True]
    assert set(l3) == set(ll)
    for name in l3:
        assert torch.equal(o3[:, slice(*l3[name])], ol[:, slice(*ll[name])]), name
    assert ll["encoded_state"][1] == ol.shape[1]
    assert o3[:, slice(*l3["encoded_state"])].abs().sum() > 0


# ---------------------------------------------------------------------------
# B12: the transplant
# ---------------------------------------------------------------------------

EMBED = 8


def _hash_cfg(**agent_kw) -> TrainConfig:
    """A small TrainConfig shaped like Agent-HaSH's s42 run: polar head,
    state-dependent std, the two memory readouts, the same other inputs."""
    cfg = TrainConfig()
    cfg.encoder_checkpoint = "enc.pt"
    cfg.env.size, cfg.env.observation_size = 20, 12
    cfg.env.movement_mode = "continuous"
    cfg.env.min_action_norm, cfg.env.max_action_norm = 0.5, 1.0
    cfg.env.continuous_normalize = False
    a = cfg.agent
    a.hidden_size, a.rnn_cell, a.rnn_nonlinearity = 16, "rnn", "relu"
    a.movement_mode = a.hopfield_mode = "continuous"
    a.action_polar, a.state_dependent_std = True, True
    a.log_kappa_max = 2.5
    a.input_hopfield_signal, a.input_hopfield_raw = True, True
    a.input_hopfield_multistep = [2]
    a.input_prev_reward = a.input_prev_action = True
    a.input_prev_displacement = a.input_sensory = True
    a.input_goal_in_memory = False
    a.input_encoded_state = False          # AgentConfig's default is True
    for k, v in agent_kw.items():
        setattr(a, k, v)
    return cfg


def _in_weights(src: TrainConfig, xi: bool) -> TrainConfig:
    cfg = copy.deepcopy(src)
    a = cfg.agent
    a.memory_backend = "none"
    a.input_hopfield_signal, a.input_hopfield_raw = False, False
    a.input_hopfield_multistep = []
    if xi:
        a.input_encoded_state = a.encoded_state_unit_var = True
        a.encoded_state_dim, a.encoded_state_last = EMBED, True
    return cfg


def _build(cfg: TrainConfig, embed=EMBED) -> NavAgent:
    dim = compute_input_dim(cfg.agent, embed, cfg.env.observation_size)
    return NavAgent(cfg.agent, dim, action_bounds=action_bounds_from(cfg.env))


def _randomise(agent, seed=0):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in agent.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.3)


def _inputs(src_cfg, tgt_cfg, embed, *, B=3, T=25, seed=1):
    """Matched inputs: the controller's with its memory readouts at zero, the
    agent's with any xi."""
    g = torch.Generator().manual_seed(seed)
    s_lay, _, s_w = ct._layout(src_cfg.agent, embed, src_cfg.env.observation_size)
    t_lay, _, t_w = ct._layout(tgt_cfg.agent, embed, tgt_cfg.env.observation_size)
    xs = torch.randn(B, T, s_w, generator=g)
    for name, (a, b) in s_lay.items():
        if ct.is_memory_readout(name):
            xs[..., a:b] = 0.0
    xt = torch.randn(B, T, t_w, generator=g) * 3.0      # xi anything
    for name, (a, b) in t_lay.items():
        if name in s_lay:
            sa, sb = s_lay[name]
            xt[..., a:b] = xs[..., sa:sb]
    return xs, xt


def _outputs(agent, x):
    with torch.no_grad():
        dist, store, v, h, f = agent(x, return_features=True)
    out = {"value": v, "h_next": h, "features": f, "store_logits": store.logits,
           "mean": dist.mean, "stddev": dist.stddev}
    for k in ("theta", "kappa", "speed_mu", "speed_nu"):
        if getattr(dist, k, None) is not None:
            out[k] = getattr(dist, k)
    return out


def _max_abs_diff(src, tgt, xs, xt):
    a, b = _outputs(src, xs), _outputs(tgt, xt)
    assert a.keys() == b.keys()
    return {k: float((a[k] - b[k]).abs().max()) for k in a}


@pytest.mark.parametrize("xi", [False, True])
def test_transplant_reproduces_the_controller_exactly(xi):
    src_cfg = _hash_cfg()
    src = _build(src_cfg)
    _randomise(src)
    tgt_cfg = _in_weights(src_cfg, xi)
    tgt = _build(tgt_cfg)
    if xi:
        with torch.no_grad():
            tgt.encoded_state_scale.copy_(torch.linspace(0.5, 4.0, EMBED))
    rep = ct.transplant(tgt, tgt_cfg, src_cfg, src.state_dict(), embed_dim=EMBED)
    xs, xt = _inputs(src_cfg, tgt_cfg, EMBED)
    d = _max_abs_diff(src, tgt, xs, xt)
    assert all(v == 0.0 for v in d.values()), d
    assert [x["channel"] for x in rep["dropped"]] == ["hopfield_signal",
                                                     "hopfield_multistep_2"]
    assert sum(x["columns"][1] - x["columns"][0] for x in rep["dropped"]) == 4
    assert [x["channel"] for x in rep["added_at_zero"]] == (["encoded_state"] if xi else [])
    w = tgt.state_dict()[ct.INPUT_WEIGHT]
    if xi:
        a, b = rep["added_at_zero"][0]["columns"]
        assert (a, b) == (w.shape[1] - EMBED, w.shape[1])
        assert torch.equal(w[:, a:b], torch.zeros_like(w[:, a:b]))
        assert torch.equal(tgt.encoded_state_scale, torch.linspace(0.5, 4.0, EMBED))
    assert "dropped (its memory readouts" in ct.describe(rep)


def _refusal(src_cfg, tgt_cfg, sd=None, match=None):
    src = _build(src_cfg)
    _randomise(src)
    tgt = _build(tgt_cfg)
    before = {k: v.clone() for k, v in tgt.state_dict().items()}
    with pytest.raises(ct.TransplantError) as exc:
        ct.transplant(tgt, tgt_cfg, src_cfg, sd if sd is not None else src.state_dict(),
                      embed_dim=EMBED)
    # A refused transplant changes nothing.
    for k, v in tgt.state_dict().items():
        assert torch.equal(v, before[k]), k
    if match:
        assert any(match in p for p in exc.value.problems), exc.value.problems
    return exc.value.problems


def test_transplant_refuses_a_new_input_channel_other_than_xi():
    src = _hash_cfg(input_prev_displacement=False)
    tgt = _in_weights(src, False)
    tgt.agent.input_prev_displacement = True
    _refusal(src, tgt, match="channel prev_displacement is an input here")


def test_transplant_refuses_dropping_a_channel_that_is_not_a_memory_readout():
    src = _hash_cfg()
    tgt = _in_weights(src, False)
    tgt.agent.input_prev_displacement = False
    _refusal(src, tgt, match="only memory readouts may go")


def test_transplant_refuses_a_different_view_width():
    src = _hash_cfg()
    tgt = _in_weights(src, False)
    tgt.env.observation_size = 16
    probs = _refusal(src, tgt, match="channel sensory: width 12")
    assert any("env.observation_size" in p for p in probs)


@pytest.mark.parametrize("field,value", [("hidden_size", 32), ("dir_soft", 0.1),
                                         ("rnn_nonlinearity", "tanh"),
                                         ("log_kappa_max", 5.0),
                                         ("init_log_std", -1.0)])
def test_transplant_refuses_an_agent_setting_outside_the_inputs(field, value):
    src = _hash_cfg()
    tgt = _in_weights(src, False)
    setattr(tgt.agent, field, value)
    _refusal(src, tgt, match=f"agent.{field}")


@pytest.mark.parametrize("field,value", [("max_action_norm", 2.0),
                                         ("goal_reward", 3.0),
                                         ("distal_amp", 0.5),
                                         ("goal_radius", 2.0),
                                         ("goals_active", False),
                                         ("reset_state_on_teleport", True)])
def test_transplant_refuses_an_environment_setting(field, value):
    src = _hash_cfg()
    tgt = _in_weights(src, False)
    setattr(tgt.env, field, value)
    _refusal(src, tgt, match=f"env.{field}")


def test_transplant_refuses_a_controller_that_reads_xi():
    src = _hash_cfg(input_encoded_state=True)
    tgt = _in_weights(src, True)
    _refusal(src, tgt, match="already reads xi")


def test_transplant_refuses_missing_extra_and_misshapen_tensors():
    src_cfg = _hash_cfg()
    tgt_cfg = _in_weights(src_cfg, False)
    sd = dict(_build(src_cfg).state_dict())
    sd.pop("value_head.bias")
    _refusal(src_cfg, tgt_cfg, sd, match="tensor value_head.bias is in the agent")
    sd = dict(_build(src_cfg).state_dict())
    sd["extra.weight"] = torch.zeros(2)
    _refusal(src_cfg, tgt_cfg, sd, match="tensor extra.weight is in the controller")
    sd = dict(_build(src_cfg).state_dict())
    sd["value_head.weight"] = torch.zeros(1, 7)
    _refusal(src_cfg, tgt_cfg, sd, match="tensor value_head.weight: shape")
    sd = dict(_build(src_cfg).state_dict())
    sd[ct.INPUT_WEIGHT] = sd[ct.INPUT_WEIGHT][:, :-1]
    _refusal(src_cfg, tgt_cfg, sd, match="input columns, its config's layout")


@pytest.mark.skipif(not S42.exists(), reason="Agent-HaSH's s42 checkpoint is on the pool")
@pytest.mark.parametrize("xi", [False, True])
def test_transplant_of_agenthash_s42_is_exact(xi):
    """The real controller: max abs difference 0 in every output, with the
    memory readouts at zero and xi anything."""
    ck = torch.load(S42, map_location="cpu", weights_only=False)
    src_cfg = cfg_from_checkpoint(ck["config"])
    embed = 1024
    names = [s.name for s in channels.channel_specs(src_cfg.agent, embed, 60)]
    assert names == ["current_reward", "prev_reward", "hopfield_signal",
                     "hopfield_multistep_2", "prev_action", "prev_displacement",
                     "sensory"]
    src = _build(src_cfg, embed)
    src.load_state_dict(ck["agent_state_dict"], strict=True)
    tgt_cfg = _in_weights(src_cfg, xi)
    if xi:
        tgt_cfg.agent.encoded_state_dim = embed
    tgt = _build(tgt_cfg, embed)
    if xi:
        with torch.no_grad():
            tgt.encoded_state_scale.copy_(torch.rand(embed) * 5 + 0.1)
    rep = ct.transplant(tgt, tgt_cfg, src_cfg, ck["agent_state_dict"], embed_dim=embed)
    assert rep["input_columns"] == {"controller": 70, "agent": 66 + (embed if xi else 0)}
    assert [(x["channel"], x["columns"]) for x in rep["dropped"]] == [
        ("hopfield_signal", [2, 4]), ("hopfield_multistep_2", [4, 6])]
    xs, xt = _inputs(src_cfg, tgt_cfg, embed, B=4, T=60)
    d = _max_abs_diff(src, tgt, xs, xt)
    assert all(v == 0.0 for v in d.values()), d


# ---------------------------------------------------------------------------
# End to end (slow, CPU): B9's schedule, B12's warm start, continue
# ---------------------------------------------------------------------------

def _run(args, env, timeout=900):
    proc = subprocess.run([sys.executable, "-m", *args], cwd=REPO_ROOT, env=env,
                          capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        pytest.fail(f"`{' '.join(args[:1])}` exited {proc.returncode}\n"
                    f"{proc.stdout[-4000:]}\n{proc.stderr[-4000:]}")
    return proc


def _b9_args(enc, save, *, xi=False, n=5, targets=True):
    from hopfield_nav.tests.golden_task_run import TASK_ARGS
    args = list(TASK_ARGS)
    i = args.index("--input_hopfield_multistep")
    del args[i:i + 2]
    args.remove("--input_hopfield_raw")
    args[args.index("--schedule") + 1] = f"lifetime:{n},envs=1,k=1,sup=1,beta=0"
    out = ["hopfield_nav.train_navigate", "--encoder_checkpoint", str(enc), *args,
           "--distal_amp", "1.0", "--memory_backend", "none",
           "--no-input_hopfield_signal", "--n_train_distractors_max", "0",
           "--input_prev_reward", "--input_prev_action",
           "--rnn_cell", "rnn", "--rnn_nonlinearity", "relu",
           "--envs_per_world", "4", "--env_repeats", "1",
           "--steps_per_rollout", "10", "--eval_every", "1000",
           "--lifetime_order", "stream",
           "--teacher_mode", "goal", "--label_speed_frac", "0.9",
           "--sup_value_targets", "ppo",
           "--ckpt_every", "0", "--resume_every", "2",
           *(["--ckpt_step_targets", "40", "80", "120"] if targets else []),
           # xi's unit-variance scale needs a rect training region (B13).
           "--place_region", "rect:0,0,20,40",
           "--print_every", "1", "--save_dir", str(save)]
    if xi:
        out += ["--input_encoded_state", "--encoded_state_unit_var",
                "--encoded_state_last"]
    return out


def _ck(path):
    return torch.load(path, map_location="cpu", weights_only=False)


@pytest.fixture(scope="module")
def b9_runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("b9")
    env = dict(os.environ, CLS_RUNS=str(root), WANDB_MODE="disabled",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               PYTHONPATH=str(REPO_ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    enc = root / "enc.pt"
    _run(["encoder_training.save_untrained_encoder", "--encoder-type", "mlp",
          "--out-dim", "8", "--hidden-dim", "32", "--num-hidden-layers", "2",
          "--gain", "5.0", "--lambdas", "3", "4", "--seed", "0", "--out", str(enc)], env)
    out = {"root": root}
    out["ref"] = _run(_b9_args(enc, root / "ref", xi=True), env)
    # The job "ends" in a minute: a link exit after u1. (An end time in the
    # past is not a usable end time; inside Slurm the trainer would read the
    # real one from scontrol instead.)
    near = dict(env, SLURM_JOB_END_TIME=str(int(time.time()) + 60))
    out["link1"] = _run(_b9_args(enc, root / "link", xi=True)
                        + ["--exit_before_slurm_end_min", "5"], near)
    far = dict(env, SLURM_JOB_END_TIME=str(int(time.time()) + 10 ** 6))
    out["link2"] = _run(["hopfield_nav.train_navigate", "--continue_from",
                         str(root / "link" / "resume" / "latest.pt"),
                         "--schedule", "lifetime:5,envs=1,k=1,sup=1,beta=0"], far)
    # B12 in miniature: a controller with memory readouts (the golden task
    # run's, with the in-weights agents' cell), trained for one update.
    from hopfield_nav.tests.golden_task_run import TASK_ARGS
    hash_args = ["hopfield_nav.train_navigate", "--encoder_checkpoint", str(enc),
                 *TASK_ARGS, "--distal_amp", "1.0", "--input_prev_reward",
                 "--input_prev_action", "--rnn_cell", "rnn",
                 "--rnn_nonlinearity", "relu", "--save_dir", str(root / "hash")]
    hash_args[hash_args.index("--schedule") + 1] = "task:1,visits=2"
    out["hash"] = _run(hash_args, env)
    out["b12"], out["b12_fork"] = {}, {}
    for xi in (False, True):
        # The transplant's run: no step targets (they would never act).
        a = _b9_args(enc, root / f"b12_{int(xi)}", xi=xi, n=2, targets=False)
        a += ["--warm_start_controller", str(root / "hash" / "navigate_final.pt"),
              "--warm_start_only"]
        out["b12"][xi] = _run(a, env)
        # The zero-update checkpoint trains: a 3-update fork of it.
        out["b12_fork"][xi] = _run(
            ["hopfield_nav.train_navigate", "--load_checkpoint",
             str(root / f"b12_{int(xi)}" / "navigate_final.pt"),
             "--schedule", "lifetime:3,envs=1,k=1,sup=1,beta=0",
             "--save_dir", str(root / f"b12f_{int(xi)}")], env)
    # A different width (argparse keeps the last --hidden_size).
    bad = _b9_args(enc, root / "bad", n=2) + [
        "--hidden_size", "32",
        "--warm_start_controller", str(root / "hash" / "navigate_final.pt")]
    out["b12_bad"] = subprocess.run([sys.executable, "-m", *bad], cwd=REPO_ROOT,
                                    env=env, capture_output=True, text=True,
                                    timeout=600)
    return out


@pytest.mark.slow
def test_e2e_b9_config_and_checkpoints_carry_the_teacher(b9_runs):
    root = b9_runs["root"]
    out = b9_runs["ref"].stdout
    assert "Supervised teacher: labels goal, speed 0.9 of the step range; value " \
           "targets ppo (gamma 0.99, gae_lambda 0.95, bootstrapped at truncation)" in out
    for p in [root / "ref" / "navigate_final.pt", *sorted((root / "ref").glob("navigate_s*.pt"))]:
        c = _ck(p)["config"]
        assert c["label_speed_frac"] == 0.9 and c["teacher_mode"] == "goal", p
        assert c["sup_value_targets"] == "ppo"
        assert c["agent"]["encoded_state_last"] is True
        assert c["agent"]["memory_backend"] == "none"
        assert not c["agent"]["input_hopfield_signal"]
        assert c["agent"]["input_hopfield_multistep"] == []
    assert len(list((root / "ref").glob("navigate_s*.pt"))) >= 2


@pytest.mark.slow
def test_e2e_b9_link_continuation_is_bit_identical(b9_runs):
    root = b9_runs["root"]
    assert "LINK_DONE u=1 " in b9_runs["link1"].stdout
    assert "TRAINING_DONE reason=schedule_end u=5" in b9_runs["link2"].stdout
    a, b = _ck(root / "ref" / "navigate_final.pt"), _ck(root / "link" / "navigate_final.pt")
    for k in a["agent_state_dict"]:
        assert torch.equal(a["agent_state_dict"][k], b["agent_state_dict"][k]), k
    # navigate_final.pt carries no counters; the resume point (u4 in both,
    # --resume_every 2) carries them and the optimizer.
    a, b = _ck(root / "ref" / "resume" / "latest.pt"), _ck(root / "link" / "resume" / "latest.pt")
    assert a["update"] == b["update"] == 4
    for key in ("cum_env_steps", "cum_episodes", "step_targets_saved"):
        assert a[key] == b[key], key
    sa, sb = a["optimizer_state_dict"]["state"], b["optimizer_state_dict"]["state"]
    assert sa.keys() == sb.keys()
    for i in sa:
        for k in sa[i]:
            assert torch.equal(sa[i][k], sb[i][k]), (i, k)
    targets = sorted((root / "ref").glob("navigate_s*.pt"))
    assert len(targets) >= 2
    for p in targets:
        x, y = _ck(p), _ck(root / "link" / p.name)
        assert x["update"] == y["update"]
        assert x["cum_env_steps"] == y["cum_env_steps"]
        for k in x["agent_state_dict"]:
            assert torch.equal(x["agent_state_dict"][k], y["agent_state_dict"][k])


@pytest.mark.slow
@pytest.mark.parametrize("xi", [False, True])
def test_e2e_b12_warm_start_writes_its_report(b9_runs, xi):
    import json
    root = b9_runs["root"]
    out = b9_runs["b12"][xi].stdout
    assert "Started from the controller in" in out
    rep = json.loads((root / f"b12_{int(xi)}" / inweights.REPORT_NAME).read_text())
    assert [d["channel"] for d in rep["dropped"]] == ["hopfield_signal",
                                                    "hopfield_multistep_1"]
    assert [d["channel"] for d in rep["added_at_zero"]] == (["encoded_state"] if xi else [])
    c = _ck(root / f"b12_{int(xi)}" / "navigate_final.pt")["config"]
    assert c["warm_start_controller"].endswith("navigate_final.pt")
    # The source's path and sha256 beside the checkpoint.
    src = root / "hash" / "navigate_final.pt"
    assert rep["source"] == str(src)
    assert rep["source_sha256"] == inweights.file_sha256(str(src))


@pytest.mark.slow
@pytest.mark.parametrize("xi", [False, True])
def test_e2e_b12_warm_start_only_writes_the_zero_update_checkpoint(b9_runs, xi):
    """The run's navigate_final.pt is the transplant as a zero-update
    checkpoint: the step-target payload at update 0 and 0 env steps."""
    import json

    import run_manifest
    d = b9_runs["root"] / f"b12_{int(xi)}"
    out = b9_runs["b12"][xi].stdout
    assert "TRAINING_DONE reason=warm_start_only u=0 cum_env_steps=0" in out
    assert "Zero-update checkpoint (the transplanted controller)" in out
    assert "u1(lifetime)" not in out                 # no update ran
    assert sorted(p.name for p in d.glob("*.pt")) == ["navigate_final.pt"]
    assert (d / inweights.REPORT_NAME).is_file()
    ck = _ck(d / "navigate_final.pt")
    assert (ck["update"], ck["cum_env_steps"], ck["cum_episodes"]) == (0, 0, 0)
    assert "step_target" not in ck
    assert {"agent_state_dict", "config", "world_spec"} <= set(ck)
    assert ck["controller_transplant"] == json.loads((d / inweights.REPORT_NAME).read_text())
    c = ck["config"]
    assert c["warm_start_only"] is True and c["label_speed_frac"] == 0.9
    assert c["ckpt_step_targets"] == [] and c["stop_at_last_step_target"] is False
    assert os.path.isabs(c["warm_start_controller"])
    assert c["agent"]["encoded_state_last"] is xi
    assert ("encoded_state_scale" in ck["agent_state_dict"]) is xi
    man = run_manifest.read(d)
    assert man["checkpoints"] == [{"file": "navigate_final.pt", "update": 0}]
    assert man["status"] == run_manifest.STATUS_DONE


@pytest.mark.slow
@pytest.mark.parametrize("xi", [False, True])
def test_e2e_b12_zero_update_checkpoint_loads_as_the_controller(b9_runs, xi):
    """Loaded the way a protocol run loads an agent (cfg_from_checkpoint and
    checkpoint_io.load_agent), the zero-update checkpoint gives exactly the
    controller's outputs at zero readouts, whatever xi is."""
    from hopfield_nav.evaluation.checkpoint_io import load_agent
    root = b9_runs["root"]
    loaded = {}
    for name, path in (("src", root / "hash" / "navigate_final.pt"),
                       ("tgt", root / f"b12_{int(xi)}" / "navigate_final.pt")):
        ck = _ck(path)
        cfg = cfg_from_checkpoint(ck["config"])
        loaded[name] = (cfg, load_agent(cfg, ck["agent_state_dict"], EMBED, "cpu"))
    (src_cfg, src), (tgt_cfg, tgt) = loaded["src"], loaded["tgt"]
    xs, xt = _inputs(src_cfg, tgt_cfg, EMBED)
    d = _max_abs_diff(src, tgt, xs, xt)
    assert all(v == 0.0 for v in d.values()), d


@pytest.mark.slow
@pytest.mark.parametrize("xi", [False, True])
def test_e2e_b12_zero_update_checkpoint_trains(b9_runs, xi):
    root = b9_runs["root"]
    out = b9_runs["b12_fork"][xi].stdout
    assert "TRAINING_DONE reason=schedule_end u=3" in out
    s0 = _ck(root / f"b12_{int(xi)}" / "navigate_final.pt")["agent_state_dict"]
    fk = _ck(root / f"b12f_{int(xi)}" / "navigate_final.pt")
    assert not torch.equal(s0["rnn.weight_hh_l0"], fk["agent_state_dict"]["rnn.weight_hh_l0"])
    assert fk["config"]["warm_start_only"] is False
    assert fk["config"]["warm_start_controller"] is None


@pytest.mark.slow
@pytest.mark.parametrize("targets,lam,keep", [("ppo", 0.95, True), ("mc", 1.0, False)])
def test_run_navigate_passes_the_value_targets_to_pack_and_sup_update(
        b9_runs, tmp_path, monkeypatch, targets, lam, keep):
    """train_navigate's own loop, one update in this process, with spies on
    lifetime.pack and sup_update: --sup_value_targets ppo packs each
    one-trial lifetime with keep_bootstrap=True and hands sup_update PPO's
    gae_lambda; mc keeps neither."""
    import hopfield_nav.train_navigate as tn
    seen = {"pack": [], "sup": []}
    real_pack, real_sup = lifetime.pack, tn.sup_update

    def pack(rs, *a, **kw):
        seen["pack"].append(kw.get("keep_bootstrap", False))
        return real_pack(rs, *a, **kw)

    def sup(*a, **kw):
        seen["sup"].append(kw["value_lambda"])
        return real_sup(*a, **kw)

    monkeypatch.setattr(lifetime, "pack", pack)
    monkeypatch.setattr(tn, "sup_update", sup)
    monkeypatch.setenv("CLS_RUNS", str(tmp_path))
    monkeypatch.setenv("WANDB_MODE", "disabled")
    monkeypatch.chdir(REPO_ROOT)
    args = _b9_args(b9_runs["root"] / "enc.pt", tmp_path / "run", n=1)[1:]
    args[args.index("--sup_value_targets") + 1] = targets
    monkeypatch.setattr(sys, "argv", ["train_navigate", *args])
    tn.main()
    assert seen["sup"] == [lam]
    assert len(seen["pack"]) >= 1 and all(k is keep for k in seen["pack"])


@pytest.mark.slow
def test_e2e_step_target_checkpoint_loads_for_a_protocol_run(b9_runs):
    """A native step-target checkpoint holds what a protocol run needs: the
    config (teacher, label speed, xi placement and scaling) and weights that
    load strictly with checkpoint_io.load_agent."""
    from hopfield_nav.evaluation.checkpoint_io import load_agent
    p = sorted((b9_runs["root"] / "ref").glob("navigate_s*.pt"))[0]
    ck = _ck(p)
    for key in ("agent_state_dict", "config", "world_spec", "update",
                "cum_env_steps", "step_target"):
        assert key in ck, key
    cfg = cfg_from_checkpoint(ck["config"])
    assert cfg.label_speed_frac == 0.9 and cfg.teacher_mode == "goal"
    assert cfg.agent.encoded_state_last and cfg.agent.encoded_state_unit_var
    assert cfg.agent.encoded_state_dim == EMBED
    agent = load_agent(cfg, ck["agent_state_dict"], EMBED, "cpu")
    scale = agent.encoded_state_scale
    assert torch.equal(scale, ck["agent_state_dict"]["encoded_state_scale"])
    assert not torch.equal(scale, torch.ones_like(scale))     # the computed scale


@pytest.mark.slow
def test_e2e_b12_refuses_a_different_width(b9_runs):
    bad = b9_runs["b12_bad"]
    assert bad.returncode != 0
    text = bad.stdout + bad.stderr
    assert "cannot start from this controller" in text
    assert "agent.hidden_size: controller 16, this run 32" in text
