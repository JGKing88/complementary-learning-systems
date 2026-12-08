"""B11: the in-weights adapter and its test-time learners (CPU).

The agent is a small in-weights NavAgent (memory off, polar head, one-layer
ReLU RNN of width 16) on the fake 8 x 8 arenas of the B6 tests, built from
the contract-passing iw config with the arena size, view and width shrunk.
Every cloning method is built from its configuration in B10's committed
grid, the path a run takes.
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import io
import json
import math
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from analysis.paper_memory import contract, paths, protocol as P, score, store
from analysis.paper_memory import inweights_adapter as IW
from analysis.paper_memory.tests.fake_agenthash import OBS, SIZE, fake_specs
from analysis.paper_memory.tests.fixtures_b4b5 import (  # noqa: F401 (fixture)
    assert_config_keys_listed, iw_config, mint_fake_testset, parent_checkpoint,
    parent_config, pretraining, repo_contract)

HIDDEN = 16
EMBED = 8
GRID_ARGS = {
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
TOKENS = {"none": "naive", "naive_reset_ep4": "naive", "er": "er", "er_reservoir": "er",
          "online_ewc": "ewc", "si": "si", "clear": "clear", "derpp": "derpp",
          "lwf": "lwf", "multihead": "multihead", "xdg": "xdg", "xdg_si": "xdgsi"}


# ---------------------------------------------------------------------------
# A small in-weights model
# ---------------------------------------------------------------------------

def small_cfg(arm: str = "noxi"):
    from hopfield_nav.evaluation.checkpoint_io import cfg_from_checkpoint

    cfg = cfg_from_checkpoint(iw_config(arm))
    cfg.env = dataclasses.replace(cfg.env, size=SIZE, observation_size=OBS)
    cfg.agent = dataclasses.replace(cfg.agent, hidden_size=HIDDEN)
    if arm == "xi":
        cfg.agent = dataclasses.replace(cfg.agent, encoded_state_dim=EMBED,
                                        encoded_state_last=True)
    cfg.device = "cpu"
    return cfg


def small_model(arm: str = "noxi", seed: int = 0, raw_config=None,
                checkpoint: str = "fake") -> IW.InWeightsModel:
    from hopfield_nav.evaluation.checkpoint_io import load_agent

    cfg = small_cfg(arm)
    embed = EMBED if arm == "xi" else 0
    torch.manual_seed(seed)
    agent = load_agent(cfg, None, embed, torch.device("cpu"))
    if arm == "xi":
        with torch.no_grad():
            agent.encoded_state_scale.copy_(torch.linspace(0.5, 2.0, EMBED))
    # A stand-in for the parent's file: its weights are this small agent's,
    # and it claims the file's bytes (as InWeightsModel.load would record).
    sha = store.file_sha256(Path(checkpoint)) if Path(checkpoint).is_file() else None
    return IW.InWeightsModel(cfg=cfg, agent=agent, device="cpu",
                             raw_config=(raw_config if raw_config is not None
                                         else dataclasses.asdict(cfg)),
                             checkpoint=checkpoint, embed_dim=embed,
                             checkpoint_sha256=sha)


@pytest.fixture(scope="module")
def model():
    return small_model()


def fake_xi(n: int, seed: int = 3):
    """Hand-built xi tables that record the small xi model's scaffold
    settings, as ``iw_run``'s scaffold check needs (B14 round 3)."""
    from analysis.paper_memory import xi_tables
    rng = np.random.RandomState(seed)
    return xi_tables.XiTables(
        xi=np.abs(rng.randn(n, SIZE, SIZE, EMBED)).astype(np.float32),
        arenas=tuple(fake_specs(n)),
        meta={"fake": True, "scaffold": xi_tables._scaffold_of(small_cfg("xi"))})


def arenas_for(cfg, n: int = 3):
    return P.build_arenas(fake_specs(n), cfg.env, "continuous", 1.0)


def spec_for(token: str, *, args=(), arm: str = "noxi", n_arenas: int = 3,
             protocol_seed: int = 0, cfg=None) -> dict:
    rid = f"smoke--T2-iw-{token}-pre-{arm}-s42@final--{n_arenas}x2--p{protocol_seed}"
    return IW.learner_spec(rid, dataclasses.asdict(cfg or small_cfg(arm)),
                           protocol_seed=protocol_seed, n_arenas=n_arenas,
                           driver_args=list(args), parent_name=("pre",))


def clone_spec(key: str, **kw) -> dict:
    return spec_for(TOKENS[key], args=["--grid-config", GRID_ARGS[key]], **kw)


def adapter_for(model, spec, *, xi=None, protocol_seed: int = 0):
    return IW.InWeightsAdapter(model, spec, stream=42, protocol_seed=protocol_seed, xi=xi)


def records_equal(a, b, float_tol=None):
    for name in ("per_update", "blockend"):
        for k, x in a[name].items():
            y = b[name][k]
            if x.dtype.kind == "f" and float_tol is not None:
                np.testing.assert_allclose(x, y, rtol=0, atol=float_tol, err_msg=f"{name}.{k}")
            else:
                assert np.array_equal(x, y, equal_nan=x.dtype.kind == "f"), f"{name}.{k}"


def weights(module) -> dict:
    return {k: v.detach().clone() for k, v in module.state_dict().items()}


def changed(a: dict, b: dict) -> list[str]:
    return [k for k in a if not torch.equal(a[k], b[k])]


def learner_state(ad) -> str:
    """The fingerprint without the adapter's and learner's episode counters:
    the weights, gradients, optimizer and method state."""
    tensors, scalars = [], []
    IW.state_items_policy(ad.policy, tensors, scalars)
    ad.learner.state(tensors, scalars, {id(ad.policy): "policy"})
    scalars = [s for s in scalars if s[0] != "learner"]
    return IW.StateDigest()(tensors, scalars)


def store_row(arena, update=1, start=None):
    keys = P.Keys(42, 0)
    row = keys.row(arena, P.PHASE_STORE, update, 0)
    if start is not None:
        row = dataclasses.replace(row, start=tuple(start))
    return row


def play_store(adapter, arena, update=1, start=None):
    return P._play(adapter, [store_row(arena, update, start)], P.STORE_CAP, P.STORE,
                   batch=False)[0]


# ---------------------------------------------------------------------------
# The labelled-step rule and the skip of an episode without a labelled step
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("key", sorted(GRID_ARGS))
def test_each_method_moves_the_weights_on_a_labelled_episode_and_not_on_an_unlabelled_one(
        model, key):
    """Through the driver: an episode that starts on the goal has one step,
    the arrival, and no label, so it takes no update (weights, optimizer and
    method state, the whole fingerprint, unchanged); an episode from a start
    cell takes one, and the weights move."""
    ad = adapter_for(model, clone_spec(key))
    arenas = arenas_for(model.cfg, 3)
    ad.begin_block(0, arenas[0])
    w0, f0 = weights(ad.policy), learner_state(ad)
    res = play_store(ad, arenas[0], start=arenas[0].goal)
    assert res.reached and res.steps == 0 and not res.stored
    assert ad.learner.n_skipped == 1 and ad.learner.n_updates == 0
    assert learner_state(ad) == f0 and not changed(w0, weights(ad.policy))
    res = play_store(ad, arenas[0], update=2)
    assert res.stored and ad.learner.n_updates == 1
    assert changed(w0, weights(ad.policy)), key
    assert learner_state(ad) != f0


def test_labels_point_at_the_goal_from_the_first_step_and_the_arrival_is_unlabelled(model):
    """The label at every step taken is the unit vector from the float
    position to the goal cell times 0.95 (lo 0.5 + 0.9 x 0.5); the arrival
    step is unlabelled; the inputs carry no goal."""
    from hopfield_nav.evaluation.protocols import env_xy_float

    ad = adapter_for(model, clone_spec("none"))
    seen = []
    ad.learner.learn = lambda batch, k: seen.append(batch) or False
    arenas = arenas_for(model.cfg, 3)
    ad.begin_block(0, arenas[0])
    positions = []
    real_label = ad.label

    def spy(obs):
        positions.append(env_xy_float(obs.env))
        return real_label(obs)
    ad.label = spy
    for u in range(1, 30):
        res = play_store(ad, arenas[0], update=u)
        b = seen[-1]
        T = b.obs.shape[1]
        lab, mask = b.teacher_move_action[0], b.move_label_mask[0]
        goal = np.asarray(arenas[0].goal, dtype=np.float64)
        want = np.stack([(goal - p) / np.linalg.norm(goal - p) * 0.95
                         for p in positions[-T:]])
        np.testing.assert_allclose(lab.numpy(), want, atol=1e-6)
        assert mask[0] == 1.0
        if res.reached:
            assert mask[-1] == 0.0 and float(mask[:-1].min()) == 1.0
            break
        assert float(mask.min()) == 1.0
    else:
        pytest.fail("no store-allowed episode reached its goal in 29 tries")
    # The goal is not an input: the same position in two arenas with
    # different goals gives the same input up to the view.
    assert b.obs.shape[-1] == ad.policy.rnn.input_size


# ---------------------------------------------------------------------------
# The collector computes the same inputs, labels and rewards
# ---------------------------------------------------------------------------

class _ReplayRng:
    """Stands in for ``Obs.rng``: the von Mises and Beta draws give back a
    recorded action's heading and speed."""

    def __init__(self, actions, lo, span):
        self.actions, self.lo, self.span, self.i = list(actions), lo, span, 0

    def vonmises(self, mu, kappa):
        a = self.actions[self.i]
        return math.atan2(float(a[1]), float(a[0]))

    def beta(self, a_, b_):
        a = self.actions[self.i]
        self.i += 1
        return (float(np.linalg.norm(a.astype(np.float64))) - self.lo) / self.span

    def random(self):
        return 1.0


def _make_collector(cfg, embed_dim: int = 8, seed: int = 0):
    """``tests.fixtures.make_collector`` with the polar head's action bounds."""
    from hopfield_nav.policy.action_head import action_bounds_from
    from hopfield_nav.policy.agent import NavAgent, compute_input_dim
    from hopfield_nav.rollout.collector import RolloutCollector
    from hopfield_nav.tests.fixtures import StubVectorHash

    vh = StubVectorHash(Npos=16, embed_dim=embed_dim)
    collector = RolloutCollector(vh, cfg, embed_dim, torch.device("cpu"))
    torch.manual_seed(seed)
    dim = compute_input_dim(cfg.agent, embed_dim, cfg.env.observation_size)
    agent = NavAgent(cfg.agent, dim, action_bounds=action_bounds_from(cfg.env)).eval()
    return collector, agent


def _collector_rollout(seed: int):
    from hopfield_nav.tests.fixtures import make_stub_cfg
    from hopfield_nav.world.env import make_env

    cfg = make_stub_cfg(movement_mode="continuous", input_hopfield_signal=False,
                        input_prev_reward=True, input_prev_action=True,
                        input_sensory=True, novelty_reward=0.3, wall_penalty=0.1,
                        persistence_bonus=0.2, batch_envs=1, steps_per_rollout=40)
    cfg.agent.memory_backend = "none"
    cfg.agent.action_polar = True
    cfg.agent.input_prev_displacement = True
    cfg.hopfield.novelty_scale_remaining = True
    cfg.hopfield.novelty_scale_cap = 10.0
    cfg.env.size = 10
    cfg.env.distal_amp = 1.0
    cfg.env.goal_radius = 1.0
    cfg.env.min_action_norm, cfg.env.max_action_norm = 0.5, 1.0
    cfg.teacher_mode = "goal"
    cfg.label_speed_frac = 0.9
    collector, agent = _make_collector(cfg, seed=0)
    env = make_env(cfg.env, "continuous", seed=5)
    env.set_goal((7, 2))
    torch.manual_seed(seed)
    np.random.seed(seed)
    r = collector.collect_rollout(
        copy.copy(env), agent, [None], allow_store=True, h_rnn=None, env_offset=(3, 4),
        task_mode=True, store_fired_init=None, ends_on_goal=True,
        freeze_done_state=True, teacher_beta=0.0, teacher_noise_deg=30.0)
    return cfg, agent, env, r


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_the_collector_gives_the_same_inputs_labels_and_shaped_rewards(seed):
    """B9's collector (one row, goal-mode teacher, student driving, Agent-HaSH's
    shaping) and this adapter, replaying the collector's actions through the
    driver: the same inputs, labels and label mask (cloning), and the same
    shaped rewards, alive steps, policy mask, values, log-probabilities and
    truncation bootstrap (PPO)."""
    cfg, agent, env, r = _collector_rollout(seed)
    alive = r.alive_mask[0]
    L = int(alive.sum())
    start = tuple(int(round(float(v))) for v in
                  np.asarray(env.goal_location, np.float64) - r.goal_disp[0, 0].numpy())
    if np.linalg.norm(np.subtract(start, env.goal_location)) <= 1.0:
        pytest.skip("this seed starts within the goal radius")
    m = IW.InWeightsModel(cfg=cfg, agent=agent, device="cpu",
                          raw_config=dataclasses.asdict(cfg), checkpoint="stub")
    polar = agent.polar_head
    arena = P.Arena(index=0, spec=None, env=env, movement_mode="continuous")
    actions = list(r.move_actions[0, :L].numpy())
    reached = bool(r.goal_reached[0, L - 1])
    got = {}
    for token, args in (("naive", ["--grid-config", "R_none"]), ("ppo-naive", [])):
        spec = IW.learner_spec(f"smoke--T2-iw-{token}-pre-noxi-s42@final--1x1--p0",
                               cfg, protocol_seed=0, n_arenas=1, driver_args=args,
                               parent_name=("pre",))
        ad = IW.InWeightsAdapter(m, spec, stream=42, protocol_seed=0)
        ad.learner.learn = lambda batch, k, _t=token: got.__setitem__(_t, batch) or False
        ad.begin_block(0, arena)
        rng = _ReplayRng(actions, float(polar.lo), float(polar.hi - polar.lo))
        row = P.Row(arena=arena, phase=P.PHASE_STORE, update=1, episode=0, start=start,
                    key=(42, 0, P.PHASE_STORE, 1, 0, 0))
        orig = P.episode_rng
        P.episode_rng = lambda *k: rng
        try:
            res = P._play(ad, [row], cfg.steps_per_rollout, P.STORE, batch=False)[0]
        finally:
            P.episode_rng = orig
        assert res.reached == reached
        assert res.steps + int(res.reached) == L
    c, p = got["naive"], got["ppo-naive"]
    np.testing.assert_allclose(c.obs[0].numpy(), r.obs[0, :L].numpy(), atol=1e-5)
    np.testing.assert_allclose(c.teacher_move_action[0].numpy(),
                               r.teacher_move_action[0, :L].numpy(), atol=1e-6)
    assert torch.equal(c.move_label_mask[0], (r.move_label_mask * r.alive_mask)[0, :L])
    np.testing.assert_allclose(p.obs[0].numpy(), r.obs[0, :L].numpy(), atol=1e-5)
    np.testing.assert_allclose(p.rewards[0].numpy(), r.rewards[0, :L].numpy(), atol=1e-5)
    assert torch.equal(p.goal_reached[0], r.goal_reached[0, :L])
    assert torch.equal(p.alive_mask[0], alive[:L])
    assert torch.equal(p.policy_action_mask[0], r.policy_action_mask[0, :L])
    np.testing.assert_allclose(p.values[0].numpy(), r.values[0, :L].numpy(), atol=1e-5)
    np.testing.assert_allclose(p.move_log_probs[0].numpy(), r.move_log_probs[0, :L].numpy(),
                               atol=1e-3)
    np.testing.assert_allclose(p.bootstrap_value.numpy(), r.bootstrap_value.numpy(),
                               atol=1e-5)
    assert float(p.rewards.abs().sum()) > 0


# ---------------------------------------------------------------------------
# PPO
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("token,args", [("ppo-naive", []),
                                        ("ppo-ewc", ["--method-args", "lam=1000"])])
def test_the_ppo_updates_move_the_policy_and_value_and_ewc_penalises_after_a_block(
        model, token, args):
    ad = adapter_for(model, spec_for(token, args=args))
    w0 = weights(ad.policy)
    rec = P.run_protocol(ad, arenas_for(model.cfg, 2), schedule=2, keys=P.Keys(42, 0))
    assert rec["n_stored"] == 4 and ad.learner.n_updates == 4
    moved = changed(w0, weights(ad.policy))
    assert any("value_head" in k for k in moved)
    assert any(k.startswith(("rnn.", "movement_mean.", "polar_head.")) for k in moved)
    assert not any(k.startswith("store_head.") for k in moved), "the store head is frozen"
    assert ad.learner.last_stats["grad_steps"] >= 1
    if token == "ppo-ewc":
        meth = ad.learner.method
        assert meth._fisher and meth.speed_weight == 1.0
        # block 1's updates paid the penalty toward block 0's anchor
        assert ad.learner.last_stats["prior_penalty"] > 0
    else:
        assert ad.learner.method is None and "prior_penalty" not in ad.learner.last_stats


def test_ppo_knobs_reach_the_update(model):
    spec = spec_for("ppo-naive", args=["--ppo-lr", "3e-4", "--ppo-epochs", "2",
                                       "--init-log-kappa", "1.0", "--epsilon", "1.0"])
    assert spec["ppo"]["lr"] == 3e-4 and spec["ppo"]["ppo_epochs"] == 2
    assert spec["shaping"]["gamma"] == 0.99 and spec["shaping"]["gae_lambda"] == 0.95
    assert spec["freeze_spread"] is False and spec["ppo"]["lr_warmup_updates"] == 0
    ad = adapter_for(model, spec)
    polar = ad.policy.polar_head
    assert float(polar.log_kappa_head.bias.detach()) == 1.0
    assert ad.learner.optimizer.param_groups[0]["lr"] == 3e-4
    seen = []
    ad.learner.learn = lambda b, k: seen.append(b) or False
    arena = arenas_for(model.cfg, 1)[0]
    ad.begin_block(0, arena)
    play_store(ad, arena)
    # epsilon 1: every action is a random unit step, none scored by the surrogate
    assert float(seen[0].policy_action_mask.sum()) == 0.0
    assert np.allclose(seen[0].move_actions[0].norm(dim=-1).numpy(), 1.0, atol=1e-6)


def test_freeze_spread_means_what_freeze_log_std_means_in_the_trainer():
    """train_navigate's freeze_log_std stops the spread's global parameters
    and leaves a state-dependent head learning. The contract's parents have
    a state-dependent spread, where the flag would do nothing, so it is
    refused there; a global spread freezes as the trainer freezes it."""
    from hopfield_nav.evaluation.checkpoint_io import load_agent

    with pytest.raises(P.ProtocolError, match="does nothing here"):
        spec_for("ppo-naive", args=["--freeze-spread"])
    head_cfg = small_cfg()
    assert head_cfg.agent.state_dependent_std and not head_cfg.agent.freeze_log_std
    ad = adapter_for(small_model(), spec_for("ppo-naive", cfg=head_cfg))
    heads = [p for m in (ad.policy.polar_head.log_kappa_head,
                         ad.policy.polar_head.speed_nu_head) if m is not None
             for p in m.parameters()]
    assert heads and all(p.requires_grad for p in heads)
    cfg = small_cfg()
    cfg.agent = dataclasses.replace(cfg.agent, state_dependent_std=False)
    torch.manual_seed(0)
    m = IW.InWeightsModel(cfg=cfg, agent=load_agent(cfg, None, 0, torch.device("cpu")),
                          device="cpu", raw_config=dataclasses.asdict(cfg),
                          checkpoint="fake")
    for flag, frozen in (("--freeze-spread", True), ("--no-freeze-spread", False)):
        spec = spec_for("ppo-naive", cfg=cfg, args=[flag])
        assert spec["freeze_spread"] is frozen
        polar = adapter_for(m, spec).policy.polar_head
        globals_ = [p for p in (polar.log_kappa, polar.speed_nu) if p is not None]
        assert globals_ and all(p.requires_grad is not frozen for p in globals_)
    # with no flag the learner keeps the parent's own setting
    cfg.agent = dataclasses.replace(cfg.agent, freeze_log_std=True)
    assert spec_for("ppo-naive", cfg=cfg)["freeze_spread"] is True


def _ppo_tuning_id(token: str, g: str, arm: str = "noxi", seed: int = 9001,
                   sched: str = "10x100") -> str:
    return f"smoke--T2-iw-{token}-pre-{arm}-s42@final--{sched}--p{seed}--g{g}"


def test_the_ppo_grid_is_registered_one_knob_at_a_time_around_agenthash():
    from analysis.paper_memory.ppo_grid import ofat

    grid = IW.load_ppo_grid()
    assert grid["name"] == "iw_ppo_grid_v1" and grid["configs"] == ofat(grid["axes"])
    c00 = grid["configs"][0]
    assert c00["id"] == "c00" and c00["axis"] is None
    assert {k: c00["values"][k] for k in IW.PPO_GRID_KNOBS} == {
        k: IW.AGENTHASH_PPO[k] for k in IW.PPO_GRID_KNOBS}
    assert c00["values"]["epsilon"] == 0.0 and c00["values"]["init_log_kappa"] is None
    held = {k: h["value"] for k, h in grid["held"].items()}
    for k in ("n_minibatches", "max_grad_norm", "target_kl"):
        assert held[k] == IW.AGENTHASH_PPO[k]
    assert held["lr_warmup_updates"] == 0
    # one axis at a time: every other configuration moves exactly one knob
    for c in grid["configs"][1:]:
        moved = [k for k in c["values"] if c["values"][k] != c00["values"][k]]
        assert moved == [c["axis"]], c
    lr = {c["values"]["lr"] for c in grid["configs"] if c["axis"] == "lr"}
    assert lr == {3e-5, 3e-4}
    assert "n_minibatches" not in {a["knob"] for a in grid["axes"]}
    assert 11 <= len(grid["configs"]) <= 14


@pytest.mark.parametrize("token", ["ppo-naive", "ppo-ewc"])
def test_every_ppo_tuning_id_the_grid_makes_validates(token):
    cfg = dataclasses.asdict(small_cfg())
    grid = IW.load_ppo_grid()
    seen = set()
    for i, c in enumerate(grid["configs"]):
        for seed in (9001, 9002):
            for sched in ("10x100", "10x200"):
                rid = _ppo_tuning_id(token, f"{i:02d}", seed=seed, sched=sched)
                assert store.parse_run_id(rid).grid == f"{i:02d}"
                s = IW.learner_spec(rid, cfg, protocol_seed=seed, n_arenas=10,
                                    parent_name=("pre",))
                assert s["grid"]["config_id"] == c["id"] and s["grid_point"] == i
                assert s["grid"]["name"] == "iw_ppo_grid_v1"
                assert s["grid"]["sha256"] == store.file_sha256(IW.PPO_GRID_PATH)
                assert s["method_seed"] == seed
                for k in IW.PPO_GRID_KNOBS:
                    assert s["ppo"][k] == c["values"][k]
                assert s["epsilon"] == c["values"]["epsilon"]
                assert s["epsilon_anneal_episodes"] == (
                    200 if c["values"]["epsilon"] > 0 else 0)
                assert s["init_log_kappa"] == c["values"]["init_log_kappa"]
                if token == "ppo-ewc":
                    assert s["method_args"]["lam"] == 100.0
                else:
                    assert s["method_args"] == {}
                seen.add(json.dumps({k: v for k, v in s.items() if k != "method_seed"},
                                    sort_keys=True, default=str))
        # a final run names the same configuration by its id
        s = IW.learner_spec(f"smoke--T2-iw-{token}-pre-noxi-s42@final--3x2--p0", cfg,
                            protocol_seed=0, n_arenas=3, parent_name=("pre",),
                            driver_args=["--grid-config", c["id"]])
        assert s["grid_point"] == i
    # no two configurations make the same learner
    assert len(seen) == len(grid["configs"])


@pytest.mark.parametrize("rid,args,match", [
    # a cloning index past the PPO grid's end
    (_ppo_tuning_id("ppo-naive", "23"), [], "holds 13"),
    (_ppo_tuning_id("ppo-ewc", "13"), [], "holds 13"),
    # a cloning configuration's id on a PPO run, and the reverse
    ("smoke--T2-iw-ppo-ewc-pre-noxi-s42@final--3x2--p0", ["--grid-config", "C_ewc_lam100"],
     "0 configurations of iw_ppo_grid_v1"),
    ("smoke--T2-iw-ewc-pre-noxi-s42@final--3x2--p0", ["--grid-config", "c03"],
     "0 configurations of inweights_methods_grid_v2"),
    # a PPO index on a cloning run lands on another method's configuration
    ("smoke--T2-iw-ewc-pre-noxi-s42@final--10x100--p9001--g03", [], "is 'naive'"),
    # an index and an id that disagree
    (_ppo_tuning_id("ppo-naive", "03"), ["--grid-config", "c04"], "but --g03 is c03"),
    # a grid run takes every knob from its configuration
    (_ppo_tuning_id("ppo-naive", "00"), ["--ppo-lr", "3e-4"], "takes its knobs"),
    (_ppo_tuning_id("ppo-ewc", "00"), ["--method-args", "lam=10"], "takes its knobs"),
    (_ppo_tuning_id("ppo-naive", "00"), ["--epsilon", "0.1"], "takes its knobs"),
    # a paper run of a PPO learner must name its configuration
    ("T2-iw-ppo-naive-pre-noxi-s42@final--10x200--p1", [], "names its configuration"),
])
def test_a_crossed_ppo_or_cloning_id_is_refused(rid, args, match):
    cfg = dataclasses.asdict(small_cfg())
    seed = store.parse_run_id(rid).protocol_seed
    with pytest.raises(P.ProtocolError, match=match):
        IW.learner_spec(rid, cfg, protocol_seed=seed, n_arenas=10, parent_name=("pre",),
                        driver_args=args)


def test_a_ppo_grid_whose_configs_drift_from_its_axes_is_refused(tmp_path):
    grid = json.loads(IW.PPO_GRID_PATH.read_text())
    grid["configs"][1]["values"]["lr"] = 5e-4
    f = tmp_path / "g.json"
    f.write_text(json.dumps(grid))
    with pytest.raises(P.ProtocolError, match="one-at-a-time expansion"):
        IW.load_ppo_grid(f)


AGENTHASH_RUN = Path("/orcd/pool/003/jackking/cls_runs/agent_ckpts/"
                     "navigate_embw_E4a95m2p_gseh_s42/run.json")


def test_ppo_starts_at_agenthashs_settings_not_the_parents_optimizer():
    """Runbook §7.4: PPO's knobs start at Agent-HaSH's run; the parent's ppo
    block is its pretraining's optimizer. Discount and lambda stay the
    parent's (the contract pins them)."""
    cfg = small_cfg()
    cfg.ppo = dataclasses.replace(cfg.ppo, lr=3e-4, clip_coef=0.2, ppo_epochs=4,
                                  n_minibatches=1, target_kl=None, ent_coef=0.01)
    spec = spec_for("ppo-naive", cfg=cfg)
    assert {k: spec["ppo"][k] for k in IW.AGENTHASH_PPO} == IW.AGENTHASH_PPO
    assert spec["ppo"]["gamma"] == cfg.ppo.gamma
    assert spec["ppo"]["gae_lambda"] == cfg.ppo.gae_lambda
    assert set(IW.AGENTHASH_PPO) == set(IW.PPO_FLAGS)
    spec = spec_for("ppo-naive", cfg=cfg, args=["--ppo-clip", "0.3"])
    assert spec["ppo"]["clip_coef"] == 0.3 and spec["ppo"]["lr"] == 1e-4
    if AGENTHASH_RUN.exists():
        run = json.loads(AGENTHASH_RUN.read_text())["config"]["ppo"]
        assert {k: run[k] for k in IW.AGENTHASH_PPO} == IW.AGENTHASH_PPO


class _CellEnv:
    def __init__(self, cell, size=8):
        self.current_location, self.size = np.array(cell), size


def test_the_motion_summary_reads_a_wall_pin_as_train_navigate_does():
    m = IW._Motion(2)
    for _ in range(10):
        # row 0 pushes into the west wall and barely moves; row 1 moves freely
        m.moves([0, 1], [[-1.0, 0.0], [0.0, 1.0]], [[-0.05, 0.0], [0.0, 1.0]],
                [_CellEnv((0, 4)), _CellEnv((4, 4))])
    s = m.summary()
    assert set(s) == set(IW.MOTION_FIELDS) and s["steps"] == 20
    assert s["pin_frac"] == 0.5 and s["clip_frac"] == 0.5 and s["edge_frac"] == 0.5
    assert s["realized_mag"] == pytest.approx((0.05 + 1.0) / 2)


@pytest.mark.parametrize("token,args,keys", [
    ("ppo-ewc", ["--method-args", "lam=100"],
     {"approx_kl", "clip_frac", "move_entropy", "value_loss", "epochs_run"}),
    ("ewc", ["--grid-config", "C_ewc_lam100"], {"clone_nll", "grad_norm"}),
])
@pytest.mark.parametrize("batched", [True, False])
def test_the_learner_record_has_a_line_per_update_and_eval_batch(model, tmp_path, token,
                                                                 args, keys, batched):
    path = tmp_path / IW.LEARNER_LOG
    spec = spec_for(token, args=args)
    ad = IW.InWeightsAdapter(model, spec, stream=42, protocol_seed=0, log_path=path)
    rec = P.run_protocol(ad, arenas_for(model.cfg, 2), schedule=2, keys=P.Keys(42, 0),
                         batched=batched)
    ad.close()
    header, *lines = [json.loads(s) for s in path.read_text().splitlines()]
    assert set(header) == {"attempt", "adapter", "learner", "method"}
    assert lines == ad.log
    store_lines = [x for x in lines if x["phase"] == P.PHASE_STORE]
    eval_lines = [x for x in lines if x["phase"] != P.PHASE_STORE]
    pu, be = rec["per_update"], rec["blockend"]
    assert [x["steps"] for x in store_lines] == [int(s) for s in pu["store_steps"]]
    # every move of every episode reaches the motion summary, capped or not
    assert [x["motion"]["steps"] for x in store_lines] == [int(s) for s in pu["store_steps"]]
    for x in store_lines:
        assert x["learned"] and x["learner"] == spec["learner"] and keys <= set(x["stats"])
    n_eval = sum(int(k) + 1 for k in pu["block"]) + (1 + 2) * P.BLOCKEND_EPISODES
    assert sum(x["rows"] for x in eval_lines) == n_eval
    assert sum(x["n_reached"] for x in eval_lines) == (
        int(pu["eval_reached"].sum()) + int(be["reached"].sum()))
    for x in lines:
        assert set(x["motion"]) == set(IW.MOTION_FIELDS)
    if batched:
        assert len(eval_lines) == len(pu["block"]) + 2
    ev = sum(int(pu["eval_steps"][t, :int(k) + 1].sum()) for t, k in enumerate(pu["block"]))
    ev += int(sum(be["steps"][k, :k + 1].sum() for k in range(2)))
    assert sum(x["motion"]["steps"] for x in eval_lines) == ev


def test_an_attempt_sets_an_earlier_record_aside_and_names_itself(model, tmp_path,
                                                                 monkeypatch):
    """A rerun after a kill: the killed attempt's record is renamed aside,
    never truncated, and each attempt's file starts with a header naming it.
    Every line is on disk as soon as it is written."""
    path = tmp_path / IW.LEARNER_LOG
    arena = arenas_for(model.cfg, 1)[0]
    files = []
    for job in ("111", "222"):
        monkeypatch.setenv("SLURM_JOB_ID", job)
        monkeypatch.delenv("SLURM_ARRAY_TASK_ID", raising=False)
        ad = IW.InWeightsAdapter(model, clone_spec("none"), stream=42, protocol_seed=0,
                                 log_path=path)
        ad.begin_block(0, arena)
        play_store(ad, arena)
        # not closed: the attempt is killed here, and its line is already on disk
        header, *lines = [json.loads(x) for x in path.read_text().splitlines()]
        assert header["attempt"]["job_id"] == job and lines == ad.log
        # a CPU run repeats only on hosts with the same CPU capability
        cpu = torch.backends.cpu.get_cpu_capability()
        assert header["attempt"]["cpu"]["capability"] == cpu
        assert header["attempt"]["device"] == "cpu"
        assert ad.run_record()["cpu"] == IW.cpu_record() and IW.cpu_record()["capability"] == cpu
        files.append((header, path.read_text()))
    aside = sorted(tmp_path.glob(IW.LEARNER_LOG + ".*"))
    assert len(aside) == 1 and aside[0].read_text() == files[0][1]
    assert files[1][0]["attempt"]["earlier_record"] == aside[0].name
    assert files[0][0]["attempt"]["earlier_record"] is None


def test_a_ppo_block_cannot_end_without_its_learner_record(model, monkeypatch):
    """block_boundary checks every store line of the block for KL, clip
    fraction, entropy, value loss, success and the pin shares, so a PPO run
    whose record lacks one ends failed instead of complete."""
    arenas = arenas_for(model.cfg, 2)
    rec = P.run_protocol(adapter_for(model, spec_for("ppo-naive")), arenas, schedule=2,
                         keys=P.Keys(42, 0))
    assert rec["n_stored"] == 4
    real = IW.PPOLearner.learn

    def without_value_loss(self, rollout, k):
        out = real(self, rollout, k)
        self.last_stats = {x: v for x, v in self.last_stats.items() if x != "value_loss"}
        return out

    monkeypatch.setattr(IW.PPOLearner, "learn", without_value_loss)
    with pytest.raises(P.ProtocolError, match=r"lacks \['stats.value_loss'\]"):
        P.run_protocol(adapter_for(model, spec_for("ppo-naive")), arenas, schedule=2,
                       keys=P.Keys(42, 0))
    monkeypatch.setattr(IW.PPOLearner, "learn", real)
    ad = adapter_for(model, spec_for("ppo-naive"))
    ad.begin_block(0, arenas[0])
    play_store(ad, arenas[0])
    ad.log[-1]["motion"]["pin_step_frac"] = None
    with pytest.raises(P.ProtocolError, match="motion.pin_step_frac"):
        ad.block_boundary(0)
    del ad.log[-1]
    with pytest.raises(P.ProtocolError, match="no store line"):
        ad.block_boundary(0)


def test_a_grid_configs_given_arena_id_must_match_the_policy_it_builds(model):
    import copy as copy_

    for key, given in (("multihead", True), ("xdg", True), ("none", False)):
        spec = clone_spec(key)
        assert spec["config"]["given_arena_id"] is given
        assert adapter_for(model, spec).learner.needs_task is given
        grid = copy_.deepcopy(IW._load_grid(spec["grid"]))
        grid["configs"][spec["grid_point"]]["given_arena_id"] = not given
        spec["config"]["given_arena_id"] = not given
        # Its own MonkeyPatch: the test's ``monkeypatch.undo()`` would also undo
        # conftest's PM_ROOT, and paths.root() would then name the real store.
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(IW, "_load_grid", lambda rec, g=grid: g)
            with pytest.raises(P.ProtocolError, match="given_arena_id"):
                adapter_for(model, spec)


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("token,args", [
    ("ewc", ["--grid-config", "C_ewc_lam100"]),
    ("er", ["--grid-config", "B_er_buf10_rb1"]),
    ("xdgsi", ["--grid-config", "N2_xdgsi_g0.5_lam100"]),
    ("ppo-ewc", ["--method-args", "lam=100"])])
def test_a_seeded_run_repeats_exactly_whatever_the_global_torch_state(model, token, args):
    out = []
    for global_seed in (0, 12345):
        torch.manual_seed(global_seed)
        np.random.seed(global_seed)
        ad = adapter_for(model, spec_for(token, args=args))
        rec = P.run_protocol(ad, arenas_for(model.cfg, 2), schedule=3, keys=P.Keys(42, 0))
        out.append((rec, ad.fingerprint(), weights(ad.policy), ad.log))
    records_equal(out[0][0], out[1][0])
    assert out[0][1] == out[1][1]
    assert not changed(out[0][2], out[1][2])
    # the learner record too: a second run in the same process (B10's stats
    # carry the process's running trunk-step totals) records the same lines
    assert out[0][3] == out[1][3]


def test_another_protocol_seed_gives_another_run(model):
    fps = []
    for pseed in (0, 1):
        ad = adapter_for(model, spec_for("ewc", args=["--grid-config", "C_ewc_lam100"],
                                         protocol_seed=pseed), protocol_seed=pseed)
        P.run_protocol(ad, arenas_for(model.cfg, 2), schedule=2, keys=P.Keys(42, pseed))
        fps.append(ad.fingerprint())
    assert fps[0] != fps[1]


@pytest.mark.parametrize("key", ["online_ewc", "multihead", "xdg"])
def test_batched_and_one_at_a_time_evaluation_agree(model, key):
    """The same episodes and the same learning: store-allowed episodes run
    one at a time in both, so their records and the final weights are
    identical. Evaluation gives the same first action to float rounding
    (per-row tasks for the task-conditioned arms); later steps can drift
    where a rounding difference is amplified by the recurrent state, which
    the adapter interface allows (protocol.Adapter), so only a few episodes
    may differ at all."""
    out = []
    for batched in (True, False):
        ad = adapter_for(model, clone_spec(key))
        log = P.ActionLog()
        rec = P.run_protocol(ad, arenas_for(model.cfg, 3), schedule=2, keys=P.Keys(42, 0),
                             batched=batched, action_log=log)
        out.append((rec, ad.fingerprint(), log.by_key()))
    (ra, fa, la), (rb, fb, lb) = out
    assert fa == fb
    for k in ("store_reached", "store_steps", "store_stored", "store_start_cell"):
        assert np.array_equal(ra["per_update"][k], rb["per_update"][k]), k
    assert la.keys() == lb.keys()
    first = max(float(np.abs(la[k][0][1] - lb[k][0][1]).max()) for k in la)
    assert first < 1e-5
    differ = [k for k in la if len(la[k]) != len(lb[k]) or max(
        float(np.abs(x[1] - y[1]).max()) for x, y in zip(la[k], lb[k])) > 1e-4]
    assert len(differ) <= 0.05 * len(la), (len(differ), len(la))


# ---------------------------------------------------------------------------
# The fingerprint
# ---------------------------------------------------------------------------

class _LearnsWhileEvaluated(IW.InWeightsAdapter):
    def end_eval_batch(self, results):
        super().end_eval_batch(results)
        with torch.no_grad():
            next(self.policy.parameters()).add_(1e-3)


class _MethodChangesWhileEvaluated(IW.InWeightsAdapter):
    def end_eval_batch(self, results):
        super().end_eval_batch(results)
        self.learner.method.rng.randint(10)


class _WritesTheBufferWhileEvaluated(IW.InWeightsAdapter):
    def end_eval_batch(self, results):
        super().end_eval_batch(results)
        buf = self.learner.method._buf
        if buf:
            with torch.no_grad():
                buf[-1].obs.view(-1)[0] += 1.0


@pytest.mark.parametrize("store_min", [1, IW.STORE_MIN])
@pytest.mark.parametrize("cls", [_LearnsWhileEvaluated, _MethodChangesWhileEvaluated,
                                 _WritesTheBufferWhileEvaluated])
def test_learning_or_method_state_changing_during_evaluation_fails_the_run(
        model, cls, store_min, monkeypatch):
    """STORE_MIN 1 sends every list of the method state down the store path
    (no copies, version gate), the default the short buffers of a small run
    down the copy path."""
    monkeypatch.setattr(IW, "STORE_MIN", store_min)
    ad = cls(model, clone_spec("er"), stream=42, protocol_seed=0)
    with pytest.raises(P.FingerprintChanged):
        P.run_protocol(ad, arenas_for(model.cfg, 2), schedule=2, keys=P.Keys(42, 0))


class _WritesBehindTheCounterWhileEvaluated(IW.InWeightsAdapter):
    """Writes a stored item through ``.data`` (no version bump) once, during
    the first update evaluation that sees a stored item."""

    wrote_at = None

    def end_eval_batch(self, results):
        super().end_eval_batch(results)
        buf = self.learner.method._buf
        if buf and self.wrote_at is None:
            buf[0].obs.data.view(-1)[0] += 1.0
            self.wrote_at = (self.block, self.n_store)


@pytest.mark.parametrize("write", [False, True])
def test_a_write_behind_the_counter_in_evaluation_is_caught_by_the_block_end_audit(
        model, monkeypatch, write):
    """STORE_MIN 1 makes the replay buffer a store from its first item, and
    the rolling audit is off, so only the block-end audit can see the
    write: the update evaluation's fingerprint does not change (the gate
    reuses the item's digest), and the block-end evaluation's after-call
    hashes every stored item again and fails the run."""
    monkeypatch.setattr(IW, "STORE_MIN", 1)
    cls = _WritesBehindTheCounterWhileEvaluated if write else IW.InWeightsAdapter
    ad = cls(model, clone_spec("er"), stream=42, protocol_seed=0)
    ad._digest = IW.StateDigest(audit_bytes=0)
    audits, boundaries = [], []
    real_all = IW.StateDigest.audit_all
    monkeypatch.setattr(IW.StateDigest, "audit_all",
                        lambda self: audits.append(len(boundaries)) or real_all(self))
    real_boundary = ad.block_boundary
    monkeypatch.setattr(ad, "block_boundary",
                        lambda k: boundaries.append(k) or real_boundary(k))
    if not write:
        P.run_protocol(ad, arenas_for(model.cfg, 2), schedule=2, keys=P.Keys(42, 0))
        assert audits == [1, 2], "one full audit after each block-end evaluation"
        return
    with pytest.raises(IW.StateDigestAudit, match=r"\.data or a numpy view"):
        P.run_protocol(ad, arenas_for(model.cfg, 2), schedule=2, keys=P.Keys(42, 0))
    assert ad.wrote_at == (0, 1)
    assert boundaries == [0] and audits == [1]


@pytest.mark.parametrize("key", ["none", "multihead", "xdg", "ppo-naive"])
def test_every_rnn_of_the_learners_policy_is_flattened_after_the_copy(model, key,
                                                                      monkeypatch):
    """The learner's policy is a deep copy (inside the multihead and XdG
    wrappers, their base), whose RNN weights cuDNN would otherwise compact
    at every forward pass; each recurrent module is flattened once. On the
    CPU flattening changes nothing, so the policy's outputs are the
    agent's."""
    flat = []
    real = torch.nn.RNNBase.flatten_parameters
    monkeypatch.setattr(torch.nn.RNNBase, "flatten_parameters",
                        lambda self: flat.append(id(self)) or real(self))
    spec = spec_for("ppo-naive") if key == "ppo-naive" else clone_spec(key)
    ad = adapter_for(model, spec)
    rnns = [m for m in ad.policy.modules() if isinstance(m, torch.nn.RNNBase)]
    assert rnns and sorted(flat) == sorted(id(m) for m in rnns)
    assert all(m is not r for m in rnns for r in model.agent.modules())


def test_the_state_digest_equals_a_fresh_one_after_any_change():
    t = {"a": torch.arange(6.0), "b": torch.zeros(3, dtype=torch.int64)}
    d = IW.StateDigest()
    first = d(list(t.items()), [("s", 1)])
    assert first == IW.StateDigest()(list(t.items()), [("s", 1)])
    t["a"][2] = 7.0
    second = d(list(t.items()), [("s", 1)])
    assert second != first and second == IW.StateDigest()(list(t.items()), [("s", 1)])
    assert d(list(t.items()), [("s", 2)]) != second
    # a write behind the version counter: outside a store every byte is
    # hashed at every call, so it shows at once
    t["a"].data[0] = -0.0
    third = d(list(t.items()), [("s", 1)])
    assert third != second
    assert third == IW.StateDigest()(list(t.items()), [("s", 1)])


def _clone_batch(i: float, steps: int = 3):
    from hopfield_nav.continual.policy_io import CloneBatch

    return CloneBatch(obs=torch.full((1, steps, 2), float(i)),
                      teacher_move_action=torch.full((1, steps, 2), -float(i)),
                      move_label_mask=torch.ones(1, steps))


class _Held:
    """A method-like object with two stores, a scalar store and a weight."""

    def __init__(self, n: int):
        self.buf = [_clone_batch(i) for i in range(n)]
        self.targets = [(torch.full((1, 3), float(i)), torch.zeros(1, 3)) for i in range(n)]
        self.block_of = list(range(n))
        self.w = torch.arange(4.0)


def _digest_of(obj, d) -> str:
    tensors, scalars = [], []
    IW._state_items(obj, "m", tensors, scalars, {})
    return d(tensors, scalars)


def test_a_store_digest_equals_a_fresh_one_after_any_change():
    m = _Held(40)
    d = IW.StateDigest()
    first = _digest_of(m, d)
    assert first == _digest_of(m, IW.StateDigest())
    changes = {
        "in place": lambda: m.buf[5].obs.add_(1.0),
        "through a view": lambda: m.buf[6].move_label_mask[0, 1:].fill_(0.0),
        "attribute replaced": lambda: setattr(m.buf[7], "obs", torch.zeros(1, 3, 2)),
        "attribute set to None": lambda: setattr(m.buf[8], "teacher_move_action", None),
        "item replaced": lambda: m.buf.__setitem__(3, _clone_batch(99)),
        "item appended": lambda: m.buf.append(_clone_batch(100)),
        "item removed": lambda: m.buf.pop(0),
        "items swapped": lambda: m.buf.__setitem__(slice(1, 3), [m.buf[2], m.buf[1]]),
        "tuple target in place": lambda: m.targets[4][1].add_(2.0),
        "target replaced": lambda: m.targets.__setitem__(9, (torch.ones(1, 3),
                                                            torch.zeros(1, 3))),
        "scalar store": lambda: m.block_of.__setitem__(0, 9),
        "weight": lambda: m.w.mul_(2.0),
    }
    seen = {first}
    for what, change in changes.items():
        change()
        got = _digest_of(m, d)
        assert got == _digest_of(m, IW.StateDigest()), what
        assert got not in seen, what
        seen.add(got)


def test_a_store_has_no_copy_and_an_unchanged_item_is_not_hashed_again(monkeypatch):
    m = _Held(40)
    d = IW.StateDigest(audit_bytes=0)
    _digest_of(m, d)
    # no copies: the weight is hashed where it lives, the stores' items are
    # held (the same tensor objects), not copied
    assert not hasattr(d, "_cache")
    stored = {id(t) for b in m.buf for t in (b.obs, b.teacher_move_action,
                                               b.move_label_mask)}
    stored |= {id(t) for pair in m.targets for t in pair}
    held = [t for e in d._items.values() for t in e[2] if torch.is_tensor(t)]
    assert len(held) == len(stored) == 200 and {id(t) for t in held} == stored
    hashed = []
    real = IW._bytes_digest
    monkeypatch.setattr(IW, "_bytes_digest", lambda t: hashed.append(t) or real(t))
    # the weight (outside a store) is hashed in full at every call; an
    # unchanged store item is not hashed again
    _digest_of(m, d)
    assert len(hashed) == 1 and hashed[0] is m.w
    hashed.clear()
    m.buf[5].obs.add_(1.0)
    _digest_of(m, d)
    assert len(hashed) == 4 and any(t is m.w for t in hashed), hashed
    assert any(t is m.buf[5].obs for t in hashed), hashed


def _word_hash_reference(t: torch.Tensor) -> str:
    """``_word_hashes`` for one tensor in plain Python integers."""
    def low(x):
        x ^= x >> 16
        x = (x * 0x7FEB352D) & 0xFFFFFFFF
        x ^= x >> 15
        x = (x * 0x846CA68B) & 0xFFFFFFFF
        return x ^ (x >> 16)

    b = IW._u8(t).numpy().tobytes()
    n = len(b)
    b += bytes((-n) % 4)
    words = np.frombuffer(b, dtype="<u4").tolist()
    s1 = sum(low(w ^ ((i * 0x9E3779B1) & 0xFFFFFFFF)) for i, w in enumerate(words))
    s2 = sum(low(w ^ ((i * 0x85EBCA77) & 0xFFFFFFFF) ^ 0x5BD1E995)
             for i, w in enumerate(words))
    return f"{n}:{s1:016x}{s2:016x}"


def test_the_word_hash_is_exact_integer_arithmetic_and_sees_any_change(monkeypatch):
    g = torch.Generator().manual_seed(3)
    ts = [torch.randn(5, 7, generator=g), torch.randint(-128, 127, (13,), dtype=torch.int8,
                                                      generator=g),
          torch.rand(3, generator=g) > 0.5, torch.randn(2, 3, dtype=torch.float64,
                                                         generator=g),
          torch.zeros(0), torch.tensor(-0.0), torch.full((9,), float("nan"))]
    got = IW._word_hashes(ts)
    assert got == [_word_hash_reference(t) for t in ts]
    # a tensor's hash does not depend on the batch it is hashed in
    monkeypatch.setattr(IW, "_WORD_BATCH", 1)
    assert IW._word_hashes(ts) == got
    assert IW._word_hashes(ts[::-1]) == got[::-1]
    x = torch.randn(64, generator=g)
    base = IW._word_hashes([x])[0]
    def swap(y):
        y[5], y[9] = y[9].clone(), y[5].clone()

    def two_signs(y):
        y[1:3] = -y[1:3]

    for change in (lambda y: y[17].neg_(),                    # one sign bit
                   lambda y: y.view(torch.int32)[3].add_(1),   # one low bit
                   swap, two_signs):
        y = x.clone()
        change(y)
        assert not torch.equal(y, x)
        assert IW._word_hashes([y])[0] != base


def test_a_write_behind_the_version_counter_is_caught_by_the_audit():
    """.data and numpy writes do not bump a tensor's version counter, so the
    gate reuses the item's digest; the audit rehashes the stored bytes in
    turn and fails on the first call that reaches the item."""
    for write in (lambda b: b.obs.data.view(-1).__setitem__(0, 123.0),
                  lambda b: b.obs.numpy().reshape(-1).__setitem__(0, 123.0)):
        m = _Held(40)
        d = IW.StateDigest(audit_bytes=1)  # one item per call
        _digest_of(m, d)
        write(m.buf[30])
        with pytest.raises(IW.StateDigestAudit, match="version counters"):
            for _ in range(len(m.buf) + len(m.targets) + 1):
                _digest_of(m, d)


def test_the_fingerprint_sees_every_methods_state(model, monkeypatch):
    """Each method's state after a block is in the fingerprint: changing any
    tensor the method holds changes it."""
    for key in ("online_ewc", "si", "er", "clear", "derpp", "lwf"):
        ad = adapter_for(model, clone_spec(key))
        arenas = arenas_for(model.cfg, 2)
        ad.begin_block(0, arenas[0])
        play_store(ad, arenas[0])
        play_store(ad, arenas[0], update=2)
        ad.block_boundary(0)
        ad.begin_block(1, arenas[1])
        play_store(ad, arenas[1], update=3)
        tensors, scalars = [], []
        monkeypatch.setattr(IW, "STORE_MIN", 10**9)
        IW._state_items(ad.learner.method, "method", tensors, scalars, {id(ad.policy): "p"})
        live = [(n, t) for n, t in tensors if t is not None and t.numel()
                and t.dtype.is_floating_point]
        assert live, key
        for store_min in (1, 10**9):
            # every list a store (version gate, no copies), then none
            monkeypatch.setattr(IW, "STORE_MIN", store_min)
            for name, t in live:
                f0 = ad.fingerprint()
                with torch.no_grad():
                    t.view(-1)[0] += 1.0
                assert ad.fingerprint() != f0, (key, name, store_min)


# ---------------------------------------------------------------------------
# The xi arm
# ---------------------------------------------------------------------------

def test_the_xi_arm_reads_xi_from_its_table_at_the_env_position():
    from hopfield_nav.evaluation.protocols import env_xy_float

    m = small_model("xi")
    xi = fake_xi(2)
    ad = adapter_for(m, clone_spec("none", arm="xi", cfg=m.cfg), xi=xi)
    seen = []
    ad.learner.learn = lambda b, k: seen.append(b) or False
    arenas = arenas_for(m.cfg, 2)
    ad.begin_block(0, arenas[0])
    pos = []
    real = ad.label
    ad.label = lambda o: pos.append(env_xy_float(o.env)) or real(o)
    play_store(ad, arenas[0])
    x = seen[0].obs[0]
    want = np.stack([xi.at(0, p) for p in pos])
    np.testing.assert_array_equal(x[:, -EMBED:].numpy(), want)
    rec = P.run_protocol(adapter_for(m, clone_spec("none", arm="xi", cfg=m.cfg), xi=xi),
                         arenas, schedule=2, keys=P.Keys(42, 0))
    assert rec["n_stored"] >= 1
    with pytest.raises(P.ProtocolError, match="xi table holds another arena"):
        bad = adapter_for(m, clone_spec("none", arm="xi", cfg=m.cfg), xi=fake_xi(2))
        bad.xi = type(xi)(xi=xi.xi, arenas=tuple(reversed(xi.arenas)), meta={})
        bad.begin_block(0, arenas[0])
    with pytest.raises(P.ProtocolError, match="needs its xi tables"):
        adapter_for(m, clone_spec("none", arm="xi", cfg=m.cfg))


# ---------------------------------------------------------------------------
# Plans, run ids and refusals
# ---------------------------------------------------------------------------

def test_the_spec_names_the_grid_version_point_and_method(model):
    s = clone_spec("online_ewc")
    assert s["learner"] == "cloning" and s["method_token"] == "ewc"
    assert s["grid"]["version"] == 2 and s["grid"]["config_id"] == "C_ewc_lam100"
    assert s["grid_point"] == 23 and s["config"]["method"] == "online_ewc"
    assert s["labels"]["speed"] == pytest.approx(0.95) and s["method_seed"] == 0
    ad = adapter_for(model, s)
    assert ad.learner.runner.describe()["grid"] == s["grid"]
    d = IW.describe_model(dataclasses.asdict(model.cfg), "x.pt", s)
    assert d["config_keys"]["learner"] == "cloning" and d["config_keys"]["grid_point"] == 23
    p = spec_for("ppo-ewc", args=["--method-args", "lam=10"])
    assert p["method"] == "online_ewc" and p["method_args"]["lam"] == 10.0
    assert p["method_args"]["fisher"] == "true" and p["grid"] is None
    g = spec_for("ppo-ewc", args=["--grid-config", "c03"])
    assert g["grid"]["config_id"] == "c03" and g["grid_point"] == 3
    assert g["ppo"]["ppo_epochs"] == 5 and g["method_args"]["lam"] == 100.0
    d = IW.describe_model(dataclasses.asdict(model.cfg), "x.pt", g)
    assert d["config_keys"]["grid_point"] == 3
    assert_config_keys_listed(d["config_keys"])


@pytest.mark.parametrize("rid_token,args,match", [
    ("ewc", ["--grid-config", "R_none"], "is 'naive'"),
    ("naive", [], "names its grid configuration"),
    ("naive", ["--grid-config", "R_none", "--ppo-lr", "1e-4"], "PPO knob"),
    ("ewc", ["--grid-config", "J_hnet_b10000"], "not ported"),
    ("ppo-naive", ["--method-args", "lam=1"], "method-args for ppo-naive"),
    ("ppo-ewc", ["--grid-config", "C_ewc_lam100"], "0 configurations of iw_ppo_grid"),
    ("naive", ["--grid-config", "R_none", "--bogus"], "not this driver's flags"),
])
def test_the_spec_refuses_what_the_run_id_does_not_say(rid_token, args, match):
    with pytest.raises(P.ProtocolError, match=match):
        spec_for(rid_token, args=args)


def test_a_tuning_id_names_its_grid_point():
    cfg = dataclasses.asdict(small_cfg())
    rid = "smoke--T2-iw-ewc-pre-noxi-s42@16M--10x100--p9001--g23"
    s = IW.learner_spec(rid, cfg, protocol_seed=9001, n_arenas=10, parent_name=("pre",))
    assert s["grid"]["config_id"] == "C_ewc_lam100" and s["grid_point"] == 23
    for g, match in (("g7", "two digits"), ("g99", "holds 58"), ("g00", "is 'naive'")):
        with pytest.raises(P.ProtocolError, match=match):
            IW.learner_spec(rid.replace("g23", g), cfg, protocol_seed=9001, n_arenas=10,
                            parent_name=("pre",))
    with pytest.raises(P.ProtocolError, match="but --g23 is"):
        IW.learner_spec(rid, cfg, protocol_seed=9001, n_arenas=10, parent_name=("pre",),
                        driver_args=["--grid-config", "C_ewc_lam10"])


def test_the_spec_refuses_the_wrong_arm_and_a_model_part_without_the_parent():
    cfg = dataclasses.asdict(small_cfg())
    with pytest.raises(P.ProtocolError, match="xi arm"):
        IW.learner_spec("smoke--T2-iw-naive-pre-xi-s42@final--1x1--p0", cfg,
                        protocol_seed=0, n_arenas=1, parent_name=("pre",),
                        driver_args=["--grid-config", "R_none"])
    with pytest.raises(P.ProtocolError, match="must end in the parent's name -ahc"):
        IW.learner_spec("smoke--T2-iw-naive-pre-noxi-s42@final--1x1--p0", cfg,
                        protocol_seed=0, n_arenas=1, parent_name=("ahc",),
                        driver_args=["--grid-config", "R_none"])


def test_unsupported_configurations_are_refused():
    cfg = small_cfg()
    cfg.agent = dataclasses.replace(cfg.agent, input_abs_position=True)
    with pytest.raises(ValueError, match="abs_position"):
        IW.check_supported(cfg)
    cfg = small_cfg()
    cfg.agent = dataclasses.replace(cfg.agent, memory_backend="hopfield")
    with pytest.raises(ValueError, match="memory_backend"):
        IW.check_supported(cfg)
    cfg = small_cfg()
    cfg.hopfield.persistence_realized = True
    with pytest.raises(P.ProtocolError, match="persistence_realized"):
        spec_for("ppo-naive", cfg=cfg)


def test_the_model_loads_a_checkpoint_file_and_the_learner_trains_a_copy(tmp_path):
    from hopfield_nav.evaluation.checkpoint_io import load_agent

    cfg = small_cfg()
    torch.manual_seed(4)
    agent = load_agent(cfg, None, 0, torch.device("cpu"))
    f = tmp_path / "navigate_final.pt"
    torch.save({"agent_state_dict": agent.state_dict(), "config": dataclasses.asdict(cfg)},
               f)
    m = IW.InWeightsModel.load(f, device="cpu")
    assert not changed(weights(agent), weights(m.agent))
    ad = adapter_for(m, clone_spec("none"))
    P.run_protocol(ad, arenas_for(m.cfg, 2), schedule=1, keys=P.Keys(42, 0))
    assert changed(weights(m.agent), weights(ad.policy))
    assert not changed(weights(agent), weights(m.agent)), "the model stays as loaded"


# ---------------------------------------------------------------------------
# End to end through the store (CPU)
# ---------------------------------------------------------------------------

def _registered_fake_set(n: int = 10):
    specs = fake_specs(n)
    body = json.dumps({"stream": 42, "kind": "test", "protocol_seed": 0, "n": n,
                       "arenas": [s.to_json() for s in specs]})
    contract.install()
    p = mint_fake_testset(42, "test", 0, 30, body=body)
    contract.register_testsets(42)
    return contract.file_sha256(p), specs


PAPER = "T2-iw-ewc-pre-noxi-s42@final--10x10--p0"
CLEAN = {"sha": "0123456789abcdef", "snapshot": "/snapshots/x", "dirty": False}


@pytest.mark.usefixtures("repo_contract")
def test_a_paper_run_end_to_end_from_the_launchers_plan(monkeypatch):
    """plan_fields (as the launcher calls it), plan_run, iw_run (plans again,
    checks the model and adapter against the plan, contract kind iw-protocol),
    validate and score, with a stand-in model for the parent's recorded
    checkpoint (its file and config, a small agent's weights)."""
    _registered_fake_set()
    ckpt = parent_checkpoint(PAPER)
    args = dict(pretraining=pretraining(PAPER), checkpoint=ckpt, stream=42,
                protocol_seed=0, n_arenas=10, episodes=10,
                driver_args=["--grid-config", "C_ewc_lam100", "--device", "cpu"])
    fields = IW.plan_fields(PAPER, **args)
    assert fields["contract_kind"] == "iw-protocol" and fields["method"] == "ewc"
    cfg = fields["config"]
    assert_config_keys_listed(cfg)
    assert cfg["learner"] == "cloning" and cfg["arm"] == "noxi"
    assert cfg["grid_point"] == 23 and cfg["pretraining"] == "T2-iw-pre-noxi-s42@final"
    assert cfg["learner_config"]["grid"]["config_id"] == "C_ewc_lam100"
    planned = store.plan_run(PAPER, "protocol", fields)
    stand_in = small_model(raw_config=parent_config(PAPER), checkpoint=ckpt)
    monkeypatch.setattr(P, "_git_code", lambda: dict(CLEAN))
    m = IW.iw_run(PAPER, model=stand_in, **args)
    assert m["status"] == "complete" and m["config_hash"] == planned["config_hash"]
    assert m["parent"] == "T2-iw-pre-noxi-s42"
    rec = json.loads((paths.run_dir(PAPER) / "adapter.json").read_text())
    assert rec["adapter"]["name"] == "inweights" and rec["record"]["method"] == "ewc"
    v = store.validate(PAPER)
    assert v.valid, v.problems
    s = score.score(PAPER)
    assert {"P", "ACC", "forgetting"} <= set(s)


@pytest.mark.usefixtures("repo_contract")
def test_iw_run_checks_the_adapter_against_the_stores_planned_config(monkeypatch):
    """When the run is planned, iw_run checks the adapter against the store
    manifest's config, not only against the config it plans again."""
    _registered_fake_set()
    ckpt = parent_checkpoint(PAPER)
    args = dict(pretraining=pretraining(PAPER), checkpoint=ckpt, stream=42,
                protocol_seed=0, n_arenas=10, episodes=10,
                driver_args=["--grid-config", "C_ewc_lam100", "--device", "cpu"])
    fields = IW.plan_fields(PAPER, **args)
    fields["config"]["learner_config"]["update"] = "another learner's update"
    store.plan_run(PAPER, "protocol", fields)
    monkeypatch.setattr(P, "_git_code", lambda: dict(CLEAN))
    with pytest.raises(P.ProtocolError, match="the config planned"):
        IW.iw_run(PAPER, model=small_model(raw_config=parent_config(PAPER), checkpoint=ckpt),
                  **args)
    assert store.read_manifest(paths.run_dir(PAPER))["status"] == "planned"


@pytest.mark.usefixtures("repo_contract")
def test_a_smoke_ppo_run_and_a_wrong_model_through_iw_run(monkeypatch):
    _registered_fake_set()
    ckpt = parent_checkpoint(PAPER)
    rid = "smoke--T2-iw-ppo-ewc-pre-noxi-s42@final--3x2--p0"
    args = dict(pretraining=pretraining(PAPER), stream=42, protocol_seed=0, n_arenas=3,
                episodes=2, driver_args=["--method-args", "lam=100", "--device", "cpu"])
    fields = IW.plan_fields(rid, **args)
    assert fields["contract_kind"] is None and fields["method"] == "ppo-ewc"
    assert fields["config"]["learner"] == "ppo"
    # a PPO tuning id plans its grid configuration; two configurations differ
    mint_fake_testset(42, "tune", 9001, 10)
    contract.register_testsets(42)
    hashes = set()
    for g in ("05", "06"):
        tune = f"smoke--T2-iw-ppo-ewc-pre-noxi-s42@final--10x100--p9001--g{g}"
        f = IW.plan_fields(tune, pretraining=pretraining(PAPER), stream=42,
                           protocol_seed=9001, n_arenas=10, episodes=100)
        assert f["config"]["grid_point"] == int(g)
        assert f["config"]["learner_config"]["grid"]["config_id"] == f"c{g}"
        hashes.add(store.config_hash(f["config"]))
    assert len(hashes) == 2
    wrong = small_model(raw_config=parent_config(PAPER), checkpoint="/elsewhere.pt")
    with pytest.raises(P.ProtocolError, match="not .*the file"):
        IW.iw_run(rid, model=wrong, **args)
    other = copy.deepcopy(parent_config(PAPER))
    other["ppo"]["lr"] = 1.0
    with pytest.raises(P.ProtocolError, match="differs"):
        IW.iw_run(rid, model=small_model(raw_config=other, checkpoint=ckpt), **args)
    seen, real = [], P.execute
    monkeypatch.setattr(P, "execute",
                        lambda *a, **k: seen.append(torch.get_num_threads()) or real(*a, **k))
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        m = IW.iw_run(rid, model=small_model(raw_config=parent_config(PAPER),
                                             checkpoint=ckpt), **args)
        # a CPU run computes with CPU_THREADS threads, recorded in its config
        assert seen == [IW.CPU_THREADS] and torch.get_num_threads() == 2
    finally:
        torch.set_num_threads(threads)
    assert m["status"] == "complete" and m["method"] == "ppo-ewc"
    assert m["config"]["adapter"]["cpu_threads"] == IW.CPU_THREADS == 1
    with pytest.raises(P.ProtocolError, match="names its parent"):
        IW.plan_fields(rid, **{**args, "pretraining": None})


def smoke_parent(tid: str, cfg, seed: int = 0, embed: int = 0) -> str:
    """A smoke training in the store that recorded a real in-weights
    checkpoint (``cfg``'s small agent, random weights): planned, running,
    navigate_final.pt written and recorded, complete. Returns the file."""
    from hopfield_nav.evaluation.checkpoint_io import load_agent

    ckpts = paths.run_dir(tid) / "ckpts"
    ckpts.mkdir(parents=True)
    raw = dataclasses.asdict(cfg)
    raw["save_dir"] = str(ckpts)
    store.plan_run(tid, "smoke", {"config": raw})
    store.set_status(tid, "running", job="100")
    torch.manual_seed(seed)
    agent = load_agent(cfg, None, embed, torch.device("cpu"))
    f = ckpts / "navigate_final.pt"
    torch.save({"agent_state_dict": agent.state_dict(), "config": raw}, f)
    store.record_checkpoint(tid, f)
    store.set_status(tid, "complete", env_steps=0)
    return str(f)


@pytest.mark.usefixtures("repo_contract")
@pytest.mark.parametrize("arm", ["noxi", "xi"])
def test_iw_run_loads_the_recorded_checkpoint_file(arm):
    """No stand-in: iw_run loads the parent's recorded file
    (``InWeightsModel.load``), checks it against the plan and runs it."""
    _registered_fake_set()
    parent = f"smoke--T2-iw-pre-{arm}-s42"
    f = smoke_parent(parent, small_cfg(arm), embed=EMBED if arm == "xi" else 0)
    rid = f"smoke--T2-iw-er-pre-{arm}-s42@final--3x2--p0"
    m = IW.iw_run(rid, pretraining=f"{parent}@final", stream=42, protocol_seed=0,
                  n_arenas=3, episodes=2, xi=fake_xi(3) if arm == "xi" else None,
                  driver_args=["--grid-config", "B_er_buf10_rb1", "--device", "cpu"])
    assert m["status"] == "complete" and m["parent_checkpoint"] == f
    rec = json.loads((paths.run_dir(rid) / "adapter.json").read_text())
    assert rec["record"]["checkpoint"] == f
    assert ("xi_tables" in rec["record"]) == (arm == "xi")
    # the learner record: 6 store-allowed episodes and 6 + 3 evaluation batches
    header, *log = [json.loads(s) for s in
                    (paths.run_dir(rid) / IW.LEARNER_LOG).read_text().splitlines()]
    assert header["attempt"]["earlier_record"] is None
    assert sum(x["phase"] == P.PHASE_STORE for x in log) == 6 and len(log) == 15
    assert store.validate(rid).valid


@pytest.mark.usefixtures("repo_contract")
def test_iw_run_refuses_xi_tables_of_another_scaffold():
    """B14 round 3, S1: iw_run checks the xi tables, passed in or loaded,
    against the checkpoint config's scaffold settings
    (``xi_tables.check_xi_scaffold``) and refuses before it plans anything:
    tables of another scaffold, and tables that record none."""
    from analysis.paper_memory import xi_tables

    _registered_fake_set()
    parent = "smoke--T2-iw-pre-xi-s42"
    smoke_parent(parent, small_cfg("xi"), embed=EMBED)
    rid = "smoke--T2-iw-er-pre-xi-s42@final--3x2--p0"
    args = dict(pretraining=f"{parent}@final", stream=42, protocol_seed=0, n_arenas=3,
                episodes=2, driver_args=["--grid-config", "B_er_buf10_rb1", "--device", "cpu"])
    other = fake_xi(3)
    other.meta["scaffold"] = dict(other.meta["scaffold"],
                                  encoder_gain=other.meta["scaffold"]["encoder_gain"] + 1)
    with pytest.raises(P.ProtocolError, match="other scaffold settings.*encoder_gain"):
        IW.iw_run(rid, xi=other, **args)
    bare = fake_xi(3)
    del bare.meta["scaffold"]
    with pytest.raises(P.ProtocolError, match="record no scaffold"):
        IW.iw_run(rid, xi=bare, **args)
    assert not (paths.run_dir(rid) / store.MANIFEST).exists()
    xi_tables.check_xi_scaffold(small_cfg("xi"), fake_xi(3))


@pytest.mark.usefixtures("repo_contract")
def test_a_parent_written_again_with_another_scaffold_ends_parent_changed_not_refused():
    """B14 round 4, S1: iw_run's parent check runs before the model load and
    the scaffold check. A parent written again after the plan with another
    encoder_gain, with the old tables passed in, ends the planned run
    parent_changed (which the launcher plans again) instead of a scaffold
    refusal that would leave it planned on the old sha256."""
    _registered_fake_set()
    parent = "smoke--T2-iw-pre-xi-s42"
    f = smoke_parent(parent, small_cfg("xi"), embed=EMBED)
    rid = "smoke--T2-iw-er-pre-xi-s42@final--3x2--p0"
    args = dict(pretraining=f"{parent}@final", stream=42, protocol_seed=0, n_arenas=3,
                episodes=2, driver_args=["--grid-config", "B_er_buf10_rb1", "--device", "cpu"])
    store.plan_run(rid, "smoke", IW.plan_fields(rid, **args))
    gain = store.read_manifest(parent)["config"]["encoder_gain"]
    _rewrite_parent(parent, f, 99, arm="xi", config_change={"encoder_gain": gain + 1})
    with pytest.raises(store.ParentChanged, match="written again after the plan"):
        IW.iw_run(rid, xi=fake_xi(3), **args)
    m = store.read_manifest(rid)
    assert m["status"] == "failed" and store.end_cause(m) == "parent_changed"


def _rewrite_parent(parent: str, f: str, seed: int, arm: str = "noxi",
                    config_change: dict | None = None) -> str:
    """A new attempt writes the parent's file again and the parent records
    the new bytes (the reviewer's probe); ``config_change`` updates the
    file's config. Returns the new sha256."""
    from hopfield_nav.evaluation.checkpoint_io import load_agent

    d = paths.run_dir(parent)
    for p in (d, d / "ckpts", Path(f)):
        os.chmod(p, os.stat(p).st_mode | 0o200)
    torch.manual_seed(seed)
    other = load_agent(small_cfg(arm), None, EMBED if arm == "xi" else 0, torch.device("cpu"))
    torch.save({"agent_state_dict": other.state_dict(),
                "config": {**store.read_manifest(parent)["config"], **(config_change or {})}},
               f)
    old, new = None, store.file_sha256(Path(f))
    pm = store.read_manifest(parent)
    for e in pm["checkpoints"].values():
        if Path(e["path"]) == Path(f):
            old, e["sha256"] = e["sha256"], new
    assert old is not None and old != new
    store.atomic_write_json(d / store.MANIFEST, pm)
    return new


def test_the_model_load_hashes_the_bytes_it_loads(tmp_path):
    from hopfield_nav.evaluation.checkpoint_io import load_agent

    cfg = small_cfg()
    agent = load_agent(cfg, None, 0, torch.device("cpu"))
    f = tmp_path / "navigate_final.pt"
    torch.save({"agent_state_dict": agent.state_dict(), "config": dataclasses.asdict(cfg)},
               f)
    m = IW.InWeightsModel.load(f, device="cpu")
    assert m.checkpoint_sha256 == store.file_sha256(f)


def test_the_loaded_bytes_and_the_hashed_bytes_are_one_read(tmp_path, monkeypatch):
    """The file is written again between the read and the weights' load: the
    model's weights and its sha256 both come from the first bytes, so the
    hash is not of a second read (which would name the new file) and the
    weights are not from one."""
    from hopfield_nav.evaluation.checkpoint_io import load_agent
    from hopfield_nav.training import clone_methods

    cfg = small_cfg()
    torch.manual_seed(1)
    a = load_agent(cfg, None, 0, torch.device("cpu"))
    torch.manual_seed(2)
    b = load_agent(cfg, None, 0, torch.device("cpu"))
    f = tmp_path / "navigate_final.pt"
    torch.save({"agent_state_dict": a.state_dict(), "config": dataclasses.asdict(cfg)}, f)
    first = f.read_bytes()
    seen = []
    real = clone_methods.load_inweights_agent

    def rewrite_then_load(src, device, *args, **kw):
        torch.save({"agent_state_dict": b.state_dict(), "config": dataclasses.asdict(cfg)},
                   f)
        seen.append(src.getvalue() if isinstance(src, io.BytesIO) else src)
        return real(src, device, *args, **kw)
    monkeypatch.setattr(clone_methods, "load_inweights_agent", rewrite_then_load)
    m = IW.InWeightsModel.load(f, device="cpu")
    assert seen == [first]
    assert m.checkpoint_sha256 == hashlib.sha256(first).hexdigest() != store.file_sha256(f)
    sa, sm = a.state_dict(), m.agent.state_dict()
    assert all(torch.equal(sa[k], sm[k]) for k in sa)


@pytest.mark.parametrize("planned_first", [True, False])
@pytest.mark.usefixtures("repo_contract")
def test_a_parent_written_again_before_the_model_check_ends_the_run_parent_changed(
        monkeypatch, planned_first):
    """Written again after the load and before iw_run's model check: the
    check does not refuse the run, which would leave it planned for a
    person. Not yet planned: execute plans it and its loaded_sha256 check
    ends it failed with cause parent_changed. Planned by the launcher first:
    its config holds the old sha256, so iw_run ends it failed with that
    cause before execute would plan a different config. The launcher plans
    a parent_changed run again. No episode runs."""
    _registered_fake_set()
    parent = "smoke--T2-iw-pre-noxi-s42"
    f = smoke_parent(parent, small_cfg("noxi"))
    rid = "smoke--T2-iw-naive-pre-noxi-s42@final--3x2--p0"
    args = dict(pretraining=f"{parent}@final", stream=42, protocol_seed=0, n_arenas=3,
                episodes=2, driver_args=["--grid-config", "R_none", "--device", "cpu"])
    if planned_first:
        store.plan_run(rid, "smoke", IW.plan_fields(rid, **args))
    model = IW.InWeightsModel.load(f, device="cpu")
    new = _rewrite_parent(parent, f, 99)
    checked = []
    real_check = IW.check_iw_model_is_planned
    monkeypatch.setattr(IW, "check_iw_model_is_planned",
                        lambda *a: checked.append(1) or real_check(*a))
    if planned_first:
        with pytest.raises(store.ParentChanged, match="written again after the plan"):
            IW.iw_run(rid, model=model, **args)
        assert checked == []
    else:
        with pytest.raises(P.ParentChanged, match="written again after the load"):
            IW.iw_run(rid, model=model, **args)
        assert checked == [1]
    m = store.read_manifest(rid)
    assert m["status"] == "failed" and store.end_cause(m) == "parent_changed"
    if not planned_first:
        assert m["parent_checkpoint_sha256"] == new != model.checkpoint_sha256
    assert not (paths.run_dir(rid) / store.BLOCKEND).exists()
    if planned_first:
        # Round 15 item 6d: the launcher's re-plan passes the manifest's
        # config, and the store plans it on the sha256 the parent records
        # now, so the next start runs instead of ending parent_changed again.
        from analysis.paper_memory import launcher
        again = store.plan_run(rid, "smoke", launcher.replan_fields(m),
                               reason="its parent recorded another file")
        assert again["config"]["checkpoint_sha256"] == new
        model = IW.InWeightsModel.load(f, device="cpu")
        assert IW.iw_run(rid, model=model, **args)["status"] == "complete"


@pytest.mark.usefixtures("repo_contract")
def test_a_parent_written_again_after_the_check_ends_the_run_parent_changed(monkeypatch):
    """Written again between the model check and the move to running: the
    driver's loaded_sha256 check ends the run failed, cause parent_changed,
    before any episode."""
    _registered_fake_set()
    parent = "smoke--T2-iw-pre-noxi-s42"
    f = smoke_parent(parent, small_cfg("noxi"))
    model = IW.InWeightsModel.load(f, device="cpu")
    real = IW.testsets.load
    new = {}

    def load_then_rewrite(*a, **k):
        if "sha" not in new:                       # iw_run's first read of the set
            new["sha"] = _rewrite_parent(parent, f, 99)
        return real(*a, **k)
    monkeypatch.setattr(IW.testsets, "load", load_then_rewrite)
    rid = "smoke--T2-iw-naive-pre-noxi-s42@final--3x2--p0"
    with pytest.raises(P.ParentChanged, match="written again after the load"):
        IW.iw_run(rid, pretraining=f"{parent}@final", stream=42, protocol_seed=0,
                  n_arenas=3, episodes=2, model=model,
                  driver_args=["--grid-config", "R_none", "--device", "cpu"])
    m = store.read_manifest(rid)
    assert m["status"] == "failed" and store.end_cause(m) == "parent_changed"
    assert m["parent_checkpoint_sha256"] == new["sha"] != model.checkpoint_sha256
    assert not (paths.run_dir(rid) / store.BLOCKEND).exists()


def test_the_command_line_hands_the_driver_flags_through(monkeypatch):
    got = {}
    monkeypatch.setattr(IW, "iw_run", lambda rid, **kw: got.update(kw, rid=rid) or {
        "run_id": rid, "status": "complete", "env_steps": 0})
    IW.main(["--run-id", PAPER, "--pretraining", "T2-iw-pre-noxi-s42@final",
             "--stream", "42", "--protocol-seed=0", "--n-arenas", "10", "--episodes", "10",
             "--grid-config", "C_ewc_lam100", "--unbatched", "--device", "cpu"])
    assert got["rid"] == PAPER and got["protocol_seed"] == 0 and got["n_arenas"] == 10
    assert got["driver_args"] == ["--grid-config", "C_ewc_lam100", "--unbatched",
                                  "--device", "cpu"]


def test_a_grid_that_holds_an_lr_warmup_is_refused(tmp_path):
    """ppo_update runs no lr schedule, so a grid holding a warmup other than
    Agent-HaSH's 0 is refused rather than recorded and not run."""
    grid = json.loads(IW.PPO_GRID_PATH.read_text())
    assert grid["held"]["lr_warmup_updates"]["value"] == 0
    spec_for("ppo-naive", args=["--grid", str(IW.PPO_GRID_PATH), "--grid-config", "c00"])
    grid["held"]["lr_warmup_updates"]["value"] = 5
    path = tmp_path / "iw_ppo_grid_warmup.json"
    path.write_text(json.dumps(grid))
    with pytest.raises(P.ProtocolError, match="lr_warmup_updates is a trainer schedule"):
        spec_for("ppo-naive", args=["--grid", str(path), "--grid-config", "c00"])


# ---------------------------------------------------------------------------
# Tuning selection (runbook 4.2 step 2, and the fallback FOR JACK AT R3)
# ---------------------------------------------------------------------------

def _sc(p, r):
    return {"p": p, "retention": r}


def test_selection_is_step_2_when_a_configuration_reaches_half_success():
    scores = {"c00": _sc(0.6, 0.40), "c01": _sc(0.5, 0.55), "c02": _sc(0.49, 0.90)}
    assert IW.select_config(scores, center="c00") == ("c01", "step2")
    # a retention tie goes to the center, then to the lower id
    scores["c00"] = _sc(0.6, 0.55)
    assert IW.select_config(scores, center="c00") == ("c00", "step2")
    assert IW.select_config(scores) == ("c00", "step2")
    scores["c00"] = _sc(0.4, 0.55)
    scores["c03"] = _sc(0.7, 0.55)
    assert IW.select_config(scores, center="c00") == ("c01", "step2")


def test_selection_falls_back_when_no_configuration_reaches_half_success():
    # one-episode PPO smokes scored P 0.29 to 0.32: step 2 alone selects nothing
    scores = {"c00": _sc(0.30, 0.50), "c01": _sc(0.32, 0.40), "c02": _sc(0.31, 0.45),
              "c03": _sc(0.29, 0.99)}
    # within 0.02 of the best p (0.32): c00, c01, c02; c03 is 0.03 below
    assert IW.select_config(scores, center="c00") == ("c00", "fallback")
    scores["c02"] = _sc(0.31, 0.60)
    assert IW.select_config(scores, center="c00") == ("c02", "fallback")
    scores["c01"] = _sc(0.32, 0.60)
    assert IW.select_config(scores, center="c00") == ("c01", "fallback")
    assert IW.select_config(scores, center="c01") == ("c01", "fallback")
    # the cloning grid's ids, with no center
    clone = {"R_none": _sc(0.1, 0.2), "A_lr3e-4_rst0_ep1": _sc(0.1, 0.2)}
    assert IW.select_config(clone) == ("A_lr3e-4_rst0_ep1", "fallback")


def test_selection_refuses_scores_that_are_not_finite_numbers():
    for bad in (float("nan"), None, True, "0.5"):
        with pytest.raises(P.ProtocolError, match="not a finite number"):
            IW.select_config({"c00": _sc(0.6, 0.4), "c01": _sc(bad, 0.5)})
    with pytest.raises(P.ProtocolError, match="nothing to select"):
        IW.select_config({})


def test_the_ppo_grid_registers_the_selection_select_ppo_config_reads():
    grid = IW.load_ppo_grid()
    sel = grid["selection"]
    assert sel["usable_p"] == IW.SELECT_USABLE_P == 0.5
    assert sel["fallback_margin"] == IW.SELECT_FALLBACK_MARGIN == 0.02
    assert sel["fallback"].startswith("FOR JACK AT R3")
    assert "select_ppo_config" in sel["code"]
    ids = [c["id"] for c in grid["configs"]]
    scores = {i: _sc(0.30, 0.5) for i in ids}
    assert IW.select_ppo_config(scores, grid) == ("c00", "fallback")
    scores["c05"] = _sc(0.31, 0.6)
    assert IW.select_ppo_config(scores, grid) == ("c05", "fallback")
    with pytest.raises(P.ProtocolError, match="does not hold"):
        IW.select_ppo_config({**scores, "c99": _sc(0.9, 0.9)}, grid)


# ---------------------------------------------------------------------------
# Std-only advantages (PPOConfig.adv_center off): grid v2's c13
# ---------------------------------------------------------------------------

# The sha256 of iw_ppo_grid_v1.json, which the 208 PPO tuning runs and panel
# B's 64 PPO runs record: the file must never change.
V1_SHA256 = "4ca14b144dbb541908eb8d96f599ab0f7cbf0277ab41482c00bf2698ebde5f66"
V2_REL = "analysis/paper_memory/grids/iw_ppo_grid_v2.json"


def _old_normalize_advantages(advantages, alive, real_steps_only=False):
    """updates/ppo.normalize_advantages before PPOConfig.adv_center (B16's
    code, verbatim)."""
    if real_steps_only and alive is not None:
        keep = alive > 0
        real = advantages[keep]
        mean = real.mean()
        std = real.std().clamp_min(1e-8)
        return torch.where(keep, (advantages - mean) / std,
                           torch.zeros_like(advantages))
    mean = advantages.mean()
    std = advantages.std().clamp_min(1e-8)
    return (advantages - mean) / std


def test_std_only_advantages_keep_the_mean_and_divide_by_the_sd():
    """center=False divides by the sd alone: the result is a / sd, its mean
    a's mean / sd and its sd 1. On a 2-step episode the default gives -0.707
    and +0.707 whatever the returns, so an episode that beat the critic and
    one that fell short look the same; std-only keeps the sign of their
    mean. The default is the old function, bit for bit, with and without
    an alive mask."""
    from hopfield_nav.updates.ppo import normalize_advantages as norm

    a = torch.tensor([[0.3, 1.7, -0.4, 2.2, 0.9]])
    got = norm(a, None, center=False)
    assert torch.equal(got, a / a.std())
    assert math.isclose(float(got.mean()), float(a.mean() / a.std()), rel_tol=1e-6)
    assert math.isclose(float(got.std()), 1.0, rel_tol=1e-6)
    alive = torch.tensor([[1.0, 1.0, 1.0, 0.0, 0.0]])
    keep = alive > 0
    got = norm(a, alive, real_steps_only=True, center=False)
    assert torch.equal(got[keep], a[keep] / a[keep].std()) and torch.all(got[~keep] == 0)
    # without the real-step rule the sd runs over the whole pool, as by default
    assert torch.equal(norm(a, alive, center=False), a / a.std())
    for mask, real in ((None, False), (alive, False), (alive, True), (torch.ones_like(a), True)):
        old = _old_normalize_advantages(a, mask, real)
        assert torch.equal(norm(a, mask, real_steps_only=real), old)
        assert torch.equal(norm(a, mask, real_steps_only=real, center=True), old)
    # two 2-step episodes, one better than the critic expected, one worse
    up, down = torch.tensor([[1.0, 3.0]]), torch.tensor([[-3.0, -1.0]])
    half = torch.tensor([[-1.0, 1.0]]) / math.sqrt(2.0)
    for x in (up, down):
        assert torch.allclose(norm(x, None), half)
        sd = float(x[0, 1] - x[0, 0]) / math.sqrt(2.0)
        assert torch.equal(norm(x, None, center=False), x / x.std())
        assert torch.allclose(norm(x, None, center=False), x / sd)
    assert torch.equal(norm(up, None), norm(down, None))
    assert float(norm(up, None, center=False).mean()) > 0 > float(
        norm(down, None, center=False).mean())


def _captured_episode(model, spec):
    """One store-allowed episode's rollout, as the learner would get it."""
    ad = adapter_for(model, spec)
    seen = []
    ad.learner.learn = lambda b, k: seen.append(b) or False
    arena = arenas_for(model.cfg, 1)[0]
    ad.begin_block(0, arena)
    play_store(ad, arena)
    return ad, seen[0]


def _one_update(ad, batch, ppo_cfg):
    from hopfield_nav.updates.ppo import ppo_update

    policy = copy.deepcopy(ad.learner.policy)
    opt = torch.optim.Adam([p for p in policy.parameters() if p.requires_grad],
                           lr=ppo_cfg.lr)
    torch.manual_seed(0)
    policy.train()
    stats = ppo_update(policy, [batch], ppo_cfg, opt)
    return stats, weights(policy)


def test_ppo_update_passes_adv_center_and_its_default_is_the_old_update(model, monkeypatch):
    """ppo_update hands PPOConfig.adv_center to normalize_advantages. With
    the default (True) the update is the old one bit for bit: the same
    weights and losses as with B16's normalisation patched in. With
    adv_center off the weights move elsewhere."""
    from hopfield_nav.updates import ppo as ppo_mod

    spec = spec_for("ppo-naive", args=["--grid-config", "c00"])
    ad, batch = _captured_episode(model, spec)
    cfg = ad.learner.ppo_cfg
    assert cfg.adv_center is True and "adv_center" not in spec["ppo"]
    calls = []
    real = ppo_mod.normalize_advantages
    monkeypatch.setattr(ppo_mod, "normalize_advantages",
                        lambda *a, **k: calls.append(k.get("center")) or real(*a, **k))
    s_new, w_new = _one_update(ad, batch, cfg)
    s_off, w_off = _one_update(ad, batch, dataclasses.replace(cfg, adv_center=False))
    assert calls == [True, False]
    monkeypatch.setattr(ppo_mod, "normalize_advantages",
                        lambda a, alive, real_steps_only=False, **k:
                        _old_normalize_advantages(a, alive, real_steps_only))
    s_old, w_old = _one_update(ad, batch, cfg)
    assert changed(w_old, w_new) == []
    assert s_old.keys() == s_new.keys()
    for k in s_old:                                  # NaN equals NaN here
        assert s_old[k] == s_new[k] or (s_old[k] != s_old[k] and s_new[k] != s_new[k]), k
    assert changed(w_new, w_off)


def test_grid_v2_is_v1_and_c13_and_v1_is_unchanged():
    """v2 extends v1 by one axis, adv_center: c00 to c12 are v1's at the same
    index and id, with adv_center at its center (true), and c13 is c00 with
    adv_center false. v1's file is the one the existing runs record; its
    held knobs and selection carry over."""
    v1 = IW.load_ppo_grid()
    v2 = IW.load_ppo_grid(IW.PPO_GRID_V2_PATH)
    assert store.file_sha256(IW.PPO_GRID_PATH) == V1_SHA256
    assert v2["name"] == "iw_ppo_grid_v2" and v2["version"] == 2
    assert v2["extends"]["sha256"] == V1_SHA256
    assert IW._grid_file(v2["extends"]["file"]) == IW.PPO_GRID_PATH
    assert IW._grid_file(V2_REL) == IW.PPO_GRID_V2_PATH
    assert len(v2["configs"]) == 14
    for c1, c2 in zip(v1["configs"], v2["configs"]):
        assert c2 == {**c1, "values": {**c1["values"], "adv_center": True}}
    c13 = v2["configs"][13]
    assert c13 == {"id": "c13", "axis": "adv_center",
                   "values": {**v1["configs"][0]["values"], "adv_center": False}}
    assert v2["held"] == v1["held"] and v2["axes"][:-1] == v1["axes"]
    for k in ("usable_p", "fallback_margin", "fallback"):
        assert v2["selection"][k] == v1["selection"][k]


def test_a_grid_that_breaks_its_extension_is_refused(tmp_path):
    """A base whose bytes changed, and an extension that moves a base axis,
    a held knob or a selection number, are refused on load."""
    base = tmp_path / "base.json"
    base.write_bytes(IW.PPO_GRID_PATH.read_bytes())
    v2 = json.loads(IW.PPO_GRID_V2_PATH.read_text())
    v2["extends"]["file"] = str(base)

    def load(g, b=None):
        if b is not None:
            base.write_text(json.dumps(b))
        f = tmp_path / "v2.json"
        f.write_text(json.dumps(g))
        return IW.load_ppo_grid(f)

    assert len(load(v2)["configs"]) == 14
    b = json.loads(IW.PPO_GRID_PATH.read_text())
    with pytest.raises(P.ProtocolError, match="no longer has the sha256"):
        load(v2, b)                                  # re-serialised: other bytes
    base.write_bytes(IW.PPO_GRID_PATH.read_bytes())
    g = copy.deepcopy(v2)
    g["held"]["target_kl"]["value"] = 0.2
    with pytest.raises(P.ProtocolError, match="held knobs"):
        load(g)
    g = copy.deepcopy(v2)
    g["selection"]["fallback_margin"] = 0.05
    with pytest.raises(P.ProtocolError, match="fallback_margin"):
        load(g)
    from analysis.paper_memory.ppo_grid import ofat

    g = copy.deepcopy(v2)
    g["axes"][0]["levels"] = [3e-5, 1e-4, 1e-3]
    g["configs"] = ofat(g["axes"])
    with pytest.raises(P.ProtocolError, match="first 7 axes"):
        load(g)


@pytest.mark.parametrize("token", ["ppo-naive", "ppo-ewc"])
def test_c13_specs_switch_off_adv_center_and_v2s_other_configs_are_v1s_learners(
        token, model):
    """A --g13 run names v2 by --grid (a path from the repository root) and
    plans adv_center False, with c00's knobs; its learner's PPOConfig holds
    it. Under v2, c00 to c12 give v1's spec but for the grid record, and no
    spec of theirs records adv_center, so configs planned before the field
    plan the same. Without --grid, --g13 is past v1's end."""
    cfg = dataclasses.asdict(small_cfg())
    v1 = IW.load_ppo_grid()
    for seed in (9001, 9002):
        for sched in ("10x100", "10x200"):
            rid = _ppo_tuning_id(token, "13", seed=seed, sched=sched)
            s = IW.learner_spec(rid, cfg, protocol_seed=seed, n_arenas=10,
                                parent_name=("pre",), driver_args=["--grid", V2_REL])
            assert s["ppo"]["adv_center"] is False and s["grid_point"] == 13
            assert s["grid"] == {"name": "iw_ppo_grid_v2", "version": 2, "file": V2_REL,
                                 "sha256": store.file_sha256(IW.PPO_GRID_V2_PATH),
                                 "config_id": "c13"}
            c00 = IW.learner_spec(rid.replace("--g13", "--g00"), cfg, protocol_seed=seed,
                                  n_arenas=10, parent_name=("pre",))
            assert {k: v for k, v in s["ppo"].items() if k != "adv_center"} == c00["ppo"]
            assert {k: v for k, v in s.items() if k not in ("ppo", "grid", "grid_point")} \
                == {k: v for k, v in c00.items() if k not in ("ppo", "grid", "grid_point")}
    assert IW.PPOLearner(model.agent, s, torch.device("cpu")).ppo_cfg.adv_center is False
    for i, c in enumerate(v1["configs"]):
        rid = _ppo_tuning_id(token, f"{i:02d}")
        s1 = IW.learner_spec(rid, cfg, protocol_seed=9001, n_arenas=10, parent_name=("pre",))
        s2 = IW.learner_spec(rid, cfg, protocol_seed=9001, n_arenas=10, parent_name=("pre",),
                             driver_args=["--grid", V2_REL])
        assert "adv_center" not in s1["ppo"] and "adv_center" not in s2["ppo"]
        assert s2["grid"]["config_id"] == c["id"] == s1["grid"]["config_id"]
        assert {**s2, "grid": None} == {**s1, "grid": None}
    final = IW.learner_spec(f"smoke--T2-iw-{token}-pre-noxi-s42@final--3x2--p0", cfg,
                            protocol_seed=0, n_arenas=3, parent_name=("pre",),
                            driver_args=["--grid", V2_REL, "--grid-config", "c13"])
    assert final["grid_point"] == 13 and final["ppo"]["adv_center"] is False
    with pytest.raises(P.ProtocolError, match="holds 13"):
        IW.learner_spec(_ppo_tuning_id(token, "13"), cfg, protocol_seed=9001, n_arenas=10,
                        parent_name=("pre",))


def test_selection_reads_v2_and_takes_c13_beside_v1s_configurations():
    """select_ppo_config's default grid is v2: without a c13 score it
    selects what v1 selects (same center and numbers), and c13 competes on
    the same rule, at step 2 and in the fallback."""
    v1 = IW.load_ppo_grid()
    rng = np.random.default_rng(0)
    for _ in range(50):
        scores = {c["id"]: _sc(float(rng.uniform(0.0, 0.4)), float(rng.uniform(0.2, 0.8)))
                  for c in v1["configs"]}
        assert IW.select_ppo_config(scores) == IW.select_ppo_config(scores, v1)
    scores = {c["id"]: _sc(0.30, 0.5) for c in v1["configs"]}
    assert IW.select_ppo_config(scores) == ("c00", "fallback")
    assert IW.select_ppo_config({**scores, "c13": _sc(0.31, 0.5)}) == ("c00", "fallback")
    assert IW.select_ppo_config({**scores, "c13": _sc(0.31, 0.6)}) == ("c13", "fallback")
    assert IW.select_ppo_config({**scores, "c13": _sc(0.55, 0.1)}) == ("c13", "step2")
    with pytest.raises(P.ProtocolError, match="does not hold"):
        IW.select_ppo_config({**scores, "c13": _sc(0.31, 0.6)}, v1)


def test_the_stdadv_tranche_is_c13s_16_tuning_runs():
    """T2-iw-tune-stdadv: both PPO methods, both arms, 100 and 200 per arena,
    10 arenas, the tuning seeds 9001 and 9002, from the native pretrainings
    at final, as the PPO runs of T2-iw-tune-first and -rest; each id ends
    --g13 and names v2. None is an id those tranches hold."""
    from analysis.paper_memory import launcher

    d = Path(launcher.__file__).resolve().parent / "tranches"
    t, _ = launcher.load_tranche(d / "T2-iw-tune-stdadv.yaml")
    assert not launcher.tranche_hold(t, d / "T2-iw-tune-stdadv.yaml")
    specs = launcher.expand(t)
    assert len(specs) == len({s.run_id for s in specs}) == 16
    got = set()
    for s in specs:
        rid = store.parse_run_id(s.run_id)
        assert rid.grid == "13" and rid.kind == "protocol" and rid.n_arenas == 10
        assert s.driver_args == ("--grid", V2_REL)
        assert s.pretraining == f"T2-iw-pre-{rid.arm}-s42@final"
        got.add((s.method, rid.arm, rid.schedule, rid.protocol_seed))
    assert got == {(m, a, n, p) for m in ("ppo-naive", "ppo-ewc") for a in ("noxi", "xi")
                   for n in (100, 200) for p in (9001, 9002)}
    old = set()
    for name in ("T2-iw-tune-first", "T2-iw-tune-rest"):
        old |= {s.run_id for s in launcher.expand(launcher.load_tranche(d / f"{name}.yaml")[0])}
    ppo_old = {r for r in old if "-ppo-" in r}
    assert len(ppo_old) == 208
    assert not old & {s.run_id for s in specs}
    # the same runs as the PPO tuning runs but for the grid point
    assert {s.run_id.replace("--g13", "--g00") for s in specs} <= ppo_old


@pytest.mark.usefixtures("repo_contract")
def test_a_c13_tuning_run_plans_and_a_c13_smoke_run_completes(monkeypatch):
    """Through plan_fields, as the launcher calls it: a paper tuning id of
    c13 plans grid v2, adv_center False and passes the contract (plan_run),
    and a v1 tuning id plans no adv_center. A smoke run of c13 through
    iw_run completes, its updates normalising with center=False."""
    from hopfield_nav.updates import ppo as ppo_mod

    _registered_fake_set()
    ckpt = parent_checkpoint(PAPER)
    mint_fake_testset(42, "tune", 9001, 10)
    contract.register_testsets(42)
    tune = "T2-iw-ppo-naive-pre-noxi-s42@final--10x100--p9001--g13"
    f = IW.plan_fields(tune, pretraining=pretraining(PAPER), checkpoint=ckpt, stream=42,
                       protocol_seed=9001, n_arenas=10, episodes=100,
                       driver_args=["--grid", V2_REL])
    lc = f["config"]["learner_config"]
    assert f["contract_kind"] == "iw-protocol" and f["config"]["grid_point"] == 13
    assert lc["ppo"]["adv_center"] is False and lc["grid"]["file"] == V2_REL
    store.plan_run(tune, "protocol", f)
    f00 = IW.plan_fields(tune.replace("--g13", "--g00"), pretraining=pretraining(PAPER),
                         checkpoint=ckpt, stream=42, protocol_seed=9001, n_arenas=10,
                         episodes=100)
    assert "adv_center" not in f00["config"]["learner_config"]["ppo"]
    assert f00["config"]["learner_config"]["grid"]["name"] == "iw_ppo_grid_v1"
    rid = "smoke--T2-iw-ppo-naive-pre-noxi-s42@final--3x2--p0"
    args = dict(pretraining=pretraining(PAPER), stream=42, protocol_seed=0, n_arenas=3,
                episodes=2, driver_args=["--grid", V2_REL, "--grid-config", "c13",
                                         "--device", "cpu"])
    calls, real = [], ppo_mod.normalize_advantages
    monkeypatch.setattr(ppo_mod, "normalize_advantages",
                        lambda *a, **k: calls.append(k.get("center")) or real(*a, **k))
    monkeypatch.setattr(P, "_git_code", lambda: dict(CLEAN))
    m = IW.iw_run(rid, model=small_model(raw_config=parent_config(PAPER), checkpoint=ckpt),
                  **args)
    assert m["status"] == "complete"
    assert m["config"]["learner_config"]["ppo"]["adv_center"] is False
    assert calls and set(calls) == {False}
