"""B14: the in-context adapter, the k10pass schedule and the probe (CPU).

The agent is a small in-context NavAgent (memory off, polar head, the
3-layer GRU at width 16) on the fake 8 x 8 arenas of the B6 tests, built from
the contract-passing ictx configs (``fixtures_b4b5``: the main arms, the
aided arm and the PPO arm) with the arena size, view and width shrunk. The
collector's vectorhash is ``StubVectorHash``, and the adapter's xi tables are
its lookup at every cell (``xi_tables.arena_table``).
"""
from __future__ import annotations

import copy
import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from analysis.paper_memory import contract, ictx_equivalence as EQ, paths, score, store
from analysis.paper_memory import incontext_adapter as IC
from analysis.paper_memory import protocol as P
from analysis.paper_memory.tests.fake_agenthash import OBS, SIZE, RandomWalkAdapter, fake_specs
from analysis.paper_memory.tests.fixtures_b4b5 import (  # noqa: F401 (fixture)
    assert_config_keys_listed, mint_fake_testset, ppo_config, repo_contract,
    train_config)

HIDDEN = 16
EMBED = 8
NPOS = 60
T_TRIAL = 30
#: (run-id arm, contract training kind) of every ictx family the adapter serves
FAMILIES = [("noxi", "ictx-train"), ("xi", "ictx-train"), ("xi-aided", "ictx-aided-train"),
            ("noxi", "ictx-ppo-train"), ("xi", "ictx-ppo-train")]


# ---------------------------------------------------------------------------
# A small in-context model
# ---------------------------------------------------------------------------

def raw_config(arm: str = "xi", kind: str = "ictx-train") -> dict:
    return ppo_config(arm) if kind.startswith("ictx-ppo") else train_config("ictx", arm)


def small_cfg(arm: str = "xi", kind: str = "ictx-train", hidden: int = HIDDEN):
    from hopfield_nav.evaluation.checkpoint_io import cfg_from_checkpoint

    cfg = cfg_from_checkpoint(raw_config(arm, kind))
    cfg.env = dataclasses.replace(cfg.env, size=SIZE, observation_size=OBS, goal_radius=1.0)
    # B13's checkpoints run the GRU with its own tanh (the fixture keeps
    # Agent-HaSH's relu, which a GRU refuses)
    cfg.agent = dataclasses.replace(cfg.agent, hidden_size=hidden,
                                    rnn_nonlinearity="tanh")
    if IC.ARM_READS_XI[arm]:
        cfg.agent = dataclasses.replace(cfg.agent, encoded_state_dim=EMBED)
    cfg.steps_per_rollout = T_TRIAL
    cfg.batch_envs = 1
    cfg.device = "cpu"
    return cfg


def small_model(arm: str = "xi", kind: str = "ictx-train", seed: int = 0,
                checkpoint: str = "fake", raw=None) -> IC.InContextModel:
    from hopfield_nav.evaluation.checkpoint_io import load_agent

    cfg = small_cfg(arm, kind)
    embed = EMBED if IC.ARM_READS_XI[arm] else 0
    torch.manual_seed(seed)
    agent = load_agent(cfg, None, embed, torch.device("cpu"))
    if embed:
        with torch.no_grad():
            agent.encoded_state_scale.copy_(torch.linspace(0.5, 2.0, EMBED))
    sha = store.file_sha256(Path(checkpoint)) if Path(checkpoint).is_file() else None
    return IC.InContextModel(cfg=cfg, agent=agent, device="cpu",
                             raw_config=raw if raw is not None else dataclasses.asdict(cfg),
                             checkpoint=checkpoint, embed_dim=embed, checkpoint_sha256=sha)


def stub_vh():
    from hopfield_nav.tests.fixtures import StubVectorHash
    return StubVectorHash(Npos=NPOS, embed_dim=EMBED)


def stub_xi(specs, cfg=None):
    """XiTables holding the stub vectorhash's lookup at every cell, recording
    the scaffold settings of ``cfg`` (default: the small xi model's)."""
    from analysis.paper_memory.xi_tables import XiTables, _scaffold_of, arena_table
    vh = stub_vh()
    return XiTables(xi=np.stack([arena_table(vh, s) for s in specs]),
                    arenas=tuple(specs),
                    meta={"stub": True, "scaffold": _scaffold_of(cfg or small_cfg("xi"))})


def arenas_for(cfg, n: int = 3, seed: int = 0):
    return P.build_arenas(fake_specs(n, seed), cfg.env, "continuous", 1.0)


def adapter_for(model, arenas):
    xi = stub_xi([a.spec for a in arenas]) if model.embed_dim else None
    return IC.InContextAdapter(model, xi=xi)


def collector_for(model, B: int = 1):
    from hopfield_nav.rollout.collector import RolloutCollector
    cfg = copy.deepcopy(model.cfg)
    cfg.batch_envs = B
    return RolloutCollector(stub_vh(), cfg, model.embed_dim, torch.device("cpu"))


def lifetime_for(model, arenas, *, B: int = 1, k: int = 2, epsilon: float = 0.0,
                 teacher_beta=None, seed: int = 0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    envs = [copy.deepcopy(a.env) for a in arenas]
    for i, e in enumerate(envs):
        e.rng = np.random.RandomState(100 * seed + i)
    return EQ.record_lifetime(collector_for(model, B), model.agent, envs,
                              [a.offset for a in arenas], n_envs=len(arenas), k=k,
                              epsilon=epsilon, teacher_beta=teacher_beta)


# ---------------------------------------------------------------------------
# Equivalence with B13's training lifetimes
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("arm,kind", FAMILIES)
@pytest.mark.parametrize("seed", [0, 1])
def test_the_adapter_reads_and_outputs_what_a_training_lifetime_does_bit_for_bit(
        arm, kind, seed):
    """One row per lifetime (batch_envs 1): through the driver, the adapter's
    every input, state read, movement distribution, value and next state
    equal the collector's bit for bit, at every step of every trial of a
    3-arena lifetime in block order (k = 2: 9 trials), and its state after
    each trial is the collector's h_final."""
    model = small_model(arm, kind, seed)
    arenas = arenas_for(model.cfg, 3, seed)
    life = lifetime_for(model, arenas, seed=seed,
                        epsilon=0.3 if kind.startswith("ictx-ppo") else 0.0)
    assert [tr.env_index for tr in life.trials] == [0, 0, 1, 1, 0, 2, 2, 0, 1]
    ad = adapter_for(model, arenas)
    cmp = EQ.compare(ad, life, 0, EQ.replay(ad, arenas, life, 0))
    assert cmp["problems"] == []
    assert cmp["bitwise"], cmp
    assert cmp["trial_boundaries_ok"] == len(life.trials) == 9
    assert cmp["steps"] > 9


def test_the_lifetime_test_sees_both_trial_ends_and_teacher_driven_steps():
    """The comparison covers trials that end at the goal and trials that end
    at the cap, and a lifetime in which the teacher moves (beta 0.5, the
    supervised stage's teacher with half the moves) compares the same."""
    ends = set()
    for seed in range(6):
        model = small_model("xi", "ictx-train", seed)
        arenas = arenas_for(model.cfg, 3, seed)
        life = lifetime_for(model, arenas, seed=seed, teacher_beta=0.5)
        ends |= {bool(tr.reached[0]) for tr in life.trials}
        ad = adapter_for(model, arenas)
        cmp = EQ.compare(ad, life, 0, EQ.replay(ad, arenas, life, 0))
        assert cmp["bitwise"], cmp
    assert ends == {True, False}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_the_comparison_reads_tensors_on_the_host_and_the_device():
    """On a GPU the collector keeps h_final on the host and the adapter keeps
    its state on the device; the comparison reads both (B14's first GPU job,
    31605440, stopped here with a device mismatch)."""
    a = torch.arange(6, dtype=torch.float32).view(2, 3)
    assert EQ._same_bits(a.cuda(), a)
    assert not EQ._same_bits(a.cuda(), a + 1)
    assert EQ._maxdiff(a.cuda(), a + 0.5) == 0.5


def test_a_reverted_trial_boundary_rule_fails_the_comparison(monkeypatch):
    """The test fails when the adapter breaks training's rules: resetting the
    state at a trial start, or carrying the previous action into it."""
    model = small_model("xi", "ictx-train", 0)
    arenas = arenas_for(model.cfg, 3, 0)
    life = lifetime_for(model, arenas)
    ad = adapter_for(model, arenas)

    def reset_state(arena, start, mode, _orig=ad.begin_episode):
        _orig(arena, start, mode)
        ad._ep.h = None
    monkeypatch.setattr(ad, "begin_episode", reset_state)
    cmp = EQ.compare(ad, life, 0, EQ.replay(ad, arenas, life, 0))
    assert not cmp["bitwise"]
    assert any("previous trial's final state" in p for p in cmp["problems"])

    ad = adapter_for(model, arenas)
    real = IC.policy_input

    def stale(specs, obs, xi, device):
        for o in obs:
            o.prev_action = np.array([0.25, -0.5], np.float32)
        return real(specs, obs, xi, device)
    monkeypatch.setattr(IC, "policy_input", stale)
    cmp = EQ.compare(ad, life, 0, EQ.replay(ad, arenas, life, 0))
    assert any("previous-step input is not zero" in p for p in cmp["problems"])


def test_a_scaled_xi_input_fails_the_comparison(monkeypatch):
    """Scaling xi in the adapter (the model already scales it) is caught."""
    model = small_model("xi", "ictx-train", 0)
    arenas = arenas_for(model.cfg, 3, 0)
    life = lifetime_for(model, arenas)
    ad = adapter_for(model, arenas)
    ad.xi = dataclasses.replace(ad.xi, xi=ad.xi.xi * 2.0)
    cmp = EQ.compare(ad, life, 0, EQ.replay(ad, arenas, life, 0))
    assert cmp["steps_differing_in_any_bit"]["x"] == cmp["steps"]


def test_rows_of_the_training_batch_compare_to_float_tolerance():
    """With the training batch of 8 rows, each row's replay agrees with its
    row of the batch to float tolerance (a batch of 8 rounds its matrix
    products differently from a batch of 1)."""
    model = small_model("xi", "ictx-train", 0)
    arenas = arenas_for(model.cfg, 3, 0)
    life = lifetime_for(model, arenas, B=8)
    worst = 0.0
    for row in range(8):
        ad = adapter_for(model, arenas)
        cmp = EQ.compare(ad, life, row, EQ.replay(ad, arenas, life, row))
        assert cmp["problems"] == [], cmp["problems"]
        assert cmp["trial_boundaries_ok"] == 9
        assert cmp["steps_differing_in_any_bit"]["x"] == 0
        worst = max(worst, *cmp["max_abs_diff"].values())
    assert worst < 1e-5


def test_an_evaluation_episode_from_a_copy_matches_a_rollout_from_that_state():
    model = small_model("xi", "ictx-train", 0)
    arenas = arenas_for(model.cfg, 3, 0)
    life = lifetime_for(model, arenas)
    ad = adapter_for(model, arenas)
    EQ.replay(ad, arenas, life, 0)
    for j, a in enumerate(arenas):
        r = EQ.eval_copy_check(ad, collector_for(model), model.agent, a,
                               copy.deepcopy(a.env), a.offset)
        assert r["steps"] == r["adapter_passes"] > 0
        assert r["reached"] == r["collector_reached"]
        assert r["steps_differing_in_any_bit"] == 0
        assert r["state_unchanged"] and r["fingerprint_unchanged"]


# ---------------------------------------------------------------------------
# State carry, copies, the fingerprint
# ---------------------------------------------------------------------------

def _store_row(arena, update):
    return P.Keys(42, 0).row(arena, P.PHASE_STORE, update, 0)


def test_store_episodes_carry_the_state_and_evaluation_works_on_copies():
    model = small_model("xi")
    arenas = arenas_for(model.cfg, 2)
    ad = adapter_for(model, arenas)
    ad.begin_block(0, arenas[0])
    assert ad.state() is None
    P._play(ad, [_store_row(arenas[0], 1)], 200, P.STORE, batch=False)
    h1 = ad.state()
    assert h1 is not None and h1.shape == (3, 1, HIDDEN) and ad.n_store == 1
    fp = ad.fingerprint()
    rows = [P.Keys(42, 0).row(a, P.PHASE_UPDATE_EVAL, 1, 0) for a in arenas[:1]]
    P.evaluate(ad, rows, 100, batched=True)
    P.evaluate(ad, rows, 100, batched=False)
    assert torch.equal(ad.state(), h1) and ad.fingerprint() == fp
    P._play(ad, [_store_row(arenas[0], 2)], 200, P.STORE, batch=False)
    assert not torch.equal(ad.state(), h1) and ad.fingerprint() != fp


def test_every_evaluation_row_starts_from_the_same_state():
    """A batch of evaluation rows starts each from its own copy of the true
    state: row n's first pass reads exactly the true state."""
    model = small_model("xi")
    arenas = arenas_for(model.cfg, 3)
    ad = adapter_for(model, arenas)
    ad.begin_block(0, arenas[0])
    P._play(ad, [_store_row(arenas[0], 1)], 200, P.STORE, batch=False)
    h = ad.state()
    seen = []
    real = ad._forward

    def fwd(x, hh):
        seen.append(hh.clone())
        return real(x, hh)
    ad._forward = fwd
    ad.begin_block(1, arenas[1])
    ad.begin_block(2, arenas[2])
    rows = [P.Keys(42, 0).row(arenas[j], P.PHASE_BLOCKEND, 1, e)
            for j in range(3) for e in range(4)]
    P.evaluate(ad, rows, 100, batched=True)
    assert seen[0].shape == (3, 12, HIDDEN)
    assert torch.equal(seen[0], h.expand(3, 12, HIDDEN))


def test_batched_and_one_at_a_time_evaluation_agree():
    model = small_model("xi")
    arenas = arenas_for(model.cfg, 3)
    a1, a2 = adapter_for(model, arenas), adapter_for(model, arenas)
    for ad in (a1, a2):
        ad.begin_block(0, arenas[0])
        P._play(ad, [_store_row(arenas[0], 1)], 200, P.STORE, batch=False)
        ad.begin_block(1, arenas[1])
        ad.begin_block(2, arenas[2])
    rows = [P.Keys(42, 0).row(arenas[j], P.PHASE_BLOCKEND, 1, e)
            for j in range(3) for e in range(5)]
    logs = [P.ActionLog(), P.ActionLog()]
    r1 = P.evaluate(a1, rows, 100, batched=True, action_log=logs[0])
    r2 = P.evaluate(a2, rows, 100, batched=False, action_log=logs[1])
    assert [r.reached for r in r1] == [r.reached for r in r2]
    assert [r.steps for r in r1] == [r.steps for r in r2]
    b1, b2 = logs[0].by_key(), logs[1].by_key()
    worst = max(float(np.abs(x[1] - y[1]).max()) for k in b1 for x, y in zip(b1[k], b2[k]))
    assert worst < 1e-4


class _CarriesWhileEvaluated(IC.InContextAdapter):
    """Broken on purpose: an evaluation episode writes its final state back."""

    def end_eval_batch(self, results):
        self.h = self._batch["h"][:, :1].clone()
        super().end_eval_batch(results)


class _NudgesWeightsWhileEvaluated(IC.InContextAdapter):
    def end_eval_batch(self, results):
        with torch.no_grad():
            next(self.policy.parameters()).add_(1e-6)
        super().end_eval_batch(results)


class _ChangesTheSpreadClampWhileEvaluated(IC.InContextAdapter):
    def end_eval_batch(self, results):
        self.policy.polar_head.log_kappa_max = 1.0
        super().end_eval_batch(results)


@pytest.mark.parametrize("cls", [_CarriesWhileEvaluated, _NudgesWeightsWhileEvaluated,
                                 _ChangesTheSpreadClampWhileEvaluated])
def test_carrying_or_learning_during_evaluation_fails_the_run(cls):
    model = small_model("xi")
    arenas = arenas_for(model.cfg, 2)
    ad = cls(model, xi=stub_xi([a.spec for a in arenas]))
    with pytest.raises(P.FingerprintChanged):
        P.run_protocol(ad, arenas, schedule=2, keys=P.Keys(42, 0))


def test_one_model_serves_runs_that_do_not_share_state():
    model = small_model("noxi")
    arenas = arenas_for(model.cfg, 2)
    w = {k: v.clone() for k, v in model.agent.state_dict().items()}
    r1 = P.run_protocol(IC.InContextAdapter(model), arenas, schedule=2, keys=P.Keys(42, 0))
    r2 = P.run_protocol(IC.InContextAdapter(model), arenas, schedule=2, keys=P.Keys(42, 0))
    for name in ("per_update", "blockend"):
        for k, v in r1[name].items():
            assert np.array_equal(v, r2[name][k], equal_nan=v.dtype.kind == "f"), k
    assert all(torch.equal(w[k], v) for k, v in model.agent.state_dict().items())
    assert not any(p.requires_grad for p in model.agent.parameters())


def test_a_store_episode_in_an_arena_not_yet_arrived_is_refused():
    model = small_model("noxi")
    arenas = arenas_for(model.cfg, 2)
    ad = IC.InContextAdapter(model)
    ad.begin_block(0, arenas[0])
    with pytest.raises(P.ProtocolError, match="store-allowed episode in arena 1"):
        P._play(ad, [_store_row(arenas[1], 1)], 200, P.STORE, batch=False)


def test_the_xi_arm_refuses_a_table_of_other_arenas():
    model = small_model("xi")
    arenas = arenas_for(model.cfg, 2)
    ad = IC.InContextAdapter(model, xi=stub_xi(fake_specs(2, seed=5)))
    with pytest.raises(P.ProtocolError, match="xi table holds another arena"):
        ad.begin_block(0, arenas[0])
    with pytest.raises(P.ProtocolError, match="needs its xi tables"):
        IC.InContextAdapter(model)


# ---------------------------------------------------------------------------
# What the adapter accepts
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("arm,kind", FAMILIES)
def test_every_family_is_supported_and_describes_its_inputs(arm, kind):
    cfg = small_cfg(arm, kind)
    IC.check_supported(cfg)
    IC.check_arm(cfg, arm)
    d = IC.describe_model(dataclasses.asdict(cfg), "x.pt")
    assert ("encoded_state" in d["inputs"]) == IC.ARM_READS_XI[arm]
    assert d["config_keys"] == {"carry_state": True, "blockend_from_state_copies": True}
    assert_config_keys_listed(d["config_keys"])
    assert d["network"] == {"cell": "gru", "layers": 3, "hidden": HIDDEN}


def test_the_aided_arm_has_its_decode_head_and_the_fingerprint_covers_it():
    model = small_model("xi-aided", "ictx-aided-train")
    assert model.agent.goal_disp_head is not None
    ad = adapter_for(model, arenas_for(model.cfg, 1))
    fp = ad.fingerprint()
    with torch.no_grad():
        model.agent.goal_disp_head.bias.add_(1.0)
    assert ad.fingerprint() != fp


@pytest.mark.parametrize("change,match", [
    (lambda c: setattr(c.agent, "memory_backend", "hopfield"), "memory backend"),
    (lambda c: setattr(c.agent, "input_grid_code", True), "input_grid_code"),
    (lambda c: setattr(c.agent, "rnn_cell", "lstm"), "rnn_cell"),
    (lambda c: setattr(c.agent, "log_kappa_max_end", 4.0), "annealed spread clamp"),
    (lambda c: setattr(c, "obs_dropout", 0.1), "obs_dropout"),
    (lambda c: setattr(c.hopfield, "place_dropout", 0.1), "place_dropout"),
    (lambda c: setattr(c.agent, "movement_mode", "discrete"), "movement_mode"),
    (lambda c: setattr(c.agent, "input_goal_in_memory", True), "input channels"),
])
def test_unsupported_configurations_are_refused(change, match):
    cfg = small_cfg("xi")
    change(cfg)
    with pytest.raises(ValueError, match=match):
        IC.check_supported(cfg)


@pytest.mark.parametrize("arm,cfg_arm,match", [
    ("noxi", "xi", "reads xi"), ("xi", "noxi", "does not read xi"),
    ("xi", "xi-aided", "aux_disp_weight"), ("xi-aided", "xi", "aux_disp_weight"),
    ("grid-aided", "xi", "this adapter runs")])
def test_the_run_ids_arm_must_be_the_checkpoints(arm, cfg_arm, match):
    kind = "ictx-aided-train" if cfg_arm == "xi-aided" else "ictx-train"
    with pytest.raises(P.ProtocolError, match=match):
        IC.check_arm(small_cfg(cfg_arm, kind), arm)


def test_the_model_loads_a_checkpoint_file_once_and_freezes_it(tmp_path):
    from hopfield_nav.evaluation.checkpoint_io import load_agent

    cfg = small_cfg("xi-aided", "ictx-aided-train")
    torch.manual_seed(3)
    agent = load_agent(cfg, None, EMBED, torch.device("cpu"))
    f = tmp_path / "navigate_s1M.pt"
    torch.save({"agent_state_dict": agent.state_dict(), "config": dataclasses.asdict(cfg),
                "step_target": 1_000_000, "cum_env_steps": 1_000_123}, f)
    m = IC.InContextModel.load(f, device="cpu")
    assert m.checkpoint_sha256 == store.file_sha256(f)
    assert m.meta == {"step_target": 1_000_000, "cum_env_steps": 1_000_123}
    assert all(torch.equal(v, agent.state_dict()[k]) for k, v in m.agent.state_dict().items())
    assert not m.agent.training and not any(p.requires_grad for p in m.agent.parameters())


# ---------------------------------------------------------------------------
# The k10pass schedule
# ---------------------------------------------------------------------------

def test_k10pass_trials_are_the_training_block_order():
    from hopfield_nav.rollout.lifetime import block_order
    for n in (1, 3, 10, 30):
        tr = P.k10pass_trials(n)
        assert [j for _, j in tr] == block_order(n, 10)
        assert len(tr) == 10 * n + n * (n - 1) // 2
    assert len(P.k10pass_trials(30)) == 735


def test_k10pass_runs_the_trials_with_carried_state_and_block_end_copies():
    model = small_model("xi")
    arenas = arenas_for(model.cfg, 3)
    ad = adapter_for(model, arenas)
    log = P.ActionLog()
    states = []
    real = ad.end_episode

    def end(mode, result):
        out = real(mode, result)
        if mode == P.STORE:
            states.append(ad.state())
        return out
    ad.end_episode = end
    rec = P.run_k10pass(ad, arenas, keys=P.Keys(42, 0), action_log=log)
    assert rec["n_updates"] == 33 and ad.n_store == 33
    assert rec["trial_arena"].tolist() == [j for _, j in P.k10pass_trials(3)]
    pu, be = rec["per_update"], rec["blockend"]
    assert pu["block"].tolist() == [0] * 10 + [1] * 11 + [2] * 12
    assert (pu["eval_steps"] == -1).all() and np.isnan(pu["eval_path_len"]).all()
    assert (pu["store_steps"] >= 0).all() and not pu["store_stored"].any()
    # every trial has its own key, so its own start cell and action stream
    keys = [k for k in log.by_key() if k[2] == P.PHASE_STORE]
    assert [k[3] for k in keys] == list(range(1, 34))
    assert [k[4] for k in keys] == rec["trial_arena"].tolist()
    # block-end episodes take the index of the block's last trial
    ends = sorted({k[3] for k in log.by_key() if k[2] == P.PHASE_BLOCKEND})
    assert ends == [10, 21, 33]
    assert (be["steps"][2] >= 0).all() and (be["steps"][0, 1:] == -1).all()
    # the state carried through every trial
    assert all(not torch.equal(a, b) for a, b in zip(states, states[1:]))


def test_k10pass_is_refused_for_an_adapter_without_carried_state():
    arenas = arenas_for(small_model("noxi").cfg, 2)
    with pytest.raises(P.ProtocolError, match="does not run the k10pass schedule"):
        P.run_k10pass(RandomWalkAdapter(), arenas, keys=P.Keys(42, 0))


def test_the_main_schedule_still_runs_as_before():
    """protocol.py's k10pass additions leave run_protocol's records alone:
    the in-context adapter on the 10 x 2 schedule gives the driver's shapes,
    and a schedule name is refused where a number is meant."""
    model = small_model("noxi")
    arenas = arenas_for(model.cfg, 2)
    rec = P.run_protocol(IC.InContextAdapter(model), arenas, schedule=3, keys=P.Keys(42, 0))
    assert rec["per_update"]["block"].tolist() == [0, 0, 0, 1, 1, 1]
    assert "n_updates" not in rec
    with pytest.raises(ValueError, match="schedule 'k5pass'"):
        P.protocol_config(stream=42, protocol_seed=0, n_arenas=2, schedule="k5pass",
                          train_config={}, checkpoint="x", adapter={},
                          checkpoint_sha256="0" * 64)


# ---------------------------------------------------------------------------
# Round 2: actions, the fingerprint's counters, the weights digest, xi checks
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("arm", ["noxi", "xi"])
def test_the_adapters_actions_are_sample_actions_draws_from_the_episodes_stream(arm):
    """S2 (mutant F1): every action of a store-allowed episode is
    ``sample_actions`` of that step's movement distribution with the stream
    ``episode_rng`` gives the episode's key, drawn in step order."""
    from analysis.paper_memory.agenthash_adapter import sample_actions

    model = small_model(arm)
    arenas = arenas_for(model.cfg, 2)
    ad = adapter_for(model, arenas)
    ad.begin_block(0, arenas[0])
    ad.begin_block(1, arenas[1])
    moves = []
    real = ad._forward

    def fwd(x, h):
        out = real(x, h)
        moves.append(out[0])
        return out
    ad._forward = fwd
    log = P.ActionLog()
    row = P.Keys(42, 3).row(arenas[1], P.PHASE_STORE, 7, 0)
    P._play(ad, [row], 30, P.STORE, batch=False, action_log=log)
    got = log.by_key()[row.key]
    assert len(got) == len(moves) > 1
    rng = P.episode_rng(*row.key)
    want = [sample_actions(m, [rng])[0] for m in moves]
    assert all(np.array_equal(a, w) for (_, a, _), w in zip(got, want))
    other = P.episode_rng(42, 3, P.PHASE_STORE, 8, arenas[1].index, 0)
    assert not np.array_equal(got[0][1], sample_actions(moves[0], [other])[0])


def test_the_fingerprint_covers_the_adapters_counters():
    """C5: the block, the store-allowed episode count and the count of
    forward passes taken into the state are each in the fingerprint."""
    model = small_model("noxi")
    ad = IC.InContextAdapter(model)
    fp = ad.fingerprint()
    for name, value in (("block", 0), ("n_store", 1), ("n_state_steps", 1)):
        old = getattr(ad, name)
        setattr(ad, name, value)
        assert ad.fingerprint() != fp, name
        setattr(ad, name, old)
        assert ad.fingerprint() == fp


def test_the_weights_digest_is_taken_at_the_load_and_sees_any_change(tmp_path):
    """S7: InContextModel keeps the sha256 of its weights from construction;
    a one-ulp change to any one weight changes the digest."""
    model = small_model("xi")
    d0 = model.weights_sha256
    assert d0 == IC.weights_digest(model.agent)
    model.check_weights("here")
    for name, p in model.agent.named_parameters():
        with torch.no_grad():
            old = p.view(-1)[0].clone()
            p.view(-1)[0] = torch.nextafter(old, old + 1)
        with pytest.raises(P.FingerprintChanged, match="weights changed since the load"):
            model.check_weights("here")
        with torch.no_grad():
            p.view(-1)[0] = old
        model.check_weights("here")
    buf = model.agent.encoded_state_scale
    with torch.no_grad():
        buf[0] += 1
    assert IC.weights_digest(model.agent) != d0


@pytest.mark.parametrize("where,caught", [("begin_block", "block 1's start"),
                                          ("block_boundary", "block 1's boundary"),
                                          ("finish", "the run's end")])
def test_a_weight_change_outside_evaluation_ends_the_run(where, caught):
    """S7: a weight changed between evaluations (where the fingerprint's
    before/after check cannot see it) is caught by the hook it happens in:
    block 1's start, block 1's boundary or the run's end. Without that hook's
    check a later one would catch it, under another name."""
    model = small_model("noxi")
    arenas = arenas_for(model.cfg, 2)
    ad = IC.InContextAdapter(model)
    calls = {"n": 0}
    real = getattr(ad, where)

    def nudge(*a):
        calls["n"] += 1
        if calls["n"] == 2 or where == "finish":
            with torch.no_grad():
                next(model.agent.parameters()).view(-1)[0] += 1e-3
        return real(*a)
    setattr(ad, where, nudge)
    with pytest.raises(P.FingerprintChanged, match="weights changed since the load") as e:
        P.run_protocol(ad, arenas, schedule=1, keys=P.Keys(42, 0))
    assert str(e.value).startswith(caught + ":"), str(e.value)
    model2 = small_model("noxi")
    ad2 = IC.InContextAdapter(model2)
    with pytest.raises(P.FingerprintChanged, match="the run's end"):
        orig = ad2.finish

        def end():
            with torch.no_grad():
                next(model2.agent.parameters()).view(-1)[0] += 1e-3
            orig()
        ad2.finish = end
        P.run_k10pass(ad2, arenas, keys=P.Keys(42, 0), trials_per_new_arena=1)


def test_the_run_ends_check_the_weights_once_more():
    """S7: run_protocol and run_k10pass call the adapter's finish hook after
    the last block-end evaluation."""
    model = small_model("noxi")
    arenas = arenas_for(model.cfg, 2)
    for run in (lambda ad: P.run_protocol(ad, arenas, schedule=1, keys=P.Keys(42, 0)),
                lambda ad: P.run_k10pass(ad, arenas, keys=P.Keys(42, 0),
                                         trials_per_new_arena=1)):
        ad = IC.InContextAdapter(model)
        seen = []
        ad.finish = lambda: seen.append(ad.n_store)
        run(ad)
        assert seen == [ad.n_store] and ad.n_store > 0


def test_the_xi_scaffold_check_compares_every_scaffold_key():
    """S1: the tables' recorded scaffold must be the checkpoint config's, on
    every key and as JSON (True is not 1). The check lives in xi_tables
    (round 3), so that neither adapter imports the other for it."""
    from analysis.paper_memory import xi_tables

    cfg = small_cfg("xi")
    specs = fake_specs(2)
    xi_tables.check_xi_scaffold(cfg, stub_xi(specs))
    for k in xi_tables.SCAFFOLD_KEYS:
        t = stub_xi(specs)
        sc = dict(t.meta["scaffold"])
        sc[k] = [1, 2] if k == "lambdas" else (not sc[k] if isinstance(sc[k], bool)
                                               else str(sc[k]) + "x"
                                               if isinstance(sc[k], str) else sc[k] + 1)
        t.meta["scaffold"] = sc
        with pytest.raises(P.ProtocolError, match=k):
            xi_tables.check_xi_scaffold(cfg, t)
    t = stub_xi(specs)
    sc = t.meta["scaffold"]
    assert isinstance(sc["static_vectorhash"], bool)
    sc["static_vectorhash"] = int(sc["static_vectorhash"])
    with pytest.raises(P.ProtocolError, match="static_vectorhash"):
        xi_tables.check_xi_scaffold(cfg, t)
    t = stub_xi(specs)
    del t.meta["scaffold"]
    with pytest.raises(P.ProtocolError, match="record no scaffold"):
        xi_tables.check_xi_scaffold(cfg, t)
    assert not hasattr(IC, "check_xi_scaffold")


def _fake_checkpoint_run(monkeypatch, model, specs):
    """run_checkpoint's loaders replaced: the model, the set's specs and the
    stub's xi tables; the protocol's cap set to the small model's trials."""
    from analysis.paper_memory import testsets, xi_tables

    model.cfg.schedule = "lifetime:100,envs=3,k=2"
    monkeypatch.setattr(IC.InContextModel, "load",
                        classmethod(lambda cls, *a, **k: model))
    monkeypatch.setattr(testsets, "load", lambda *a, **k: specs)
    monkeypatch.setattr(xi_tables, "load", lambda *a, **k: stub_xi(specs))
    monkeypatch.setattr(P, "STORE_CAP", T_TRIAL)


@pytest.mark.parametrize("perturb", [False, True])
def test_the_bitwise_verdict_does_not_depend_on_the_fields_last_ulp(monkeypatch, perturb):
    """S10: a field one float32 ulp off the xi tables (another GPU's field)
    leaves the adapter's verdict bitwise, since the collector then reads the
    tables, and the field's difference is reported on its own."""
    model = small_model("xi")
    specs = fake_specs(3)
    _fake_checkpoint_run(monkeypatch, model, specs)
    field = stub_vh()
    if perturb:
        field.encoded_Phi = np.nextafter(field.encoded_Phi, np.float32(np.inf))
    out = EQ.run_checkpoint("ck.pt", stream=42, protocol_seed=0, n_arenas=3, k=2, rows=1,
                            field=field, device="cpu", batches=(1,), tf32_training=False)
    assert out["runs"] and all(r["bitwise"] for r in out["runs"]), out["runs"]
    assert all(e["steps_differing_in_any_bit"] == 0 for e in out["eval_copies"])
    diff = out["xi_field_vs_tables"]
    assert out["xi_tables_equal_field"] is (not perturb) is diff["equal"]
    assert out["collector_xi"] == ("xi_tables" if perturb else "field")
    assert diff["n_entries"] == sum(s.size ** 2 for s in specs) * EMBED
    assert diff["gpu"] is None
    if perturb:
        assert diff["n_differing"] == diff["n_entries"]
        assert 0 < diff["max_abs_diff"] < 1e-6
    else:
        assert diff["n_differing"] == 0 and diff["max_abs_diff"] == 0.0


def test_a_table_fed_collector_is_what_makes_the_verdict_hardware_free(monkeypatch):
    """S10's control: the collector on the one-ulp field itself is not bitwise."""
    model = small_model("xi")
    specs = fake_specs(3)
    _fake_checkpoint_run(monkeypatch, model, specs)
    monkeypatch.setattr(EQ, "TableField", lambda field, xi, specs: field)
    field = stub_vh()
    field.encoded_Phi = np.nextafter(field.encoded_Phi, np.float32(np.inf))
    out = EQ.run_checkpoint("ck.pt", stream=42, protocol_seed=0, n_arenas=3, k=2, rows=1,
                            field=field, device="cpu", batches=(1,), tf32_training=False)
    assert not any(r["bitwise"] for r in out["runs"])


@pytest.mark.parametrize("change, match", [
    (lambda c: setattr(c, "env", dataclasses.replace(c.env, goal_radius=1.5)), "goal radius"),
    (lambda c: setattr(c, "steps_per_rollout", T_TRIAL + 1), "store cap"),
])
def test_the_equivalence_check_needs_the_protocols_goal_radius_and_cap(monkeypatch, change,
                                                                       match):
    """S1: the replay plays training trials as protocol episodes, so the
    checkpoint's goal radius and trial length must be the protocol's."""
    model = small_model("xi")
    specs = fake_specs(3)
    _fake_checkpoint_run(monkeypatch, model, specs)
    change(model.cfg)
    with pytest.raises(ValueError, match=match):
        EQ.run_checkpoint("ck.pt", stream=42, protocol_seed=0, n_arenas=3, k=2, rows=1,
                          field=stub_vh(), device="cpu", batches=(1,), tf32_training=False)


def test_b14_modules_reach_no_private_name_of_another_module():
    """Round 4, N2: B14's modules use other modules' public names only
    (``protocol.git_code``, ``store.flatten`` and so on), not attribute
    access to a private one, which test_layering's import check cannot see."""
    import ast
    from pathlib import Path

    root = Path(IC.__file__).parent
    bad = []
    for name in ("incontext_adapter", "ictx_probe", "ictx_equivalence", "ictx_jobs"):
        tree = ast.parse((root / f"{name}.py").read_text())
        mods = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level >= 1 and not node.module:
                mods |= {a.asname or a.name for a in node.names}
            elif isinstance(node, ast.Import):
                mods |= {a.asname or a.name.split(".")[0] for a in node.names}
        for node in ast.walk(tree):
            if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
                    and node.value.id in mods and node.attr.startswith("_")
                    and not node.attr.startswith("__")):
                bad.append(f"{name}.py:{node.lineno} {node.value.id}.{node.attr}")
    assert bad == []


def test_the_public_names_call_the_private_ones(monkeypatch):
    """Round 4, N2: protocol's and store's public names call the private
    ones when called, so a test that patches the private name patches the
    public one too, and the private names keep working for other callers."""
    from analysis.paper_memory import store

    monkeypatch.setattr(P, "_git_code", lambda: {"sha": "patched"})
    assert P.git_code() == {"sha": "patched"}
    assert P.Killed is P._Killed
    seen = []
    monkeypatch.setattr(P, "_stop", lambda *a: seen.append(a))
    P.stop("d", "failed", "why", 3, "refused")
    monkeypatch.setattr(P, "_sigterm_handler", lambda s: seen.append(("sig", s)) or "h")
    assert P.sigterm_handler({"x": 1}) == "h"
    monkeypatch.setattr(P, "_play", lambda *a, **k: seen.append(("play", a, k)) or [])
    assert P.play("ad", ["row"], 5, P.STORE, batch=False) == []
    assert seen == [("d", "failed", "why", 3, "refused", None), ("sig", {"x": 1}),
                    ("play", ("ad", ["row"], 5, P.STORE),
                     {"batch": False, "action_log": None})]
    assert store.flatten({"a": {"b": 1}, "c": 2}) == store._flatten({"a": {"b": 1}, "c": 2}) \
        == {"a.b": 1, "c": 2}
