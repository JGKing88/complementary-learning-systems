"""B6: the protocol driver and the Agent-HaSH adapter, on CPU with a tiny
stand-in model (``fake_agenthash``). The real checkpoint's runs (the Fig 3
regression, the scratch contract run) are GPU jobs; see the B6 report."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import stat
from pathlib import Path

import numpy as np
import pytest
import torch

from analysis.paper_memory import contract, paths, protocol as P, results, score, store
from analysis.paper_memory.agenthash_adapter import AgentHashAdapter, sample_actions
from analysis.paper_memory.tests.fake_agenthash import (RandomWalkAdapter, fake_cfg,
                                                        fake_model, fake_specs,
                                                        finished_agenthash_run)
from analysis.paper_memory.tests.fixtures_b4b5 import (  # noqa: F401 (fixture)
    agenthash_config, assert_config_keys_listed, make_parent, registered_testset,
    repo_contract)

KEYS = P.Keys(stream=42, protocol_seed=0)


@pytest.fixture(autouse=True)
def _writable_store(pm_root):
    yield
    for dirpath, _dirs, _files in os.walk(pm_root):
        os.chmod(dirpath, os.stat(dirpath).st_mode | stat.S_IWUSR)


@pytest.fixture(scope="module")
def model():
    return fake_model()


def arenas_for(model, n=3, goal_radius=1.0):
    return P.build_arenas(fake_specs(n), model.cfg.env, "continuous", goal_radius)


def records_equal(a, b, float_tol=None):
    for name in ("per_update", "blockend"):
        for k, x in a[name].items():
            y = b[name][k]
            if x.dtype.kind == "f" and float_tol is not None:
                np.testing.assert_allclose(x, y, rtol=0, atol=float_tol, err_msg=f"{name}.{k}")
            else:
                assert np.array_equal(x, y, equal_nan=x.dtype.kind == "f"), f"{name}.{k}"


# ---------------------------------------------------------------------------
# Keys, lengths, arenas
# ---------------------------------------------------------------------------

def test_episode_rng_is_keyed_on_the_whole_key():
    draw = lambda *k: P.episode_rng(*k).random(4)
    base = (42, 0, "update_eval", 7, 3, 0)
    assert np.array_equal(draw(*base), draw(*base))
    for i, v in enumerate((43, 1, "blockend", 8, 4, 1)):
        other = list(base)
        other[i] = v
        assert not np.array_equal(draw(*base), draw(*other)), i
    with pytest.raises(ValueError):
        P.episode_rng(42, 0, "train", 1, 0, 0)


def test_optimal_len_is_the_straight_line_to_the_goal_disc():
    assert P.optimal_len((0, 0), (3, 4), 1.0, "continuous") == pytest.approx(4.0)
    assert P.optimal_len((0, 0), (3, 4), 0.5, "continuous") == pytest.approx(4.5)
    assert P.optimal_len((3, 5), (3, 4), 1.0, "continuous") == 0.0


def test_built_arenas_carry_their_specs_walls_and_goal(model):
    from hopfield_nav.world.arena_stream import spec_content_digest

    specs = fake_specs(3)
    arenas = P.build_arenas(specs, model.cfg.env, "continuous", 1.0)
    for a, s in zip(arenas, specs):
        assert a.goal == s.goal and a.offset == s.offset and a.goal_radius == 1.0
        assert a.record()["content_digest"] == spec_content_digest([s])
    env = arenas[0].new_env()
    env.set_position((1, 1))
    env.step(np.array([0.7, 0.0]))
    assert tuple(arenas[0].env._continuous_pos) != tuple(env._continuous_pos)


def test_fig3_arenas_are_the_jobs_arenas():
    """Goals and offsets printed in logs/cosyne_hash_31281724.out."""
    cfg = fake_cfg()
    real = __import__("hopfield_nav.evaluation.checkpoint_io",
                      fromlist=["cfg_from_checkpoint"]).cfg_from_checkpoint(agenthash_config())
    real.env.goal_radius = 0.5
    log = {1: ([(8, 2), (11, 3), (5, 9), (8, 6), (5, 19)],
               [(280, 239), (0, 783), (98, 1395), (1150, 114), (1292, 861)]),
           8: ([(19, 0), (9, 15), (8, 19), (9, 9), (11, 18)],
               [(586, 321), (583, 858), (156, 1369), (1314, 133), (1376, 841)])}
    for seed, (goals, offsets) in log.items():
        specs = P.fig3_arena_specs(real, seed)
        assert [s.goal for s in specs] == goals
        assert [s.offset for s in specs] == offsets
        arenas = P.build_arenas(specs, real.env, "continuous", 0.5)
        assert all(a.goal_radius == 0.5 for a in arenas)
    del cfg


# ---------------------------------------------------------------------------
# The adapter's step against agent_step
# ---------------------------------------------------------------------------

def _random_obs(arenas, rng):
    """Mid-episode observations: three random moves, a random previous action
    and the time penalty as the previous reward."""
    from hopfield_nav.world.env import at_goal

    obs = []
    for a in arenas:
        env = a.new_env()
        env.set_position((int(rng.randint(8)), int(rng.randint(8))))
        for _ in range(3):
            env.step(rng.uniform(-1, 1, 2))
        obs.append(P.Obs(env=env, arena=a, t=3, at_goal=bool(at_goal(env)),
                         reward=float(env.reward()), view=env.obs(), heading=env.heading,
                         prev_action=rng.uniform(-1, 1, 2).astype(np.float32),
                         prev_reward=-0.05,
                         prev_displacement=np.array(env._last_displacement),
                         rng=None, mode=P.EVAL, key=()))
    return obs


def test_policy_input_is_agent_steps_input(model):
    """One row: bit for bit what evaluation.metrics.agent_step feeds the policy.
    Rows of a batch in different arenas: the same to float32 rounding."""
    from hopfield_nav.evaluation.metrics import agent_step

    arenas = arenas_for(model, 4)
    ad = AgentHashAdapter(model)
    rng = np.random.RandomState(0)
    for n_mem in (0, 1, 3):
        while ad.memory.num_memories < n_mem:
            a = arenas[ad.memory.num_memories]
            ad.memory.input_memory(ad.store_pattern(a.goal, a))
        obs = _random_obs(arenas, rng)
        xb = ad.policy_input(obs)
        for i, a in enumerate(arenas):
            x1 = ad.policy_input([obs[i]])
            o = obs[i]
            ref = agent_step(model.agent, copy.copy(o.env), a.offset, model.vh,
                             ad.memory, None, model.cfg, torch.device("cpu"),
                             deterministic=True, goal_local=a.goal, goal_in_memory=False,
                             prev_reward=torch.tensor([[o.prev_reward]], dtype=torch.float32),
                             prev_action=torch.from_numpy(o.prev_action[None]))["policy_input"]
            assert torch.equal(x1, ref), (n_mem, i)
            torch.testing.assert_close(xb[i:i + 1], ref, rtol=0, atol=1e-5)


def test_per_row_offsets_equal_one_lookup_per_row(model):
    vh = model.vh
    pos = np.array([[0, 0], [3, 5], [7, 7]], dtype=np.int32)
    offs = [(2, 2), (14, 2), (26, 14)]
    off = (np.array([o[0] for o in offs]), np.array([o[1] for o in offs]))
    emb = vh.get_encoded_state(pos, off)
    W = vh.gram_schmidt_projection(pos, off)
    for i, o in enumerate(offs):
        assert np.array_equal(emb[i], vh.get_encoded_state(pos[i:i + 1], o)[0])
        np.testing.assert_allclose(W[i], vh.gram_schmidt_projection(pos[i:i + 1], o)[0],
                                   rtol=0, atol=1e-6)


def test_actions_come_only_from_the_episode_stream(model):
    from hopfield_nav.policy.polar_head import PolarMove

    ad = AgentHashAdapter(model)
    obs = _random_obs(arenas_for(model, 3), np.random.RandomState(1))
    dist = model.agent.forward(ad.policy_input(obs), None)[0]
    assert isinstance(dist, PolarMove)
    a = sample_actions(dist, [P.episode_rng(42, 0, "store", 1, j, 0) for j in range(3)])
    torch.manual_seed(123)
    b = sample_actions(dist, [P.episode_rng(42, 0, "store", 1, j, 0) for j in range(3)])
    assert np.array_equal(a, b) and a.dtype == np.float32
    lo, hi = model.cfg.env.min_action_norm, model.cfg.env.max_action_norm
    assert np.all((np.linalg.norm(a, axis=1) >= lo - 1e-5) & (np.linalg.norm(a, axis=1) <= hi + 1e-5))


@pytest.mark.parametrize("kappa,mu,nu", [(0.3, 0.5, 2.0), (2.0, 0.2, 10.0),
                                         (10.0, 0.8, 5.0), (60.0, 0.5, 50.0)])
def test_the_numpy_sampler_draws_what_polar_move_sample_draws(kappa, mu, nu):
    """Mean cos(heading - theta), mean speed and the 10% and 90% speed
    quantiles of sample_actions against PolarMove.sample, N = 20000 each.
    Means within 4 standard errors of their difference; for each quantile of
    PolarMove's speeds, the fraction of sample_actions' speeds below it within
    4 binomial standard errors."""
    from hopfield_nav.policy.polar_head import PolarMove

    N, theta, lo, hi = 20000, 0.7, 0.1, 1.0
    full = lambda v: torch.full((N,), float(v), dtype=torch.float32)
    dist = PolarMove(full(theta), full(kappa), full(mu), full(nu), lo=lo, hi=hi)
    a = sample_actions(dist, [np.random.default_rng(i) for i in range(N)]).astype(np.float64)
    torch.manual_seed(0)
    b = dist.sample().double().numpy()

    def stats(x):
        speed = np.linalg.norm(x, axis=1)
        return np.cos(np.arctan2(x[:, 1], x[:, 0]) - theta), speed

    (ca, sa), (cb, sb) = stats(a), stats(b)
    for xa, xb in ((ca, cb), (sa, sb)):
        se = np.sqrt(xa.var() / N + xb.var() / N)
        assert abs(xa.mean() - xb.mean()) < 4 * se + 1e-12, (xa.mean(), xb.mean(), se)
    assert sa.min() >= lo - 1e-5 and sa.max() <= hi + 1e-5
    for p in (0.1, 0.9):
        frac = float(np.mean(sa <= np.quantile(sb, p)))
        assert abs(frac - p) < 4 * np.sqrt(2 * p * (1 - p) / N), (p, frac)


# ---------------------------------------------------------------------------
# The protocol
# ---------------------------------------------------------------------------

def _run(adapter, arenas, batched=True, schedule=3, E=3, log=None):
    return P.run_protocol(adapter, arenas, schedule=schedule, keys=KEYS,
                          blockend_episodes=E, batched=batched, action_log=log)


def test_batched_and_unbatched_evaluation_agree(model):
    """Same reached, steps, start cells and actions per episode; floats to rounding.
    A goal radius of 2.5 lets the random controller arrive, so stores happen."""
    arenas = arenas_for(model, 3, goal_radius=2.5)
    logs = [P.ActionLog(), P.ActionLog()]
    a = _run(AgentHashAdapter(model), arenas, True, schedule=4, E=4, log=logs[0])
    b = _run(AgentHashAdapter(model), arenas, False, schedule=4, E=4, log=logs[1])
    assert a["n_stored"] > 0 and a["per_update"]["eval_reached"].any()
    records_equal(a, b, float_tol=1e-4)
    for name in ("per_update", "blockend"):
        for k in ("eval_reached", "eval_steps", "reached", "steps", "store_steps"):
            if k in a[name]:
                assert np.array_equal(a[name][k], b[name][k])
    la, lb = logs[0].by_key(), logs[1].by_key()
    assert set(la) == set(lb)
    for key in la:
        assert [(t, taken) for t, _, taken in la[key]] == [(t, taken) for t, _, taken in lb[key]]
        diff = max(float(np.abs(x[1] - y[1]).max()) for x, y in zip(la[key], lb[key]))
        assert diff < 1e-4, key


def _tf32_on():
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True


def test_the_driver_turns_tf32_off_for_every_adapter(model):
    """With TF32 a row's actions depend on its batch by 1e-3 (job 31391811)."""
    _tf32_on()
    _run(RandomWalkAdapter(), arenas_for(model, 1), schedule=1, E=1)
    assert torch.backends.cudnn.allow_tf32 is False
    assert torch.backends.cuda.matmul.allow_tf32 is False
    assert torch.backends.cudnn.benchmark is False
    _tf32_on()
    AgentHashAdapter(fake_model())                   # loading a model sets nothing
    assert torch.backends.cudnn.allow_tf32 is True
    assert "cudnn_allow_tf32" not in AgentHashAdapter(model).describe()
    P.set_numerics()


@pytest.mark.usefixtures("repo_contract")
def test_the_config_records_numerics_whatever_ran_before(tmp_path):
    from analysis.paper_memory import testsets

    sha = registered_testset(stream=42, kind="test", seed=0, n=30)
    (paths.testsets_dir(42) / testsets.SHA_FILE).write_text(
        json.dumps({"test_p0_n30.json": sha}))
    ck = tmp_path / "ck.pt"
    ck.write_bytes(b"x")
    build = lambda: P.protocol_config(
        stream=42, protocol_seed=0, n_arenas=10, schedule=10,
        train_config=agenthash_config(), checkpoint=str(ck),
        adapter=AgentHashAdapter(fake_model()).describe())
    _tf32_on()
    a = build()
    b = build()
    assert a == b
    assert {k: a[k] for k in P.NUMERICS_KEYS} == P.set_numerics()
    assert a["cudnn_allow_tf32"] is False and a["cuda_matmul_allow_tf32"] is False
    assert a["cudnn_benchmark"] is False and a["torch_version"] == torch.__version__


def test_execute_refuses_a_config_without_this_processes_numerics(model, tmp_path):
    ck = tmp_path / "ck.pt"
    ck.write_bytes(b"x")
    cfg = {k: v for k, v in _plain_config(ck).items() if k != "cudnn_allow_tf32"}
    with pytest.raises(P.ProtocolError, match="numerics"):
        P.execute("smoke--T1-agenthash-fake-noxi-s42@final--3x3--p0", AgentHashAdapter(model),
                  arenas_for(model, 3, 2.5), cfg, contract_kind=None, model="agenthash")


class RecordsObs(RandomWalkAdapter):
    """Keeps every Obs it is shown, the action it returned, and what the env
    gives at that moment (a fresh ray cast, reward, last move, heading)."""

    def __init__(self):
        super().__init__()
        self.seen = []

    def act(self, obs):
        from hopfield_nav.world.env import at_goal

        a = super().act(obs)
        env = obs.env
        self.seen.append({"obs": obs, "action": np.array(a, dtype=np.float32),
                          "view": env.obs(), "reward": env.reward(),
                          "disp": np.array(getattr(env, "_last_displacement", np.zeros(2))),
                          "heading": env.heading,
                          "at_goal": bool(at_goal(env))})
        return a


def test_the_driver_zeroes_the_carried_inputs_and_passes_the_steps_view(model):
    ad = RecordsObs()
    _run(ad, arenas_for(model, 2), batched=False, schedule=2, E=2)
    assert sum(r["obs"].t == 0 for r in ad.seen) == 2 * 2 + 3 * 2 + 3 * 2
    for i, r in enumerate(ad.seen):
        o = r["obs"]
        assert np.array_equal(o.view, r["view"]) and o.reward == r["reward"]
        assert np.array_equal(o.prev_displacement, r["disp"]) and o.heading == r["heading"]
        assert o.at_goal == r["at_goal"]
        if o.t == 0:
            assert o.heading == 0.0 and o.prev_reward == 0.0
            assert np.array_equal(o.prev_action, np.zeros(2, np.float32))
            assert np.array_equal(o.prev_displacement, np.zeros(2))
        else:
            prev = ad.seen[i - 1]
            assert prev["obs"].key == o.key and prev["obs"].t == o.t - 1
            assert np.array_equal(o.prev_action, prev["action"])
            assert o.prev_reward == prev["obs"].reward


def test_records_fit_the_store_schemas(model):
    arenas = arenas_for(model, 3, goal_radius=2.5)
    rec = _run(AgentHashAdapter(model), arenas, schedule=4, E=3)
    assert store.record_problems(store.PER_UPDATE, rec["per_update"], K=3, T=12,
                                 store_cap=200, eval_cap=100, schedule=4) == []
    assert store.record_problems(store.BLOCKEND, rec["blockend"], K=3, E=3,
                                 eval_cap=100) == []
    pu, be = rec["per_update"], rec["blockend"]
    assert list(pu["block"]) == [0] * 4 + [1] * 4 + [2] * 4
    assert list(be["arena_ids"]) == [0, 1, 2]
    reached = pu["eval_reached"]
    assert np.all(pu["eval_steps"][reached] < 100)
    assert np.all(pu["eval_steps"][~reached & (pu["eval_steps"] >= 0)] == 100)
    assert np.all(pu["eval_optimal_len"][pu["eval_steps"] >= 0] > 0)


class Homing(AgentHashAdapter):
    """Agent-HaSH's store and lock with a controller that heads for the goal
    (with noise from the episode stream), so every arena gets arrivals: the
    fake model's random controller rarely arrives."""

    def _step(self, obs, state, rows):
        out = []
        for o in obs:
            v = o.env.oracle_unit_toward_goal() + 0.5 * o.rng.standard_normal(2)
            out.append(0.75 * v / max(np.linalg.norm(v), 1e-8))
        return np.asarray(out, dtype=np.float32)


def test_the_store_fires_once_per_arena_at_the_first_arrival(model):
    """Not vacuous: every block stores its own arena's goal at its first
    store-allowed arrival, and later store-allowed arrivals in that arena,
    in the same block, meet the lock."""
    arenas = arenas_for(model, 3)
    ad = Homing(model)
    rec = _run(ad, arenas, schedule=4, E=2)
    pu = rec["per_update"]
    assert rec["n_stored"] >= 1
    locked_arrivals = 0
    for k in range(3):
        rows = np.flatnonzero(pu["block"] == k)
        hits = rows[pu["store_reached"][rows]]
        stored = rows[pu["store_stored"][rows]]
        assert len(hits) >= 2, k
        assert list(stored) == list(hits[:1]), k
        locked_arrivals += int((hits > stored[0]).sum())
    assert locked_arrivals >= 3
    assert ad.memory.num_memories == rec["n_stored"] == int(pu["store_stored"].sum()) == 3
    assert sorted(k for k, v in ad.stored.items() if v) == [0, 1, 2]


def test_start_cells_follow_start_cell(model):
    from analysis.paper_memory import testsets

    arenas = arenas_for(model, 2)
    rec = _run(RandomWalkAdapter(), arenas, schedule=2, E=3)
    pu, be = rec["per_update"], rec["blockend"]
    for t in range(1, 5):
        k = (t - 1) // 2
        assert tuple(pu["store_start_cell"][t - 1]) == testsets.start_cell(
            42, 0, "store", t, k, 0, where=arenas[k].env)
        for j in range(k + 1):
            assert tuple(pu["eval_start_cell"][t - 1, j]) == testsets.start_cell(
                42, 0, "update_eval", t, j, 0, where=arenas[j].env)
    for k in range(2):
        for j in range(k + 1):
            for e in range(3):
                assert tuple(be["start_cell"][k, j, e]) == testsets.start_cell(
                    42, 0, "blockend", 2 * (k + 1), j, e, where=arenas[j].env)


def test_two_adapters_get_the_same_arenas_and_start_cells(model):
    arenas = arenas_for(model, 3)
    a = _run(AgentHashAdapter(model), arenas, schedule=3, E=3)
    b = _run(RandomWalkAdapter(), arenas, schedule=3, E=3)
    for name, k in (("per_update", "store_start_cell"), ("per_update", "eval_start_cell"),
                    ("per_update", "eval_optimal_len"), ("blockend", "start_cell"),
                    ("blockend", "optimal_len"), ("blockend", "arena_ids")):
        assert np.array_equal(a[name][k], b[name][k], equal_nan=a[name][k].dtype.kind == "f")


class StoresWhileEvaluated(AgentHashAdapter):
    """Broken on purpose: writes the goal of the arena it was evaluated in, in
    both the batched and the one-at-a-time path, and does not report it."""

    def begin_eval_batch(self, arenas, starts):
        super().begin_eval_batch(arenas, starts)
        self._eval_arena = arenas[0]

    def end_eval_batch(self, results):
        super().end_eval_batch(results)
        a = self._eval_arena
        self.memory.input_memory(self.store_pattern(a.goal, a))

    def end_episode(self, mode, result):
        a = self._episode_arena
        stored = super().end_episode(mode, result)
        if mode == P.EVAL:
            self.memory.input_memory(self.store_pattern(a.goal, a))
        return stored


class LearnsWhileEvaluated(AgentHashAdapter):
    """Broken on purpose: nudges a controller weight during evaluation."""

    def _learn(self):
        with torch.no_grad():
            self.model.agent.value_head.bias.add_(1e-3)

    def end_eval_batch(self, results):
        super().end_eval_batch(results)
        self._learn()

    def end_episode(self, mode, result):
        stored = super().end_episode(mode, result)
        if mode == P.EVAL:
            self._learn()
        return stored


@pytest.mark.parametrize("broken", [StoresWhileEvaluated, LearnsWhileEvaluated])
def test_the_fingerprint_check_fails_an_adapter_that_changes_in_evaluation(broken):
    m = fake_model()
    with pytest.raises(P.FingerprintChanged, match="fingerprint changed"):
        _run(broken(m), arenas_for(m, 2), schedule=2, E=2)
    with pytest.raises(P.FingerprintChanged):
        _run(broken(fake_model()), arenas_for(m, 2), batched=False, schedule=2, E=2)


def test_the_fingerprint_moves_with_a_store_and_only_then(model):
    ad = AgentHashAdapter(model)
    a = arenas_for(model, 1)[0]
    f0 = ad.fingerprint()
    assert ad.fingerprint() == f0
    ad.memory.input_memory(ad.store_pattern(a.goal, a))
    assert ad.fingerprint() != f0


def test_the_cached_fingerprint_is_the_full_hash_and_sees_every_channel():
    """Each change is caught, and the cached digest always equals a digest
    computed from scratch. A .data write leaves _version unchanged, which is
    why the cache compares bytes."""
    from analysis.paper_memory.agenthash_adapter import TensorDigest

    m = fake_model()
    ad = AgentHashAdapter(m)
    agent = m.agent
    p = agent.value_head.bias

    def fresh():
        other = AgentHashAdapter(m)
        other.memory, other.stored = ad.memory, ad.stored
        return other.fingerprint()

    seen = [ad.fingerprint()]
    assert seen[-1] == fresh()
    v = p._version
    p.data.add_(1e-3)
    assert p._version == v
    changes = [lambda: None,                    # the .data write above
               lambda: setattr(p, "grad", torch.zeros_like(p)),
               lambda: setattr(ad.memory, "beta", ad.memory.beta * 2),
               lambda: setattr(ad.memory, "scale", ad.memory.scale * 2),
               lambda: setattr(ad.cfg.env, "time_penalty", ad.cfg.env.time_penalty * 2),
               lambda: agent.train(),
               lambda: ad.stored.__setitem__(0, True)]
    for change in changes:
        change()
        f = ad.fingerprint()
        assert f not in seen and f == fresh()
        seen.append(f)
    d = TensorDigest()
    t = torch.zeros(4)
    a0 = d([("t", t)])
    t[0] = -0.0                                # equal to 0.0 as a number, not as bytes
    assert torch.equal(t, torch.zeros(4))
    assert d([("t", t)]) != a0 == TensorDigest()([("t", torch.zeros(4))])
    agent.eval()
    p.grad = None


# ---------------------------------------------------------------------------
# Runs in the store
# ---------------------------------------------------------------------------

def _plain_config(checkpoint, n=3, schedule=3):
    return {"stream": 42, "protocol_seed": 0, "n_arenas": n, "schedule": schedule,
            "store_cap": 200, "eval_cap": 100, "blockend_episodes": 3,
            "goal_radius": 2.5, "checkpoint": str(checkpoint), "batched_eval": True,
            **P.set_numerics()}


@pytest.mark.usefixtures("repo_contract")
def test_execute_writes_a_run_the_validator_scorer_and_loader_accept(model, tmp_path):
    contract.install()
    ck = tmp_path / "ck.pt"
    ck.write_bytes(b"x")
    rid = "smoke--T1-agenthash-fake-noxi-s42@final--3x3--p0"
    m = P.execute(rid, AgentHashAdapter(model), arenas_for(model, 3, 2.5),
                  _plain_config(ck), contract_kind=None, model="agenthash",
                  note="test, not a contract run")
    assert m["status"] == "complete" and m["env_steps"] > 0
    d = paths.run_dir(rid)
    assert (d / "heartbeat.json").exists()
    arenas = json.loads((d / "arenas.json").read_text())["arenas"]
    assert [a["index"] for a in arenas] == [0, 1, 2]
    v = store.validate(rid)
    assert v.valid, v.problems
    s = score.score(rid)
    assert 0.0 <= s["ACC"] <= 1.0 and {"spl_own", "spl_final"} <= set(s)
    store.write_index()
    assert results.runs(run_id=rid).empty            # a smoke run is not a paper result
    store.write_index(nonpaper=True)
    assert results.runs(nonpaper=True, run_id=rid)["status"].tolist() == ["complete"]
    assert len(results.table(model="agenthash", nonpaper=True)) > 0
    assert results.blockend(rid)["reached"].shape == (3, 3, 3)
    assert results.per_update(rid)["block"].shape == (9,)
    assert results.summary(rid)["run_id"] == rid


@pytest.mark.usefixtures("repo_contract")
def test_a_failing_adapter_leaves_a_failed_run_with_its_reason(tmp_path):
    contract.install()
    m = fake_model()
    ck = tmp_path / "ck.pt"
    ck.write_bytes(b"x")
    rid = "smoke--T1-agenthash-broken-noxi-s42@final--2x2--p0"
    cfg = _plain_config(ck, 2, 2)
    with pytest.raises(P.FingerprintChanged):
        P.execute(rid, StoresWhileEvaluated(m), arenas_for(m, 2, 2.5), cfg,
                  contract_kind=None, model="agenthash")
    man = store.read_manifest(rid)
    assert man["status"] == "failed" and "fingerprint changed" in man["reason"]
    assert not (paths.run_dir(rid) / store.BLOCKEND).exists()
    from analysis.paper_memory import fig3_regression
    with pytest.raises(store.StoreError, match="is failed, not complete"):
        fig3_regression.history_from_run(rid)
    # Round 3: the driver never plans a failed run again itself (runbook §9);
    # the decision to rerun is `pm plan --rerun`, a plan with a reason.
    with pytest.raises(P.ProtocolError, match=r"is failed \(FingerprintChanged.*pm plan "
                       r"--rerun smoke--T1-agenthash-broken-noxi-s42@final--2x2--p0"):
        P.execute(rid, AgentHashAdapter(m), arenas_for(m, 2, 2.5), cfg,
                  contract_kind=None, model="agenthash")
    assert store.read_manifest(rid)["status"] == "failed"
    store.plan_run(rid, "smoke", P.protocol_fields(cfg, contract_kind=None,
                                                   model="agenthash"),
                   reason="test: the adapter is fixed")
    m2 = P.execute(rid, AgentHashAdapter(m), arenas_for(m, 2, 2.5), cfg,
                   contract_kind=None, model="agenthash")
    assert m2["status"] == "complete"
    assert [h["status"] for h in m2["history"]] == ["planned", "running", "failed",
                                                    "planned", "running", "complete"]


@pytest.mark.usefixtures("repo_contract")
def test_the_contract_config_passes_the_contract(tmp_path):
    from analysis.paper_memory import testsets

    sha = registered_testset(stream=42, kind="test", seed=0, n=30)
    shafile = paths.testsets_dir(42) / testsets.SHA_FILE
    shafile.write_text(json.dumps({"test_p0_n30.json": sha}))
    ck = tmp_path / "ck.pt"
    ck.write_bytes(b"x")
    cfg = P.protocol_config(stream=42, protocol_seed=0, n_arenas=10, schedule=10,
                            train_config=agenthash_config(), checkpoint=str(ck),
                            adapter={"name": "agenthash", "config_keys": {
                                "oracle_store_at_goal": True,
                                "lock_store_after_goal": True}})
    assert cfg["testset_hash"] == sha and cfg["final"] is True
    assert cfg["testset_file"] == str(paths.testsets_dir(42) / "test_p0_n30.json")
    assert contract.check("agenthash-protocol", "noxi", cfg,
                          run_model="agenthash") == contract.CONTRACT_V1_SHA256
    with pytest.raises(contract.ContractError, match="names model iw"):
        contract.check("agenthash-protocol", "noxi", cfg, run_model="iw")
    store.canonical_json(cfg)
    reg = P.protocol_config(stream=42, protocol_seed=3, n_arenas=5, schedule=200,
                            train_config=agenthash_config(), checkpoint=str(ck),
                            adapter={"name": "agenthash"}, regression="fig3")
    assert reg["goal_radius"] == 0.5 and reg["testset_hash"] is None
    assert reg["testset_file"] is None
    with pytest.raises(contract.ContractError):
        contract.check("agenthash-protocol", "noxi", reg, run_model="agenthash")


@pytest.mark.usefixtures("repo_contract")
def test_a_run_planned_without_code_records_the_code_that_runs_it(model, tmp_path,
                                                                   monkeypatch):
    """A launcher plans before its snapshot exists; a run it planned, then
    run by hand, records the driver's code, and the plan is not repeated."""
    contract.install()
    ck = tmp_path / "ck.pt"
    ck.write_bytes(b"x")
    rid = "smoke--T1-agenthash-fake-noxi-s42@final--1x1--p0"
    cfg = _plain_config(ck, 1, 1)
    first = store.plan_run(rid, "smoke", P.protocol_fields(cfg, contract_kind=None,
                                                           model="agenthash"))
    assert first["code"]["sha"] is None
    code = {"sha": "0123456789abcdef", "snapshot": "/snapshots/x", "dirty": False}
    monkeypatch.setattr(P, "_git_code", lambda: dict(code))
    m = P.execute(rid, AgentHashAdapter(model), arenas_for(model, 1, 2.5), cfg,
                  contract_kind=None, model="agenthash")
    assert m["status"] == "complete" and m["config_hash"] == first["config_hash"]
    assert m["code"]["sha"] == code["sha"] and m["code"]["snapshot"] == code["snapshot"]


class InterruptedWalk(RandomWalkAdapter):
    """Ctrl-C at the first step."""

    def act(self, obs):
        raise KeyboardInterrupt


@pytest.mark.usefixtures("repo_contract")
def test_sigint_marks_the_run_killed_and_it_is_not_rerun(model, tmp_path):
    contract.install()
    ck = tmp_path / "ck.pt"
    ck.write_bytes(b"x")
    rid = "smoke--T1-agenthash-fake-noxi-s42@final--1x1--p0"
    cfg = _plain_config(ck, 1, 1)
    with pytest.raises(KeyboardInterrupt):
        P.execute(rid, InterruptedWalk(), arenas_for(model, 1, 2.5), cfg,
                  contract_kind=None, model="agenthash")
    m = store.read_manifest(rid)
    assert m["status"] == "killed" and "SIGINT" in m["reason"]
    assert store.end_cause(m) == "signal"                      # round 13 item 1
    with pytest.raises(P.ProtocolError, match="is killed .SIGINT.*pm plan --rerun"):
        P.execute(rid, RandomWalkAdapter(), arenas_for(model, 1, 2.5), cfg,
                  contract_kind=None, model="agenthash")


class BrokenWalk(RandomWalkAdapter):
    """A code error at the first step."""

    def act(self, obs):
        raise RuntimeError("index out of range (test)")


@pytest.mark.usefixtures("repo_contract")
def test_a_driver_records_why_the_run_ended(model, tmp_path):
    """Round 13 item 1: a code error in the run ends it failed with cause
    raised; a ProtocolError after the move to running (a check) with cause
    refused (end_cause_of)."""
    contract.install()
    ck = tmp_path / "ck.pt"
    ck.write_bytes(b"x")
    rid = "smoke--T1-agenthash-fake-noxi-s42@final--1x1--p0"
    cfg = _plain_config(ck, 1, 1)
    with pytest.raises(RuntimeError, match="index out of range"):
        P.execute(rid, BrokenWalk(), arenas_for(model, 1, 2.5), cfg,
                  contract_kind=None, model="agenthash")
    m = store.read_manifest(rid)
    assert (m["status"], store.end_cause(m), m["history"][-1]["cause"]) == (
        "failed", "raised", "raised")
    assert P.end_cause_of(P.ProtocolError("x")) == "refused"
    assert P.end_cause_of(P.FingerprintChanged("x")) == "refused"
    assert P.end_cause_of(P.ParentChanged("x")) == "parent_changed"     # round 13 item 17
    assert P.end_cause_of(store.ParentRetired("x")) == "parent_retired"
    assert P.end_cause_of(RuntimeError("x")) == "raised"


@pytest.mark.usefixtures("repo_contract")
def test_execute_checks_arenas_and_batching_against_the_config(model, tmp_path):
    """Round 3: the arena count, order and goal radius, batched_eval, and the
    specs of the config's test set (or of the Fig 3 rule), before anything is
    planned."""
    from hopfield_nav.evaluation.checkpoint_io import cfg_from_checkpoint

    contract.install()
    ck = tmp_path / "ck.pt"
    ck.write_bytes(b"x")
    rid = "smoke--T1-agenthash-fake-noxi-s42@final--3x3--p0"
    cfg = _plain_config(ck)
    run = lambda arenas, c=cfg, **kw: P.execute(  # noqa: E731
        rid, RandomWalkAdapter(), arenas, c, contract_kind=None, model="agenthash", **kw)
    with pytest.raises(P.ProtocolError, match="2 arenas, but the config says n_arenas 3"):
        run(arenas_for(model, 2, 2.5))
    with pytest.raises(P.ProtocolError, match=r"goal radii \[1.0\], but the config says 2.5"):
        run(arenas_for(model, 3, 1.0))
    with pytest.raises(P.ProtocolError, match=r"arena indices \[2, 1, 0\]"):
        run(arenas_for(model, 3, 2.5)[::-1])
    with pytest.raises(P.ProtocolError, match="batched=False, but the config's batched_eval"):
        run(arenas_for(model, 3, 2.5), batched=False)
    # The config's test set: the arenas must be its specs, in order.
    sha, specs = _registered_fake_set()
    c10 = {**_plain_config(ck, 10, 3), "goal_radius": 1.0, "testset_hash": sha,
           "testset_file": str(paths.testsets_dir(42) / "test_p0_n30.json")}
    other = P.build_arenas(fake_specs(10, seed=1), model.cfg.env, "continuous", 1.0)
    with pytest.raises(P.ProtocolError, match="arenas .* are not the specs of .*test_p0_n30"):
        P.check_arenas(other, c10)
    right = P.build_arenas(specs, model.cfg.env, "continuous", 1.0)
    P.check_arenas(right, c10)
    right[3].env = other[3].env                  # the right spec, another arena's env
    with pytest.raises(P.ProtocolError, match=r"arenas \[3\]: the built walls, panorama "
                       "or goal are not their spec's"):
        P.check_arenas(right, c10)
    with pytest.raises(P.ProtocolError, match="is not .*test_p0_n30.json, the test set"):
        P.check_arenas(other, {**c10, "testset_file": str(tmp_path / "x.json")})
    assert not (paths.run_dir(rid) / store.MANIFEST).exists()
    # The Fig 3 rule, rebuilt from train_config.
    fig = {"n_arenas": 5, "goal_radius": 0.5, "regression": "fig3", "protocol_seed": 3,
           "train_config": agenthash_config()}
    fc = cfg_from_checkpoint(agenthash_config())
    build = lambda seed: P.build_arenas(  # noqa: E731
        P.fig3_arena_specs(fc, seed, 5), fc.env, fc.agent.movement_mode, 0.5)
    P.check_arenas(build(3), fig)
    with pytest.raises(P.ProtocolError, match=r"arenas \[0, 1, 2, 3, 4\] are not the "
                       "specs of the Fig 3 rule"):
        P.check_arenas(build(4), fig)


def test_a_scaffold_cache_given_by_hand_must_be_the_configs(tmp_path):
    """Round 3: --scaffold-cache is checked as prep_scaffold's own cache check
    does (lambdas, Npos, fwhm ratio, encoder path), and its meta is what the
    run's adapter.json records."""
    from analysis.paper_memory.agenthash_adapter import scaffold_cache_meta

    cfg = fake_cfg()
    d = tmp_path / "cache"
    d.mkdir()
    (d / "encoded_Phi.npy").write_bytes(b"")
    meta = {"lambdas": [3, 4, 5], "Npos": 60, "fwhm_ratio": float(cfg.fwhm_ratio),
            "encoder_path": str(cfg.encoder_checkpoint)}
    with pytest.raises(FileNotFoundError, match="cannot read"):
        scaffold_cache_meta(d, cfg)
    (d / "meta.json").write_text(json.dumps(meta))
    assert scaffold_cache_meta(d, cfg) == meta
    (d / "meta.json").write_text(json.dumps({**meta, "encoder_path": "/other/encoder.pt"}))
    with pytest.raises(ValueError, match="not this checkpoint's scaffold.*/other/encoder.pt"):
        scaffold_cache_meta(d, cfg)


def _registered_fake_set(n: int = 10):
    """Stream 42's test set p0 holding ``n`` arenas of the fake scaffold
    (``fake_specs``), minted and registered; returns its sha256 and specs."""
    from analysis.paper_memory.tests.fixtures_b4b5 import mint_fake_testset

    specs = fake_specs(n)
    body = json.dumps({"stream": 42, "kind": "test", "protocol_seed": 0, "n": n,
                       "arenas": [s.to_json() for s in specs]})
    contract.install()
    p = mint_fake_testset(42, "test", 0, 30, body=body)
    contract.register_testsets(42)
    return contract.file_sha256(p), specs


@pytest.mark.usefixtures("repo_contract")
def test_agenthash_run_end_to_end_from_the_launchers_plan(tmp_path, model, monkeypatch):
    """Round 3, the whole driver path on CPU: the launcher plans a paper run
    with plan_fields; agenthash_run plans it again (the same config),
    checks the model against the plan, runs it from a clean commit only,
    records the code and the adapter's record, and the validator and
    scorer accept the run. The model is the fake one standing in for the
    registered checkpoint (its file and config)."""
    contract.install()
    src = finished_agenthash_run(tmp_path / "agent_ckpts")
    store.register_finished_training(src)
    _registered_fake_set()
    final = str(src / "navigate_final.pt")
    args = dict(pretraining=f"{S42}@final", checkpoint=final, stream=42, protocol_seed=0,
                n_arenas=10, episodes=10)
    planned = store.plan_run(PAPER, "protocol", P.plan_fields(PAPER, **args))
    assert planned["code"]["sha"] is None
    assert_config_keys_listed(planned["config"])
    stand_in = copy.copy(model)
    stand_in.checkpoint = final
    stand_in.raw_config = json.loads((src / "run.json").read_text())["config"]
    with pytest.raises(P.ProtocolError, match="the model records no sha256 of the bytes"):
        P.agenthash_run(PAPER, model=stand_in, **args)
    stand_in.checkpoint_sha256 = store.file_sha256(final)  # as AgentHashModel.load sets it
    dirty = {"sha": "0123456789abcdef", "snapshot": None, "dirty": True}
    monkeypatch.setattr(P, "_git_code", lambda: dict(dirty))
    with pytest.raises(P.ProtocolError, match="a paper protocol run runs from a clean commit"):
        P.agenthash_run(PAPER, model=stand_in, **args)
    assert store.read_manifest(PAPER)["status"] == "planned"
    clean = {"sha": "0123456789abcdef", "snapshot": "/snapshots/x", "dirty": False}
    monkeypatch.setattr(P, "_git_code", lambda: dict(clean))
    m = P.agenthash_run(PAPER, model=stand_in, **args)
    assert m["status"] == "complete" and m["config_hash"] == planned["config_hash"]
    assert m["code"]["sha"] == clean["sha"] and m["parent"] == S42
    assert m["parent_checkpoint_sha256"] == store.file_sha256(final)
    rec = json.loads((paths.run_dir(PAPER) / "adapter.json").read_text())
    assert rec["record"]["checkpoint"] == final and rec["adapter"]["name"] == "agenthash"
    v = store.validate(PAPER)
    assert v.valid, v.problems
    s = score.score(PAPER)
    assert {"P", "ACC", "forgetting", "spl_own", "spl_final"} <= set(s)


def _paper_stand_in(tmp_path, model, monkeypatch):
    """The end-to-end test's setup: seed 42's training registered, PAPER
    planned by the launcher, a clean commit, and the fake model standing in
    for navigate_final.pt with that file's sha256."""
    contract.install()
    src = finished_agenthash_run(tmp_path / "agent_ckpts")
    store.register_finished_training(src)
    _registered_fake_set()
    final = str(src / "navigate_final.pt")
    args = dict(pretraining=f"{S42}@final", checkpoint=final, stream=42, protocol_seed=0,
                n_arenas=10, episodes=10)
    store.plan_run(PAPER, "protocol", P.plan_fields(PAPER, **args))
    stand_in = copy.copy(model)
    stand_in.checkpoint = final
    stand_in.raw_config = json.loads((src / "run.json").read_text())["config"]
    stand_in.checkpoint_sha256 = store.file_sha256(final)
    clean = {"sha": "0123456789abcdef", "snapshot": "/snapshots/x", "dirty": False}
    monkeypatch.setattr(P, "_git_code", lambda: dict(clean))
    return args, final, stand_in


@pytest.mark.usefixtures("repo_contract")
def test_a_refused_move_to_running_leaves_the_run_planned(tmp_path, model, monkeypatch):
    """Round 12 item 4a: when execute's own move to running raises (here the
    store refuses the parent's file, which is not there at the move), the
    run stays planned: nothing ran, nothing is counted against its caps, and
    B7's PARENT_WAITS keeps it in todo/. Round 13 item 8: each refusal is
    logged in the history with its count (``start_refused``), and the
    refusal after START_REFUSALS in a row ends the run failed with cause
    ``refused``. (Until round 14 item 10 the example was a file written
    again after the plan, which now ends the run at once, cause
    parent_changed: the next test.)"""
    args, final, stand_in = _paper_stand_in(tmp_path, model, monkeypatch)
    before = store.read_manifest(PAPER)
    real = store.set_status
    moves = []
    aside = final + ".aside"

    def set_status(run, status, **kw):
        moves.append(status)
        if status == "running":
            os.rename(final, aside)                   # gone at the move
        return real(run, status, **kw)

    def start():
        if os.path.exists(aside):
            os.rename(aside, final)                   # there at the plan and the load
        P.agenthash_run(PAPER, model=stand_in, **args)

    monkeypatch.setattr(store, "set_status", set_status)
    for n in range(1, store.START_REFUSALS + 1):
        with pytest.raises(store.StoreError, match=re.escape(
                f"{PAPER}: parent_checkpoint {final} does not exist")):
            start()
        m = store.read_manifest(PAPER)
        assert m["status"] == "planned" and store.start_refusals(m) == n
        assert m["history"][:len(before["history"])] == before["history"]
        last = m["history"][-1]
        assert last["status"] == "planned" and last["start_refused"] == n
        assert last["reason"].startswith(f"a start was refused: StoreError: {PAPER}: ")
        assert last["reason"].endswith(
            f"(refusal {n} of {store.START_REFUSALS} in a row before a refusal fails the run)")
    assert moves == ["running"] * store.START_REFUSALS  # no move to failed yet
    assert store._resubmissions(m) == []
    with pytest.raises(store.StoreError, match=re.escape(
            f"{PAPER}: parent_checkpoint {final} does not exist")):
        start()
    m = store.read_manifest(PAPER)
    assert moves[-2:] == ["running", "failed"]
    assert m["status"] == "failed" and store.end_cause(m) == "refused"
    assert m["reason"].startswith(
        f"its move to running was refused {store.START_REFUSALS + 1} times in a row "
        f"(START_REFUSALS = {store.START_REFUSALS})")
    assert f"The last refusal: StoreError: {PAPER}: " in m["reason"]
    assert store.start_refusals(m) == 0


@pytest.mark.usefixtures("repo_contract")
def test_a_parent_file_written_again_before_the_move_ends_the_run(tmp_path, model,
                                                                  monkeypatch):
    """Round 14 item 10: a parent file written again before the move to
    running (its sha256 is no longer the one its training recorded) was a
    counted refusal, cause ``refused``, and the same file written again just
    after the move was ParentChanged, cause ``parent_changed``. Now both are
    parent_changed: the store raises store.ParentChanged, and the run ends
    failed at once with that cause, nothing logged as a refusal; `pm plan
    --rerun` checks the file against the record again."""
    args, final, stand_in = _paper_stand_in(tmp_path, model, monkeypatch)
    real = store.set_status
    saved, recorded = Path(final).read_bytes(), store.file_sha256(final)
    fields = P.plan_fields(PAPER, **args)
    os.chmod(final, 0o644)

    def set_status(run, status, **kw):
        if status == "running":
            with open(final, "ab") as f:              # written again after the plan
                f.write(b"more")
        return real(run, status, **kw)

    monkeypatch.setattr(store, "set_status", set_status)
    with pytest.raises(store.ParentChanged, match=re.escape(
            f"{PAPER}: parent_checkpoint {final} has sha256 "
            f"{hashlib.sha256(saved + b'more').hexdigest()}, but its training {S42} "
            f"recorded {recorded}; it was written again")):
        P.agenthash_run(PAPER, model=stand_in, **args)
    monkeypatch.setattr(store, "set_status", real)
    m = store.read_manifest(PAPER)
    assert m["status"] == "failed" and store.end_cause(m) == "parent_changed"
    assert m["reason"].startswith(f"ParentChanged: {PAPER}: parent_checkpoint {final}")
    assert "it was written again, so the run ends failed (cause parent_changed)" in m["reason"]
    assert store.start_refusals(m) == 0
    assert not any("start_refused" in e for e in m["history"])
    assert P.end_cause_of(store.ParentChanged("x")) == "parent_changed"
    # The rerun checks the file against its training's record again (here
    # store.plan_run with the fields planned before; plan_fields refuses the
    # changed file itself).
    with pytest.raises(store.StoreError, match=re.escape(
            f"has sha256 {hashlib.sha256(saved + b'more').hexdigest()}, not {recorded}, "
            f"which its training {S42} recorded")):
        store.plan_run(PAPER, "protocol", fields, reason="the parent file changed")
    Path(final).write_bytes(saved)
    assert store.plan_run(PAPER, "protocol", fields,
                          reason="the parent file changed")["status"] == "planned"


@pytest.mark.usefixtures("repo_contract")
def test_a_parent_recorded_again_since_the_plan_ends_the_run_before_it_starts(
        tmp_path, model, monkeypatch):
    """Round 15 item 6d: the launcher planned PAPER on a file whose sha256
    its parent no longer records (here the planned config holds another
    sha256). execute's plan_run would refuse the changed config before the
    run's try block and leave the run planned with nothing logged, a start
    every worker retries. Now execute ends it failed with cause
    parent_changed before it plans, for every adapter (B11's driver had its
    own check; this is the Agent-HaSH path), and the launcher's rerun plan
    counts toward no cap."""
    args, final, stand_in = _paper_stand_in(tmp_path, model, monkeypatch)
    d = paths.run_dir(PAPER)
    m = store.read_manifest(PAPER)
    recorded = m["config"]["checkpoint_sha256"]
    old = "0" * 64
    m["config"] = dict(m["config"], checkpoint_sha256=old)
    m["config_hash"] = store.config_hash(m["config"])
    store.atomic_write_json(d / store.MANIFEST, m)
    with pytest.raises(store.ParentChanged, match=re.escape(
            f"{PAPER}: planned on {final} with sha256 {old}, but {S42} records sha256 "
            f"{recorded} for it now: the file was written again after the plan")):
        P.agenthash_run(PAPER, model=stand_in, **args)
    m = store.read_manifest(PAPER)
    assert m["status"] == "failed" and store.end_cause(m) == "parent_changed"
    assert m["env_steps"] == 0 and store.start_refusals(m) == 0
    assert [e["status"] for e in m["history"]][-2:] == ["planned", "failed"]
    assert not (d / store.BLOCKEND).exists() and not (d / "adapter.json").exists()
    # The launcher plans it again from its manifest (launcher.replan_fields,
    # the config that still names the old sha256): the store plans it on the
    # file its parent records now, so the driver's config is the planned one
    # and the run starts, instead of ending parent_changed at every start.
    from analysis.paper_memory import launcher
    again = store.plan_run(PAPER, "protocol", launcher.replan_fields(m),
                           reason="its parent recorded another file")
    assert again["status"] == "planned" and store._resubmissions(again) == []
    assert again["config"]["checkpoint_sha256"] == recorded
    assert again["config_hash"] == store.config_hash(P.plan_fields(PAPER, **args)["config"])
    assert again["history"][-1]["checkpoint_sha256_refreshed"] == {"from": old,
                                                                 "to": recorded}
    assert f"config checkpoint_sha256 {old} -> {recorded}" in again["history"][-1]["reason"]
    assert P.agenthash_run(PAPER, model=stand_in, **args)["status"] == "complete"


def test_an_interrupted_or_busy_start_logs_no_refusal(tmp_path):
    """Round 13 item 8: only a check's refusal is counted. A start that a
    signal interrupted, a RunBusy, or another error leaves the run planned
    with nothing logged."""
    rid = "smoke--T2-iw-ewc-noxi-s42@final--3x2--p0"
    contract.install()
    store.plan_run(rid, "smoke", {"config": {}})
    d = paths.run_dir(rid)
    before = store.read_manifest(rid)
    for status, cause, exc in (("killed", "signal", P._Killed("signal 15")),
                               ("failed", "refused", store.RunBusy("busy")),
                               ("failed", "raised", OSError("stale handle"))):
        P._stop(d, status, f"{type(exc).__name__}: {exc}", 0, cause, exc)
        assert store.read_manifest(rid) == before
    P._stop(d, "failed", "StoreError: refused", 0, "refused", store.StoreError("refused"))
    assert store.start_refusals(store.read_manifest(rid)) == 1
    training = "smoke--T2-iw-pre-noxi-s42"
    store.plan_run(training, "smoke", {"config": {}})
    with pytest.raises(store.StoreError, match="only a planned protocol run's refused start"):
        store.refuse_start(training, "StoreError: refused")


@pytest.mark.usefixtures("repo_contract")
def test_a_run_whose_parent_file_changed_after_the_load_ends_failed(tmp_path, model,
                                                                     monkeypatch):
    """Round 12 item 4b: execute compares the sha256 of the bytes the model's
    weights came from with the file its move to running records; when the
    file was written again after the load, the run ends failed and says
    why, rather than run weights the store no longer records."""
    args, final, stand_in = _paper_stand_in(tmp_path, model, monkeypatch)
    stand_in.checkpoint_sha256 = "0" * 64              # loaded from other bytes
    with pytest.raises(P.ParentChanged, match=re.escape(
            f"the model's weights came from {final} with sha256 {'0' * 64}, but at the move "
            f"to running that file has sha256 {store.file_sha256(final)}, which the store "
            "records now: it was written again after the load")):
        P.agenthash_run(PAPER, model=stand_in, **args)
    m = store.read_manifest(PAPER)
    assert m["status"] == "failed" and m["parent_checkpoint_sha256"] == store.file_sha256(final)
    assert m["reason"].startswith("ParentChanged: ") and "written again after the load" in \
        m["reason"]
    assert store.end_cause(m) == "parent_changed"              # round 13 items 1 and 17
    assert not (paths.run_dir(PAPER) / store.BLOCKEND).exists()


def test_agenthash_model_load_hashes_the_bytes_it_loads(tmp_path, monkeypatch):
    """Round 12 item 4b: AgentHashModel.load reads the file once and records
    the sha256 of exactly those bytes; the weights are the saved ones. The
    scaffold cache is stubbed (the real one is 12 GB)."""
    import dataclasses

    import analysis.continual.agenthash as continual_agenthash
    from analysis.paper_memory import agenthash_adapter
    from analysis.paper_memory.agenthash_adapter import AgentHashModel

    src = fake_model(seed=3)
    path = tmp_path / "navigate_final.pt"
    torch.save({"config": dataclasses.asdict(src.cfg),
                "agent_state_dict": src.agent.state_dict()}, path)

    def fake_cache(vh, cache, cfg, mmap):
        vh.encoded_Phi = src.vh.encoded_Phi

    monkeypatch.setattr(continual_agenthash, "load_scaffold_cache", fake_cache)
    monkeypatch.setattr(agenthash_adapter, "scaffold_cache_meta", lambda cache, cfg: {})
    loaded = AgentHashModel.load(str(path), device="cpu", scaffold_cache=str(tmp_path))
    assert loaded.checkpoint_sha256 == contract.file_sha256(path)
    assert loaded.checkpoint == str(path)
    for k, v in src.agent.state_dict().items():
        assert torch.equal(loaded.agent.state_dict()[k], v), k
    assert src.checkpoint_sha256 is None                # built, not loaded


def test_agenthash_model_load_hashes_the_bytes_it_loaded_not_a_later_read(tmp_path,
                                                                           monkeypatch):
    """Round 13 item 10: the file is written again between the read and the
    hash (inside torch.load). The recorded sha256 is of the bytes the
    weights came from, not of the file as it is after, so a load that
    hashed a second read of the file fails here."""
    import dataclasses

    import analysis.continual.agenthash as continual_agenthash
    from analysis.paper_memory import agenthash_adapter
    from analysis.paper_memory.agenthash_adapter import AgentHashModel

    src, other = fake_model(seed=3), fake_model(seed=4)
    path = tmp_path / "navigate_final.pt"

    def save(m):
        torch.save({"config": dataclasses.asdict(m.cfg),
                    "agent_state_dict": m.agent.state_dict()}, path)

    save(src)
    loaded_sha = contract.file_sha256(path)
    real_load = torch.load

    def load_then_rewrite(f, *a, **k):
        out = real_load(f, *a, **k)
        save(other)                                     # written again after the read
        return out

    monkeypatch.setattr(torch, "load", load_then_rewrite)
    monkeypatch.setattr(continual_agenthash, "load_scaffold_cache",
                        lambda vh, cache, cfg, mmap: setattr(vh, "encoded_Phi",
                                                             src.vh.encoded_Phi))
    monkeypatch.setattr(agenthash_adapter, "scaffold_cache_meta", lambda cache, cfg: {})
    loaded = AgentHashModel.load(str(path), device="cpu", scaffold_cache=str(tmp_path))
    assert contract.file_sha256(path) != loaded_sha     # the file changed
    assert loaded.checkpoint_sha256 == loaded_sha
    for k, v in src.agent.state_dict().items():
        assert torch.equal(loaded.agent.state_dict()[k], v), k


def test_execute_takes_only_protocol_shaped_ids(model, tmp_path):
    ck = tmp_path / "ck.pt"
    ck.write_bytes(b"x")
    for rid in ("smoke--T1-agenthash-fake-noxi-s42", "T1-agenthash-noxi-s42@final--probe-x"):
        with pytest.raises(P.ProtocolError, match="not a protocol run's"):
            P.execute(rid, AgentHashAdapter(model), arenas_for(model, 3, 2.5),
                      _plain_config(ck), contract_kind=None, model="agenthash")


# ---------------------------------------------------------------------------
# Parents and plans (round 8: a run reads only what its parent recorded)
# ---------------------------------------------------------------------------

S42 = "T1-agenthash-noxi-s42"
PAPER = f"{S42}@final--10x10--p0"


def _registered_s42(tmp_path):
    """Seed 42's training registered after the fact, and test set p0 of
    stream 42 registered."""
    from analysis.paper_memory import testsets

    contract.install()
    src = finished_agenthash_run(tmp_path / "agent_ckpts")
    store.register_finished_training(src)
    sha = registered_testset(stream=42, kind="test", seed=0, n=30)
    (paths.testsets_dir(42) / testsets.SHA_FILE).write_text(
        json.dumps({"test_p0_n30.json": sha}))
    return src, sha


def _plan(rid=PAPER, **kw):
    r = store.parse_run_id(rid)
    args = dict(stream=r.seed, protocol_seed=r.protocol_seed, n_arenas=r.n_arenas,
                episodes=r.schedule)
    return P.plan_fields(rid, **{**args, **kw})


@pytest.mark.usefixtures("repo_contract")
def test_plan_fields_is_the_plan_the_store_accepts_and_the_driver_repeats(tmp_path):
    """B7's interface: plan_fields builds, without a GPU or the scaffold, the
    fields the store plans a paper run with, from the parent's record: its
    recorded checkpoint and sha256, its config as train_config, its contract
    kind as train_kind, and pretraining naming it. Naming the parent
    (--pretraining, --checkpoint) or leaving it to the run id gives the same
    config, so the launcher's plan and the driver's agree."""
    src, sha = _registered_s42(tmp_path)
    ck = src / "navigate_final.pt"
    f = _plan()
    json.dumps(f, allow_nan=False, sort_keys=True)
    assert set(f) <= store.PLAN_FIELDS and f["contract_kind"] == "agenthash-protocol"
    cfg = f["config"]
    assert f["parent_checkpoint"] == cfg["checkpoint"] == str(ck)
    assert cfg["checkpoint_sha256"] == store.file_sha256(ck)
    assert cfg["train_config"] == json.loads((src / "run.json").read_text())["config"]
    assert cfg["train_kind"] is None and cfg["pretraining"] == f"{S42}@final"
    assert cfg["testset_hash"] == sha == f["testset_hash"] and f["final"] is True
    assert cfg["testset_file"] == str(paths.testsets_dir(42) / "test_p0_n30.json")
    assert cfg["adapter"]["checkpoint"] == str(ck) and cfg["batched_eval"] is True
    assert _plan(pretraining=f"{S42}@final", checkpoint=str(ck)) == f
    m = store.plan_run(PAPER, "protocol", f)
    assert m["parent"] == S42 and m["contract"]["kind"] == "agenthash-protocol"
    assert store.plan_run(PAPER, "protocol", _plan())["config_hash"] == m["config_hash"]
    un = _plan(driver_args=["--unbatched", "--device", "cpu"])
    assert un["config"]["batched_eval"] is False
    assert store.config_hash(un["config"]) != m["config_hash"]
    with pytest.raises(P.ProtocolError, match="not this driver's flags"):
        _plan(driver_args=["--bogus"])
    with pytest.raises(P.ProtocolError, match="invalid choice"):
        _plan(driver_args=["--regression", "fig4"])
    with pytest.raises(P.ProtocolError, match="regression-- id"):
        _plan(driver_args=["--regression", "fig3"])
    with pytest.raises(P.ProtocolError, match="stream 43"):
        _plan(stream=43)
    with pytest.raises(P.ProtocolError, match="runs Agent-HaSH"):
        _plan("T2-iw-ewc-pre-noxi-s42@final--10x10--p0")
    # The Fig 3 regression: no test set, no contract kind, the same parent.
    reg = "regression--T1-agenthash-noxi-s42@final--5x200--p1"
    r = _plan(reg, driver_args=["--regression", "fig3"])
    assert r["contract_kind"] is None and r["config"]["testset_file"] is None
    assert r["config"]["goal_radius"] == 0.5 and r["parent_checkpoint"] == str(ck)
    assert store.plan_run(reg, "regression", r)["kind"] == "regression"
    with pytest.raises(P.ProtocolError, match="5 arenas x 200"):
        _plan("regression--T1-agenthash-noxi-s42@final--5x100--p1",
              driver_args=["--regression", "fig3"])


@pytest.mark.usefixtures("repo_contract")
def test_a_run_reads_only_a_checkpoint_its_parent_recorded(tmp_path):
    """Round 8: the driver resolves the checkpoint from the parent's record
    and refuses, with the reason, a parent the store does not have, a file it
    never recorded, a --checkpoint that is not the recorded file, a file
    changed since it was recorded, @final of an unfinished training and the
    checkpoints of a failed one or of one planned again."""
    contract.install()
    with pytest.raises(P.ProtocolError, match=f"has no training {S42}.*register-finished"):
        P.resolve_parent(PAPER)
    src, _sha = _registered_s42(tmp_path)
    ck = src / "navigate_final.pt"
    p = P.resolve_parent(PAPER)
    assert (p.training, p.path, p.pretraining) == (S42, str(ck), f"{S42}@final")
    assert P.resolve_parent(PAPER.replace("@final", "@u50")).path == str(src / "navigate_u50.pt")
    with pytest.raises(P.ProtocolError, match="recorded no navigate_u75.pt"):
        P.resolve_parent(PAPER.replace("@final", "@u75"))
    with pytest.raises(P.ProtocolError, match="reads @u50, but the run id reads @final"):
        P.resolve_parent(PAPER, pretraining=f"{S42}@u50")
    with pytest.raises(P.ProtocolError, match="is not .*navigate_final.pt, the file"):
        _plan(checkpoint=str(src / "navigate_u50.pt"))
    good = ck.read_bytes()
    ck.write_bytes(b"retrained after registration")
    with pytest.raises(P.ProtocolError, match="but T1-agenthash-noxi-s42 recorded sha256"):
        _plan()
    ck.unlink()
    with pytest.raises(P.ProtocolError, match="does not exist"):
        _plan()
    ck.write_bytes(good)
    assert _plan()["config"]["checkpoint_sha256"] == store.file_sha256(ck)
    # A store training: @final needs it complete; an unrecorded step target
    # is refused; a failed training's checkpoints are not read.
    run = "T2-iw-pre-noxi-s42"
    make_parent(run, "16M", status="running")
    smoke = "smoke--T2-iw-ewc-pre-noxi-s42@final--10x10--p0"
    with pytest.raises(P.ProtocolError, match=f"@final reads a complete training, and "
                       f"{run} is running"):
        P.resolve_parent(smoke, pretraining=f"{run}@final")
    make_parent(run, "32M", status="running", record=False)
    with pytest.raises(P.ProtocolError, match="recorded no navigate_s32M.pt"):
        P.resolve_parent(smoke.replace("@final", "@32M"), pretraining=f"{run}@32M")
    assert P.resolve_parent(smoke.replace("@final", "@16M"),
                            pretraining=f"{run}@16M").label == "16M"
    store.set_status(run, "failed", reason="NaN loss at update 900", cause="raised")
    with pytest.raises(P.ProtocolError, match=f"{run} is failed .NaN loss"):
        P.resolve_parent(smoke.replace("@final", "@16M"), pretraining=f"{run}@16M")
    # Planned again after it stopped, with a resume point, the training still
    # lists its 16M checkpoint (B4/B5 round 10 retires them only for a rerun
    # without one), but only a running or complete parent is read (as round
    # 10's plan_run also requires).
    m = store.read_manifest(run)
    resume = store._save_dirs(m)[0] / "resume" / "latest.pt"
    resume.parent.mkdir(parents=True, exist_ok=True)
    resume.write_bytes(b"resume point of the failed attempt")
    store.plan_run(run, "training", {"config": m["config"], "contract_kind": "iw-pretrain"},
                   reason="test: rerun after a node failure")
    assert store.read_manifest(run)["status"] == "planned"
    assert store.recorded_checkpoint(store.read_manifest(run), "navigate_s16M.pt")
    with pytest.raises(P.ProtocolError, match=f"{run} is planned; a protocol run reads a "
                       "running or complete training"):
        P.resolve_parent(smoke.replace("@final", "@16M"), pretraining=f"{run}@16M")
    # Round 3: a named parent is the id's own training when the store has it,
    # and otherwise of the id's lineage (thread, model, arm, seed).
    store.register_finished_training(finished_agenthash_run(tmp_path / "s43", seed=43))
    reg = "regression--T1-agenthash-noxi-s42@final--5x200--p1"
    with pytest.raises(P.ProtocolError, match=f"not the run id's training {S42}, which "
                       "the store has"):
        P.resolve_parent(reg, pretraining="T1-agenthash-noxi-s43@final")
    with pytest.raises(P.ProtocolError, match="lineage .seed 43"):
        P.resolve_parent(smoke, pretraining="T2-iw-pre-noxi-s43@final")


@pytest.mark.usefixtures("repo_contract")
def test_the_loaded_model_must_be_the_planned_one(tmp_path, model):
    """agenthash_run loads the recorded file and checks the model against the
    plan: the same file, train_config equal to its config, and the adapter
    describing itself as planned."""
    from types import SimpleNamespace

    src, _sha = _registered_s42(tmp_path)
    f = _plan()
    parent = P.resolve_parent(PAPER)
    raw = json.loads((src / "run.json").read_text())["config"]
    ok = copy.copy(model)
    ok.checkpoint, ok.raw_config = str(src / "navigate_final.pt"), raw
    P.check_model_is_planned(ok, f["config"], parent)
    elsewhere = SimpleNamespace(checkpoint=str(src / "navigate_u50.pt"), raw_config=raw)
    with pytest.raises(P.ProtocolError, match="the loaded model is .*navigate_u50.pt"):
        P.check_model_is_planned(elsewhere, f["config"], parent)
    other = copy.copy(ok)
    other.raw_config = {**raw, "seed": 43}
    with pytest.raises(P.ProtocolError, match=r"config differs .*seed \(42 -> 43\)"):
        P.check_model_is_planned(other, f["config"], parent)
    bad = copy.deepcopy(f["config"])
    bad["adapter"]["storage_rule"] = "something else"
    with pytest.raises(P.ProtocolError, match="adapter describes itself"):
        P.check_model_is_planned(ok, bad, parent)


# ---------------------------------------------------------------------------
# Round 13 item 4: a second SIGTERM cannot interrupt the write of the end
# ---------------------------------------------------------------------------

_TWO_SIGNALS_DRIVER = '''
import os, sys, time
from pathlib import Path

root, contract_dir, mode = sys.argv[1:4]
os.environ["PM_ROOT"] = root
from analysis.paper_memory import contract, protocol as P, store
from analysis.paper_memory.tests.fake_agenthash import (RandomWalkAdapter, fake_model,
                                                        fake_specs)

contract.HERE = Path(contract_dir)
contract.CONTRACT_PATH = contract.HERE / contract.CONTRACT_NAME
marks = Path(root) / "marks"


class Waits(RandomWalkAdapter):
    """Waits at its first step for the signal."""

    def act(self, obs):
        (marks / "acting").touch()
        while True:
            time.sleep(0.01)


real = store.set_status


def set_status(run, status, **kw):
    if status == "killed" and mode == "slow":
        (marks / "ending").touch()
        time.sleep(1.0)              # the second signal lands here (PEP 475 resumes it)
    return real(run, status, **kw)


store.set_status = set_status
model = fake_model()
ck = Path(root) / "ck.pt"
ck.write_bytes(b"x")
cfg = {"stream": 42, "protocol_seed": 0, "n_arenas": 1, "schedule": 1, "store_cap": 200,
       "eval_cap": 100, "blockend_episodes": 3, "goal_radius": 2.5, "checkpoint": str(ck),
       "batched_eval": True, **P.set_numerics()}
arenas = P.build_arenas(fake_specs(1), model.cfg.env, "continuous", 2.5)
P.execute("smoke--T1-agenthash-fake-noxi-s42@final--1x1--p0", Waits(), arenas, cfg,
          contract_kind=None, model="agenthash")
'''


def _two_signals(tmp_path, repo_contract, mode, gap_s=None):
    """Run the real driver (protocol.execute) in a process, send SIGTERM once
    it is acting, and a second SIGTERM: in mode "slow" while it writes
    "killed" (set_status sleeps a second first), else ``gap_s`` after the
    first. Returns (exit code, output, manifest)."""
    import signal
    import subprocess
    import sys
    import time
    from pathlib import Path

    root = paths.root()
    (root / "marks").mkdir()
    script = tmp_path / "two_signals_driver.py"
    script.write_text(_TWO_SIGNALS_DRIVER)
    repo = Path(P.__file__).resolve().parents[2]
    env = dict(os.environ, PM_ROOT=str(root), PYTHONUNBUFFERED="1",
               PYTHONPATH=os.pathsep.join([str(repo), os.environ.get("PYTHONPATH", "")]))
    proc = subprocess.Popen([sys.executable, str(script), str(root), str(repo_contract), mode],
                            cwd=str(repo), env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)

    def wait_for(name):
        t0 = time.time()
        while not (root / "marks" / name).exists():
            if proc.poll() is not None or time.time() - t0 > 300:
                proc.kill()
                pytest.fail(f"no {name} mark: {proc.communicate()[0]}")
            time.sleep(0.01)

    wait_for("acting")
    proc.send_signal(signal.SIGTERM)
    if mode == "slow":
        wait_for("ending")
    else:
        time.sleep(gap_s)
    proc.send_signal(signal.SIGTERM)
    out = proc.communicate(timeout=300)[0]
    return proc.returncode, out, store.read_manifest(
        "smoke--T1-agenthash-fake-noxi-s42@final--1x1--p0")


def test_a_second_sigterm_while_the_driver_writes_killed_is_ignored(tmp_path,
                                                                    repo_contract):
    """Round 13 item 4, on the real driver: the first SIGTERM ends the run
    killed; a second one that lands while the driver writes "killed" is
    ignored, so the write finishes and the driver exits 143 with the
    manifest killed (cause signal). Before the fix the second signal raised
    in the write: exit 1 and the manifest still running."""
    contract.install()
    rc, out, m = _two_signals(tmp_path, repo_contract, "slow")
    assert rc == 143, out
    assert (m["status"], store.end_cause(m)) == ("killed", "signal"), out
    assert m["reason"] == "signal 15 (Slurm time limit or scancel)"


@pytest.mark.slow
@pytest.mark.parametrize("trial", range(8))
def test_two_sigterms_0_to_50_ms_apart_always_leave_the_run_killed(tmp_path, repo_contract,
                                                                  trial):
    """Round 13 item 4, B7's reviewer's case on the real driver: two SIGTERMs
    0 to 50 ms apart. The manifest always ends killed; the exit is 143, or
    death by the second signal after the driver restored the old handler
    (the record is written by then)."""
    import random
    contract.install()
    rc, out, m = _two_signals(tmp_path, repo_contract, "fast",
                              gap_s=random.Random(trial).uniform(0.0, 0.05))
    assert rc in (143, -15), out
    assert (m["status"], store.end_cause(m)) == ("killed", "signal"), out


def test_the_sigterm_handler_ignores_every_signal_after_the_first():
    """The handler raises _Killed once; after that, and once the end is
    being written, it counts and ignores."""
    stopping = {}
    h = P._sigterm_handler(stopping)
    with pytest.raises(P._Killed, match="signal 15"):
        h(15, None)
    assert h(15, None) is None and h(15, None) is None
    assert stopping == {"signal": 15, "ignored": 2}
    ending = {"ending": True}
    assert P._sigterm_handler(ending)(15, None) is None and ending["ignored"] == 1
