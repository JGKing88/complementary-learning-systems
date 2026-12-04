"""B14: the arena-identity probe (CPU).

The probe's batched lifetimes must play exactly what ``InContextAdapter``
plays through the driver, its classifier must be the pre-registered one, and
a probe run must go through the store. The model is the small in-context
agent of ``test_b14_incontext``.
"""
from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from analysis.paper_memory import ictx_probe as PR
from analysis.paper_memory import paths, store
from analysis.paper_memory import protocol as P
from analysis.paper_memory.tests.fixtures_b4b5 import repo_contract  # noqa: F401 (fixture)
from analysis.paper_memory.tests.test_b14_incontext import (adapter_for, arenas_for,
                                                            small_model, stub_xi)
from analysis.paper_memory.tests.test_b14_store import (CLEAN, TRAINING, _parent,
                                                        _registered_fake_set, _stand_in)

STREAM = 42


def _set(model, n=3, seed=0, pseed=0):
    arenas = arenas_for(model.cfg, n, seed)
    xi = stub_xi([a.spec for a in arenas]) if model.embed_dim else None
    return PR.ProbeSet(protocol_seed=pseed, arenas=arenas, xi=xi)


def _adapter_lifetime(model, s, lifetime, schedule):
    """One probe lifetime through the driver: InContextAdapter and
    protocol._play, store-allowed episodes keyed as the probe keys them.
    Returns the block-end states, the results and the forward-pass inputs."""
    ad = adapter_for(model, s.arenas)
    ad.xi = s.xi
    order = PR.lifetime_order(STREAM, s.protocol_seed, lifetime, len(s.arenas))
    trials = PR.lifetime_trials(order, schedule)
    last = PR.block_last_trials(trials)
    keys = P.Keys(STREAM, s.protocol_seed)
    xs, states, results, block = [], {}, [], None
    orig = ad._forward

    def fwd(x, h):
        xs.append(x.clone())
        return orig(x, h)
    ad._forward = fwd
    for t, (b, a) in enumerate(trials, start=1):
        if b != block:
            block = b
            ad.begin_block(b, s.arenas[order[b]])
        row = keys.row(s.arenas[a], P.PHASE_STORE, t, PR.EPISODE_BASE + lifetime)
        results += P._play(ad, [row], P.STORE_CAP, P.STORE, batch=False)
        if last[b] == t:
            states[b] = ad.state().reshape(-1).numpy().copy()
    return states, results, xs


def _probe_lifetime(model, s, lifetime, schedule, cap=P.STORE_CAP):
    order = PR.lifetime_order(STREAM, s.protocol_seed, lifetime, len(s.arenas))
    trials = PR.lifetime_trials(order, schedule)
    last = PR.block_last_trials(trials)
    q = [PR.Episode(arena=s.arenas[a], phase=P.PHASE_STORE, update=t,
                    episode=PR.EPISODE_BASE + lifetime, cap=cap, mode=P.STORE,
                    tag=("b", b) if last[b] == t else None)
         for t, (b, a) in enumerate(trials, start=1)]
    return q


# ---------------------------------------------------------------------------
# Lifetimes
# ---------------------------------------------------------------------------

def test_lifetime_orders_are_seeded_permutations():
    a = PR.lifetime_order(STREAM, 0, 0, 30)
    assert sorted(a) == list(range(30))
    assert np.array_equal(a, PR.lifetime_order(STREAM, 0, 0, 30))
    assert not np.array_equal(a, PR.lifetime_order(STREAM, 0, 1, 30))
    assert not np.array_equal(a, PR.lifetime_order(STREAM, 1, 0, 30))
    assert not np.array_equal(a, PR.lifetime_order(43, 0, 0, 30))
    # identity is not tied to the block: over 24 lifetimes block 0 holds many arenas
    assert len({int(PR.lifetime_order(STREAM, 0, lt, 30)[0]) for lt in range(24)}) > 10


def test_lifetime_trials_follow_the_schedule():
    order = [2, 0, 1]
    assert PR.lifetime_trials(order, 2) == [(0, 2), (0, 2), (1, 0), (1, 0), (2, 1), (2, 1)]
    k = PR.lifetime_trials(order, P.K10PASS)
    assert len(k) == 33 and k[:10] == [(0, 2)] * 10
    assert k[10:21] == [(1, 0)] * 10 + [(1, 2)]        # block 1: new arena, then arena 0's
    assert PR.block_last_trials(k) == {0: 10, 1: 21, 2: 33}
    with pytest.raises(PR.ProbeError):
        PR.lifetime_trials(order, 0)


@pytest.mark.parametrize("arm", ["noxi", "xi"])
@pytest.mark.parametrize("schedule", [3, P.K10PASS])
def test_one_probe_lifetime_is_the_adapters_through_the_driver_bit_for_bit(arm, schedule):
    """At one row the probe's loop gives every forward-pass input, every
    episode's result and every block-end state of InContextAdapter driven by
    protocol._play, bit for bit, on both schedules."""
    model = small_model(arm, "ictx-train", 1)
    s = _set(model, 3, seed=1)
    want_states, want_results, want_xs = _adapter_lifetime(model, s, 5, schedule)
    xs = []
    out = PR.play_rows(model, [_probe_lifetime(model, s, 5, schedule)],
                       [P.Keys(STREAM, 0)], None if s.xi is None else [s.xi],
                       trace=lambda rows, x, h, o: xs.append(x.clone()))
    assert len(xs) == len(want_xs) > 3 * 3
    assert all(torch.equal(a, b) for a, b in zip(xs, want_xs))
    for b, st in want_states.items():
        assert np.array_equal(out["states"][("b", b)], st), b
    got = [(e.arena, e.update, e.start, e.reached, e.steps, e.final_cell)
           for e in out["results"][0]]
    want = [(e.arena, e.update, e.start, e.reached, e.steps, e.final_cell)
            for e in want_results]
    assert got == want
    if schedule == P.K10PASS:            # both episode ends: at the goal and at the cap
        assert {e.reached for e in want_results} == {True, False}


def test_a_probe_loop_that_resets_the_state_between_episodes_fails_the_comparison(
        monkeypatch):
    """The comparison is sensitive: a loop that zeroes the state at each
    episode start no longer matches the adapter."""
    model = small_model("xi", "ictx-train", 1)
    s = _set(model, 3, seed=1)
    want_states, _, _ = _adapter_lifetime(model, s, 5, 3)
    orig = model.agent.forward

    def forgetful(x, h):
        return orig(x, torch.zeros_like(h))
    monkeypatch.setattr(model.agent, "forward", forgetful)
    out = PR.play_rows(model, [_probe_lifetime(model, s, 5, 3)], [P.Keys(STREAM, 0)],
                       [s.xi])
    assert not all(np.array_equal(out["states"][("b", b)], st)
                   for b, st in want_states.items())


def test_batched_lifetimes_equal_each_lifetime_alone():
    """Rows of several lifetimes and sets in one batch give each row's states
    and results as it gives alone (float tolerance: the batch shape changes
    a GEMM's rounding)."""
    model = small_model("xi", "ictx-train", 2)
    sets = [_set(model, 3, seed=2, pseed=0), _set(model, 3, seed=3, pseed=1)]
    rows = [(s, lt) for s in sets for lt in range(3)]
    qs = [_probe_lifetime(model, s, lt, 2) for s, lt in rows]
    keys = [P.Keys(STREAM, s.protocol_seed) for s, _ in rows]
    xis = [s.xi for s, _ in rows]
    for r, (s, lt) in enumerate(rows):
        q = [PR.Episode(**{**e.__dict__, "tag": None if e.tag is None else (r,) + e.tag})
             for e in _probe_lifetime(model, s, lt, 2)]
        qs[r] = q
    together = PR.play_rows(model, qs, keys, xis)
    for r, (s, lt) in enumerate(rows):
        alone = PR.play_rows(model, [_probe_lifetime(model, s, lt, 2)], [keys[r]], [xis[r]])
        for b in range(3):
            np.testing.assert_allclose(together["states"][(r, "b", b)],
                                       alone["states"][("b", b)], atol=1e-5)
        assert [(e.reached, e.steps) for e in together["results"][r]] == \
            [(e.reached, e.steps) for e in alone["results"][0]]


def test_recognition_passes_are_an_evaluation_episode_from_a_copy():
    """A recognition row's states after passes 1 and 5 are the adapter's,
    from the same state, in an evaluation episode under the same key; the
    true state is untouched; and an episode that ends before a pass gives
    its last pass's state, marked early."""
    model = small_model("xi", "ictx-train", 3)
    s = _set(model, 3, seed=3)
    ad = adapter_for(model, s.arenas)
    keys = P.Keys(STREAM, 0)
    ad.begin_block(0, s.arenas[0])
    P._play(ad, [keys.row(s.arenas[0], P.PHASE_STORE, 1, 1000)], 40, P.STORE, batch=False)
    ad.begin_block(1, s.arenas[1])
    h_true = ad.state()
    hs = []
    orig = ad._forward

    def fwd(x, h):
        out = orig(x, h)
        hs.append(out[3].reshape(-1).clone().numpy())
        return out
    ad._forward = fwd
    row = keys.row(s.arenas[1], P.PHASE_BLOCKEND, 7, 1003)
    P.evaluate(ad, [row], 5, batched=False)
    assert torch.equal(ad.state(), h_true)
    ep = PR.Episode(arena=s.arenas[1], phase=P.PHASE_BLOCKEND, update=7, episode=1003,
                    cap=5, mode=P.EVAL)
    out = PR.play_rows(model, [[ep]], [keys], [s.xi], h0=h_true.clone(), passes=(1, 5))
    assert np.array_equal(out["pass_states"][(0, 1)], hs[0])
    assert np.array_equal(out["pass_states"][(0, 5)], hs[len(hs) - 1])
    assert out["early"][(0, 5)] is (len(hs) < 5)
    short = PR.Episode(**{**ep.__dict__, "cap": 2})
    out = PR.play_rows(model, [[short]], [keys], [s.xi], h0=h_true.clone(), passes=(1, 5))
    assert out["early"][(0, 1)] is False and out["early"][(0, 5)] is True
    assert np.array_equal(out["pass_states"][(0, 5)], hs[1])


def test_run_lifetimes_records_states_labels_and_recognition():
    model = small_model("noxi", "ictx-train", 4)
    sets = [_set(model, 4, seed=4, pseed=0), _set(model, 4, seed=5, pseed=1)]
    a = PR.run_lifetimes(model, sets, stream=STREAM, schedule=2, n_lifetimes=3,
                         recognition_blocks=(1, 3), recognition_passes=(1, 2))
    D = 3 * 16
    assert a["states"].shape == (2, 3, 4, D)
    assert np.array_equal(a["labels"], a["orders"])          # the block's own arena
    for si, s in enumerate(sets):
        for lt in range(3):
            assert np.array_equal(a["orders"][si, lt],
                                  PR.lifetime_order(STREAM, s.protocol_seed, lt, 4))
    assert a["rec_meta"].shape == (2 * 3 * (2 + 4), 4)
    assert a["rec_states"].shape == (36, 2, D)
    m = a["rec_meta"]
    assert set(m[m[:, 2] == 1, 3]) <= set(range(4))
    first = (m[:, 0] == 0) & (m[:, 1] == 0) & (m[:, 2] == 1)
    assert list(m[first, 3]) == list(a["orders"][0, 0, :2])
    assert a["reached"].shape == (2, 3, 4) and np.isfinite(a["steps"]).all()
    assert a["_counts"]["n_episodes"] == 2 * 3 * 4 * 2
    k = PR.run_lifetimes(model, sets[:1], stream=STREAM, schedule=P.K10PASS, n_lifetimes=1,
                         recognition_blocks=())
    o = k["orders"][0, 0]
    assert list(k["labels"][0, 0]) == [o[0], o[0], o[1], o[2]]   # the last trial's arena
    assert "rec_meta" not in k


# ---------------------------------------------------------------------------
# The classifier
# ---------------------------------------------------------------------------

def test_ridge_in_the_dual_is_the_primal_solution():
    rng = np.random.default_rng(0)
    X, Xte = rng.normal(size=(20, 7)), rng.normal(size=(5, 7))
    Y = np.eye(3)[rng.integers(0, 3, 20)]
    lam = 2.5
    (S,) = PR.ridge_predict(X, [Y], Xte, lam)
    Yc = Y - Y.mean(0)
    W = np.linalg.solve(X.T @ X + lam * np.eye(7), X.T @ Yc)
    np.testing.assert_allclose(S, Xte @ W + Y.mean(0), atol=1e-10)


def test_standardise_uses_the_training_split_and_keeps_constant_features():
    tr = np.array([[1.0, 5.0], [3.0, 5.0]])
    te = np.array([[2.0, 7.0]])
    a, b = PR.standardise(tr, te)
    np.testing.assert_allclose(a, [[-1.0, 0.0], [1.0, 0.0]])
    np.testing.assert_allclose(b, [[0.0, 2.0]])


def _synthetic(S=2, Lt=24, K=30, D=40, signal=1.0, seed=0):
    rng = np.random.default_rng(seed)
    proto = rng.normal(size=(S, K, D))
    orders = np.stack([[rng.permutation(K) for _ in range(Lt)] for _ in range(S)])
    states = np.stack([[proto[si, orders[si, lt]] * signal for lt in range(Lt)]
                       for si in range(S)]) + rng.normal(size=(S, Lt, K, D))
    return {"states": states.astype(np.float32), "labels": orders, "orders": orders,
            "protocol_seeds": np.arange(S), "reached": np.ones((S, Lt, K)),
            "steps": np.ones((S, Lt, K))}


def test_the_probe_finds_a_linear_code_and_not_noise():
    res = PR.analyse(_synthetic(signal=1.0), n_perm=20)
    p = res["primary"]
    assert p["acc"] > 0.9 and p["decodable"] and p["n"] == 2 * 8 * 30
    assert p["chance"] == pytest.approx(1 / 30)
    assert p["chance_se"] == pytest.approx(np.sqrt((1 / 30) * (29 / 30) / 480))
    assert res["lambda"] == 40
    assert res["block_position"]["acc"] < 0.2              # orders are random
    noise = PR.analyse(_synthetic(signal=0.0), n_perm=20)["primary"]
    assert noise["acc"] < 0.1 and not noise["decodable"]
    assert abs(noise["null_mean"] - 1 / 30) < 0.02


def test_the_null_shuffles_labels_only_within_each_group(monkeypatch):
    seen = {}

    def spy(Xtr, Ys, Xte, lam):
        seen["Ys"] = Ys
        return [np.zeros((Xte.shape[0], Ys[0].shape[1]))] * len(Ys)
    monkeypatch.setattr(PR, "ridge_predict", spy)
    y = np.tile(np.arange(5), 4)
    lt = np.repeat(np.arange(4), 5)
    PR.decode(np.zeros((20, 3)), y, lt, lt, 5, range(3), n_perm=3, perm_seed=("t",))
    true = seen["Ys"][0].argmax(1).reshape(3, 5)
    for Yp in seen["Ys"][1:]:
        perm = Yp.argmax(1).reshape(3, 5)
        assert all(sorted(perm[i]) == sorted(true[i]) for i in range(3))
    assert any(not np.array_equal(Yp, seen["Ys"][0]) for Yp in seen["Ys"][1:])


def test_recognition_is_decoded_per_pass_with_its_early_arrivals_counted():
    a = _synthetic(S=1, Lt=4, K=5, D=8)
    meta, rs = [], []
    rng = np.random.default_rng(1)
    proto = rng.normal(size=(5, 8)) * 3
    for lt in range(4):
        for b in (1, 4):
            for j in range(b + 1):
                arena = int(a["orders"][0, lt, j])
                meta.append((0, lt, b, arena))
                rs.append([proto[arena] + rng.normal(size=8), rng.normal(size=8)])
    a.update({"rec_meta": np.array(meta), "rec_states": np.array(rs, dtype=np.float32),
              "rec_early": np.zeros((len(meta), 2), dtype=bool),
              "rec_passes": np.array([1, 5])})
    a["rec_early"][0, 1] = True
    res = PR.analyse(a, n_train=3, n_perm=10)["recognition"]
    assert res["n_episodes"] == len(meta) and res["early_arrivals"] == {"pass1": 0, "pass5": 1}
    assert res["pass1"]["acc"] > 0.8 and set(res["pass1"]["acc_by_block"]) == {"1", "4"}


# ---------------------------------------------------------------------------
# A probe run in the store
# ---------------------------------------------------------------------------

@pytest.mark.usefixtures("repo_contract")
def test_a_smoke_probe_runs_through_the_store(monkeypatch):
    specs = _registered_fake_set(10)
    ckpt = _parent()
    model = _stand_in(TRAINING, ckpt)
    monkeypatch.setattr(P, "_git_code", lambda: dict(CLEAN))
    rid = f"smoke--{TRAINING}@final--probe-arenaid-2"
    m = PR.probe_run(rid, schedule=2, protocol_seeds=(0,), n_arenas=10, n_lifetimes=4,
                     n_train=3, n_perm=5, device="cpu", model=model,
                     xi={0: stub_xi(specs)})
    assert m["status"] == "complete"
    d = paths.run_dir(rid)
    res = json.loads((d / PR.RESULT).read_text())
    assert res["result"]["primary"]["n"] == 10 and res["counts"]["n_episodes"] == 80
    with np.load(d / PR.STATES) as z:
        assert z["states"].shape == (1, 4, 10, 3 * 16)
    cfg = store.read_manifest(rid)["config"]
    assert cfg["checkpoint"] == ckpt and cfg["pretraining"] == f"{TRAINING}@final"
    assert cfg["design"] == PR.DESIGN and cfg["schedule"] == 2
    assert store.validate(rid).valid


@pytest.mark.usefixtures("repo_contract")
def test_a_probe_refuses_what_it_is_not(monkeypatch):
    _registered_fake_set(10)
    ckpt = _parent()
    model = _stand_in(TRAINING, ckpt)
    monkeypatch.setattr(P, "_git_code", lambda: dict(CLEAN))
    with pytest.raises(PR.ProbeError, match="pre-registered design"):
        PR.probe_run(f"{TRAINING}@final--probe-arenaid-2", schedule=2, protocol_seeds=(0,),
                     n_arenas=10, device="cpu", model=model)
    with pytest.raises(PR.ProbeError, match="names 'arenaid-100'"):
        PR.probe_run(f"smoke--{TRAINING}@final--probe-arenaid-2", schedule=100,
                     device="cpu", model=model)
    with pytest.raises(PR.ProbeError, match="not a probe's"):
        PR.probe_run(f"{TRAINING}@final--10x10--p0", schedule=10, device="cpu", model=model)
    with pytest.raises(P.ProtocolError, match="recorded no"):
        PR.probe_run(f"smoke--{TRAINING}@16M--probe-arenaid-2", schedule=2,
                     protocol_seeds=(0,), n_arenas=10, device="cpu", model=model)


# ---------------------------------------------------------------------------
# The measurement jobs (ictx_jobs)
# ---------------------------------------------------------------------------

def _saved_checkpoint(tmp_path, arm):
    import dataclasses

    from hopfield_nav.evaluation.checkpoint_io import load_agent

    from analysis.paper_memory.tests.test_b14_incontext import EMBED, small_cfg

    cfg = small_cfg(arm)
    torch.manual_seed(0)
    agent = load_agent(cfg, None, EMBED if arm == "xi" else 0, torch.device("cpu"))
    f = tmp_path / f"{arm}.pt"
    torch.save({"agent_state_dict": agent.state_dict(), "config": dataclasses.asdict(cfg)}, f)
    return f


@pytest.mark.usefixtures("repo_contract")
def test_the_g2_job_times_one_protocol_run(tmp_path):
    from analysis.paper_memory import ictx_jobs

    _registered_fake_set(10)
    r = ictx_jobs.g2(str(_saved_checkpoint(tmp_path, "noxi")), stream=STREAM,
                     protocol_seed=0, n_arenas=3, schedule=2, device="cpu")
    assert r["updates"] == 6 and r["env_steps"] > 0
    assert r["forward_rows"] >= r["forward_calls"] > 6
    assert r["hidden"] == 16 and r["layers"] == 3 and r["cudnn_allow_tf32"] is False


@pytest.mark.usefixtures("repo_contract")
def test_a_smoke_parent_records_a_copy_that_a_smoke_probe_reads(tmp_path):
    from analysis.paper_memory import ictx_jobs

    _registered_fake_set(10)
    f = _saved_checkpoint(tmp_path, "noxi")
    tid = "smoke--T4-ictx-gru16-noxi-s42"
    copy = ictx_jobs.smoke_parent(tid, str(f))
    assert store.file_sha256(f) == store.file_sha256(copy)
    m = PR.probe_run(f"{tid}@final--probe-arenaid-1", schedule=1, protocol_seeds=(0,),
                     n_arenas=4, n_lifetimes=3, n_train=2, n_perm=3, device="cpu",
                     pretraining=f"{tid}@final")
    assert m["status"] == "complete"
    assert store.read_manifest(m["run_id"])["config"]["checkpoint"] == copy
    with pytest.raises(SystemExit, match="not a smoke id"):
        ictx_jobs.smoke_parent("T4-ictx-gru16-noxi-s42", str(f))
