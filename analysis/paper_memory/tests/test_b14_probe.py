"""B14: the arena-identity probe (CPU).

The probe's batched lifetimes must play exactly what ``InContextAdapter``
plays through the driver, its classifier must be the pre-registered one, and
a probe run must go through the store. The model is the small in-context
agent of ``test_b14_incontext``.
"""
from __future__ import annotations

import json
import os
import signal

import numpy as np
import pytest
import torch

from analysis.paper_memory import ictx_probe as PR
from analysis.paper_memory import paths, store
from analysis.paper_memory import protocol as P
from analysis.paper_memory.tests.fixtures_b4b5 import (  # noqa: F401 (fixture)
    assert_config_keys_listed, repo_contract)
from analysis.paper_memory.tests.test_b14_incontext import (adapter_for, arenas_for,
                                                            small_model, stub_xi)
from analysis.paper_memory.tests.test_b14_store import (CLEAN, TRAINING, _parent,
                                                        _registered_fake_set, _stand_in)

STREAM = 42


def _set(model, n=3, seed=0, pseed=0):
    arenas = arenas_for(model.cfg, n, seed)
    xi = stub_xi([a.spec for a in arenas]) if model.embed_dim else None
    return PR.ProbeSet(protocol_seed=pseed, arenas=arenas, xi=xi)


def _adapter_lifetime(model, s, lifetime, schedule, last_x=None):
    """One probe lifetime through the driver: InContextAdapter and
    protocol._play, store-allowed episodes keyed as the probe keys them.
    Returns the block-end states, the results and the forward-pass inputs;
    ``last_x`` (a dict) gets each block's last forward-pass input."""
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
            if last_x is not None:
                last_x[b] = xs[-1].reshape(-1).numpy().copy()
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
            "steps": np.ones((S, Lt, K)), "stream": np.array(STREAM)}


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
    assert_config_keys_listed(cfg)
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
        PR.probe_run(f"{TRAINING}@final--probe-arenaid-2-p0", schedule=2,
                     n_arenas=10, device="cpu", model=model)
    with pytest.raises(PR.ProbeError, match="one part per test set"):
        PR.probe_run(f"{TRAINING}@final--probe-arenaid-2", schedule=2, protocol_seeds=(0,),
                     n_arenas=10, device="cpu", model=model)
    with pytest.raises(PR.ProbeError, match="pre-registered design"):
        PR.probe_run(f"{TRAINING}@final--probe-arenaid-2-p8", schedule=2, n_arenas=30,
                     device="cpu", model=model)
    with pytest.raises(PR.ProbeError, match="pre-registered design"):
        PR.probe_run(f"{TRAINING}@final--probe-arenaid-2-p0", schedule=2, n_arenas=30,
                     device="cpu", model=model, primary="recognition")
    with pytest.raises(PR.ProbeError, match="the part of test set 0"):
        PR.probe_run(f"smoke--{TRAINING}@final--probe-arenaid-2-p0", schedule=2,
                     protocol_seeds=(1,), n_arenas=10, device="cpu", model=model)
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


# ---------------------------------------------------------------------------
# Round 2: keys, the split, the stream, the checks, parts and pool, readouts
# ---------------------------------------------------------------------------

def test_probe_lifetimes_key_their_episodes_by_the_lifetime_index(monkeypatch):
    """S3 (mutant E8): trial t of lifetime l in arena a starts at
    testsets.start_cell(stream, p, "store", t, a, EPISODE_BASE + l) and draws
    its actions from episode_rng of the same key, for l = 2."""
    from analysis.paper_memory import testsets

    model = small_model("noxi", "ictx-train", 4)
    s = _set(model, 3, seed=4, pseed=2)
    rngs, cells = [], []
    real_rng, real_cell = P.episode_rng, testsets.start_cell

    def rng_spy(*key):
        rngs.append(tuple(key))
        return real_rng(*key)

    def cell_spy(*key, **kw):
        cells.append(tuple(key))
        return real_cell(*key, **kw)
    monkeypatch.setattr(P, "episode_rng", rng_spy)
    monkeypatch.setattr(testsets, "start_cell", cell_spy)
    PR.run_lifetimes(model, [s], stream=STREAM, schedule=2, n_lifetimes=3,
                     recognition_blocks=())
    trials = PR.lifetime_trials(PR.lifetime_order(STREAM, 2, 2, 3), 2)
    want = [(STREAM, 2, P.PHASE_STORE, t, s.arenas[a].index, PR.EPISODE_BASE + 2)
            for t, (_, a) in enumerate(trials, start=1)]
    assert [k for k in rngs if k[5] == PR.EPISODE_BASE + 2] == want
    assert [k for k in cells if k[5] == PR.EPISODE_BASE + 2] == want
    assert {k[5] for k in rngs} == {PR.EPISODE_BASE + lt for lt in range(3)}


def test_the_classifier_standardises_on_the_training_split_alone(monkeypatch):
    """S4 (mutant E2): standardise gets exactly the training lifetimes' rows
    as its training split and the scored rows as its test split."""
    seen = []
    real = PR.standardise

    def spy(train, test):
        seen.append((np.array(train), np.array(test)))
        return real(train, test)
    monkeypatch.setattr(PR, "standardise", spy)
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20, 3)) + np.repeat(np.arange(4), 5)[:, None]
    y = np.tile(np.arange(5), 4)
    lt = np.repeat(np.arange(4), 5)
    PR.decode(X, y, lt, lt, 5, range(3))
    ((tr, te),) = seen
    assert np.array_equal(tr, X[lt < 3]) and np.array_equal(te, X[lt == 3])


def test_the_states_file_names_its_stream_and_analyse_reads_it(tmp_path, capsys):
    """S5: --analyse takes the stream from the file; a file without one
    needs --stream, and a --stream that disagrees is refused."""
    a = _synthetic(S=1, Lt=4, K=5, D=8)
    f = tmp_path / "s.npz"
    np.savez(f, **a)
    assert PR.main(["--analyse", str(f), "--train-lifetimes", "3",
                    "--permutations", "3"]) == 0
    assert json.loads(capsys.readouterr().out)["stream"] == STREAM
    with pytest.raises(PR.ProbeError, match="not 43"):
        PR.main(["--analyse", str(f), "--train-lifetimes", "3", "--stream", "43"])
    del a["stream"]
    np.savez(f, **a)
    with pytest.raises(PR.ProbeError, match="records no stream"):
        PR.main(["--analyse", str(f), "--train-lifetimes", "3"])
    assert PR.main(["--analyse", str(f), "--train-lifetimes", "3", "--permutations", "3",
                    "--stream", "43"]) == 0
    assert json.loads(capsys.readouterr().out)["stream"] == 43


def _registered_sets(seeds=(0, 1), n=10):
    """Fake test sets for several protocol seeds of stream 42, registered."""
    from analysis.paper_memory import contract
    from analysis.paper_memory.tests.fake_agenthash import fake_specs
    from analysis.paper_memory.tests.fixtures_b4b5 import mint_fake_testset

    contract.install()
    out = {}
    for p in seeds:
        specs = fake_specs(n, p)
        mint_fake_testset(42, "test", p, 30, body=json.dumps({
            "stream": 42, "kind": "test", "protocol_seed": p, "n": n,
            "arenas": [sp.to_json() for sp in specs]}))
        out[p] = specs
    contract.register_testsets(42)
    return out


def _part_kw(model, sets, **kw):
    return dict(dict(schedule=2, n_arenas=10, n_lifetimes=4, n_train=3, n_perm=5,
                     device="cpu", model=model,
                     xi={p: stub_xi(sp) for p, sp in sets.items()}), **kw)


@pytest.mark.usefixtures("repo_contract")
def test_a_probe_checks_the_models_config_scaffold_and_weights(monkeypatch):
    """S8: the model's config must be the parent's recorded one; S1: the xi
    tables' scaffold must be the config's; S7: weights that change during
    the probe end it failed."""
    sets = _registered_sets((0,))
    ckpt = _parent()
    model = _stand_in(TRAINING, ckpt)
    monkeypatch.setattr(P, "_git_code", lambda: dict(CLEAN))
    rid = f"smoke--{TRAINING}@final--probe-arenaid-2-p0"
    other = _stand_in(TRAINING, ckpt)
    other.raw_config = dict(other.raw_config, lr=0.123)
    with pytest.raises(PR.ProbeError, match="config differs.*lr"):
        PR.probe_run(rid, **_part_kw(other, sets))
    bad = stub_xi(sets[0])
    bad.meta["scaffold"] = dict(bad.meta["scaffold"], encoder_gain=1.0)
    with pytest.raises(P.ProtocolError, match="encoder_gain"):
        PR.probe_run(rid, **_part_kw(model, sets, xi={0: bad}))
    assert not (paths.run_dir(rid) / store.MANIFEST).exists()
    real = PR.run_lifetimes

    def nudges(m, *a, **k):
        out = real(m, *a, **k)
        with torch.no_grad():
            next(m.agent.parameters()).view(-1)[0] += 1e-3
        return out
    monkeypatch.setattr(PR, "run_lifetimes", nudges)
    with pytest.raises(P.FingerprintChanged, match="the probe's end"):
        PR.probe_run(rid, **_part_kw(model, sets))
    m = store.read_manifest(rid)
    assert m["status"] == "failed" and "FingerprintChanged" in m["reason"]
    assert not (paths.run_dir(rid) / PR.STATES).exists()


@pytest.mark.usefixtures("repo_contract")
def test_a_sigterm_ends_a_probe_killed_with_cause_signal(monkeypatch):
    """G3: a probe installs protocol.execute's SIGTERM handler, so a
    preemption ends it killed with a recorded cause and exit 143."""
    sets = _registered_sets((0,))
    ckpt = _parent()
    model = _stand_in(TRAINING, ckpt)
    monkeypatch.setattr(P, "_git_code", lambda: dict(CLEAN))

    def term(*a, **k):
        os.kill(os.getpid(), signal.SIGTERM)
        raise AssertionError("SIGTERM did not interrupt the run")
    monkeypatch.setattr(PR, "run_lifetimes", term)

    def no_handler(signum, frame):
        raise RuntimeError("the probe installed no SIGTERM handler")
    guard = signal.signal(signal.SIGTERM, no_handler)
    try:
        rid = f"smoke--{TRAINING}@final--probe-arenaid-2-p0"
        with pytest.raises(SystemExit) as e:
            PR.probe_run(rid, **_part_kw(model, sets))
        assert e.value.code == 143
        assert signal.getsignal(signal.SIGTERM) is no_handler      # restored
    finally:
        signal.signal(signal.SIGTERM, guard)
    m = store.read_manifest(rid)
    assert m["status"] == "killed" and store.end_cause(m) == "signal"


@pytest.mark.usefixtures("repo_contract")
def test_parts_pool_into_one_probe_and_the_pool_checks_them(monkeypatch):
    """G3: one part per test set, then pool_run: the pooled states are the
    parts' concatenated (rec_meta's set column renumbered), the pooled
    analysis is analyse() of them, and a missing, unfinished or different
    part is refused before anything is planned."""
    sets = _registered_sets((0, 1))
    ckpt = _parent()
    model = _stand_in(TRAINING, ckpt)
    monkeypatch.setattr(P, "_git_code", lambda: dict(CLEAN))
    pool = f"smoke--{TRAINING}@final--probe-arenaid-2"
    for p in (0, 1):
        assert PR.probe_run(PR.part_id(pool, p), **_part_kw(model, sets))["status"] == \
            "complete"
    with pytest.raises(PR.ProbeError, match="-p2 is not in the store"):
        PR.pool_run(pool, protocol_seeds=(0, 1, 2))
    with pytest.raises(PR.ProbeError, match="is a part"):
        PR.pool_run(PR.part_id(pool, 0), protocol_seeds=(0,))
    with pytest.raises(PR.ProbeError, match="covers all of"):
        PR.pool_run(f"{TRAINING}@final--probe-arenaid-2", protocol_seeds=(0, 1))
    assert not (paths.run_dir(pool) / store.MANIFEST).exists()
    m = PR.pool_run(pool, protocol_seeds=(0, 1))
    assert m["status"] == "complete" and store.validate(pool).valid
    d = paths.run_dir(pool)
    with np.load(d / PR.STATES) as z:
        pooled = {k: z[k] for k in z.files}
    parts = []
    for p in (0, 1):
        with np.load(paths.run_dir(PR.part_id(pool, p)) / PR.STATES) as z:
            parts.append({k: z[k] for k in z.files})
    assert pooled["protocol_seeds"].tolist() == [0, 1] and int(pooled["stream"]) == 42
    for k in ("states", "labels", "blockend_control", "rec_states"):
        assert np.array_equal(pooled[k], np.concatenate([a[k] for a in parts])), k
    n0 = len(parts[0]["rec_meta"])
    assert (pooled["rec_meta"][:n0, 0] == 0).all() and (pooled["rec_meta"][n0:, 0] == 1).all()
    assert np.array_equal(pooled["rec_meta"][n0:, 1:], parts[1]["rec_meta"][:, 1:])
    res = json.loads((d / PR.RESULT).read_text())
    want = PR.analyse(pooled, n_train=3, n_perm=5)
    assert res["result"]["n_sets"] == 2 and res["result"]["primary"]["n"] == 2 * 10
    assert res["result"]["primary"]["acc"] == want["primary"]["acc"]
    assert res["result"]["primary"]["null_q99"] == want["primary"]["null_q99"]
    cfg = store.read_manifest(pool)["config"]
    assert_config_keys_listed(cfg)
    assert cfg["pooled"] is True and cfg["protocol_seeds"] == [0, 1]
    assert set(cfg["parts"]) == {PR.part_id(pool, 0), PR.part_id(pool, 1)}
    assert set(cfg["testset_hashes"]) == {"0", "1"}
    # parts that differ in design do not pool
    pool3 = f"smoke--{TRAINING}@final--probe-arenaid-3"
    PR.probe_run(PR.part_id(pool3, 0), **_part_kw(model, sets, schedule=3))
    PR.probe_run(PR.part_id(pool3, 1), **_part_kw(model, sets, schedule=3, n_lifetimes=5))
    with pytest.raises(PR.ProbeError, match="lifetimes_per_set"):
        PR.pool_run(pool3, protocol_seeds=(0, 1))
    assert not (paths.run_dir(pool3) / store.MANIFEST).exists()


def test_pool_arrays_renumbers_sets_and_refuses_mismatches():
    a = _synthetic(S=1, Lt=2, K=3, D=4)
    b = _synthetic(S=1, Lt=2, K=3, D=4, seed=1)
    b["protocol_seeds"] = np.array([5])
    for x in (a, b):
        x["rec_meta"] = np.array([[0, 0, 1, 2], [0, 1, 1, 0]])
        x["rec_states"] = np.zeros((2, 1, 4), dtype=np.float32)
        x["rec_early"] = np.zeros((2, 1), dtype=bool)
        x["rec_passes"] = np.array([1])
    out = PR.pool_arrays([a, b])
    assert out["rec_meta"][:, 0].tolist() == [0, 0, 1, 1]
    assert out["protocol_seeds"].tolist() == [0, 5]
    with pytest.raises(PR.ProbeError, match="same test set"):
        PR.pool_arrays([a, a])
    c = dict(b, rec_passes=np.array([2]))
    with pytest.raises(PR.ProbeError, match="differ in rec_passes"):
        PR.pool_arrays([a, c])
    d = dict(b, stream=np.array(43))
    with pytest.raises(PR.ProbeError, match="differ in stream"):
        PR.pool_arrays([a, d])


def test_the_probe_keeps_each_readouts_input_and_its_zero_state_control():
    """G2: the block-end input is the block's last forward-pass input (the
    adapter's, bit for bit), a revisit's input is its first pass's (one pass
    from the block-end state on it gives the pass-1 state), and each control
    is one pass from the zero state on that input."""
    model = small_model("xi", "ictx-train", 1)
    s = _set(model, 3, seed=1)
    last_x = {}
    # lifetime 5: its order brings the arenas in as the adapter accepts them
    want, _, _ = _adapter_lifetime(model, s, 5, 2, last_x=last_x)
    out = PR.play_rows(model, [_probe_lifetime(model, s, 5, 2)], [P.Keys(STREAM, 0)],
                       [s.xi], keep_inputs=True)
    for b in range(3):
        assert np.array_equal(out["states"][("b", b)], want[b])
        assert np.array_equal(out["inputs"][("b", b)], last_x[b])
    a = PR.run_lifetimes(model, [s], stream=STREAM, schedule=2, n_lifetimes=1,
                         recognition_blocks=(1, 2), recognition_passes=(1, 2))
    one = PR.play_rows(model, [_probe_lifetime(model, s, 0, 2)], [P.Keys(STREAM, 0)],
                       [s.xi], keep_inputs=True)
    for b in range(3):
        assert np.array_equal(a["states"][0, 0, b], one["states"][("b", b)])
        assert np.array_equal(a["blockend_inputs"][0, 0, b], one["inputs"][("b", b)])
    L, Hd = 3, 16

    def one_pass(x, h):
        with torch.no_grad():
            return model.agent(torch.from_numpy(x).view(1, 1, -1), h)[3].reshape(-1).numpy()
    zero = torch.zeros(L, 1, Hd)
    for b in range(3):
        np.testing.assert_allclose(a["blockend_control"][0, 0, b],
                                   one_pass(a["blockend_inputs"][0, 0, b], zero), atol=1e-6)
    m = a["rec_meta"]
    assert len(m) == 2 + 3 and a["rec_inputs"].shape[0] == len(m)
    for i, (_, lt, b, _) in enumerate(m):
        h0 = torch.from_numpy(a["states"][0, lt, b]).view(L, 1, Hd)
        np.testing.assert_allclose(a["rec_states"][i, 0], one_pass(a["rec_inputs"][i], h0),
                                   atol=1e-5)
        np.testing.assert_allclose(a["rec_control"][i], one_pass(a["rec_inputs"][i], zero),
                                   atol=1e-6)


def _with_recognition(a, *, echo: bool, seed: int = 1, blocks=(9, 29)):
    """Recognition states for ``_synthetic``'s arrays at ``blocks``: each the
    prototype of the episode's arena (recognition) or of the block-end arena
    (an echo, which says nothing of the revisited arena), plus noise."""
    S, Lt, K, D = a["states"].shape
    rng = np.random.default_rng(seed)
    proto = rng.normal(size=(S, K, D)) * 3
    meta, rs = [], []
    for si in range(S):
        for lt in range(Lt):
            for b in blocks:
                end = int(a["orders"][si, lt, b])
                for j in range(b + 1):
                    arena = int(a["orders"][si, lt, j])
                    meta.append((si, lt, b, arena))
                    rs.append([proto[si, end if echo else arena] + rng.normal(size=D)])
    a = dict(a, rec_meta=np.array(meta), rec_states=np.array(rs, dtype=np.float32),
             rec_early=np.zeros((len(meta), 1), dtype=bool), rec_passes=np.array([1]))
    return a


def test_recognition_chance_includes_the_echo_of_the_block_end_arena():
    """G2 (a): at blocks 9 and 29 of 30 arenas the chance is 1/10 and 1/30
    per episode, 0.05 pooled; a pure echo of the block-end arena scores that
    chance, is mostly the block-end arena, and is not decodable; a state
    that names the revisited arena is."""
    a = _synthetic(S=1, Lt=24, K=30, D=40)
    echo = PR.analyse(_with_recognition(a, echo=True), n_perm=20)["recognition"]["pass1"]
    assert echo["chance_echo"] == pytest.approx(0.05)
    n = 8 * 40
    pc = np.array([0.1] * 80 + [1 / 30] * 240)
    assert echo["chance_echo_se"] == pytest.approx(np.sqrt((pc * (1 - pc)).sum()) / n)
    assert echo["chance_echo_q99"] == pytest.approx(0.05 + PR.Z99 * echo["chance_echo_se"])
    assert echo["n"] == n and echo["n_revisits"] == 8 * (9 + 29)
    assert echo["acc"] < echo["chance_echo_q99"] and not echo["decodable"]
    assert echo["acc_revisits"] < 0.2
    real = PR.analyse(_with_recognition(a, echo=False), n_perm=20)["recognition"]["pass1"]
    assert real["acc"] > 0.9 and real["decodable"] and real["acc_revisits"] > 0.9
    # a state that names the revisited arena predicts the block-end arena only
    # in the episode that revisits it: 1/(b+1) of them
    assert real["echo_rate"] == pytest.approx(0.05, abs=0.01)


def test_recognition_needs_the_echo_bound_as_well_as_the_null(monkeypatch):
    """G2 (a): an accuracy above the null's 99th percentile but under the echo
    chance's 99% bound is not decodable; the block-end rule is the null's."""
    real = PR._pooled

    def above_the_null(per_set, K):
        out = real(per_set, K)
        if "decodable" in out:
            out.update(decodable=True, acc=0.055)
        return out
    monkeypatch.setattr(PR, "_pooled", above_the_null)
    r = PR.analyse(_with_recognition(_synthetic(S=1, Lt=24, K=30, D=40), echo=False),
                   n_perm=5)
    rec = r["recognition"]["pass1"]
    assert rec["acc"] == 0.055 < rec["chance_echo_q99"] and not rec["decodable"]
    assert r["readouts"]["blockend"]["decodable"]


def test_the_gain_test_is_a_paired_sign_flip_over_scored_lifetimes():
    """G2 (b): the state's accuracy minus the control's per scored lifetime,
    its mean, and a one-sided sign-flip p over GAIN_FLIPS seeded flips."""
    a = _synthetic(S=2, Lt=24, K=30, D=40)
    rng = np.random.default_rng(5)
    a["blockend_inputs"] = a["states"].copy()
    a["blockend_control"] = a["states"].copy()               # the input names the arena
    same = PR.analyse(a, n_perm=5)["readouts"]["blockend"]["gain_over_control"]
    assert same["gain"] == 0.0 and same["p_sign_flip"] == 1.0 and not same["significant"]
    assert same["n_lifetimes"] == 2 * 8 and same["input_only_acc"] > 0.9
    a["blockend_control"] = rng.normal(size=a["states"].shape).astype(np.float32)
    g = PR.analyse(a, n_perm=5)["readouts"]["blockend"]["gain_over_control"]
    assert g["gain"] > 0.8 and g["significant"]
    assert g["p_sign_flip"] == pytest.approx(1 / (1 + PR.GAIN_FLIPS) * (1 + 0), abs=2e-4)
    assert g["state_acc"] - g["control_acc"] == pytest.approx(g["gain"])
    # the test by hand
    ident = [PR.decode(a["states"][si].reshape(-1, 40), a["labels"][si].reshape(-1),
                       np.repeat(np.arange(24), 30), np.repeat(np.arange(24), 30), 30,
                       range(16)) for si in range(2)]
    ctrl = [PR.decode(a["blockend_control"][si].reshape(-1, 40), a["labels"][si].reshape(-1),
                      np.repeat(np.arange(24), 30), np.repeat(np.arange(24), 30), 30,
                      range(16)) for si in range(2)]
    d = np.array([ident[si]["per_lifetime"][lt] - ctrl[si]["per_lifetime"][lt]
                  for si in range(2) for lt in range(16, 24)])
    assert g["gain"] == pytest.approx(d.mean())
    assert g["gain_se"] == pytest.approx(d.std(ddof=1) / np.sqrt(16))


def test_the_primary_readout_and_its_test_are_switchable():
    """G2: both readouts are always reported; ``primary`` picks the one whose
    verdict counts and ``gain_test_on`` adds design (b) to it. The default
    is round 1's: the block-end readout, decodable, no gain test."""
    assert (PR.PRIMARY_READOUT, PR.PRIMARY_GAIN_TEST) == ("blockend", False)
    a = _with_recognition(_synthetic(S=1, Lt=24, K=30, D=40), echo=False)
    a["blockend_inputs"] = a["states"].copy()
    a["blockend_control"] = a["states"].copy()
    m = a["rec_meta"]
    a["rec_inputs"] = a["rec_states"][:, 0].copy()
    a["rec_control"] = a["rec_states"][:, 0].copy()
    r = PR.analyse(a, n_perm=10)
    assert set(r["readouts"]) == {"blockend", "recognition"}
    assert r["primary_readout"] == "blockend" and r["primary"]["verdict"] is True
    assert r["primary"]["acc"] == r["readouts"]["blockend"]["acc"]
    b = PR.analyse(a, n_perm=10, gain_test_on=True)
    assert b["primary"]["verdict"] is False                  # no gain over the input
    c = PR.analyse(a, n_perm=10, primary="recognition")
    assert c["primary"]["readout_pass"] == 1 and c["primary"]["verdict"] is True
    assert c["primary"]["chance_echo"] == pytest.approx(0.05)
    assert len(m) == 24 * 40
    d = PR.analyse(a, n_perm=10, primary="recognition", gain_test_on=True)
    assert d["primary"]["verdict"] is False
    with pytest.raises(PR.ProbeError, match="primary readout"):
        PR.analyse(a, primary="nonsense")


@pytest.mark.usefixtures("repo_contract")
def test_a_smoke_parent_whose_checkpoint_names_another_save_dir_runs_protocol_runs(
        tmp_path):
    """S8: smoke_parent records the copied checkpoint's derived fields as a
    first link would, so ictx_run accepts the checkpoint's own save_dir."""
    from analysis.paper_memory import ictx_jobs
    from analysis.paper_memory import incontext_adapter as IC

    _registered_fake_set(10)
    f = _saved_checkpoint(tmp_path, "noxi")
    tid = "smoke--T4-ictx-gru16-noxi-s42"
    ictx_jobs.smoke_parent(tid, str(f))
    m = store.read_manifest(tid)
    ck = torch.load(f, map_location="cpu", weights_only=False)
    assert ck["config"]["save_dir"] != m["config"]["save_dir"]
    assert m["derived"] == {k: store._flatten(ck["config"]).get(k)
                            for k in store.DERIVED_FIELDS}
    rid = f"{tid}@final--3x2--p0"
    out = IC.ictx_run(rid, pretraining=f"{tid}@final", stream=42, protocol_seed=0,
                      n_arenas=3, episodes=2, driver_args=["--device", "cpu"])
    assert out["status"] == "complete" and store.validate(rid).valid



# ---------------------------------------------------------------------------
# Round 3: the rules the reviewer's surviving mutants found untested, the
# pool's commit, a stale pool, the recognition gain on revisits, part labels
# ---------------------------------------------------------------------------

def test_the_gain_p_is_one_sided():
    """R13: a state worse than its control has p near 1, not significant; a
    two-sided p would call a large negative gain significant."""
    rng = np.random.default_rng(0)
    lts = range(16, 24)
    worse = [{"per_lifetime": {lt: float(rng.uniform(0.1, 0.3)) for lt in lts},
              "acc": 0.2, "n": 8} for _ in range(8)]
    better = [{"per_lifetime": {lt: float(rng.uniform(0.7, 0.9)) for lt in lts},
               "acc": 0.8, "n": 8} for _ in range(8)]
    neg = PR.gain_test(worse, better, readout="blockend", stream=STREAM)
    assert neg["gain"] < -0.4 and neg["p_sign_flip"] == 1.0 and not neg["significant"]
    pos = PR.gain_test(better, worse, readout="blockend", stream=STREAM)
    assert pos["p_sign_flip"] == pytest.approx(1 / (1 + PR.GAIN_FLIPS)) and pos["significant"]


def test_the_recognition_null_shuffles_within_each_lifetime_and_block(monkeypatch):
    """R28: recognition's permutation null shuffles labels within a training
    lifetime and block (group lifetime * 1000 + block), as registered; the
    block-end null within a lifetime."""
    a = _with_recognition(_synthetic(S=1, Lt=6, K=30, D=8), echo=False)
    real = PR.decode
    groups = {}

    def spy(X, y, lifetime, group, *args, **kw):
        tag = (kw.get("perm_seed") or ("",))[0]
        if kw.get("n_perm"):
            groups[tag] = (np.array(lifetime), np.array(group))
        return real(X, y, lifetime, group, *args, **kw)
    monkeypatch.setattr(PR, "decode", spy)
    PR.analyse(a, n_train=4, n_perm=2)
    meta = a["rec_meta"]
    lt, grp = groups["rec"]
    assert np.array_equal(lt, meta[:, 1])
    assert np.array_equal(grp, meta[:, 1] * 1000 + meta[:, 2])
    lt, grp = groups["ident"]
    assert np.array_equal(grp, lt)


def test_the_recognition_gain_counts_revisits_only():
    """Round 3 item 6: the recognition gain leaves out the echo episodes
    (the block-end arena), as acc_revisits does. A control that matches the
    state on every revisit and fails only on the scored echo episodes has a
    gain of exactly 0; counted over every episode it would be positive."""
    a = _with_recognition(_synthetic(S=1, Lt=24, K=30, D=40), echo=False)
    meta = a["rec_meta"]
    a["blockend_inputs"] = a["states"].copy()
    a["blockend_control"] = a["states"].copy()
    a["rec_inputs"] = a["rec_states"][:, 0].copy()
    ctrl = a["rec_states"][:, 0].copy()
    end = a["orders"][meta[:, 0], meta[:, 1], meta[:, 2]]
    echo_scored = (end == meta[:, 3]) & (meta[:, 1] >= PR.N_TRAIN)
    assert echo_scored.sum() == 8 * 2
    ctrl[echo_scored] = np.random.default_rng(9).normal(size=ctrl[echo_scored].shape) * 50
    a["rec_control"] = ctrl
    r = PR.analyse(a, n_perm=5)["readouts"]["recognition"]
    g = r["gain_over_control"]
    assert g["episodes"] == "revisits" and g["n_lifetimes"] == 8
    assert g["gain"] == 0.0 and not g["significant"]
    assert g["state_acc"] == pytest.approx(r["acc_revisits"])


def _paper_design(monkeypatch, seeds=(0, 1)):
    """The pre-registered design shrunk to the small model's: a paper part
    then runs at ``_part_kw``'s 10 arenas, 4 lifetimes, 3 to train."""
    monkeypatch.setattr(PR, "TEST_SEEDS", tuple(seeds))
    monkeypatch.setattr(PR, "TEST_N_ARENAS", 10)
    monkeypatch.setattr(PR, "N_LIFETIMES", 4)
    monkeypatch.setattr(PR, "N_TRAIN", 3)
    monkeypatch.setattr(PR, "N_PERMUTATIONS", 5)


def _code(monkeypatch, sha):
    monkeypatch.setattr(P, "_git_code", lambda: dict(CLEAN, sha=sha))


def _writable(f):
    for p in (f.parent, f):
        os.chmod(p, os.stat(p).st_mode | 0o200)


@pytest.mark.usefixtures("repo_contract")
def test_a_paper_pool_needs_its_parts_commit_and_goes_stale_when_a_part_changes(
        monkeypatch):
    """R16: paper parts from different commits do not pool. Item 4: a paper
    pool runs from its parts' own commit. Item 5: pool_problems compares the
    pool's recorded states sha256 with the parts' current files. Item 8: a
    part's probe.json is a part analysis with a part_verdict; the pool's
    holds the verdict."""
    sets = _registered_sets((0, 1))
    ckpt = _parent()
    model = _stand_in(TRAINING, ckpt)
    _paper_design(monkeypatch)
    mixed = f"{TRAINING}@final--probe-arenaid-2"
    for p, sha in ((0, "a" * 16), (1, "b" * 16)):
        _code(monkeypatch, sha)
        assert PR.probe_run(PR.part_id(mixed, p), **_part_kw(model, sets))["status"] == \
            "complete"
    with pytest.raises(PR.ProbeError, match="different or unclean commits"):
        PR.pool_run(mixed)
    assert not (paths.run_dir(mixed) / store.MANIFEST).exists()

    pool = f"{TRAINING}@final--probe-arenaid-3"
    _code(monkeypatch, "c" * 16)
    for p in (0, 1):
        PR.probe_run(PR.part_id(pool, p), **_part_kw(model, sets, schedule=3))
    part = json.loads((paths.run_dir(PR.part_id(pool, 0)) / PR.RESULT).read_text())
    assert part["analysis"].startswith("part analysis of test set 0") and pool in \
        part["analysis"]
    assert "verdict" not in part["result"]["primary"]
    assert isinstance(part["result"]["primary"]["part_verdict"], bool)
    _code(monkeypatch, "d" * 16)
    with pytest.raises(PR.ProbeError,
                       match="runs from its parts' commit c{16}, not d{16}") as e:
        PR.pool_run(pool)
    # round 4, N3: the refusal says where to run the pool from
    assert f"commit {'c' * 16}, snapshot {CLEAN['snapshot']}" in str(e.value)
    assert "scripts/snapshot_code.sh" in str(e.value)
    assert not (paths.run_dir(pool) / store.MANIFEST).exists()
    _code(monkeypatch, "c" * 16)
    assert PR.pool_run(pool)["status"] == "complete"
    res = json.loads((paths.run_dir(pool) / PR.RESULT).read_text())
    assert res["analysis"] == "pool of every part: the pre-registered statistic"
    assert isinstance(res["result"]["primary"]["verdict"], bool)
    assert PR.pool_problems(pool) == []
    assert PR.main(["--check-pool", "--run-id", pool]) == 0
    v = store.validate(pool, write=False)
    assert v.valid, v.problems
    # a part rerun after the pool rewrites its states: the pool is stale
    f = paths.run_dir(PR.part_id(pool, 1)) / PR.STATES
    _writable(f)
    with np.load(f) as z:
        arrays = {k: z[k] for k in z.files}
    arrays["states"] = arrays["states"] + 1
    np.savez(f.with_suffix(".tmp.npz"), **arrays)
    os.replace(f.with_suffix(".tmp.npz"), f)
    problems = PR.pool_problems(pool)
    assert len(problems) == 1 and PR.part_id(pool, 1) in problems[0]
    assert "stale" in problems[0]
    assert PR.main(["--check-pool", "--run-id", pool]) == 1
    # B4/B5 round 16 item 2: store.validate calls pool_problems for a pool.
    v = store.validate(pool, write=False)
    assert not v.valid and problems[0] in v.problems, v.problems
    assert PR.pool_problems(PR.part_id(pool, 0)) == []        # not a pool
    # a part planned again for a rerun is named too
    mf = paths.run_dir(PR.part_id(pool, 0)) / store.MANIFEST
    _writable(mf)
    m0 = json.loads(mf.read_text())
    m0["status"] = "planned"
    mf.write_text(json.dumps(m0))
    problems = PR.pool_problems(pool)
    assert len(problems) == 2 and f"{PR.part_id(pool, 0)} is planned, not complete" in \
        problems[0]


@pytest.mark.usefixtures("repo_contract")
def test_a_pool_refuses_unfinished_parts_old_versions_and_states_that_change(monkeypatch):
    """R17: a part that is not complete does not pool. R27: nor a part of
    another probe version. R23: a part's states that change after the pool
    recorded their sha256 end the pool failed before it analyses them."""
    sets = _registered_sets((0, 1))
    ckpt = _parent()
    model = _stand_in(TRAINING, ckpt)
    monkeypatch.setattr(P, "_git_code", lambda: dict(CLEAN))
    unfinished = f"smoke--{TRAINING}@final--probe-arenaid-2"
    PR.probe_run(PR.part_id(unfinished, 0), **_part_kw(model, sets))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(PR, "run_lifetimes", lambda *a, **k: (_ for _ in ()).throw(
            RuntimeError("a part that fails")))
        with pytest.raises(RuntimeError, match="a part that fails"):
            PR.probe_run(PR.part_id(unfinished, 1), **_part_kw(model, sets))
    assert store.read_manifest(PR.part_id(unfinished, 1))["status"] == "failed"
    with pytest.raises(PR.ProbeError, match="-p1 is failed, not complete"):
        PR.pool_run(unfinished, protocol_seeds=(0, 1))

    old = f"smoke--{TRAINING}@final--probe-arenaid-3"
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(PR, "PROBE_VERSION", PR.PROBE_VERSION - 1)
        for p in (0, 1):
            PR.probe_run(PR.part_id(old, p), **_part_kw(model, sets, schedule=3))
    with pytest.raises(PR.ProbeError, match=f"probe version {PR.PROBE_VERSION - 1}, not "
                                            f"{PR.PROBE_VERSION}"):
        PR.pool_run(old, protocol_seeds=(0, 1))
    assert not (paths.run_dir(old) / store.MANIFEST).exists()

    moving = f"smoke--{TRAINING}@final--probe-arenaid-4"
    for p in (0, 1):
        PR.probe_run(PR.part_id(moving, p), **_part_kw(model, sets, schedule=4))
    f = paths.run_dir(PR.part_id(moving, 1)) / PR.STATES
    real_plan = store.plan_run

    def plan_then_rewrite(run_id, *a, **k):
        out = real_plan(run_id, *a, **k)
        if run_id == moving:
            _writable(f)
            with np.load(f) as z:
                arrays = {k2: z[k2] for k2 in z.files}
            arrays["states"] = arrays["states"] * 2
            np.savez(f.with_suffix(".tmp.npz"), **arrays)
            os.replace(f.with_suffix(".tmp.npz"), f)
        return out
    monkeypatch.setattr(store, "plan_run", plan_then_rewrite)
    with pytest.raises(PR.ProbeError, match="changed while the pool read it"):
        PR.pool_run(moving, protocol_seeds=(0, 1))
    m = store.read_manifest(moving)
    assert m["status"] == "failed" and not (paths.run_dir(moving) / PR.STATES).exists()


def test_the_recorded_design_says_the_recognition_gain_counts_revisits():
    """Round 4, N1: DESIGN, which every probe records in its config, says
    what the notes and PROBE_VERSION 3 say about the recognition gain."""
    assert PR.PROBE_VERSION == 3
    g = PR.DESIGN["gain_test"]
    assert "revisits only" in g and "outside the block-end arena" in g


def test_the_pool_help_says_where_to_run_the_pool_from():
    """Round 4, N3: --pool's help names the parts' code snapshot and how to
    make one at their commit."""
    text = " ".join(PR.build_parser().format_help().split())
    assert "code snapshot of the parts' commit" in text
    assert "scripts/snapshot_code.sh" in text
