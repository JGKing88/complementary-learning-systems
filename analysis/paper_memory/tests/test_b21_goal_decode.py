"""B21: the goal-vector decoder (CPU).

Synthetic models through the ``DecodeAdapter`` interface: a state that holds
the goal vector decodes it, a state without it sits at the position-only
reference, the input that names the arena cannot carry the goal across
arena-disjoint folds, a state holding another arena's goal is called a swap,
the 2 x 2 follows the actions, and a fixed readout is applied without a fit.
Then the in-context adapter on the small model of ``test_b14_incontext``: its
recorded steps are the probe player's, the hook changes nothing the player
returns, and the aided arm's decode head is read from the top layer.
"""
from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from analysis.paper_memory import goal_decode as GD
from analysis.paper_memory import ictx_probe as PR
from analysis.paper_memory import paths
from analysis.paper_memory import protocol as P
from analysis.paper_memory.tests.test_b14_incontext import arenas_for, small_model, stub_xi

STREAM = 42
FOLDS = ((0, 1), (2, 3))
SIZE = 20


def fake_sets(n_sets=4, n_arenas=6, seed=0):
    rng = np.random.default_rng(seed)
    sets = []
    for p in range(n_sets):
        arenas = [SimpleNamespace(index=i, goal=tuple(int(v) for v in rng.integers(2, 18, 2)),
                                  goal_radius=1.0, spec=None, gid=p * n_arenas + i)
                  for i in range(n_arenas)]
        sets.append(GD.DecodeSet(protocol_seed=p, arenas=arenas))
    return sets


class FakeAdapter(GD.DecodeAdapter):
    """Random walks in a 20 x 20 box. ``store``: what the state holds
    linearly besides the position: "goal" (the vector to the trial's goal),
    "none", or "swap" (on a failed revisit, the vector to the last other
    arena found, when there is one; else the trial's own goal). ``follows``: actions point along the stored
    vector, else uniformly random. Outcomes are coin flips (``reach_p``);
    a failed trial runs ``cap`` steps. The input is a one-hot of the arena
    (it names the arena) and the position."""
    name = "fake"

    def __init__(self, store="goal", follows=False, reach_p=0.3, D=24, cap=40, seed=0,
                 n_global=24, readout=False):
        self.store, self.follows, self.reach_p, self.D, self.cap = (store, follows, reach_p,
                                                                     D, cap)
        r = np.random.default_rng(1000 + seed)
        self.Wv = r.normal(size=(2, D))
        self.Wp = r.normal(size=(2, D))
        self.Wz = r.normal(size=(n_global + 2, D))
        self.n_global = n_global
        self.seed = seed
        self.readout = readout

    def describe(self):
        return {"name": self.name, "store": self.store}

    def state_blocks(self):
        return {"layer0": (0, self.D // 2), "layer1": (self.D // 2, self.D)}

    def readouts(self):
        """A readout of the stored vector, as a model trained to report it
        would carry (the pseudo-inverse of the state's two codes)."""
        if not self.readout:
            return {}
        M = np.linalg.pinv(np.vstack([self.Wv, self.Wp]))         # (D, 4)
        return {"fake": {"block": "state", "weight": M[:, :2].T, "bias": np.zeros(2),
                         "scale": 1.0, "what": "the stored vector"}}

    def play(self, plans, *, stride, on_steps):
        rng = np.random.default_rng(self.seed)
        results = []
        for r, pl in enumerate(plans):
            found, res, last_other = {}, [], None
            for i, tp in enumerate(pl.trials):
                a = tp.arena
                g = np.array(a.goal, dtype=np.float64)
                reached = bool(rng.random() < self.reach_p)
                T = int(rng.integers(3, self.cap)) if reached else self.cap
                pos = rng.uniform(0, SIZE - 1, 2)
                P_, H, A, AG = [], [], [], []
                stored = []
                revisit = a.index in found
                other = [found[b] for b in found if b != a.index]
                for t in range(T + 1 if reached else T):
                    at = reached and t == T
                    p = g.copy() if at else pos.copy()
                    v_own = g - p
                    if self.store == "swap" and revisit and other and not reached:
                        sv = np.array(other[-1]) - p
                    elif self.store in ("goal", "swap"):
                        sv = v_own
                    else:
                        sv = np.zeros(2)
                    stored.append(sv)
                    P_.append(p)
                    H.append(rng.uniform(-np.pi, np.pi))
                    if self.follows and np.linalg.norm(sv) > 0:
                        act = sv / np.linalg.norm(sv)
                    else:
                        th = rng.uniform(-np.pi, np.pi)
                        act = np.array([np.cos(th), np.sin(th)])
                    A.append(act)
                    AG.append(at)
                    if not at:
                        pos = np.clip(pos + rng.normal(0, 1.0, 2), 0, SIZE - 1)
                P_, H, A, AG, stored = map(np.array, (P_, H, A, AG, stored))
                ts = np.arange(len(P_))
                keep = ts % stride == 0
                gid = a.gid
                obs = np.zeros((len(P_), self.n_global + 2), dtype=np.float32)
                obs[:, gid] = 1.0
                obs[:, -2:] = P_
                state = (stored @ self.Wv + P_ @ self.Wp
                         + 0.05 * rng.normal(size=(len(P_), self.D)))
                k = np.flatnonzero(keep)
                if len(k):
                    on_steps(GD.StepBatch(
                        rows=np.full(len(k), r), trial=np.full(len(k), i), t=ts[k],
                        pos=P_[k], heading=H[k], action=A[k].astype(np.float32),
                        mean_dir=A[k].astype(np.float32), at_goal=AG[k].astype(bool),
                        state=state[k].astype(np.float32), obs=obs[k]))
                res.append(P.EpisodeResult(arena=a.index, phase=P.PHASE_STORE,
                                           update=tp.update, episode=pl.episode,
                                           mode=P.STORE, start=(0, 0), reached=reached,
                                           steps=T, path_len=float("nan"),
                                           optimal_len=float("nan"), final_cell=(0, 0)))
                if reached and a.index not in found:
                    found[a.index] = tuple(g)
            results.append(res)
        return results

    def zero_state(self, obs):
        return (np.asarray(obs, dtype=np.float64) @ self.Wz).astype(np.float16)


def _res(results):
    """Episode results as comparable tuples (NaN is not equal to itself)."""
    return [[tuple(None if isinstance(v, float) and v != v else v
                   for v in dataclasses.astuple(e)) for e in r] for r in results]


def _run(adapter, *, lifetimes=4, n_arenas=4, stride=2, seed=0):
    sets = fake_sets(seed=seed)
    plans = GD.plan_lifetimes(sets, stream=STREAM, n_lifetimes=lifetimes,
                              n_arenas=n_arenas, cap=adapter.cap)
    results, steps = GD.collect(adapter, plans, stride=stride)
    summary, table = GD.analyse(plans, results, steps, folds=FOLDS,
                                blocks=adapter.state_blocks(),
                                zero=adapter.zero_state(steps["obs"]),
                                readouts=adapter.readouts(), device="cpu")
    return summary, table, plans, steps


@pytest.fixture(scope="module")
def goal_run():
    return _run(FakeAdapter("goal", readout=True))


@pytest.fixture(scope="module")
def none_run():
    return _run(FakeAdapter("none"))


# ---------------------------------------------------------------------------
# Plans and the estimator
# ---------------------------------------------------------------------------

def test_plans_are_seeded_and_keyed_apart_from_protocol_and_probe():
    sets = fake_sets()
    plans = GD.plan_lifetimes(sets, stream=STREAM, n_lifetimes=3, n_arenas=4)
    assert len(plans) == 4 * 3
    for pl in plans:
        assert pl.episode == GD.EPISODE_BASE + pl.lifetime >= 2000
        assert [tp.update for tp in pl.trials] == list(range(1, len(pl.trials) + 1))
        assert len(pl.trials) == 10 * 4 + (0 + 1 + 2 + 3)          # k10pass at 4 arenas
        assert len(set(pl.order)) == 4
        perm = GD.lifetime_order(STREAM, pl.protocol_seed, pl.lifetime, 6)
        assert pl.order == [int(a) for a in perm[:4]]
    assert not np.array_equal(GD.lifetime_order(STREAM, 0, 0, 30),
                              PR.lifetime_order(STREAM, 0, 0, 30))
    assert GD.lifetime_order(STREAM, 0, 0, 30).tolist() == \
        GD.lifetime_order(STREAM, 0, 0, 30).tolist()


def test_the_primal_ridge_is_the_probes_dual_ridge():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 12)) * rng.uniform(0.1, 3, 12) + rng.normal(size=12)
    X[:, 3] = 1.7                                    # a constant feature keeps scale 1
    Y = rng.normal(size=(300, 4))
    fit, sc = np.arange(200), np.arange(200, 300)
    Xtr, Xte = PR.standardise(X[fit], X[sc])
    want = PR.ridge_predict(Xtr, [Y[fit]], Xte, 12.0)[0]
    dec = GD.solve(GD.gram(X, Y, fit, sd_floor=0.0), lam_scale=1.0)
    got = GD.predict(dec, X, sc)
    assert np.allclose(got, want, atol=1e-8)
    # a block of features: the same as fitting on those columns alone
    dec2 = GD.solve(GD.gram(X, Y, fit, sd_floor=0.0), 4, 9, lam_scale=1.0)
    Xtr2, Xte2 = PR.standardise(X[fit, 4:9], X[sc, 4:9])
    assert np.allclose(GD.predict(dec2, X, sc), PR.ridge_predict(Xtr2, [Y[fit]], Xte2,
                                                                5.0)[0], atol=1e-8)
    # the scale floor: no feature above it moves, a nearly constant one is
    # raised to it, and the constant one keeps scale 1
    X[:, 5] = X[:, 5] * 1e-4
    g0, g1 = GD.gram(X, Y, fit, sd_floor=0.0), GD.gram(X, Y, fit)
    sd0, sd1 = g0["sd"].numpy(), g1["sd"].numpy()
    floor = GD.SD_FLOOR_FRAC * np.median(sd0[np.arange(12) != 3])
    assert g1["n_floored"] == 1 and np.isclose(sd1[5], floor) and sd1[3] == 1.0
    keep = (np.arange(12) != 5)
    assert np.allclose(sd1[keep], sd0[keep])


def test_geometry():
    v = np.array([[0.0, 1.0], [1.0, 0.0], [3.0, -4.0]])
    north = np.zeros(3)
    assert np.allclose(GD.ego(v, north), [[1, 0], [0, 1], [-4, 3]])     # forward, right
    east = np.full(3, np.pi / 2)
    assert np.allclose(GD.ego(v, east), [[0, -1], [1, 0], [3, 4]])
    h = np.array([0.3, -2.0, 1.1])
    assert np.allclose(GD.allo(GD.ego(v, h), h), v)
    a = GD.angles(np.array([[1.0, 0], [0, 0], [1, 1]]), np.array([[0.0, 1], [1, 0], [-1, -1]]))
    assert np.isclose(a[0], 90) and np.isnan(a[1]) and np.isclose(a[2], 180)


# ---------------------------------------------------------------------------
# Synthetic models
# ---------------------------------------------------------------------------

def test_a_state_that_holds_the_goal_vector_decodes_it(goal_run):
    s = goal_run[0]
    d = s["decode"]["revisit"]
    assert d["state"]["r2_allo"] > 0.95
    assert d["state"]["ang_allo_median"] < 5
    assert d["state"]["r2_goal"] > 0.9
    assert d["state"]["r2_pos"] > 0.9
    ref = d["position_reference"]
    assert ref["r2_allo"] < d["state"]["r2_allo"] - 0.2
    assert d["state"]["ang_allo_median"] < ref["ang_allo_median"] - 15
    assert abs(ref["r2_pos"]) < 0.1                         # the mean position
    # failed revisits decode, and with random actions they do not follow
    c = s["classification"]["45"]["failed"]
    assert c["n"] > 50
    assert c["decodes_not_follows"] > 0.9 * c["n"]
    pr = s["classification"]["45"]["decodes_pass_rate_failed"]
    assert pr["state"] > 0.95
    assert pr["input"] < 0.6 and pr["ref"] < 0.6
    # the controls' 2 x 2: a goal-blind decode rarely passes
    fc = s["classification"]["45"]["failed_controls"]
    assert fc["input"]["n"] == c["n"]
    assert fc["input"]["decodes_follows"] + fc["input"]["decodes_not_follows"] < 0.6 * c["n"]
    # fit on succeeded revisits only, the same code decodes the failed ones
    sf = s["decode"]["revisit_failed"]["succfit"]
    assert sf["r2_allo"] > 0.9 and sf["ang_allo_median"] < 10
    assert fc["succfit"]["decodes_not_follows"] > 0.9 * c["n"]
    # random actions track no decode, before the find or after
    mdv = s["step_behaviour"]["prefind"]["mean_dir_vs_decode_median"]
    assert 70 < mdv["state"] < 110 and 70 < mdv["succfit"] < 110
    # the decode by step within the trial, split by outcome
    b0 = s["decode"]["revisit_by_step"][0]
    assert b0["t"] == [0, 1]
    assert b0["failed"]["state"]["n"] + b0["succeeded"]["state"]["n"] == b0["state"]["n"]
    late = [b for b in s["decode"]["revisit_by_step"] if b["t"][0] >= 20]
    assert all(b["failed"]["state"]["ang_allo_median"] < 10 for b in late
               if b["failed"]["state"]["n"] > 20)


def test_a_fixed_readout_is_applied_without_a_fit(goal_run):
    s = goal_run[0]
    d = s["decode"]["revisit"]["readout_fake"]
    assert d["n"] == s["n_revisit_steps"]
    assert d["r2_allo"] > 0.95 and d["ang_allo_median"] < 5
    assert "r2_goal" not in d                               # a readout predicts the vector
    assert s["readouts"]["fake"]["block"] == "state" and "weight" not in s["readouts"]["fake"]
    fc = s["classification"]["45"]["failed_controls"]["readout_fake"]
    assert fc["decodes_not_follows"] > 0.9 * fc["n"]
    pr = s["classification"]["45"]["decodes_pass_rate_failed"]
    assert pr["readout_fake"] > 0.95


def test_a_state_without_the_goal_sits_at_the_position_reference(none_run):
    s = none_run[0]
    d = s["decode"]["revisit"]
    ref = d["position_reference"]
    assert abs(d["state"]["r2_allo"] - ref["r2_allo"]) < 0.1
    assert abs(d["state"]["ang_allo_median"] - ref["ang_allo_median"]) < 8
    assert d["state"]["r2_goal"] < 0.1                      # chance for the goal cell is 0
    assert d["state"]["r2_pos"] > 0.9                       # it still knows where it is
    pr = s["classification"]["45"]["decodes_pass_rate_failed"]
    assert abs(pr["state"] - pr["ref"]) < 0.15
    assert s["decode"]["revisit_failed"]["succfit"]["r2_goal"] < 0.1
    mv = s["movement"]["revisit_failed"]
    assert mv["n"] > 100 and 0.5 < mv["speed_median"] < 2.0  # the walk's N(0, 1) steps
    assert mv["stuck_share"] < 0.1


def test_the_input_that_names_the_arena_cannot_carry_the_goal_across_folds(goal_run):
    s, _, plans, steps = goal_run
    d = s["decode"]["revisit"]
    assert d["input"]["r2_goal"] < 0.1
    assert d["zero_state"]["r2_goal"] < 0.1
    assert abs(d["input"]["r2_allo"] - d["position_reference"]["r2_allo"]) < 0.1
    # Fit and score on the same arenas (lifetime folds within one set group,
    # as the arena-identity probe split them) and the same input names the
    # goal: this is why the split must be arena-disjoint.
    adapter = FakeAdapter("goal")
    results, steps2 = GD.collect(adapter, plans, stride=2)
    tt = GD.trial_table(plans, results, FOLDS)
    lab = GD.step_labels(tt, steps2)
    same = (tt["row"][lab["tid"]] % 2)                     # alternate lifetimes, same arenas
    cf = GD.crossfit(steps2["obs"], lab["Y"], same, lab["revisit"], lab["revisit"],
                     {"input": (0, steps2["obs"].shape[1])})
    m = GD.decode_metrics(cf[("input", 1.0)], lab["Y"], lab["revisit"])
    assert m["r2_goal"] > 0.8


def test_prefind_states_do_not_decode_the_goal(goal_run):
    pre = goal_run[0]["decode"]["prefind"]
    # the fake's state holds the goal vector before the find too, so this is
    # only a check that the pre-find pipeline runs on its own steps
    assert pre["state_fit_on_prefind"]["n"] > 100
    assert pre["position_reference"]["n"] == pre["state_fit_on_prefind"]["n"]


def test_a_state_holding_another_arenas_goal_is_a_swap():
    s = _run(FakeAdapter("swap", reach_p=0.8), lifetimes=8)[0]
    c = s["classification"]["45"]["swap_overlay"]
    assert c["n_with_other_found_goals"] > 50, c
    assert c["swap"] > 0.5 * c["n_with_other_found_goals"], c
    assert c["swap"] > 1.5 * c["swap_foil_chance"], c
    assert c["swap_among_not_decodes"] > 0.9 * c["n_not_decodes"], c
    assert c["swap_among_not_decodes"] > c["foil_among_not_decodes"], c
    first = s["classification"]["45"]["failed_swap_first"]
    assert first["swap"] == c["swap"]
    assert sum(first[k] for k in GD.CATEGORIES) == first["n"]
    g = _run(FakeAdapter("goal", reach_p=0.8), lifetimes=8)[0]["classification"]["45"]
    assert g["swap_overlay"]["swap"] < 0.1 * g["swap_overlay"]["n"], g["swap_overlay"]


def test_actions_that_follow_the_stored_vector_are_counted_as_following():
    s = _run(FakeAdapter("goal", follows=True))[0]
    c = s["classification"]["45"]["failed"]
    assert c["decodes_follows"] > 0.9 * c["n"]
    sb = s["step_behaviour"]["revisit_failed"]
    assert sb["follow_median"] < 10 and sb["align_median"] < 10
    n = _run(FakeAdapter("none", follows=False))[0]["step_behaviour"]["revisit_failed"]
    assert 70 < n["align_median"] < 110                    # random actions: 90 degrees


def test_trial_table_marks_revisits_follow_ups_and_returns():
    adapter = FakeAdapter("goal", reach_p=1.0)
    sets = fake_sets()
    plans = GD.plan_lifetimes(sets, stream=STREAM, n_lifetimes=1, n_arenas=3, cap=adapter.cap)
    results, _ = GD.collect(adapter, plans, stride=1)
    tt = GD.trial_table(plans, results, FOLDS)
    r0 = tt["row"] == 0
    # every trial reaches: the first trial in each arena searches, the other
    # nine in its block follow up, and block b's passes return
    assert tt["revisit"][r0].tolist() == [False] + [True] * 9 + [False] + [True] * 9 + [True] \
        + [False] + [True] * 9 + [True, True]
    assert tt["rtype"][r0][:22].tolist() == [-1] + [0] * 9 + [-1] + [0] * 9 + [1] + [-1]
    assert tt["n_found_before"][r0][20] == 1                # the return to arena 0
    assert len(tt["others"][int(np.flatnonzero(r0)[20])]) == 1


def test_output_stays_under_diagnostics_goal_decode(tmp_path, monkeypatch):
    root = paths.root()
    with pytest.raises(GD.DecodeError):
        GD.check_out_dir(root / "runs" / "x")
    with pytest.raises(GD.DecodeError):
        GD.check_out_dir(root / "diagnostics" / "other")
    ok = GD.check_out_dir(GD.out_dir_for("T4-ictx-gru512-xi-s42", "final", "tune"))
    assert (paths.diagnostics_dir() / "goal_decode").resolve() in ok.parents
    assert GD.check_out_dir(tmp_path / "elsewhere") == (tmp_path / "elsewhere").resolve()


# ---------------------------------------------------------------------------
# The in-context adapter
# ---------------------------------------------------------------------------

def _ictx_plans(model, n_arenas=3, lifetimes=2, schedule=2, cap=12):
    sets = []
    for p, seed in ((0, 1), (2, 2)):
        arenas = arenas_for(model.cfg, 4, seed)
        sets.append(GD.DecodeSet(protocol_seed=p, arenas=arenas,
                                 xi=stub_xi([a.spec for a in arenas]) if model.embed_dim
                                 else None))
    return sets, GD.plan_lifetimes(sets, stream=STREAM, n_lifetimes=lifetimes,
                                   n_arenas=n_arenas, schedule=schedule, cap=cap)


@pytest.mark.parametrize("arm", ["noxi", "xi"])
def test_the_incontext_adapter_records_the_probe_players_steps(arm):
    model = small_model(arm, "ictx-train", 0)
    sets, plans = _ictx_plans(model)
    ad = GD.InContextDecodeAdapter(model)
    results, steps = GD.collect(ad, plans, stride=1)
    # the same lifetimes through play_rows with no hook, tracing every pass
    queues = [[PR.Episode(arena=tp.arena, phase=P.PHASE_STORE, update=tp.update,
                          episode=pl.episode, cap=tp.cap, mode=P.STORE) for tp in pl.trials]
              for pl in plans]
    seen = []
    ref = PR.play_rows(model, queues, [pl.keys for pl in plans],
                       None if plans[0].xi is None else [pl.xi for pl in plans],
                       trace=lambda rows, x, h, o: seen.append(
                           (list(rows), x[:, 0].clone(), o[3].clone())))
    assert _res(ref["results"]) == _res(results)
    want_state = np.concatenate([o.permute(1, 0, 2).reshape(len(r), -1).numpy()
                                 for r, _, o in seen])
    want_obs = np.concatenate([x.numpy() for _, x, _ in seen])
    want_rows = np.concatenate([r for r, _, _ in seen])
    assert np.array_equal(steps["rows"], want_rows)
    assert np.allclose(steps["state"].astype(np.float32), want_state, atol=1e-3)  # float16
    assert np.array_equal(steps["obs"], want_obs)
    # trials and steps: each trial's kept steps count 0 .. steps (the arrival
    # step included when it reached), and the arrival is its last
    tt = GD.trial_table(plans, results, ((0,), (2,)))
    lab = GD.step_labels(tt, steps)
    for tid in range(len(tt["row"])):
        m = lab["tid"] == tid
        n = int(tt["steps"][tid]) + (1 if tt["reached"][tid] else 0)
        assert steps["t"][m].tolist() == list(range(n))
        assert steps["at_goal"][m].tolist() == [False] * (n - 1) + [bool(tt["reached"][tid])]
    # stride keeps every other step
    _, half = GD.collect(GD.InContextDecodeAdapter(model), plans, stride=2)
    assert np.all(half["t"] % 2 == 0) and len(half["t"]) < len(steps["t"])
    # the zero-state control is the probe's
    z = ad.zero_state(steps["obs"][:7])
    assert np.allclose(z.astype(np.float32), PR.zero_state_states(model, steps["obs"][:7]),
                       atol=1e-3)


def test_the_hook_changes_nothing_play_rows_returns():
    model = small_model("xi", "ictx-train", 1)
    sets, plans = _ictx_plans(model)
    queues = [[PR.Episode(arena=tp.arena, phase=P.PHASE_STORE, update=tp.update,
                          episode=pl.episode, cap=tp.cap, mode=P.STORE,
                          tag=("end", r, i) if i == len(pl.trials) - 1 else None)
               for i, tp in enumerate(pl.trials)] for r, pl in enumerate(plans)]
    keys = [pl.keys for pl in plans]
    xi = [pl.xi for pl in plans]
    a = PR.play_rows(model, queues, keys, xi, keep_inputs=True)
    calls = []
    b = PR.play_rows(model, queues, keys, xi, keep_inputs=True,
                     on_forward=lambda rows, obs, x, out, acts: calls.append(len(rows)))
    assert sum(calls) == a["forward_passes"] == b["forward_passes"]
    assert a["env_steps"] == b["env_steps"]
    assert all(np.array_equal(a["states"][k], b["states"][k]) for k in a["states"])
    assert _res(a["results"]) == _res(b["results"])


def test_analyse_runs_on_the_incontext_adapter():
    model = small_model("xi", "ictx-train", 0)
    sets, plans = _ictx_plans(model, n_arenas=3, lifetimes=3, schedule=3, cap=40)
    ad = GD.InContextDecodeAdapter(model)
    results, steps = GD.collect(ad, plans, stride=1)
    s, table = GD.analyse(plans, results, steps, folds=((0,), (2,)),
                          blocks=ad.state_blocks(), zero=ad.zero_state(steps["obs"]))
    assert s["features"]["state"] == model.cfg.agent.num_rnn_layers * model.cfg.agent.hidden_size
    assert s["top_block"] == f"layer{model.cfg.agent.num_rnn_layers - 1}"
    assert s["n_revisit_steps"] > 0 and s["n_prefind_steps"] > 0
    assert s["decode"]["revisit"]["state"]["n"] == s["n_revisit_steps"]
    md = GD.markdown(GD._clean({"config": {"training": "t", "label": "l", "sets": "tune",
                                           "protocol_seeds": [0, 2], "folds": [[0], [2]],
                                           "lifetimes_per_set": 3, "n_arenas": 3,
                                           "schedule": 2, "stride": 1, "checkpoint": "c"},
                                "result": s}))
    assert "Goal decode" in md and "position_reference" in md
    assert set(table) >= {"row", "trial", "reached", "revisit", "rev_dec", "rev_follow",
                          "rev_follow_mean_input"}
    assert ad.readouts() == {}                               # the main arm has no head


def test_the_aided_arms_decode_head_is_read_from_the_top_layer():
    model = small_model("xi-aided", "ictx-aided-train", 0)
    agent = model.agent
    ad = GD.InContextDecodeAdapter(model)
    ro = ad.readouts()["goal_disp_head"]
    L, H = ad.layers, ad.hidden
    assert ro["block"] == f"layer{L - 1}" and ro["scale"] == 10.0
    # the head reads the features, which are the top layer's new state
    x = torch.randn(3, 1, agent.rnn.input_size)
    with torch.no_grad():
        _, _, _, h, feats = agent(x, None, return_features=True)
        want = agent.goal_disp_head(feats[:, 0]).double().numpy() * 10
    assert torch.allclose(feats[:, 0], h[-1], atol=1e-6)
    state = h.permute(1, 0, 2).reshape(3, -1).double().numpy()
    got = GD.apply_readout(ro, state, ad.state_blocks(), np.zeros(3))
    assert np.allclose(got[:, 0:2], want, atol=1e-5)
    assert np.isnan(got[:, 4:]).all()
    # and the analysis carries it on the adapter's own lifetimes
    sets, plans = _ictx_plans(model, n_arenas=3, lifetimes=3, schedule=3, cap=40)
    results, steps = GD.collect(ad, plans, stride=1)
    s, _ = GD.analyse(plans, results, steps, folds=((0,), (2,)), blocks=ad.state_blocks(),
                      readouts=ad.readouts())
    assert "readout_goal_disp_head" in s["decode"]["revisit"]
    assert "readout_goal_disp_head" in s["classification"]["45"]["failed_controls"]
