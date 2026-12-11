"""B25: the in-weights cloning learner's label modes (CPU).

Plan §2.3 and §7 decision 3. ``oracle`` (the default) is B11's rule and must
stay bit-identical; ``after_find`` masks the loss in each arena until the
agent's first arrival there; ``self_imitation`` clones the agent's own moves
in episodes that reached the goal and never asks the oracle. The agent and
arenas are B11's test fixtures: a small in-weights NavAgent (width 16) on the
fake 8 x 8 arenas.
"""
from __future__ import annotations

import copy
import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from analysis.paper_memory import contract, launcher, paths, score, store, testsets
from analysis.paper_memory import inweights_adapter as IW
from analysis.paper_memory.label_modes import after_find_mask
from analysis.paper_memory import protocol as P
from analysis.paper_memory.tests.fixtures_b4b5 import (  # noqa: F401 (fixture)
    parent_checkpoint, parent_config, pretraining, repo_contract)
from analysis.paper_memory.tests.test_b11_inweights_adapter import (
    CLEAN, GRID_ARGS, TOKENS, _registered_fake_set, adapter_for, arenas_for, learner_state,
    small_cfg, small_model, spec_for, store_row, weights)

ER = "B_er_bufinf_rb4"           # ER's configuration selected for the xi arm at 100
GOLDEN = Path(__file__).resolve().parent / "data" / "b25_oracle_golden.json"
PRE_B25_SPEC_KEYS = {"learner", "method_token", "grid", "grid_point", "config",
                     "max_grad_norm", "speed_weight", "method_seed", "n_tasks", "update",
                     "labels", "arm"}


@pytest.fixture(scope="module")
def model():
    return small_model()


def mode_spec(mode: str, key: str = "er", grid_config: str = ER, **kw) -> dict:
    suffix = {"oracle": "", "after_find": "-af", "self_imitation": "-sil"}[mode]
    return spec_for(TOKENS[key] + suffix, args=["--grid-config", grid_config], **kw)


def far_start(arena) -> tuple[int, int]:
    """The legal start cell farthest from the goal: at least 3.5 cells away
    on every fake arena, so an episode capped at 2 moves (each at most one
    cell) cannot come within the goal radius of 1."""
    cells = testsets.legal_start_cells(arena.env.size, arena.goal, 1.0)
    g = np.asarray(arena.goal, dtype=np.float64)
    best = max(cells, key=lambda c: float(np.linalg.norm(np.asarray(c, dtype=np.float64) - g)))
    assert float(np.linalg.norm(np.asarray(best, dtype=np.float64) - g)) > 3.0
    return tuple(int(v) for v in best)


def play(ad, arena, update: int, *, cap: int = P.STORE_CAP, start=None):
    """One store-allowed episode through the driver, with the driver's
    per_update values read as run_protocol reads them."""
    res = P._play(ad, [store_row(arena, update, start)], cap, P.STORE, batch=False)[0]
    return res, ad.store_values()


def grads(policy) -> dict:
    return {n: (None if p.grad is None else p.grad.detach().clone())
            for n, p in policy.named_parameters()}


def grads_zero_or_none(policy) -> bool:
    return all(p.grad is None or not bool(p.grad.abs().sum() > 0)
               for p in policy.parameters())


def same_grads(a: dict, b: dict) -> bool:
    return all((a[k] is None and b[k] is None)
               or (a[k] is not None and b[k] is not None and torch.equal(a[k], b[k]))
               for k in a)


def buffer(ad) -> list:
    return list(ad.learner.method._buf)


def until_reached(ad, arena, first_update: int, tries: int = 60):
    """Store-allowed episodes at the full cap until one reaches the goal;
    returns (update, result, values) of that one."""
    for u in range(first_update, first_update + tries):
        res, vals = play(ad, arena, u)
        if res.reached:
            return u, res, vals
    pytest.fail(f"no store-allowed episode reached the goal in {tries} tries")


# ---------------------------------------------------------------------------
# Run ids, specs and the default
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("key", sorted(GRID_ARGS))
def test_an_oracle_spec_is_the_spec_before_b25(key):
    """No mode token: the spec has the keys it had before B25, its method
    token is the grid's, and its labels are the goal teacher's, so an
    oracle run's config (and its hash) is unchanged."""
    s = spec_for(TOKENS[key], args=["--grid-config", GRID_ARGS[key]])
    assert set(s) == PRE_B25_SPEC_KEYS
    assert s["method_token"] == TOKENS[key] and s["labels"]["teacher_mode"] == "goal"
    assert s["labels"]["speed"] == pytest.approx(0.95)
    for token in ("ppo-naive", "ppo-ewc"):
        assert "label_mode" not in spec_for(token)


def test_mode_tokens_split_off_the_method_token():
    assert contract.split_label_mode("er-af") == ("er", "after_find")
    assert contract.split_label_mode("xdgsi-sil") == ("xdgsi", "self_imitation")
    assert contract.split_label_mode("er") == ("er", "oracle")
    assert contract.split_label_mode("si") == ("si", "oracle")
    assert contract.split_label_mode("ppo-naive") == ("ppo-naive", "oracle")
    assert contract.split_label_mode("af") == ("af", "oracle")
    assert set(contract.LABEL_MODE_TOKENS.values()) == set(contract.LABEL_MODES) - {"oracle"}
    # no mode token is a token of an arm name, a parent's name or a method
    assert not set(contract.LABEL_MODE_TOKENS) & (store.ARM_TOKENS | {"pre", "ahc"}
                                                   | set(IW.CLONE_TOKENS.values()))


@pytest.mark.parametrize("mode", ["after_find", "self_imitation"])
def test_a_mode_token_gives_its_spec(mode):
    s = mode_spec(mode)
    want_token = {"after_find": "er-af", "self_imitation": "er-sil"}[mode]
    assert s["method_token"] == want_token and s["label_mode"] == mode
    assert s["label_rule"] == IW.LABEL_MODE_RULES[mode]
    assert s["learner"] == "cloning" and s["grid"]["config_id"] == ER
    if mode == "after_find":
        assert s["labels"] == spec_for("er", args=["--grid-config", ER])["labels"]
    else:
        assert s["labels"] is None
    # a tuning id's grid point keeps its meaning
    tc = dataclasses.asdict(small_cfg())
    tune = f"smoke--T2-iw-{want_token}-pre-noxi-s42@final--10x100--p9001--g14"
    t = IW.learner_spec(tune, tc, protocol_seed=9001, n_arenas=10, parent_name=("pre",))
    assert t["grid_point"] == 14 and t["grid"]["config_id"] == ER and t["label_mode"] == mode


@pytest.mark.parametrize("rid,match", [
    ("smoke--T2-iw-ppo-naive-af-pre-noxi-s42@final--3x2--p0", "PPO takes no labels"),
    ("smoke--T2-iw-ppo-ewc-sil-pre-noxi-s42@final--3x2--p0", "PPO takes no labels"),
    ("smoke--T3-meta-naive-sil-pre-noxi-s42@final--3x2--p0",
     "is not one a meta-protocol run takes"),
])
def test_a_mode_is_refused_where_it_has_no_meaning(rid, match):
    tc = dataclasses.asdict(small_cfg())
    args = [] if "ppo" in rid else ["--grid-config", "R_none"]
    with pytest.raises(P.ProtocolError, match=match):
        IW.learner_spec(rid, tc, protocol_seed=0, n_arenas=3, driver_args=args,
                        parent_name=("pre",))


def test_a_meta_test_takes_after_find():
    """Plan §7 decision 3 (12-10): the meta-learned agent's test uses the
    same rule, through B11's learner."""
    tc = dataclasses.asdict(small_cfg())
    s = IW.learner_spec("smoke--T3-meta-naive-af-pre-noxi-s42@final--3x2--p0", tc,
                        protocol_seed=0, n_arenas=3, driver_args=["--grid-config", "R_none"],
                        parent_name=("pre",))
    assert s["label_mode"] == "after_find" and s["method_token"] == "naive-af"
    assert s["labels"]["teacher_mode"] == "goal"


def test_the_launcher_names_a_mode_in_the_method():
    t = {"tranche": "T2-iw-test", "profile": "worker", "runs": [
        {"pretraining": "T2-iw-pre-xi-s42@final", "method": "er-af", "schedules": [100],
         "n_arenas": 10, "protocol_seeds": [3], "driver_args": ["--grid-config", ER]},
        {"pretraining": "T2-iw-pre-xi-s42@final", "method": "er-sil", "schedules": [100],
         "n_arenas": 10, "protocol_seeds": [9001], "grid_points": {"14": []}}]}
    specs = launcher.expand(t)
    assert [s.run_id for s in specs] == [
        "T2-iw-er-af-pre-xi-s42@final--10x100--p3",
        "T2-iw-er-sil-pre-xi-s42@final--10x100--p9001--g14"]
    assert {s.driver for s in specs} == {"iw"}


COMMITTED = Path(IW.__file__).resolve().parent / "tranches"


@pytest.mark.parametrize("name,n", [("T2-iw-panelB-cloning", 320), ("T2-iw-best-er-a", 160),
                                    ("T2-iw-best-er-b", 48)])
def test_the_panel_b_and_best_agent_tranches_copy_under_after_find(name, n):
    """Plan §7 decision 3 (12-10) reruns panel B's cloning sets and the best
    agent's runs under after_find at the configurations selected under the
    oracle. label_mode_tranche_text's file expands to the same runs with
    ``-af`` after the method token; every run keeps its parent, checkpoint,
    schedule, arenas, seed and driver arguments, and its learner spec is the
    oracle run's with the label mode added (same grid configuration)."""
    import yaml

    path = COMMITTED / f"{name}.yaml"
    src = yaml.safe_load(path.read_text())
    text = IW.label_mode_tranche_text(path)
    assert text.startswith(f"# {name}-af: {name}.yaml (sha256 ")
    new = yaml.safe_load(text)
    assert new == IW.label_mode_tranche(src)
    assert new["tranche"] == f"{name}-af" and "hold" not in new
    a, b = launcher.expand(src), launcher.expand(new)
    assert len(a) == len(b) == n
    for x, y in zip(a, b):
        rid = store.parse_run_id(x.run_id)
        parent = store.parse_run_id(x.pretraining.split("@", 1)[0]).model.split("-")[1:]
        head = f"-{rid.model}-{rid.arm}-"
        method = "-".join(rid.model.split("-")[1:-len(parent)])
        assert y.run_id == x.run_id.replace(
            head, f"-iw-{method}-af-{'-'.join(parent)}-{rid.arm}-")
        assert y.method == f"{x.method}-af"
        assert (y.pretraining, y.checkpoint, y.n_arenas, y.episodes, y.protocol_seed,
                y.driver_args, y.driver, y.profile) == (
            x.pretraining, x.checkpoint, x.n_arenas, x.episodes, x.protocol_seed,
            x.driver_args, x.driver, x.profile)
        tc = dataclasses.asdict(small_cfg(rid.arm))
        kw = dict(protocol_seed=rid.protocol_seed, n_arenas=rid.n_arenas,
                  driver_args=list(x.driver_args), parent_name=tuple(parent))
        so = IW.learner_spec(x.run_id, tc, **kw)
        sa = IW.learner_spec(y.run_id, tc, **kw)
        assert sa.pop("label_mode") == "after_find"
        assert sa.pop("label_rule") == IW.AFTER_FIND_RULE
        assert sa.pop("method_token") == so.pop("method_token") + "-af"
        assert sa == so


@pytest.mark.parametrize("run,match", [
    ({"pretraining": "T2-iw-pre-noxi-s42@final", "method": "ppo-ewc", "schedules": [100],
      "n_arenas": 10, "protocol_seeds": [0]}, "PPO takes no labels"),
    ({"pretraining": "T2-iw-pre-noxi-s42@final", "method": "er-af", "schedules": [100],
      "n_arenas": 10, "protocol_seeds": [0]}, "already names a label mode"),
    ({"pretraining": "T2-iw-pre-noxi-s42@final", "schedules": [100], "n_arenas": 10,
      "protocol_seeds": [0]}, "no method"),
    ({"training": "T2-iw-pre-noxi-s42"}, "not a protocol run"),
])
def test_label_mode_tranche_refuses(run, match):
    with pytest.raises(ValueError, match=match):
        IW.label_mode_tranche({"tranche": "t", "profile": "worker", "runs": [run]})


def test_label_mode_tranche_takes_meta_tests_under_after_find_only():
    t = {"tranche": "m", "profile": "worker", "hold": "not yet", "runs": [
        {"pretraining": "T3-meta-pre-noxi-s42@final", "method": "naive", "schedules": [100],
         "n_arenas": 10, "protocol_seeds": [0]}]}
    new = IW.label_mode_tranche(t)
    assert [s.run_id for s in launcher.expand(new)] == [
        "T3-meta-naive-af-pre-noxi-s42@final--10x100--p0"]
    assert "hold" not in new and new["tranche"] == "m-af"
    with pytest.raises(ValueError, match="takes no label mode self_imitation"):
        IW.label_mode_tranche(t, "self_imitation")


def test_the_store_ties_the_label_mode_to_the_run_ids_method():
    rid = store.parse_run_id("T2-iw-er-af-pre-noxi-s42@final--10x100--p3")
    m = {"method": "er-af", "parent": "T2-iw-pre-noxi-s42"}

    def cfg(**lc):
        return {"method": "er-af", "learner": "cloning",
                "learner_config": {"method_token": "er-af", **lc}}
    assert store._iw_method_problems(rid, cfg(label_mode="after_find"), m) == []
    assert any("names label mode 'after_find'" in p
               for p in store._iw_method_problems(rid, cfg(), m))
    assert any("names label mode 'after_find'" in p for p in store._iw_method_problems(
        rid, cfg(label_mode="self_imitation"), m))
    plain = store.parse_run_id("T2-iw-er-pre-noxi-s42@final--10x100--p3")
    m2 = {"method": "er", "parent": "T2-iw-pre-noxi-s42"}
    c2 = {"method": "er", "learner": "cloning",
          "learner_config": {"method_token": "er", "label_mode": "after_find"}}
    assert any("names label mode 'oracle'" in p
               for p in store._iw_method_problems(plain, c2, m2))
    c2["learner_config"].pop("label_mode")
    assert store._iw_method_problems(plain, c2, m2) == []
    # a meta test gets the label-mode check, and only that one
    meta = store.parse_run_id("T3-meta-naive-af-pre-noxi-s42@final--10x100--p3")
    m3 = {"method": "naive-af", "parent": "T3-meta-pre-noxi-s42"}
    assert store._iw_method_problems(
        meta, {"learner_config": {"label_mode": "after_find"}}, m3) == []
    assert any("names label mode 'after_find'" in p for p in store._iw_method_problems(
        meta, {"learner_config": {}}, m3))
    oracle_meta = store.parse_run_id("T3-meta-naive-pre-noxi-s42@final--10x100--p3")
    assert store._iw_method_problems(oracle_meta, {"learner_config": {}},
                                     {"method": "naive", "parent": "T3-meta-pre-noxi-s42"}) == []


# ---------------------------------------------------------------------------
# The contract
# ---------------------------------------------------------------------------

def test_the_contract_lists_the_modes_the_code_has():
    tt = contract.load()["labels"]["test_time"]
    assert tt["config_key"] == "label_mode" and tt["default"] == "oracle"
    assert tuple(tt["modes"]["iw-protocol"]) == contract.LABEL_MODES
    assert tt["modes"]["meta-protocol"] == ["oracle", "after_find"]
    assert contract.file_sha256(contract.CONTRACT_PATH) == contract.CONTRACT_V1_SHA256


@pytest.mark.parametrize("kind,learner,lc,ok", [
    ("iw-protocol", "cloning", {}, True),
    ("iw-protocol", "cloning", {"label_mode": "after_find"}, True),
    ("iw-protocol", "cloning", {"label_mode": "self_imitation"}, True),
    ("iw-protocol", "cloning", {"label_mode": "oracle"}, False),
    ("iw-protocol", "cloning", {"label_mode": "hindsight"}, False),
    ("iw-protocol", "ppo", {"label_mode": "after_find"}, False),
    ("iw-protocol", "ppo", {}, True),
    ("meta-protocol", "cloning", {}, True),
    ("meta-protocol", "cloning", {"label_mode": "after_find"}, True),
    ("meta-protocol", "cloning", {"label_mode": "self_imitation"}, False),
])
def test_the_contract_checks_the_label_mode(kind, learner, lc, ok):
    got = contract._check_label_mode(contract.load(), kind, learner,
                                     {"learner": learner, "learner_config": lc})
    assert (got == []) == ok, [str(m) for m in got]
    assert contract._check_label_mode(contract.load(), kind, learner, {}) == []


# ---------------------------------------------------------------------------
# after_find: nothing learns before the first arrival
# ---------------------------------------------------------------------------

def test_after_find_takes_no_gradient_and_stores_nothing_before_the_first_arrival(model):
    """Episodes that cannot reach the goal (2 moves from the farthest cell)
    take no update: weights, gradients (None, as at the start), Adam's state,
    the ER buffer and the oracle are untouched, and store_labelled is 0. The
    episode of the first arrival trains on all its moves, labelled from its
    positions; the next, which does not reach the goal, trains on its moves
    too. In the next arena it starts again: no gradient flows (weights and
    gradients stay exactly as the last update left them) until that arena's
    own first arrival."""
    ad = adapter_for(model, mode_spec("after_find"))
    arenas = arenas_for(model.cfg, 3)
    calls = []
    real = ad.goal_label
    ad.goal_label = lambda pos, goal: calls.append((np.array(pos), goal)) or real(pos, goal)
    ad.begin_block(0, arenas[0])
    w0, f0 = weights(ad.policy), learner_state(ad)
    assert grads_zero_or_none(ad.policy)
    start = far_start(arenas[0])
    for u in range(1, 6):
        res, vals = play(ad, arenas[0], u, cap=2, start=start)
        assert not res.reached and not res.stored and vals == {"store_labelled": 0}
        assert all(p.grad is None for p in ad.policy.parameters())
        assert not ad.learner.optimizer.state and buffer(ad) == []
        assert learner_state(ad) == f0 and weights(ad.policy).keys() == w0.keys()
        assert all(torch.equal(w0[k], v) for k, v in weights(ad.policy).items())
        assert calls == [] and ad.found == set()
    assert ad.learner.n_skipped == 5 and ad.learner.n_updates == 0
    # the first arrival: the whole episode is trained on
    u, res, vals = until_reached(ad, arenas[0], 6)
    moves = int(res.steps)
    assert res.stored and vals == {"store_labelled": moves} and moves > 0
    assert ad.found == {arenas[0].index} and len(calls) == moves + 1
    assert all(g == arenas[0].goal for _, g in calls)
    items = buffer(ad)
    assert len(items) == 1
    mask = items[0].move_label_mask[0]
    assert float(mask[:-1].min()) == 1.0 and float(mask[-1]) == 0.0
    # the goal teacher's labels at the recorded positions: the unit vector to
    # the goal cell times 0.95 (B11's rule, computed here independently)
    goal = np.asarray(arenas[0].goal, dtype=np.float64)
    want = np.stack([(goal - p) / np.linalg.norm(goal - p) * 0.95 for p, _ in calls])
    np.testing.assert_allclose(items[0].teacher_move_action[0].numpy(), want, atol=1e-6)
    assert any(not torch.equal(w0[k], v) for k, v in weights(ad.policy).items())
    # after the find, an episode that does not reach the goal is labelled too
    res, vals = play(ad, arenas[0], u + 1, cap=2, start=start)
    assert not res.reached and res.stored and vals == {"store_labelled": 2}
    assert len(buffer(ad)) == 2 and float(buffer(ad)[1].move_label_mask.sum()) == 2.0
    ad.block_boundary(0)
    # the next arena: masked again until its own first arrival
    ad.begin_block(1, arenas[1])
    w1, g1, n_items = weights(ad.policy), grads(ad.policy), len(buffer(ad))
    adam1 = {k: {n: t.clone() for n, t in v.items() if torch.is_tensor(t)}
             for k, v in ad.learner.optimizer.state.items()}
    start1 = far_start(arenas[1])
    for v in range(u + 2, u + 6):
        res, vals = play(ad, arenas[1], v, cap=2, start=start1)
        assert not res.stored and vals == {"store_labelled": 0}
        assert all(torch.equal(w1[k], x) for k, x in weights(ad.policy).items())
        assert same_grads(g1, grads(ad.policy)) and len(buffer(ad)) == n_items
        for k, st in ad.learner.optimizer.state.items():
            assert all(torch.equal(adam1[k][n], t) for n, t in st.items() if torch.is_tensor(t))
    assert ad.found == {arenas[0].index}


def test_after_find_through_the_protocol_counts_and_buffers_only_labelled_steps(model):
    """run_protocol at a 25-step store cap: in each block, store_labelled is 0
    before the block's first store-allowed arrival and store_steps from it
    on; store_stored is store_labelled > 0; the ER buffer holds one item per
    update and each item's labelled steps are one update's count, with no
    unlabelled step but the arrival step of an episode that reached the
    goal. The record passes the store's schema with store_labelled and fails
    without it."""
    ad = adapter_for(model, mode_spec("after_find"))
    K, S = 3, 8
    rec = P.run_protocol(ad, arenas_for(model.cfg, K), schedule=S, keys=P.Keys(42, 0),
                         store_cap=25)
    pu = rec["per_update"]
    n, steps, reached = pu["store_labelled"], pu["store_steps"], pu["store_reached"]
    pre_find = 0
    for k in range(K):
        rows = np.flatnonzero(pu["block"] == k)
        hit = [r for r in rows if reached[r]]
        first = hit[0] if hit else rows[-1] + 1
        for r in rows:
            if r < first:
                assert n[r] == 0
                pre_find += 1
            else:
                assert n[r] == steps[r]
    assert pre_find > 0 and (n > 0).any(), "the test needs masked and labelled updates"
    assert np.array_equal(pu["store_stored"], n > 0)
    items = buffer(ad)
    assert len(items) == int((n > 0).sum()) == ad.learner.n_updates
    assert sorted(int(i.move_label_mask.sum()) for i in items) == sorted(n[n > 0].tolist())
    for i in items:
        m = i.move_label_mask[0]
        assert float(m[:-1].min()) == 1.0
    dims = dict(K=K, T=K * S, store_cap=25, eval_cap=P.EVAL_CAP, schedule=S)
    assert store.record_problems(store.PER_UPDATE, pu, optional=("store_labelled",),
                                 **dims) == []
    assert any("unexpected arrays ['store_labelled']" in p
               for p in store.record_problems(store.PER_UPDATE, pu, **dims))
    assert np.array_equal(n[n > 0], steps[n > 0])
    opt = dict(optional=("store_labelled",), **dims)
    for bad_n in (pu["store_steps"] + 1, np.maximum(pu["store_steps"] - 1, 0),
                  -np.ones_like(n)):
        bad = dict(pu, store_labelled=bad_n.astype(np.int32))
        assert any("store_labelled must be 0 or store_steps" in p
                   for p in store.record_problems(store.PER_UPDATE, bad, **opt))
    flipped = pu["store_stored"].copy()
    flipped[np.flatnonzero(n > 0)[0]] = False
    assert any("store_stored must be store_labelled > 0" in p for p in store.record_problems(
        store.PER_UPDATE, dict(pu, store_stored=flipped), **opt))


@pytest.mark.parametrize("batched", [True, False])
def test_the_find_is_learner_state_and_evaluation_never_changes_it(model, batched):
    """The fingerprint covers the arenas found; evaluation episodes, even
    ones that reach the goal, leave it as it was, batched or one at a time
    (the driver's --unbatched, through end_episode)."""
    ad = adapter_for(model, mode_spec("after_find"))
    arenas = arenas_for(model.cfg, 3)
    ad.begin_block(0, arenas[0])
    f0 = ad.fingerprint()
    ad.found.add(arenas[0].index)
    assert ad.fingerprint() != f0
    ad.found.clear()
    keys = P.Keys(42, 0)
    g = np.asarray(arenas[0].goal, dtype=np.float64)
    near = sorted(testsets.legal_start_cells(arenas[0].env.size, arenas[0].goal, 1.0),
                  key=lambda c: float(np.linalg.norm(np.asarray(c, dtype=np.float64) - g)))
    rows = [dataclasses.replace(keys.row(arenas[0], P.PHASE_UPDATE_EVAL, 1, e), start=s)
            for e, s in enumerate(near[:16])]
    res = P.evaluate(ad, rows, P.EVAL_CAP, batched=batched)
    assert any(r.reached for r in res) and ad.found == set() and ad.fingerprint() == f0


def test_an_unbatched_after_find_run_counts_store_arrivals_only(model):
    """The whole protocol with unbatched evaluation (the driver's
    --unbatched): the arenas found are exactly those with a store-allowed
    arrival, whatever the evaluation episodes reached."""
    ad = adapter_for(model, mode_spec("after_find"))
    arenas = arenas_for(model.cfg, 2)
    rec = P.run_protocol(ad, arenas, schedule=4, keys=P.Keys(42, 0), store_cap=25,
                         batched=False)
    pu = rec["per_update"]
    want = {arenas[k].index for k in range(2) if pu["store_reached"][pu["block"] == k].any()}
    assert ad.found == want


def oracle_recorder(ad) -> list:
    """Wrap ``ad.act`` to record, at every step of every store-allowed
    episode, the oracle rule's label (``InWeightsAdapter.label``) on the
    step's own observation. Returns the list, one list per episode."""
    oracle = []
    real = ad.act

    def act(obs):
        if obs.mode == P.STORE:
            if obs.t == 0:
                oracle.append([])
            oracle[-1].append(np.asarray(IW.InWeightsAdapter.label(ad, obs), dtype=np.float32))
        return real(obs)
    ad.act = act
    return oracle


def test_after_find_labels_are_the_oracles_labels_at_each_step(model):
    """Every learned episode's labels, as the ER buffer holds them, equal the
    oracle's label on that step's observation at each labelled step: the
    find episode, later episodes that reach the goal, and later episodes
    that do not. Masked episodes in the arena before the find enter no
    buffer."""
    ad = adapter_for(model, mode_spec("after_find"))
    oracle = oracle_recorder(ad)
    arenas = arenas_for(model.cfg, 3)
    ad.begin_block(0, arenas[0])
    start = far_start(arenas[0])
    for u in range(1, 4):
        res, _ = play(ad, arenas[0], u, cap=2, start=start)
        assert not res.stored
    u, res, _ = until_reached(ad, arenas[0], 4)
    plan = [(2, start), (P.STORE_CAP, None), (3, start), (P.STORE_CAP, None), (2, start)]
    episodes = [(res, oracle[-1])]
    for v, (cap, st) in enumerate(plan, u + 1):
        r, _ = play(ad, arenas[0], v, cap=cap, start=st)
        assert r.stored
        episodes.append((r, oracle[-1]))
    items = buffer(ad)
    assert len(items) == len(episodes) == ad.learner.n_updates
    assert episodes[0][0].reached and any(not r.reached for r, _ in episodes[1:])
    for (r, want), item in zip(episodes, items):
        got = item.teacher_move_action[0].numpy()
        m = item.move_label_mask[0].numpy() > 0
        want = np.stack(want)
        assert got.shape == want.shape and int(m.sum()) == int(r.steps)
        assert np.array_equal(got[m], want[m]), (r.reached, r.steps)


def method_rngs(method) -> dict:
    """The state of every random generator a method holds."""
    out = {}
    for k, v in vars(method).items():
        if isinstance(v, np.random.RandomState):
            st = v.get_state()
            out[k] = (st[1].tobytes(), st[2:])
        elif isinstance(v, np.random.Generator):
            out[k] = repr(v.bit_generator.state)
        elif isinstance(v, torch.Generator):
            out[k] = v.get_state().numpy().tobytes()
    return out


@pytest.mark.parametrize("key", ["er", "er_reservoir", "derpp", "clear"])
def test_masked_episodes_in_a_later_arena_leave_the_learner_untouched(model, key):
    """After a find in arena 0 and one more learned episode there, the
    buffer holds two episodes, so drawing a replay item consumes the
    method's generator (with one item, a balanced or reservoir draw
    consumes nothing). In arena 1, episodes before that arena's own first
    arrival change nothing the fingerprint covers, draw nothing from the
    method's generators (no replay is sampled), and add nothing to the
    buffer."""
    ad = adapter_for(model, mode_spec("after_find", key=key, grid_config=GRID_ARGS[key]))
    arenas = arenas_for(model.cfg, 3)
    ad.begin_block(0, arenas[0])
    u, _, _ = until_reached(ad, arenas[0], 1)
    res, _ = play(ad, arenas[0], u + 1, cap=2, start=far_start(arenas[0]))
    assert res.stored
    ad.block_boundary(0)
    ad.begin_block(1, arenas[1])
    meth = ad.learner.method
    assert len(meth._buf) == 2 and meth._seen == 2 and method_rngs(meth)
    f1, r1, n1 = learner_state(ad), method_rngs(meth), ad.learner.n_skipped
    start = far_start(arenas[1])
    for v in range(u + 2, u + 6):
        res, vals = play(ad, arenas[1], v, cap=2, start=start)
        assert not res.stored and vals == {"store_labelled": 0}
        assert learner_state(ad) == f1 and method_rngs(meth) == r1
        assert len(meth._buf) == 2 and meth._seen == 2
    assert ad.learner.n_skipped == n1 + 4 and ad.found == {arenas[0].index}


# ---------------------------------------------------------------------------
# self_imitation: no oracle, failures give nothing
# ---------------------------------------------------------------------------

def test_self_imitation_never_asks_the_oracle(model, monkeypatch):
    """The oracle's two entry points raise; a whole protocol run completes.
    Each update trains on a reached episode's own moves, the labels being
    the actions the agent returned; store_labelled is store_steps for a
    reached episode and 0 for one that did not reach the goal."""
    def oracle(*a, **k):
        raise AssertionError("the oracle was asked for a label under self_imitation")
    monkeypatch.setattr(IW.InWeightsAdapter, "label", oracle)
    monkeypatch.setattr(IW.InWeightsAdapter, "goal_label", oracle)
    ad = adapter_for(model, mode_spec("self_imitation"))
    taken, batches = [], []
    real_act, real_learn = ad.act, ad.learner.runner.learn

    def act(obs):
        a = real_act(obs)
        if obs.mode == P.STORE:
            if obs.t == 0:
                taken.append([])
            taken[-1].append(np.array(a, dtype=np.float32))
        return a
    ad.act = act
    ad.learner.runner.learn = lambda batch, k: batches.append(batch) or real_learn(batch, k)
    K, S = 3, 8
    rec = P.run_protocol(ad, arenas_for(model.cfg, K), schedule=S, keys=P.Keys(42, 0),
                         store_cap=25)
    pu = rec["per_update"]
    reached, steps, n = pu["store_reached"], pu["store_steps"], pu["store_labelled"]
    assert reached.any() and (~reached).any(), "the test needs successes and failures"
    assert np.array_equal(n, np.where(reached, steps, 0))
    assert np.array_equal(pu["store_stored"], n > 0)
    ok = [t for t in range(K * S) if n[t] > 0]
    assert len(batches) == len(ok) == ad.learner.n_updates
    assert ad.learner.n_skipped == K * S - len(ok)
    for b, t in zip(batches, ok):
        want = np.stack(taken[t])
        assert np.array_equal(b.teacher_move_action[0].numpy(), want)
        m = b.move_label_mask[0]
        assert float(m[:-1].min()) == 1.0 and float(m[-1]) == 0.0
        assert int(m.sum()) == n[t]


def test_a_failed_episode_gives_zero_loss_and_no_update_under_self_imitation(model):
    """A failed episode's batch has no labelled step: its cloning loss is
    exactly 0 with exactly zero gradient, and the learner takes no update
    (weights, gradients, Adam and the buffer unchanged), before and after
    the arena's first success. Until that success the arena takes no update
    at all."""
    from hopfield_nav.updates.clone_inweights import clone_nll

    ad = adapter_for(model, mode_spec("self_imitation"))
    arenas = arenas_for(model.cfg, 3)
    ad.begin_block(0, arenas[0])
    start = far_start(arenas[0])
    seen = []
    real_clone_batch = ad._clone_batch
    ad._clone_batch = lambda ep, lmask=None: seen.append(real_clone_batch(ep, lmask)) or seen[-1]
    f0 = learner_state(ad)
    for u in range(1, 4):
        res, vals = play(ad, arenas[0], u, cap=2, start=start)
        assert not res.reached and not res.stored and vals == {"store_labelled": 0}
        assert learner_state(ad) == f0 and buffer(ad) == []
    b = seen[-1]
    assert float(b.move_label_mask.sum()) == 0.0
    probe = copy.deepcopy(ad.policy).train()
    loss = clone_nll(probe, b.obs, b.teacher_move_action, b.move_label_mask)
    loss.backward()
    assert float(loss.detach()) == 0.0
    assert all(p.grad is None or not bool(p.grad.abs().sum() > 0) for p in probe.parameters())
    u, res, vals = until_reached(ad, arenas[0], 4)
    assert res.stored and vals == {"store_labelled": int(res.steps)} and len(buffer(ad)) == 1
    f1, g1 = learner_state(ad), grads(ad.policy)
    res, vals = play(ad, arenas[0], u + 1, cap=2, start=start)
    assert not res.stored and vals == {"store_labelled": 0}
    assert learner_state(ad) == f1 and same_grads(g1, grads(ad.policy))
    assert len(buffer(ad)) == 1


# ---------------------------------------------------------------------------
# The shared after_find function (label_modes), which meta's inner loop calls
# ---------------------------------------------------------------------------

MASK = np.array([[1, 1, 1, 0], [1, 1, 0, 0], [1, 1, 1, 1], [1, 0, 0, 0]], dtype=np.float32)
REACHED = np.array([True, False, False, True])
FOUND = np.array([False, True, False, True])
KEPT = np.array([[1, 1, 1, 0], [1, 1, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0]], dtype=np.float32)


def test_after_find_mask_keeps_rows_found_before_or_reached_now():
    kept, after = after_find_mask(MASK, REACHED, FOUND)
    assert kept.dtype == MASK.dtype and np.array_equal(kept, KEPT)
    assert after.dtype == bool and after.tolist() == [True, True, False, True]
    assert MASK[2].sum() == 4, "the input is not changed"
    kept, after = after_find_mask(MASK, REACHED)          # found None: no row
    assert np.array_equal(kept, MASK * REACHED[:, None]) and after.tolist() == REACHED.tolist()
    t = torch.from_numpy(MASK).double()
    kt, at = after_find_mask(t, torch.from_numpy(REACHED), torch.from_numpy(FOUND))
    assert kt.dtype == torch.float64 and at.dtype == torch.bool
    assert torch.equal(kt, torch.from_numpy(KEPT).double())
    assert at.tolist() == [True, True, False, True]
    # one episode: an (L,) mask and bools
    k1, a1 = after_find_mask(MASK[1], False, True)
    assert np.array_equal(k1, MASK[1]) and bool(a1)
    k1, a1 = after_find_mask(MASK[1], False, False)
    assert not k1.any() and not bool(a1)
    with pytest.raises(ValueError, match="one row of steps per episode"):
        after_find_mask(MASK, REACHED[:3])
    with pytest.raises(ValueError, match="found has shape"):
        after_find_mask(MASK, REACHED, FOUND[:2])


def test_after_find_mask_counts_the_first_find_and_never_adds_a_labelled_step():
    """Threaded over one arena's episodes, rows are kept from the first
    arrival's episode on, reached or not; a kept row is the input row
    (its arrival step keeps its 0), any other row is all 0."""
    rng = np.random.default_rng(0)
    found = None
    seen = []
    for reached in ([False, True, False], [False, False, False],
                    [True, False, False], [False, False, True]):
        mask = (rng.random((3, 6)) < 0.8).astype(np.float32)
        mask[:, 0], mask[:, -1] = 1.0, 0.0      # a first move; the last step unlabelled
        kept, found = after_find_mask(mask, np.array(reached), found)
        for r in range(3):
            assert np.array_equal(kept[r], mask[r]) == bool(found[r])
            assert np.array_equal(kept[r], mask[r]) or not kept[r].any()
        assert ((kept != 0) <= (mask != 0)).all()
        seen.append(found.tolist())
    assert seen == [[False, True, False], [False, True, False],
                    [True, True, False], [True, True, True]]


def test_label_modes_imports_no_torch():
    """meta.py calls it from the training loop, so it pulls in nothing but
    numpy."""
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[3]
    code = ("import sys, analysis.paper_memory.label_modes; print(sorted(m for m in "
            "('torch', 'analysis.paper_memory.store') if m in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True,
                         text=True, check=True)
    assert out.stdout.strip() == "[]"


def test_the_adapter_applies_after_find_through_the_shared_function(model, monkeypatch):
    calls = []
    real = IW.after_find_mask

    def spy(mask, reached, found=None):
        out = real(mask, reached, found)
        calls.append((np.array(mask), bool(reached), bool(found), out[0].copy(), bool(out[1])))
        return out
    monkeypatch.setattr(IW, "after_find_mask", spy)
    ad = adapter_for(model, mode_spec("after_find"))
    arenas = arenas_for(model.cfg, 3)
    ad.begin_block(0, arenas[0])
    start = far_start(arenas[0])
    play(ad, arenas[0], 1, cap=2, start=start)
    assert len(calls) == 1 and calls[0][1:3] == (False, False) and not calls[0][3].any()
    u, res, vals = until_reached(ad, arenas[0], 2)
    mask, reached, found, kept, after = calls[-1]
    assert (reached, found, after) == (True, False, True)
    assert np.array_equal(kept, mask) and kept.sum() == vals["store_labelled"]
    _, vals = play(ad, arenas[0], u + 1, cap=2, start=start)
    assert calls[-1][1:3] == (False, True) and vals == {"store_labelled": 2}


# ---------------------------------------------------------------------------
# Replay hygiene for every method
# ---------------------------------------------------------------------------

def held_items(method) -> list:
    """Every episode a method keeps: replay buffers and EWC's Fisher samples."""
    return [*getattr(method, "_buf", []), *getattr(method, "_block_rollouts", [])]


@pytest.mark.parametrize("key", sorted(GRID_ARGS))
def test_after_find_leaves_every_method_untouched_until_the_first_arrival(model, key):
    """For each cloning configuration of B11's tests: episodes before the
    arena's first arrival change nothing the fingerprint covers (weights,
    gradients, Adam, the method's state, buffers included), take no update
    and are held by no method. The first arrival's episode is learned, and
    every episode a method holds then has labelled steps."""
    ad = adapter_for(model, mode_spec("after_find", key=key, grid_config=GRID_ARGS[key]))
    arenas = arenas_for(model.cfg, 3)
    ad.begin_block(0, arenas[0])
    f0 = learner_state(ad)
    start = far_start(arenas[0])
    for u in range(1, 4):
        res, vals = play(ad, arenas[0], u, cap=2, start=start)
        assert not res.stored and vals == {"store_labelled": 0}
    assert learner_state(ad) == f0
    assert ad.learner.n_updates == 0 and ad.learner.n_skipped == 3
    assert all(p.grad is None for p in ad.policy.parameters())
    assert held_items(ad.learner.method) == []
    u, res, vals = until_reached(ad, arenas[0], 4)
    assert res.stored and vals == {"store_labelled": int(res.steps)}
    assert learner_state(ad) != f0 and ad.learner.n_updates == 1
    assert all(float(i.move_label_mask.sum()) > 0 for i in held_items(ad.learner.method))


@pytest.mark.parametrize("key", ["er", "er_reservoir", "derpp", "clear"])
def test_after_find_replay_buffers_are_offered_only_learned_episodes(model, key):
    """Over a whole protocol run (3 arenas x 8, store cap 25): a replay
    method is offered exactly the updates that learned (``_seen``), and
    every item it holds has one learned update's labelled steps."""
    ad = adapter_for(model, mode_spec("after_find", key=key, grid_config=GRID_ARGS[key]))
    rec = P.run_protocol(ad, arenas_for(model.cfg, 3), schedule=8, keys=P.Keys(42, 0),
                         store_cap=25)
    n = rec["per_update"]["store_labelled"]
    assert (n == 0).any() and (n > 0).any()
    meth = ad.learner.method
    assert meth._seen == int((n > 0).sum()) == ad.learner.n_updates
    got = sorted(int(round(float(i.move_label_mask.sum()))) for i in meth._buf)
    assert len(got) == min(meth._seen, meth.buffer_size) and min(got) > 0
    if meth.buffer_size >= meth._seen:
        assert got == sorted(n[n > 0].tolist())
    else:
        assert set(got) <= set(n[n > 0].tolist())


# ---------------------------------------------------------------------------
# The oracle mode is unchanged, and the records through the store
# ---------------------------------------------------------------------------

def test_an_oracle_run_writes_the_records_it_wrote_before(model):
    """No optional array, no new learner-line key, and no new fingerprint
    item in the oracle mode."""
    ad = adapter_for(model, mode_spec("oracle"))
    assert ad.per_update_fields == () and ad.store_values() == {}
    rec = P.run_protocol(ad, arenas_for(model.cfg, 2), schedule=2, keys=P.Keys(42, 0))
    assert set(rec["per_update"]) == {f.name for f in store.PER_UPDATE_FIELDS
                                      if not f.optional}
    keys = set().union(*(set(r) for r in ad.log if "learned" in r))
    assert not keys & {"labelled", "found"}


@pytest.mark.skipif(not GOLDEN.exists(), reason="no golden file")
def test_oracle_runs_match_the_golden_from_the_commit_before_b25():
    """``b25_oracle_golden.py`` on this tree gives the digests it gave on
    the commit B25 started from, 892933a (job 32471857 on node3807, CPU
    capability AVX2, torch 2.9.1), for every cloning configuration of B11's
    tests and both PPO learners: the same records, weights, learner lines
    and fingerprints. A CPU run repeats only on a host of the same CPU
    capability and torch, so another host skips.

    Regenerated in the commit that brings B23 onto B25's 2f854d1
    (pm-B23-grid-r3; job 32572099 on node3807, AVX2, torch 2.9.1). B23
    added AgentConfig.grid_code_unit_var; CLEAR's and LwF's frozen policy
    copies expose NavAgent.cfg to _state_items, so the clear and lwf
    fingerprints changed. Records, weights and learner lines are unchanged:
    every other digest of the 14 runs equals the 892933a golden (job
    32571710)."""
    from analysis.paper_memory.tests import b25_oracle_golden as G

    want = json.loads(GOLDEN.read_text())
    cap = torch.backends.cpu.get_cpu_capability()
    if cap != want["cpu"]["capability"] or torch.__version__ != want["torch"]:
        pytest.skip(f"golden written on CPU capability {want['cpu']['capability']} with "
                    f"torch {want['torch']}; this host is {cap} with {torch.__version__}")
    got = G.digests()
    assert sorted(got["runs"]) == sorted(want["runs"])
    for name, d in want["runs"].items():
        assert got["runs"][name] == d, name


@pytest.mark.usefixtures("repo_contract")
@pytest.mark.parametrize("mode", ["after_find", "self_imitation"])
def test_a_paper_mode_run_plans_validates_and_scores(monkeypatch, mode):
    """A paper run of each mode end to end (plan_fields, plan_run, iw_run,
    validate, score) under contract kind iw-protocol: the manifest's method
    is the whole token, the config records the mode, and per_update.npz
    holds store_labelled, which the validator requires for it."""
    token = {"after_find": "er-af", "self_imitation": "er-sil"}[mode]
    rid = f"T2-iw-{token}-pre-noxi-s42@final--10x10--p0"
    _registered_fake_set()
    ckpt = parent_checkpoint(rid)
    args = dict(pretraining=pretraining(rid), checkpoint=ckpt, stream=42, protocol_seed=0,
                n_arenas=10, episodes=10,
                driver_args=["--grid-config", "B_er_buf200_rb4", "--device", "cpu"])
    fields = IW.plan_fields(rid, **args)
    assert fields["method"] == token and fields["contract_kind"] == "iw-protocol"
    lc = fields["config"]["learner_config"]
    assert lc["label_mode"] == mode and lc["method_token"] == token
    planned = store.plan_run(rid, "protocol", fields)
    monkeypatch.setattr(P, "_git_code", lambda: dict(CLEAN))
    m = IW.iw_run(rid, model=small_model(raw_config=parent_config(rid), checkpoint=ckpt),
                  **args)
    assert m["status"] == "complete" and m["config_hash"] == planned["config_hash"]
    assert m["method"] == token
    pu = store.load_record(paths.run_dir(rid), store.PER_UPDATE)
    assert "store_labelled" in pu
    assert np.array_equal(pu["store_stored"], pu["store_labelled"] > 0)
    v = store.validate(rid)
    assert v.valid, v.problems
    assert store.record_dims(m)["optional"] == ("store_labelled",)
    assert {"P", "ACC"} <= set(score.score(rid))
    lines = [json.loads(x) for x in (paths.run_dir(rid) / IW.LEARNER_LOG).read_text()
             .splitlines()[1:]]
    store_lines = [x for x in lines if "learned" in x]
    assert [x["labelled"] for x in store_lines] == pu["store_labelled"].tolist()
