"""B5: run ids, manifests, atomic writes, heartbeats, records, the validator,
the index and the loader."""
from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import time
from pathlib import Path

import numpy as np
import pytest

from analysis.paper_memory import cli, contract, paths, results, score, store
from analysis.paper_memory.tests.fixtures_b4b5 import (  # noqa: F401 (fixture)
    AIDED_ID, DPRE_ID, DPRE_RECORD, aided_config, dpre_config, dpre_file, make_dpre,
    PAPER_RUN, TRANSPLANT_SOURCE, agenthash_config, complete_protocol_run,
    contract_protocol_run, iw_config, make_parent, parent_checkpoint, parent_config,
    patterned_blockend, protocol_and_probe_keys,
    pretraining, pretraining_id, protocol_config, registered_testset, repo_contract, stream_file,
    synthetic_blockend, synthetic_per_update, train_config, transplant_config,
)

pytestmark = pytest.mark.usefixtures("repo_contract")


@pytest.fixture(autouse=True)
def _writable_tmp(pm_root):
    """Complete runs are read-only; give pytest back write bits to clean up.
    It walks conftest's temporary store, never paths.root(): a test's
    monkeypatch.undo() also undoes PM_ROOT (round 15 item 5)."""
    yield
    for dirpath, dirs, files in os.walk(pm_root):
        os.chmod(dirpath, os.stat(dirpath).st_mode | stat.S_IWUSR)


# ---------------------------------------------------------------------------
# Run ids
# ---------------------------------------------------------------------------

def test_training_ids():
    r = store.parse_run_id("T4-ictx-gru2048-xi-s42")
    assert (r.kind, r.thread, r.model, r.arm, r.seed) == ("training", "T4", "ictx-gru2048", "xi", 42)
    assert store.training_id("T2", "iw-pre", "noxi", 42) == "T2-iw-pre-noxi-s42"


def test_protocol_and_probe_ids():
    r = store.parse_run_id("T2-iw-ewc-noxi-s42@final--10x200--p3")
    assert (r.kind, r.training_id, r.checkpoint, r.n_arenas, r.schedule, r.protocol_seed) == (
        "protocol", "T2-iw-ewc-noxi-s42", "final", 10, 200, 3)
    r = store.parse_run_id("T2-iw-ewc-noxi-s42@final--10x200--p9001--g07")
    assert (r.protocol_seed, r.grid) == (9001, "07")
    r = store.parse_run_id("T4-ictx-gru512-xi-s43@16M--30xk10pass--p0")
    assert (r.checkpoint, r.schedule) == ("16M", "k10pass")
    r = store.parse_run_id("T4-ictx-gru512-xi-s43@u700--probe-arena-id")
    assert (r.kind, r.probe) == ("probe", "arena-id")
    assert store.protocol_id("T1-agenthash-noxi-s44", "final", 30, 100, 7) == (
        "T1-agenthash-noxi-s44@final--30x100--p7")


@pytest.mark.parametrize("bad", [
    "T2-iw-noxi", "T2-iw-both-s42", "t2-iw-noxi-s42", "T2-IW-noxi-s42",
    "T2-iw-noxi-s042", "T2-iw-xi-noxi-s42", "T2--iw-noxi-s42",
    "T2-iw-noxi-s42@final-10x200-p3", "T2-iw-noxi-s42@final--0x200--p3",
    "T2-iw-noxi-s42@final--10x200", "T2-iw-noxi-s42@--10x200--p3",
    "T2-iw-noxi-s42@final--10x200--p3--gG1", "T2 iw noxi s42",
])
def test_bad_ids_are_refused(bad):
    with pytest.raises(store.StoreError):
        store.parse_run_id(bad)


def test_an_id_must_match_its_kind():
    with pytest.raises(store.StoreError, match="training id, not a protocol id"):
        store.validate_run_id("T2-iw-noxi-s42", "protocol")


def test_the_aided_arms_in_ids():
    r = store.parse_run_id("T4-ictx-gru512-xi-aided-s42")
    assert (r.model, r.arm, r.training_id) == ("ictx-gru512", "xi-aided",
                                               "T4-ictx-gru512-xi-aided-s42")
    r = store.parse_run_id("T4-ictx-gru2048-grid-aided-s43@64M--10x200--p3")
    assert (r.model, r.arm, r.checkpoint, r.n_arenas) == ("ictx-gru2048", "grid-aided",
                                                          "64M", 10)
    assert store.parse_run_id("T4-ictx-gru512-xi-s42").arm == "xi"
    for bad in ("T4-ictx-aided-xi-s42", "T4-ictx-grid-xi-s42", "T4-ictx-aided-s42",
                "T4-ictx-gru512-noxi-aided-s42"):
        with pytest.raises(store.StoreError):
            store.parse_run_id(bad)


def test_smoke_and_regression_ids_wrap_a_paper_id():
    r = store.parse_run_id("smoke--T2-iw-noxi-s42@final--2x10--p9001")
    assert (r.kind, r.shape, r.training_id, r.n_arenas, r.schedule) == (
        "smoke", "protocol", "T2-iw-noxi-s42", 2, 10)
    r = store.parse_run_id("smoke--T4-ictx-gru512-xi-s42")
    assert (r.kind, r.shape) == ("smoke", "training")
    r = store.parse_run_id("regression--T1-agenthash-noxi-s42@final--5x200--p0")
    assert (r.kind, r.shape, r.protocol_seed) == ("regression", "protocol", 0)
    assert store.parse_run_id("T2-iw-noxi-s42").shape == "training"
    for bad in ("smoke-T2-iw-noxi-s42", "smoke--", "probe--T2-iw-noxi-s42",
                "smoke--smoke--T2-iw-noxi-s42", "regression--T2 iw"):
        with pytest.raises(store.StoreError):
            store.parse_run_id(bad)
    with pytest.raises(store.StoreError, match="smoke id, not a training id"):
        store.plan_run("smoke--T2-iw-noxi-s42", "training", {"config": {}})


# ---------------------------------------------------------------------------
# Planning and status
# ---------------------------------------------------------------------------

def test_plan_run_fills_the_manifest_from_the_id():
    contract.install()
    m = store.plan_run("smoke--T2-iw-ewc-noxi-s42@final--10x200--p3", "smoke",
                       {"config": {"a": 1}, "model": "iw", "method": "ewc",
                        "code": {"sha": "abc", "snapshot": "/snap"}})
    assert (m["thread"], m["model"], m["arm"], m["seed"], m["stream"], m["n_arenas"],
            m["schedule"], m["protocol_seed"], m["checkpoint"]) == (
        "T2", "iw", "noxi", 42, 42, 10, 200, 3, "final")
    assert m["status"] == "planned" and m["config_hash"] == store.config_hash({"a": 1})
    assert m["contract"] == {"version": 1, "sha256": contract.CONTRACT_V1_SHA256, "kind": None}
    on_disk = json.loads(store.manifest_path(m["run_id"]).read_text())
    assert on_disk == m
    assert set(store.REQUIRED_KEYS) <= set(on_disk)


def test_the_manifest_model_is_the_model_family():
    assert store.model_family("ictx-gru2048") == "ictx"
    assert store.model_family("iw") == "iw"
    m = store.plan_run("smoke--T4-ictx-gru2048-xi-s42", "smoke", {"config": {}})
    assert m["model"] == "ictx"
    with pytest.raises(store.StoreError, match="whose model is 'iw'"):
        store.plan_run("smoke--T2-iw-ewc-noxi-s42", "smoke",
                       {"config": {}, "model": "iw-ewc"})


def test_a_paper_run_needs_a_contract_kind():
    """Every paper protocol run, and every paper training of iw, meta or ictx,
    names a contract kind; Agent-HaSH's trainings and smoke runs need none."""
    contract.install()
    for rid, kind in (("T2-iw-pre-noxi-s42", "training"),
                      ("T3-meta-pre-noxi-s42", "training"),
                      ("T4-ictx-gru512-xi-s42", "training"),
                      ("T1-agenthash-noxi-s42@final--10x100--p0", "protocol"),
                      ("T2-iw-ewc-pre-noxi-s42@final--10x100--p0", "protocol")):
        with pytest.raises(store.StoreError, match="needs a contract kind"):
            store.plan_run(rid, kind, {"config": {}})
    with pytest.raises(store.StoreError, match="a paper run's model is one of"):
        store.plan_run("T0-toy-noxi-s7", "training", {"config": {}})
    assert store.plan_run("T1-agenthash-noxi-s42", "training",
                          {"config": agenthash_config()})["contract"]["kind"] is None
    assert store.plan_run("smoke--T0-toy-noxi-s7", "smoke", {"config": {}})


def test_validate_refuses_a_paper_run_without_a_contract_kind():
    """A manifest written around plan_run (or before the rule) still fails."""
    rid = contract_protocol_run(complete=False)
    d = store.run_path(rid)
    m = store.read_manifest(rid)
    assert store.validate(rid, write=False).valid
    m["contract"]["kind"] = None
    store.atomic_write_json(d / store.MANIFEST, m)
    v = store.validate(rid, write=False)
    assert not v.valid and any("needs a contract kind" in p for p in v.problems)


def test_the_contract_kind_must_be_the_run_ids_model():
    sha = registered_testset()
    cfg = protocol_config("ictx", train_config("ictx", "xi"), sha)
    with pytest.raises(contract.ContractError, match="the run id names model iw"):
        store.plan_run("T2-iw-ewc-pre-xi-s42@final--10x100--p0", "protocol",
                       {"config": cfg, "testset_hash": sha, "final": True,
                        "contract_kind": "ictx-protocol"})
    with pytest.raises(contract.ContractError, match="the run id names model iw"):
        store.plan_run("T2-iw-pre-noxi-s42", "training",
                       {"config": train_config("ictx"), "contract_kind": "ictx-train"})


def test_the_ppo_kinds_are_tied_to_tuning_and_final_ids():
    """Round 13 item 13: ictx-ppo-tune trains only B16's tuning ids
    (ictx-gru{H}-ppo-{config}) and ictx-ppo-train only its final ids
    (ictx-gru{H}-ppo); a config that passes the other kind's check does not
    get the run planned under the wrong one."""
    from analysis.paper_memory.tests.fixtures_b4b5 import ppo_config

    contract.install()

    def plan(rid, kind, tuning):
        cfg = ppo_config("xi", tuning=tuning)
        seed = store.parse_run_id(rid).seed
        cfg.update(seed=seed, arena_stream=stream_file(seed),
                   save_dir=str(paths.run_dir(rid) / "ckpts"))
        return store.plan_run(rid, "training", {"config": cfg, "contract_kind": kind})

    tune, final = "T4-ictx-gru512-ppo-c03-xi-s44", "T4-ictx-gru512-ppo-xi-s42"
    with pytest.raises(store.StoreError, match=re.escape(
            f"{tune}: an ictx-ppo-train training's model part is a final id's: "
            "ictx-gru{H}-ppo, not 'ictx-gru512-ppo-c03' (that is an ictx-ppo-tune id)")):
        plan(tune, "ictx-ppo-train", tuning=False)
    with pytest.raises(store.StoreError, match=re.escape(
            f"{final}: an ictx-ppo-tune training's model part is a tuning id's: "
            "ictx-gru{H}-ppo-{config}, the config c00 to c10, c<NN>x or cmb, not "
            "'ictx-gru512-ppo' (that is an ictx-ppo-train id)")):
        plan(final, "ictx-ppo-tune", tuning=True)
    assert not paths.run_dir(tune).exists() and not paths.run_dir(final).exists()
    assert plan(tune, "ictx-ppo-tune", tuning=True)["status"] == "planned"
    assert plan(final, "ictx-ppo-train", tuning=False)["status"] == "planned"
    for rid in (tune, final):
        assert not any("model part" in p for p in store.validate(rid, write=False).problems)


@pytest.mark.parametrize("rid, kind, why", [
    ("T4-ictx-gru512-ppo-c00-xi-s44", "ictx-ppo-tune", None),
    ("T4-ictx-gru2048-ppo-c10-noxi-s44", "ictx-ppo-tune", None),
    ("T4-ictx-gru512-ppo-c02x-xi-s44", "ictx-ppo-tune", None),
    ("T4-ictx-gru512-ppo-cmb-xi-s44", "ictx-ppo-tune", None),
    ("T4-ictx-gru512r2-ppo-c03-xi-s44", "ictx-ppo-tune", None),
    ("T4-ictx-gru512r2-ppo-xi-s43", "ictx-ppo-train", None),
    # Round 14 item 7: the PPO kinds' seeds are the contract's (its "seeds").
    ("T4-ictx-gru512-ppo-xi-s44", "ictx-ppo-train", "an ictx-ppo-train training trains "
     "at seed(s) [42, 43] only (the contract's seeds for the kind), not the run id's "
     "seed 44"),
    ("T4-ictx-gru512-ppo-c03-xi-s42", "ictx-ppo-tune", "an ictx-ppo-tune training trains "
     "at seed(s) [44] only (the contract's seeds for the kind), not the run id's seed 42"),
    ("T4-ictx-gru512-ppo-c11-xi-s44", "ictx-ppo-tune", "is a tuning id's"),
    ("T4-ictx-gru512-ppo-c3-xi-s44", "ictx-ppo-tune", "is a tuning id's"),
    ("T4-ictx-gru512-xi-s42", "ictx-ppo-train", "is a final id's"),
    ("T4-ictx-gru512-ppo-xi-s42", "ictx-train", "a ppo token in the model part names a PPO "
                                                "kind (ictx-ppo-tune, ictx-ppo-train)"),
    ("T4-ictx-gru512-ppo-c03-xi-s44", "ictx-train", "a ppo token"),
    ("T4-ictx-gru512-xi-s42", "ictx-train", None),
    ("T4-ictx-gru512-dpre-xi-aided-s42", "ictx-aided-train",
     "a model part ending in -dpre names an ictx-decode-pretrain training, and this one "
     "trains under ictx-aided-train"),
    ("T4-ictx-gru512-xi-aided-s43", "ictx-aided-train", None),
    ("T2-iw-ahc-noxi-s42", "iw-pretrain", "a model part ending in -ahc names an "
                                          "iw-transplant training"),
    ("T2-iw-pre-noxi-s42", "iw-transplant", "an iw-transplant training's model part ends "
                                            "in -ahc, not 'iw-pre'"),
    ("T2-iw-ahc-noxi-s42", "iw-transplant", None),
    ("T2-iw-pre-noxi-s42", "iw-pretrain", None),
    ("smoke--T4-ictx-gru512-xi-s42", "ictx-ppo-train", None),           # not a paper run
])
def test_a_model_part_names_only_its_own_kind(rid, kind, why):
    """Round 13 item 13: the kind pairs a person could mix up (the two PPO
    kinds, a PPO kind and the main arm, the decode pretraining and its fork,
    the native pretraining and the transplant) are told apart by the model
    part, and the store refuses the other kind (``_paper_problems``)."""
    contract.install()
    problems = store._paper_problems(store.parse_run_id(rid), kind)
    if why is None:
        assert problems == [], problems
    else:
        assert len(problems) == 1 and why in problems[0], problems


def _around_plan_run(base: str, new: str, config=None, **fields):
    """Validate a manifest written around plan_run: ``base``'s manifest under
    ``new``'s id, with ``config`` and ``fields`` replaced."""
    m = store.read_manifest(base)
    r = store.parse_run_id(new)
    m.update(run_id=new, seed=r.seed, training_id=r.training_id,
             n_arenas=r.n_arenas, schedule=r.schedule, protocol_seed=r.protocol_seed,
             grid=r.grid)
    if config is not None:
        m["config"], m["config_hash"] = config, store.config_hash(config)
    m.update(fields)
    d = paths.run_dir(new)
    d.mkdir(parents=True, exist_ok=True)
    store.atomic_write_json(d / store.MANIFEST, m)
    v = store.validate(new, write=False)
    assert not v.valid
    return "\n".join(v.problems)


ID = "T2-iw-ewc-pre-noxi-s42@final--10x100--p0"


def _protocol_fields(sha, final=True, **over):
    ckpt = parent_checkpoint(ID)
    over = {"pretraining": pretraining(ID), **over}
    cfg = protocol_config("iw", parent_config(ID), sha, final=final, **over)
    return {"config": cfg, "testset_hash": sha, "final": final, "method": "ewc",
            "contract_kind": "iw-protocol", "parent_checkpoint": ckpt}


def test_b1a_a_protocol_run_reads_its_own_seeds_stream():
    sha42 = registered_testset()
    sha43 = registered_testset(stream=43)
    bad = _protocol_fields(sha43, stream=43)
    with pytest.raises(store.StoreError, match="config stream 43, but the run id's seed is 42"):
        store.plan_run(ID, "protocol", bad)
    store.plan_run(ID, "protocol", _protocol_fields(sha42))
    text = _around_plan_run(ID, ID, bad["config"], testset_hash=sha43)
    assert "config stream 43" in text and "stream 43's" in text
    tc = parent_config(ID)
    tc["seed"] = 43
    text = _around_plan_run(ID, ID, protocol_config("iw", tc, sha42,
                                                    pretraining=pretraining(ID)))
    assert "train_config seed 43" in text


def test_b1b_the_id_names_the_sets_protocol_seed():
    sha0 = registered_testset(seed=0)
    sha3 = registered_testset(seed=3)
    p3 = ID.replace("--p0", "--p3")
    with pytest.raises(store.StoreError, match="protocol seed 0, but the run id says p3"):
        store.plan_run(p3, "protocol", _protocol_fields(sha0))
    store.plan_run(p3, "protocol", _protocol_fields(sha3))
    text = _around_plan_run(p3, p3, _protocol_fields(sha0)["config"], testset_hash=sha0)
    assert "protocol seed 0, but the run id says p3" in text


def test_b1c_the_id_names_the_arena_count_and_schedule():
    sha = registered_testset()
    bad = _protocol_fields(sha, n_arenas=30, schedule=200)
    with pytest.raises(store.StoreError, match="n_arenas 30, but the run id says 10"):
        store.plan_run(ID, "protocol", bad)
    store.plan_run(ID, "protocol", _protocol_fields(sha))
    text = _around_plan_run(ID, ID, bad["config"])
    assert "n_arenas 30" in text and "schedule 200" in text


def test_b1d_the_manifest_and_config_agree_on_final():
    sha = registered_testset()
    bad = dict(_protocol_fields(sha), final=False)
    with pytest.raises(store.StoreError, match="config final True, but the manifest's final is False"):
        store.plan_run(ID, "protocol", bad)
    store.plan_run(ID, "protocol", _protocol_fields(sha))
    text = _around_plan_run(ID, ID, final=False)
    assert "manifest's final is False" in text and "is a test set" in text


def test_b1e_a_tuning_grid_id_reads_a_tuning_set():
    sha = registered_testset()
    grid = ID + "--g07"
    with pytest.raises(store.StoreError, match="tuning-grid id"):
        store.plan_run(grid, "protocol", _protocol_fields(sha))
    store.plan_run(ID, "protocol", _protocol_fields(sha))
    assert "tuning-grid id (--g07)" in _around_plan_run(ID, grid)
    tune = registered_testset(kind="tune", seed=9001, n=10)
    ok = ID.replace("--p0", "--p9001") + "--g07"
    store.plan_run(ok, "protocol", _protocol_fields(tune, final=False, grid_point=7))
    assert store.validate(ok, write=False).valid


def test_an_iw_protocol_run_records_the_method_and_grid_point_its_id_names():
    """Round 15 item 6c: ``T2-iw-ewc-pre-...`` reads ``T2-iw-pre-...``, so
    its method is ``ewc``; the manifest's method, the config's method and
    learner_config.method_token must say so, and only a ``ppo-`` method
    runs the PPO learner. A tuning id's --g07 is the config's grid_point 7
    (and learner_config's). Each is refused by plan_run and by the
    validator."""
    sha = registered_testset()
    for over, fields, want in (
            ({}, {"method": "si"}, "the manifest's method 'si', but the run id's method "
                                   "is 'ewc'"),
            ({}, {"method": None}, "the manifest's method None"),
            ({"method": "si"}, {}, "config method 'si', but the run id's method is 'ewc'"),
            ({"learner_config": {"method_token": "ppo-ewc"}}, {},
             "config learner_config.method_token 'ppo-ewc'"),
            ({"learner": "ppo"}, {}, "config learner 'ppo', but the run id's method 'ewc' "
                                     "is a cloning method's")):
        f = _protocol_fields(sha, **over)
        f.update(fields)
        with pytest.raises(store.StoreError, match=re.escape(want)):
            store.plan_run(ID, "protocol", f)
    store.plan_run(ID, "protocol", _protocol_fields(
        sha, learner_config={"method_token": "ewc", "grid_point": 3}))
    assert store.validate(ID, write=False).valid
    base = store.read_manifest(ID)
    assert "config method 'si'" in _around_plan_run(ID, ID, dict(base["config"], method="si"))
    store.atomic_write_json(paths.run_dir(ID) / store.MANIFEST, base)
    assert "the manifest's method 'lwf'" in _around_plan_run(ID, ID, method="lwf")
    store.atomic_write_json(paths.run_dir(ID) / store.MANIFEST, base)

    # A PPO token on the native pretraining's tests.
    ppo = ID.replace("-iw-ewc-", "-iw-ppo-ewc-")
    f = _fields(sha, rid=ppo)
    assert f["method"] == "ppo-ewc"
    with pytest.raises(store.StoreError, match=re.escape(
            "config learner 'cloning', but the run id's method 'ppo-ewc' is a PPO learner's")):
        store.plan_run(ppo, "protocol", f)
    store.plan_run(ppo, "protocol", _fields(sha, rid=ppo, learner="ppo"))
    assert store.validate(ppo, write=False).valid

    tune = registered_testset(kind="tune", seed=9001, n=10)
    g07 = ID.replace("--p0", "--p9001") + "--g07"
    for over, want in (({}, "config grid_point 'missing', but the run id's grid point is "
                            "--g07"),
                       ({"grid_point": 6}, "config grid_point 6, but"),
                       ({"grid_point": True}, "config grid_point True, but"),
                       ({"grid_point": 7, "learner_config": {"grid_point": 6}},
                        "config learner_config.grid_point 6, but the run id's grid point "
                        "is --g07")):
        with pytest.raises(store.StoreError, match=re.escape(want)):
            store.plan_run(g07, "protocol", _protocol_fields(tune, final=False, **over))
    store.plan_run(g07, "protocol", _protocol_fields(
        tune, final=False, grid_point=7, learner_config={"method_token": "ewc",
                                                          "grid_point": 7}))
    assert store.validate(g07, write=False).valid
    m = store.read_manifest(g07)
    assert "config grid_point 8, but the run id's grid point is --g07" in _around_plan_run(
        g07, g07, dict(m["config"], grid_point=8))


def test_b1f_a_training_runs_its_ids_seed():
    rid = "T2-iw-pre-noxi-s42"
    bad = iw_config()
    bad["seed"], bad["arena_stream"] = 43, stream_file(43)
    with pytest.raises(store.StoreError, match="config seed 43, but the run id's seed is 42"):
        store.plan_run(rid, "training", {"config": bad, "contract_kind": "iw-pretrain"})
    other = iw_config()
    other["arena_stream"] = stream_file(43)                      # seed 42, stream 43
    with pytest.raises(contract.ContractError, match="arena_stream"):
        store.plan_run(rid, "training", {"config": other, "contract_kind": "iw-pretrain"})
    store.plan_run(rid, "training", {"config": iw_config(), "contract_kind": "iw-pretrain"})
    assert "config seed 43" in _around_plan_run(rid, rid, bad)
    with pytest.raises(store.StoreError, match="config seed 43"):
        store.TrainingHook(store.run_path(rid)).start(bad)
    with pytest.raises(store.StoreError, match="manifest stream 43"):
        store.plan_run("T1-agenthash-noxi-s42", "training",
                       {"config": agenthash_config(), "stream": 43})


def test_a_store_training_names_its_save_dir():
    """Without one, train_navigate makes a new timestamped directory at every
    fresh start, which the first link's recorded save_dir would refuse."""
    contract.install()
    from hopfield_nav.config import TrainConfig
    cfg = iw_config()
    cfg["save_dir"] = None
    with pytest.raises(store.StoreError, match="names its save_dir as an absolute path, not None"):
        store.plan_run("T2-iw-pre-noxi-s42", "training",
                       {"config": cfg, "contract_kind": "iw-pretrain"})
    with pytest.raises(store.StoreError, match="names its save_dir"):
        store.plan_run("T1-agenthash-noxi-s42", "training", {"config": {"seed": 42}})
    with pytest.raises(store.StoreError, match="names its save_dir"):
        store.plan_run("smoke--T0-toy-noxi-s7", "smoke", {"config": TrainConfig()})
    # A smoke config that is not a TrainConfig, and protocol runs, are not checked.
    store.plan_run("smoke--T0-toy-noxi-s8", "smoke", {"config": {"anything": 1}})
    store.plan_run("smoke--T0-toy-noxi-s7@final--2x2--p0", "smoke", {"config": {}})


def test_a_training_without_a_contract_kind_reads_the_stores_stream_file(tmp_path):
    """Agent-HaSH's trainings have no contract kind. Their arena_stream, when
    set, is the store's stream file for the id's seed (unset: they ran on the
    refresher the stream replays)."""
    contract.install()
    rid = "T1-agenthash-noxi-s42"
    cfg = agenthash_config()
    assert cfg.get("arena_stream") is None
    for bad in (stream_file(43), str(tmp_path / "streams" / "stream_42.jsonl.gz")):
        cfg["arena_stream"] = bad
        with pytest.raises(store.StoreError, match="is not the store's stream file"):
            store.plan_run(rid, "training", {"config": cfg})
    cfg["arena_stream"] = stream_file(42)
    store.plan_run(rid, "training", {"config": cfg})
    assert store.validate(rid, write=False).valid
    cfg["arena_stream"] = str(tmp_path / "streams" / "stream_42.jsonl.gz")
    assert "is not the store's stream file" in _around_plan_run(rid, rid, cfg)


NATIVE = "T2-iw-pre-noxi-s42"          # the native pretraining (B9)
# Round 12 item 3e: a history entry's list of superseded readers is as of the scan.
NOTE = ("(listed as of the scan for readers, so one that started during the scan is not "
        "listed)")
TRANSPLANT = "T2-iw-ahc-noxi-s42"      # from Agent-HaSH's trained controller (B12)
FROM_TRANSPLANT = "T2-iw-ewc-ahc-noxi-s42@final--10x100--p0"
SAME = "same"


def _named(cfg):
    """The training a config's pretraining names, or None."""
    named = cfg.get("pretraining")
    return named.split("@")[0] if isinstance(named, str) and named.count("@") == 1 else None


def _refused(rid, fields, match, at_validate=SAME):
    """plan_run, planning ``rid`` for the first time, refuses ``fields``, and
    validate refuses the same manifest written around plan_run (on top of the
    planned ``ID``) with ``at_validate`` (by default ``match``; None: not
    checked). An existing manifest of ``rid`` is set aside for the plan_run
    check (planned again, a run reads its recorded parent; see
    test_a_store_training_under_the_ids_training_part_is_the_parent). The
    manifest written around plan_run records the parent the config names, as
    plan_run would have, or the planned ``ID``'s when it names none."""
    mf = paths.run_dir(rid) / store.MANIFEST
    held = store.read_manifest(rid) if mf.exists() else None
    if held is not None:
        mf.unlink()
    try:
        with pytest.raises(store.StoreError, match=match):
            store.plan_run(rid, "protocol", fields)
    finally:
        if held is not None:
            store.atomic_write_json(mf, held)
    if at_validate is None:
        return
    if not (paths.run_dir(ID) / store.MANIFEST).exists():
        store.plan_run(ID, "protocol", _protocol_fields(registered_testset()))
    base = store.read_manifest(ID)
    text = _around_plan_run(ID, rid, fields["config"],
                            parent_checkpoint=fields.get("parent_checkpoint"),
                            parent=_named(fields["config"]) or base["parent"])
    want = match if at_validate == SAME else at_validate
    assert re.search(want, text), text
    store.atomic_write_json(paths.run_dir(ID) / store.MANIFEST, base)


def _fields(sha, rid=ID, parent=NATIVE, ckpt=None, tc=None, **over):
    """A paper iw protocol run's fields; ``parent`` is the training its config
    names in ``pretraining`` (with the id's label), None to leave it out. The
    train_config and train_kind are that training's (``tc``, or by default
    read from its manifest; the id's own training, or its ``pretraining_id``,
    when ``parent`` is None)."""
    r = store.parse_run_id(rid)
    ckpt = ckpt if ckpt is not None else parent_checkpoint(rid)
    named = None if parent is None else f"{parent}@{r.checkpoint}"
    src = parent
    if src is None:
        own = (paths.run_dir(r.training_id) / store.MANIFEST).exists()
        src = r.training_id if own else pretraining_id(rid)
    kind = "iw-pretrain"
    try:
        pm = store.read_manifest(src)
        kind = pm["contract"]["kind"] or kind
        tc = pm["config"] if tc is None else tc
    except store.StoreError:
        tc = iw_config(r.arm) if tc is None else tc
    method = _iw_method(rid, parent or pretraining_id(rid))
    cfg = protocol_config("iw", tc, sha, pretraining=named,
                          **{"train_kind": kind, "method": method, **over})
    if parent is None:
        del cfg["pretraining"]
    return {"config": cfg, "testset_hash": sha, "final": True, "method": method,
            "contract_kind": "iw-protocol", "parent_checkpoint": ckpt}


def _iw_method(rid, parent):
    """The method token of iw protocol id ``rid`` read against training
    ``parent``: the model part's tokens after ``iw`` and before the parent's
    name (``T2-iw-ewc-x-pre-...`` against ``T2-iw-pre-...`` is ``ewc-x``);
    ``ewc`` when the id does not end in that name."""
    mine = store.parse_run_id(rid).model.split("-")[1:]
    try:
        name = store.parse_run_id(parent).model.split("-")[1:]
    except store.StoreError:            # a test of a parent that is not an id
        return "ewc"
    if len(mine) > len(name) and mine[-len(name):] == name:
        return "-".join(mine[:-len(name)])
    return "ewc"


def test_the_two_pretrainings_give_their_tests_different_ids():
    """A test from the native pretraining and one from the transplant differ
    in the last token of the model part; each reads only its own parent, and
    the manifest records it."""
    sha = registered_testset()
    native = _fields(sha)
    transplant = _fields(sha, FROM_TRANSPLANT, parent=TRANSPLANT,
                         ckpt=parent_checkpoint(FROM_TRANSPLANT, TRANSPLANT))
    assert ID != FROM_TRANSPLANT
    store.plan_run(ID, "protocol", native)
    store.plan_run(FROM_TRANSPLANT, "protocol", transplant)
    for rid in (ID, FROM_TRANSPLANT):
        assert store.validate(rid, write=False).valid, rid
    assert store.read_manifest(ID)["parent"] == NATIVE
    m = store.read_manifest(FROM_TRANSPLANT)
    assert m["parent"] == TRANSPLANT
    assert m["parent_checkpoint"] == str(paths.run_dir(TRANSPLANT) / "ckpts" / "navigate_final.pt")
    # The same test of the same method from the other parent: refused.
    with pytest.raises(store.StoreError, match="must end in -ahc"):
        store.plan_run(ID.replace("--p0", "--p1"), "protocol", transplant)


def test_a_protocol_run_without_its_own_training_names_its_parent():
    """No guessing: refused without pretraining even when one training fits.
    The field is the tranche file's, ``{training id}@{label}``, with the id's
    label. At validate, the config must name the parent plan_run recorded."""
    sha = registered_testset()
    f = _fields(sha, parent=None)
    _refused(ID, f, "the config names the training the run reads, as",
             "config pretraining is missing, but the run was planned to read T2-iw-pre")
    f["config"]["pretraining"] = NATIVE
    _refused(ID, f, r"config pretraining 'T2-iw-pre-noxi-s42': it is \{training id\}@",
             r"config pretraining 'T2-iw-pre-noxi-s42', but the run was planned to read")
    f["config"]["pretraining"] = NATIVE + "@16M"
    _refused(ID, f, "reads @16M, but the run id reads @final",
             "but the run was planned to read T2-iw-pre-noxi-s42@final")
    f["config"]["pretraining"] = NATIVE + "@final"
    store.plan_run(ID, "protocol", f)
    assert store.validate(ID, write=False).valid


def test_the_named_parent_is_a_store_training_of_the_ids_lineage():
    """Checked at plan time and again by the validator, on the recorded parent."""
    sha = registered_testset()
    good = _fields(sha)
    ckpt, tc = good["parent_checkpoint"], good["config"]["train_config"]
    cases = {
        "T2-iw-gone-noxi-s42": "is not in the store",
        "smoke--T2-iw-pre-noxi-s42": "is a smoke id",
        "not an id": "fits none of",
    }
    for parent, match in cases.items():
        _refused(ID, _fields(sha, parent=parent, ckpt=ckpt, tc=tc), match)
    lineage = {
        "T3-iw-pre-noxi-s42": "has thread 'T3'",
        "T2-iw-pre-xi-s42": "has arm 'xi'",
        "T2-iw-pre-noxi-s43": "has seed 43",
    }
    for parent, match in lineage.items():
        other = parent_checkpoint(ID, parent)
        _refused(ID, _fields(sha, parent=parent, ckpt=other, tc=tc), match)
    store.plan_run(ID, "protocol", good)
    assert store.validate(ID, write=False).valid


def test_the_ids_model_part_ends_in_its_parents_name():
    """Item 13's naming rule: a training that parents method tests has a name
    after its family (pre, ahc, a meta-training's own name), and a test's id
    ends in it. Two trainings whose names both end an id are refused loudly
    at plan time; a training planned later does not change a planned run's
    recorded parent."""
    sha = registered_testset()
    # Two store trainings whose names both end the id: it does not say which.
    longer = "T2-iw-x-pre-noxi-s42"
    rid = "T2-iw-ewc-x-pre-noxi-s42@final--10x100--p0"
    lx = parent_checkpoint(rid, longer)
    store.plan_run(rid, "protocol", _fields(sha, rid, parent=longer, ckpt=lx))
    parent_checkpoint(ID)                                  # the native one, planned later
    sha1 = registered_testset(seed=1)
    r1 = rid.replace("--p0", "--p1")
    _refused(r1, _fields(sha1, r1, parent=longer, ckpt=lx),
             r"also ends in the name of T2-iw-pre-noxi-s42", at_validate=None)
    assert store.validate(rid, write=False).valid          # its recorded parent stands
    assert store.read_manifest(rid)["parent"] == longer
    tx = parent_checkpoint(FROM_TRANSPLANT, TRANSPLANT)
    _refused(ID, _fields(sha, parent=TRANSPLANT, ckpt=tx), "must end in -ahc")
    bare = "T2-iw-noxi-s42"
    _refused(ID, _fields(sha, parent=bare, ckpt=parent_checkpoint(ID, bare)),
             "has no name after 'iw'")


def test_the_checkpoint_is_the_labels_file_in_the_parents_directories(tmp_path):
    sha = registered_testset()
    good = parent_checkpoint(ID)
    assert good == str(paths.run_dir(NATIVE) / "ckpts" / "navigate_final.pt")
    tx = parent_checkpoint(FROM_TRANSPLANT, TRANSPLANT)
    cases = {
        good.replace("navigate_final", "navigate_s16M"): "is not navigate_final.pt",
        str(tmp_path / "navigate_final.pt"): "not in the run directory or save_dir",
        tx: "of the parent training T2-iw-pre-noxi-s42",
    }
    for ckpt, match in cases.items():
        _refused(ID, _fields(sha, ckpt=ckpt), match)
    f = _fields(sha)
    f["parent_checkpoint"] = None
    with pytest.raises(store.StoreError, match="names the checkpoint it reads"):
        store.plan_run(ID, "protocol", f)
    rid = store.parse_run_id(ID)
    tc = f["config"]["train_config"]
    cfg = {"pretraining": NATIVE + "@final", "train_kind": "iw-pretrain", "train_config": tc}
    # The parent's run directory is one of its directories, but the file read
    # is the one the parent recorded (round 8 item 5); a step-target label
    # names B13's file, read once recorded; a label B13 does not write fails
    # (u<N> is T1's only).
    in_run_dir = str(paths.run_dir(NATIVE) / "navigate_final.pt")
    assert store._parent_problems(
        rid, cfg, {"parent": NATIVE, "parent_checkpoint": in_run_dir}) == [
            f"parent_checkpoint {in_run_dir} is not the file {NATIVE} recorded, "
            f"{os.path.realpath(good)}"]
    at16 = store.parse_run_id(ID.replace("@final", "@16M"))
    assert store._parent_problems(
        at16, {**cfg, "pretraining": NATIVE + "@16M"},
        {"parent": NATIVE,
         "parent_checkpoint": str(paths.run_dir(NATIVE) / "ckpts" / "navigate_s16M.pt")}) == [
            f"the parent training {NATIVE} recorded no sha256 for navigate_s16M.pt; a "
            "checkpoint is read once its training recorded it "
            "(TrainingHook.record_checkpoint, or registration)"]
    assert any("neither final nor a step target" in p for p in store._parent_problems(
        store.parse_run_id(ID.replace("@final", "@u500")),
        {**cfg, "pretraining": NATIVE + "@u500"}, {"parent": NATIVE, "parent_checkpoint": good}))
    store.plan_run(ID, "protocol", _fields(sha))
    assert store.validate(ID, write=False).valid


def test_a_store_training_under_the_ids_training_part_is_the_parent():
    """When the id's training part is itself a store training, that training
    is the parent: pretraining may be left out, and must name it if given. A
    run planned before that training existed keeps the parent it recorded."""
    sha = registered_testset()
    store.plan_run(ID, "protocol", _protocol_fields(sha))  # before that training exists
    own = "T2-iw-ewc-pre-noxi-s42"
    mine = make_parent(own)
    # A first plan of the id now reads the own training.
    _refused(ID, _fields(sha, ckpt=mine), "own training T2-iw-ewc-pre-noxi-s42",
             at_validate=None)
    _refused(ID, _fields(sha, parent=None, ckpt=parent_checkpoint(ID)),
             "of the parent training T2-iw-ewc-pre-noxi-s42", at_validate=None)
    v = store.validate(ID, write=False)                    # it recorded the native one
    assert v.valid, v.problems
    assert store.read_manifest(ID)["parent"] == NATIVE
    # Round 8 item 6: planned again (after it failed), the run reads the parent
    # it recorded, not a fresh resolution that would now find the own training.
    with pytest.raises(store.StoreError, match=(
            "config pretraining is missing, but the run was planned to read "
            "T2-iw-pre-noxi-s42")):
        store.plan_run(ID, "protocol", _fields(sha, parent=None, ckpt=mine))
    with pytest.raises(store.StoreError, match=(
            "is not in the run directory or save_dir of the parent training "
            "T2-iw-pre-noxi-s42")):
        store.plan_run(ID, "protocol", _fields(sha, ckpt=mine))
    store.set_status(ID, "running", job="1")
    store.set_status(ID, "failed", reason="test: a node failure", cause="lost")
    m = store.plan_run(ID, "protocol", _protocol_fields(sha), reason="test: node failure")
    assert m["status"] == "planned" and m["parent"] == NATIVE
    assert store.validate(ID, write=False).valid
    p1 = ID.replace("--p0", "--p1")
    sha1 = registered_testset(seed=1)
    store.plan_run(p1, "protocol", _fields(sha1, p1, parent=None, ckpt=mine))
    assert store.validate(p1, write=False).valid
    assert store.read_manifest(p1)["parent"] == own
    p2 = ID.replace("--p0", "--p2")
    sha2 = registered_testset(seed=2)
    store.plan_run(p2, "protocol", _fields(sha2, p2, parent=own, ckpt=mine))
    assert store.validate(p2, write=False).valid


def test_relative_paths_are_refused():
    """Item 6: a verdict never depends on the working directory, so a
    training's save_dir and a protocol run's parent_checkpoint are absolute."""
    sha = registered_testset()
    cfg = iw_config()
    cfg["save_dir"] = "runs/T2-iw-pre-noxi-s42/ckpts"
    with pytest.raises(store.StoreError, match="names its save_dir as an absolute path"):
        store.plan_run(NATIVE, "training", {"config": cfg, "contract_kind": "iw-pretrain"})
    _refused(ID, _fields(sha, ckpt="T2-iw-pre-noxi-s42/ckpts/navigate_final.pt"),
             "is not an absolute path")


def test_checkpoint_labels_and_their_files():
    """Items 3 and 5: u<N> names navigate_u<N>.pt for T1 only; final and B13's
    step-target labels as before; a label that overflows a float is refused,
    not raised."""
    assert store.checkpoint_file("final") == "navigate_final.pt"
    assert store.checkpoint_file("final", "T1") == "navigate_final.pt"
    assert store.checkpoint_file("16M", "T2") == "navigate_s16M.pt"
    assert store.checkpoint_file("16M", "T1") == "navigate_s16M.pt"
    for n in (50, 75, 125, 250, 500, 1000):
        assert store.checkpoint_file(f"u{n}", "T1") == f"navigate_u{n}.pt"
        assert store.checkpoint_file(f"u{n}", "T2") is None
        assert store.checkpoint_file(f"u{n}") is None
    for bad in ("u0", "u050", "U500", "u", "16m", "inf", "Infinity", "1e999", "nan"):
        assert store.checkpoint_file(bad, "T1") is None, bad
        assert store.checkpoint_file(bad, "T2") is None, bad
    sha = registered_testset()
    for label in ("inf", "Infinity", "1e999"):
        rid = ID.replace("@final", f"@{label}")
        f = _fields(sha, rid, ckpt=str(paths.run_dir(NATIVE) / "ckpts" / "navigate_final.pt"))
        with pytest.raises(store.StoreError, match="neither final nor a step target"):
            store.plan_run(rid, "protocol", f)


def test_the_model_under_test_is_the_parents():
    """Item 2: a protocol run's train_kind is its parent's contract kind and
    its train_config is the parent's config (up to segment fields and the
    startup fills), at plan time and at validate."""
    sha = registered_testset()
    ckpt = parent_checkpoint(ID)
    tc = parent_config(ID)
    other = dict(tc, ppo=dict(tc["ppo"], lr=tc["ppo"]["lr"] * 2))
    _refused(ID, _fields(sha, tc=other), r"train_config differs from the parent training "
             r"T2-iw-pre-noxi-s42's config in \['ppo.lr")
    # The contract refuses a train_kind whose check the train_config fails;
    # Agent-HaSH's protocol kind reads no train_kind, so the store's tie is
    # what refuses one there.
    ah = "T1-agenthash-noxi-s42"
    cfg = agenthash_config()
    cfg["save_dir"] = str(paths.run_dir(ah) / "ckpts")
    ack = make_parent(ah, cfg=cfg, kind=None)
    prot = ah + "@final--10x100--p0"
    acfg = protocol_config("agenthash", parent_config(prot, ah), sha,
                           train_kind="iw-pretrain")
    with pytest.raises(store.StoreError, match="train_kind 'iw-pretrain', but the parent "
                       "training T1-agenthash-noxi-s42 ran under contract kind None"):
        store.plan_run(prot, "protocol", {"config": acfg, "testset_hash": sha,
                                          "final": True, "parent_checkpoint": ack,
                                          "contract_kind": "agenthash-protocol"})
    del acfg["train_kind"]
    store.plan_run(prot, "protocol", {"config": acfg, "testset_hash": sha, "final": True,
                                      "parent_checkpoint": ack,
                                      "contract_kind": "agenthash-protocol"})
    assert store.validate(prot, write=False).valid
    # A segment field (the device) and a startup fill the first link recorded
    # are the same model.
    seg = dict(tc, device="cuda:3")
    p1 = ID.replace("--p0", "--p1")
    store.plan_run(p1, "protocol", _fields(registered_testset(seed=1), p1, ckpt=ckpt, tc=seg))
    assert store.validate(p1, write=False).valid


def test_the_parents_status_and_file_decide_what_may_be_read():
    """Item 3: at plan time a failed or killed parent is refused, @final needs
    a complete parent, and the file must exist (a step-target checkpoint may
    be read while its training runs). The move to running records the
    file's sha256; the validator checks the file still has it and that the
    parent has not failed since."""
    sha = registered_testset()
    for status in ("failed", "killed"):
        tid = f"T2-iw-{status}-noxi-s42"
        rid = f"T2-iw-ewc-{status}-noxi-s42@final--10x100--p0"
        ck = make_parent(tid, status=status)
        with pytest.raises(store.StoreError, match=f"{tid} is {status}"):
            store.plan_run(rid, "protocol", _fields(sha, rid, parent=tid, ckpt=ck))
    run = "T2-iw-run-noxi-s42"
    ck = make_parent(run, "16M", status="running")
    at_final = "T2-iw-ewc-run-noxi-s42@final--10x100--p0"
    with pytest.raises(store.StoreError, match="@final reads a complete training, and "
                       "T2-iw-run-noxi-s42 is running"):
        store.plan_run(at_final, "protocol", _fields(
            sha, at_final, parent=run, ckpt=ck.replace("navigate_s16M", "navigate_final")))
    at16 = "T2-iw-ewc-run-noxi-s42@16M--10x100--p0"
    gone = ck.replace("navigate_s16M", "navigate_s32M")
    with pytest.raises(store.StoreError, match="navigate_s32M.pt does not exist"):
        store.plan_run(at16.replace("@16M", "@32M"), "protocol",
                       _fields(sha, at16.replace("@16M", "@32M"), parent=run, ckpt=gone))
    store.plan_run(at16, "protocol", _fields(sha, at16, parent=run, ckpt=ck))
    assert store.read_manifest(at16)["parent_checkpoint_sha256"] is None
    m = store.set_status(at16, "running", job="7")
    assert m["parent_checkpoint_sha256"] == contract.file_sha256(Path(ck))
    assert store.validate(at16, write=False).valid
    # The file changed since the run started: the validator says so, and a
    # later move to running is refused.
    Path(ck).write_bytes(b"retrained")
    v = store.validate(at16, write=False)
    assert any("which it had when the run started" in p for p in v.problems), v.problems
    with pytest.raises(store.ParentChanged,                       # round 14 item 10
                       match="which it had when the run first started; it was written "
                       r"again, so the run ends failed \(cause parent_changed\)"):
        store.set_status(at16, "running", job="8")
    Path(ck).unlink()
    v = store.validate(at16, write=False)
    assert any("no longer exists" in p for p in v.problems), v.problems
    Path(ck).write_bytes(f"checkpoint {run} 16M".encode())
    assert store.validate(at16, write=False).valid
    # The parent failed after the test started: its checkpoints are not tested.
    store.set_status(run, "failed", reason="NaN loss at update 900", cause="raised")
    v = store.validate(at16, write=False)
    assert any("T2-iw-run-noxi-s42 is failed (NaN loss" in p for p in v.problems), v.problems
    # A running or complete paper protocol run without the recorded sha.
    m = store.read_manifest(at16)
    m["parent_checkpoint_sha256"] = None
    store.atomic_write_json(store.run_path(at16) / store.MANIFEST, m)
    assert any("records no parent_checkpoint_sha256" in p
               for p in store.validate(at16, write=False).problems)


def test_a_manifest_without_a_recorded_parent_does_not_validate():
    """Item 12: the validator reads the parent plan_run recorded."""
    sha = registered_testset()
    store.plan_run(ID, "protocol", _protocol_fields(sha))
    text = _around_plan_run(ID, ID, parent=None)
    assert "records no parent training" in text


TRANSPLANT_RUN = "T2-iw-ahc-noxi-s42"


def _plan_transplant(cfg=None, rid=TRANSPLANT_RUN):
    cfg = transplant_config(store.parse_run_id(rid).arm) if cfg is None else cfg
    cfg["save_dir"] = str(paths.run_dir(rid) / "ckpts")
    return store.plan_run(rid, "training", {"config": cfg, "contract_kind": "iw-transplant"})


def test_an_ahc_training_plans_runs_and_validates():
    """Round 7 item 1: the transplant (B12) under contract kind iw-transplant
    plans, starts and finishes through the training hook at 0 environment
    steps, and validates; 0 is complete only for a kind that trains nothing."""
    contract.install()
    for xi in (False, True):
        rid = "T2-iw-ahc-xi-s42" if xi else TRANSPLANT_RUN
        m = _plan_transplant(rid=rid)
        assert m["contract"]["kind"] == "iw-transplant"
        assert store.validate(rid, write=False).valid, rid
        hook = store.TrainingHook(store.run_path(rid))
        hook.start(m["config"])
        hook.finish(env_steps=0)
        m = store.read_manifest(rid)
        assert (m["status"], m["env_steps"]) == ("complete", 0)
        assert store.validate(rid).valid, rid
    # A transplant that reports steps, and a pretraining at 0: refused before
    # anything is marked complete.
    m = _plan_transplant(rid="T3-iw-ahc-noxi-s42")
    hook = store.TrainingHook(store.run_path("T3-iw-ahc-noxi-s42"))
    hook.start(m["config"])
    with pytest.raises(store.StoreError, match="takes no environment step, so its "
                       "environment steps are 0"):
        hook.finish(env_steps=5)
    assert store.read_manifest("T3-iw-ahc-noxi-s42")["status"] == "running"
    hook.finish(env_steps=0)
    store.plan_run(NATIVE, "training", {"config": iw_config(), "contract_kind": "iw-pretrain"})
    pre = store.TrainingHook(store.run_path(NATIVE))
    pre.start(iw_config())
    for steps in (0, None):
        with pytest.raises(store.StoreError, match="is not marked complete"):
            pre.finish(env_steps=steps)
    assert store.read_manifest(NATIVE)["status"] == "running"
    pre.finish(env_steps=1_000_000)
    assert store.validate(NATIVE).valid
    # The validator holds the same rule for a manifest written around the hook.
    m = store.read_manifest(TRANSPLANT_RUN)
    m["env_steps"] = None
    d = store.run_path(TRANSPLANT_RUN)
    os.chmod(d, os.stat(d).st_mode | stat.S_IWUSR)
    os.chmod(d / store.MANIFEST, 0o644)
    store.atomic_write_json(d / store.MANIFEST, m)
    store.make_readonly(d)
    assert "complete training without environment steps" in store.validate(
        TRANSPLANT_RUN, write=False).problems


def test_a_transplant_with_step_targets_or_another_source_is_refused(tmp_path):
    import shutil
    contract.install()
    cases = {
        "ckpt_step_targets": [1_000_000, 2_000_000],
        "stop_at_last_step_target": True,
        "warm_start_only": False,
        "warm_start_controller": TRANSPLANT_SOURCE.replace("_s42/", "_s43/"),
    }
    for key, value in cases.items():
        cfg = transplant_config()
        cfg[key] = value
        with pytest.raises(contract.ContractError, match=key):
            _plan_transplant(cfg)
    # The same bytes at another path, and another file at the pinned path's
    # name elsewhere, are both refused.
    copy = tmp_path / "navigate_final.pt"
    shutil.copyfile(TRANSPLANT_SOURCE, copy)
    cfg = transplant_config()
    cfg["warm_start_controller"] = str(copy)
    with pytest.raises(contract.ContractError, match="source checkpoint"):
        _plan_transplant(cfg)
    cfg = transplant_config()
    del cfg["warm_start_controller"]
    with pytest.raises(contract.ContractError, match="warm_start_controller = None"):
        _plan_transplant(cfg)
    # Round 7 item 14: the source is seed 42's checkpoint, so seed 43's id
    # (and config) cannot transplant it.
    cfg = transplant_config()
    cfg["seed"], cfg["arena_stream"] = 43, stream_file(43)
    with pytest.raises(contract.ContractError, match="the pinned source is seed 42's"):
        _plan_transplant(cfg, rid="T2-iw-ahc-noxi-s43")
    assert not (paths.run_dir(TRANSPLANT_RUN) / store.MANIFEST).exists()
    assert not (paths.run_dir("T2-iw-ahc-noxi-s43") / store.MANIFEST).exists()


def test_an_iw_protocol_run_of_the_transplant_plans_with_its_parent():
    """Item 11: iw-protocol takes iw-transplant as a train kind; a test of
    T2-iw-ahc-noxi-s42 names it in pretraining and reads its final file."""
    sha = registered_testset()
    ckpt = make_parent(TRANSPLANT_RUN, kind="iw-transplant")
    tc = store.read_manifest(TRANSPLANT_RUN)["config"]
    for seed, (learner, method) in enumerate((("cloning", "ewc"), ("ppo", "ppo-ewc"))):
        rid = (FROM_TRANSPLANT.replace("--p0", f"--p{seed}")
               .replace("-iw-ewc-", f"-iw-{method}-"))
        s_ = sha if seed == 0 else registered_testset(seed=seed)
        cfg = protocol_config("iw", tc, s_, train_kind="iw-transplant", learner=learner,
                              method=method, pretraining=TRANSPLANT_RUN + "@final")
        store.plan_run(rid, "protocol", {"config": cfg, "testset_hash": s_, "final": True,
                                         "method": method, "contract_kind": "iw-protocol",
                                         "parent_checkpoint": ckpt})
        assert store.validate(rid, write=False).valid, rid
    # A native pretraining's config is not the transplant's.
    bad = protocol_config("iw", iw_config(), sha, train_kind="iw-transplant",
                          pretraining=TRANSPLANT_RUN + "@final")
    with pytest.raises(contract.ContractError, match="warm_start_controller"):
        store.plan_run(FROM_TRANSPLANT.replace("--p0", "--p2"), "protocol",
                       {"config": bad, "testset_hash": sha, "final": True,
                        "contract_kind": "iw-protocol", "parent_checkpoint": ckpt})


def _finished_agenthash_run(root, seed=42, **over):
    """A fake agent_ckpts run directory as Agent-HaSH's trainer left it:
    run.json (done), navigate_final.pt, and update checkpoints."""
    import torch
    src = root / f"navigate_embw_E4a95m2p_gseh_s{seed}"
    src.mkdir(parents=True)
    cfg = agenthash_config()
    cfg["seed"], cfg["save_dir"] = seed, str(src)
    rj = {"status": "done", "finished": "2026-12-02T03:38:25",
          "created": "2026-12-01T22:54:55", "slurm_job_id": "31281722",
          "host": "node3807", "kind": "navigate", "name": src.name,
          "git": {"branch": "worktree-embedding-paper-section", "dirty": False,
                  "sha": "78cb61bc838e21332e6100f7369461792f8b0218"},
          "checkpoints": [{"file": "navigate_u25.pt", "update": 25},
                          {"file": "navigate_u50.pt", "update": 50},
                          {"file": "navigate_final.pt", "update": None}],
          "config": cfg}
    rj.update(over)
    (src / "run.json").write_text(json.dumps(rj))
    for name, steps in (("navigate_u25.pt", 400_000), ("navigate_u50.pt", 800_000)):
        torch.save({"update": int(name[10:-3]), "cum_env_steps": steps}, src / name)
    torch.save({"agent_state_dict": {}}, src / "navigate_final.pt")
    return src


def _snapshot(d):
    return {p.name: (p.stat().st_mtime_ns, p.stat().st_mode, contract.file_sha256(p))
            for p in sorted(d.iterdir())}


def test_a_finished_agenthash_training_is_registered_after_the_fact(tmp_path):
    """Item 3: Agent-HaSH's training, finished before the store, becomes the
    complete store training T1-agenthash-noxi-s42 with its run directory as
    save_dir, run.json's git sha and config, and a flag saying it was
    registered after the fact. Nothing in the run directory changes."""
    contract.install()
    src = _finished_agenthash_run(tmp_path / "agent_ckpts")
    before = _snapshot(src)
    assert cli.main(["register-finished", str(src)]) == 0
    assert _snapshot(src) == before
    rid = "T1-agenthash-noxi-s42"
    m = store.read_manifest(rid)
    rj = json.loads((src / "run.json").read_text())
    assert m["status"] == "complete" and m["config"] == rj["config"]
    assert m["config"]["save_dir"] == str(src)
    assert m["code"]["sha"] == rj["git"]["sha"]
    # Round 7 item 8: run.json's naive local times, as UTC with the offset
    # (EST is UTC-5 in December).
    assert (m["started"], m["ended"]) == ("2026-12-02T03:54:55+00:00",
                                          "2026-12-02T08:38:25+00:00")
    assert (m["slurm_jobs"], m["host"], m["env_steps"]) == (["31281722"], "node3807", 800_000)
    reg = m["registered"]
    assert reg["after_the_fact"] is True and reg["source"] == str(src)
    assert reg["times_read_in"] == "America/New_York" and reg["segments"] == []
    assert reg["run_json_sha256"] == contract.file_sha256(src / "run.json")
    # Round 7 item 4: every checkpoint a T1 id can name, not only the final one.
    assert reg["checkpoint_sha256"] == {
        n: contract.file_sha256(src / n)
        for n in ("navigate_final.pt", "navigate_u25.pt", "navigate_u50.pt")}
    assert reg["env_steps_from"] == "navigate_u50.pt"
    assert [h["status"] for h in m["history"]] == ["planned", "complete"]
    assert "registered after the fact" in m["history"][-1]["reason"]
    assert store.writable_paths(store.run_path(rid)) == []
    assert store.validate(rid).valid
    again = store.register_finished_training(src)              # the same source: no-op
    assert again["registered"] == store.read_manifest(rid)["registered"]
    # A T1 protocol run reads its update checkpoints by u<N>, from the run
    # directory, without naming a pretraining (the id's own training is there).
    sha = registered_testset()
    prot = "T1-agenthash-noxi-s42@u50--10x100--p0"
    cfg = protocol_config("agenthash", rj["config"], sha)
    store.plan_run(prot, "protocol", {"config": cfg, "testset_hash": sha, "final": True,
                                      "contract_kind": "agenthash-protocol",
                                      "parent_checkpoint": str(src / "navigate_u50.pt")})
    assert store.validate(prot, write=False).valid
    sha1 = registered_testset(seed=1)
    with pytest.raises(store.StoreError, match="is not navigate_u50.pt"):
        store.plan_run(prot.replace("--p0", "--p1"), "protocol",
                       {"config": protocol_config("agenthash", rj["config"], sha1),
                        "testset_hash": sha1, "final": True,
                        "contract_kind": "agenthash-protocol",
                        "parent_checkpoint": str(src / "navigate_s8M.pt")})
    assert _snapshot(src) == before
    # The validator checks the registered hashes again: a checkpoint changed
    # or gone since registration fails the training.
    (src / "navigate_u25.pt").write_bytes(b"overwritten")
    v = store.validate(rid, write=False)
    assert any("navigate_u25.pt has sha256" in p and "recorded at registration" in p
               for p in v.problems), v.problems
    (src / "navigate_u25.pt").unlink()
    assert any("navigate_u25.pt no longer exists" in p
               for p in store.validate(rid, write=False).problems)


def test_a_resumed_run_registers_only_if_every_segment_ran_its_code(tmp_path):
    """Round 7 item 4: run.json's segments. Any segment from a dirty tree or
    at another sha is refused; otherwise every segment's job is recorded,
    with its update and start time (UTC)."""
    import torch
    contract.install()
    sha = "78cb61bc838e21332e6100f7369461792f8b0218"

    def seg(job, at, **git):
        return {"resumed_at_update": at, "started": "2026-12-02T01:00:00",
                "slurm_job_id": job, "argv": [],
                "git": {"branch": "b", "dirty": False, "sha": sha, **git}}

    for i, (bad, match) in enumerate((
            (seg("31290001", 400, dirty=True), "segment 2 .*has git dirty True"),
            (seg("31290001", 400, sha="0" * 40), "segment 2 .*ran code '0000"),
            (seg("31290001", 400, dirty=None), "segment 2 .*has git dirty None"))):
        src = _finished_agenthash_run(tmp_path / f"bad{i}",
                                      segments=[seg("31285555", 200), bad])
        with pytest.raises(store.StoreError, match=match):
            store.register_finished_training(src)
    assert not paths.run_dir("T1-agenthash-noxi-s42").exists()
    src = _finished_agenthash_run(tmp_path / "good",
                                  segments=[seg("31285555", 200), seg("31290001", 400)])
    torch.save({"x": 1}, src / "navigate_s16M.pt")             # a step target: nameable
    torch.save({"x": 2}, src / "navigate_best.pt")             # no label names it
    torch.save({"x": 3}, src / "navigate_u050.pt")
    m = store.register_finished_training(src)
    assert m["slurm_jobs"] == ["31281722", "31285555", "31290001"]
    assert m["registered"]["segments"] == [
        {"resumed_at_update": 200, "started": "2026-12-02T06:00:00+00:00",
         "job": "31285555", "sha": sha},
        {"resumed_at_update": 400, "started": "2026-12-02T06:00:00+00:00",
         "job": "31290001", "sha": sha}]
    assert sorted(m["registered"]["checkpoint_sha256"]) == [
        "navigate_final.pt", "navigate_s16M.pt", "navigate_u25.pt", "navigate_u50.pt"]
    assert store.validate("T1-agenthash-noxi-s42").valid
    # A summer time reads at UTC-4.
    assert store._utc_from_run_json("2026-07-01T12:00:00", "t") == "2026-07-01T16:00:00+00:00"
    assert store._utc_from_run_json("2026-07-01T12:00:00+00:00", "t") == (
        "2026-07-01T12:00:00+00:00")


def test_registration_refuses_what_it_cannot_vouch_for(tmp_path):
    contract.install()
    cases = [
        (dict(status="running"), "only a finished run"),
        (dict(finished=None), "only a finished run"),
        (dict(git={"branch": "b", "dirty": True, "sha": "abc"}), "dirty is True"),
        (dict(git={"branch": "b", "dirty": False}), "no git sha"),
        (dict(checkpoints=[{"file": "navigate_final.pt", "update": None}]),
         "lists no checkpoint with an update"),
    ]
    for i, (over, match) in enumerate(cases):
        src = _finished_agenthash_run(tmp_path / f"c{i}", **over)
        before = _snapshot(src)
        with pytest.raises(store.StoreError, match=match):
            store.register_finished_training(src)
        assert _snapshot(src) == before
    src = _finished_agenthash_run(tmp_path / "nofinal")
    (src / "navigate_final.pt").unlink()
    with pytest.raises(store.StoreError, match="navigate_final.pt does not exist"):
        store.register_finished_training(src)
    src = _finished_agenthash_run(tmp_path / "moved")
    rj = json.loads((src / "run.json").read_text())
    rj["config"]["save_dir"] = "/somewhere/else"
    (src / "run.json").write_text(json.dumps(rj))
    with pytest.raises(store.StoreError, match="save_dir '/somewhere/else' is not"):
        store.register_finished_training(src)
    rj["config"]["save_dir"] = str(src)
    rj["config"]["env"]["goal_radius"] = 0.5
    (src / "run.json").write_text(json.dumps(rj))
    with pytest.raises(store.StoreError, match="not the contract's Agent-HaSH"):
        store.register_finished_training(src)
    with pytest.raises(store.StoreError, match="not an absolute path"):
        store.register_finished_training("agent_ckpts/navigate_s42")
    assert not paths.run_dir("T1-agenthash-noxi-s42").exists()
    # Another source for an id the store already holds: refused.
    store.register_finished_training(_finished_agenthash_run(tmp_path / "first"))
    with pytest.raises(store.StoreError, match="already has T1-agenthash-noxi-s42"):
        store.register_finished_training(_finished_agenthash_run(tmp_path / "second"))


def test_a_contract_kind_smoke_protocol_run_names_its_configs_test_set():
    sha = registered_testset()
    other = registered_testset(seed=3)
    rid = "smoke--T2-iw-ewc-noxi-s42@final--10x100--p0"
    f = dict(_protocol_fields(sha), testset_hash=other)
    with pytest.raises(store.StoreError, match="manifest testset_hash"):
        store.plan_run(rid, "smoke", f)
    store.plan_run(rid, "smoke", _protocol_fields(sha))
    assert store.validate(rid, write=False).valid
    text = _around_plan_run(rid, rid, testset_hash=other)
    assert "manifest testset_hash" in text
    # Without a contract kind a smoke run is free to name any set, or none.
    store.plan_run("smoke--T2-iw-ewc-noxi-s42@final--10x100--p1", "smoke",
                   {"config": {}, "testset_hash": other})


def test_plan_run_refuses_fields_that_disagree_with_the_id():
    with pytest.raises(store.StoreError, match="seed = 43"):
        store.plan_run("T2-iw-noxi-s42", "training", {"config": {}, "seed": 43})
    with pytest.raises(store.StoreError, match="model part"):
        store.plan_run("T2-iw-noxi-s42", "training", {"config": {}, "model": "ictx"})
    with pytest.raises(store.StoreError, match="unknown fields"):
        store.plan_run("T2-iw-noxi-s42", "training", {"config": {}, "sede": 42})
    with pytest.raises(store.StoreError, match="config"):
        store.plan_run("T2-iw-noxi-s42", "training", {})


def test_plan_run_refuses_a_complete_id_and_a_different_config():
    rid = "smoke--T2-iw-pre-noxi-s42"
    store.plan_run(rid, "smoke", {"config": {"lr": 1}})
    assert store.plan_run(rid, "smoke", {"config": {"lr": 1}})["status"] == "planned"
    with pytest.raises(store.StoreError, match="different config needs a different id"):
        store.plan_run(rid, "smoke", {"config": {"lr": 2}})
    store.set_status(rid, "running", job="1")
    with pytest.raises(store.StoreError, match="is running"):
        store.plan_run(rid, "smoke", {"config": {"lr": 1}})
    store.set_status(rid, "failed", reason="node failure", cause="lost")
    # Round 9 item 8: planning a failed run again needs the caller's reason.
    with pytest.raises(store.StoreError, match="planning it again is a decision"):
        store.plan_run(rid, "smoke", {"config": {"lr": 1}})
    m = store.plan_run(rid, "smoke", {"config": {"lr": 1}}, reason="node1 failed")
    assert m["status"] == "planned"
    assert [h["status"] for h in m["history"]] == ["planned", "running", "failed", "planned"]
    store.set_status(rid, "running", job="2")
    store.set_status(rid, "complete", env_steps=5)
    with pytest.raises(store.StoreError, match="exists as complete"):
        store.plan_run(rid, "smoke", {"config": {"lr": 1}})


def test_a_rerun_keeps_its_code():
    rid = "smoke--T2-iw-pre-noxi-s42"
    store.plan_run(rid, "smoke", {"config": {}, "code": {"sha": "aaa", "snapshot": "s"}})
    store.set_status(rid, "killed", reason="preempted", cause="signal")
    with pytest.raises(store.StoreError, match="reuses its code"):
        store.plan_run(rid, "smoke", {"config": {}, "code": {"sha": "bbb", "snapshot": "t"}})


def test_plan_run_checks_the_contract_when_given_a_kind():
    contract.install()
    with pytest.raises(contract.ContractError, match="input_goal_in_memory"):
        cfg = iw_config()
        cfg["agent"]["input_goal_in_memory"] = True
        store.plan_run("T2-iw-pre-noxi-s42", "training",
                       {"config": cfg, "contract_kind": "iw-pretrain"})
    with pytest.raises(store.StoreError, match="not a training kind"):
        store.plan_run("T2-iw-pre-noxi-s42", "training",
                       {"config": iw_config(), "contract_kind": "iw-protocol"})
    m = store.plan_run("T2-iw-pre-noxi-s42", "training",
                       {"config": iw_config(), "contract_kind": "iw-pretrain"})
    assert m["contract"]["kind"] == "iw-pretrain"


def test_status_transitions():
    rid = "smoke--T2-iw-pre-noxi-s42"
    store.plan_run(rid, "smoke", {"config": {}})
    with pytest.raises(store.StoreError, match="planned -> complete is not allowed"):
        store.set_status(rid, "complete")
    with pytest.raises(store.StoreError, match="needs a reason"):
        store.set_status(rid, "failed")
    m = store.set_status(rid, "running", job="11", host="h", gpu="A100")
    m = store.set_status(rid, "running", job="12")          # the next chain link
    assert m["slurm_jobs"] == ["11", "12"] and m["gpu"] == "A100"
    m = store.set_status(rid, "complete", env_steps=1234)
    assert m["env_steps"] == 1234 and m["ended"] and m["started"]
    for s in ("running", "failed", "planned", "complete"):
        with pytest.raises(store.StoreError, match="never changes"):
            store.set_status(rid, s, reason="x")


def test_a_complete_run_is_read_only():
    rid = "smoke--T2-iw-pre-noxi-s42"
    store.plan_run(rid, "smoke", {"config": {}})
    d = store.run_path(rid)
    (d / "ckpts").mkdir()
    (d / "ckpts" / "u1.pt").write_bytes(b"x")
    store.link_log(rid, "/nonexistent/slurm.out")
    store.set_status(rid, "running", job="1")
    store.set_status(rid, "complete", env_steps=1)
    assert store.writable_paths(d) == []
    assert os.path.islink(d / "log")
    with pytest.raises(PermissionError):
        (d / "new.txt").write_text("no")


# ---------------------------------------------------------------------------
# Atomic writes
# ---------------------------------------------------------------------------

def test_a_failed_write_leaves_the_old_file_and_no_temporary(tmp_path):
    d = tmp_path / "w"
    p = d / "a.json"
    store.atomic_write_json(p, {"v": 1})

    def boom(f):
        f.write(b"half")
        raise RuntimeError("killed mid-write")

    with pytest.raises(RuntimeError):
        store._atomic(p, boom)
    assert json.loads(p.read_text()) == {"v": 1}
    assert sorted(x.name for x in d.iterdir()) == ["a.json"]


def test_npz_round_trip(tmp_path):
    p = tmp_path / "r.npz"
    store.atomic_write_npz(p, {"x": np.arange(3, dtype=np.int32)})
    with np.load(p) as z:
        assert z["x"].tolist() == [0, 1, 2] and z["x"].dtype == np.int32


# ---------------------------------------------------------------------------
# Heartbeats and the training hook
# ---------------------------------------------------------------------------

class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def test_heartbeat_throttles_and_measures_steps_per_second(tmp_path):
    clock = Clock()
    hb = store.Heartbeat(tmp_path, every_s=120, clock=clock)
    assert hb.beat(update=1, env_steps=100)                  # the first beat writes
    clock.t += 60
    assert not hb.beat(update=2, env_steps=700)
    clock.t += 60
    assert hb.beat(update=3, env_steps=1300)
    rec = json.loads((tmp_path / "heartbeat.json").read_text())
    assert rec["update"] == 3 and rec["env_steps"] == 1300
    assert rec["steps_per_s"] == pytest.approx(1200 / 120)
    assert {"time", "host", "pid", "job"} <= set(rec)
    clock.t += 1
    assert hb.beat(force=True)


def test_training_hook_start_beat_finish(monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "4242")
    contract.install()
    rid = "smoke--T0-toy-noxi-s7"
    store.plan_run(rid, "smoke", {"config": {"anything": 1}})
    hook = store.TrainingHook(store.run_path(rid), every_s=120)
    hook.start({"anything": 1})
    assert hook.open
    m = store.read_manifest(rid)
    assert m["status"] == "running" and m["slurm_jobs"] == ["4242"]
    hb = json.loads((store.run_path(rid) / "heartbeat.json").read_text())
    assert hb["state"] == "running"
    hook.beat(1, 160)
    hook.beat(2, 320)
    hook.finish()
    assert not hook.open and hook.heartbeat._thread is None
    m = store.read_manifest(rid)
    assert (m["status"], m["env_steps"]) == ("complete", 320)
    hb = json.loads((store.run_path(rid) / "heartbeat.json").read_text())
    assert (hb["update"], hb["state"]) == (2, "complete")
    assert store.validate(rid).valid


def test_a_link_exit_leaves_the_run_running_and_writable():
    """B13's LINK_DONE: the status stays running, the heartbeat says
    link_done, and the next link's start picks the run up."""
    contract.install()
    rid = "smoke--T0-toy-noxi-s7"
    store.plan_run(rid, "smoke", {"config": {"anything": 1}})
    d = store.run_path(rid)
    hook = store.TrainingHook(d, every_s=120)
    hook.start({"anything": 1})
    hook.beat(7, 700)
    hook.link_done()
    assert not hook.open
    m = store.read_manifest(rid)
    assert m["status"] == "running" and m["ended"] is None
    assert store.writable_paths(d) != []
    hb = json.loads((d / "heartbeat.json").read_text())
    assert (hb["state"], hb["update"], hb["env_steps"]) == ("link_done", 7, 700)
    nxt = store.TrainingHook(d, every_s=120)
    nxt.start({"anything": 1})
    assert json.loads((d / "heartbeat.json").read_text())["state"] == "running"
    nxt.beat(9, 900)
    nxt.finish()
    assert store.read_manifest(rid)["status"] == "complete"
    assert store.writable_paths(d) == []


def test_the_heartbeat_thread_writes_while_an_update_runs(tmp_path):
    """No beat() from the update loop, yet heartbeat.json keeps changing."""
    import time
    hb = store.Heartbeat(tmp_path, every_s=0.05)
    hb.beat(update=1, env_steps=10, state="running")
    first = json.loads((tmp_path / "heartbeat.json").read_text())["unix"]
    hb.start_thread()
    try:
        deadline = time.time() + 10
        seen = {first}
        while len(seen) < 4 and time.time() < deadline:
            seen.add(json.loads((tmp_path / "heartbeat.json").read_text())["unix"])
            time.sleep(0.01)
    finally:
        hb.stop_thread()
    assert len(seen) >= 4
    rec = json.loads((tmp_path / "heartbeat.json").read_text())
    assert (rec["update"], rec["env_steps"], rec["state"]) == (1, 10, "running")
    assert hb._thread is None


def _tc():
    """A TrainConfig as the store plans one: with its save_dir."""
    from hopfield_nav.config import TrainConfig
    return TrainConfig(save_dir="/somewhere/run")


def _filled(cfg, gain=100.0):
    """cfg after train_navigate's startup fills, as a checkpoint holds it."""
    cfg.encoder_gain, cfg.hopfield.beta = gain, gain
    cfg.agent.encoded_state_dim, cfg.save_dir = 1024, "/somewhere/run"
    return cfg


def test_a_resumed_link_with_a_changed_config_is_refused():
    """Segment fields may differ, and the startup fills may take the values
    the first link recorded; nothing else."""
    contract.install()
    planned = _tc()
    rid = "smoke--T0-toy-noxi-s7"
    store.plan_run(rid, "smoke", {"config": planned})
    d = store.run_path(rid)
    first = store.TrainingHook(d)
    first.start(_tc())
    first.record_derived(_filled(_tc()))
    first.link_done()
    resumed = _filled(_tc())
    resumed.device = "cuda:1"
    nxt = store.TrainingHook(d)
    nxt.start(resumed)                                     # the same run
    nxt.link_done()
    changed = _filled(_tc())
    changed.env.goal_reward = planned.env.goal_reward + 1.0
    changed.ppo.lr = planned.ppo.lr * 2
    with pytest.raises(store.StoreError, match=r"env.goal_reward .*ppo.lr"):
        store.TrainingHook(d).start(changed)
    assert store.config_changes({"encoder_gain": 50.0}, {"encoder_gain": 100.0}) == [
        "encoder_gain (50.0 -> 100.0)"]
    assert store.config_changes({"a": {"b": 1}}, {"a": {"b": 1, "c": 2}}) == [
        "a.c (absent -> 2)"]


def test_the_startup_fills_are_recorded_at_the_first_link():
    contract.install()
    rid = "smoke--T0-toy-noxi-s7"
    store.plan_run(rid, "smoke", {"config": _tc()})
    d = store.run_path(rid)
    hook = store.TrainingHook(d)
    hook.start(_tc())
    assert store.read_manifest(rid)["derived"] is None
    hook.record_derived(_filled(_tc()))
    assert store.read_manifest(rid)["derived"] == {
        "encoder_gain": 100.0, "hopfield.beta": 100.0,
        "agent.encoded_state_dim": 1024, "save_dir": "/somewhere/run"}
    hook.record_derived(_filled(_tc()))            # the same fills: fine
    with pytest.raises(store.StoreError, match=r"encoder_gain \(100.0 -> 50.0\)"):
        hook.record_derived(_filled(_tc(), gain=50.0))
    hook.link_done()
    # Before this change a fill planned as None could take any value later.
    with pytest.raises(store.StoreError, match="encoder_gain"):
        store.TrainingHook(d).start(_filled(_tc(), gain=50.0))


def test_start_refuses_while_another_job_may_still_train_the_run(monkeypatch):
    import time
    contract.install()
    rid = "smoke--T0-toy-noxi-s7"
    store.plan_run(rid, "smoke", {"config": {"anything": 1}})
    d = store.run_path(rid)
    monkeypatch.setenv("SLURM_JOB_ID", "222")

    def heartbeat(state="running", age_min=5.0, job="111"):
        store.atomic_write_json(d / store.HEARTBEAT, {
            "unix": time.time() - 60 * age_min, "state": state, "job": job,
            "host": "node1", "pid": 7})

    alive = {"v": True}
    monkeypatch.setattr(store, "_slurm_job_alive", lambda job: alive["v"])
    heartbeat()
    before = store.read_manifest(rid)
    with pytest.raises(store.RunBusy, match="Slurm job 111"):
        store.TrainingHook(d).start({"anything": 1})
    alive["v"] = None                                      # Slurm cannot tell: refuse
    with pytest.raises(store.RunBusy, match="another process may still"):
        store.TrainingHook(d).start({"anything": 1})
    # A refused start changes nothing, and the busy check comes first: a
    # config that differs from the planned one is not even read.
    with pytest.raises(store.RunBusy):
        store.TrainingHook(d).start({"anything": 2})
    assert store.read_manifest(rid) == before
    for ok in (dict(age_min=25.0), dict(state="link_done"), dict(job="222")):
        heartbeat(**ok)
        hook = store.TrainingHook(d)
        hook.start({"anything": 1})
        hook.link_done()
    alive["v"] = False                                     # Slurm says it is gone
    heartbeat()
    hook = store.TrainingHook(d)
    hook.start({"anything": 1})
    hook.link_done()
    assert json.loads((d / store.HEARTBEAT).read_text())["job"] == "222"


class _Squeue:
    """Stands in for store.slurm_run(["squeue", ...]): each call takes the next
    answer, a (returncode, stdout, stderr) triple or an exception to raise."""

    def __init__(self, *answers):
        self.answers, self.calls = list(answers), 0

    def __call__(self, cmd, **kw):
        import subprocess
        assert cmd[:2] == ["squeue", "-h"] and cmd[-2:] == ["-o", "%A %T"]
        self.calls += 1
        a = self.answers.pop(0)
        if isinstance(a, BaseException):
            raise a
        return subprocess.CompletedProcess(cmd, a[0], a[1], a[2])


ENDED = ("COMPLETED", "CANCELLED", "TIMEOUT", "NODE_FAIL", "FAILED", "PREEMPTED",
         "OUT_OF_MEMORY", "BOOT_FAIL", "DEADLINE", "SPECIAL_EXIT", "REVOKED")
LIVE = ("PENDING", "RUNNING", "COMPLETING", "CONFIGURING", "SUSPENDED", "REQUEUED",
        "REQUEUE_FED", "REQUEUE_HOLD")


def test_squeue_lists_an_ended_job_for_minutes_and_that_reads_as_gone(monkeypatch):
    """squeue keeps an ended job for MinJobAge (120 s here) in its end state;
    only the live states mean its process may still write."""
    import subprocess
    monkeypatch.setattr(store, "SQUEUE_RETRY_S", 0.0)
    for state in ENDED:
        monkeypatch.setattr(store, "slurm_run", _Squeue((0, f"111 {state}\n", "")))
        assert store._slurm_job_alive("111") is False, state
    for state in LIVE:
        monkeypatch.setattr(store, "slurm_run", _Squeue((0, f"111 {state}\n", "")))
        assert store._slurm_job_alive("111") is True, state
    for answer in ((0, "", ""),
                   (1, "", "slurm_load_jobs error: Invalid job id specified\n")):
        monkeypatch.setattr(store, "slurm_run", _Squeue(answer))
        assert store._slurm_job_alive("111") is False, answer
    # squeue fails once, then answers: asked twice.
    sq = _Squeue(subprocess.TimeoutExpired("squeue", 30), (0, "111 RUNNING\n", ""))
    monkeypatch.setattr(store, "slurm_run", sq)
    assert store._slurm_job_alive("111") is True and sq.calls == 2
    # squeue fails twice: it cannot tell.
    sq = _Squeue((1, "", "slurm_load_jobs error: Socket timed out\n"), OSError("no squeue"))
    monkeypatch.setattr(store, "slurm_run", sq)
    assert store._slurm_job_alive("111") is None and sq.calls == 2
    assert store._slurm_job_alive(None) is None


class _NoGPU:
    """Stands in for store._GPU, so a heartbeat on a GPU node does not call
    nvidia-smi in a test about squeue (squeue's answers come from a
    stubbed store.slurm_run since round 15 item 4)."""

    def name(self):
        return None

    def stats(self):
        return {}


def test_a_quick_resubmission_after_the_job_ended_starts(monkeypatch):
    """The watchdog's cancel-and-resubmit: the old job's heartbeat says
    running a minute ago, and squeue still lists the job as CANCELLED. The
    GPU sampler is stubbed (round 13 item 5), so a GPU node runs no
    nvidia-smi here."""
    import time
    monkeypatch.setattr(store, "_GPU", _NoGPU)
    contract.install()
    rid = "smoke--T0-toy-noxi-s7"
    store.plan_run(rid, "smoke", {"config": {"anything": 1}})
    d = store.run_path(rid)
    store.set_status(rid, "running", job="111")
    store.atomic_write_json(d / store.HEARTBEAT, {
        "unix": time.time() - 60, "every_s": 120.0, "state": "running", "job": "111"})
    monkeypatch.setenv("SLURM_JOB_ID", "222")
    for state, busy in (("RUNNING", True), ("CANCELLED", False)):
        monkeypatch.setattr(store, "slurm_run", _Squeue((0, f"111 {state}\n", "")))
        hook = store.TrainingHook(d)
        if busy:
            with pytest.raises(store.RunBusy):
                hook.start({"anything": 1})
        else:
            hook.start({"anything": 1})
            hook.link_done()
    assert store.read_manifest(rid)["slurm_jobs"] == ["111", "222"]


def test_when_squeue_cannot_answer_only_a_stale_heartbeat_lets_a_job_start(monkeypatch):
    """squeue fails twice: a heartbeat under STALE_HEARTBEATS of its own
    intervals old refuses with RunBusy; an older one is a dead job's."""
    import time
    contract.install()
    rid = "smoke--T0-toy-noxi-s7"
    store.plan_run(rid, "smoke", {"config": {"anything": 1}})
    d = store.run_path(rid)
    monkeypatch.setenv("SLURM_JOB_ID", "222")
    monkeypatch.setattr(store, "_slurm_job_alive", lambda job: None)

    def heartbeat(age_min, every_s):
        store.atomic_write_json(d / store.HEARTBEAT, {
            "unix": time.time() - 60 * age_min, "every_s": every_s,
            "state": "running", "job": "111"})

    for age_min, every_s in ((1.0, 120.0), (5.0, 120.0), (7.0, 600.0)):
        heartbeat(age_min, every_s)
        with pytest.raises(store.RunBusy, match="squeue could not say"):
            store.TrainingHook(d).start({"anything": 1})
    assert store.read_manifest(rid)["status"] == "planned"
    heartbeat(7.0, 120.0)                                  # over 3 x 120 s
    hook = store.TrainingHook(d)
    hook.start({"anything": 1})
    hook.link_done()
    rec = json.loads((d / store.HEARTBEAT).read_text())
    assert (rec["job"], rec["every_s"]) == ("222", store.HEARTBEAT_EVERY_S)


def test_an_array_tasks_squeue_line_is_its_own(monkeypatch):
    """Item 7: ``squeue -j`` with an array's base id lists every task; only
    the line whose %A is the job counts."""
    lines = "111 RUNNING\n112 COMPLETED\n113 PENDING\n"
    monkeypatch.setattr(store, "slurm_run", _Squeue((0, lines, "")))
    assert store._squeue_states("112") == ["COMPLETED"]
    monkeypatch.setattr(store, "slurm_run", _Squeue((0, lines, "")))
    assert store._slurm_job_alive("112") is False
    monkeypatch.setattr(store, "slurm_run", _Squeue((0, "111 COMPLETED\n112 RUNNING\n", "")))
    assert store._slurm_job_alive("111") is False
    monkeypatch.setattr(store, "slurm_run", _Squeue((0, "1110 RUNNING\n", "")))
    assert store._squeue_states("111") == []


def _busy_case(monkeypatch, rec=None, me="222"):
    """A planned smoke run with a running heartbeat ``rec`` from another
    writer, and a hook for writer ``me`` (a Slurm job, or None outside Slurm)."""
    import time
    contract.install()
    rid = "smoke--T0-toy-noxi-s7"
    store.plan_run(rid, "smoke", {"config": {"anything": 1}})
    d = store.run_path(rid)
    if rec is not None:
        store.atomic_write_json(d / store.HEARTBEAT, {
            "unix": time.time(), "every_s": 120.0, "state": "running", "job": "111",
            "host": "node1", "pid": 7, **rec})
    if me is None:
        monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    else:
        monkeypatch.setenv("SLURM_JOB_ID", me)
    return rid, d, store.TrainingHook(d)


def test_squeue_decides_whenever_it_answers(monkeypatch):
    """Item 8: a job squeue lists as live is busy however old its heartbeat
    (a suspended job writes nothing); one it lists as ended is gone however
    new. Age decides only when squeue cannot answer."""
    import time
    for state in ("RUNNING", "SUSPENDED", "STOPPED"):
        rid, d, hook = _busy_case(monkeypatch, {"unix": time.time() - 2 * 3600})
        monkeypatch.setattr(store, "_squeue_states", lambda job, s=state: [s])
        with pytest.raises(store.RunBusy, match=f"squeue lists Slurm job 111 in a live state"):
            hook.start({"anything": 1})
        assert store.read_manifest(rid)["status"] == "planned"
        assert not hook.claim_path.exists()
        store.TrainingHook._by_dir.clear()
        import shutil
        shutil.rmtree(d)
    rid, d, hook = _busy_case(monkeypatch, {"unix": time.time() - 10})
    monkeypatch.setattr(store, "_squeue_states", lambda job: ["COMPLETED"])
    hook.start({"anything": 1})
    hook.link_done()
    assert store.read_manifest(rid)["slurm_jobs"] == ["222"]


def _pids():
    """A live pid (a sleeping child) and a dead one (a child that exited and
    was reaped), on this host."""
    import subprocess
    import sys
    live = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    return live, dead.pid


def test_writers_outside_slurm_see_each_other(monkeypatch):
    """Item 9: a heartbeat with no job id from this host is asked by its pid,
    whether or not this writer is in Slurm: a live pid is busy, a dead one is
    gone. From another host it counts as live until it is STALE_HEARTBEATS
    intervals old. The same process's own heartbeat never blocks it."""
    import os
    import shutil
    import socket
    import time
    host = socket.gethostname()
    live, dead = _pids()
    try:
        for me in (None, "222"):
            rid, d, hook = _busy_case(monkeypatch, {"job": None, "host": host,
                                                    "pid": live.pid}, me=me)
            with pytest.raises(store.RunBusy, match=f"pid {live.pid} still runs on {host}"):
                hook.start({"anything": 1})
            store.atomic_write_json(d / store.HEARTBEAT, {
                "unix": time.time(), "every_s": 120.0, "state": "running",
                "job": None, "host": host, "pid": dead})
            hook.start({"anything": 1})
            assert f"pid {dead} no longer runs" in store.read_manifest(rid)["reason"]
            hook.link_done()
            store.atomic_write_json(d / store.HEARTBEAT, {
                "unix": time.time(), "every_s": 120.0, "state": "running",
                "job": None, "host": "elsewhere", "pid": live.pid})
            hook = store.TrainingHook(d)
            with pytest.raises(store.RunBusy, match="cannot be asked about"):
                hook.start({"anything": 1})
            store.atomic_write_json(d / store.HEARTBEAT, {
                "unix": time.time() - 3 * 120.0 - 5, "every_s": 120.0, "state": "running",
                "job": None, "host": "elsewhere", "pid": live.pid})
            hook.start({"anything": 1})
            hook.link_done()
            store.TrainingHook._by_dir.clear()
            shutil.rmtree(d)
    finally:
        live.kill()
        live.wait()
    rid, d, hook = _busy_case(monkeypatch, {"job": None, "host": host,
                                            "pid": os.getpid()}, me=None)
    hook.start({"anything": 1})                            # its own heartbeat
    hook.link_done()


def test_two_processes_of_one_job_are_two_writers(monkeypatch):
    """Round 7 item 9: the same Slurm job and requeue count is not enough to
    be the same writer. Another live process of this job on this host is
    busy, a dead one is gone, and a requeue (a higher SLURM_RESTART_COUNT)
    ended every earlier process of the job."""
    import socket
    import time
    host = socket.gethostname()
    live, dead = _pids()
    try:
        rid, d, hook = _busy_case(monkeypatch, {"job": "222", "restart": 0, "host": host,
                                                "pid": live.pid}, me="222")
        monkeypatch.setattr(store, "_squeue_states", lambda job: pytest.fail("asked squeue"))
        assert hook.me["restart"] == 0
        assert not store._same_writer(json.loads((d / store.HEARTBEAT).read_text()), hook.me)
        with pytest.raises(store.RunBusy, match=f"pid {live.pid} of this Slurm job 222 still runs"):
            hook.start({"anything": 1})
        store.atomic_write_json(d / store.HEARTBEAT, {
            "unix": time.time(), "every_s": 120.0, "state": "running", "job": "222",
            "restart": 0, "host": host, "pid": dead})
        hook.start({"anything": 1})
        assert "of this Slurm job 222 no longer runs" in store.read_manifest(rid)["reason"]
        hook.link_done()
        # The same job requeued: its earlier processes are gone, even a pid
        # that exists now.
        store.atomic_write_json(d / store.HEARTBEAT, {
            "unix": time.time(), "every_s": 120.0, "state": "running", "job": "222",
            "restart": 0, "host": host, "pid": live.pid})
        monkeypatch.setenv("SLURM_RESTART_COUNT", "1")
        again = store.TrainingHook(d)
        again.start({"anything": 1})
        assert "Slurm requeued job 222 since it wrote (restart 0 -> 1)" in (
            store.read_manifest(rid)["reason"])
        again.link_done()
        # Another node of this job cannot be asked: its record's age decides.
        store.atomic_write_json(d / store.HEARTBEAT, {
            "unix": time.time(), "every_s": 120.0, "state": "running", "job": "222",
            "restart": 1, "host": "othernode", "pid": live.pid})
        with pytest.raises(store.RunBusy, match="another node of this Slurm job 222"):
            store.TrainingHook(d).start({"anything": 1})
    finally:
        live.kill()
        live.wait()


def test_any_error_in_the_liveness_check_counts_as_busy(monkeypatch):
    """Item 1 (a), (b): an unreadable heartbeat (ESTALE), and squeue failing
    with an every_s that is not a number, refuse the start with RunBusy and
    change nothing; so does a heartbeat that is not JSON."""
    import errno
    import pathlib
    monkeypatch.setattr(store, "SQUEUE_RETRY_S", 0.0)
    rid, d, hook = _busy_case(monkeypatch, {})
    real = pathlib.Path.read_text

    def stale(self, *a, **k):
        if self.name == store.HEARTBEAT:
            raise OSError(errno.ESTALE, "Stale file handle")
        return real(self, *a, **k)

    monkeypatch.setattr(pathlib.Path, "read_text", stale)
    before = store.read_manifest(rid)
    with pytest.raises(store.RunBusy, match="Stale file handle"):
        hook.start({"anything": 1})
    monkeypatch.setattr(pathlib.Path, "read_text", real)
    store.atomic_write_json(d / store.HEARTBEAT, {
        "unix": 0, "every_s": "two minutes", "state": "running", "job": "111"})
    monkeypatch.setattr(store, "_squeue_states", lambda job: None)
    with pytest.raises(store.RunBusy, match="could not tell"):
        hook.start({"anything": 1})
    (d / store.HEARTBEAT).write_text("{not json")
    with pytest.raises(store.RunBusy, match="could not tell"):
        hook.start({"anything": 1})
    assert store.read_manifest(rid) == before
    assert not hook.claim_path.exists()


def test_fail_before_start_leaves_a_live_writers_run_alone(monkeypatch):
    """Item 1: ``fail`` from a hook that never started records nothing while
    another writer may be live (its running heartbeat, its claim, or a read
    error), asks Slurm nothing, and records the failure when nobody else is
    there or the claim judged the other writer ended."""
    import time
    rid, d, hook = _busy_case(monkeypatch, {})
    monkeypatch.setattr(store, "_squeue_states", lambda job: pytest.fail("asked squeue"))
    before = store.read_manifest(rid)
    hook.fail("ValueError: bad config")
    assert store.read_manifest(rid) == before
    (d / store.HEARTBEAT).write_text("{not json")
    hook.fail("ValueError: bad config")
    assert store.read_manifest(rid) == before
    (d / store.HEARTBEAT).unlink()
    other = store.TrainingHook(d)
    other.me = {"job": "333", "host": "node2", "pid": 9}
    other.claim()                                          # 333 holds the claim
    hook.fail("ValueError: bad config")
    assert store.read_manifest(rid) == before and other.claim_path.exists()
    other._release_claim()
    hook.fail("ValueError: bad config")                    # nobody else: recorded
    assert store.read_manifest(rid)["status"] == "failed"
    # A running heartbeat the claim judged ended does not hold the failure back.
    store.plan_run(rid, "smoke", {"config": {"anything": 1}}, reason="test: rerun")
    store.atomic_write_json(d / store.HEARTBEAT, {
        "unix": time.time(), "every_s": 120.0, "state": "running", "job": "111"})
    monkeypatch.setattr(store, "_squeue_states", lambda job: ["CANCELLED"])
    late = store.TrainingHook(d)
    late.claim()
    late.fail("ValueError: bad config")
    m = store.read_manifest(rid)
    assert (m["status"], m["reason"]) == ("failed", "ValueError: bad config")
    assert not late.claim_path.exists()


def test_the_start_claim_closes_the_window_before_the_first_heartbeat(monkeypatch):
    """Item 2, the reviewer's pause: job A stops inside _id_problems, after
    the busy check and before its first heartbeat; job B starts meanwhile.
    B is refused by A's claim, and the history reads planned, running."""
    import threading
    rid, d, _ = _busy_case(monkeypatch, None, me="111")
    a = store.TrainingHook(d)
    monkeypatch.setenv("SLURM_JOB_ID", "222")
    b = store.TrainingHook(d)
    monkeypatch.setattr(store, "_squeue_states",
                        lambda job: ["RUNNING"] if job in ("111", "222") else [])
    entered, gate = threading.Event(), threading.Event()
    real = store._id_problems

    def paused(rid_, m):
        if threading.current_thread().name == "job-A":
            entered.set()
            assert gate.wait(30)
        return real(rid_, m)

    monkeypatch.setattr(store, "_id_problems", paused)
    errors = []

    def start_a():
        try:
            a.start({"anything": 1})
        except BaseException as exc:                       # noqa: BLE001
            errors.append(exc)

    t = threading.Thread(target=start_a, name="job-A")
    t.start()
    try:
        assert entered.wait(30)
        claim = json.loads(a.claim_path.read_text())
        assert claim["job"] == "111"
        with pytest.raises(store.RunBusy, match=r"Slurm job 111 \(host .*\) holds the start claim"):
            b.start({"anything": 1})
        assert store.read_manifest(rid)["status"] == "planned"
    finally:
        gate.set()
        t.join(30)
    assert not errors
    assert not a.claim_path.exists()                       # gone at the first heartbeat
    m = store.read_manifest(rid)
    assert [h["status"] for h in m["history"]] == ["planned", "running"]
    assert m["slurm_jobs"] == ["111"]
    with pytest.raises(store.RunBusy, match="heartbeat .* written by Slurm job 111"):
        b.start({"anything": 1})
    a.finish(env_steps=10)
    assert [h["status"] for h in store.read_manifest(rid)["history"]] == [
        "planned", "running", "complete"]


def test_the_busy_check_runs_again_just_before_the_status_moves(monkeypatch):
    """Item 2: a running heartbeat from a live writer that appears while the
    start checks the config (one that did not take the claim) stops the
    start before set_status; the claim goes with it."""
    import time
    rid, d, hook = _busy_case(monkeypatch, None, me="222")
    monkeypatch.setattr(store, "_squeue_states", lambda job: ["RUNNING"])
    real = store._id_problems

    def sneak(rid_, m):
        store.atomic_write_json(d / store.HEARTBEAT, {
            "unix": time.time(), "every_s": 120.0, "state": "running", "job": "333"})
        return real(rid_, m)

    monkeypatch.setattr(store, "_id_problems", sneak)
    with pytest.raises(store.RunBusy, match="Slurm job 333"):
        hook.start({"anything": 1})
    assert store.read_manifest(rid)["status"] == "planned"
    assert not hook.claim_path.exists()


def test_a_stale_claim_is_judged_by_the_same_rule(monkeypatch):
    """A claim left by a writer that died before its first heartbeat: taken
    over once squeue says its job ended, or, outside Slurm or with squeue
    silent, once it is STALE_HEARTBEATS intervals old. An unreadable claim is
    dated by its file."""
    import os
    import time
    rid, d, hook = _busy_case(monkeypatch, None, me="222")
    claim = d / store.CLAIM

    def write_claim(**rec):
        claim.write_text(json.dumps({"job": "111", "host": "node1", "pid": 7,
                                     "unix": time.time(), "every_s": 120.0,
                                     "token": "t1", **rec}))

    write_claim()
    monkeypatch.setattr(store, "_squeue_states", lambda job: ["PENDING"])
    with pytest.raises(store.RunBusy, match=r"Slurm job 111 \(host .*\) holds the start claim"):
        hook.claim()
    assert json.loads(claim.read_text())["token"] == "t1"   # left as it was
    monkeypatch.setattr(store, "_squeue_states", lambda job: [])
    hook.claim()
    assert json.loads(claim.read_text())["job"] == "222"
    hook._release_claim()
    assert not claim.exists()
    write_claim(job=None, pid=os.getpid() + 1)
    with pytest.raises(store.RunBusy, match="outside Slurm"):
        hook.claim()
    write_claim(job=None, pid=os.getpid() + 1, unix=time.time() - 400)
    hook.claim()
    hook._release_claim()
    claim.write_text("")                                   # died between create and write
    with pytest.raises(store.RunBusy, match="holds the start claim"):
        hook.claim()
    old = time.time() - 400
    os.utime(claim, (old, old))
    hook.start({"anything": 1})
    hook.link_done()
    assert not claim.exists()
    assert store.read_manifest(rid)["status"] == "running"


def test_a_complete_run_is_not_claimed(monkeypatch):
    rid, d, hook = _busy_case(monkeypatch, None)
    store.set_status(rid, "running", job="111")
    store.set_status(rid, "complete")
    with pytest.raises(store.StoreError, match="complete run never changes"):
        hook.claim()
    assert not hook.claim_path.exists()


def test_a_takeover_that_cannot_be_judged_is_busy(monkeypatch):
    """Round 7 item 10: the takeover runs inside the claim loop's error
    handling. Another process taking the claim over (TAKEOVER held) is busy;
    a TAKEOVER left by a dead holder is removed after TAKEOVER_STALE_S and
    the claim taken; a claim that changed while it was judged is left alone;
    an OSError while removing it is busy. Round 8 item 4: a claim found
    changed once renamed aside is put back."""
    import os
    import time
    rid, d, hook = _busy_case(monkeypatch, None, me="222")
    claim, lock = d / store.CLAIM, d / store.TAKEOVER

    def dead_claim(token="t1"):
        claim.write_text(json.dumps({"job": "111", "restart": 0, "host": "node1",
                                     "pid": 7, "unix": time.time(), "every_s": 120.0,
                                     "token": token}))

    monkeypatch.setattr(store, "_squeue_states", lambda job: [])   # 111 has ended
    dead_claim()
    lock.write_text("")
    with pytest.raises(store.RunBusy, match="another process is taking the start claim"):
        hook.claim()
    assert json.loads(claim.read_text())["token"] == "t1" and lock.exists()
    old = time.time() - store.TAKEOVER_STALE_S - 5
    os.utime(lock, (old, old))
    hook.claim()                                           # stale lock gone, claim taken
    assert json.loads(claim.read_text())["job"] == "222" and not lock.exists()
    hook._release_claim()
    # The claim changes between the judgement and the removal.
    dead_claim()
    real = hook._read_claim
    calls = {"n": 0}

    def changing(path):
        calls["n"] += 1
        if calls["n"] == 2:                                # the re-read under TAKEOVER
            dead_claim(token="t2")
        return real(path)

    monkeypatch.setattr(hook, "_read_claim", changing)
    with pytest.raises(store.RunBusy, match="changed while this process judged it"):
        hook.claim()
    assert json.loads(claim.read_text())["token"] == "t2" and not lock.exists()
    # The claim changes between the re-read and the rename: put back.
    calls["n"] = 0

    def after_rename(path):
        calls["n"] += 1
        rec = real(path)
        if calls["n"] == 3:                                # the renamed file
            rec = dict(rec, token="t3")
        return rec

    monkeypatch.setattr(hook, "_read_claim", after_rename)
    with pytest.raises(store.RunBusy, match="changed while this process took it over; put back"):
        hook.claim()
    assert json.loads(claim.read_text())["token"] == "t2" and not lock.exists()
    assert sorted(x.name for x in d.iterdir() if x.name.startswith(store.CLAIM)) == [store.CLAIM]
    monkeypatch.setattr(hook, "_read_claim", real)
    real_rename = os.rename

    def eio(src, dst, *a, **k):
        if str(src) == str(claim):
            raise OSError(5, "Input/output error")
        return real_rename(src, dst, *a, **k)

    monkeypatch.setattr(os, "rename", eio)
    with pytest.raises(store.RunBusy, match="could not tell whether the start claim"):
        hook.claim()
    monkeypatch.setattr(os, "rename", real_rename)
    assert json.loads(claim.read_text())["token"] == "t2" and not lock.exists()
    assert store.read_manifest(rid)["status"] == "planned"


def test_a_hook_that_never_claimed_does_not_own_an_empty_claim(monkeypatch):
    """Round 7 item 11: an unreadable claim has token None, and a hook that
    holds no claim (its own token None) must not read it as its own; fail()
    then leaves the run to whoever made the claim."""
    rid, d, hook = _busy_case(monkeypatch, None, me="222")
    (d / store.CLAIM).write_text("")                       # created, not yet written
    assert hook._claim is None
    assert "holds the start claim" in hook._other_may_be_live()
    before = store.read_manifest(rid)
    hook.fail("ValueError: bad config")
    assert store.read_manifest(rid) == before and (d / store.CLAIM).exists()


def test_a_link_killed_without_link_done_is_taken_over_and_resumed(monkeypatch, tmp_path):
    """Round 7 item 7, the hook's side. A link killed by SIGKILL, the OOM
    killer or a node failure leaves the run running with a running heartbeat
    from a job that has ended. The next link (pm launch --resume, another
    job) takes it over once squeue says that job ended, continues from the
    resume point, and records the interruption in its history; the run can
    still end complete. A requeue under the same job id (a higher
    SLURM_RESTART_COUNT) does the same without asking squeue."""
    import time
    rid, d, first = _busy_case(monkeypatch, None, me="111")
    first.start({"anything": 1})
    first.beat(3, 300)
    first.heartbeat.beat(force=True)                       # its last heartbeat: update 3
    resume = tmp_path / "latest.pt"
    resume.write_bytes(b"resume point")
    # The hard kill: nothing more from job 111. Job 222 starts while squeue
    # still lists 111 as running (busy), then once it lists it ended.
    monkeypatch.setenv("SLURM_JOB_ID", "222")
    states = {"111": ["RUNNING"]}
    monkeypatch.setattr(store, "_squeue_states", lambda job: states.get(job, []))
    with pytest.raises(store.RunBusy, match="squeue lists Slurm job 111 in a live state"):
        store.TrainingHook(d).start({"anything": 1}, resume_from=resume)
    states["111"] = ["NODE_FAIL"]
    nxt = store.TrainingHook(d)
    nxt.start({"anything": 1}, resume_from=resume)
    m = store.read_manifest(rid)
    why = m["history"][-1]["reason"]
    assert m["status"] == "running" and m["slurm_jobs"] == ["111", "222"]
    assert why.startswith("Slurm job 111 (host ")
    assert "stopped without LINK_DONE after update 3" in why
    assert "Slurm job 111 has ended" in why and why.endswith(f"resumed from {resume}")
    # Killed again; Slurm requeues it under the same job id.
    nxt.beat(5, 500)
    nxt.heartbeat.beat(force=True)
    monkeypatch.setenv("SLURM_RESTART_COUNT", "1")
    monkeypatch.setattr(store, "_squeue_states", lambda job: pytest.fail("asked squeue"))
    again = store.TrainingHook(d)
    again.start({"anything": 1}, resume_from=resume)
    why = store.read_manifest(rid)["history"][-1]["reason"]
    assert "Slurm requeued job 222 since it wrote (restart 0 -> 1)" in why
    again.beat(9, 900)
    again.finish()
    m = store.read_manifest(rid)
    assert [h["status"] for h in m["history"]] == ["planned", "running", "running",
                                                   "running", "complete"]
    assert m["slurm_jobs"] == ["111", "222"] and m["env_steps"] == 900
    assert store.validate(rid).valid


def test_a_failed_or_killed_run_runs_again_only_from_its_resume_point(monkeypatch, tmp_path):
    """Round 7 item 7 and round 8 item 2: failed or killed -> running only
    for a continuation whose resume point exists, whose config is the planned
    one, and that someone decided on (`pm resume RUN --reason`): a one-shot
    mark naming who, when and why, which the next continuation consumes and
    its history entry records. Otherwise the run is planned again first, a
    logged rerun."""
    import getpass
    import socket
    rid, d, hook = _busy_case(monkeypatch, None, me="111")
    hook.start({"anything": 1})
    hook.fail("KeyboardInterrupt: ", status="killed")
    before = store.read_manifest(rid)
    monkeypatch.setenv("SLURM_JOB_ID", "222")
    with pytest.raises(store.StoreError, match=r"is killed .*\(--continue_from\), and none "
                       r"was given, or after it is planned again \(pm plan --rerun\)"):
        store.TrainingHook(d).start({"anything": 1})
    with pytest.raises(store.StoreError, match="the resume point .* does not exist"):
        store.TrainingHook(d).start({"anything": 1}, resume_from=tmp_path / "gone.pt")
    resume = tmp_path / "latest.pt"
    resume.write_bytes(b"resume point")
    cmd = re.escape(f'`pm resume {rid} --reason "..."` first')
    with pytest.raises(store.StoreError, match="running it again is a decision: record it "
                       "with " + cmd):
        store.TrainingHook(d).start({"anything": 1}, resume_from=resume)
    # set_status itself enforces it (item 10), with or without the resume point.
    with pytest.raises(store.StoreError, match="record it with " + cmd):
        store.set_status(rid, "running", job="222", resume_from=resume)
    with pytest.raises(store.StoreError, match="and none was given"):
        store.set_status(rid, "running", job="222")
    with pytest.raises(store.StoreError, match="needs a reason"):
        store.mark_resume(rid, "  ")
    assert cli.main(["resume", rid, "--reason", "Ctrl-C by mistake; same config"]) == 0
    mark = json.loads((d / store.RESUME_MARK).read_text())
    assert mark["by"] == f"{getpass.getuser()}@{socket.gethostname()}"
    assert mark["job"] == "222" and mark["answers"]["status"] == "killed"
    with pytest.raises(store.StoreError, match="already has a resume mark for this failure"):
        store.mark_resume(rid, "again")
    with pytest.raises(store.StoreError, match="differs from the planned one"):
        store.TrainingHook(d).start({"anything": 2}, resume_from=resume)
    assert store.read_manifest(rid) == before and not (d / store.CLAIM).exists()
    nxt = store.TrainingHook(d)
    nxt.start({"anything": 1}, resume_from=resume)
    m = store.read_manifest(rid)
    assert m["history"][-1]["reason"] == (
        f"resumed from {resume} after it was killed (KeyboardInterrupt: ); pm resume by "
        f"{mark['by']} at {mark['time']}: Ctrl-C by mistake; same config")
    assert m["history"][-1]["resume"] == {
        "from": str(resume), "by": mark["by"], "job": "222", "time": mark["time"],
        "reason": "Ctrl-C by mistake; same config"}
    assert not (d / store.RESUME_MARK).exists()            # consumed
    with pytest.raises(store.StoreError, match="is running; pm resume answers a failed"):
        store.mark_resume(rid, "not stopped")
    nxt.fail("RuntimeError: CUDA error: an illegal memory access")
    # A new failure needs a new mark; an old mark answers the earlier failure.
    store.atomic_write_json(d / store.RESUME_MARK, mark)
    with pytest.raises(store.StoreError, match="answers an earlier failure, not this one"):
        store.TrainingHook(d).start({"anything": 1}, resume_from=resume)
    (d / store.RESUME_MARK).unlink()
    with pytest.raises(store.StoreError, match="is failed .*pm plan --rerun"):
        store.TrainingHook(d).start({"anything": 1})
    m = store.plan_run(rid, "smoke", {"config": {"anything": 1}},
                       reason="the GPU on node1 is bad (ticket 123)")
    assert m["status"] == "planned"
    assert m["history"][-1]["reason"] == (
        "planned again after failed (RuntimeError: CUDA error: an illegal memory "
        "access): the GPU on node1 is bad (ticket 123)")
    store.TrainingHook(d).start({"anything": 1})
    assert store.read_manifest(rid)["status"] == "running"


def test_record_code_writes_the_launch_code_once():
    """Round 7 item 5: the launcher records the snapshot's code after pm plan.
    The same sha again is a no-op; another sha, or a run that is running or
    complete, is refused."""
    rid = "smoke--T0-toy-noxi-s7"
    store.plan_run(rid, "smoke", {"config": {}})
    assert store.read_manifest(rid)["code"] == {"sha": None, "snapshot": None}
    code = {"sha": "a" * 40, "snapshot": "/snap/pm-a", "branch": "pm-wave1", "dirty": False}
    m = store.record_code(rid, code)
    assert m["code"] == code and store.read_manifest(rid)["code"] == code
    assert store.record_code(rid, dict(code, snapshot="/elsewhere"))["code"] == code
    with pytest.raises(store.StoreError, match="a rerun reuses its code"):
        store.record_code(rid, dict(code, sha="b" * 40))
    with pytest.raises(store.StoreError, match="needs the code's sha"):
        store.record_code(rid, {"sha": None})
    other = "smoke--T0-toy-noxi-s8"
    store.plan_run(other, "smoke", {"config": {}})
    store.set_status(other, "running", job="1")
    with pytest.raises(store.StoreError, match="is running; its code is recorded before"):
        store.record_code(other, code)
    store.set_status(other, "killed", reason="preempted", cause="signal")
    assert store.record_code(other, code)["code"] == code   # before its rerun


def test_validate_all_lists_the_store_once(monkeypatch, capsys):
    """Round 7 item 14: the validator reads each protocol run's recorded
    parent, so pm validate --all lists the run directories once, however many
    protocol runs there are."""
    contract_protocol_run()
    contract_protocol_run(PAPER_RUN.replace("--p0", "--p1"))
    real, calls = store.all_runs, {"n": 0}

    def counted():
        calls["n"] += 1
        return real()

    monkeypatch.setattr(store, "all_runs", counted)
    assert cli.main(["validate", "--all", "--no-write"]) == 0
    assert calls["n"] == 1
    assert "3 valid, 0 invalid" in capsys.readouterr().out


def test_a_heartbeat_write_error_is_logged_not_raised(tmp_path, monkeypatch, capsys):
    import time
    real = store.atomic_write_json
    broken = {"v": True}

    def write(path, obj):
        if broken["v"]:
            raise OSError(28, "No space left on device")
        real(path, obj)

    monkeypatch.setattr(store, "atomic_write_json", write)
    hb = store.Heartbeat(tmp_path, every_s=0.05)
    assert hb.beat(update=1, env_steps=10) is False
    assert "No space left on device" in capsys.readouterr().err
    hb.start_thread()
    try:
        time.sleep(0.3)                                    # the thread keeps trying
        broken["v"] = False
        deadline = time.time() + 10
        while not (tmp_path / "heartbeat.json").exists() and time.time() < deadline:
            time.sleep(0.02)
    finally:
        hb.stop_thread()
    assert json.loads((tmp_path / "heartbeat.json").read_text())["update"] == 1


def test_training_hook_fail_and_contract_refusal():
    contract.install()
    rid = "T2-iw-pre-noxi-s42"
    store.plan_run(rid, "training", {"config": iw_config(), "contract_kind": "iw-pretrain"})
    hook = store.TrainingHook(store.run_path(rid))
    bad = iw_config()
    bad["env"]["goal_radius"] = 0.5
    with pytest.raises(contract.ContractError, match="env.goal_radius"):
        hook.start(bad)
    hook.fail("ContractError: env.goal_radius")
    m = store.read_manifest(rid)
    assert (m["status"], m["reason"]) == ("failed", "ContractError: env.goal_radius")
    hook.fail("again")                                       # already ended: no change
    assert store.read_manifest(rid)["reason"] == "ContractError: env.goal_radius"


def test_hook_without_a_manifest_refuses_to_start(tmp_path):
    hook = store.TrainingHook(tmp_path / "nowhere")
    with pytest.raises(store.StoreError, match="plan the run first"):
        hook.start({})
    hook.fail("x")                                           # nothing to record


def test_for_dir_shares_one_hook_per_directory(tmp_path):
    a = store.TrainingHook.for_dir(tmp_path / "r")
    assert store.TrainingHook.for_dir(str(tmp_path / "r")) is a


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------

def _planned_protocol(rid="smoke--T2-iw-ewc-noxi-s42@final--3x2--p0"):
    contract.install()
    store.plan_run(rid, "smoke", {"config": {"blockend_episodes": 4}})
    return rid


def test_records_are_checked_against_the_schema():
    rid = _planned_protocol()
    store.write_record(rid, store.BLOCKEND, synthetic_blockend())
    store.write_record(rid, store.PER_UPDATE, synthetic_per_update())
    cases = []
    r = synthetic_blockend(); r["steps"] = r["steps"].astype(np.int64); cases.append((r, "dtype"))
    r = synthetic_blockend(); r["reached"] = r["reached"][:, :, :3]; cases.append((r, "axis 2"))
    r = synthetic_blockend(); r["reached"][0, 1, 0] = True; cases.append((r, "before an arena arrives"))
    r = synthetic_blockend(); r["steps"][1, 1, 0] = 101; cases.append((r, "outside"))
    r = synthetic_blockend(); r["path_len"][2, 0, 1] = np.nan; cases.append((r, "finite"))
    r = synthetic_blockend(); r["arena_ids"][:] = [1, 1, 2]; cases.append((r, "distinct"))
    r = synthetic_blockend(); del r["optimal_len"]; cases.append((r, "missing arrays"))
    for rec, msg in cases:
        with pytest.raises(store.StoreError, match=msg):
            store.write_record(rid, store.BLOCKEND, rec)
    p = synthetic_per_update(); p["block"][:] = [0, 0, 1, 2, 2, 2]
    with pytest.raises(store.StoreError, match="2 updates"):
        store.write_record(rid, store.PER_UPDATE, p)
    p = synthetic_per_update(); p["store_steps"][0] = 201
    with pytest.raises(store.StoreError, match="store_steps"):
        store.write_record(rid, store.PER_UPDATE, p)
    p = synthetic_per_update(); p["eval_reached"][0, 2] = True
    with pytest.raises(store.StoreError, match="before an arena arrives"):
        store.write_record(rid, store.PER_UPDATE, p)


def test_records_only_for_open_protocol_runs():
    store.plan_run("smoke--T2-iw-pre-noxi-s42", "smoke", {"config": {}})
    with pytest.raises(store.StoreError, match="training run"):
        store.write_record("smoke--T2-iw-pre-noxi-s42", store.BLOCKEND,
                           synthetic_blockend())
    rid = complete_protocol_run()
    with pytest.raises(store.StoreError, match="never change"):
        store.write_record(rid, store.BLOCKEND, synthetic_blockend())


# ---------------------------------------------------------------------------
# The validator
# ---------------------------------------------------------------------------

def test_a_complete_scored_run_validates_and_records_its_verdict():
    rid = contract_protocol_run()
    score.score(rid)
    v = store.validate(rid)
    assert v.valid, v.problems
    m = store.read_manifest(rid)
    assert m["validation"]["verdict"] == "valid"
    assert store.writable_paths(store.run_path(rid)) == []
    assert cli.main(["validate", rid]) == 0


def test_the_validator_catches_tampering():
    rid = contract_protocol_run()
    score.score(rid)
    d = store.run_path(rid)
    m = store.read_manifest(rid)
    m["config"]["blockend_episodes"] = 21
    store.write_into_run(d, store.MANIFEST, lambda p: store.atomic_write_json(p, m))
    s = json.loads((d / store.SUMMARY).read_text())
    s["ACC"] = 0.99
    store.write_into_run(d, store.SUMMARY, lambda p: store.atomic_write_json(p, s))
    os.chmod(d / store.BLOCKEND, 0o664)
    v = store.validate(rid)
    text = "\n".join(v.problems)
    assert not v.valid
    assert "config hashes to" in text
    assert "ACC is 0.99" in text
    assert "writable" not in text                          # a warning (round 16 item 6)
    assert any("complete but writable" in w and store.BLOCKEND in w for w in v.warnings)
    assert "axis 2 (E) is 20, expected 21" in text
    assert "blockend_episodes" in text                     # and the contract says 20


def test_validator_on_a_missing_record_and_a_failed_run():
    rid = _planned_protocol()
    store.set_status(rid, "running", job="1")
    store.write_record(rid, store.BLOCKEND, synthetic_blockend())
    store.set_status(rid, "complete")
    v = store.validate(rid)
    assert any("without per_update.npz" in p for p in v.problems)
    rid2 = _planned_protocol("smoke--T2-iw-ewc-noxi-s42@final--3x2--p1")
    store.set_status(rid2, "failed", reason="out of memory", cause="raised")
    assert store.validate(rid2).valid                  # its record is consistent
    assert store.read_manifest(rid2)["validation"]["verdict"] == "valid"


def test_validator_checks_contract_runs_against_the_contract():
    sha = registered_testset()
    rid = "T2-iw-ewc-pre-noxi-s42@final--10x100--p0"
    ckpt = parent_checkpoint(rid)
    cfg = protocol_config("iw", parent_config(rid), sha, pretraining=pretraining(rid))
    store.plan_run(rid, "protocol", {"config": cfg, "testset_hash": sha, "final": True,
                                     "method": "ewc", "contract_kind": "iw-protocol",
                                     "parent_checkpoint": ckpt})
    assert store.validate(rid, write=False).valid
    d = store.run_path(rid)
    m = store.read_manifest(rid)
    m["config"]["sampled"] = False
    m["config_hash"] = store.config_hash(m["config"])
    store.atomic_write_json(d / store.MANIFEST, m)
    v = store.validate(rid, write=False)
    assert any("sampled" in p for p in v.problems)
    assert store.read_manifest(rid)["validation"] is None    # running/planned: not written


# ---------------------------------------------------------------------------
# The index and the loader
# ---------------------------------------------------------------------------

def test_index_keeps_every_run_and_the_loader_reads_it(capsys):
    rid = contract_protocol_run()
    score.score(rid)
    store.validate(rid)
    rid2 = contract_protocol_run("T2-iw-ewc-pre-xi-s42@final--10x10--p0", complete=False)
    store.set_status(rid2, "killed", reason="preempted", cause="signal")
    store.validate(rid2)
    # Each protocol run's pretraining is a complete store training
    # (T2-iw-pre-noxi-s42, -xi-s42).
    bad = paths.run_dir("T9-broken-noxi-s1")
    bad.mkdir(parents=True)
    (bad / "manifest.json").write_text("{not json")
    assert cli.main(["index"]) == 0
    df = results.runs()
    assert len(df) == 5
    assert set(df["status"]) == {"complete", "killed", "unreadable"}
    assert df.set_index("run_id").loc[rid2, "reason"] == "preempted"
    assert results.runs(kind="protocol", arm="xi")["run_id"].tolist() == [rid2]
    assert results.runs(schedule=10, n_arenas=10, valid=True)["run_id"].tolist() == [rid, rid2]
    assert set(df["model"].dropna()) == {"iw"}
    assert results.runs(kind="protocol", seed=[42], status="complete")["run_id"].tolist() == [rid]
    assert df.attrs["index_sha256"] == results.index_sha256()


def test_loader_reads_one_run_and_tidy_table():
    """On the hand-scored 3-arena record, which runs under a smoke id."""
    rid = complete_protocol_run()
    score.score(rid)
    store.validate(rid)
    store.write_index(nonpaper=True)
    assert results.blockend(rid)["reached"].shape == (3, 3, 4)
    assert results.per_update(rid)["block"].tolist() == [0, 0, 1, 1, 2, 2]
    assert results.summary(rid)["ACC"] == pytest.approx(0.5)
    t = results.table(model="iw", n=3, schedule=2, nonpaper=True)
    assert len(t) == 5 + 3 + 3
    acc = t[(t.metric == "ACC")]
    assert acc["value"].tolist() == [pytest.approx(0.5)]
    assert t[t.metric == "spl_final"]["value"].tolist() == [pytest.approx(7 / 24)]
    by_n = t[t.metric == "success_vs_n"].sort_values("position")
    assert by_n["position"].tolist() == [1, 2, 3]
    assert results.table(model="ictx", nonpaper=True).empty
    assert results.table(model="iw").empty                 # not a paper run


def test_the_table_reads_test_set_runs_unless_asked_for_tuning_runs():
    test = contract_protocol_run()
    tune = contract_protocol_run("T2-iw-ewc-pre-noxi-s42@final--10x10--p9001--g07")
    for rid in (test, tune):
        score.score(rid)
        assert store.validate(rid).valid, rid
    store.write_index()
    assert results.table(model="iw", n=10)["run_id"].unique().tolist() == [test]
    assert set(results.table(model="iw", n=10, tuning=True)["run_id"]) == {test, tune}
    assert results.table(model="iw", tuning=True, grid="07")["run_id"].unique().tolist() == [tune]
    with pytest.raises(ValueError, match="tuning=True"):
        results.table(model="iw", final=False)


def test_the_table_filters_out_tuning_runs_before_it_reads_a_manifest(monkeypatch):
    """Round 13 item 7: table() applies its test-set filter before the
    re-check, so table(model="iw") never reads a tuning run's manifest."""
    test = contract_protocol_run()
    tune = contract_protocol_run("T2-iw-ewc-pre-noxi-s42@final--10x10--p9001--g07")
    for rid in (test, tune):
        score.score(rid)
        assert store.validate(rid).valid, rid
    store.write_index()
    real, read = store.read_manifest, []

    def recording(run):
        read.append(Path(run).name)
        return real(run)

    monkeypatch.setattr(store, "read_manifest", recording)
    assert results.table(model="iw")["run_id"].unique().tolist() == [test]
    assert test in read and tune not in read
    read.clear()
    assert set(results.table(model="iw", tuning=True)["run_id"]) == {test, tune}
    assert tune in read


def test_with_nonpaper_the_table_keeps_smoke_and_regression_runs_whatever_final():
    """B6 plans the Fig 3 regression as a regression run; table's test-set
    filter is for paper runs."""
    paper_tune = contract_protocol_run("T2-iw-ewc-pre-noxi-s42@final--10x10--p9001--g07")
    smoke = complete_protocol_run("smoke--T2-iw-ewc-noxi-s42@final--3x2--p0", final=False)
    regr = complete_protocol_run("regression--T1-agenthash-noxi-s42@final--3x2--p0",
                                 final=False)
    for rid in (paper_tune, smoke, regr):
        score.score(rid)
        assert store.validate(rid).valid, rid
    store.write_index(nonpaper=True)
    assert set(results.table(nonpaper=True)["run_id"]) == {smoke, regr}
    assert set(results.runs(nonpaper=True, kind=["smoke", "regression"])["run_id"]) == \
        {smoke, regr}
    assert results.table().empty
    assert set(results.table(nonpaper=True, tuning=True)["run_id"]) == \
        {paper_tune, smoke, regr}


def test_smoke_and_regression_runs_stay_out_of_the_index_and_loader(capsys):
    paper = contract_protocol_run()
    smoke = complete_protocol_run("smoke--T2-iw-ewc-noxi-s42@final--3x2--p0")
    regr = complete_protocol_run("regression--T1-agenthash-noxi-s42@final--3x2--p0")
    store.plan_run("smoke--T2-iw-pre-noxi-s42", "smoke", {"config": {}})
    for rid in (paper, smoke, regr):
        score.score(rid)
        assert store.validate(rid).valid, rid
    assert store.read_manifest(smoke)["kind"] == "smoke"

    assert cli.main(["index"]) == 0
    assert "smoke and regression runs left out" in capsys.readouterr().out
    pre = pretraining_id(paper)                       # planned by contract_protocol_run
    assert results.runs()["run_id"].tolist() == [paper, pre]
    assert results.runs(nonpaper=True)["run_id"].tolist() == [paper, pre]   # not in the file
    assert results.table(model="iw")["run_id"].unique().tolist() == [paper]

    assert cli.main(["index", "--nonpaper"]) == 0
    assert results.runs()["run_id"].tolist() == [paper, pre]            # loader drops them
    every = results.runs(nonpaper=True)
    assert set(every["run_id"]) == {paper, pre, smoke, regr, "smoke--T2-iw-pre-noxi-s42"}
    assert set(every["kind"]) == {"training", "protocol", "smoke", "regression"}
    assert results.table(model="iw")["run_id"].unique().tolist() == [paper]
    assert set(results.table(nonpaper=True)["run_id"]) == {paper, smoke, regr}


# ---------------------------------------------------------------------------
# Round 8: recovery, resume marks, the takeover lock, recorded checkpoints
# ---------------------------------------------------------------------------

def test_the_resume_point_is_train_navigates():
    from hopfield_nav.training import resume
    assert store.RESUME_POINT == (resume.RESUME_SUBDIR, resume.RESUME_NAME)


def _save_dir_case(monkeypatch, tmp_path, me="111"):
    """A planned smoke training whose config names save_dir ``tmp_path/save``,
    and job ``me`` (restart 0) in the environment."""
    contract.install()
    rid = "smoke--T0-toy-noxi-s7"
    save = tmp_path / "save"
    cfg = {"anything": 1, "save_dir": str(save)}
    store.plan_run(rid, "smoke", {"config": cfg})
    monkeypatch.setenv("SLURM_JOB_ID", me)
    monkeypatch.delenv("SLURM_RESTART_COUNT", raising=False)
    return rid, store.run_path(rid), cfg, save


def _resume_point(save, body=b"resume point"):
    f = save / "resume" / "latest.pt"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(body)
    return f


def test_a_link_that_resumes_at_its_last_update_still_finishes(monkeypatch, tmp_path):
    """Round 8 item 1, the hook's side: start puts the resume point's counters
    in the first heartbeat, so a link that runs no update (its predecessor was
    killed inside finish, after the last update) finishes with them. The
    train_navigate-level reproduction is in test_pm_run_dir.py."""
    rid, d, cfg, save = _save_dir_case(monkeypatch, tmp_path)
    first = store.TrainingHook(d)
    first.start(cfg)
    first.beat(40, 4000)
    first.heartbeat.beat(force=True)
    resume = _resume_point(save, b"update 40")             # then killed inside finish
    monkeypatch.setenv("SLURM_JOB_ID", "778")
    monkeypatch.setattr(store, "_squeue_states", lambda job: [])
    nxt = store.TrainingHook(d)
    nxt.start(cfg, resume_from=resume, update=40, env_steps=4000)
    hb = json.loads((d / store.HEARTBEAT).read_text())
    assert (hb["update"], hb["env_steps"], hb["state"]) == (40, 4000, "running")
    nxt.finish()
    m = store.read_manifest(rid)
    assert [h["status"] for h in m["history"]] == ["planned", "running", "running",
                                                   "complete"]
    assert m["env_steps"] == 4000 and m["slurm_jobs"] == ["111", "778"]


def test_a_fresh_start_of_a_run_with_a_resume_point_is_refused(monkeypatch, tmp_path):
    """Round 8 item 3: a requeue runs the same argv again, without
    --continue_from. A run that already ran and has a resume point under its
    save_dir refuses that fresh start with ResumeRequired, a RunBusy, so
    train_navigate leaves the run as it is: a fresh start would train from
    update 0 over the run's checkpoints. A continuation goes ahead. A run
    whose first link died before writing a resume point starts again."""
    rid, d, cfg, save = _save_dir_case(monkeypatch, tmp_path)
    first = store.TrainingHook(d)
    first.start(cfg)
    first.beat(3, 300)
    first.heartbeat.beat(force=True)
    monkeypatch.setenv("SLURM_RESTART_COUNT", "1")          # Slurm requeued job 111
    again = store.TrainingHook(d)
    again.start(cfg)                                       # no resume point yet
    assert store.read_manifest(rid)["history"][-1]["reason"].endswith(
        "started again from update 0 without a resume point")
    again.beat(5, 500)
    again.heartbeat.beat(force=True)
    resume = _resume_point(save, b"update 5")
    monkeypatch.setenv("SLURM_RESTART_COUNT", "2")
    before = store.read_manifest(rid)
    assert issubclass(store.ResumeRequired, store.RunBusy)
    with pytest.raises(store.ResumeRequired, match=re.escape(f"(--continue_from {resume})")):
        store.TrainingHook(d).start(cfg)
    assert store.read_manifest(rid) == before and not (d / store.CLAIM).exists()
    store.TrainingHook(d).start(cfg, resume_from=resume, update=5, env_steps=500)
    m = store.read_manifest(rid)
    assert m["status"] == "running" and m["history"][-1]["reason"].endswith(
        f"resumed from {resume} at u5")
    assert m["history"][-1]["resumed_from"] == {"path": str(resume), "update": 5}


def _dead_claim(claim, token="dead", role="start"):
    """Slurm job 111's start claim: a link's (``role`` "start") unless said;
    ``role`` None writes a claim from before round 13, with no role."""
    import time
    rec = {"job": "111", "restart": 0, "host": "node1", "pid": 7,
           "unix": time.time(), "every_s": 120.0, "token": token}
    if role is not None:
        rec["role"] = role
    claim.write_text(json.dumps(rec))


@pytest.mark.parametrize("stall_at", [2, 3])
def test_two_takeovers_of_one_dead_claim_leave_one_holder(monkeypatch, stall_at):
    """Round 8 item 4, the reviewer's simulation: with TAKEOVER_STALE_S at
    0.3 s, hook A stalls 1.5 s inside its takeover of a dead claim, so hook B
    judges A's TAKEOVER stale and takes the claim itself. A stalls after
    re-reading the claim under TAKEOVER (2: it then renames B's new claim
    aside, finds it is not the claim it judged, and puts it back) or after
    renaming the dead claim aside (3: B makes its claim meanwhile). Either
    way exactly one hook holds the claim, and it is B's."""
    import threading
    import time
    rid, d, _ = _busy_case(monkeypatch, None, me="222")
    claim, lock = d / store.CLAIM, d / store.TAKEOVER
    _dead_claim(claim)
    monkeypatch.setattr(store, "_squeue_states",
                        lambda job: [] if job == "111" else ["RUNNING"])
    monkeypatch.setattr(store, "TAKEOVER_STALE_S", 0.3)
    a = store.TrainingHook(d)                              # job 222
    monkeypatch.setenv("SLURM_JOB_ID", "333")
    b = store.TrainingHook(d)
    real, calls, stalled = a._read_claim, {"n": 0}, threading.Event()

    def slow(path):
        calls["n"] += 1
        rec = real(path)
        if calls["n"] == stall_at:
            stalled.set()
            time.sleep(1.5)
        return rec

    monkeypatch.setattr(a, "_read_claim", slow)
    errors = []

    def run_a():
        try:
            a.claim()
        except store.RunBusy as exc:
            errors.append(str(exc))

    t = threading.Thread(target=run_a)
    t.start()
    assert stalled.wait(10)
    if stall_at == 2:
        assert lock.exists()
    time.sleep(0.5)                                        # A's TAKEOVER is stale
    b.claim()
    t.join(10)
    assert not t.is_alive()
    assert b._claim is not None and a._claim is None
    assert json.loads(claim.read_text())["token"] == b._claim
    want = ("changed while this process took it over; put back" if stall_at == 2 else
            "Slurm job 333 .* holds the start claim")
    assert len(errors) == 1 and re.search(want, errors[0]), errors
    assert sorted(x.name for x in d.iterdir() if x.name.startswith(store.CLAIM)) == [
        store.CLAIM]


def test_a_takeover_lock_is_removed_only_by_its_holder_and_by_the_servers_clock(
        monkeypatch):
    """Round 8 item 4: TAKEOVER holds its holder's token, and a holder whose
    lock was replaced meanwhile leaves the new lock alone. A lock's age is
    the file server's clock (the mtime of a file made now) minus its mtime,
    so this host's clock running an hour fast does not make it stale."""
    import socket
    import time
    rid, d, hook = _busy_case(monkeypatch, None, me="222")
    claim, lock = d / store.CLAIM, d / store.TAKEOVER
    monkeypatch.setattr(store, "_squeue_states", lambda job: [])
    _dead_claim(claim)
    real, calls = hook._read_claim, {"n": 0}

    def replaced(path):
        calls["n"] += 1
        if calls["n"] == 2:                                # under TAKEOVER
            assert lock.read_text().startswith(f"{socket.gethostname()}-{os.getpid()}-")
            lock.unlink()
            lock.write_text("another holder")
        return real(path)

    monkeypatch.setattr(hook, "_read_claim", replaced)
    hook.claim()
    assert lock.read_text() == "another holder"
    assert json.loads(claim.read_text())["token"] == hook._claim
    hook._release_claim()
    lock.unlink()
    monkeypatch.setattr(hook, "_read_claim", real)
    _dead_claim(claim)
    lock.write_text("a live holder")
    real_time = time.time
    monkeypatch.setattr(store.time, "time", lambda: real_time() + 3600)
    try:
        with pytest.raises(store.RunBusy, match="another process is taking the start claim"):
            hook.claim()
    finally:
        monkeypatch.setattr(store.time, "time", real_time)
    assert abs(store._server_now(d) - lock.stat().st_mtime) < 60
    assert not [x for x in d.iterdir() if x.name.startswith(".clock.")]
    mtime = lock.stat().st_mtime
    monkeypatch.setattr(store, "_server_now", lambda run_dir: mtime + 601)
    hook.claim()
    assert not lock.exists() and json.loads(claim.read_text())["token"] == hook._claim


def test_a_claim_taken_from_a_writer_that_died_before_its_first_heartbeat_is_noted(
        monkeypatch):
    """Round 8 item 9: the history of the move to running says whose start
    claim was taken over and why."""
    rid, d, hook = _busy_case(monkeypatch, None, me="222")
    _dead_claim(d / store.CLAIM)
    monkeypatch.setattr(store, "_squeue_states", lambda job: [])
    hook.start({"anything": 1})
    why = store.read_manifest(rid)["history"][-1]["reason"]
    assert why.startswith("Slurm job 111 (host node1")
    assert "held the start claim and stopped before its first heartbeat" in why
    assert "Slurm job 111 has ended" in why and "resume point" not in why


def test_a_protocol_run_reads_only_the_checkpoint_its_parent_recorded(tmp_path):
    """Round 8 item 5, the reviewer's case: navigate_u50.pt of the registered
    T1 s42 is changed after registration. Planning
    T1-agenthash-noxi-s42@u50--10x100--p1 is refused, a run planned before
    cannot start, and the validator fails it. Changed after a run started,
    the validator fails the run (both its start sha256 and the parent's
    record) and the parent."""
    contract.install()
    src = _finished_agenthash_run(tmp_path / "agent_ckpts")
    store.register_finished_training(src)
    rid = "T1-agenthash-noxi-s42"
    rj = json.loads((src / "run.json").read_text())
    u50 = src / "navigate_u50.pt"
    good, recorded = u50.read_bytes(), contract.file_sha256(u50)

    def fields(seed):
        sha = registered_testset(seed=seed)
        return {"config": protocol_config("agenthash", rj["config"], sha),
                "testset_hash": sha, "final": True, "contract_kind": "agenthash-protocol",
                "parent_checkpoint": str(u50)}

    p0 = "T1-agenthash-noxi-s42@u50--10x100--p0"
    p1 = p0.replace("--p0", "--p1")
    store.plan_run(p0, "protocol", fields(0))
    u50.write_bytes(b"tampered after registration")
    changed = re.escape(f"which its training {rid} recorded")
    with pytest.raises(store.StoreError, match=changed):
        store.plan_run(p1, "protocol", fields(1))
    with pytest.raises(store.ParentChanged, match=re.escape(  # round 14 item 10
            f"but its training {rid} recorded {recorded}; it was written again")):
        store.set_status(p0, "running", job="1")
    assert store.read_manifest(p0)["status"] == "planned"
    assert any(re.search(changed, x) for x in store.validate(p0, write=False).problems)
    u50.write_bytes(good)
    store.plan_run(p1, "protocol", fields(1))
    assert store.set_status(p0, "running", job="1")["parent_checkpoint_sha256"] == recorded
    assert store.validate(p0, write=False).valid
    u50.write_bytes(b"tampered after the start")
    problems = store.validate(p0, write=False).problems
    assert any("which it had when the run started" in x for x in problems), problems
    assert any(re.search(changed, x) for x in problems), problems
    assert any("navigate_u50.pt has sha256" in x and "recorded at registration" in x
               for x in store.validate(rid, write=False).problems)


def test_a_store_training_records_each_checkpoint_it_writes(tmp_path):
    """Round 8 item 5, store trainings: the trainer records the sha256 of each
    file a run id can name when it writes it (record_checkpoint; train_navigate
    calls TrainingHook.record_checkpoint). A step target of a running
    training is read only once recorded. A file written again (a continuation
    crossing the same target) replaces the entry and keeps the old one, and
    the validator then fails a protocol run that started on the old file;
    a recorded file that changes fails the training."""
    sha = registered_testset()
    rid16 = ID.replace("@final", "@16M")
    f = Path(make_parent(NATIVE, label="16M", status="running", record=False))
    fields = _fields(sha, rid16, ckpt=str(f))
    with pytest.raises(store.StoreError, match=re.escape(
            f"the parent training {NATIVE} recorded no sha256 for navigate_s16M.pt")):
        store.plan_run(rid16, "protocol", fields)
    with pytest.raises(store.StoreError, match="is not a checkpoint a run id can name"):
        store.record_checkpoint(NATIVE, f.with_name("navigate_u50.pt"))
    outside = tmp_path / "elsewhere" / "navigate_s16M.pt"
    outside.parent.mkdir()
    outside.write_bytes(b"not the training's")
    with pytest.raises(store.StoreError, match="is not in its run directory or save_dir"):
        store.record_checkpoint(NATIVE, outside)
    prot = "smoke--T0-toy-noxi-s7@final--2x2--p0"
    store.plan_run(prot, "smoke", {"config": {}})
    with pytest.raises(store.StoreError, match="only trainings record checkpoints"):
        store.record_checkpoint(prot, f)
    e = store.record_checkpoint(NATIVE, f, update=40)
    assert (e["sha256"], e["path"], e["update"]) == (contract.file_sha256(f),
                                                     os.path.realpath(f), 40)
    assert store.read_manifest(NATIVE)["checkpoints"]["navigate_s16M.pt"] == e
    store.plan_run(rid16, "protocol", fields)
    assert store.set_status(rid16, "running", job="5")["parent_checkpoint_sha256"] == e["sha256"]
    assert store.validate(rid16, write=False).valid
    f.write_bytes(b"crossed again by a continuation")
    e2 = store.record_checkpoint(NATIVE, f, update=40)
    assert e2["previous"] == [{k: v for k, v in e.items()}]
    problems = store.validate(rid16, write=False).problems
    assert any("which it had when the run started" in x for x in problems), problems
    assert any(f"is not {e2['sha256']}, the sha256 the parent training {NATIVE} recorded"
               in x for x in problems), problems
    f.write_bytes(b"changed after it was recorded")
    assert any("recorded checkpoint" in x and "recorded when it was written" in x
               for x in store.validate(NATIVE, write=False).problems)
    store.set_status(NATIVE, "complete", env_steps=1_000_000)
    with pytest.raises(store.StoreError, match="is complete; a checkpoint is recorded by"):
        store.record_checkpoint(NATIVE, f)


def test_the_checkpoint_is_judged_by_the_file_its_path_resolves_to(tmp_path):
    """Round 8 item 8: parent_checkpoint is resolved, symlinks followed,
    before its directory is checked and its sha256 taken. A link anywhere to
    the parent's recorded file reads that file; a link to another training's
    file is refused, also when repointed after the start."""
    sha = registered_testset()
    good = parent_checkpoint(ID)
    tx = parent_checkpoint(FROM_TRANSPLANT, TRANSPLANT)
    other = tmp_path / "a" / "navigate_final.pt"
    other.parent.mkdir()
    other.symlink_to(tx)
    _refused(ID, _fields(sha, ckpt=str(other)),
             re.escape(f"(the file {os.path.realpath(tx)}) is not in the run directory "
                       f"or save_dir of the parent training {NATIVE}"), at_validate=None)
    link = tmp_path / "b" / "navigate_final.pt"
    link.parent.mkdir()
    link.symlink_to(good)
    store.plan_run(ID, "protocol", _fields(sha, ckpt=str(link)))
    m = store.set_status(ID, "running", job="1")
    assert m["parent_checkpoint_sha256"] == contract.file_sha256(Path(good))
    assert store.validate(ID, write=False).valid
    link.unlink()
    link.symlink_to(tx)
    problems = store.validate(ID, write=False).problems
    assert any("is not in the run directory or save_dir" in x for x in problems), problems


def test_a_trainer_records_a_periodic_file_only_when_a_run_id_can_name_it(monkeypatch,
                                                                         tmp_path):
    """Round 8 item 5: train_navigate passes each periodic navigate_u<N>.pt
    with if_named=True. A T1 training records it (a T1 run id names @u<N>);
    any other training skips it, and nothing is written."""
    contract.install()
    monkeypatch.setenv("SLURM_JOB_ID", "111")
    for rid, recorded in (("smoke--T1-toy-noxi-s7", True), ("smoke--T0-toy-noxi-s7", False)):
        save = tmp_path / rid
        store.plan_run(rid, "smoke", {"config": {"save_dir": str(save)}})
        hook = store.TrainingHook(store.run_path(rid))
        hook.start({"save_dir": str(save)})
        save.mkdir()
        (save / "navigate_u5.pt").write_bytes(b"update 5")
        before = store.read_manifest(rid)
        e = hook.record_checkpoint(save / "navigate_u5.pt", 5, if_named=True)
        m = store.read_manifest(rid)
        if recorded:
            assert m["checkpoints"]["navigate_u5.pt"] == e and e["update"] == 5
        else:
            assert e is None and m == before
            with pytest.raises(store.StoreError, match="is not a checkpoint a run id can name"):
                hook.record_checkpoint(save / "navigate_u5.pt", 5)


def test_a_start_whose_claim_was_taken_meanwhile_does_not_run(monkeypatch):
    """Round 8 item 4: just before the move to running, the hook reads its
    claim again; a claim gone or holding another token (a takeover renamed it
    aside and a third start claimed meanwhile) is RunBusy, nothing changed,
    and the other claim is left in place."""
    rid, d, hook = _busy_case(monkeypatch, None, me="222")
    claim = d / store.CLAIM
    real_busy = hook._busy
    calls = {"n": 0}

    def taken():
        calls["n"] += 1
        if calls["n"] == 2:                                # the check before set_status
            _dead_claim(claim, token="a third start")
        return real_busy()

    monkeypatch.setattr(hook, "_busy", taken)
    with pytest.raises(store.RunBusy, match="another process took the run while this one "
                       "started"):
        hook.start({"anything": 1})
    assert store.read_manifest(rid)["status"] == "planned"
    assert json.loads(claim.read_text())["token"] == "a third start"



# ---------------------------------------------------------------------------
# Round 9: the fresh route, retired checkpoints, the takeover lock, validate
# ---------------------------------------------------------------------------

def test_a_planned_rerun_with_a_resume_point_names_the_fresh_route(monkeypatch, tmp_path):
    """Round 9 item 1: after `pm plan --rerun`, a start without
    --continue_from is ResumeRequired, and for a planned run the message also
    names the store's fresh route. A continuation from planned records
    "resumed from <path> at u<N>" and the entry's resumed_from, so the
    history tells it from a start at u0."""
    rid, d, cfg, save = _save_dir_case(monkeypatch, tmp_path)
    first = store.TrainingHook(d)
    first.start(cfg)
    first.beat(5, 500)
    resume = _resume_point(save, b"update 5")
    first.fail("RuntimeError: CUDA error: an illegal memory access")
    store.plan_run(rid, "smoke", {"config": cfg}, reason="node1's GPU is bad")
    monkeypatch.setenv("SLURM_JOB_ID", "222")
    before = store.read_manifest(rid)
    with pytest.raises(store.ResumeRequired) as exc:
        store.TrainingHook(d).start(cfg)
    msg = str(exc.value)
    assert f"(--continue_from {resume})" in msg
    assert f"`pm plan --rerun {rid} --fresh --reason TEXT`" in msg
    assert "store.plan_run(..., fresh=True)" in msg
    assert store.read_manifest(rid) == before and not (d / store.CLAIM).exists()
    store.TrainingHook(d).start(cfg, resume_from=resume, update=5, env_steps=500)
    h = store.read_manifest(rid)["history"][-1]
    assert h["status"] == "running" and h["reason"] == f"resumed from {resume} at u5"
    assert h["resumed_from"] == {"path": str(resume), "update": 5}
    # set_status records it on every move to running with resume_from.
    m = store.set_status(rid, "running", job="333", resume_from=resume, resume_update=7)
    assert m["history"][-1]["reason"] == f"resumed from {resume} at u7"


def test_a_fresh_rerun_sets_the_resume_point_aside_and_logs_it(monkeypatch, tmp_path):
    """Round 9 item 1, the store-owned fresh route: plan_run(fresh=True)
    (`pm plan --rerun RUN --fresh --reason TEXT`) plans a failed training
    again and renames each save_dir's resume/ aside, never deleting it; the
    history records the rename and why; the next start trains from u0."""
    rid, d, cfg, save = _save_dir_case(monkeypatch, tmp_path)
    first = store.TrainingHook(d)
    first.start(cfg)
    resume = _resume_point(save, b"update 5")
    first.fail("RuntimeError: a code error the fix changes")
    with pytest.raises(store.StoreError, match="a fresh rerun needs a reason"):
        store.plan_run(rid, "smoke", {"config": cfg}, fresh=True)
    m = store.plan_run(rid, "smoke", {"config": cfg}, reason="the bug corrupted u5",
                       fresh=True)
    assert m["status"] == "planned"
    assert not resume.parent.exists()
    (aside,) = save.glob("resume.set_aside.*")
    assert (aside / "latest.pt").read_bytes() == b"update 5"       # kept, renamed
    h = m["history"]
    assert [x["status"] for x in h] == ["planned", "running", "failed", "planned", "planned"]
    assert h[-2]["reason"].startswith("planned again after failed")
    assert h[-1]["set_aside"] == [{"from": str(resume.parent), "to": str(aside)}]
    assert h[-1]["reason"] == "set aside for a fresh start: the bug corrupted u5"
    assert h[-1]["retired_checkpoints"] == []
    monkeypatch.setenv("SLURM_JOB_ID", "222")
    store.TrainingHook(d).start(cfg)                       # no ResumeRequired
    last = store.read_manifest(rid)["history"][-1]
    assert last["status"] == "running" and last["reason"].endswith(
        "started again from update 0 without a resume point")
    # Fresh again on a planned run whose resume point came back: a second
    # rename with its own name; nothing to set aside is logged too.
    store.TrainingHook(d).fail("RuntimeError: again")
    _resume_point(save, b"update 2")
    store.plan_run(rid, "smoke", {"config": cfg}, reason="rerun")
    m = store.plan_run(rid, "smoke", {"config": cfg}, reason="u2 is bad too", fresh=True)
    assert len(list(save.glob("resume.set_aside.*"))) == 2
    m = store.plan_run(rid, "smoke", {"config": cfg}, reason="nothing left", fresh=True)
    assert m["history"][-1]["reason"] == (
        "a fresh start: no resume point to set aside: nothing left")
    assert m["history"][-1]["set_aside"] == []


def test_a_fresh_rerun_is_refused_where_it_cannot_apply(monkeypatch, tmp_path):
    rid, d, cfg, save = _save_dir_case(monkeypatch, tmp_path)
    with pytest.raises(store.StoreError, match="this is a protocol run"):
        store.plan_run("smoke--T0-toy-noxi-s7@final--2x2--p0", "smoke", {"config": {}},
                       reason="x", fresh=True)
    with pytest.raises(store.StoreError, match="this run has never been planned"):
        store.plan_run("smoke--T0-toy-noxi-s8", "smoke", {"config": cfg}, reason="x",
                       fresh=True)
    hook = store.TrainingHook(d)
    hook.start(cfg)
    resume = _resume_point(save)
    with pytest.raises(store.StoreError, match="is running; mark it failed or killed"):
        store.plan_run(rid, "smoke", {"config": cfg}, reason="x", fresh=True)
    with pytest.raises(store.StoreError, match="only a planned training's resume point"):
        store.set_aside_resume(rid, "x")
    hook.fail("RuntimeError: x")
    (d / store.CLAIM).write_text("{}")                     # a link is starting
    with pytest.raises(store.RunBusy, match="a fresh rerun waits until no link"):
        store.plan_run(rid, "smoke", {"config": cfg}, reason="x", fresh=True)
    assert store.read_manifest(rid)["status"] == "failed" and resume.exists()
    store.plan_run(rid, "smoke", {"config": cfg}, reason="x")
    with pytest.raises(store.RunBusy, match="is set aside only while no link"):
        store.plan_run(rid, "smoke", {"config": cfg}, reason="x", fresh=True)
    assert resume.exists()


def test_a_fresh_start_retires_the_checkpoints_of_the_failed_attempt():
    """Round 9 item 2: a training that ran before and starts again without a
    resume point (a fresh rerun, or a first link that died before its first
    resume point) moves its recorded checkpoints to retired_checkpoints, so
    no protocol run can plan on a file the new attempt will write again."""
    sha = registered_testset()
    rid16 = ID.replace("@final", "@16M")
    f = Path(make_parent(NATIVE, label="16M", status="running"))
    e = store.read_manifest(NATIVE)["checkpoints"]["navigate_s16M.pt"]
    fields = _fields(sha, rid16, ckpt=str(f))
    body = f.read_bytes()
    m = store.set_status(NATIVE, "running", job="101")     # the requeued link, at u0
    assert m["checkpoints"] == {}
    # Round 11: the entry lists the protocol runs that read it (none) and
    # where the file was renamed aside.
    kept = m["retired_checkpoints"][0].pop("retired_path")
    assert m["retired_checkpoints"] == [{
        "name": "navigate_s16M.pt", "retired": m["history"][-1]["time"],
        "why": "started again from update 0 without a resume point", **e, "readers": []}]
    assert kept.startswith(f"{f}.retired.") and Path(kept).read_bytes() == body
    assert not f.exists()
    assert m["history"][-1]["reason"] == (
        "started again from update 0 without a resume point; its recorded checkpoints "
        "['navigate_s16M.pt'] are retired")
    assert store.recorded_checkpoint(m, "navigate_s16M.pt") is None
    with pytest.raises(store.StoreError, match=re.escape(
            f"the parent training {NATIVE} recorded no sha256 for navigate_s16M.pt")):
        store.plan_run(rid16, "protocol", fields)
    # The new attempt records the file again when it writes it.
    f.write_bytes(b"written again from update 0")
    store.record_checkpoint(NATIVE, f, update=40)
    store.plan_run(rid16, "protocol", fields)
    # A continuation keeps them.
    m = store.set_status(NATIVE, "running", job="102", resume_from=f, resume_update=40)
    assert set(m["checkpoints"]) == {"navigate_s16M.pt"}
    assert len(m["retired_checkpoints"]) == 1
    assert store.validate(NATIVE, write=False).valid


def test_record_checkpoint_uses_the_run_directory_it_was_given(monkeypatch, tmp_path):
    """Round 9 item 3: record_checkpoint builds the training's directories
    from the run directory and the manifest it read, not from PM_ROOT, so a
    PM_ROOT that differs from the run's store does not stop the training."""
    f = Path(make_parent(NATIVE, label="16M", status="running", record=False))
    d = paths.run_dir(NATIVE)
    in_run = d / "navigate_s32M.pt"
    in_run.write_bytes(b"32M in the run directory")
    monkeypatch.setenv("PM_ROOT", str(tmp_path / "another_root"))
    assert store.record_checkpoint(d, f, update=40)["path"] == os.path.realpath(f)
    assert store.record_checkpoint(d, in_run)["path"] == os.path.realpath(in_run)
    outside = tmp_path / "elsewhere" / "navigate_s16M.pt"
    outside.parent.mkdir()
    outside.write_bytes(b"x")
    with pytest.raises(store.StoreError, match="is not in its run directory or save_dir"):
        store.record_checkpoint(d, outside)


def test_a_takeover_that_cannot_write_its_token_removes_its_lock(monkeypatch):
    """Round 9 item 4: TAKEOVER is ours by O_EXCL; a failed token write
    (ENOSPC, EDQUOT) removes it, so it does not block takeovers."""
    import errno
    rid, d, hook = _busy_case(monkeypatch, None, me="222")
    claim, lock = d / store.CLAIM, d / store.TAKEOVER
    _dead_claim(claim)
    seen = hook._read_claim(claim)
    real = os.fdopen

    def full(fd, *a, **k):
        if os.readlink(f"/proc/self/fd/{fd}").endswith(store.TAKEOVER):
            os.close(fd)
            raise OSError(errno.ENOSPC, "No space left on device")
        return real(fd, *a, **k)

    monkeypatch.setattr(os, "fdopen", full)
    with pytest.raises(OSError, match="No space left"):
        hook._take_over(seen)
    assert not lock.exists() and claim.exists()
    monkeypatch.setattr(os, "fdopen", real)
    hook._take_over(seen)                                  # not blocked
    assert not claim.exists() and not lock.exists()


def test_a_claim_that_cannot_be_put_back_is_left_aside(monkeypatch):
    """Round 9 item 4: the claim renamed aside is a live writer's when it is
    not the one judged; if os.link fails with anything but FileExistsError,
    it stays at its aside path (named in the RunBusy), never deleted."""
    import errno
    rid, d, hook = _busy_case(monkeypatch, None, me="222")
    claim, lock = d / store.CLAIM, d / store.TAKEOVER
    _dead_claim(claim)
    seen = hook._read_claim(claim)
    real_read = hook._read_claim
    calls = {"n": 0}

    def swapped(path):
        rec = real_read(path)
        calls["n"] += 1
        if calls["n"] == 1:                       # under TAKEOVER, before the rename
            _dead_claim(claim, token="live")      # a live writer claims meanwhile
        return rec

    def eio(src, dst):
        raise OSError(errno.EIO, "Input/output error")

    monkeypatch.setattr(hook, "_read_claim", swapped)
    monkeypatch.setattr(os, "link", eio)
    with pytest.raises(store.RunBusy, match="putting it back failed") as exc:
        hook._take_over(seen)
    (aside,) = d.glob(f"{store.CLAIM}.taken.*")
    assert str(aside) in str(exc.value)
    assert json.loads(aside.read_text())["token"] == "live"
    assert not claim.exists() and not lock.exists()


def test_validate_does_not_write_over_a_manifest_that_changed(monkeypatch, tmp_path):
    """Round 9 item 5: validate(write=True) re-reads the manifest before it
    writes the verdict and leaves it if a marked continuation moved the run
    to running meanwhile. A leftover resume mark is a warning."""
    rid, d, cfg, save = _save_dir_case(monkeypatch, tmp_path)
    hook = store.TrainingHook(d)
    hook.start(cfg)
    hook.fail("RuntimeError: node failure")
    resume = _resume_point(save)
    store.mark_resume(rid, "transient node failure")
    assert store.validate(rid, write=False).warnings == []
    real = store._checkpoint_problems

    def continued(m):
        store.set_status(rid, "running", job="112", resume_from=resume, resume_update=3)
        return real(m)

    monkeypatch.setattr(store, "_checkpoint_problems", continued)
    v = store.validate(rid)
    assert "the manifest changed while it was validated; the verdict was not written" in (
        v.warnings)
    assert "~ the manifest changed" in str(v)
    m = store.read_manifest(rid)
    assert m["status"] == "running" and m["validation"] is None
    assert m["history"][-1]["reason"].startswith(f"resumed from {resume} at u3 after")
    monkeypatch.setattr(store, "_checkpoint_problems", real)
    # A mark left over once the run is running again, and one that answers an
    # earlier failure.
    mark = {"run_id": rid, "reason": "x", "by": "me@host", "job": None, "time": "t",
            "answers": {"status": "failed", "time": "long ago", "reason": "old"}}
    store.atomic_write_json(d / store.RESUME_MARK, mark)
    assert store.validate(rid, write=False).warnings == [
        f"{store.RESUME_MARK} by me@host at t is left over: the run is running"]
    store.TrainingHook(d).fail("RuntimeError: again")
    v = store.validate(rid)
    assert v.warnings == [f"{store.RESUME_MARK} by me@host at t answers an earlier "
                          "failure, not the run's last"]
    assert store.read_manifest(rid)["validation"]["warnings"] == v.warnings


# ---------------------------------------------------------------------------
# Round 9: the aided arm's decode pretraining and lifetimes in the store
# ---------------------------------------------------------------------------

def test_the_aided_ids_parse():
    d = store.parse_run_id(DPRE_ID)
    assert (d.shape, d.thread, d.model, d.arm, d.seed) == (
        "training", "T4", "ictx-gru512-dpre", "xi-aided", 42)
    a = store.parse_run_id(AIDED_ID)
    assert (a.model, a.arm, a.seed) == ("ictx-gru512", "xi-aided", 43)
    spec = contract.load()["kinds"]["ictx-aided-train"]
    assert store.decode_parent_id(a, spec) == DPRE_ID
    assert store.decode_parent_id(store.parse_run_id(AIDED_ID.replace("s43", "s42")),
                                  spec) == DPRE_ID
    p = store.parse_run_id(f"{AIDED_ID}@16M--10x100--p0")
    assert p.training_id == AIDED_ID
    # "aided" is an arm token, so a model part cannot hold it.
    with pytest.raises(store.StoreError):
        store.validate_run_id("T4-ictx-gru512-aided-xi-s43", "training")


def test_a_decode_pretraining_completes_at_zero_steps_with_its_record():
    """Round 9 item 6: the decode pretraining (ictx-decode-pretrain) has no
    step targets, records navigate_final.pt, and ends complete at 0
    environment steps; the validator reads its decode_pretrain.json."""
    contract.install()
    f = make_dpre()
    m = store.read_manifest(DPRE_ID)
    assert m["status"] == "complete" and m["env_steps"] == 0
    assert m["checkpoints"]["navigate_final.pt"]["sha256"] == contract.file_sha256(f)
    assert store.validate(DPRE_ID, write=False).valid
    # A record that says another recipe fails it.
    tid = DPRE_ID.replace("gru512", "gru2048")
    bad = dict(DPRE_RECORD, grad_clip=5.0, steps=10000, visit=50)
    del bad["view_columns_zeroed"]
    make_dpre(tid, record=bad)
    problems = store.validate(tid, write=False).problems
    assert any("grad_clip is 5.0, not 1.0" in x for x in problems), problems
    assert any("steps is 10000, not 20000" in x for x in problems), problems
    assert any("visit is 50, not 200" in x for x in problems), problems   # round 12 7a
    assert any("view_columns_zeroed is None" in x for x in problems), problems
    # Any other step count fails it.
    tid = DPRE_ID.replace("gru512", "gru64")
    make_dpre(tid, status="running")
    store.set_status(tid, "complete", env_steps=1_000_000)
    assert ("a ictx-decode-pretrain training takes no environment step, so its "
            "environment steps are 0, not 1000000") in store.validate(tid, write=False).problems


def test_a_decode_pretraining_is_named_as_its_trainings_look_for_it():
    contract.install()
    cfg = dpre_config()
    cfg["save_dir"] = str(paths.run_dir("T4-ictx-gru512-pre-xi-aided-s42") / "ckpts")
    with pytest.raises(store.StoreError, match="model part ends in -dpre"):
        store.plan_run("T4-ictx-gru512-pre-xi-aided-s42", "training",
                       {"config": cfg, "contract_kind": "ictx-decode-pretrain"})
    with pytest.raises(contract.ContractError, match="serves seeds"):
        store.plan_run(DPRE_ID.replace("s42", "s43"), "training",
                       {"config": dict(dpre_config(43), save_dir=cfg["save_dir"]),
                        "contract_kind": "ictx-decode-pretrain"})


def _aided_fields(seed=43, parent=None):
    cfg = aided_config(seed, parent)
    rid = AIDED_ID.replace("s43", f"s{seed}")
    cfg["save_dir"] = str(paths.run_dir(rid) / "ckpts")
    return rid, {"config": cfg, "contract_kind": "ictx-aided-train"}


def test_the_aided_lifetimes_fork_the_complete_recorded_pretraining():
    """Round 9 item 7: an aided lifetimes training (ictx-aided-train) reads
    the complete store training of kind ictx-decode-pretrain that its id
    names, through the navigate_final.pt it recorded, with that sha256; the
    validator checks the file again."""
    contract.install()
    rid, fields = _aided_fields()
    with pytest.raises(store.StoreError, match=f"forks the store training {DPRE_ID}, "
                       "which does not exist"):
        store.plan_run(rid, "training", fields)
    f = make_dpre(status="running")
    rid, fields = _aided_fields(parent=f)
    with pytest.raises(store.StoreError, match=f"the decode pretraining {DPRE_ID} is "
                       "running; a fork reads a complete one"):
        store.plan_run(rid, "training", fields)
    store.set_status(DPRE_ID, "complete", env_steps=0)
    # The stand-in file passes the contract (its sha256 is its own), but it
    # is not the file the pretraining recorded.
    _, stand_in = _aided_fields(parent=dpre_file())
    with pytest.raises(store.StoreError, match="is not .*navigate_final.pt, the "
                       f"navigate_final.pt that {DPRE_ID} recorded"):
        store.plan_run(rid, "training", stand_in)
    store.plan_run(rid, "training", fields)                 # seed 43
    rid42, fields42 = _aided_fields(seed=42, parent=f)
    store.plan_run(rid42, "training", fields42)             # and seed 42
    assert store.validate(rid, write=False).valid
    # A seed the pretraining does not serve.
    rid44, fields44 = _aided_fields(seed=44, parent=f)
    with pytest.raises(store.StoreError, match=r"serves seeds \[42, 43\], not the run "
                       "id's seed 44"):
        store.plan_run(rid44, "training", fields44)
    # The pretraining's file changed after the fork: the contract and the
    # store both see it, and the validator fails the lifetimes training.
    os.chmod(f, 0o644)
    f.write_bytes(b"retrained")
    problems = store.validate(rid, write=False).problems
    assert any("decode_pretrain_parent_sha256" in x for x in problems), problems
    assert any("which T4-ictx-gru512-dpre-xi-aided-s42 recorded" in x for x in problems)


def test_the_aided_lifetimes_refuse_a_parent_of_another_kind_or_unrecorded():
    """plan_run cannot make either parent (xi-aided trains only under the
    aided kinds), so both manifests are edited by hand: one that recorded
    nothing, and one under another contract kind."""
    contract.install()
    f = make_dpre(status="running")
    m = store.read_manifest(DPRE_ID)
    m["checkpoints"] = {}
    store.atomic_write_json(paths.run_dir(DPRE_ID) / store.MANIFEST, m)
    store.set_status(DPRE_ID, "complete", env_steps=0)
    rid, fields = _aided_fields(parent=f)
    with pytest.raises(store.StoreError, match=f"the decode pretraining {DPRE_ID} recorded "
                       "no sha256 for navigate_final.pt"):
        store.plan_run(rid, "training", fields)
    # The parent manifest names another contract kind.
    d = paths.run_dir(DPRE_ID)
    os.chmod(d, 0o755)
    os.chmod(d / store.MANIFEST, 0o644)
    m = store.read_manifest(DPRE_ID)
    m["contract"]["kind"] = "ictx-train"
    store.atomic_write_json(d / store.MANIFEST, m)
    with pytest.raises(store.StoreError, match="ran under contract kind 'ictx-train', not "
                       "'ictx-decode-pretrain'"):
        store.plan_run(rid, "training", fields)


def test_an_aided_protocol_run_plans_on_the_aided_lifetimes():
    """ictx-protocol accepts ictx-aided-train as its train kind."""
    sha = registered_testset(stream=43)
    f = make_dpre()
    rid, fields = _aided_fields(parent=f)
    store.plan_run(rid, "training", fields)
    store.set_status(rid, "running", job="7")
    ck = paths.run_dir(rid) / "ckpts" / "navigate_s16M.pt"
    ck.parent.mkdir(parents=True, exist_ok=True)
    ck.write_bytes(b"aided 16M")
    store.record_checkpoint(rid, ck, update=100)
    prot = f"{rid}@16M--10x100--p0"
    cfg = protocol_config("ictx", store.read_manifest(rid)["config"], sha,
                          train_kind="ictx-aided-train", stream=43)
    store.plan_run(prot, "protocol", {"config": cfg, "testset_hash": sha, "final": True,
                                       "contract_kind": "ictx-protocol",
                                       "parent_checkpoint": str(ck)})
    assert store.read_manifest(prot)["parent"] == rid


# ---------------------------------------------------------------------------
# Round 9 items 8 and 9: reruns need a reason and stop at two; clean code
# ---------------------------------------------------------------------------

def test_a_failed_or_killed_run_is_planned_again_only_with_a_reason():
    """Item 8: plan_run on a failed or killed run needs the caller's reason,
    for trainings and protocol runs alike (B6's probe re-planned a code-failed
    run with no decision). set_status refuses failed -> planned without one."""
    contract.install()
    for rid in ("smoke--T0-toy-noxi-s7", "smoke--T0-toy-noxi-s7@final--2x2--p0"):
        store.plan_run(rid, "smoke", {"config": {"a": 1}})
        store.set_status(rid, "running", job="1")
        for status in ("failed", "killed"):
            store.set_status(rid, status, reason="RuntimeError: a code error",
                             cause="signal" if status == "killed" else "raised")
            for reason in (None, "", "   "):
                with pytest.raises(store.StoreError, match=re.escape(
                        f"`pm plan --rerun {rid} --reason TEXT`")):
                    store.plan_run(rid, "smoke", {"config": {"a": 1}}, reason=reason)
            with pytest.raises(store.StoreError, match="planned needs the reason it runs"):
                store.set_status(rid, "planned")
            assert store.read_manifest(rid)["status"] == status
            if status == "failed":
                m = store.plan_run(rid, "smoke", {"config": {"a": 1}},
                                   reason="node1's GPU faulted (ticket 7)")
                assert m["history"][-1]["reason"] == (
                    "planned again after failed (RuntimeError: a code error): node1's GPU "
                    "faulted (ticket 7)")
                store.set_status(rid, "running", job="2")


def test_a_run_is_resubmitted_at_most_twice_after_it_stopped(monkeypatch, tmp_path):
    """Item 8, runbook §9: every move from failed or killed back to planned
    (planned again) or to running (pm resume) counts; the third is refused by
    plan_run, set_status and mark_resume alike."""
    rid, d, cfg, save = _save_dir_case(monkeypatch, tmp_path)
    hook = store.TrainingHook(d)
    hook.start(cfg)
    resume = _resume_point(save)
    hook.fail("RuntimeError: CUDA error: an illegal memory access")
    store.mark_resume(rid, "transient: node1")                      # 1: pm resume
    hook = store.TrainingHook(d)
    hook.start(cfg, resume_from=resume, update=3)
    hook.fail("torch.OutOfMemoryError: CUDA out of memory")
    store.plan_run(rid, "smoke", {"config": cfg}, reason="node2 was shared")   # 2
    hook = store.TrainingHook(d)
    hook.start(cfg, resume_from=resume, update=3)
    hook.fail("RuntimeError: again")
    assert [e["status"] for e in store._resubmissions(store.read_manifest(rid))] == [
        "running", "planned"]
    before = store.read_manifest(rid)
    with pytest.raises(store.StoreError, match=r"was resubmitted 2 times after it stopped "
                       r".*RESUBMIT_LIMIT allows at most 2, so this failed is reported"):
        store.plan_run(rid, "smoke", {"config": cfg}, reason="a third time")
    with pytest.raises(store.StoreError, match="was resubmitted 2 times"):
        store.mark_resume(rid, "a third time")
    with pytest.raises(store.StoreError, match="was resubmitted 2 times"):
        store.set_status(rid, "planned", reason="a third time")
    assert store.read_manifest(rid) == before
    assert not (d / store.RESUME_MARK).exists()
    # A dead link's takeover is a continuation of a running run, not a
    # resubmission after a stop, and is not counted.
    assert len(store._resubmissions({"history": [
        {"status": "planned"}, {"status": "running"}, {"status": "running"},
        {"status": "running"}]})) == 0


def _paper_training(tmp_path, code=None):
    cfg = iw_config()
    cfg["save_dir"] = str(tmp_path / "native_ckpts")
    fields = {"config": cfg, "contract_kind": "iw-pretrain"}
    if code is not None:
        fields["code"] = code
    return store.plan_run(NATIVE, "training", fields)


def test_a_paper_run_records_only_clean_code(tmp_path):
    """Item 9: record_code keeps ``dirty``; a paper run's code must say dirty
    False, at record_code and at plan_run; smoke and regression runs may
    record a dirty tree, which the validator warns about; a paper manifest
    whose code is dirty fails the validator."""
    contract.install()
    clean = {"sha": "c" * 40, "snapshot": "/snap/pm-c", "branch": "pm-wave1",
             "dirty": False}
    for bad in (True, None):
        with pytest.raises(store.StoreError, match=r"is a paper run, so its code must be "
                           rf"a clean tree \(dirty False\), not dirty {bad}"):
            _paper_training(tmp_path, dict(clean, dirty=bad))
    unknown = {k: v for k, v in clean.items() if k != "dirty"}
    with pytest.raises(store.StoreError, match="not dirty None"):
        _paper_training(tmp_path, unknown)
    assert not store.manifest_path(NATIVE).exists()
    _paper_training(tmp_path)
    with pytest.raises(store.StoreError, match="must be a clean tree"):
        store.record_code(NATIVE, dict(clean, dirty=True))
    with pytest.raises(store.StoreError, match="must be a clean tree"):
        store.record_code(NATIVE, unknown)
    assert store.read_manifest(NATIVE)["code"] == {"sha": None, "snapshot": None}
    assert store.record_code(NATIVE, clean)["code"] == clean
    assert store.validate(NATIVE, write=False).valid
    # A dirty paper manifest (written by hand: the store never writes one).
    # Round 10 item 5: the validator applies plan_run's rule, so an unknown
    # tree fails too.
    for bad in (True, None):
        m = store.read_manifest(NATIVE)
        m["code"]["dirty"] = bad
        store.atomic_write_json(store.manifest_path(NATIVE), m)
        assert any(f"so its code must be a clean tree (dirty False), not dirty {bad}" in x
                   for x in store.validate(NATIVE, write=False).problems), bad
    m = store.read_manifest(NATIVE)
    del m["code"]["dirty"]
    store.atomic_write_json(store.manifest_path(NATIVE), m)
    assert any("not dirty None" in x for x in store.validate(NATIVE, write=False).problems)
    # Smoke and regression runs may run a dirty tree; the validator warns.
    for rid in ("smoke--T0-toy-noxi-s7", "regression--T0-toy-noxi-s7"):
        store.plan_run(rid, rid.split("--")[0], {"config": {}})
        dirty = dict(clean, dirty=True)
        assert store.record_code(rid, dirty)["code"] == dirty
        v = store.validate(rid, write=False)
        assert v.valid and v.warnings == [f"its recorded code {'c' * 40} is a dirty tree"]
    store.plan_run("smoke--T0-toy-noxi-s9", "smoke", {"config": {}, "code": dict(
        clean, dirty=True)})


# ---------------------------------------------------------------------------
# Round 10: retire when a rerun is planned, stale parent sha256s, the
# override, dead claims, logged renames, decode segment field
# ---------------------------------------------------------------------------

def _native_with_16m(tmp_path, resume=True):
    """NATIVE running with navigate_s16M.pt recorded (and a resume point in
    its save_dir unless ``resume`` is False), and a paper protocol run of it
    @16M planned and running on that file. Returns (file, protocol id,
    protocol fields)."""
    sha = registered_testset()
    rid16 = ID.replace("@final", "@16M")
    f = Path(make_parent(NATIVE, label="16M", status="running"))
    if resume:
        r = f.parent / "resume" / "latest.pt"
        r.parent.mkdir(parents=True, exist_ok=True)
        r.write_bytes(b"resume point at u40")
    fields = _fields(sha, rid16, ckpt=str(f))
    store.plan_run(rid16, "protocol", fields)
    store.set_status(rid16, "running", job="5")
    return f, rid16, fields


def test_a_fresh_rerun_retires_the_checkpoints_while_it_waits(tmp_path):
    """Item 1: set_aside_resume retires the training's recorded checkpoints
    when the fresh rerun is planned, not at its start, so a protocol run
    planned while the fresh job waits in the queue cannot read the abandoned
    file."""
    f, rid16, fields = _native_with_16m(tmp_path)
    sha = contract.file_sha256(f)
    store.set_status(NATIVE, "failed", reason="RuntimeError: a code error", cause="raised")
    # Round 11: rid16 read the file, so the person acknowledges superseding it.
    m = store.plan_run(NATIVE, "training", {"config": store.read_manifest(NATIVE)["config"],
                                             "contract_kind": "iw-pretrain"},
                       reason="the bug corrupted the run", fresh=True,
                       supersede_dependents=True)
    assert m["status"] == "planned" and m["checkpoints"] == {}
    entry = m["history"][-1]
    assert entry["retired_checkpoints"] == ["navigate_s16M.pt"]
    assert entry["reason"] == ("set aside for a fresh start; its recorded checkpoints "
                               "['navigate_s16M.pt'] are retired; that supersedes the "
                               f"runs that read them {NOTE}: ['{rid16}']: the bug "
                               "corrupted the run")
    assert m["retired_checkpoints"][-1]["why"] == (
        "set aside for a fresh start: the bug corrupted the run")
    other = ID.replace("@final", "@16M").replace("--p0", "--p1")
    sha1 = registered_testset(seed=1)
    with pytest.raises(store.StoreError, match=re.escape(
            f"the parent training {NATIVE} recorded no sha256 for navigate_s16M.pt; it "
            f"retired its navigate_s16M.pt (sha256 {sha}) at")):
        store.plan_run(other, "protocol", _fields(sha1, other, ckpt=str(f)))


def test_a_rerun_without_a_resume_point_retires_when_it_is_planned(tmp_path):
    """Item 1: planned again with no resume point, a training starts from
    update 0, so set_status retires its checkpoints at the re-plan."""
    f, rid16, fields = _native_with_16m(tmp_path, resume=False)
    store.set_status(NATIVE, "killed", reason="KeyboardInterrupt: ", cause="signal")
    tf = {"config": store.read_manifest(NATIVE)["config"], "contract_kind": "iw-pretrain"}
    # Round 11 item 2(e): rid16 read the file; plan_run and set_status list it
    # and refuse without the acknowledgment, and nothing changes.
    before = store.read_manifest(NATIVE)
    for replan in (lambda: store.plan_run(NATIVE, "training", tf, reason="Ctrl-C by mistake"),
                   lambda: store.set_status(NATIVE, "planned", reason="Ctrl-C by mistake")):
        with pytest.raises(store.DependentsExist, match=re.escape(
                "planning it again with no resume point retires its recorded checkpoints "
                f"['navigate_s16M.pt'], and 1 run(s) read them: {rid16} (running, "
                "read navigate_s16M.pt)")):
            replan()
    assert store.read_manifest(NATIVE) == before and f.exists()
    m = store.plan_run(NATIVE, "training", tf, reason="Ctrl-C by mistake",
                       supersede_dependents=True)
    assert m["checkpoints"] == {} and m["history"][-1]["reason"].endswith(
        "Ctrl-C by mistake; it has no resume point, so it starts from update 0 and its "
        "recorded checkpoints ['navigate_s16M.pt'] are retired; that supersedes the "
        f"runs that read them {NOTE}: ['{rid16}']")
    assert m["history"][-1]["supersede_dependents"]["by"] == \
        m["retired_checkpoints"][-1]["readers_acknowledged"]["by"]
    assert m["retired_checkpoints"][-1]["why"] == (
        "planned again with no resume point, so it starts from update 0")


def test_a_rerun_with_a_resume_point_keeps_its_checkpoints(tmp_path):
    f, rid16, fields = _native_with_16m(tmp_path)
    store.set_status(NATIVE, "failed", reason="RuntimeError: CUDA error", cause="raised")
    tf = {"config": store.read_manifest(NATIVE)["config"], "contract_kind": "iw-pretrain"}
    # Round 11: the acknowledgment is refused where the plan retires nothing.
    with pytest.raises(store.StoreError, match="planning it again retires nothing"):
        store.plan_run(NATIVE, "training", tf, reason="node1 Xid 79",
                       supersede_dependents=True)
    m = store.plan_run(NATIVE, "training", tf, reason="node1 Xid 79")
    assert set(m["checkpoints"]) == {"navigate_s16M.pt"}
    assert "retired_checkpoints" not in m


def test_a_protocol_run_does_not_plan_on_a_planned_parent(tmp_path):
    """Item 1, the decision: a protocol run plans on a checkpoint of a running
    or complete training. A planned one's next start (from update 0, or from
    a resume point before the file) may write the file again; plan once it
    runs again."""
    f, rid16, fields = _native_with_16m(tmp_path)
    store.set_status(NATIVE, "failed", reason="RuntimeError: CUDA error", cause="raised")
    store.plan_run(NATIVE, "training", {"config": store.read_manifest(NATIVE)["config"],
                                         "contract_kind": "iw-pretrain"},
                   reason="node1 Xid 79")
    other = rid16.replace("--p0", "--p1")
    ofields = _fields(registered_testset(seed=1), other, ckpt=str(f))
    with pytest.raises(store.StoreError, match=f"the parent training {NATIVE} is planned; "
                       "a protocol run plans on a checkpoint of a running or complete"):
        store.plan_run(other, "protocol", ofields)
    store.set_status(NATIVE, "running", job="9", resume_from=f.parent / "resume" / "latest.pt",
                     resume_update=40)
    store.plan_run(other, "protocol", ofields)


def test_a_protocol_rerun_forgets_a_sha256_its_parent_no_longer_records(tmp_path):
    """Item 2: a protocol run that started on a file its parent later retired
    (or wrote again) is planned again with parent_checkpoint_sha256 cleared
    and a note, so its next start records the file the parent records then;
    without the clear it could never run again. Round 11: such a run is
    superseded (not counted toward the limit), and every re-plan clears the
    sha256, so a planned run never counts as a reader of a file."""
    f, rid16, fields = _native_with_16m(tmp_path)
    old = store.read_manifest(rid16)["parent_checkpoint_sha256"]
    store.set_status(rid16, "failed", reason="RuntimeError: driver error", cause="raised")
    store.set_status(NATIVE, "failed", reason="RuntimeError: a code error", cause="raised")
    store.plan_run(NATIVE, "training", {"config": store.read_manifest(NATIVE)["config"],
                                         "contract_kind": "iw-pretrain"},
                   reason="the bug corrupted the run", fresh=True, supersede_dependents=True)
    # The fresh attempt runs, writes the file again and records it.
    store.set_status(NATIVE, "running", job="10")
    f.write_bytes(b"written again from update 0")
    new = store.record_checkpoint(NATIVE, f, update=40)["sha256"]
    m = store.plan_run(rid16, "protocol", fields, reason="the parent was rerun from u0")
    assert m["parent_checkpoint_sha256"] is None
    h = m["history"][-1]
    assert h["parent_checkpoint_sha256_cleared"] == old
    assert h["superseded"]["sha256"] == old and store._resubmissions(m) == []
    assert (f"parent_checkpoint_sha256 {old} cleared: the parent training {NATIVE} records "
            f"sha256 {new} for it now (written again)") in h["reason"]
    assert store.set_status(rid16, "running", job="11")["parent_checkpoint_sha256"] == new
    # A parent that still records the sha256: cleared all the same, counted.
    store.set_status(rid16, "failed", reason="RuntimeError: driver error", cause="raised")
    m = store.plan_run(rid16, "protocol", fields, reason="again")
    h = m["history"][-1]
    assert m["parent_checkpoint_sha256"] is None and h["parent_checkpoint_sha256_cleared"] == new
    assert h["reason"].endswith(f"parent_checkpoint_sha256 {new} cleared, so the next start "
                                "records the file its parent records then (the same sha256 "
                                "now)")
    assert "superseded" not in h and len(store._resubmissions(m)) == 1
    assert store.readers_of(NATIVE) == []
    assert store.set_status(rid16, "running", job="12")["parent_checkpoint_sha256"] == new


def test_a_retired_file_is_named_with_when_it_was_retired(tmp_path):
    """Item 2: the validator, plan_run and a protocol run's move to running
    each say when the parent retired the file. A protocol run planned on it
    before the retirement cannot start; one that ran on it is planned again
    only once the parent runs again and records the file anew (the previous
    test)."""
    f, rid16, fields = _native_with_16m(tmp_path)
    old = store.read_manifest(rid16)["parent_checkpoint_sha256"]
    waiting = rid16.replace("--p0", "--p1")             # planned, not started
    store.plan_run(waiting, "protocol",
                   _fields(registered_testset(seed=1), waiting, ckpt=str(f)))
    store.set_status(rid16, "killed", reason="signal 15", cause="signal")
    store.set_status(NATIVE, "failed", reason="RuntimeError: a code error", cause="raised")
    store.plan_run(NATIVE, "training", {"config": store.read_manifest(NATIVE)["config"],
                                         "contract_kind": "iw-pretrain"},
                   reason="start over", fresh=True, supersede_dependents=True)
    retired = f"it retired its navigate_s16M.pt (sha256 {old}) at"
    # Round 11: rid16 is superseded, a warning; the validator checks the file
    # it read where it was renamed aside.
    v = store.validate(rid16, write=False)
    assert v.valid, v.problems
    assert any(w.startswith(f"superseded: its parent {NATIVE} retired navigate_s16M.pt "
                            f"(sha256 {old}), the file it read, at") for w in v.warnings)
    with pytest.raises(store.StoreError, match=re.escape(retired)):
        store.plan_run(rid16, "protocol", fields, reason="the parent starts over")
    # The file is renamed aside, so the waiting run finds none; the message
    # says the training retired it and where it is kept.
    with pytest.raises(store.StoreError, match=re.escape(
            f"does not exist; its training {NATIVE} says {retired}")):
        store.set_status(waiting, "running", job="12")
    # set_status itself (no parent check at the re-plan) forgets the sha256
    # and says why.
    m = store.set_status(rid16, "planned", reason="test: by hand")
    assert m["parent_checkpoint_sha256"] is None
    assert m["history"][-1]["parent_checkpoint_sha256_cleared"] == old
    assert f"records no sha256 for it; {retired}" in m["history"][-1]["reason"]


def test_a_person_may_resubmit_beyond_the_limit_logged(monkeypatch, tmp_path):
    """Item 3: the limit binds without an explicit override; pm resume and
    plan --rerun take --beyond-limit (beyond_limit=True) with a reason, and
    the history records who went beyond it. The override is refused below
    the limit, and every later resubmission needs it again."""
    import getpass
    import socket
    rid, d, cfg, save = _save_dir_case(monkeypatch, tmp_path)
    hook = store.TrainingHook(d)
    hook.start(cfg)
    resume = _resume_point(save)
    hook.fail("RuntimeError: CUDA error: Xid 79")
    with pytest.raises(store.StoreError, match="only for a run at the limit"):
        store.mark_resume(rid, "too early", beyond_limit=True)
    with pytest.raises(store.StoreError, match="only for a run at the limit"):
        store.plan_run(rid, "smoke", {"config": cfg}, reason="too early", beyond_limit=True)
    for i in range(2):
        store.plan_run(rid, "smoke", {"config": cfg}, reason=f"infrastructure {i}")
        hook = store.TrainingHook(d)
        hook.start(cfg, resume_from=resume, update=3)
        hook.fail("torch.OutOfMemoryError: CUDA out of memory")
    with pytest.raises(store.StoreError, match=re.escape(
            f"`pm plan --rerun {rid} --reason TEXT --beyond-limit`")):
        store.plan_run(rid, "smoke", {"config": cfg}, reason="third")
    with pytest.raises(store.StoreError, match=re.escape(
            f"`pm resume {rid} --reason TEXT --beyond-limit`")):
        store.mark_resume(rid, "third")
    me = f"{getpass.getuser()}@{socket.gethostname()}"
    assert cli.main(["resume", rid, "--reason", "read the report: NFS EIO, fixed",
                     "--beyond-limit"]) == 0
    mark = json.loads((d / store.RESUME_MARK).read_text())
    assert mark["beyond_limit"] == {"by": me, "job": "111", "resubmission": 3, "limit": 2,
                                    "cap": "RESUBMIT_LIMIT"}
    hook = store.TrainingHook(d)
    hook.start(cfg, resume_from=resume, update=3)
    h = store.read_manifest(rid)["history"][-1]
    assert h["resume"]["beyond_limit"] == mark["beyond_limit"]
    assert h["reason"].endswith("; beyond the runbook §9 limit of 2 resubmissions")
    hook.fail("RuntimeError: again")
    m = store.plan_run(rid, "smoke", {"config": cfg}, reason="read it again",
                       beyond_limit=True)
    h = m["history"][-1]
    assert h["beyond_limit"] == {"by": me, "job": "111", "resubmission": 4, "limit": 2,
                                 "cap": "RESUBMIT_LIMIT"}
    assert h["reason"].endswith(
        f"read it again; beyond the limit of 2 resubmissions (RESUBMIT_LIMIT; this is "
        f"number 4), by {me}")
    with pytest.raises(store.StoreError, match="is planned; --beyond-limit resubmits"):
        store.plan_run(rid, "smoke", {"config": cfg}, reason="x", beyond_limit=True)
    with pytest.raises(store.StoreError, match="beyond_limit applies to failed or killed"):
        store.set_status(rid, "running", job="1", beyond_limit=True)


def test_a_dead_start_claim_does_not_block_a_fresh_rerun(monkeypatch, tmp_path):
    """Item 4: plan --fresh and set_aside_resume judge the start claim with
    writer_may_be_live: a live writer's claim refuses. Round 12 item 1: the
    set-aside takes the start claim itself, so it takes a dead writer's
    claim over, says whose in its entry, and releases it after."""
    rid, d, cfg, save = _save_dir_case(monkeypatch, tmp_path)
    hook = store.TrainingHook(d)
    hook.start(cfg)
    resume = _resume_point(save)
    hook.fail("RuntimeError: x")
    _dead_claim(d / store.CLAIM)                           # Slurm job 111's
    monkeypatch.setattr(store, "_squeue_states", lambda job: ["RUNNING"])
    monkeypatch.setenv("SLURM_JOB_ID", "222")
    with pytest.raises(store.RunBusy, match="squeue lists Slurm job 111 in a live state; "
                       "a fresh rerun waits"):
        store.plan_run(rid, "smoke", {"config": cfg}, reason="x", fresh=True)
    store.plan_run(rid, "smoke", {"config": cfg}, reason="rerun")
    with pytest.raises(store.RunBusy, match="is set aside only while no link"):
        store.set_aside_resume(rid, "x")
    assert resume.exists()
    monkeypatch.setattr(store, "_squeue_states", lambda job: [])         # 111 ended
    m = store.plan_run(rid, "smoke", {"config": cfg}, reason="start over", fresh=True)
    assert not resume.exists() and len(m["history"][-1]["set_aside"]) == 1
    assert not (d / store.CLAIM).exists()
    assert m["history"][-1]["start_claim_taken_over"].startswith(
        "Slurm job 111 (host node1, pid 7) held the start claim and stopped before its "
        "first heartbeat (Slurm job 111 has ended)")
    store.TrainingHook(d).start(cfg)
    assert store.read_manifest(rid)["status"] == "running"


def test_a_set_aside_that_fails_part_way_logs_each_rename(monkeypatch, tmp_path):
    """Item 6: the history entry is written before the first rename and
    again after each, so a failure part way leaves every rename made logged
    and the rest in place."""
    rid, d, cfg, save = _save_dir_case(monkeypatch, tmp_path)
    second = tmp_path / "derived_save"
    m = store.read_manifest(rid)
    m["derived"] = {"save_dir": str(second)}
    store.atomic_write_json(d / store.MANIFEST, m)
    a = _resume_point(save, b"a")
    b = _resume_point(second, b"b")
    real, calls = os.rename, {"n": 0}

    def flaky(src, dst):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError(5, "Input/output error")
        return real(src, dst)

    monkeypatch.setattr(os, "rename", flaky)
    with pytest.raises(OSError, match="Input/output error"):
        store.set_aside_resume(rid, "start over")
    h = store.read_manifest(rid)["history"][-1]
    assert h["reason"] == "set aside for a fresh start: start over"
    assert [x["from"] for x in h["set_aside"]] == [str(a.parent)]
    assert not a.parent.exists() and b.exists()


def test_a_decode_continuation_may_change_its_resume_cadence():
    """Item 7: decode_pretrain_resume_every is a segment field (B15's
    _CONTINUE_LINK), so a decode continuation that changes it is the same run."""
    assert "decode_pretrain_resume_every" in store.SEGMENT_FIELDS
    planned = {"decode_pretrain_steps": 20000, "decode_pretrain_resume_every": 1000}
    assert store.config_changes(planned, dict(planned, decode_pretrain_resume_every=250)) == []
    assert store.config_changes(planned, dict(planned, decode_pretrain_steps=100)) == [
        "decode_pretrain_steps (20000 -> 100)"]


# ---------------------------------------------------------------------------
# Round 11: queued runs on a re-planned parent, retired files renamed aside,
# superseded runs, resumes before a recorded file, final fresh plans
# ---------------------------------------------------------------------------

def _me():
    import getpass
    import socket
    return f"{getpass.getuser()}@{socket.gethostname()}"


def _native_fields():
    return {"config": store.read_manifest(NATIVE)["config"], "contract_kind": "iw-pretrain"}


def _complete_16m(tmp_path):
    """``_native_with_16m``, with the protocol run complete, scored and
    validated (written records, as B6's driver writes them)."""
    f, rid16, fields = _native_with_16m(tmp_path)
    store.write_record(rid16, store.BLOCKEND, patterned_blockend(10, 20))
    store.write_record(rid16, store.PER_UPDATE, synthetic_per_update(10, 100))
    store.set_status(rid16, "complete")
    score.score(rid16)
    v = store.validate(rid16)
    assert v.valid, v.problems
    return f, rid16, fields


def _retire_fresh(reason="the bug corrupted the run"):
    """NATIVE failed and planned again fresh, superseding its readers."""
    store.set_status(NATIVE, "failed", reason="RuntimeError: a code error", cause="raised")
    return store.plan_run(NATIVE, "training", _native_fields(), reason=reason, fresh=True,
                          supersede_dependents=True)


def _new_attempt_writes(f, body=b"written again from update 0", update=40):
    """NATIVE's new attempt starts, writes ``f`` again and records it."""
    store.set_status(NATIVE, "running", job="10")
    f.write_bytes(body)
    return store.record_checkpoint(NATIVE, f, update=update)


def test_a_queued_protocol_run_starts_after_its_parent_is_planned_again(tmp_path):
    """Item 1: B6's driver plans a queued run again (a no-op) before it
    starts it. A run planned while its parent ran still starts after the
    parent was planned again (an infrastructure rerun that keeps its
    checkpoints); its move to running checks the file against the parent's
    record and keeps the record's time. A new manifest on a planned parent is
    still refused."""
    sha = registered_testset()
    rid16 = ID.replace("@final", "@16M")
    f = Path(make_parent(NATIVE, label="16M", status="running"))
    _resume_point(f.parent, b"resume point at u40")
    fields = _fields(sha, rid16, ckpt=str(f))
    store.plan_run(rid16, "protocol", fields)                   # queued
    store.set_status(NATIVE, "failed", reason="RuntimeError: CUDA error", cause="raised")
    store.plan_run(NATIVE, "training", _native_fields(), reason="node1 Xid 79")
    assert store.read_manifest(NATIVE)["status"] == "planned"
    assert store.plan_run(rid16, "protocol", fields)["status"] == "planned"      # B6's
    m = store.set_status(rid16, "running", job="7")
    rec = store.read_manifest(NATIVE)["checkpoints"]["navigate_s16M.pt"]
    assert m["parent_checkpoint_sha256"] == rec["sha256"]
    assert m["parent_checkpoint_record_time"] == rec["time"]
    other = rid16.replace("--p0", "--p1")
    with pytest.raises(store.StoreError, match=f"the parent training {NATIVE} is planned; "
                       "a protocol run plans on"):
        store.plan_run(other, "protocol", _fields(registered_testset(seed=1), other,
                                                  ckpt=str(f)))


def test_a_fresh_plan_lists_the_runs_that_read_its_files_and_keeps_the_files(tmp_path):
    """Items 2(d) and 2(e): a fresh plan lists the protocol runs that read
    the files it would retire and refuses, changing nothing, until a person
    passes supersede_dependents; that is logged with who and when in the
    history and in each retired entry. A retired file is renamed aside
    beside the original, never deleted, and the retired entry keeps its
    sha256 and new path, so the new attempt writes a new file. The validator
    checks the kept file. The flag is refused where nobody read the files."""
    f, rid16, fields = _complete_16m(tmp_path)
    body, sha = f.read_bytes(), contract.file_sha256(f)
    store.set_status(NATIVE, "failed", reason="RuntimeError: a code error", cause="raised")
    before = store.read_manifest(NATIVE)
    with pytest.raises(store.DependentsExist, match=re.escape(
            "a fresh plan retires its recorded checkpoints ['navigate_s16M.pt'], and 1 "
            f"run(s) read them: {rid16} (complete, read navigate_s16M.pt)")) as exc:
        store.plan_run(NATIVE, "training", _native_fields(), reason="start over", fresh=True)
    assert exc.value.readers == [{"run_id": rid16, "status": "complete",
                                  "name": "navigate_s16M.pt"}]
    assert store.read_manifest(NATIVE) == before
    assert f.exists() and (f.parent / "resume" / "latest.pt").exists()
    assert store.readers_of(NATIVE) == exc.value.readers
    m = store.plan_run(NATIVE, "training", _native_fields(), reason="start over", fresh=True,
                       supersede_dependents=True)
    e = m["retired_checkpoints"][-1]
    assert e["readers"] == [{"run_id": rid16, "status": "complete"}]
    assert e["readers_acknowledged"]["by"] == _me()
    assert m["history"][-1]["supersede_dependents"] == e["readers_acknowledged"]
    kept = Path(e["retired_path"])
    assert kept.parent == f.parent and kept.name.startswith("navigate_s16M.pt.retired.")
    assert kept.read_bytes() == body and e["sha256"] == sha and not f.exists()
    assert store.checkpoint_label(kept.name, "T2") is None          # no run id names it
    _new_attempt_writes(f)
    assert kept.read_bytes() == body
    assert store.validate(NATIVE, write=False).valid
    kept.write_bytes(b"changed")
    assert any(f"retired checkpoint navigate_s16M.pt, renamed aside to {kept}, has sha256"
               in p for p in store.validate(NATIVE, write=False).problems)
    kept.write_bytes(body)
    # The new file was read by nobody: the flag is refused.
    store.set_status(NATIVE, "failed", reason="RuntimeError: again", cause="raised")
    with pytest.raises(store.StoreError, match=re.escape(
            "a fresh plan retires ['navigate_s16M.pt'], which no run read; "
            "--supersede-dependents is only for")):
        store.plan_run(NATIVE, "training", _native_fields(), reason="x", fresh=True,
                       supersede_dependents=True)


def test_a_superseded_run_is_left_out_of_the_index_loader_and_scorer(tmp_path, capsys):
    """Item 2(b): a run that read a retired file is superseded. An index
    written before the retirement is stale: the table refuses it rather than
    count the run. Rebuilt, the index marks the run with the reason, runs()
    and table() leave it out, pm score refuses it and score --all lists it as
    left out. The validator warns, and checks the kept file it read."""
    f, rid16, fields = _complete_16m(tmp_path)
    sha = contract.file_sha256(f)
    store.write_index()
    assert results.table(model="iw")["run_id"].unique().tolist() == [rid16]
    _retire_fresh()
    why = (f"its parent {NATIVE} retired navigate_s16M.pt (sha256 {sha}), the file it "
           "read, at ")
    sup = store.superseded(store.read_manifest(rid16))
    assert sup["reason"].startswith(why)
    assert sup["retired_path"] == store.read_manifest(NATIVE)["retired_checkpoints"][-1][
        "retired_path"]
    with pytest.raises(results.StaleIndex, match=re.escape(f"{rid16}: {why}")):
        results.table(model="iw")
    assert cli.main(["index"]) == 0
    assert "superseded (left out of the loader and the scorer): 1" in capsys.readouterr().out
    assert results.runs(run_id=rid16).empty
    row = results.runs(include_superseded=True, run_id=rid16)
    assert row["superseded"].iloc[0].startswith(why) and bool(row["valid"].iloc[0])
    assert results.table(model="iw").empty
    for load in (results.blockend, results.per_update, results.summary,
                 results.manifest):                 # manifest(): B22
        with pytest.raises(store.Superseded, match=re.escape(f"{rid16} is superseded ({why}")):
            load(rid16)
        assert load(rid16, include_superseded=True)
    with pytest.raises(score.Superseded, match=re.escape(f"{rid16} is superseded ({why}")):
        score.score(rid16)
    assert cli.main(["score", "--all"]) == 0
    out = capsys.readouterr().out
    assert f"left out {rid16}: " in out and "0 scored, 0 failed, 1 superseded" in out
    v = store.validate(rid16, write=False)
    assert v.valid, v.problems
    assert any(w.startswith(f"superseded: {why}") for w in v.warnings)
    Path(sup["retired_path"]).write_bytes(b"changed")
    assert any(f"the retired file it read, {sup['retired_path']}, has sha256" in p
               for p in store.validate(rid16, write=False).problems)


def test_an_old_index_is_refused():
    """The loader refuses an index without the superseded column."""
    import pandas as pd
    store.write_index()
    path = store.index_path()
    df = pd.read_csv(path).drop(columns=["superseded"])
    path.write_text(df.to_csv(index=False))
    with pytest.raises(results.StaleIndex, match=r"lacks the columns \['superseded'\]"):
        results.runs()


def test_a_superseded_run_is_planned_again_with_its_results_set_aside(tmp_path):
    """Item 2(c): a superseded complete run is planned again on the new
    attempt with a reason, the one exception to "a complete run is never
    redone". Its files go into superseded.<time>/ inside its run directory,
    read-only and logged file by file; the old verdict goes into the history;
    the resubmission does not count toward RESUBMIT_LIMIT. The parent must
    record the file anew first. It then runs on the new file and completes."""
    f, rid16, fields = _complete_16m(tmp_path)
    d = store.run_path(rid16)
    old = store.read_manifest(rid16)
    files = sorted(p.name for p in d.iterdir() if p.name != store.MANIFEST)
    assert files == [store.BLOCKEND, store.PER_UPDATE, store.SUMMARY]
    blockend = (d / store.BLOCKEND).read_bytes()
    with pytest.raises(store.StoreError, match="exists as complete; a complete run is never "
                       "redone"):
        store.plan_run(rid16, "protocol", fields, reason="not superseded")
    _retire_fresh()
    with pytest.raises(store.StoreError, match=re.escape(
            "recorded no sha256 for navigate_s16M.pt; it retired its navigate_s16M.pt")):
        store.plan_run(rid16, "protocol", fields, reason="before the new attempt has it")
    new = _new_attempt_writes(f)["sha256"]
    with pytest.raises(store.StoreError, match="superseded .*a decision with a reason"):
        store.plan_run(rid16, "protocol", fields)
    with pytest.raises(store.StoreError, match="not a resubmission after a failure"):
        store.plan_run(rid16, "protocol", fields, reason="x", beyond_limit=True)
    m = store.plan_run(rid16, "protocol", fields, reason="its parent ran again from u0")
    moved, h = m["history"][-2:]
    assert moved["status"] == "complete" and moved["results_set_aside"]["files"] == files
    aside = Path(moved["results_set_aside"]["to"])
    assert aside.parent == d and aside.name.startswith("superseded.")
    assert sorted(p.name for p in aside.iterdir()) == files
    assert (aside / store.BLOCKEND).read_bytes() == blockend
    assert store.writable_paths(aside) == []
    assert m["status"] == "planned" and h["results_set_aside"] == str(aside)
    assert h["superseded"]["sha256"] == old["parent_checkpoint_sha256"]
    assert h["by"] == _me() and h["validation"] == old["validation"]
    assert m["validation"] is None and m["parent_checkpoint_sha256"] is None
    assert h["parent_checkpoint_sha256_cleared"] == old["parent_checkpoint_sha256"]
    assert h["reason"].startswith("planned again after complete: its parent ran again from "
                                  f"u0; superseded: its parent {NATIVE} retired")
    assert "not a resubmission (runbook §9)" in h["reason"]
    assert store._resubmissions(m) == [] and store.superseded(m) is None
    store.write_record(rid16, store.BLOCKEND, patterned_blockend(10, 20))
    store.write_record(rid16, store.PER_UPDATE, synthetic_per_update(10, 100))
    assert store.set_status(rid16, "running", job="13")["parent_checkpoint_sha256"] == new
    store.set_status(rid16, "complete")
    score.score(rid16)
    v = store.validate(rid16)
    assert v.valid and v.warnings == [], (v.problems, v.warnings)


def test_a_superseded_rerun_does_not_count_toward_the_limit(tmp_path):
    """Item 2, the RESUBMIT_LIMIT decision: superseding is no failure of the
    run, so planning a superseded run again is not counted (its entry has
    ``superseded``), and is allowed at the limit; earlier resubmissions still
    count."""
    f, rid16, fields = _native_with_16m(tmp_path)
    for i in range(2):
        store.set_status(rid16, "failed", reason="RuntimeError: driver", cause="raised")
        store.plan_run(rid16, "protocol", fields, reason=f"infrastructure {i}")
        store.set_status(rid16, "running", job=str(20 + i))
    store.set_status(rid16, "failed", reason="RuntimeError: driver", cause="raised")
    with pytest.raises(store.StoreError, match="was resubmitted 2 times"):
        store.plan_run(rid16, "protocol", fields, reason="third")
    _retire_fresh()
    _new_attempt_writes(f)
    m = store.plan_run(rid16, "protocol", fields, reason="its parent ran again")
    assert m["history"][-1]["superseded"] and len(store._resubmissions(m)) == 2


def test_a_run_whose_parent_file_is_retired_while_it_runs_cannot_end_complete(tmp_path):
    """Item 2(f): the move to complete re-checks the parent's record of the
    file the run read. Retired during the run, it ends failed with the
    reason "parent checkpoint retired during the run" (ParentRetired), not
    read-only; planned again it is superseded and its records are set
    aside."""
    f, rid16, fields = _native_with_16m(tmp_path)
    _retire_fresh()
    store.write_record(rid16, store.BLOCKEND, patterned_blockend(10, 20))
    store.write_record(rid16, store.PER_UPDATE, synthetic_per_update(10, 100))
    with pytest.raises(store.ParentRetired, match="did not end complete: parent checkpoint "
                       "retired during the run"):
        store.set_status(rid16, "complete", env_steps=123)
    m = store.read_manifest(rid16)
    assert m["status"] == "failed" and m["env_steps"] == 123
    assert store.end_cause(m) == m["history"][-1]["cause"] == "parent_retired"  # round 13
    assert m["reason"].startswith("parent checkpoint retired during the run: the run read "
                                  "navigate_s16M.pt with sha256 ")
    assert (f"its parent {NATIVE} records no sha256 for it; it retired its navigate_s16M.pt"
            in m["reason"])
    assert store.writable_paths(store.run_path(rid16))
    _new_attempt_writes(f)
    m = store.plan_run(rid16, "protocol", fields, reason="its parent ran again")
    assert m["history"][-1]["superseded"]
    assert m["history"][-2]["results_set_aside"]["files"] == [store.BLOCKEND,
                                                              store.PER_UPDATE]


def test_a_file_written_again_with_the_same_bytes_is_another_attempts_file(monkeypatch,
                                                                             tmp_path):
    """A run records the time its parent recorded the file, so a file the
    parent retires and writes again with the same bytes does not make a run
    of the old attempt count again, and a run across the rewrite cannot end
    complete. A run that started before the store kept the time is matched
    by sha256 alone."""
    clock = iter(f"2026-12-03T10:{i // 60:02d}:{i % 60:02d}+00:00" for i in range(3600))
    monkeypatch.setattr(store, "now_iso", lambda: next(clock))
    f, rid16, fields = _complete_16m(tmp_path)
    body = f.read_bytes()
    other = rid16.replace("--p0", "--p1")
    store.plan_run(other, "protocol", _fields(registered_testset(seed=1), other, ckpt=str(f)))
    store.set_status(other, "running", job="8")
    _retire_fresh()
    _new_attempt_writes(f, body=body)
    m = store.read_manifest(rid16)
    assert store.superseded(m) is not None
    assert store.superseded(dict(m, parent_checkpoint_record_time=None)) is None
    with pytest.raises(store.ParentRetired, match="recorded at"):
        store.set_status(other, "complete")


def test_a_resume_from_before_a_recorded_step_target_retires_it(tmp_path):
    """Item 3: a link wrote navigate_s16M.pt at u50 and died before its next
    resume point; the next one resumes from u40 and will write the file
    again. Its move to running retires the file (renamed aside), supersedes
    the run that read it and logs it, with no acknowledgment (the start is
    not a person's decision); that run cannot end complete. A resume at or
    after the file's update keeps it."""
    sha = registered_testset()
    rid16 = ID.replace("@final", "@16M")
    f = Path(make_parent(NATIVE, label="16M", status="running", record=False))
    store.record_checkpoint(NATIVE, f, update=50)
    body = f.read_bytes()
    r = _resume_point(f.parent, b"resume point at u40")
    store.plan_run(rid16, "protocol", _fields(sha, rid16, ckpt=str(f)))
    store.set_status(rid16, "running", job="5")
    m = store.set_status(NATIVE, "running", job="11", resume_from=r, resume_update=40)
    assert m["checkpoints"] == {}
    e = m["retired_checkpoints"][-1]
    assert e["update"] == 50 and e["readers"] == [{"run_id": rid16, "status": "running"}]
    assert "readers_acknowledged" not in e
    assert e["why"] == (f"the run resumed from {r} at u40, before the update the file was "
                        "written at, so the continuation writes it again")
    assert m["history"][-1]["reason"] == (
        f"resumed from {r} at u40; its recorded checkpoints ['navigate_s16M.pt'] are "
        f"retired, written after u40; that supersedes the runs that read them "
        f"{NOTE}: ['{rid16}']")
    assert Path(e["retired_path"]).read_bytes() == body and not f.exists()
    with pytest.raises(store.ParentRetired):
        store.set_status(rid16, "complete")
    f.write_bytes(b"16M again at u50")
    store.record_checkpoint(NATIVE, f, update=50)
    m = store.set_status(NATIVE, "running", job="12", resume_from=r, resume_update=50)
    assert set(m["checkpoints"]) == {"navigate_s16M.pt"} and len(m["retired_checkpoints"]) == 1


def test_the_hook_retires_what_a_continuation_trains_over_again(monkeypatch, tmp_path):
    """Item 3 through TrainingHook.start: the continuation's resume point
    update decides which recorded files retire."""
    rid, d, cfg, save = _save_dir_case(monkeypatch, tmp_path)
    hook = store.TrainingHook(d)
    hook.start(cfg)
    early, late = save / "navigate_s16M.pt", save / "navigate_s32M.pt"
    save.mkdir(parents=True, exist_ok=True)
    early.write_bytes(b"16M at u2")
    late.write_bytes(b"32M at u10")
    hook.record_checkpoint(early, update=2)
    hook.record_checkpoint(late, update=10)
    resume = _resume_point(save, b"resume point at u3")
    hook.fail("RuntimeError: node lost")
    store.mark_resume(rid, "node lost")
    store.TrainingHook(d).start(cfg, resume_from=resume, update=3)
    m = store.read_manifest(rid)
    assert set(m["checkpoints"]) == {"navigate_s16M.pt"}
    assert [e["name"] for e in m["retired_checkpoints"]] == ["navigate_s32M.pt"]
    assert Path(m["retired_checkpoints"][0]["retired_path"]).read_bytes() == b"32M at u10"
    assert early.exists() and not late.exists()


def test_a_fresh_plan_is_final(monkeypatch, tmp_path):
    """Item 5: after a set-aside, no move to running continues from a resume
    point until a start follows (FreshStartRequired, a RunBusy, nothing
    changed), even when the set-aside's first rename failed and left the
    resume point in place; a start without one names the unfinished
    set-aside; the fresh plan run again finishes it."""
    rid, d, cfg, save = _save_dir_case(monkeypatch, tmp_path)
    hook = store.TrainingHook(d)
    hook.start(cfg)
    resume = _resume_point(save)
    hook.fail("RuntimeError: a code error")
    store.plan_run(rid, "smoke", {"config": cfg}, reason="fixed")
    real = os.rename

    def failing(src, dst):
        raise OSError(5, "Input/output error")

    monkeypatch.setattr(os, "rename", failing)
    with pytest.raises(OSError, match="Input/output error"):
        store.plan_run(rid, "smoke", {"config": cfg}, reason="start over", fresh=True)
    monkeypatch.setattr(os, "rename", real)
    assert resume.exists()
    before = store.read_manifest(rid)
    with pytest.raises(store.FreshStartRequired, match="a fresh plan is final"):
        store.TrainingHook(d).start(cfg, resume_from=resume, update=3)
    with pytest.raises(store.FreshStartRequired, match="a fresh plan is final") as exc:
        store.set_status(rid, "running", job="1", resume_from=resume, resume_update=3)
    assert str(exc.value).endswith(        # round 12 item 3b: it names the remedy
        "nothing changed. Start it without --continue_from; if a resume point is still in "
        "place (the set-aside stopped part way), finish the set-aside first with "
        f"`pm plan --rerun {rid} --fresh --reason TEXT` (store.plan_run(..., fresh=True))")
    assert store.read_manifest(rid) == before
    with pytest.raises(store.ResumeRequired, match="finish the set-aside"):
        store.TrainingHook(d).start(cfg)
    store.plan_run(rid, "smoke", {"config": cfg}, reason="start over", fresh=True)
    assert not resume.exists()
    hook = store.TrainingHook(d)
    hook.start(cfg)
    resume = _resume_point(save, b"the new attempt's")
    hook.link_done()
    store.TrainingHook(d).start(cfg, resume_from=resume, update=2)
    assert store.read_manifest(rid)["history"][-1]["resumed_from"]["update"] == 2


def test_override_flags_on_a_run_never_planned_are_refused():
    """Item 4: beyond_limit, like fresh, applies only to a run planned before;
    so does supersede_dependents. Nothing is written."""
    rid = "smoke--T0-toy-noxi-s7"
    for kw in ({"beyond_limit": True}, {"supersede_dependents": True}):
        with pytest.raises(store.StoreError, match="applies to a run planned again; this "
                           "run has never been planned"):
            store.plan_run(rid, "smoke", {"config": {}}, **kw)
    assert not store.manifest_path(rid).exists()


def test_a_retired_file_that_cannot_be_renamed_blocks_the_next_start(monkeypatch, tmp_path):
    """Item 2(d): when the rename aside fails, the retirement stays logged
    with the file pending; the next start renames it first and does not run
    if it cannot, so the new attempt never overwrites the file. A retirement
    from before files were renamed aside, whose file was written again, is
    noted and not renamed as a retired file; since round 13 item 3 this
    fresh start renames it aside as a file the store never recorded."""
    f, rid16, fields = _native_with_16m(tmp_path, resume=False)
    store.set_status(NATIVE, "killed", reason="KeyboardInterrupt: ", cause="signal")
    real = os.rename

    def failing(src, dst):
        if store.RETIRED_SUFFIX in str(dst):
            raise OSError(5, "Input/output error")
        return real(src, dst)

    monkeypatch.setattr(os, "rename", failing)
    with pytest.raises(OSError, match="Input/output error"):
        store.plan_run(NATIVE, "training", _native_fields(), reason="Ctrl-C by mistake",
                       supersede_dependents=True)
    m = store.read_manifest(NATIVE)
    assert m["status"] == "planned" and "retired_path" not in m["retired_checkpoints"][-1]
    assert f.exists()
    # Round 12 item 3d: the start is RetiredFileBusy, a RunBusy, not an OSError.
    with pytest.raises(store.RetiredFileBusy, match="Input/output error"):
        store.set_status(NATIVE, "running", job="13")
    assert store.read_manifest(NATIVE)["status"] == "planned"
    monkeypatch.setattr(os, "rename", real)
    m = store.read_manifest(NATIVE)
    legacy = f.parent / "navigate_s32M.pt"
    legacy.write_bytes(b"written again by the new attempt")
    m["retired_checkpoints"].append({"name": legacy.name, "path": str(legacy),
                                     "sha256": "0" * 64, "retired": "x", "why": "old"})
    store.atomic_write_json(store.manifest_path(NATIVE), m)
    m = store.set_status(NATIVE, "running", job="14")
    first, old = m["retired_checkpoints"]
    assert not f.exists() and Path(first["retired_path"]).exists()
    assert old["retired_path"] is None
    assert old["retired_path_note"].startswith(f"{legacy} had sha256 ")
    moved = m["unrecorded_set_aside"]
    assert [r["from"] for r in moved] == [str(legacy)] and not legacy.exists()
    assert Path(moved[0]["to"]).read_bytes() == b"written again by the new attempt"


# ---------------------------------------------------------------------------
# Round 12: the set-aside holds the start claim, results re-checks, nits


def _failed_with_target(monkeypatch, tmp_path):
    """A smoke training that recorded navigate_s16M.pt at u2, wrote a resume
    point at u3 and failed; ``pm plan`` then runs outside Slurm, on this
    host, as on a login node."""
    rid, d, cfg, save = _save_dir_case(monkeypatch, tmp_path)
    hook = store.TrainingHook(d)
    hook.start(cfg)
    target = save / "navigate_s16M.pt"
    save.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"16M at u2")
    hook.record_checkpoint(target, update=2)
    resume = _resume_point(save, b"resume point at u3")
    hook.fail("RuntimeError: a code error")
    monkeypatch.delenv("SLURM_JOB_ID")
    return rid, d, cfg, save, resume


@pytest.mark.parametrize("status", ["planned", "failed"])
def test_a_link_that_starts_during_a_set_aside_is_run_busy(monkeypatch, tmp_path, status):
    """Round 12 item 1: a fresh plan holds the start claim for the whole
    set-aside (from the move to planned, for a failed run), so a queued link
    whose start falls inside the scan for readers is RunBusy and changes
    nothing, and the set-aside finishes and releases the claim."""
    rid, d, cfg, save, resume = _failed_with_target(monkeypatch, tmp_path)
    if status == "planned":
        store.plan_run(rid, "smoke", {"config": cfg}, reason="rerun")
    real, refused = store.readers_of, []

    def a_link_starts(*a, **k):
        if (d / store.CLAIM).exists() and not refused:     # inside the set-aside
            monkeypatch.setenv("SLURM_JOB_ID", "777")
            try:
                store.TrainingHook(d).start(cfg, resume_from=resume, update=3)
            except store.RunBusy as exc:
                refused.append(str(exc))
            finally:
                monkeypatch.delenv("SLURM_JOB_ID")
        return real(*a, **k)

    monkeypatch.setattr(store, "readers_of", a_link_starts)
    m = store.plan_run(rid, "smoke", {"config": cfg}, reason="start over", fresh=True)
    (why,) = refused
    assert re.search(r"a process outside Slurm \(host .*, pid \d+\) holds the start "
                     r"claim .*, and pid \d+ still runs on ", why)
    assert m["status"] == "planned" and "777" not in m["slurm_jobs"]
    assert all(e["job"] != "777" for e in m["history"])
    assert m["history"][-1]["retired_checkpoints"] == ["navigate_s16M.pt"]
    assert [x["from"] for x in m["history"][-1]["set_aside"]] == [str(resume.parent)]
    assert not resume.exists() and not (d / store.CLAIM).exists()
    assert store.read_manifest(rid) == m


def test_a_set_aside_refuses_when_the_run_moved_during_the_scan(monkeypatch, tmp_path):
    """Round 12 item 1, the backstop: a writer that moves the run to running
    during the scan for readers without the claim owns it; the set-aside
    re-reads the manifest before its first write, refuses (RunBusy), and the
    running entry, its Slurm job and the resume point survive."""
    rid, d, cfg, save, resume = _failed_with_target(monkeypatch, tmp_path)
    store.plan_run(rid, "smoke", {"config": cfg}, reason="rerun")
    n = len(store.read_manifest(rid)["history"])
    real = store.readers_of

    def moves_to_running(*a, **k):
        store.set_status(rid, "running", job="777", resume_from=resume, resume_update=3)
        return real(*a, **k)

    monkeypatch.setattr(store, "readers_of", moves_to_running)
    with pytest.raises(store.RunBusy, match=re.escape(
            "its status went from planned to running; its history went from "
            f"{n} to {n + 1} entries. Nothing changed")):
        store.set_aside_resume(rid, "start over")
    m = store.read_manifest(rid)
    assert m["status"] == "running" and m["slurm_jobs"][-1] == "777"
    assert m["history"][-1]["job"] == "777" and len(m["history"]) == n + 1
    assert resume.exists() and set(m["checkpoints"]) == {"navigate_s16M.pt"}
    assert not (d / store.CLAIM).exists()


def test_a_set_aside_refuses_when_its_claim_was_taken(monkeypatch, tmp_path):
    """Round 12 item 1, the backstop: if the claim is no longer this call's
    after the scan, the set-aside refuses and leaves the other claim."""
    rid, d, cfg, save, resume = _failed_with_target(monkeypatch, tmp_path)
    store.plan_run(rid, "smoke", {"config": cfg}, reason="rerun")
    before = store.read_manifest(rid)
    real = store.readers_of

    def claim_taken(*a, **k):
        (d / store.CLAIM).unlink()
        _dead_claim(d / store.CLAIM, token="another")
        return real(*a, **k)

    monkeypatch.setattr(store, "readers_of", claim_taken)
    with pytest.raises(store.RunBusy, match="is no longer this process's. Nothing changed"):
        store.plan_run(rid, "smoke", {"config": cfg}, reason="start over", fresh=True)
    assert store.read_manifest(rid) == before and resume.exists()
    assert json.loads((d / store.CLAIM).read_text())["token"] == "another"


def test_a_set_aside_checks_its_claim_again_just_before_the_first_write(monkeypatch,
                                                                        tmp_path):
    """Round 13 item 9: a takeover after the backstop and before the first
    write (here while the checkpoints are retired) is RunBusy, and nothing
    changed."""
    rid, d, cfg, save, resume = _failed_with_target(monkeypatch, tmp_path)
    store.plan_run(rid, "smoke", {"config": cfg}, reason="rerun")
    before = store.read_manifest(rid)
    real = store._retire_checkpoints

    def claim_taken(*a, **k):
        (d / store.CLAIM).unlink()
        _dead_claim(d / store.CLAIM, token="another")
        return real(*a, **k)

    monkeypatch.setattr(store, "_retire_checkpoints", claim_taken)
    with pytest.raises(store.RunBusy, match=re.escape(
            "is no longer this process's (taken over just before the set-aside's first "
            "write). Nothing changed")):
        store.set_aside_resume(rid, "start over")
    assert store.read_manifest(rid) == before and resume.exists()
    assert json.loads((d / store.CLAIM).read_text())["token"] == "another"


def test_a_set_aside_keeps_a_write_made_during_its_scan(monkeypatch, tmp_path):
    """Round 13 item 9: the set-aside writes from the manifest it reads after
    the scan, so a write made meanwhile that adds no history entry (here a
    verdict) is kept, not overwritten by the manifest read before."""
    rid, d, cfg, save, resume = _failed_with_target(monkeypatch, tmp_path)
    store.plan_run(rid, "smoke", {"config": cfg}, reason="rerun")
    real = store.readers_of
    verdict = {"verdict": "valid", "time": "2026-12-03T00:00:00+00:00"}

    def writes_a_verdict(*a, **k):
        m = store.read_manifest(rid)
        m["validation"] = verdict
        store.atomic_write_json(d / store.MANIFEST, m)
        return real(*a, **k)

    monkeypatch.setattr(store, "readers_of", writes_a_verdict)
    m = store.set_aside_resume(rid, "start over")
    assert not resume.exists() and len(m["history"][-1]["set_aside"]) == 1
    assert store.read_manifest(rid)["validation"] == verdict


@pytest.mark.parametrize("role, text", [
    ("plan", "held the start claim for a fresh plan and ended before it let the claim go"),
    ("restamp", "held the start claim for a contract re-stamp and ended before it let "
                "the claim go"),
    ("start", "held the start claim and stopped before its first heartbeat"),
    (None, "held the start claim and ended without letting it go")])
def test_a_taken_claim_is_described_by_what_its_holder_was_doing(monkeypatch, tmp_path,
                                                                  role, text):
    """Round 13 item 9: the claim file records its holder's role (a link's
    start, or a fresh plan), and the takeover's note says which; a claim
    from before round 13 has no role and a neutral note."""
    rid, d, cfg, save, resume = _failed_with_target(monkeypatch, tmp_path)
    store.plan_run(rid, "smoke", {"config": cfg}, reason="rerun")
    seen = {}
    real = store.readers_of

    def look(*a, **k):
        seen.update(json.loads((d / store.CLAIM).read_text()))
        return real(*a, **k)

    monkeypatch.setattr(store, "readers_of", look)
    _dead_claim(d / store.CLAIM, role=role)
    monkeypatch.setattr(store, "_squeue_states", lambda job: [])         # 111 ended
    m = store.set_aside_resume(rid, "start over")
    assert seen["role"] == "plan"                       # the set-aside's own claim
    assert m["history"][-1]["start_claim_taken_over"] == (
        f"Slurm job 111 (host node1, pid 7) {text} (Slurm job 111 has ended)")
    hook = store.TrainingHook(d)
    hook.claim()
    assert json.loads((d / store.CLAIM).read_text())["role"] == "start"
    hook._release_claim()


def test_the_loader_refuses_an_index_the_store_has_moved_past(tmp_path):
    """Round 12 item 2: runs() checks each row's superseded column against
    the store, and table() also checks that each run it counts is still
    complete and validated with a summary. Either raises StaleIndex naming
    `pm index` before it loads anything: never a raw FileNotFoundError,
    never a run silently dropped."""
    f, rid16, fields = _complete_16m(tmp_path)
    sha = contract.file_sha256(f)
    path = store.index_path()
    store.write_index()
    before_retirement = path.read_bytes()
    _retire_fresh()
    why = (f"{rid16}: its parent {NATIVE} retired navigate_s16M.pt (sha256 {sha}), the file "
           "it read, at ")
    for call in (results.runs, lambda: results.runs(include_superseded=True, model="iw"),
                 lambda: results.table(model="iw")):
        with pytest.raises(results.StaleIndex, match=re.escape(
                "rebuild it with `pm index`: " + why)):
            call()
    store.write_index()
    while_superseded = path.read_bytes()
    assert results.runs(run_id=rid16).empty and results.table(model="iw").empty
    # Planned again on the new attempt: its summary moves into superseded.<UTC>/.
    _new_attempt_writes(f)
    store.plan_run(rid16, "protocol", fields, reason="its parent ran again from u0")
    no_longer = (f"{rid16}: the index says it is superseded (its parent {NATIVE} retired "
                 "navigate_s16M.pt")
    for call in (lambda: results.runs(model="iw"), lambda: results.table(model="iw")):
        with pytest.raises(results.StaleIndex, match=re.escape(no_longer)) as exc:
            call()
        assert str(exc.value).endswith("and it is no longer (it is planned now)")
    path.write_bytes(before_retirement)
    # Round 13 item 6: runs() too refuses a row the index says is complete.
    for call in (lambda: results.runs(run_id=rid16), lambda: results.table(model="iw")):
        with pytest.raises(results.StaleIndex, match=re.escape(
                "rebuild it with `pm index`: "
                f"{rid16}: the index counts it complete, and it is planned now")):
            call()
    store.write_index()
    assert results.table(model="iw").empty
    assert results.runs(run_id=rid16)["status"].tolist() == ["planned"]
    assert while_superseded != before_retirement


def test_runs_refuses_a_complete_row_whose_verdict_or_summary_changed(monkeypatch):
    """Round 13 item 6: for a row the index says is complete, runs() compares
    the status, the validation verdict and the summary with the store now,
    so neither runs() nor table() returns a run that is no longer complete,
    valid and scored. Since round 14 item 9 a row of another status is
    checked for whether the run is complete now."""
    rid = contract_protocol_run()
    score.score(rid)
    assert store.validate(rid).valid
    later = contract_protocol_run(PAPER_RUN.replace("--p0", "--p1"), complete=False)
    store.write_index()
    assert results.runs(run_id=rid)["status"].tolist() == ["complete"]
    real = store.read_manifest

    def verdict_now_invalid(run):
        m = real(run)
        if m["run_id"] == rid:
            m["validation"] = dict(m["validation"], verdict="invalid")
        return m

    def refused(text):
        for call in (lambda: results.runs(run_id=rid), lambda: results.table(model="iw")):
            with pytest.raises(results.StaleIndex, match=re.escape(
                    f"rebuild it with `pm index`: {rid}: {text}")):
                call()

    monkeypatch.setattr(store, "read_manifest", verdict_now_invalid)
    refused("the index says its validation verdict is valid, and it is invalid now")
    monkeypatch.setattr(store, "read_manifest", real)
    d = store.run_path(rid)
    os.chmod(d, os.stat(d).st_mode | stat.S_IWUSR)
    (d / store.SUMMARY).rename(d / "summary.aside")
    refused(f"the index says it has a {store.SUMMARY}, and it has none now")
    store.write_index()
    assert results.table(model="iw").empty
    (d / "summary.aside").rename(d / store.SUMMARY)
    with pytest.raises(results.StaleIndex, match=re.escape(
            f"{rid}: the index says it has no {store.SUMMARY}, and it has one now")):
        results.runs(run_id=rid)
    store.write_index()
    assert results.table(model="iw")["run_id"].unique().tolist() == [rid]
    # The index says `later` is planned; it completed since (round 14 item 9).
    lr = store.parse_run_id(later)
    store.write_record(later, store.BLOCKEND, patterned_blockend(lr.n_arenas, 20))
    store.write_record(later, store.PER_UPDATE,
                       synthetic_per_update(lr.n_arenas, lr.schedule))
    store.set_status(later, "running", job="103")
    store.set_status(later, "complete")
    with pytest.raises(results.StaleIndex, match=re.escape(
            f"{later}: the index says it is planned, and it is complete now, after "
            "the index was written")):
        results.runs(run_id=later)


def test_runs_and_table_refuse_a_run_completed_after_the_index(monkeypatch):
    """Round 14 item 9: runs() and table() filtered on the index's status
    before the check against the store, so a run that completed after the
    index was written was left out of runs(status="complete") and table().
    The check now goes first, so both raise StaleIndex, for a row the index
    says is running and for one it wrote as unreadable; a row still
    unreadable, or one whose status changed among the others, is not a
    difference."""
    done = contract_protocol_run()
    score.score(done)
    assert store.validate(done).valid
    late = contract_protocol_run(PAPER_RUN.replace("--p0", "--p1"), complete=False)
    lost = contract_protocol_run(PAPER_RUN.replace("--p0", "--p2"), complete=False)
    store.set_status(late, "running", job="103")
    real = store.read_manifest

    def unreadable(run):
        if str(run).rsplit("/", 1)[-1] == lost:
            raise store.StoreError(f"{lost}: manifest unreadable (test)")
        return real(run)

    monkeypatch.setattr(store, "read_manifest", unreadable)
    store.write_index()
    assert results.runs(kind="protocol", status="complete")["run_id"].tolist() == [done]
    assert results.table(model="iw")["run_id"].unique().tolist() == [done]
    monkeypatch.setattr(store, "read_manifest", real)
    # A status change that adds no complete run: planned to failed.
    store.set_status(lost, "failed", reason="test", cause="raised")
    assert results.runs(kind="protocol", status="complete")["run_id"].tolist() == [done]

    def complete(run_id, job):
        r = store.parse_run_id(run_id)
        store.write_record(run_id, store.BLOCKEND, patterned_blockend(r.n_arenas, 20))
        store.write_record(run_id, store.PER_UPDATE,
                           synthetic_per_update(r.n_arenas, r.schedule))
        if store.read_manifest(run_id)["status"] != "running":
            store.set_status(run_id, "running", job=job)
        store.set_status(run_id, "complete")

    complete(late, "103")
    said = (f"{late}: the index says it is running, and it is complete now, after "
            "the index was written")
    for call in (lambda: results.runs(kind="protocol", status="complete"),
                 lambda: results.runs(status="running"),
                 lambda: results.runs(model="iw", valid=True),
                 lambda: results.table(model="iw")):
        with pytest.raises(results.StaleIndex, match=re.escape(said)):
            call()
    store.write_index()
    assert results.runs(kind="protocol", status="complete")["run_id"].tolist() == [done, late]
    # The index wrote `lost` as unreadable; it reads now and is complete.
    monkeypatch.setattr(store, "read_manifest", unreadable)
    store.write_index()
    monkeypatch.setattr(store, "read_manifest", real)
    assert results.runs(kind="protocol", status="complete")["run_id"].tolist() == [done, late]
    store.set_status(lost, "planned", reason="test rerun")
    complete(lost, "104")
    # Its row has no kind or model to filter on, so every query checks it.
    for call in (lambda: results.runs(kind="protocol", status="complete"),
                 lambda: results.runs(run_id=done),
                 lambda: results.table(model="iw")):
        with pytest.raises(results.StaleIndex, match=re.escape(
                f"{lost}: the index could not read its manifest, and it is complete "
                "now, after the index was written")):
            call()
    store.write_index()
    assert results.runs(kind="protocol", status="complete")["run_id"].tolist() == [
        done, late, lost]


def test_table_refuses_a_filter_that_would_override_its_selection():
    """Round 14 item 8: table() selects complete, validated valid protocol
    runs with a summary itself. A caller's filter on kind, status, valid or
    has_summary would override that (valid=False returned invalid runs), so
    it is refused, whatever its value; runs() still filters on them."""
    rid = contract_protocol_run()
    score.score(rid)
    assert store.validate(rid).valid
    store.write_index()
    for kw in ({"valid": False}, {"valid": True}, {"status": "failed"},
               {"has_summary": False}, {"kind": ["protocol", "smoke"]}):
        with pytest.raises(ValueError, match=re.escape(
                f"table() takes no filter on {sorted(kw)}: it selects complete, "
                "validated valid protocol runs with a summary itself")):
            results.table(model="iw", **kw)
    assert results.table(model="iw")["run_id"].unique().tolist() == [rid]
    assert results.runs(valid=True, status="complete")["run_id"].tolist() == [rid]


def test_a_superseded_run_with_a_subdirectory_is_planned_again(tmp_path):
    """Round 12 item 3a: make_readonly took the write bit off a complete
    run's subdirectory, and moving a directory rewrites its "..". The
    set-aside gives it back just before the move; the set-aside directory is
    read-only after."""
    f, rid16, fields = _complete_16m(tmp_path)
    d = store.run_path(rid16)
    os.chmod(d, os.stat(d).st_mode | stat.S_IWUSR)
    (d / "traces" / "deep").mkdir(parents=True)
    (d / "traces" / "deep" / "a.npz").write_bytes(b"trace")
    store.make_readonly(d)
    assert not os.stat(d / "traces").st_mode & stat.S_IWUSR
    _retire_fresh()
    _new_attempt_writes(f)
    m = store.plan_run(rid16, "protocol", fields, reason="its parent ran again from u0")
    aside = Path(m["history"][-1]["results_set_aside"])
    assert "traces" in m["history"][-2]["results_set_aside"]["files"]
    assert (aside / "traces" / "deep" / "a.npz").read_bytes() == b"trace"
    assert not (d / "traces").exists() and store.writable_paths(aside) == []


def test_the_move_to_complete_reads_the_parent_again_after_a_hiccup(monkeypatch, tmp_path):
    """Round 12 item 3c: a failed read of the parent's manifest at the move
    to complete is tried again (PARENT_READ_RETRY_S), so one NFS hiccup at
    the very end does not fail a finished run. A read that keeps failing is
    still a StoreError, and the run is left running."""
    import sys
    f, rid16, fields = _native_with_16m(tmp_path)
    store.write_record(rid16, store.BLOCKEND, patterned_blockend(10, 20))
    store.write_record(rid16, store.PER_UPDATE, synthetic_per_update(10, 100))
    monkeypatch.setattr(store, "PARENT_READ_RETRY_S", (0.0, 0.0, 0.0))
    real, fails = store.read_manifest, {"left": 4}

    def flaky(run):
        if sys._getframe(1).f_code.co_name == "_parent_record_gone" and fails["left"]:
            fails["left"] -= 1
            raise OSError(116, "Stale file handle")
        return real(run)

    monkeypatch.setattr(store, "read_manifest", flaky)
    before = real(rid16)
    with pytest.raises(store.StoreError, match=re.escape(
            f"its parent {NATIVE}'s manifest cannot be read ([Errno 116] Stale file handle; "
            "tried 4 times)")):
        store.set_status(rid16, "complete")
    assert real(rid16) == before
    fails["left"] = 3
    assert store.set_status(rid16, "complete")["status"] == "complete"
    assert fails["left"] == 0


def _resumes_before_a_target(monkeypatch, tmp_path):
    """A smoke training that recorded navigate_s16M.pt at u10, has a resume
    point at u3 and failed; renames to a .retired. name fail."""
    rid, d, cfg, save = _save_dir_case(monkeypatch, tmp_path)
    hook = store.TrainingHook(d)
    hook.start(cfg)
    target = save / "navigate_s16M.pt"
    save.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"16M at u10")
    hook.record_checkpoint(target, update=10)
    resume = _resume_point(save, b"resume point at u3")
    hook.fail("RuntimeError: node lost")
    real = os.rename

    def failing(src, dst):
        if store.RETIRED_SUFFIX in str(dst):
            raise OSError(13, "Permission denied")
        return real(src, dst)

    monkeypatch.setattr(os, "rename", failing)
    return rid, d, cfg, target, resume, real


def test_a_start_that_cannot_rename_a_retired_file_is_retried_then_fails(monkeypatch,
                                                                         tmp_path):
    """Round 12 item 3d: a start that cannot rename a retired file aside is
    RetiredFileBusy (a RunBusy: train_navigate's main leaves the run alone,
    and the next link tries again with no counted failure), logged in a
    history entry at the current status. After RETIRED_RENAME_REFUSALS (3)
    refusals in a row the next start is a plain StoreError, which fails the
    run as before."""
    rid, d, cfg, target, resume, _ = _resumes_before_a_target(monkeypatch, tmp_path)
    store.plan_run(rid, "smoke", {"config": cfg}, reason="node lost")
    for k in (1, 2, 3):
        with pytest.raises(store.RetiredFileBusy, match=re.escape(
                f"could not rename the retired checkpoints ['navigate_s16M.pt'] aside "
                f"([Errno 13] Permission denied); the run is left planned for the next "
                f"link to try again (refusal {k} of 3 in a row")):
            store.TrainingHook(d).start(cfg, resume_from=resume, update=3)
        m = store.read_manifest(rid)
        assert m["status"] == "planned" and m["history"][-1]["retired_rename_refused"] == k
        assert m["history"][-1]["job"] == "111" and not (d / store.CLAIM).exists()
        assert target.exists() and store.validate(rid, write=False).valid
    assert store._resubmissions(m) == store._resubmissions(
        {"history": m["history"][:-3]})                    # no refusal counts
    before = store.read_manifest(rid)
    hook = store.TrainingHook(d)
    with pytest.raises(store.RetiredRenameFailed, match=re.escape(
            "after 3 starts in a row were refused for the same reason "
            "(RETIRED_RENAME_REFUSALS = 3); the run fails")) as exc:
        hook.start(cfg, resume_from=resume, update=3)
    assert not isinstance(exc.value, store.RunBusy)
    assert store.read_manifest(rid) == before
    try:                                                   # as train_navigate's main does
        raise exc.value
    except store.StoreError as e:
        hook.fail(f"StoreError: {e}")
    assert store.read_manifest(rid)["status"] == "failed" and target.exists()
    assert store.end_cause(rid) == "retired_rename"        # round 13 item 1


def test_a_refused_start_keeps_the_resume_mark_and_the_count_resets(monkeypatch, tmp_path):
    """Round 12 item 3d: a refusal entry is not the failure a resume mark
    answers, so the next link still continues on the same mark; a start
    resets the count of refusals in a row; the continuation is one
    resubmission."""
    rid, d, cfg, target, resume, real = _resumes_before_a_target(monkeypatch, tmp_path)
    store.mark_resume(rid, "node lost")
    with pytest.raises(store.RetiredFileBusy, match=r"left failed .* \(refusal 1 of 3"):
        store.TrainingHook(d).start(cfg, resume_from=resume, update=3)
    assert store.validate(rid, write=False).warnings == []      # the mark still answers
    monkeypatch.setattr(os, "rename", real)
    store.TrainingHook(d).start(cfg, resume_from=resume, update=3)
    m = store.read_manifest(rid)
    assert m["status"] == "running" and m["history"][-1]["resume"]["reason"] == "node lost"
    assert len(store._resubmissions(m)) == 1 and not target.exists()
    assert Path(m["retired_checkpoints"][-1]["retired_path"]).read_bytes() == b"16M at u10"


# ---------------------------------------------------------------------------
# Round 12 item 6: supersession follows a training that forked a file
# ---------------------------------------------------------------------------

FORK = AIDED_ID.replace("s43", "s42")
FORK_RUN = f"{FORK}@16M--10x100--p0"


def _fork_run_fields(rid, sha, ff):
    cfg = protocol_config("ictx", store.read_manifest(FORK)["config"], sha,
                          train_kind="ictx-aided-train",
                          protocol_seed=store.parse_run_id(rid).protocol_seed)
    return {"config": cfg, "testset_hash": sha, "final": True,
            "contract_kind": "ictx-protocol", "parent_checkpoint": str(ff)}


def _fork_chain(fork_status="complete", run_status="complete"):
    """The two-level chain: the decode pretraining DPRE_ID, complete with its
    navigate_final.pt recorded; the aided fork FORK of that file, started
    (so it records the file it forked) with its navigate_s16M.pt recorded,
    then ``fork_status``; and FORK_RUN, a protocol run of FORK @16M, then
    ``run_status`` (complete: its records written, scored and validated).
    Returns (the pretraining's file, the fork's file)."""
    f = make_dpre()
    ff = Path(make_parent(FORK, label="16M", status=fork_status, kind="ictx-aided-train",
                          cfg=aided_config(42, f)))
    store.plan_run(FORK_RUN, "protocol", _fork_run_fields(FORK_RUN, registered_testset(), ff))
    store.set_status(FORK_RUN, "running", job="5")
    if run_status == "complete":
        store.write_record(FORK_RUN, store.BLOCKEND, patterned_blockend(10, 20))
        store.write_record(FORK_RUN, store.PER_UPDATE, synthetic_per_update(10, 100))
        store.set_status(FORK_RUN, "complete")
        score.score(FORK_RUN)
        v = store.validate(FORK_RUN)
        assert v.valid, v.problems
    return f, ff


def _pretraining_fails_by_hand():
    """DPRE_ID, complete, made failed by editing its manifest. The store never
    plans a complete run again, and a fork plans, starts and validates only
    on a complete pretraining, so no store call retires a file a fork read
    today; the test makes the state a fresh rerun would retire from."""
    d = store.run_path(DPRE_ID)
    for p in (d, *d.rglob("*")):
        if p.is_dir():
            os.chmod(p, os.stat(p).st_mode | stat.S_IWUSR)
    m = store.read_manifest(DPRE_ID)
    why = "test: failed after it recorded its files"
    m.update(status="failed", reason=why, ended=store.now_iso())
    m["history"].append({"status": "failed", "time": store.now_iso(), "reason": why,
                         "job": None, "env_steps": 0})
    store.atomic_write_json(d / store.MANIFEST, m)


def _fresh_pretraining(**kw):
    return store.plan_run(DPRE_ID, "training",
                          {"config": store.read_manifest(DPRE_ID)["config"],
                           "contract_kind": "ictx-decode-pretrain"},
                          reason="the decode pretraining had a bug", fresh=True, **kw)


def test_supersession_follows_a_fork_to_the_runs_that_read_it():
    """Item 6, the two-level chain: pretraining, aided fork, protocol run. The
    fork records the file it forked at its move to running, so it is a
    reader of the pretraining, and the protocol run that read the fork's
    checkpoint is one through it. A fresh plan of the pretraining lists both
    and refuses, changing nothing; acknowledged, the log lists both, the
    fork is superseded (its parent retired the file it forked) and so is the
    protocol run (its parent is superseded). Both stay valid, checked against
    the files as kept; the index and the loader leave both out; the fork is
    not planned again under its id, and no protocol run plans on it."""
    f, ff = _fork_chain()
    sha = contract.file_sha256(f)
    pm = store.read_manifest(DPRE_ID)
    m = store.read_manifest(FORK)
    assert (m["parent"], m["parent_checkpoint"], m["parent_checkpoint_sha256"]) == (
        DPRE_ID, os.path.realpath(f), sha)
    assert m["parent_checkpoint_record_time"] == pm["checkpoints"]["navigate_final.pt"]["time"]
    v = store.validate(FORK, write=False)
    assert v.valid, v.problems
    readers = [{"run_id": FORK, "status": "complete", "name": "navigate_final.pt"},
               {"run_id": FORK_RUN, "status": "complete", "name": "navigate_final.pt",
                "via": [FORK]}]
    assert store.readers_of(DPRE_ID) == readers
    _pretraining_fails_by_hand()
    before = store.read_manifest(DPRE_ID)
    with pytest.raises(store.DependentsExist, match=re.escape(
            "a fresh plan retires its recorded checkpoints ['navigate_final.pt'], and 2 "
            f"run(s) read them: {FORK} (complete, read navigate_final.pt); {FORK_RUN} "
            f"(complete, read navigate_final.pt through {FORK}).")) as exc:
        _fresh_pretraining()
    assert exc.value.readers == readers
    assert "a training that forked a retired file" in str(exc.value)
    assert store.read_manifest(DPRE_ID) == before and f.exists()
    m = _fresh_pretraining(supersede_dependents=True)
    e = m["retired_checkpoints"][-1]
    assert e["readers"] == [{"run_id": FORK, "status": "complete"},
                            {"run_id": FORK_RUN, "status": "complete", "via": [FORK]}]
    assert e["readers_acknowledged"]["runs"] == readers
    entry = next(h for h in reversed(m["history"]) if "supersede_dependents" in h)
    assert entry["supersede_dependents"]["runs"] == readers
    assert (f"that supersedes the runs that read them {NOTE}: ['{FORK}', '{FORK_RUN} "
            f"(through {FORK})']") in entry["reason"]
    kept = e["retired_path"]
    assert Path(kept).read_bytes() == b"decode pretraining checkpoint" and not f.exists()
    sup = store.superseded(store.read_manifest(FORK))
    why = (f"its parent {DPRE_ID} retired navigate_final.pt (sha256 {sha}), the file it "
           "read, at ")
    assert sup["reason"].startswith(why) and sup["via"] == [] and sup["retired_path"] == kept
    run_sup = store.superseded(store.read_manifest(FORK_RUN))
    assert run_sup["reason"].startswith(f"its parent {FORK} is superseded: {why}")
    assert run_sup["via"] == [FORK] and run_sup["retired_path"] == str(ff)
    assert run_sup["root"] == sup["root"]
    for rid in (FORK, FORK_RUN):
        v = store.validate(rid, write=False)
        assert v.valid, (rid, v.problems)
        assert any(w.startswith("superseded: ") for w in v.warnings), v.warnings
    # The kept files are what the validator reads now.
    os.chmod(kept, 0o644)
    Path(kept).write_bytes(b"changed")
    for rid in (FORK, FORK_RUN):
        problems = store.validate(rid, write=False).problems
        assert any("decode_pretrain_parent_sha256" in p and "kept at" in p
                   for p in problems), (rid, problems)
    Path(kept).write_bytes(b"decode pretraining checkpoint")
    store.write_index()
    assert results.runs(run_id=FORK).empty and results.runs(run_id=FORK_RUN).empty
    assert results.table(model="ictx").empty
    rows = results.runs(include_superseded=True)
    assert set(rows.loc[rows["superseded"].notna(), "run_id"]) == {FORK, FORK_RUN}
    with pytest.raises(store.StoreError, match=f"{FORK} is superseded .*not planned again "
                       "under its id"):
        store.plan_run(FORK, "training", {"config": store.read_manifest(FORK)["config"],
                                          "contract_kind": "ictx-aided-train"},
                       reason="its parent ran again")
    rerun = store.read_manifest(FORK_RUN)
    with pytest.raises(store.StoreError, match=f"the parent training {FORK} is superseded"):
        store.plan_run(FORK_RUN, "protocol", _fork_run_fields(
            FORK_RUN, rerun["testset_hash"], ff), reason="its parent's parent ran again")


def test_a_running_fork_ends_failed_at_its_next_link_or_its_end(monkeypatch):
    """Item 6: a fork whose parent's file is retired under it ends failed
    with ParentRetired at its next link (TrainingHook.start), or at its move
    to complete if it gets there first; a stopped one is left as it is. A
    protocol run that read a superseded fork's checkpoint cannot end
    complete either, and one planned on the fork before cannot start."""
    monkeypatch.setenv("SLURM_JOB_ID", "111")
    monkeypatch.delenv("SLURM_RESTART_COUNT", raising=False)
    f, ff = _fork_chain(fork_status="running", run_status="running")
    other = AIDED_ID                       # seed 43, a second fork of the same file
    make_parent(other, label="16M", status="running", kind="ictx-aided-train",
                cfg=aided_config(43, f))
    late = FORK_RUN.replace("--p0", "--p1")
    store.plan_run(late, "protocol", _fork_run_fields(late, registered_testset(seed=1), ff))
    _pretraining_fails_by_hand()
    with pytest.raises(store.DependentsExist) as exc:
        _fresh_pretraining()
    assert [r["run_id"] for r in exc.value.readers] == [FORK, other, FORK_RUN]
    _fresh_pretraining(supersede_dependents=True)
    cfg = store.read_manifest(FORK)["config"]
    hook = store.TrainingHook(store.run_path(FORK))
    with pytest.raises(store.ParentRetired, match=re.escape(
            f"{FORK} did not start: parent checkpoint retired during the run: its parent "
            f"{DPRE_ID} retired navigate_final.pt")) as exc:
        hook.start(cfg)
    assert "It ended failed." in str(exc.value)
    m = store.read_manifest(FORK)
    assert m["status"] == "failed" and m["slurm_jobs"][-1] == "100"
    assert store.end_cause(FORK) == "parent_retired"                     # round 13
    assert m["reason"].startswith("parent checkpoint retired during the run: its parent "
                                  f"{DPRE_ID} retired navigate_final.pt")
    assert not hook.claim_path.exists()
    with pytest.raises(store.ParentRetired, match="It is left failed"):
        store.TrainingHook(store.run_path(FORK)).start(cfg)
    assert store.read_manifest(FORK)["history"] == m["history"]
    with pytest.raises(store.ParentRetired, match=f"{other} did not end complete: parent "
                       "checkpoint retired during the run: the run read navigate_final.pt"):
        store.set_status(other, "complete", env_steps=1_000_000)
    assert store.read_manifest(other)["status"] == "failed"
    assert store.end_cause(other) == "parent_retired"
    store.write_record(FORK_RUN, store.BLOCKEND, patterned_blockend(10, 20))
    store.write_record(FORK_RUN, store.PER_UPDATE, synthetic_per_update(10, 100))
    with pytest.raises(store.ParentRetired, match=re.escape(
            "parent checkpoint retired during the run: the run read navigate_s16M.pt of "
            f"its parent {FORK}, which is superseded: its parent {DPRE_ID} retired")):
        store.set_status(FORK_RUN, "complete")
    assert store.read_manifest(FORK_RUN)["status"] == "failed"
    with pytest.raises(store.StoreError, match=f"its training {FORK} is superseded"):
        store.set_status(late, "running", job="9")
    assert store.read_manifest(late)["status"] == "planned"


def test_a_superseded_fork_comes_back_as_a_new_lineage():
    """Round 13 item 14: a superseded fork is not planned again under its id;
    the refusal names the new lineage's id, and the store plans, runs and
    validates the new lineage under a new model token for both the
    pretraining and the fork (gru512r2), with a protocol run of the new
    fork. The old lineage stays superseded."""
    assert store.new_lineage_model("ictx-gru512") == "ictx-gru512r2"
    assert store.new_lineage_model("ictx-gru512-dpre") == "ictx-gru512r2-dpre"
    assert store.new_lineage_model("ictx-gru2048r2") == "ictx-gru2048r3"
    with pytest.raises(store.StoreError, match="has no GRU token"):
        store.new_lineage_model("iw-pre")
    f, ff = _fork_chain()
    _pretraining_fails_by_hand()
    _fresh_pretraining(supersede_dependents=True)
    new_fork = FORK.replace("gru512", "gru512r2")
    with pytest.raises(store.StoreError, match=re.escape(
            "A new lineage takes a new model token for both the pretraining and the "
            f"trainings that fork it, such as {new_fork}")):
        store.plan_run(FORK, "training", {"config": store.read_manifest(FORK)["config"],
                                          "contract_kind": "ictx-aided-train"},
                       reason="its parent ran again")
    new_dpre = DPRE_ID.replace("gru512", "gru512r2")
    assert store.decode_parent_id(store.parse_run_id(new_fork),
                                  contract.load()["kinds"]["ictx-aided-train"]) == new_dpre
    f2 = make_dpre(new_dpre, body=b"the new lineage's decode pretraining")
    ff2 = Path(make_parent(new_fork, label="16M", kind="ictx-aided-train",
                           cfg=aided_config(42, f2)))
    run2 = FORK_RUN.replace(FORK, new_fork)
    sha = registered_testset()
    store.plan_run(run2, "protocol", {
        "config": protocol_config("ictx", store.read_manifest(new_fork)["config"], sha,
                                  train_kind="ictx-aided-train"),
        "testset_hash": sha, "final": True, "contract_kind": "ictx-protocol",
        "parent_checkpoint": str(ff2)})
    for rid in (new_dpre, new_fork):
        v = store.validate(rid, write=False)
        assert v.valid, (rid, v.problems)
    assert store.read_manifest(run2)["parent"] == new_fork
    assert store.superseded(store.read_manifest(FORK)) is not None
    assert store.superseded(store.read_manifest(new_fork)) is None


def test_superseded_reads_each_manifest_of_a_chain_once(monkeypatch):
    """Round 13 item 12: superseded()'s recursion shares superseded_reason's
    cache, so the index's walk over a chain reads each parent once (here
    DPRE_ID and FORK for the rows FORK and FORK_RUN: 2 reads, not 3)."""
    _fork_chain()
    _pretraining_fails_by_hand()
    _fresh_pretraining(supersede_dependents=True)
    rows = [store.read_manifest(rid) for rid in (FORK, FORK_RUN)]
    real, read = store.read_manifest, []

    def counting(run):
        read.append(Path(os.fspath(run)).name)
        return real(run)

    monkeypatch.setattr(store, "read_manifest", counting)
    parents: dict = {}
    reasons = [store.superseded_reason(m, parents) for m in rows]
    assert sorted(read) == sorted([DPRE_ID, FORK])
    monkeypatch.setattr(store, "read_manifest", real)
    assert reasons == [store.superseded(m)["reason"] for m in rows]
    assert reasons[1].startswith(f"its parent {FORK} is superseded: ")


def test_a_fork_that_meets_parent_retired_at_its_finish_never_beats_complete(monkeypatch):
    """Round 13 item 12: TrainingHook.finish writes the complete heartbeat
    only after the move to complete. A fork whose parent retired the file it
    forked meets ParentRetired at that move: the run ends failed and its
    heartbeat says failed, not complete. The finish that succeeds is the
    next test (round 14 item 12)."""
    monkeypatch.setenv("SLURM_JOB_ID", "111")
    monkeypatch.delenv("SLURM_RESTART_COUNT", raising=False)
    f = make_dpre()
    d = paths.run_dir(FORK)
    cfg = aided_config(42, f)
    cfg["seed"], cfg["arena_stream"], cfg["save_dir"] = 42, stream_file(42), str(d / "ckpts")
    store.plan_run(FORK, "training", {"config": cfg, "contract_kind": "ictx-aided-train"})
    hook = store.TrainingHook(d)
    hook.start(cfg)
    hook.beat(5, 1_000_000)
    _pretraining_fails_by_hand()
    _fresh_pretraining(supersede_dependents=True)
    with pytest.raises(store.ParentRetired, match=f"{FORK} did not end complete"):
        hook.finish(env_steps=1_000_000)
    assert store.read_manifest(FORK)["status"] == "failed"
    hb = json.loads((d / store.HEARTBEAT).read_text())
    assert hb["state"] == "failed" and hook.heartbeat._thread is None
    hook.fail("ParentRetired: as raised above")                  # the trainer's except
    assert json.loads((d / store.HEARTBEAT).read_text())["state"] == "failed"


def test_a_fork_that_finishes_writes_its_complete_heartbeat_into_a_read_only_dir(monkeypatch):
    """Round 13 item 12, the finish that succeeds (round 14 item 12): the
    move to complete makes the run directory read-only while the heartbeat
    still says running, and only then does TrainingHook.finish write the
    complete heartbeat, into the read-only directory, which stays
    read-only."""
    monkeypatch.setenv("SLURM_JOB_ID", "111")
    monkeypatch.delenv("SLURM_RESTART_COUNT", raising=False)
    f = make_dpre()
    d = paths.run_dir(FORK)
    cfg = aided_config(42, f)
    cfg["seed"], cfg["arena_stream"], cfg["save_dir"] = 42, stream_file(42), str(d / "ckpts")
    store.plan_run(FORK, "training", {"config": cfg, "contract_kind": "ictx-aided-train"})
    hook = store.TrainingHook(d)
    hook.start(cfg)
    hook.beat(5, 1_000_000)
    real, seen = store.set_status, {}

    def set_status(run, status, **kw):
        out = real(run, status, **kw)
        if status == "complete":
            seen["state"] = json.loads((d / store.HEARTBEAT).read_text())["state"]
            seen["writable"] = bool(os.stat(d).st_mode & stat.S_IWUSR)
        return out

    monkeypatch.setattr(store, "set_status", set_status)
    hook.finish(env_steps=1_000_000)
    assert seen == {"state": "running", "writable": False}       # at the move
    assert store.read_manifest(FORK)["status"] == "complete"
    assert json.loads((d / store.HEARTBEAT).read_text())["state"] == "complete"
    assert hook.heartbeat._thread is None
    assert not os.stat(d).st_mode & stat.S_IWUSR


def test_a_fork_with_a_live_writer_is_left_to_it(monkeypatch):
    """Item 6: a second start of a superseded fork while its live link may
    still be training it is RunBusy and changes nothing; the live link
    meets ParentRetired at its end."""
    monkeypatch.setenv("SLURM_JOB_ID", "111")
    monkeypatch.delenv("SLURM_RESTART_COUNT", raising=False)
    f, ff = _fork_chain(fork_status="running", run_status="running")
    _pretraining_fails_by_hand()
    _fresh_pretraining(supersede_dependents=True)
    d = store.run_path(FORK)
    live = store.TrainingHook(d)
    monkeypatch.setattr(store.TrainingHook, "_busy",
                        lambda self: "heartbeat says running, written by job 222")
    before = store.read_manifest(FORK)
    with pytest.raises(store.RunBusy, match="written by job 222"):
        live.start(store.read_manifest(FORK)["config"])
    assert store.read_manifest(FORK) == before


# ---------------------------------------------------------------------------
# Round 13 item 1: every end records its cause
# ---------------------------------------------------------------------------

def test_every_end_records_a_cause_from_a_fixed_set():
    """A move to failed or killed needs a cause from END_CAUSES; it goes in
    the manifest's end_cause and the history entry's cause, and end_cause
    reads it (by manifest, run id or directory) while the run is stopped.
    Any other move clears it, a cause with another status is refused, and a
    manifest written before round 13 reads as None."""
    assert store.END_CAUSES == ("signal", "raised", "refused", "parent_retired",
                                "parent_changed", "retired_rename", "lost",
                                "stopped")                        # round 15 item 1
    rid = "smoke--T2-iw-pre-noxi-s42"
    m = store.plan_run(rid, "smoke", {"config": {}})
    assert m["end_cause"] is None and store.end_cause(m) is None
    store.set_status(rid, "running", job="1")
    for bad in (None, "preempted", "SIGTERM"):
        with pytest.raises(store.StoreError, match=re.escape(
                f"failed needs a cause, one of {list(store.END_CAUSES)}")):
            store.set_status(rid, "failed", reason="x", cause=bad)
    with pytest.raises(store.StoreError, match="goes with failed or killed, not running"):
        store.set_status(rid, "running", job="2", cause="signal")
    assert store.read_manifest(rid)["history"][-1]["status"] == "running"
    m = store.set_status(rid, "killed", reason="signal 15", cause="signal")
    assert m["end_cause"] == m["history"][-1]["cause"] == "signal"
    assert (store.end_cause(m) == store.end_cause(rid)
            == store.end_cause(store.run_path(rid)) == "signal")
    m = store.plan_run(rid, "smoke", {"config": {}}, reason="test: preempted")
    assert m["end_cause"] is None and store.end_cause(m) is None
    assert "cause" not in m["history"][-1] and m["history"][-2]["cause"] == "signal"
    store.set_status(rid, "running", job="3")
    m = store.set_status(rid, "failed", reason="RuntimeError: x", cause="raised")
    assert store.end_cause(rid) == "raised"
    old = {k: v for k, v in m.items() if k != "end_cause"}          # before round 13
    assert store.end_cause(old) is None
    assert store.end_cause({**m, "end_cause": "gremlins"}) is None


def test_end_cause_of_maps_an_error_to_its_cause():
    """end_cause_of: no error is signal for killed and raised for failed;
    KeyboardInterrupt signal; ParentRetired parent_retired; ParentChanged
    parent_changed (round 14 item 10);
    RetiredRenameFailed retired_rename; any other StoreError, a
    ContractError and a SystemExit with a code or message refused; a
    SystemExit 0 or None, and any other error, raised. Round 14 item 13: an
    error whose class declares ``end_cause`` (one of END_CAUSES) gets it, so
    B16's lifetime_ppo.GPUMemoryError, a preflight refusal, is refused, in
    the store and in B6's driver; a declared name outside END_CAUSES is
    ignored."""
    from hopfield_nav.training import lifetime_ppo

    from analysis.paper_memory import protocol

    class Declared(RuntimeError):
        end_cause = "refused"

    class Unknown(RuntimeError):
        end_cause = "a cause the store does not know"

    cases = [(None, "killed", "signal"), (None, "failed", "raised"),
             (lifetime_ppo.GPUMemoryError("guard"), "failed", "refused"),
             (Declared("d"), "failed", "refused"), (Unknown("u"), "failed", "raised"),
             (KeyboardInterrupt(), "killed", "signal"),
             (store.ParentRetired("p"), "failed", "parent_retired"),
             (store.ParentChanged("p"), "failed", "parent_changed"),
             (store.RetiredRenameFailed("r"), "failed", "retired_rename"),
             (store.StoreError("s"), "failed", "refused"),
             (store.DependentsExist("d", []), "failed", "refused"),
             (contract.ContractError("c"), "failed", "refused"),
             (SystemExit(2), "failed", "refused"), (SystemExit("bad flag"), "failed", "refused"),
             (SystemExit(0), "failed", "raised"), (SystemExit(None), "failed", "raised"),
             (RuntimeError("CUDA error"), "failed", "raised"),
             (ValueError("v"), "failed", "raised")]
    for exc, status, want in cases:
        got = store.end_cause_of(exc, status)
        assert got == want and got in store.END_CAUSES, (exc, status, got)
    assert protocol.end_cause_of(lifetime_ppo.GPUMemoryError("guard")) == "refused"
    assert lifetime_ppo.GPUMemoryError.end_cause == "refused"


def _replan_fields(run):
    """plan_run's fields for a protocol run planned before, from its manifest."""
    m = store.read_manifest(run)
    return {"config": m["config"], "testset_hash": m["testset_hash"], "final": m["final"],
            "method": m.get("method"), "contract_kind": (m.get("contract") or {}).get("kind"),
            "parent_checkpoint": m["parent_checkpoint"]}


def test_parent_changed_re_plans_count_toward_no_cap():
    """Round 14 item 11 (Jack's decision): a run that ended with cause
    parent_changed (its parent file written again) is planned again without
    counting toward RESUBMIT_LIMIT, by plan_run and by set_status, however
    often; the planned entry is marked ``parent_changed``, which
    _resubmissions skips, so a note entry between the end and the re-plan
    changes nothing. --beyond-limit is refused for such a re-plan. A
    failure with another cause still counts, and the earlier counted ones
    are kept. (Round 16 item 1 bounds the re-plans in a row by
    PARENT_CHANGED_LIMIT, which is over RESUBMIT_LIMIT; see
    test_parent_changed_re_plans_stop_at_their_backstop.)"""
    rid = contract_protocol_run(complete=False)
    fields = _replan_fields(rid)

    def ends(cause, job):
        store.set_status(rid, "running", job=job)
        return store.set_status(rid, "failed", reason=f"ended: {cause}", cause=cause)

    assert store.PARENT_CHANGED_LIMIT > store.RESUBMIT_LIMIT
    for n in range(store.PARENT_CHANGED_LIMIT):         # 3 re-plans, over the cap
        m = ends("parent_changed", str(10 + n))
        if n == 1:
            _restamp_note(rid)                                  # a note between
        for beyond in (lambda: store.plan_run(rid, "protocol", fields, reason="again",
                                              beyond_limit=True),
                       lambda: store.set_status(rid, "planned", reason="again",
                                                beyond_limit=True)):
            with pytest.raises(store.StoreError, match=re.escape(
                    f"{rid} ended with cause parent_changed (its parent file was written "
                    f"again), its end number {n + 1} in a row, within PARENT_CHANGED_LIMIT "
                    f"({store.PARENT_CHANGED_LIMIT}); running it again counts toward no "
                    "cap, so --beyond-limit does not apply")):
                beyond()
        m = (store.plan_run(rid, "protocol", fields, reason=f"re-plan {n}") if n % 2 else
             store.set_status(rid, "planned", reason=f"re-plan {n}"))
        last = m["history"][-1]
        assert last["status"] == "planned" and last["parent_changed"]["status"] == "failed"
        assert last["parent_changed"]["reason"] == "ended: parent_changed"
        assert "beyond_limit" not in last
        assert "not a resubmission (round 14 item 11)" in last["reason"]
        assert store._resubmissions(m, ("failed",)) == []
    # Failures with another cause count as before.
    for n in range(store.RESUBMIT_LIMIT):
        ends("raised", str(20 + n))
        m = store.plan_run(rid, "protocol", fields, reason=f"code fixed {n}")
        assert "parent_changed" not in m["history"][-1]
    assert len(store._resubmissions(m, ("failed",))) == store.RESUBMIT_LIMIT
    ends("raised", "30")
    with pytest.raises(store.StoreError, match=re.escape(
            f"{rid} was resubmitted {store.RESUBMIT_LIMIT} times after it failed")):
        store.plan_run(rid, "protocol", fields, reason="again")
    # A parent_changed end after the cap is reached is still free.
    store.plan_run(rid, "protocol", fields, reason="past the cap", beyond_limit=True)
    ends("parent_changed", "31")
    m = store.set_status(rid, "planned", reason="parent file rewritten")
    assert m["history"][-1]["parent_changed"] and "beyond_limit" not in m["history"][-1]


def test_a_persons_stop_and_its_resume_count_toward_no_cap(monkeypatch, tmp_path):
    """Round 15 item 1: a person's pm stop ends a run killed with cause
    stopped (END_CAUSES). Resuming the training (mark_resume, then a start
    from its resume point) or planning it again counts toward neither cap,
    however often, with a note entry in between; each such entry is marked
    ``stopped``, and --beyond-limit is refused for it. A killed protocol run
    stopped by a person is planned again past KILL_LIMIT. An end with another
    cause counts as before."""
    rid, d, cfg, save = _save_dir_case(monkeypatch, tmp_path)
    hook = store.TrainingHook(d)
    hook.start(cfg)
    resume = _resume_point(save)
    refusal = re.escape(f"{rid} ended with cause stopped (a person stopped it with pm "
                        "stop); running it again counts toward no cap, so --beyond-limit "
                        "does not apply")
    for n in range(store.RESUBMIT_LIMIT + 2):                   # 4 restarts, over the cap
        store.set_status(rid, "killed", reason=f"pm stop by a person: test {n}",
                         cause="stopped")                       # as the launcher records it
        hook.fail("SIGTERM after the stop", status="killed")    # the run already ended
        assert store.end_cause(rid) == "stopped"
        if n == 1:
            _restamp_note(rid)                                  # a note between
        with pytest.raises(store.StoreError, match=refusal):
            store.mark_resume(rid, "past the cap", beyond_limit=True)
        with pytest.raises(store.StoreError, match=refusal):
            store.plan_run(rid, "smoke", {"config": cfg}, reason="x", beyond_limit=True)
        if n % 2 == 0:
            mark = store.mark_resume(rid, f"pm launch --resume {n}")
            assert "beyond_limit" not in mark
        else:
            store.plan_run(rid, "smoke", {"config": cfg}, reason=f"rerun after stop {n}")
        hook = store.TrainingHook(d)
        hook.start(cfg, resume_from=resume, update=3)
        m = store.read_manifest(rid)
        moved = [e for e in m["history"] if e["status"] in ("planned", "running")][-2:]
        marked = moved[-1] if n % 2 == 0 else moved[0]
        assert marked["stopped"]["reason"] == f"pm stop by a person: test {n}"
        assert "not a resubmission (round 15 item 1)" in marked["reason"]
        assert "beyond_limit" not in marked
        assert ("resume" in marked) == (n % 2 == 0)             # the resume's own entry
        assert store._resubmissions(m) == []
    # Another cause counts as before: a code error, resumed once.
    hook.fail("RuntimeError: CUDA error")
    store.mark_resume(rid, "transient")
    hook = store.TrainingHook(d)
    hook.start(cfg, resume_from=resume, update=3)
    m = store.read_manifest(rid)
    assert [e["status"] for e in store._resubmissions(m)] == ["running"]
    assert "stopped" not in m["history"][-1]
    # A protocol run stopped by a person: planned again past KILL_LIMIT.
    prot = "smoke--T0-toy-noxi-s7@final--2x2--p0"
    store.plan_run(prot, "smoke", {"config": {"a": 1}})
    for i in range(store.KILL_LIMIT + 1):
        store.set_status(prot, "running", job=str(300 + i))
        store.set_status(prot, "killed", reason=f"pm stop {i}", cause="stopped")
        m = store.plan_run(prot, "smoke", {"config": {"a": 1}}, reason=f"lifted {i}")
        assert m["history"][-1]["stopped"]["reason"] == f"pm stop {i}"
    assert store._resubmissions(m, ("killed",)) == []


def test_a_signal_end_a_persons_stop_sent_is_relabelled_stopped():
    """B7 round 17 item 10 (the round 15 review's S1): a protocol driver
    records the SIGTERM a worker sends for a pm stop as killed, cause
    signal, before the worker reads the stop. relabel_stopped makes it
    cause stopped with a note entry that keeps the old cause and reason, so
    planning it again past KILL_LIMIT counts toward no cap, a resume mark
    still answers the end itself, and --beyond-limit is refused. Anything
    but a killed run with cause signal (or stopped, unchanged) is refused."""
    prot = "smoke--T0-toy-noxi-s7@final--2x2--p0"
    store.plan_run(prot, "smoke", {"config": {"a": 1}})
    with pytest.raises(store.StoreError, match="only a killed run whose cause is signal"):
        store.relabel_stopped(prot, "pm stop (test)")            # planned
    for i in range(store.KILL_LIMIT + 1):
        store.set_status(prot, "running", job=str(400 + i))
        store.set_status(prot, "killed", reason="signal 15 (Slurm time limit or scancel)",
                         cause="signal")                         # the driver's own record
        before = store.read_manifest(prot)
        end = store.resume_mark_answers(before)
        problems = store.validate(prot, write=False).problems
        with pytest.raises(store.StoreError, match="needs the stop's reason"):
            store.relabel_stopped(prot, "  ")
        m = store.relabel_stopped(prot, f"pm stop {i}", job="7001")
        assert store.end_cause(m) == "stopped" and m["reason"] == f"pm stop {i}"
        note = m["history"][-1]
        assert note["status"] == "killed" and note["job"] == "7001"
        assert note["stop_relabeled"] == {"cause": "signal",
                                          "reason": "signal 15 (Slurm time limit or scancel)"}
        assert store.resume_mark_answers(m) == end               # the note leaves the end
        assert store.read_manifest(prot) == m
        assert store.relabel_stopped(prot, "again") == m         # already stopped: unchanged
        assert store.validate(prot, write=False).problems == problems
        with pytest.raises(store.StoreError, match="ended with cause stopped"):
            store.plan_run(prot, "smoke", {"config": {"a": 1}}, reason="x", beyond_limit=True)
        m = store.plan_run(prot, "smoke", {"config": {"a": 1}}, reason=f"lifted {i}")
        assert m["history"][-1]["stopped"]["time"] == end["time"]
    assert store._resubmissions(m, ("killed",)) == []
    # Other ends are not a stop's.
    store.set_status(prot, "running", job="500")
    with pytest.raises(store.StoreError, match="is running; only a killed run"):
        store.relabel_stopped(prot, "pm stop (test)")
    store.set_status(prot, "killed", reason="found running; its job is gone", cause="lost")
    with pytest.raises(store.StoreError, match="is killed with cause lost; only"):
        store.relabel_stopped(prot, "pm stop (test)")
    store.plan_run(prot, "smoke", {"config": {"a": 1}}, reason="after lost")
    store.set_status(prot, "running", job="501")
    store.set_status(prot, "failed", reason="RuntimeError (test)", cause="raised")
    with pytest.raises(store.StoreError, match="is failed with cause raised; only"):
        store.relabel_stopped(prot, "pm stop (test)")


# ---------------------------------------------------------------------------
# Round 15 item 2: a person's finish
# ---------------------------------------------------------------------------

def _writable_run(d):
    """Give a complete run's directory and files back their user write bit,
    for a test that edits them (store.make_readonly undoes it)."""
    for dirpath, _dirs, files in os.walk(d):
        os.chmod(dirpath, os.stat(dirpath).st_mode | stat.S_IWUSR)
        for name in files:
            p = os.path.join(dirpath, name)
            os.chmod(p, os.stat(p).st_mode | stat.S_IWUSR)


def test_a_persons_finish_ends_a_training_complete_with_its_record(monkeypatch, tmp_path):
    """request_finish writes the request into the run directory; the hook
    reads it (None before, then the cached record without reading again);
    finish records who, when, why, the environment steps and the update in
    the manifest and the entry of the move to complete; the run is valid.
    The validator refuses a record that does not match the request or the
    run, or whose request is gone."""
    rid, d, cfg, save = _save_dir_case(monkeypatch, tmp_path)
    store.plan_run("smoke--T0-toy-noxi-s8", "smoke", {"config": cfg})
    for who, why in (("", "flat"), ("jack", "  ")):
        with pytest.raises(store.StoreError, match="pm finish needs a"):
            store.request_finish(rid, who=who, reason=why)
    with pytest.raises(store.StoreError, match="is planned; a finish ends a training that "
                       "has started"):
        store.request_finish("smoke--T0-toy-noxi-s8", who="jack", reason="flat")
    hook = store.TrainingHook(d)
    hook.start(cfg)
    hook.beat(5, 500)
    assert hook.finish_requested() is None and store.finish_request(rid) is None
    req = store.request_finish(rid, who="jack", reason="flat across 16M to 64M (test)")
    assert json.loads((d / store.FINISH_REQUEST).read_text()) == req
    assert (req["who"], req["status_at_request"]) == ("jack", "running")
    with pytest.raises(store.StoreError, match="already has a finish request, by jack"):
        store.request_finish(rid, who="someone", reason="again")
    assert hook.finish_requested() == req
    with monkeypatch.context() as mp:
        mp.setattr(store, "finish_request", lambda run: 1 / 0)
        assert hook.finish_requested() == req                   # read once, then kept
    hook.beat(6, 600)
    hook.finish(end_reason="finish_requested")
    m = store.read_manifest(rid)
    fin = m["finish"]
    assert m["status"] == "complete" and m["env_steps"] == 600
    assert m["end_reason"] == m["history"][-1]["end_reason"] == "finish_requested"
    assert {k: fin[k] for k in ("who", "time", "reason", "env_steps", "update")} == {
        "who": "jack", "time": req["time"], "reason": req["reason"], "env_steps": 600,
        "update": 6}
    assert m["history"][-1]["finish"] == fin and fin["finished"] == m["ended"]
    assert "finished early on a person's request (pm finish by jack" in m["reason"]
    v = store.validate(rid, write=False)
    assert v.valid and not any(store.FINISH_REQUEST in w for w in v.warnings), (
        v.problems, v.warnings)
    with pytest.raises(store.StoreError, match="is complete"):
        store.request_finish(rid, who="jack", reason="again")
    # The validator compares the record with the request and the run.
    _writable_run(d)
    good = store.read_manifest(rid)
    for edit, problem in (
            (lambda m: m["finish"].update(env_steps=1),
             "its finish record says 1 environment steps, the manifest 600"),
            (lambda m: m["finish"].update(reason="other"),
             "its finish record differs from finish_request.json: [\"reason ('other'")):
        bad = json.loads(json.dumps(good))
        edit(bad)
        store.atomic_write_json(d / store.MANIFEST, bad)
        v = store.validate(rid, write=False)
        assert not v.valid and any(problem in p for p in v.problems), v.problems
    store.atomic_write_json(d / store.MANIFEST, good)
    (d / store.FINISH_REQUEST).rename(d / "aside.json")
    v = store.validate(rid, write=False)
    assert any("ended on a person's finish, but its directory has no finish_request.json"
               in p for p in v.problems), v.problems
    (d / "aside.json").rename(d / store.FINISH_REQUEST)
    store.make_readonly(d)
    assert store.validate(rid, write=False).valid


def test_a_finish_request_waits_through_a_resume_and_goes_at_a_start_from_update_0(
        monkeypatch, tmp_path):
    """A request on a training that then fails waits: the continuation from
    its resume point (after pm resume) keeps it. A start from update 0 (a
    re-plan with no resume point) removes it, and the entry of that start
    keeps it. A finish set_status refuses on anything but a training's move
    to complete; a request on a run that ended complete without it is a
    warning."""
    rid, d, cfg, save = _save_dir_case(monkeypatch, tmp_path)
    hook = store.TrainingHook(d)
    hook.start(cfg)
    hook.beat(3, 300)
    resume = _resume_point(save)
    req = store.request_finish(rid, who="jack", reason="the pilot reached 48 h (test)")
    hook.fail("RuntimeError: CUDA error")
    store.mark_resume(rid, "transient")
    hook = store.TrainingHook(d)
    hook.start(cfg, resume_from=resume, update=3, env_steps=300)
    assert store.finish_request(rid) == req and hook.finish_requested() == req
    assert "finish_request_cleared" not in store.read_manifest(rid)["history"][-1]
    hook.fail("RuntimeError: CUDA error again")
    resume.unlink()
    store.plan_run(rid, "smoke", {"config": cfg}, reason="from the start (test)")
    hook = store.TrainingHook(d)
    hook.start(cfg)
    m = store.read_manifest(rid)
    assert m["history"][-1]["finish_request_cleared"] == req
    assert "was about an earlier attempt and is removed" in m["history"][-1]["reason"]
    assert not (d / store.FINISH_REQUEST).exists() and hook.finish_requested() is None
    with pytest.raises(store.StoreError, match="a finish record goes only with a "
                       "training's move to complete"):
        store.set_status(rid, "killed", reason="x", cause="signal", finish=req)
    # A request that came after the run's last update, then an end without it.
    store.request_finish(rid, who="jack", reason="late (test)")
    store.set_status(rid, "complete", env_steps=400)
    v = store.validate(rid, write=False)
    assert v.valid and any("finish_request.json by jack" in w and "is left over" in w
                           for w in v.warnings), v.warnings


@pytest.mark.parametrize("kind, refusal", [
    ("ictx-train", None),
    ("ictx-aided-train", None),
    ("iw-pretrain", None),
    ("meta-train", None),
    (None, None),
    ("ictx-ppo-train", "the contract pins where a ictx-ppo-train training stops: no early "
                       "stop, it trains to the cap (stop_at_env_steps null)"),
    ("ictx-ppo-tune", "the contract pins where a ictx-ppo-tune training stops: at exactly "
                      "16000000 environment steps (stop_at_env_steps)"),
    ("ictx-decode-pretrain", "a ictx-decode-pretrain training has no step targets, and the "
                             "contract pins its length (20000 steps in its record)"),
    ("iw-transplant", "a iw-transplant training trains nothing, so it has nothing to "
                      "finish early"),
    ("ictx-protocol", "ictx-protocol is not a training kind"),
])
def test_which_kinds_a_person_may_finish(kind, refusal):
    """Round 15 item 2 (d): the contract pins the stop of the PPO kinds (no
    early stop; exactly 16M), the decode pretraining's length and the
    transplant's zero steps; the kinds that train until flat or 160M pin
    none, and neither does a run with no contract kind."""
    assert store.finish_refusal(kind) == refusal


def test_a_finish_is_refused_where_the_contract_pins_the_stop():
    """request_finish refuses a running ictx-ppo-train training, and the
    validator refuses a finish record on a kind that pins its stop."""
    from analysis.paper_memory.tests.fixtures_b4b5 import ppo_config

    contract.install()
    rid = "T4-ictx-gru512-ppo-xi-s42"
    cfg = ppo_config("xi")
    cfg.update(arena_stream=stream_file(42), save_dir=str(paths.run_dir(rid) / "ckpts"))
    store.plan_run(rid, "training", {"config": cfg, "contract_kind": "ictx-ppo-train"})
    store.set_status(rid, "running", job="5")
    with pytest.raises(store.StoreError, match=re.escape(
            f"{rid} cannot be finished early: the contract pins where a ictx-ppo-train "
            "training stops")):
        store.request_finish(rid, who="jack", reason="flat (test)")
    assert not (paths.run_dir(rid) / store.FINISH_REQUEST).exists()
    m = store.read_manifest(rid)
    m["finish"] = {"who": "jack", "time": "t", "reason": "r", "env_steps": None}
    assert any("it ended on a person's finish, but the contract pins where a "
               "ictx-ppo-train training stops" in p
               for p in store._finish_problems(paths.run_dir(rid), m))


def test_a_finished_trainings_checkpoints_are_tested_and_a_stopped_ones_are_not():
    """The point of a finish over pm stop: a protocol run plans on a
    finished paper training's @final; on a training a person stopped
    (killed, cause stopped) the store refuses it."""
    contract.install()
    tid = pretraining_id(PAPER_RUN)
    make_parent(tid, "final", status="running")
    req = store.request_finish(tid, who="jack", reason="flat at 1M (test)")
    store.TrainingHook(paths.run_dir(tid)).finish(env_steps=1_000_000,
                                                  end_reason="finish_requested")
    m = store.read_manifest(tid)
    assert m["status"] == "complete" and m["finish"]["reason"] == req["reason"]
    assert store._finish_problems(paths.run_dir(tid), m) == []
    v = store.validate(tid, write=False)
    assert not any("finish record" in p or "person's finish" in p for p in v.problems), \
        v.problems
    rid = contract_protocol_run(PAPER_RUN)
    assert store.read_manifest(rid)["status"] == "complete"
    # The same training stopped by a person instead.
    other = PAPER_RUN.replace("-s42@", "-s43@")
    otid = pretraining_id(other)
    make_parent(otid, "final", status="running")
    store.set_status(otid, "killed", reason="pm stop by a person (test)", cause="stopped")
    orid = store.parse_run_id(other)
    sha = registered_testset(stream=orid.seed, seed=orid.protocol_seed)
    ckpt = parent_checkpoint(other, status="killed")
    cfg = protocol_config("iw", parent_config(other), sha, n_arenas=orid.n_arenas,
                          schedule=orid.schedule, final=True, stream=orid.seed,
                          pretraining=pretraining(other))
    with pytest.raises(store.StoreError, match="its checkpoints are not tested"):
        store.plan_run(other, "protocol", {"config": cfg, "testset_hash": sha,
                                           "final": True, "method": "ewc",
                                           "contract_kind": "iw-protocol",
                                           "parent_checkpoint": ckpt})


def test_the_hook_passes_extra_numbers_into_the_heartbeat(monkeypatch, tmp_path):
    """Round 15 item 3: TrainingHook.beat passes extra keywords to the
    heartbeat (n_arenas on lifetime runs, decode_step in the decode
    pretraining), and the thread's later beats keep them."""
    rid, d, cfg, save = _save_dir_case(monkeypatch, tmp_path)
    hook = store.TrainingHook(d)
    hook.start(cfg)
    hook.beat(3, 300, n_arenas=4)
    hook.heartbeat.beat(force=True)
    hb = json.loads((d / store.HEARTBEAT).read_text())
    assert (hb["update"], hb["env_steps"], hb["n_arenas"]) == (3, 300, 4)
    hook.beat(0, 0, decode_step=17)
    hook.heartbeat.beat(force=True)
    hb = json.loads((d / store.HEARTBEAT).read_text())
    assert (hb["decode_step"], hb["n_arenas"]) == (17, 4)
    hook.fail("test over")


def test_the_store_root_refuses_the_real_store_under_pytest(monkeypatch, pm_root):
    """Round 15 item 5: on 12-04 a test's monkeypatch.undo() undid
    conftest's PM_ROOT, and a teardown walking paths.root() made the real
    store's complete run directories writable. Under pytest a missing
    PM_ROOT now raises; outside pytest the root is the real store's place."""
    assert paths.root() == pm_root
    monkeypatch.delenv("PM_ROOT")
    with pytest.raises(paths.RealStoreUnderTest, match="PM_ROOT is not set inside a "
                       "pytest run"):
        paths.root()
    with pytest.raises(paths.RealStoreUnderTest):
        store.run_path("smoke--T0-toy-noxi-s7")
    # Outside pytest: a child with neither PM_ROOT nor PYTEST_CURRENT_TEST
    # prints the root it resolves and writes nothing (conftest's guard fails
    # this process the moment its own root leaves the test's directory).
    import subprocess
    import sys

    import cls_paths
    env = {k: v for k, v in os.environ.items()
           if k not in ("PM_ROOT", "PYTEST_CURRENT_TEST", "CLS_RUNS")}
    env["PYTHONPATH"] = str(cls_paths.REPO_ROOT)
    code = "from analysis.paper_memory import paths; print(paths.root())"
    # -B: the child writes no bytecode into the repository either.
    out = subprocess.run([sys.executable, "-B", "-c", code], env=env,
                         cwd=str(cls_paths.REPO_ROOT), capture_output=True, text=True,
                         check=True).stdout.strip()
    assert out == str(cls_paths.DEFAULT_RUNS_ROOT / "paper_memory")


def test_the_teardown_walks_the_temporary_store_whatever_a_test_undoes(pm_root):
    """Round 15 item 5: this file's teardown gives write bits back on
    conftest's temporary store (the pm_root fixture), not on paths.root().
    PM_ROOT is gone here, as after a monkeypatch.undo(); a teardown that
    walked paths.root() would raise RealStoreUnderTest (the store's
    refusal), and before that refusal it walked the real store. The
    read-only directory below must come back writable for pytest's
    cleanup. conftest's monkeypatch puts PM_ROOT back afterwards."""
    ro = pm_root / "runs" / "complete-looking"
    ro.mkdir(parents=True)
    os.chmod(ro, 0o555)
    del os.environ["PM_ROOT"]
    with pytest.raises(paths.RealStoreUnderTest):
        paths.root()


def test_a_k10pass_per_update_record_has_a_row_per_trial_and_no_evaluation():
    """Round 15 item 7 (B14's change, adopted as written): a k10pass run
    (10 trials in each new arena, then one pass over the earlier ones)
    writes one per_update row per trial, trials_per_new_arena + k in block
    k, and has no per-update evaluation, so every eval entry holds its fill
    value. record_dims says so and record_problems checks it; a numbered
    schedule is unchanged."""
    contract.install()
    m = {"n_arenas": 3, "schedule": "k10pass", "config": {"trials_per_new_arena": 2}}
    dims = store.record_dims(m)
    assert (dims["T"], dims["block_sizes"], dims["per_update_eval"], dims["schedule"]) == (
        9, [2, 3, 4], False, None)
    rec = store.empty_record(store.PER_UPDATE, 3, T=9)
    rec["block"][:] = np.repeat(np.arange(3), [2, 3, 4])
    rec["store_reached"][:] = True
    rec["store_steps"][:] = 50
    rec["store_stored"][:] = True
    rec["store_start_cell"][:] = [3, 4]
    assert store.record_problems(store.PER_UPDATE, rec, **dims) == []
    bad = {k: v.copy() for k, v in rec.items()}
    bad["block"][:] = np.repeat(np.arange(3), 3)
    assert any("blocks must hold [2, 3, 4] updates" in p
               for p in store.record_problems(store.PER_UPDATE, bad, **dims))
    bad = {k: v.copy() for k, v in rec.items()}
    bad["eval_steps"][4, 0] = 12                    # an evaluation the schedule has not
    assert any("eval_steps must hold -1" in p
               for p in store.record_problems(store.PER_UPDATE, bad, **dims))
    numbered = store.record_dims({"n_arenas": 3, "schedule": 2, "config": {}})
    assert numbered["per_update_eval"] is True and numbered["block_sizes"] is None
    assert store.record_problems(store.PER_UPDATE, synthetic_per_update(3, 2),
                                 **numbered) == []


def test_the_hook_records_the_cause_of_the_error_in_hand():
    """TrainingHook.fail, called from train_navigate's except block with the
    error in hand, records the cause end_cause_of gives it; outside an
    except block, raised (killed: signal); a cause given by name wins."""
    cases = [(RuntimeError("CUDA error"), "failed", {}, "raised"),
             (KeyboardInterrupt(), "killed", {}, "signal"),
             (store.StoreError("the config differs"), "failed", {}, "refused"),
             (None, "failed", {}, "raised"), (None, "killed", {}, "signal"),
             (RuntimeError("x"), "failed", {"cause": "lost"}, "lost")]
    for i, (exc, status, kw, want) in enumerate(cases):
        rid = f"smoke--T2-iw-c{i}-noxi-s42"
        store.plan_run(rid, "smoke", {"config": {"anything": 1}})
        hook = store.TrainingHook(store.run_path(rid))
        hook.start({"anything": 1})
        if exc is None:
            hook.fail("no error in hand", status=status, **kw)
        else:
            try:
                raise exc
            except BaseException as e:
                hook.fail(f"{type(e).__name__}: {e}", status=status, **kw)
        m = store.read_manifest(rid)
        assert (m["status"], store.end_cause(m), m["history"][-1]["cause"]) == (
            status, want, want), (exc, status, kw)


# ---------------------------------------------------------------------------
# Round 13 item 2: a killed protocol run has a cap of its own
# ---------------------------------------------------------------------------

def _stop_and_replan(rid, status, n, **kw):
    for i in range(n):
        store.set_status(rid, "running", job=str(100 + i))
        store.set_status(rid, status, reason=f"test: {status} {i}",
                         cause="signal" if status == "killed" else "lost")
        store.plan_run(rid, "smoke", {"config": {"a": 1}}, reason=f"test: again {i}", **kw)


def test_a_killed_protocol_run_is_planned_again_up_to_kill_limit():
    """A protocol run's moves from killed count toward KILL_LIMIT (6), its
    moves from failed toward RESUBMIT_LIMIT (2), each apart from the other;
    a training's moves from either count toward RESUBMIT_LIMIT together.
    Each refusal names its cap and --beyond-limit, which a person may pass
    at the limit (logged with the cap) and not below it."""
    assert (store.KILL_LIMIT, store.RESUBMIT_LIMIT) == (6, 2)
    rid = "smoke--T0-toy-noxi-s7@final--2x2--p0"
    store.plan_run(rid, "smoke", {"config": {"a": 1}})
    _stop_and_replan(rid, "killed", 6)
    _stop_and_replan(rid, "failed", 2)                     # kills do not count here
    store.set_status(rid, "running", job="200")
    store.set_status(rid, "killed", reason="test: preempted", cause="signal")
    with pytest.raises(store.StoreError, match=re.escape(
            f"{rid} was resubmitted 6 times after it was killed")) as exc:
        store.plan_run(rid, "smoke", {"config": {"a": 1}}, reason="test: a seventh")
    assert "KILL_LIMIT allows at most 6" in str(exc.value)
    assert "--beyond-limit" in str(exc.value) and "pm resume" not in str(exc.value)
    m = store.plan_run(rid, "smoke", {"config": {"a": 1}}, reason="test: read it",
                       beyond_limit=True)
    over = m["history"][-1]["beyond_limit"]
    assert (over["cap"], over["limit"], over["resubmission"]) == ("KILL_LIMIT", 6, 7)
    store.set_status(rid, "running", job="201")
    store.set_status(rid, "failed", reason="test: node lost", cause="lost")
    with pytest.raises(store.StoreError, match=re.escape(
            f"{rid} was resubmitted 2 times after it failed")) as exc:
        store.plan_run(rid, "smoke", {"config": {"a": 1}}, reason="test: a third")
    assert "RESUBMIT_LIMIT allows at most 2" in str(exc.value)
    assert "--beyond-limit" in str(exc.value)
    # Below its cap, --beyond-limit is refused: a killed protocol run counts
    # only its kills.
    other = "smoke--T0-toy-noxi-s7@final--2x2--p1"
    store.plan_run(other, "smoke", {"config": {"a": 1}})
    _stop_and_replan(other, "failed", 2)
    store.set_status(other, "running", job="300")
    store.set_status(other, "killed", reason="test: preempted", cause="signal")
    with pytest.raises(store.StoreError, match="under its KILL_LIMIT of 6"):
        store.plan_run(other, "smoke", {"config": {"a": 1}}, reason="test: x",
                       beyond_limit=True)
    m = store.plan_run(other, "smoke", {"config": {"a": 1}}, reason="test: preempted")
    assert m["status"] == "planned" and "beyond_limit" not in m["history"][-1]
    # A training: failed and killed together, RESUBMIT_LIMIT.
    tid = "smoke--T0-toy-noxi-s7"
    store.plan_run(tid, "smoke", {"config": {"a": 1}})
    _stop_and_replan(tid, "killed", 1)
    _stop_and_replan(tid, "failed", 1)
    store.set_status(tid, "running", job="400")
    store.set_status(tid, "killed", reason="test: preempted", cause="signal")
    with pytest.raises(store.StoreError, match=re.escape(
            f"{tid} was resubmitted 2 times after it stopped")) as exc:
        store.plan_run(tid, "smoke", {"config": {"a": 1}}, reason="test: a third")
    assert "RESUBMIT_LIMIT allows at most 2" in str(exc.value)
    assert f"pm resume {tid} --reason TEXT --beyond-limit" in str(exc.value)
    with pytest.raises(store.StoreError, match="RESUBMIT_LIMIT allows at most 2"):
        store.mark_resume(tid, "test: resume")


# ---------------------------------------------------------------------------
# Round 13 item 3: a fresh start renames aside the files the store never
# recorded
# ---------------------------------------------------------------------------

def test_a_fresh_start_renames_aside_the_files_the_store_never_recorded(monkeypatch,
                                                                       tmp_path):
    """A fresh start of a training that ran renames aside every *.pt at the
    top of its save_dir that the store does not record (a step target
    written before its record, a periodic navigate_u<N>.pt) to
    <path>.retired.<UTC time>, as round 11 does recorded ones, and logs each
    in the manifest's unrecorded_set_aside and the running entry. Nothing is
    deleted. A first start and a continuation rename nothing; a rename that
    fails refuses the start (RetiredFileBusy) and names the file kind."""
    rid, d, cfg, save = _save_dir_case(monkeypatch, tmp_path)
    save.mkdir(parents=True)
    foreign = save / "navigate_u10.pt"
    foreign.write_bytes(b"there before the first start")
    first = store.TrainingHook(d)
    first.start(cfg)                                       # a first start: renames nothing
    assert foreign.exists() and "unrecorded_set_aside" not in store.read_manifest(rid)
    recorded = save / "navigate_s500K.pt"
    recorded.write_bytes(b"500K at u1")
    first.record_checkpoint(recorded, update=1)
    stray = save / "navigate_s1M.pt"                       # written, never recorded
    stray.write_bytes(b"1M at u2, not recorded")
    log = save / "train.log"
    log.write_text("not a checkpoint")
    first.fail("RuntimeError: node lost", cause="lost")
    m = store.plan_run(rid, "smoke", {"config": cfg}, reason="test: node lost")
    assert [e["name"] for e in m["retired_checkpoints"]] == ["navigate_s500K.pt"]
    assert stray.exists() and foreign.exists()             # the start renames them
    real = os.rename

    def failing(src, dst):
        if store.RETIRED_SUFFIX in str(dst):
            raise OSError(13, "Permission denied", str(src))
        return real(src, dst)

    monkeypatch.setattr(os, "rename", failing)
    with pytest.raises(store.RetiredFileBusy, match=re.escape(
            "could not rename a checkpoint file it never recorded aside")):
        store.TrainingHook(d).start(cfg)
    assert stray.exists() and store.read_manifest(rid)["status"] == "planned"
    monkeypatch.setattr(os, "rename", real)
    nxt = store.TrainingHook(d)
    nxt.start(cfg)                                         # fresh: renames them aside
    m = store.read_manifest(rid)
    moved = m["unrecorded_set_aside"]
    assert [Path(r["from"]).name for r in moved] == ["navigate_s1M.pt", "navigate_u10.pt"]
    for r, body in zip(moved, (b"1M at u2, not recorded", b"there before the first start")):
        assert not Path(r["from"]).exists()
        assert Path(r["to"]).name.startswith(Path(r["from"]).name + store.RETIRED_SUFFIX)
        assert Path(r["to"]).read_bytes() == body
    h = m["history"][-1]
    assert h["status"] == "running" and h["unrecorded_set_aside"] == moved
    assert h["reason"].endswith("checkpoint files it never recorded are renamed aside: "
                                "['navigate_s1M.pt', 'navigate_u10.pt']")
    assert log.read_text() == "not a checkpoint"
    assert Path(m["retired_checkpoints"][0]["retired_path"]).read_bytes() == b"500K at u1"
    # A continuation trains the same updates again from its resume point and
    # renames nothing.
    again = save / "navigate_s2M.pt"
    again.write_bytes(b"2M at u4, not recorded")
    resume = _resume_point(save, b"resume point at u3")
    nxt.link_done()
    store.TrainingHook(d).start(cfg, resume_from=resume, update=3)
    m = store.read_manifest(rid)
    assert again.exists() and len(m["unrecorded_set_aside"]) == 2
    assert "unrecorded_set_aside" not in m["history"][-1]


# ---------------------------------------------------------------------------
# Round 13 item 15: pm contract reinstall
# ---------------------------------------------------------------------------

def test_a_contract_reinstall_re_stamps_the_runs_it_still_covers(tmp_path, monkeypatch,
                                                                  capsys):
    """Round 13 item 15 on a temporary store: the old contract installed, a
    registered T1, a complete T1 protocol run, a smoke protocol run and a
    running smoke training under it. The contract then changes one value the
    protocol run used (eval_cap) and one it did not (k10pass). The dry run
    prints the moves, re-stamps and reruns and writes nothing; --apply is
    refused while a run is running; then it moves the old contract into
    contract/retired/<old sha>_<UTC>/, installs the new one, re-stamps the
    T1 training (registered and its hashes kept, read-only again) and the
    smoke runs, leaves the protocol run as it was and lists it for a rerun,
    and rebuilds the index with the smoke runs as before. A second run
    changes nothing; a registry that differs from git's is refused."""
    contract.install()
    old = contract.CONTRACT_V1_SHA256
    src = _finished_agenthash_run(tmp_path / "agent_ckpts")
    t1 = store.register_finished_training(src)["run_id"]
    sha = registered_testset()
    prot = "T1-agenthash-noxi-s42@u50--10x100--p0"
    rj = json.loads((src / "run.json").read_text())
    store.plan_run(prot, "protocol", {
        "config": protocol_config("agenthash", rj["config"], sha), "testset_hash": sha,
        "final": True, "contract_kind": "agenthash-protocol",
        "parent_checkpoint": str(src / "navigate_u50.pt")})
    store.write_record(prot, store.BLOCKEND, patterned_blockend(10, 20))
    store.write_record(prot, store.PER_UPDATE, synthetic_per_update(10, 100))
    store.set_status(prot, "running", job="5")
    store.set_status(prot, "complete")
    score.score(prot)
    assert store.validate(prot).valid and store.validate(t1).valid
    smoke = complete_protocol_run()
    toy = "smoke--T0-toy-noxi-s7"
    store.plan_run(toy, "smoke", {"config": {"anything": 1}})
    store.set_status(toy, "running", job="6")
    store.write_index(nonpaper=True)

    c = json.loads(contract.CONTRACT_PATH.read_text())
    c["evaluation"]["protocol"]["eval_cap"] = 101             # the protocol run used it
    c["evaluation"]["k10pass"]["trials_per_new_arena"] = 11   # it did not
    contract.CONTRACT_PATH.write_text(json.dumps(c, indent=1) + "\n")
    new = contract.file_sha256(contract.CONTRACT_PATH)
    monkeypatch.setattr(contract, "CONTRACT_V1_SHA256", new)
    inst = contract.installed_path()
    retired = paths.contract_dir() / "retired"
    before = {rid: store.read_manifest(rid) for rid in (t1, prot, smoke, toy)}

    assert cli.main(["contract", "reinstall", "--reason", "eval cap 101"]) == 0
    out = capsys.readouterr().out
    assert "dry run, nothing written" in out
    assert f"move     {inst} -> {retired}/{old}_" in out
    assert (f"re-stamp {t1} (complete, kind None, its config against its model's "
            f"groups): {old} -> {new}") in out
    assert f"unchecked {smoke} (complete, kind None): re-stamped {old} -> {new}" in out
    assert (f"rerun    {prot} (complete, kind agenthash-protocol, under {old}): "
            "evaluation: eval_cap = 100, contract says 101") in out
    assert f"running  {toy}: left alone" in out
    assert contract.file_sha256(inst) == old and not retired.exists()
    assert {rid: store.read_manifest(rid) for rid in before} == before
    with pytest.raises(store.StoreError, match=re.escape(
            f"1 run(s) are running (['{toy}']); their trainers write their manifests, so "
            "reinstall --apply waits until none is. Nothing was written")):
        store.reinstall_contract("eval cap 101", apply=True)
    assert contract.file_sha256(inst) == old and not retired.exists()
    store.set_status(toy, "failed", reason="test: stopped", cause="raised")
    before[toy] = store.read_manifest(toy)

    assert cli.main(["contract", "reinstall", "--reason", "eval cap 101", "--apply"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("pm contract reinstall: applied")
    [aside] = list(retired.iterdir())
    assert aside.name.startswith(f"{old}_")
    assert contract.file_sha256(aside / contract.CONTRACT_NAME) == old
    assert (aside / contract.HASH_NAME).read_text().split()[0] == old
    assert contract.file_sha256(inst) == new and contract.verify() == []
    for rid in (t1, smoke, toy):
        m = store.read_manifest(rid)
        assert m["contract"]["sha256"] == new and m["status"] == before[rid]["status"]
        e = m["history"][-1]
        assert e["status"] == m["status"] and e["contract_restamped"]["from"] == old
        assert e["contract_restamped"]["to"] == new
        assert e["contract_restamped"]["reason"] == "eval cap 101"
        assert e["contract_restamped"]["retired_to"] == str(aside)
        assert m["history"][:-1] == before[rid]["history"]
        skip = ("contract", "history", "validation")
        assert {k: v for k, v in m.items() if k not in skip} == \
            {k: v for k, v in before[rid].items() if k not in skip}
        # Round 14 item 1: each ended run it checked has a verdict under the new contract.
        assert (m["validation"]["verdict"], m["validation"]["contract_sha256"]) == \
            ("valid", new)
        assert f"validate {rid}: valid" in out
    assert store.read_manifest(t1)["registered"] == before[t1]["registered"]
    assert store.writable_paths(store.run_path(t1)) == []
    assert store.writable_paths(store.run_path(smoke)) == []
    assert store.validate(t1, write=False).valid
    m = store.read_manifest(prot)
    assert {k: v for k, v in m.items() if k != "validation"} == \
        {k: v for k, v in before[prot].items() if k != "validation"}
    problems = store.validate(prot, write=False).problems
    assert f"planned under contract {old}, the frozen one is {new}" in problems
    assert any("eval_cap = 100, contract says 101" in x for x in problems)
    # Round 14 item 1: the rerun's stored verdict is invalid now, so the loader drops it.
    assert m["validation"]["verdict"] == "invalid" and m["validation"]["problems"] == problems
    assert (f"validate {prot}: INVALID: planned under contract {old}, the frozen one is "
            f"{new}") in out
    assert "validate 4 ended run(s) validated again, 1 invalid" in out
    assert out.index("validate 4 ended") < out.index("index    rebuilt")
    assert prot not in set(results.table(model="agenthash")["run_id"])
    rows = results.runs(nonpaper=True, include_superseded=True)
    sha_of = dict(zip(rows["run_id"], rows["contract_sha256"]))
    assert (sha_of[t1], sha_of[prot], sha_of[smoke]) == (new, old, new)
    assert bool(rows.set_index("run_id").loc[prot, "valid"]) is False

    t1_history = store.read_manifest(t1)["history"]
    again = store.reinstall_contract("once more", apply=True)
    assert again["moves"] == [] and again["restamped"] == [] and not again["install"]
    assert again["unchecked"] == []
    assert [r["run_id"] for r in again["reruns"]] == [prot]
    assert again["current"] == len(rows) - 1
    assert store.read_manifest(t1)["history"] == t1_history
    reg = json.loads(contract.registry_path().read_text())
    reg["entries"] = reg["entries"][1:]
    contract.registry_path().write_text(json.dumps(reg))
    with pytest.raises(store.StoreError, match="differs from git's .* only in git"):
        store.reinstall_contract("once more")


def _changed_contract(monkeypatch, edit) -> str:
    """Edit the tree's contract (the test's copy, ``repo_contract``) with
    ``edit`` and freeze the new sha256; returns it."""
    c = json.loads(contract.CONTRACT_PATH.read_text())
    edit(c)
    contract.CONTRACT_PATH.write_text(json.dumps(c, indent=1) + "\n")
    new = contract.file_sha256(contract.CONTRACT_PATH)
    monkeypatch.setattr(contract, "CONTRACT_V1_SHA256", new)
    return new


def test_a_re_stamp_is_decided_by_the_validators_contract_checks(monkeypatch):
    """Round 14 item 2: the decode pretraining's record holds grad_clip 1.0,
    a value its config does not hold, and the new contract pins 0.5. The
    re-stamp is decided by the validator's checks that read the contract
    (``_contract_problems``) on a copy carrying the new sha256: the
    pretraining is listed for a rerun by its record, and the fork that read
    it by its pretraining (``_decode_parent_problems``), though both
    configs pass ``contract.mismatches``. Both are invalid after --apply.
    The protocol run of the fork, which the validator does not check
    against the fork's pretraining, is re-stamped and stays valid."""
    contract.install()
    _fork_chain(fork_status="complete", run_status="complete")
    for rid in (DPRE_ID, FORK):
        assert store.validate(rid).valid
    new = _changed_contract(monkeypatch, lambda c: c["kinds"]["ictx-decode-pretrain"]
                            ["record"]["values"].__setitem__("grad_clip", 0.5))
    for rid in (DPRE_ID, FORK):
        m = store.read_manifest(rid)
        assert contract.mismatches(m["contract"]["kind"], m["arm"], m["config"]) == []
    rep = store.reinstall_contract("grad clip 0.5")
    reruns = {r["run_id"]: r["problems"] for r in rep["reruns"]}
    assert sorted(reruns) == sorted([DPRE_ID, FORK])
    assert any("grad_clip is 1.0, not 0.5" in p for p in reruns[DPRE_ID])
    assert any(p.startswith(f"the decode pretraining {DPRE_ID}: ") and "grad_clip" in p
               for p in reruns[FORK])
    assert [r["run_id"] for r in rep["restamped"]] == [FORK_RUN]
    rep = store.reinstall_contract("grad clip 0.5", apply=True)
    verdicts = {v["run_id"]: v["valid"] for v in rep["validated"]}
    assert verdicts == {DPRE_ID: False, FORK: False, FORK_RUN: True}
    assert store.read_manifest(FORK_RUN)["contract"]["sha256"] == new
    for rid in (DPRE_ID, FORK):
        assert store.read_manifest(rid)["validation"]["verdict"] == "invalid"


def test_a_re_stamp_holds_the_start_claim_of_a_run_that_may_start(monkeypatch, capsys):
    """Round 14 item 3: two planned smoke trainings under the old contract.
    While the launcher's queue holds a claimed run, --apply is refused and
    nothing moves. Then: a live link (Slurm job 111) holds the start claim
    of one, so that start wins and the run is skipped, untouched. The other
    is re-stamped under its own start claim (role restamp): a link that
    tries to start between the re-read and the write is RunBusy, so the
    re-stamp never writes the planned manifest back over its move."""
    contract.install()
    old = contract.CONTRACT_V1_SHA256
    rid, busy = "smoke--T0-toy-noxi-s3", "smoke--T0-toy-noxi-s4"
    for r, n in ((rid, 3), (busy, 4)):
        store.plan_run(r, "smoke", {"config": {"anything": n}})
    new = _changed_contract(monkeypatch, lambda c: c["evaluation"]["k10pass"]
                            .__setitem__("trials_per_new_arena", 11))
    q = paths.queue_dir() / "claimed" / "31000001"
    q.mkdir(parents=True)
    (q / f"{busy}.json").write_text("{}")
    assert store.reinstall_contract("k10 11")["queue_claimed"] == [f"31000001/{busy}.json"]
    assert cli.main(["contract", "reinstall", "--reason", "k10 11"]) == 0
    assert (f"claimed  31000001/{busy}.json: a worker's claim in the launcher's queue; "
            "--apply refuses until every worker has stopped") in capsys.readouterr().out
    with pytest.raises(store.StoreError, match=re.escape(
            "the launcher's queue holds 1 claimed run(s)")):
        store.reinstall_contract("k10 11", apply=True)
    assert contract.file_sha256(contract.installed_path()) == old
    (q / f"{busy}.json").unlink()

    _dead_claim(store.run_path(busy) / store.CLAIM)
    monkeypatch.setattr(store, "_squeue_states", lambda job: ["RUNNING"])   # job 111 lives
    d = store.run_path(rid)
    real = store.write_into_run
    seen = {}

    def a_link_starts_meanwhile(run, name, write):
        if name == store.MANIFEST and store.run_path(run).name == rid:
            seen["claim"] = json.loads((d / store.CLAIM).read_text())
            other = store.TrainingHook(d)
            other.me = dict(other.me, pid=other.me["pid"] + 1)       # another process
            with pytest.raises(store.RunBusy, match="holds the start claim"):
                other.claim()
        return real(run, name, write)

    monkeypatch.setattr(store, "write_into_run", a_link_starts_meanwhile)
    rep = store.reinstall_contract("k10 11", apply=True)
    assert seen["claim"]["role"] == "restamp"
    assert [r["run_id"] for r in rep["unchecked"]] == [rid] and not (d / store.CLAIM).exists()
    m = store.read_manifest(rid)
    assert (m["status"], m["contract"]["sha256"]) == ("planned", new)
    [skip] = rep["skipped"]
    assert skip["run_id"] == busy
    assert skip["why"].startswith("a start holds its start claim, so it is left as it is")
    assert "Slurm job 111" in skip["why"]
    assert store.read_manifest(busy)["contract"]["sha256"] == old


def test_a_reinstall_waits_for_every_worker_whose_heartbeat_is_fresh(monkeypatch, capsys):
    """Round 15 item 6a: a protocol driver's move to running takes no start
    claim, so a worker with no claim that may claim a run next must stop
    before --apply too. A worker heartbeat (``queue/workers/<job>/``) that
    is younger than three of its intervals and not ``exited`` refuses
    --apply with nothing moved; an exited one, a stale one and an
    unreadable old file do not."""
    contract.install()
    old = contract.CONTRACT_V1_SHA256
    rid = "smoke--T0-toy-noxi-s3"
    store.plan_run(rid, "smoke", {"config": {"anything": 3}})
    new = _changed_contract(monkeypatch, lambda c: c["evaluation"]["k10pass"]
                            .__setitem__("trials_per_new_arena", 11))
    workers = paths.queue_dir() / "workers"
    now = time.time()

    def worker(job, age_s, state, every_s=60.0):
        (workers / job).mkdir(parents=True, exist_ok=True)
        (workers / job / store.HEARTBEAT).write_text(json.dumps(
            {"unix": now - age_s, "every_s": every_s, "state": state, "job": job}))

    worker("31000002", 30, "running")
    worker("31000003", 30, "exited")                # ended on its own
    worker("31000004", 200, "running")              # missed three beats
    worker("31000005", 200, "running", every_s=120.0)
    (workers / "31000006").mkdir()
    (workers / "31000006" / store.HEARTBEAT).write_text("{not json")
    os.utime(workers / "31000006" / store.HEARTBEAT, (now - 1000, now - 1000))
    rep = store.reinstall_contract("k10 11")
    assert rep["queue_claimed"] == []
    assert [(w["job"], w["state"]) for w in rep["workers_fresh"]] == [
        ("31000002", "running"), ("31000005", "running")]
    assert cli.main(["contract", "reinstall", "--reason", "k10 11"]) == 0
    assert ("worker   31000002: its heartbeat is 30 s old (state running); --apply "
            "refuses until every worker has stopped") in capsys.readouterr().out
    with pytest.raises(store.StoreError, match=re.escape(
            "2 of the launcher's workers beat recently")):
        store.reinstall_contract("k10 11", apply=True)
    assert contract.file_sha256(contract.installed_path()) == old
    assert store.read_manifest(rid)["contract"]["sha256"] == old

    worker("31000002", 30, "exited")
    worker("31000005", 400, "running", every_s=120.0)
    rep = store.reinstall_contract("k10 11", apply=True)
    assert rep["workers_fresh"] == [] and [r["run_id"] for r in rep["unchecked"]] == [rid]
    assert store.read_manifest(rid)["contract"]["sha256"] == new


def test_a_run_with_no_kind_is_checked_against_its_model_or_reported_unchecked(
        monkeypatch, tmp_path):
    """Round 14 item 4: an Agent-HaSH training the store planned (not
    registered, no kind) is checked against its model's groups as a
    registered T1 training is: one with an oracle on is listed for a rerun,
    the other re-stamped, its entry saying how. A smoke training has no
    kind and nothing the contract pins: it is re-stamped but reported as
    unchecked, and its history entry says its config was not compared."""
    contract.install()
    old = contract.CONTRACT_V1_SHA256
    good, bad, toy = "T1-agenthash-noxi-s43", "T1-agenthash-noxi-s44", "smoke--T0-toy-noxi-s7"
    for rid, seed, oracle in ((good, 43, False), (bad, 44, True)):
        cfg = agenthash_config()
        cfg.update(seed=seed, hopfield_oracle=oracle, save_dir=str(tmp_path / rid))
        store.plan_run(rid, "training", {"config": cfg})
    store.plan_run(toy, "smoke", {"config": {"anything": 1}})
    new = _changed_contract(monkeypatch, lambda c: c["evaluation"]["k10pass"]
                            .__setitem__("trials_per_new_arena", 11))
    rep = store.reinstall_contract("k10 11")
    assert [(r["run_id"], r["check"]) for r in rep["restamped"]] == [(good, "model")]
    assert [(r["run_id"], r["check"]) for r in rep["unchecked"]] == [(toy, None)]
    assert [(r["run_id"], r["problems"]) for r in rep["reruns"]] == [
        (bad, ["oracles: hopfield_oracle = True, contract says False"])]
    rep = store.reinstall_contract("k10 11", apply=True)
    assert [r["run_id"] for r in rep["restamped"]] == [good]
    assert [r["run_id"] for r in rep["unchecked"]] == [toy]
    e = store.read_manifest(good)["history"][-1]
    assert e["contract_restamped"]["config_check"] == "model"
    assert e["reason"].startswith(
        f"contract reinstalled: it passes the validator's checks of contract {new} and, "
        "with no contract kind, its config passes the contract's groups for its model "
        f"agenthash; re-stamped from {old}: k10 11")
    e = store.read_manifest(toy)["history"][-1]
    assert e["contract_restamped"]["config_check"] is None
    assert e["reason"].startswith(
        "contract reinstalled: unchecked: it names no contract kind, so the contract pins "
        f"none of its config's values and its config was not compared with contract {new}")
    assert store.read_manifest(bad)["contract"]["sha256"] == old


def _k10_11(c):
    c["evaluation"]["k10pass"]["trials_per_new_arena"] = 11


def test_a_second_apply_finishes_a_re_stamp_that_stopped_part_way(monkeypatch):
    """Round 14 item 5: two complete smoke runs, validated under the old
    contract; the second re-stamp's write fails (a full disk). A second
    apply re-stamps the run left behind with ``retired_to`` the directory
    the first pass moved the old contract into (not None), and validates
    the run the first pass re-stamped, whose verdict still named the old
    contract."""
    contract.install()
    old = contract.CONTRACT_V1_SHA256
    ids = []
    for i in (1, 2):
        rid = f"smoke--T0-toy-noxi-s{i}"
        store.plan_run(rid, "smoke", {"config": {"anything": i}})
        store.set_status(rid, "running", job="6")
        store.set_status(rid, "complete", env_steps=100)
        assert store.validate(rid).valid
        ids.append(rid)
    new = _changed_contract(monkeypatch, _k10_11)
    real = store.write_into_run
    calls = []

    def full_disk_at_the_second(run, name, write):
        if name == store.MANIFEST:
            calls.append(run)
            if len(calls) == 2:
                raise OSError(28, "No space left on device")
        return real(run, name, write)

    monkeypatch.setattr(store, "write_into_run", full_disk_at_the_second)
    with pytest.raises(OSError, match="No space left"):
        store.reinstall_contract("k10 11", apply=True)
    monkeypatch.setattr(store, "write_into_run", real)
    [aside] = list((paths.contract_dir() / "retired").iterdir())
    first, second = (store.read_manifest(r) for r in ids)
    assert first["contract"]["sha256"] == new and second["contract"]["sha256"] == old
    assert first["validation"]["contract_sha256"] == old
    rep = store.reinstall_contract("k10 11, again", apply=True)
    assert rep["moves"] == [] and [r["run_id"] for r in rep["unchecked"]] == [ids[1]]
    assert sorted(v["run_id"] for v in rep["validated"]) == sorted(ids)
    for rid in ids:
        m = store.read_manifest(rid)
        assert m["contract"]["sha256"] == new
        assert m["validation"]["contract_sha256"] == new
        assert m["history"][-1]["contract_restamped"]["retired_to"] == str(aside)


def test_a_hash_file_left_by_a_stopped_apply_is_retired_not_overwritten(monkeypatch):
    """Round 14 item 5: the apply stops between its two renames, the
    contract moved and its hash file left in place. A second apply moves
    the hash file into the directory the contract went to, rather than let
    install overwrite it, and installs the new contract."""
    contract.install()
    old = contract.CONTRACT_V1_SHA256
    _changed_contract(monkeypatch, _k10_11)
    real = os.rename

    def the_second_rename_fails(src, dst):
        if str(src).endswith(contract.HASH_NAME):
            raise OSError(5, "Input/output error")
        return real(src, dst)

    monkeypatch.setattr(os, "rename", the_second_rename_fails)
    with pytest.raises(OSError, match="Input/output error"):
        store.reinstall_contract("k10 11", apply=True)
    monkeypatch.setattr(os, "rename", real)
    hfile = paths.contract_dir() / contract.HASH_NAME
    assert not contract.installed_path().exists() and hfile.read_text().split()[0] == old
    dry = store.reinstall_contract("k10 11, again")
    [aside] = list((paths.contract_dir() / "retired").iterdir())
    assert (dry["installed_sha256"], dry["hash_file_sha256"]) == (None, old)
    assert dry["moves"] == [(str(hfile), str(aside / contract.HASH_NAME))]
    store.reinstall_contract("k10 11, again", apply=True)
    assert sorted(p.name for p in aside.iterdir()) == sorted(
        [contract.CONTRACT_NAME, contract.HASH_NAME])
    assert contract.file_sha256(aside / contract.CONTRACT_NAME) == old
    assert (aside / contract.HASH_NAME).read_text().split()[0] == old
    assert contract.verify() == []
    assert len(list((paths.contract_dir() / "retired").iterdir())) == 1


def test_a_run_that_changed_since_the_check_is_skipped(monkeypatch):
    """Round 14 item 5: between the check and the write, one run is planned
    again (its status), one gets another config and one another contract
    entry. Each is skipped, naming what changed, and none is re-stamped."""
    contract.install()
    old = contract.CONTRACT_V1_SHA256
    runs = {f: f"smoke--T0-toy-noxi-s{i}" for i, f in enumerate(
        ("status", "config_hash", "contract"), start=1)}
    for i, rid in enumerate(runs.values(), start=1):
        store.plan_run(rid, "smoke", {"config": {"anything": i}})
    store.set_status(runs["status"], "running", job="6")
    store.set_status(runs["status"], "failed", reason="test: lost", cause="lost")
    _changed_contract(monkeypatch, _k10_11)
    real = contract.install

    def others_write_meanwhile():
        store.plan_run(runs["status"], "smoke", {"config": {"anything": 1}}, reason="rerun")
        for field in ("config_hash", "contract"):
            d = store.run_path(runs[field])
            m = store.read_manifest(d)
            if field == "config_hash":
                m["config"] = {"anything": "else"}
                m["config_hash"] = store.config_hash(m["config"])
            else:
                m["contract"] = dict(m["contract"], kind="written by someone else")
            store.atomic_write_json(d / store.MANIFEST, m)
        return real()

    monkeypatch.setattr(contract, "install", others_write_meanwhile)
    rep = store.reinstall_contract("k10 11", apply=True)
    assert rep["unchecked"] == [] and rep["restamped"] == []
    why = {r["run_id"]: r["why"] for r in rep["skipped"]}
    for field, rid in runs.items():
        assert why[rid] == f"its {field} changed since the check; run the reinstall again"
        assert store.read_manifest(rid)["contract"]["sha256"] == old


def test_a_contract_reinstall_needs_a_reason():
    contract.install()
    with pytest.raises(store.StoreError, match="needs a reason"):
        store.reinstall_contract("  ")


def test_resume_mark_answers_skips_the_entries_that_do_not_move_the_run(monkeypatch,
                                                                       tmp_path):
    """Round 13 item 16: store.resume_mark_answers(m) is the failure a resume
    mark answers. A refused start's rename and a contract re-stamp add a
    history entry at the failed status without moving the run; the mark
    still answers the failure, though it no longer matches the last entry,
    and the continuation starts with it."""
    rid, d, cfg, save, resume = _failed_with_target(monkeypatch, tmp_path)
    mark = store.mark_resume(rid, "an infrastructure failure")
    m = store.read_manifest(rid)
    assert store.resume_mark_answers(m) == mark["answers"]
    for note in ({"retired_rename_refused": 1}, {"contract_restamped": {"from": "a"}}):
        m["history"].append({"status": "failed", "time": store.now_iso(), "job": None,
                             "env_steps": None, "reason": "a note", **note})
    store.atomic_write_json(d / store.MANIFEST, m)
    last = m["history"][-1]
    assert mark["answers"] != {k: last.get(k) for k in ("status", "time", "reason")}
    assert store.resume_mark_answers(store.read_manifest(rid)) == mark["answers"]
    monkeypatch.setenv("SLURM_JOB_ID", "333")
    store.TrainingHook(d).start(cfg, resume_from=resume, update=3)
    m = store.read_manifest(rid)
    assert m["status"] == "running" and m["history"][-1]["resume"]["by"] == mark["by"]


def _restamp_note(run):
    """A contract re-stamp's history entry, written as reinstall_contract
    writes one, at the run's current status."""
    d = store.run_path(run)
    m = store.read_manifest(d)
    m["history"].append({"status": m["status"], "time": store.now_iso(), "job": None,
                         "env_steps": None, "reason": "contract reinstalled",
                         "contract_restamped": {"from": "a", "to": "b"}})
    store.atomic_write_json(d / store.MANIFEST, m)


def test_a_contract_re_stamp_does_not_end_a_refusal_streak(monkeypatch):
    """Round 14 item 6: start_refusals and the retired-rename count pass over
    NOTE_ENTRIES, so a contract re-stamp between two refusals does not reset
    the count: a planned protocol run refused twice, re-stamped, then
    refused again is at 3, and the next refusal fails it; a training's
    start refused twice for a rename, re-stamped, then refused again is
    refused for the third time, and the next start fails. Any other entry
    still ends a streak."""
    rid = contract_protocol_run(complete=False)
    for _ in range(2):
        store.refuse_start(rid, "the parent file is not the one its training recorded")
    _restamp_note(rid)
    assert store.start_refusals(store.read_manifest(rid)) == 2
    m = store.refuse_start(rid, "the parent file is not the one its training recorded")
    assert store.start_refusals(m) == 3 and m["status"] == "planned"
    m = store.refuse_start(rid, "the parent file is not the one its training recorded")
    assert (m["status"], store.end_cause(m)) == ("failed", "refused")
    assert "refused 4 times in a row" in m["reason"]

    toy = "smoke--T0-toy-noxi-s7"
    store.plan_run(toy, "smoke", {"config": {"anything": 1}})
    d = store.run_path(toy)
    busy = OSError(16, "Device or resource busy")
    for n in (1, 2):
        with pytest.raises(store.RetiredFileBusy, match=f"refusal {n} of 3 in a row"):
            store._retired_rename_refused(d, store.read_manifest(d), busy, None)
    _restamp_note(toy)
    with pytest.raises(store.RetiredFileBusy, match="refusal 3 of 3 in a row"):
        store._retired_rename_refused(d, store.read_manifest(d), busy, None)
    with pytest.raises(store.RetiredRenameFailed, match="after 3 starts in a row"):
        store._retired_rename_refused(d, store.read_manifest(d), busy, None)
    m = store.read_manifest(d)
    m["history"].append({"status": "planned", "time": store.now_iso(), "job": None,
                         "env_steps": None, "reason": "something that moves nothing else"})
    assert store._streak(m, "retired_rename_refused") == 0


# ---------------------------------------------------------------------------
# Round 16
# ---------------------------------------------------------------------------

def test_parent_changed_re_plans_stop_at_their_backstop():
    """Round 16 item 1 (the round 15 review's S4): parent_changed re-plans
    count toward no cap, but the end after PARENT_CHANGED_LIMIT
    parent_changed ends in a row says so (its reason names the cause and the
    limit, its entry holds ``parent_changed_limit``), and the store plans
    the run again only on a person's --beyond-limit, logged with cap
    PARENT_CHANGED_LIMIT. That re-plan counts toward no cap either and
    starts the count again. A note entry, an end before the start (from
    planned) and the re-plans in between keep the count; an end with
    another cause ends it."""
    rid = contract_protocol_run(complete=False)
    fields = _replan_fields(rid)
    limit = store.PARENT_CHANGED_LIMIT

    def ends(job):
        if job is not None:
            store.set_status(rid, "running", job=job)
        return store.set_status(rid, "failed", reason="ended: parent_changed",
                                cause="parent_changed")

    for n in range(1, limit + 1):
        m = ends(None if n == 2 else str(40 + n))     # end 2 comes before its start
        assert store.parent_changed_streak(m) == n
        assert "parent_changed_limit" not in m["history"][-1]
        assert "PARENT_CHANGED_LIMIT" not in m["reason"]
        if n == 2:
            _restamp_note(rid)                                  # a note between
        m = (store.plan_run(rid, "protocol", fields, reason=f"re-plan {n}") if n % 2
             else store.set_status(rid, "planned", reason=f"re-plan {n}"))
        assert m["history"][-1]["parent_changed"] and "beyond_limit" not in m["history"][-1]
        assert store.parent_changed_streak(m) == n
    m = ends("50")
    last = m["history"][-1]
    assert (m["status"], store.end_cause(m)) == ("failed", "parent_changed")
    assert last["parent_changed_limit"] == {"ends": limit + 1, "limit": limit}
    cap_note = (f"this is its parent_changed end number {limit + 1} in a row (cause "
                "parent_changed: its parent file was written again)")
    assert cap_note in m["reason"]
    assert f"at most {limit} such ends in a row (PARENT_CHANGED_LIMIT)" in m["reason"]
    assert f"`pm plan --rerun {rid} --reason TEXT --beyond-limit`" in m["reason"]
    before = store.read_manifest(rid)
    for again in (lambda: store.plan_run(rid, "protocol", fields, reason="again"),
                  lambda: store.set_status(rid, "planned", reason="again")):
        with pytest.raises(store.StoreError,
                           match=re.escape(f"{rid} is not planned again: {cap_note}")):
            again()
    assert store.read_manifest(rid) == before
    m = store.plan_run(rid, "protocol", fields, reason="read the history (test)",
                       beyond_limit=True)
    last = m["history"][-1]
    assert last["parent_changed"]["status"] == "failed"
    assert {k: last["beyond_limit"][k] for k in ("ends", "limit", "cap")} == {
        "ends": limit + 1, "limit": limit, "cap": "PARENT_CHANGED_LIMIT"}
    assert last["beyond_limit"]["by"]
    assert (f"beyond PARENT_CHANGED_LIMIT ({limit} re-plans after parent_changed ends in "
            f"a row; this follows end number {limit + 1}), by ") in last["reason"]
    assert store._resubmissions(m, ("failed",)) == []
    assert store.parent_changed_streak(m) == 0
    # The count starts again after the person's re-plan: within the limit,
    # --beyond-limit is refused and a plain re-plan goes ahead.
    m = ends("51")
    assert store.parent_changed_streak(m) == 1
    assert "parent_changed_limit" not in m["history"][-1]
    with pytest.raises(store.StoreError, match=re.escape(
            "its end number 1 in a row, within PARENT_CHANGED_LIMIT")):
        store.set_status(rid, "planned", reason="again", beyond_limit=True)
    store.set_status(rid, "planned", reason="parent file rewritten (test)")
    # An end with another cause ends the count.
    store.set_status(rid, "running", job="52")
    store.set_status(rid, "failed", reason="ended: raised", cause="raised")
    store.plan_run(rid, "protocol", fields, reason="code fixed (test)")
    assert store.parent_changed_streak(ends("53")) == 1


def test_a_finish_is_recorded_only_when_the_request_ended_the_run(monkeypatch, tmp_path,
                                                                 capsys):
    """Round 16 item 3: the trainer passes its end reason to
    TrainingHook.finish, and the manifest and the entry of the move to
    complete keep it (``end_reason``). A run that reached its last step
    target with a request on file (the request came after its last update
    boundary) records no finish, and the validator warns that the request
    is left over; only end reason finish_requested records one. An end on a
    request that is gone by then is printed and records none. set_status
    refuses an end reason on any move but a training's to complete."""
    rid, d, cfg, save = _save_dir_case(monkeypatch, tmp_path)
    hook = store.TrainingHook(d)
    hook.start(cfg)
    hook.beat(5, 500)
    req = store.request_finish(rid, who="jack", reason="flat (test)")
    assert hook.finish_requested() == req                       # read and kept
    hook.beat(6, 600)
    hook.finish(end_reason="last_step_target")
    m = store.read_manifest(rid)
    assert m["status"] == "complete" and m.get("finish") is None
    assert m["end_reason"] == m["history"][-1]["end_reason"] == "last_step_target"
    assert "finish" not in m["history"][-1] and "person's request" not in (m["reason"] or "")
    v = store.validate(rid, write=False)
    assert v.valid and any(f"{store.FINISH_REQUEST} by jack" in w and "is left over: the "
                           "run ended complete without it" in w for w in v.warnings), \
        (v.problems, v.warnings)

    other = "smoke--T0-toy-noxi-s8"
    store.plan_run(other, "smoke", {"config": {"anything": 2}})
    with pytest.raises(store.StoreError, match="an end reason goes only with a training's "
                       "move to complete, not a training's move to running"):
        store.set_status(other, "running", job="5", end_reason="schedule_end")
    hook = store.TrainingHook(store.run_path(other))
    hook.start({"anything": 2})
    hook.beat(1, 100)
    with pytest.raises(store.StoreError, match="an end reason goes only with a training's "
                       "move to complete, not a training's move to killed"):
        store.set_status(other, "killed", reason="x", cause="signal",
                         end_reason="schedule_end")
    capsys.readouterr()
    hook.finish(end_reason="finish_requested")
    err = capsys.readouterr().err
    assert (f"pm: {other} ended on a finish request, but "
            f"{store.run_path(other) / store.FINISH_REQUEST} holds no request now") in err
    m = store.read_manifest(other)
    assert (m["status"], m["end_reason"], m.get("finish")) == ("complete",
                                                               "finish_requested", None)
    prid = contract_protocol_run(complete=False)
    store.set_status(prid, "running", job="6")
    with pytest.raises(store.StoreError, match="an end reason goes only with a training's "
                       "move to complete, not a protocol's move to complete"):
        store.set_status(prid, "complete", end_reason="schedule_end")


def test_a_link_that_takes_over_from_update_0_trains_back_to_the_requested_count(
        monkeypatch, tmp_path, capsys):
    """Round 16 item 4 and round 17 S1 (the reviewer's probe): a finish
    request written while the first link is at update 50 (5000 environment
    steps, as its heartbeat says) with no resume point holds that count.
    The link dies; the next link takes the run over from update 0 (running
    -> running, the same attempt) and keeps the request, which acts only
    once the run is back at 5000 steps: the run ends complete with the
    finish at update 50, valid, with no warning. Before round 17 it ended at
    update 1 with 100 steps. Only a start out of planned removes a request
    (test_a_finish_request_waits_through_a_resume_and_goes_at_a_start_from
    _update_0)."""
    rid, d, cfg, save = _save_dir_case(monkeypatch, tmp_path)
    first = store.TrainingHook(d)
    first.start(cfg)
    first.beat(50, 5000)
    first.heartbeat.beat(force=True)
    first.heartbeat.stop_thread()
    assert store.read_manifest(rid)["env_steps"] is None        # what round 16 recorded
    req = store.request_finish(rid, who="jack", reason="flat at 5000 steps (test)")
    assert (req["update_at_request"], req["env_steps_at_request"]) == (50, 5000)
    assert req["heartbeat_at_request"]["job"] == "111"
    assert req["heartbeat_at_request"]["state"] == "running"
    assert first.finish_requested() == req                      # at the count already
    monkeypatch.setenv("SLURM_RESTART_COUNT", "1")          # Slurm requeued job 111
    again = store.TrainingHook(d)
    again.start(cfg)                                       # no resume point yet
    m = store.read_manifest(rid)
    entry = m["history"][-1]
    assert [h["status"] for h in m["history"]] == ["planned", "running", "running"]
    assert entry["reason"].endswith("started again from update 0 without a resume point")
    assert "finish_request_cleared" not in entry and "removed" not in entry["reason"]
    assert store.finish_request(rid) == req
    capsys.readouterr()
    for u in range(1, 50):
        again.beat(u, 100 * u)
        assert again.finish_requested() is None, u
    err = capsys.readouterr().err
    assert err.count("waits until the run is back at 5000 environment steps") == 1
    again.beat(50, 5000)
    assert again.finish_requested() == req
    again.finish(end_reason="finish_requested")
    m = store.read_manifest(rid)
    assert m["status"] == "complete" and m["finish"]["reason"] == req["reason"]
    assert (m["finish"]["update"], m["finish"]["env_steps"]) == (50, 5000)
    v = store.validate(rid, write=False)
    assert v.valid and not any(store.FINISH_REQUEST in w or "finish record" in w
                               for w in v.warnings), (v.problems, v.warnings)
    # The validator warns when a finish record has fewer steps than its
    # request saw (a request edited to a higher count here).
    _writable_run(d)
    store.atomic_write_json(d / store.FINISH_REQUEST, {**req, "env_steps_at_request": 6000})
    v = store.validate(rid, write=False)
    assert v.valid and [w for w in v.warnings if "finish record" in w] == [
        f"its finish record has 5000 environment steps, fewer than the 6000 its run had "
        f"reached when jack asked at {req['time']} ({store.FINISH_REQUEST}: "
        "env_steps_at_request): it finished below the progress the person saw"]
    store.atomic_write_json(d / store.FINISH_REQUEST, req)
    store.make_readonly(d)


def test_a_request_made_while_a_takeover_trains_back_holds_the_attempts_count(
        monkeypatch, tmp_path):
    """Round 17 S1: a link that takes over from update 0 carries the most
    the attempt reached (from the heartbeat its start overwrites) into its
    own heartbeat (``attempt_update``, ``attempt_env_steps``), so a request
    made while it trains back holds 5000, not the 2000 it is at. A run that
    then ends on its own first (the end of its schedule here) records no
    finish, and the validator warns that the request is left over. A start
    out of planned carries nothing, and a request then has no count even
    when the manifest holds an earlier attempt's steps; a request with no
    count acts at once."""
    rid, d, cfg, save = _save_dir_case(monkeypatch, tmp_path)
    first = store.TrainingHook(d)
    first.start(cfg)
    first.beat(50, 5000)
    first.heartbeat.beat(force=True)
    first.heartbeat.stop_thread()
    monkeypatch.setenv("SLURM_RESTART_COUNT", "1")
    again = store.TrainingHook(d)
    again.start(cfg)
    hb = json.loads((d / store.HEARTBEAT).read_text())
    assert (hb["update"], hb["env_steps"]) == (None, None)
    assert (hb["attempt_update"], hb["attempt_env_steps"]) == (50, 5000)
    again.beat(20, 2000)
    again.heartbeat.beat(force=True)
    hb = json.loads((d / store.HEARTBEAT).read_text())
    assert (hb["env_steps"], hb["attempt_env_steps"]) == (2000, 5000)
    assert store.heartbeat_reached(rid)["env_steps"] == 5000
    req = store.request_finish(rid, who="jack", reason="flat (test)")
    assert (req["update_at_request"], req["env_steps_at_request"]) == (50, 5000)
    again.beat(30, 3000)
    assert again.finish_requested() is None
    again.finish(end_reason="schedule_end")
    m = store.read_manifest(rid)
    assert (m["status"], m["end_reason"], m.get("finish")) == ("complete", "schedule_end",
                                                               None)
    v = store.validate(rid, write=False)
    assert v.valid and any("is left over: the run ended complete without it" in w
                           for w in v.warnings), v.warnings

    # A new attempt: planned again, then a start from update 0.
    other = "smoke--T0-toy-noxi-s8"
    store.plan_run(other, "smoke", {"config": {"anything": 2}})
    od = store.run_path(other)
    hook = store.TrainingHook(od)
    hook.start({"anything": 2})
    hook.beat(40, 4000)
    hook.heartbeat.beat(force=True)
    hook.fail("RuntimeError: out of memory (test)")
    assert store.read_manifest(other)["env_steps"] == 4000
    store.plan_run(other, "smoke", {"config": {"anything": 2}}, reason="again (test)")
    hook = store.TrainingHook(od)
    hook.start({"anything": 2})
    hb = json.loads((od / store.HEARTBEAT).read_text())
    assert "attempt_env_steps" not in hb and hb["env_steps"] is None
    assert store.read_manifest(other)["env_steps"] == 4000      # the earlier attempt's
    req = store.request_finish(other, who="jack", reason="flat (test)")
    assert (req["update_at_request"], req["env_steps_at_request"]) == (None, None)
    hook.beat(1, 100)
    assert hook.finish_requested() == req
    # A count that is not a count makes the file no request.
    store.atomic_write_json(od / store.FINISH_REQUEST, {**req, "env_steps_at_request": "5k"})
    with pytest.raises(store.StoreError, match="is not a finish request: its "
                       "env_steps_at_request '5k' is not a count"):
        store.finish_request(other)


def test_a_resumed_run_ends_at_its_resume_point_or_trains_back_to_the_count(
        monkeypatch, tmp_path):
    """Round 17 S1: a request on a failed training holds the count its dead
    link's heartbeat showed. The continuation from a resume point below that
    count trains back to it before it ends the run; one from a resume point
    at the count (a link exit writes both at the same update) ends it at
    once, as round 15 did."""
    rid, d, cfg, save = _save_dir_case(monkeypatch, tmp_path)
    hook = store.TrainingHook(d)
    hook.start(cfg)
    hook.beat(50, 5000)
    hook.heartbeat.beat(force=True)
    resume = _resume_point(save, b"update 30")
    hook.fail("RuntimeError: CUDA error (test)")
    req = store.request_finish(rid, who="jack", reason="flat (test)")
    assert (req["status_at_request"], req["env_steps_at_request"]) == ("failed", 5000)
    store.mark_resume(rid, "transient (test)")
    hook = store.TrainingHook(d)
    hook.start(cfg, resume_from=resume, update=30, env_steps=3000)
    assert hook.finish_requested() is None
    hook.beat(49, 4900)
    assert hook.finish_requested() is None
    hook.beat(50, 5000)
    assert hook.finish_requested() == req
    hook.link_done()                                       # a link exit at u50
    nxt = store.TrainingHook(d)
    nxt.start(cfg, resume_from=resume, update=50, env_steps=5000)
    assert nxt.finish_requested() == req                   # no further update
    nxt.finish(end_reason="finish_requested")
    m = store.read_manifest(rid)
    assert (m["finish"]["update"], m["finish"]["env_steps"]) == (50, 5000)
    assert store.validate(rid, write=False).valid


def test_a_malformed_finish_request_never_fails_the_training(monkeypatch, tmp_path, capsys):
    """Round 16 item 5: a finish_request.json that is not a request (not
    JSON; JSON without who, time and reason as text) reads as no request.
    The hook prints it and records it once per content as a note entry
    (``finish_request_unreadable``, in NOTE_ENTRIES), and the training goes
    on. A good request written over it is read at the next call and ends
    the run."""
    rid, d, cfg, save = _save_dir_case(monkeypatch, tmp_path)
    hook = store.TrainingHook(d)
    hook.start(cfg)
    hook.beat(2, 200)
    assert "finish_request_unreadable" in store.NOTE_ENTRIES
    capsys.readouterr()
    (d / store.FINISH_REQUEST).write_text("{not json")
    assert hook.finish_requested() is None
    assert hook.finish_requested() is None                      # the same file again
    err = capsys.readouterr().err
    assert err.count("the training goes on as if no finish was requested") == 1
    assert f"{d / store.FINISH_REQUEST} is not JSON" in err
    m = store.read_manifest(rid)
    notes = [e for e in m["history"] if "finish_request_unreadable" in e]
    assert m["status"] == "running" and len(notes) == 1
    assert notes[0]["status"] == "running" and notes[0]["env_steps"] == 200
    assert notes[0]["finish_request_unreadable"]["text"] == "{not json"
    assert "is not a finish request" in notes[0]["reason"]
    assert store.resume_mark_answers(m) == store.resume_mark_answers(
        {**m, "history": [e for e in m["history"] if e not in notes]})
    (d / store.FINISH_REQUEST).write_text(json.dumps({"who": "jack"}))
    hook.beat(3, 300)
    assert hook.finish_requested() is None
    m = store.read_manifest(rid)
    notes = [e for e in m["history"] if "finish_request_unreadable" in e]
    assert len(notes) == 2
    assert "needs ['who', 'time', 'reason'] as text" in \
        notes[1]["finish_request_unreadable"]["error"]
    (d / store.FINISH_REQUEST).unlink()
    req = store.request_finish(rid, who="jack", reason="flat (test)")
    assert hook.finish_requested() == req
    hook.finish(end_reason="finish_requested")
    m = store.read_manifest(rid)
    assert m["status"] == "complete" and m["finish"]["reason"] == req["reason"]
    assert store.validate(rid, write=False).valid


def test_a_malformed_finish_request_it_cannot_record_still_reads_as_none(
        monkeypatch, tmp_path, capsys):
    """Round 16 item 5: if the note cannot be written, the hook prints that
    too and still reads no request; the training goes on."""
    rid, d, cfg, save = _save_dir_case(monkeypatch, tmp_path)
    hook = store.TrainingHook(d)
    hook.start(cfg)
    hook.heartbeat.stop_thread()
    (d / store.FINISH_REQUEST).write_text("[]")

    def disk_full(path, obj):
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as mp:
        mp.setattr(store, "atomic_write_json", disk_full)
        assert hook.finish_requested() is None
    assert "could not record that in the manifest" in capsys.readouterr().err
    assert store.read_manifest(rid)["status"] == "running"


# ---------------------------------------------------------------------------
# Round 18: the count a finish request holds
# ---------------------------------------------------------------------------

def _link_at_5000(monkeypatch, tmp_path):
    """A first link at update 50 (5000 environment steps) whose heartbeat
    says so, with its heartbeat thread stopped, and no resume point."""
    rid, d, cfg, save = _save_dir_case(monkeypatch, tmp_path)
    first = store.TrainingHook(d)
    first.start(cfg)
    first.beat(50, 5000)
    first.heartbeat.beat(force=True)
    first.heartbeat.stop_thread()
    return rid, d, cfg, save, first


def _go_stale(mp, after=None):
    """Make Path.read_text and Path.read_bytes raise ESTALE for
    heartbeat.json, through the monkeypatch ``mp``; with ``after``, only once
    ``after`` is not empty."""
    for name in ("read_text", "read_bytes"):
        def read(self, *a, _real=getattr(Path, name), **k):
            if self.name == store.HEARTBEAT and (after is None or after):
                raise OSError(116, "Stale file handle")
            return _real(self, *a, **k)

        mp.setattr(Path, name, read)


@pytest.mark.parametrize("broken", ["estale", "not json", "not utf-8", "a list",
                                    "a negative count", "a bad attempt count"])
def test_a_request_is_refused_while_the_heartbeat_cannot_be_read(monkeypatch, tmp_path,
                                                                 broken):
    """Round 18 should-fix 1a (the reviewer's P2 and P2b): a heartbeat file
    that is there but cannot be read (an NFS ESTALE), is not JSON, is not a
    JSON object or holds a count that is not one, in either pair, is not "no
    count". request_finish refuses, says to try again and records nothing.
    Before round 18 it recorded no count, and a takeover then ended the run
    at update 1. Once the heartbeat reads again, the request holds 5000.
    Round 19 S1: bytes that are not UTF-8 are refused the same way; before,
    the UnicodeDecodeError escaped request_finish and heartbeat_reached.
    heartbeat_reached reads every unreadable case as None (the reviewer's
    X5) and, lenient, a bad count beside a good pair as the good pair (nit
    2); the strict read checks the attempt pair too (X2)."""
    rid, d, cfg, save, first = _link_at_5000(monkeypatch, tmp_path)
    p = d / store.HEARTBEAT
    good = p.read_text()
    why = {"estale": f"{p} could not be read (OSError(116, 'Stale file handle'))",
           "not json": f"{p} is not JSON (",
           "not utf-8": f"{p} is not JSON ('utf-8' codec can't decode byte 0xff in "
                        "position 0",
           "a list": f"{p} is not a JSON object",
           "a negative count": f"{p} holds env_steps -5, which is not a count",
           "a bad attempt count": f"{p} holds attempt_env_steps '5000', which is not a "
                                  "count"}[broken]
    with monkeypatch.context() as mp:
        if broken == "estale":
            _go_stale(mp)
        elif broken == "not utf-8":
            p.write_bytes(b"\xff" + good.encode())
        else:
            p.write_text({"not json": "{not json", "a list": "[50, 5000]",
                          "a negative count": json.dumps({**json.loads(good),
                                                          "env_steps": -5}),
                          "a bad attempt count": json.dumps(
                              {**json.loads(good), "attempt_update": 50,
                               "attempt_env_steps": "5000"})}[broken])
        with pytest.raises(store.StoreError) as exc:
            store.request_finish(rid, who="jack", reason="flat (test)")
        reached = store.heartbeat_reached(rid)
    if broken == "a bad attempt count":
        assert (reached["update"], reached["env_steps"]) == (50, 5000)
    else:
        assert reached is None
    msg = str(exc.value)
    assert msg.startswith(f"{rid}: {why}"), msg
    assert msg.endswith("A finish request holds the count the run has reached, which the "
                        "heartbeat says; nothing was recorded, try again"), msg
    assert not (d / store.FINISH_REQUEST).exists()
    p.write_text(good)
    req = store.request_finish(rid, who="jack", reason="flat (test)")
    assert (req["update_at_request"], req["env_steps_at_request"]) == (50, 5000)


def test_a_run_with_no_heartbeat_file_gets_a_request_with_no_count(monkeypatch, tmp_path):
    """Round 18: only a heartbeat that is there and unreadable refuses a
    request. With no file at all (every write of the hook failed) there is
    nothing to wait for, and the request holds no count."""
    rid, d, cfg, save, first = _link_at_5000(monkeypatch, tmp_path)
    (d / store.HEARTBEAT).unlink()
    req = store.request_finish(rid, who="jack", reason="flat (test)")
    assert (req["update_at_request"], req["env_steps_at_request"],
            req["heartbeat_at_request"]) == (None, None, None)


def test_the_first_beat_with_a_count_writes_at_once(tmp_path):
    """Round 18 should-fix 1b (the reviewer's P8), on the heartbeat: a
    start from update 0 writes a heartbeat with no count, and the first
    beat that brings one writes at once, whatever the throttle; later beats
    wait the 120 s again. A write without a count (a hook's next start)
    lets the next counted beat write at once again."""
    clock = Clock()
    hb = store.Heartbeat(tmp_path, every_s=120, clock=clock)
    assert hb.beat(force=True, state="running")              # the start's write
    clock.t += 1
    assert hb.beat(update=1, env_steps=100)                  # the first count
    clock.t += 1
    assert not hb.beat(update=2, env_steps=200)
    rec = json.loads((tmp_path / store.HEARTBEAT).read_text())
    assert (rec["update"], rec["env_steps"]) == (1, 100)
    clock.t += 120
    assert hb.beat(update=3, env_steps=300)
    clock.t += 1
    hb.latest.pop("update")
    hb.latest.pop("env_steps")
    assert hb.beat(force=True)                               # a write with no count
    clock.t += 1
    assert hb.beat(update=1, env_steps=100)


def test_a_request_in_a_fresh_links_first_two_minutes_holds_its_count(monkeypatch,
                                                                      tmp_path):
    """Round 18 should-fix 1b (P8), on the hook: a fresh link that has run
    20 updates within its first 120 s has its first update's count in the
    heartbeat, so a request then holds update 1 (100 steps), not None.
    Before round 18 the start's write set the throttle clock and the
    heartbeat held no count for 120 s; T2 updates take about 13 s and T4
    about 57 s, so a request in that window could end a takeover at update 1
    after the run had made progress."""
    rid, d, cfg, save = _save_dir_case(monkeypatch, tmp_path)
    first = store.TrainingHook(d)
    first.start(cfg)
    for u in range(1, 21):
        first.beat(u, 100 * u)
    first.heartbeat.stop_thread()
    hb = json.loads((d / store.HEARTBEAT).read_text())
    assert (hb["update"], hb["env_steps"]) == (1, 100)
    req = store.request_finish(rid, who="jack", reason="flat (test)")
    assert (req["update_at_request"], req["env_steps_at_request"]) == (1, 100)


def test_a_takeover_carries_the_count_from_the_heartbeat_its_claim_check_read(
        monkeypatch, tmp_path):
    """Round 18 should-fix 1c: start carries the attempt's count from the
    heartbeat _busy read for the claim check, not from a second read after
    the move to running. A heartbeat that cannot be read from the move on
    (an NFS error) leaves the carry at 5000; before round 18 the second read
    failed on its own and dropped the carry without a word. A start whose
    one read fails is refused before the move (RunBusy) and changes
    nothing."""
    rid, d, cfg, save, first = _link_at_5000(monkeypatch, tmp_path)
    monkeypatch.setenv("SLURM_RESTART_COUNT", "1")
    moved = []
    real_set_status = store.set_status

    def set_status(*a, **k):
        out = real_set_status(*a, **k)
        moved.append(a)
        return out

    with monkeypatch.context() as mp:
        _go_stale(mp, after=moved)
        mp.setattr(store, "set_status", set_status)
        again = store.TrainingHook(d)
        again.start(cfg)
        again.heartbeat.stop_thread()
    assert moved
    hb = json.loads((d / store.HEARTBEAT).read_text())
    assert (hb.get("attempt_update"), hb.get("attempt_env_steps")) == (50, 5000)
    assert store.heartbeat_reached(rid)["env_steps"] == 5000

    monkeypatch.setenv("SLURM_RESTART_COUNT", "2")
    before = store.read_manifest(rid)
    with monkeypatch.context() as mp:
        _go_stale(mp)
        nxt = store.TrainingHook(d)
        with pytest.raises(store.RunBusy, match=re.escape(
                f"could not tell from heartbeat {d / store.HEARTBEAT} whether another "
                "process is still training the run (OSError(116, 'Stale file handle'))")):
            nxt.start(cfg)
    assert store.read_manifest(rid) == before
    assert not (d / store.CLAIM).exists()


def test_a_hook_used_again_for_a_new_attempt_starts_with_no_counts(monkeypatch, tmp_path):
    """Round 18 N2 (the reviewer's P3): one hook object (TrainingHook.for_dir
    keeps one per run directory per process) takes the run over and carries
    5000, reaches 6000, reads the request (6000) and then fails; the run is
    planned again, and the same object starts it from update 0 out of
    planned. Its first heartbeat holds no count and no carried count, its
    own counts are None, and it reads the finish request again: set_status
    removed it, so a beat at 6000 does not end the new attempt. Before round
    18 the heartbeat kept update 60, 6000 steps and the carried 5000, and
    the cached request would have ended the new attempt. Round 19: the
    earlier attempt's episode goes too (the reviewer's X8)."""
    rid, d, cfg, save, first = _link_at_5000(monkeypatch, tmp_path)
    monkeypatch.setenv("SLURM_RESTART_COUNT", "1")
    b = store.TrainingHook(d)
    b.start(cfg)
    b.beat(60, 6000, episode=7)
    assert json.loads((d / store.HEARTBEAT).read_text())["episode"] == 7
    req = store.request_finish(rid, who="jack", reason="flat (test)")
    assert req["env_steps_at_request"] == 6000
    assert b.finish_requested() == req
    b.fail("RuntimeError: out of memory in the final evaluation (test)")
    store.plan_run(rid, "smoke", {"config": cfg}, reason="again (test)")
    b.start(cfg)
    b.heartbeat.stop_thread()
    hb = json.loads((d / store.HEARTBEAT).read_text())
    assert {k: hb.get(k) for k in ("update", "episode", "env_steps", "attempt_update",
                                   "attempt_env_steps")} == dict.fromkeys(
        ("update", "episode", "env_steps", "attempt_update", "attempt_env_steps"))
    assert store.heartbeat_reached(rid) is None
    assert (b.update, b.env_steps) == (None, None)
    assert store.finish_request(rid) is None
    assert store.read_manifest(rid)["history"][-1]["finish_request_cleared"]["who"] == "jack"
    b.beat(60, 6000)
    assert b.finish_requested() is None


def test_a_count_written_as_a_whole_float_reads_as_its_int(monkeypatch, tmp_path):
    """Round 18 N8: env_steps_at_request 5000.0 (a JSON writer other than
    Python's may write it so) reads as the int 5000, as round 16 took it:
    the hook acts at 5000 and the run is valid. request_finish writes ints.
    A bool, a negative or a fractional count is still no count
    (test_a_count_that_is_not_a_count_is_no_request)."""
    assert [store._count(v) for v in (5000.0, 0.0, 5000, 5000.5, -1.0, True,
                                      float("inf"), float("nan"), "5000")] == [
        5000, 0, 5000, None, None, None, None, None, None]
    assert type(store._count(5000.0)) is int
    rid, d, cfg, save, first = _link_at_5000(monkeypatch, tmp_path)
    req = store.request_finish(rid, who="jack", reason="flat (test)")
    assert type(req["env_steps_at_request"]) is int and type(req["update_at_request"]) is int
    store.atomic_write_json(d / store.FINISH_REQUEST, {**req, "env_steps_at_request": 5000.0})
    got = store.finish_request(rid)
    assert got == req and type(got["env_steps_at_request"]) is int
    assert first.finish_requested() == req
    first.finish(end_reason="finish_requested")
    v = store.validate(rid, write=False)
    assert v.valid and not any(store.FINISH_REQUEST in w or "finish record" in w
                               for w in v.warnings), (v.problems, v.warnings)


# The reviewer's kill tests for round 17 (k1 to k4), adopted in round 18 N7.

def test_three_takeovers_keep_the_first_links_count(monkeypatch, tmp_path):
    """Round 18 N7 (the reviewer's k1, which kills a carry lost at the
    second takeover): three takeovers from update 0, each dying lower than
    the first link (2000, 1000, 300 steps), all keep 5000 as the attempt's
    count."""
    rid, d, cfg, save, first = _link_at_5000(monkeypatch, tmp_path)
    for r, steps in ((1, 2000), (2, 1000), (3, 300)):
        monkeypatch.setenv("SLURM_RESTART_COUNT", str(r))
        h = store.TrainingHook(d)
        h.start(cfg)
        h.beat(steps // 100, steps)
        h.heartbeat.beat(force=True)
        h.heartbeat.stop_thread()
        assert store.heartbeat_reached(rid)["env_steps"] == 5000, r


@pytest.mark.parametrize("bad", [-1, True, 5000.5, "5000"])
def test_a_count_that_is_not_a_count_is_no_request(monkeypatch, tmp_path, bad):
    """Round 18 N7 (the reviewer's k2, which kills a negative and a bool
    count): env_steps_at_request that is negative, a bool, fractional or
    text makes the file no request. A whole float is a count (N8)."""
    rid, d, cfg, save, first = _link_at_5000(monkeypatch, tmp_path)
    req = store.request_finish(rid, who="jack", reason="flat (test)")
    store.atomic_write_json(d / store.FINISH_REQUEST, {**req, "env_steps_at_request": bad})
    with pytest.raises(store.StoreError, match=re.escape(
            f"its env_steps_at_request {bad!r} is not a count of environment steps")):
        store.finish_request(rid)


def test_an_unreadable_request_beside_a_finish_record_is_a_problem_once(monkeypatch,
                                                                        tmp_path):
    """Round 18 N7 (the reviewer's k3, which kills a duplicate warning): a
    complete run that ended on a request whose file then holds no count is
    invalid, and the validator says so as a problem only, not also as a
    warning."""
    rid, d, cfg, save, first = _link_at_5000(monkeypatch, tmp_path)
    req = store.request_finish(rid, who="jack", reason="flat (test)")
    first.finish(end_reason="finish_requested")
    _writable_run(d)
    store.atomic_write_json(d / store.FINISH_REQUEST, {**req, "env_steps_at_request": "x"})
    v = store.validate(rid, write=False)
    store.make_readonly(d)
    assert not v.valid
    assert any("is not a count" in p for p in v.problems)
    assert not any("is not a count" in w for w in v.warnings), v.warnings


def test_a_counted_request_waits_while_the_hooks_count_is_unknown(monkeypatch, tmp_path):
    """Round 18 N7 (the reviewer's k4, which kills acting while the hook has
    no count): a takeover from update 0 has no count until its first beat,
    and a request that holds 5000 does not act then; it acts once a beat
    reaches 5000."""
    rid, d, cfg, save, first = _link_at_5000(monkeypatch, tmp_path)
    req = store.request_finish(rid, who="jack", reason="flat (test)")
    monkeypatch.setenv("SLURM_RESTART_COUNT", "1")
    again = store.TrainingHook(d)
    again.start(cfg)
    assert again.env_steps is None
    assert again.finish_requested() is None
    again.beat(50, 5000)
    assert again.finish_requested() == req


# ---------------------------------------------------------------------------
# Round 18 item 9: config fields added after runs were planned
# ---------------------------------------------------------------------------

def test_an_added_field_at_its_default_is_the_run_an_older_config_planned(monkeypatch,
                                                                          tmp_path):
    """Round 18 item 9 (the B17 review's blocker B1): a registered added
    field (ADDED_CONFIG_FIELDS, here a fake top-level one and a fake nested
    one) absent from an older manifest's config and at its default in a
    config newer code builds: the two hash the same, config_changes finds no
    change, a re-plan with the newer config is the same run, and the hook's
    start takes it. With an empty registry the hash is the sha256 of the
    canonical JSON, as before round 18."""
    old = {"anything": 1, "save_dir": str(tmp_path / "save"), "agent": {"hidden": 16}}
    empty = store.config_hash(old)
    assert empty == hashlib.sha256(store.canonical_json(old).encode()).hexdigest()
    monkeypatch.setitem(store.ADDED_CONFIG_FIELDS, "meta_knob", "")
    monkeypatch.setitem(store.ADDED_CONFIG_FIELDS, "agent.meta_flag", False)
    new = {**old, "meta_knob": "", "agent": {"hidden": 16, "meta_flag": False}}
    snapshot = json.dumps(new, sort_keys=True)
    assert store.config_hash(old) == store.config_hash(new) == empty
    assert json.dumps(new, sort_keys=True) == snapshot          # the config is not changed
    assert store.config_changes(old, new) == store.config_changes(new, old) == []
    contract.install()
    rid = "smoke--T0-toy-noxi-s7"
    store.plan_run(rid, "smoke", {"config": old})
    assert store.read_manifest(rid)["config_hash"] == empty
    store.plan_run(rid, "smoke", {"config": new})               # the same run: no error
    monkeypatch.setenv("SLURM_JOB_ID", "111")
    hook = store.TrainingHook(store.run_path(rid))
    hook.start(new)
    hook.heartbeat.stop_thread()
    m = store.read_manifest(rid)
    assert (m["status"], m["config_hash"]) == ("running", empty)


def test_an_added_field_off_its_default_or_unregistered_is_a_different_config(
        monkeypatch, tmp_path):
    """Round 18 item 9: a registered added field with a value other than its
    default stays in the hash and shows as a change (absent on the older
    side), so a meta run's settings are part of its run; a new field that is
    not registered still shows as a change; the hook's start refuses both
    on an older plan. A registered default that is a mapping is refused,
    since flatten would split it into other keys."""
    monkeypatch.setitem(store.ADDED_CONFIG_FIELDS, "meta_knob", "")
    monkeypatch.setitem(store.ADDED_CONFIG_FIELDS, "agent.meta_flag", False)
    old = {"anything": 1, "agent": {"hidden": 16}}
    for new, change in (({**old, "meta_knob": "inner.yaml"}, "meta_knob (absent -> 'inner.yaml')"),
                        ({**old, "agent": {"hidden": 16, "meta_flag": True}},
                         "agent.meta_flag (absent -> True)"),
                        ({**old, "other_knob": ""}, "other_knob (absent -> '')")):
        assert store.config_hash(new) != store.config_hash(old), new
        assert store.config_changes(old, new) == [change]
    assert store.config_changes({**old, "meta_knob": "a"}, {**old, "meta_knob": ""}) == [
        "meta_knob ('a' -> '')"]
    contract.install()
    rid = "smoke--T0-toy-noxi-s7"
    store.plan_run(rid, "smoke", {"config": old})
    monkeypatch.setenv("SLURM_JOB_ID", "111")
    with pytest.raises(store.StoreError, match=re.escape(
            "the run's config differs from the planned one") + ".*" +
            re.escape("meta_knob (absent -> 'inner.yaml')")):
        store.TrainingHook(store.run_path(rid)).start({**old, "meta_knob": "inner.yaml"})
    with pytest.raises(store.StoreError, match="exists with config hash"):
        store.plan_run(rid, "smoke", {"config": {**old, "other_knob": ""}})
    monkeypatch.setitem(store.ADDED_CONFIG_FIELDS, "agent", {"meta_flag": False})
    with pytest.raises(store.StoreError, match="is a mapping; register its leaves"):
        store.config_hash(old)


# Every field ever registered in store.ADDED_CONFIG_FIELDS, with the value it
# was registered with (round 19 S2). Append only: add a line in the commit
# that registers a field, and never edit or remove one. The registered value
# is what an absent key meant when the runs planned before the registration
# were planned; a new value would re-read all of their manifests without a
# word, and fail the ones planned since, which hold the old value.
REGISTERED_ADDED_FIELDS: dict[str, object] = {
    "agent.grid_code_unit_var": False,  # B23, the grid arm (listed first to merge cleanly)
    "meta_inner_config": "",        # B17
    "meta_per_weight_lr": False,    # B17
    "ppo.adv_center": True,         # B11, std-only advantages
    "meta_whh_end_coef": 0.0,       # B17 round 5, the W_hh penalty
    "meta_whh_start_coef": 0.0,     # B17 round 5
    "meta_whh_sigma_max": 0.0,      # B17 round 5
    "meta_label_mode": "oracle",    # B17 round 6, the inner loop's labels
}

# Registered fields whose TrainConfig default changed after the registration,
# each with TrainConfig's default now (round 19 S2). Append only, as above.
# Listing a field here leaves its registered value as it was: configs newer
# code builds then hold the field off its registered value, so they hash
# with it and differ from the older runs, as they should.
DEFAULTS_CHANGED_AFTER_REGISTRATION: dict[str, object] = {}

KEEP = "keep the registered value; never edit it"


def _pinned_registry_problems(registry, pinned) -> list[str]:
    """How ``registry`` (ADDED_CONFIG_FIELDS) differs from ``pinned``
    (REGISTERED_ADDED_FIELDS), by canonical JSON, so a type change counts."""
    cj = store.canonical_json
    out = []
    for key, value in pinned.items():
        if key not in registry:
            out.append(f"{key!r} was registered with {value!r} and is gone from "
                       "store.ADDED_CONFIG_FIELDS")
        elif cj(registry[key]) != cj(value):
            out.append(f"store.ADDED_CONFIG_FIELDS[{key!r}] is {registry[key]!r}, but it "
                       f"was registered with {value!r}")
    for key in registry:
        if key not in pinned:
            out.append(f"store.ADDED_CONFIG_FIELDS registers {key!r}, which "
                       "REGISTERED_ADDED_FIELDS in test_store.py lacks: add it there, "
                       "append only, in the commit that registers it")
    return out


def _trainer_default_problems(registry, changed, defaults) -> list[str]:
    """Registered keys that are not a TrainConfig field (``defaults`` is
    flatten(asdict(TrainConfig()))) or whose TrainConfig default is not the
    registered value, unless ``changed`` (DEFAULTS_CHANGED_AFTER_REGISTRATION)
    names the default it changed to."""
    cj = store.canonical_json
    out = []
    for key, value in registry.items():
        if isinstance(value, dict):
            out.append(f"{key!r} is registered with a mapping; register its leaves")
        elif key not in defaults:
            out.append(f"{key!r} is registered, but TrainConfig has no field {key!r} (a "
                       "registered key is a TrainConfig field's dotted name, as "
                       "store.flatten writes it)")
        elif key in changed:
            if cj(changed[key]) != cj(defaults[key]):
                out.append(f"TrainConfig's default for {key!r} is {defaults[key]!r}, but "
                           f"DEFAULTS_CHANGED_AFTER_REGISTRATION says {changed[key]!r}")
        elif cj(value) != cj(defaults[key]):
            out.append(f"TrainConfig's default for {key!r} is {defaults[key]!r}, but "
                       f"{key!r} is registered with {value!r}, which configs planned "
                       "before the registration mean by leaving it out; if the default "
                       f"changed on purpose, add {key!r}: {defaults[key]!r} to "
                       "DEFAULTS_CHANGED_AFTER_REGISTRATION")
    for key in changed:
        if key not in registry:
            out.append(f"DEFAULTS_CHANGED_AFTER_REGISTRATION lists {key!r}, which is not "
                       "registered")
    return out


def _protocol_key_problems(registry, keys) -> list[str]:
    """Registered keys whose first part is a protocol or probe config's
    top-level key (``keys``, fixtures_b4b5.protocol_and_probe_keys()): the
    registry applies to those configs too."""
    return [f"{key!r} is registered, but {key.split('.')[0]!r} is a top-level key of "
            "protocol or probe configs, which config_hash also drops it from"
            for key in registry if key.split(".")[0] in keys]


def test_the_added_field_registry_is_pinned_and_names_trainconfig_fields():
    """Round 19 S2, nits 6 and 8 (the reviewer's P8, P9, P10): the registry
    equals REGISTERED_ADDED_FIELDS exactly, by canonical JSON; every
    registered key is a TrainConfig field (a misspelt key is refused) whose
    default is the registered value or the one
    DEFAULTS_CHANGED_AFTER_REGISTRATION names; and no registered key starts
    with a protocol or probe config's top-level key. B17's two fields are
    the first registered."""
    from dataclasses import asdict

    from hopfield_nav.config import TrainConfig

    reg = store.ADDED_CONFIG_FIELDS
    problems = (_pinned_registry_problems(reg, REGISTERED_ADDED_FIELDS)
                + _trainer_default_problems(reg, DEFAULTS_CHANGED_AFTER_REGISTRATION,
                                            store.flatten(asdict(TrainConfig())))
                + _protocol_key_problems(reg, protocol_and_probe_keys()))
    assert not problems, "; ".join(problems) + f"; {KEEP}"


def test_the_registry_checks_refuse_an_edit_a_missing_field_and_a_protocol_key():
    """Round 19 S2, nits 6 and 8: the three checks above, on fake registries
    built from a real TrainConfig bool field. An edited value (False to True
    or to 0), a removed key and an unpinned key are refused; so are a
    misspelt key, a default that moved without an entry in
    DEFAULTS_CHANGED_AFTER_REGISTRATION and an entry that does not match
    TrainConfig; a moved default with its entry passes. "schedule", a
    TrainConfig field and a protocol config key, is refused; B17's two
    fields are not protocol or probe keys."""
    from dataclasses import asdict

    from hopfield_nav.config import TrainConfig

    defaults = store.flatten(asdict(TrainConfig()))
    key = sorted(k for k, v in defaults.items() if v is False)[0]
    pinned = {key: False}
    assert _pinned_registry_problems({key: False}, pinned) == []
    assert _pinned_registry_problems({key: True}, pinned) == [
        f"store.ADDED_CONFIG_FIELDS[{key!r}] is True, but it was registered with False"]
    assert _pinned_registry_problems({key: 0}, pinned) == [
        f"store.ADDED_CONFIG_FIELDS[{key!r}] is 0, but it was registered with False"]
    assert _pinned_registry_problems({}, pinned) == [
        f"{key!r} was registered with False and is gone from store.ADDED_CONFIG_FIELDS"]
    (extra,) = _pinned_registry_problems({key: False, "other": 1}, pinned)
    assert "registers 'other', which REGISTERED_ADDED_FIELDS" in extra

    assert _trainer_default_problems({key: False}, {}, defaults) == []
    (moved,) = _trainer_default_problems({key: True}, {}, defaults)
    assert moved.startswith(f"TrainConfig's default for {key!r} is False, but {key!r} is "
                            "registered with True")
    assert _trainer_default_problems({key: True}, {key: False}, defaults) == []
    assert _trainer_default_problems({key: True}, {key: True}, defaults) == [
        f"TrainConfig's default for {key!r} is False, but "
        "DEFAULTS_CHANGED_AFTER_REGISTRATION says True"]
    assert _trainer_default_problems({}, {key: False}, defaults) == [
        f"DEFAULTS_CHANGED_AFTER_REGISTRATION lists {key!r}, which is not registered"]
    (typo,) = _trainer_default_problems({"meta_per_weight_Lr": False}, {}, defaults)
    assert typo.startswith("'meta_per_weight_Lr' is registered, but TrainConfig has no "
                           "field 'meta_per_weight_Lr'")
    assert _trainer_default_problems({key: {"a": 1}}, {}, defaults) == [
        f"{key!r} is registered with a mapping; register its leaves"]

    keys = protocol_and_probe_keys()
    assert "schedule" in defaults and "schedule" in keys
    assert {"pooled", "parts"} <= keys                       # a pooled probe's (round 20)
    assert len(_protocol_key_problems({"schedule": 100}, keys)) == 1
    assert len(_protocol_key_problems({"adapter.x": 1}, keys)) == 1
    assert _protocol_key_problems({"meta_inner_config": "", "meta_per_weight_lr": False,
                                   key: False}, keys) == []


def test_an_added_fields_default_matches_by_type_as_well_as_value(monkeypatch):
    """Round 19 (the reviewer's X12 and X13): the drop and config_changes
    compare canonical JSON, not Python ==, so 0 and 0.0 are not a registered
    False, and True and 1.0 are not a registered 1: such a config hashes
    with the field and shows it as a change, both ways round."""
    monkeypatch.setitem(store.ADDED_CONFIG_FIELDS, "meta_flag", False)
    monkeypatch.setitem(store.ADDED_CONFIG_FIELDS, "meta_count", 1)
    old = {"anything": 1}
    assert store.config_hash({**old, "meta_flag": False, "meta_count": 1}) == \
        store.config_hash(old)
    for k, v in (("meta_flag", 0), ("meta_flag", 0.0), ("meta_count", True),
                 ("meta_count", 1.0)):
        new = {**old, k: v}
        assert store.config_hash(new) != store.config_hash(old), new
        assert store.config_changes(old, new) == [f"{k} (absent -> {v!r})"]
        assert store.config_changes(new, old) == [f"{k} ({v!r} -> absent)"]


def test_a_new_nested_block_of_registered_fields_at_their_defaults_reads_as_absent(
        monkeypatch, tmp_path):
    """Round 19 nit 5 (the reviewer's P7): a new nested block whose every
    field is registered and at its default hashes as the older config
    without the block, as config_changes already said, so a re-plan with
    newer code is the same run; blocks emptied two levels down go too.
    Before, the drop left "meta": {} in the hash, and plan_run refused. A
    block with a field off its default or an unregistered field stays, and
    so does a block that was empty to begin with."""
    monkeypatch.setitem(store.ADDED_CONFIG_FIELDS, "meta.inner", "")
    monkeypatch.setitem(store.ADDED_CONFIG_FIELDS, "meta.per_weight_lr", False)
    monkeypatch.setitem(store.ADDED_CONFIG_FIELDS, "agent.extra.deep", 0)
    old = {"anything": 1, "save_dir": str(tmp_path / "save"), "agent": {"hidden": 16}}
    new = {**old, "meta": {"inner": "", "per_weight_lr": False},
           "agent": {"hidden": 16, "extra": {"deep": 0}}}
    snapshot = json.dumps(new, sort_keys=True)
    assert store.config_hash(new) == store.config_hash(old)
    assert json.dumps(new, sort_keys=True) == snapshot          # the config is not changed
    assert store.config_changes(old, new) == store.config_changes(new, old) == []
    for other, change in (({**old, "meta": {"inner": "x", "per_weight_lr": False}},
                           "meta.inner (absent -> 'x')"),
                          ({**old, "meta": {"inner": "", "other": 1}},
                           "meta.other (absent -> 1)")):
        assert store.config_hash(other) != store.config_hash(old), other
        assert store.config_changes(old, other) == [change]
    assert store.config_hash({**old, "meta": {}}) != store.config_hash(old)
    contract.install()
    rid = "smoke--T0-toy-noxi-s7"
    store.plan_run(rid, "smoke", {"config": old})
    store.plan_run(rid, "smoke", {"config": new})               # the same run: no error


def test_a_chain_of_blocks_the_drop_empties_goes_up_to_the_top(monkeypatch, tmp_path):
    """Round 20 (the reviewer's Y6): the walk back up drops every block the
    drop left empty, not only the leaf's own. With x.y.z registered, a config
    whose x holds only y, which holds only z at its default, hashes as the
    config without x, config_changes finds no change either way, and a
    re-plan is the same run; dropping only y would leave "x": {} in the
    hash. The walk stops at the first block that still holds something: an
    x that also holds w keeps w."""
    monkeypatch.setitem(store.ADDED_CONFIG_FIELDS, "x.y.z", False)
    old = {"anything": 1, "save_dir": str(tmp_path / "save")}
    new = {**old, "x": {"y": {"z": False}}}
    assert store.config_hash(new) == store.config_hash(old)
    assert store.config_hash(new) != store.config_hash({**old, "x": {}})
    assert store.config_changes(old, new) == store.config_changes(new, old) == []
    kept = {**old, "x": {"y": {"z": False}, "w": 1}}
    assert store.config_hash(kept) == store.config_hash({**old, "x": {"w": 1}})
    assert store.config_changes(old, kept) == ["x.w (absent -> 1)"]
    contract.install()
    rid = "smoke--T0-toy-noxi-s7"
    store.plan_run(rid, "smoke", {"config": old})
    store.plan_run(rid, "smoke", {"config": new})               # the same run: no error


# ---------------------------------------------------------------------------
# Round 19: the heartbeat and the hook at a start
# ---------------------------------------------------------------------------

def test_a_failed_first_counted_write_waits_the_interval_as_any_write(monkeypatch,
                                                                      tmp_path):
    """Round 19 nit 1 (the reviewer's X6 and P4b): a failed write counts as
    the write, the first counted one too. After it fails, no beat writes for
    ``every_s``, so the record on disk keeps the start's no count (a request
    made then holds none, request_finish's docstring), and the next try,
    120 s on, writes the count."""
    clock = Clock()
    hb = store.Heartbeat(tmp_path, every_s=120, clock=clock)
    assert hb.beat(force=True, state="running")              # the start's write
    real = store.atomic_write_json
    fails = [OSError(5, "Input/output error (test)")]

    def flaky(path, obj, *a, **k):
        if fails:
            raise fails.pop()
        return real(path, obj, *a, **k)

    monkeypatch.setattr(store, "atomic_write_json", flaky)
    clock.t += 1
    assert not hb.beat(update=1, env_steps=100)              # the first count fails
    assert not fails
    for u in range(2, 21):
        clock.t += 1
        assert not hb.beat(update=u, env_steps=100 * u), u
    assert json.loads((tmp_path / store.HEARTBEAT).read_text())["env_steps"] is None
    clock.t += 120
    assert hb.beat(update=21, env_steps=2100)
    assert json.loads((tmp_path / store.HEARTBEAT).read_text())["env_steps"] == 2100


def test_a_hook_started_again_measures_its_rate_within_the_new_attempt(monkeypatch,
                                                                       tmp_path):
    """Round 19 nit 3 (the reviewer's P5): a hook object started again from
    update 0 after its first attempt reached 5000 steps writes no rate in its
    first counted heartbeat, and then a rate measured from it. Before, it
    measured from the old attempt's 5000 and wrote about -1.9M steps per
    second."""
    rid, d, cfg, save, first = _link_at_5000(monkeypatch, tmp_path)
    first.fail("RuntimeError: out of memory (test)")
    store.plan_run(rid, "smoke", {"config": cfg}, reason="again (test)")
    first.start(cfg)
    first.heartbeat.stop_thread()
    first.beat(1, 100)
    hb = json.loads((d / store.HEARTBEAT).read_text())
    assert (hb["env_steps"], hb["steps_per_s"]) == (100, None)
    time.sleep(0.05)
    first.beat(2, 200)
    first.heartbeat.beat(force=True)
    hb = json.loads((d / store.HEARTBEAT).read_text())
    assert hb["env_steps"] == 200 and hb["steps_per_s"] > 0


def _next_link_by_the_same_hook(monkeypatch, tmp_path, drop_heartbeat=False):
    """A first link at 5000 steps and a request there; a takeover by hook
    ``b`` reaches 1000 steps, sees the request wait, and ends its link with
    a resume point at update 10; then ``b`` starts the next link from it, as
    one process's ``for_dir`` hook would, with heartbeat.json removed first
    if ``drop_heartbeat``. Returns (run dir, b)."""
    rid, d, cfg, save, first = _link_at_5000(monkeypatch, tmp_path)
    store.request_finish(rid, who="jack", reason="flat (test)")
    monkeypatch.setenv("SLURM_RESTART_COUNT", "1")
    b = store.TrainingHook(d)
    b.start(cfg)                        # its claim check reads first's heartbeat
    b.beat(10, 1000)
    assert b.finish_requested() is None
    resume = _resume_point(save, b"update 10")
    b.mark_link_exit()
    b.link_done()
    if drop_heartbeat:
        (d / store.HEARTBEAT).unlink()
    monkeypatch.setenv("SLURM_JOB_ID", "778")
    b.start(cfg, resume_from=resume, update=10, env_steps=1000)
    b.heartbeat.stop_thread()
    return d, b


def test_a_hook_that_starts_the_next_link_says_again_that_a_request_waits(monkeypatch,
                                                                          tmp_path,
                                                                          capsys):
    """Round 19 (the reviewer's X9): each start forgets that the hook said a
    request waits for its count, so the next link's log says it too."""
    d, b = _next_link_by_the_same_hook(monkeypatch, tmp_path)
    assert b.finish_requested() is None
    assert capsys.readouterr().err.count("pm: a finish request (by jack") == 2


def test_a_start_whose_claim_check_finds_no_heartbeat_carries_nothing(monkeypatch,
                                                                      tmp_path):
    """Round 19 (the reviewer's X10): ``_busy`` forgets the heartbeat it read
    for an earlier start, so a start that finds no heartbeat file carries no
    count from that old read; it carries its own counters only."""
    d, b = _next_link_by_the_same_hook(monkeypatch, tmp_path, drop_heartbeat=True)
    hb = json.loads((d / store.HEARTBEAT).read_text())
    assert (hb["update"], hb["env_steps"]) == (10, 1000)
    assert (hb.get("attempt_update"), hb.get("attempt_env_steps")) == (None, None)


def test_the_fake_trainer_ends_a_continuation_at_its_schedules_end_with_a_request(
        monkeypatch, tmp_path, capsys):
    """Round 19 (the reviewer's X11), round 18 N5 in fake_trainer, which the
    launcher's chain tests run: a link that died inside finish after its
    last update left a resume point at update 3 of 3; a request then holds
    that count. The next link continues at update 3, runs none, and ends
    the run at its schedule's end with no finish, as train_navigate does;
    the request is left over."""
    from dataclasses import asdict

    from analysis.paper_memory.tests import fake_trainer as FT

    contract.install()
    rid = "smoke--T0-toy-noxi-s7"
    d, save = paths.run_dir(rid), tmp_path / "save"
    cfg = asdict(FT.FakeConfig(seed=7, updates=3, save_dir=str(save), pm_run_dir=str(d)))
    store.plan_run(rid, "smoke", {"config": cfg})
    monkeypatch.setenv("SLURM_JOB_ID", "111")
    monkeypatch.delenv("SLURM_RESTART_COUNT", raising=False)
    first = store.TrainingHook(d)
    first.start(cfg)
    first.beat(3, 300)
    first.heartbeat.beat(force=True)
    first.heartbeat.stop_thread()
    FT._write_resume(FT.FakeConfig(**cfg), 3)                # then killed inside finish
    assert store.request_finish(rid, who="jack", reason="flat (test)")[
        "env_steps_at_request"] == 300
    monkeypatch.setenv("SLURM_JOB_ID", "778")
    monkeypatch.setattr(store, "_squeue_states", lambda job: [])
    assert FT.main(["--continue_from", str(save / "resume" / "latest.pt")]) == 0
    m = store.read_manifest(rid)
    assert (m["status"], m["end_reason"], m.get("finish")) == ("complete", "schedule_end",
                                                               None)
    assert "TRAINING_DONE reason=schedule_end u=3" in capsys.readouterr().out
    v = store.validate(rid, write=False)
    assert v.valid and any("is left over" in w for w in v.warnings), (v.problems, v.warnings)


def test_a_writable_complete_run_is_a_warning_not_a_refusal(capsys):
    """Round 16 item 6: a complete run whose directory or files carry a
    write bit is valid, with a warning in the validator's report, and `pm
    index` lists it under a warning and still indexes it; the loader counts
    it. A protocol run plans on a writable complete training."""
    rid = contract_protocol_run()
    score.score(rid)
    d = store.run_path(rid)
    os.chmod(d, os.stat(d).st_mode | stat.S_IWUSR)
    v = store.validate(rid)
    assert v.valid, v.problems
    assert [w for w in v.warnings if "complete but writable" in w] == [
        f"complete but writable (1 path(s) with a write bit: [{str(d)!r}]); a complete run "
        "is read-only, so a person restores the modes (store.make_readonly)"]
    capsys.readouterr()
    assert cli.main(["index"]) == 0
    out = capsys.readouterr().out
    assert ("  WARNING: 1 complete run(s) are not read-only (the index and the loader still "
            "count them; a person restores the modes):") in out
    assert f"    {rid}: complete but writable (" in out     # and its verdict's manifest
    assert results.runs(valid=True)["run_id"].tolist().count(rid) == 1
    assert cli.main(["validate", rid]) == 0
    store.make_readonly(d)
    capsys.readouterr()
    assert cli.main(["index"]) == 0
    assert "WARNING" not in capsys.readouterr().out
    # The pretraining it read, made writable, still takes a protocol run.
    tid = store.read_manifest(rid)["parent"]
    _writable_run(store.run_path(tid))
    assert not store.validate(tid, write=False).problems
    other = contract_protocol_run("T2-iw-ewc-pre-noxi-s42@final--10x10--p1", complete=False)
    assert store.read_manifest(other)["status"] == "planned"


def test_ppo_grid_reads_the_store_through_its_public_names():
    """Round 16 item 8 (the B14 round 4 review): ppo_grid uses
    store.flatten, not the private store._flatten, and no other private
    name of the store."""
    import ast
    src = Path(store.__file__).with_name("ppo_grid.py").read_text()
    private = sorted({n.attr for n in ast.walk(ast.parse(src))
                      if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)
                      and n.value.id == "store" and n.attr.startswith("_")})
    assert private == []
    assert "store.flatten(" in src
