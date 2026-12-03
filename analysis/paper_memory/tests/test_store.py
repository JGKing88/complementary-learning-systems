"""B5: run ids, manifests, atomic writes, heartbeats, records, the validator,
the index and the loader."""
from __future__ import annotations

import json
import os
import re
import stat

import numpy as np
import pytest

from analysis.paper_memory import cli, contract, paths, results, score, store
from analysis.paper_memory.tests.fixtures_b4b5 import (  # noqa: F401 (fixture)
    PAPER_RUN, agenthash_config, complete_protocol_run, contract_protocol_run,
    iw_config, parent_checkpoint, pretraining_id, protocol_config,
    registered_testset, repo_contract, stream_file, synthetic_blockend,
    synthetic_per_update, train_config,
)

pytestmark = pytest.mark.usefixtures("repo_contract")


@pytest.fixture(autouse=True)
def _writable_tmp():
    """Complete runs are read-only; give pytest back write bits to clean up."""
    yield
    root = paths.root()
    for dirpath, dirs, files in os.walk(root):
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
                      ("T3-meta-noxi-s42", "training"),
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
    over = {"parent_run": pretraining_id(ID), **over}
    cfg = protocol_config("iw", iw_config(), sha, final=final, **over)
    return {"config": cfg, "testset_hash": sha, "final": final,
            "contract_kind": "iw-protocol", "parent_checkpoint": parent_checkpoint(ID)}


def test_b1a_a_protocol_run_reads_its_own_seeds_stream():
    sha42 = registered_testset()
    sha43 = registered_testset(stream=43)
    bad = _protocol_fields(sha43, stream=43)
    with pytest.raises(store.StoreError, match="config stream 43, but the run id's seed is 42"):
        store.plan_run(ID, "protocol", bad)
    store.plan_run(ID, "protocol", _protocol_fields(sha42))
    text = _around_plan_run(ID, ID, bad["config"], testset_hash=sha43)
    assert "config stream 43" in text and "stream 43's" in text
    tc = iw_config()
    tc["seed"] = 43
    text = _around_plan_run(ID, ID, protocol_config("iw", tc, sha42))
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
    store.plan_run(ok, "protocol", _protocol_fields(tune, final=False))
    assert store.validate(ok, write=False).valid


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
    with pytest.raises(store.StoreError, match="names its save_dir, not None"):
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
TRANSPLANT = "T2-iw-ahc-noxi-s42"      # from Agent-HaSH's trained controller (B12)
FROM_TRANSPLANT = "T2-iw-ewc-ahc-noxi-s42@final--10x100--p0"


def _refused(rid, fields, match):
    """plan_run refuses ``fields`` for ``rid``, and validate refuses the same
    manifest written around plan_run (on top of the planned ``ID``)."""
    with pytest.raises(store.StoreError, match=match):
        store.plan_run(rid, "protocol", fields)
    if not (paths.run_dir(ID) / store.MANIFEST).exists():
        store.plan_run(ID, "protocol", _protocol_fields(registered_testset()))
    base = store.read_manifest(ID)
    text = _around_plan_run(ID, rid, fields["config"],
                            parent_checkpoint=fields.get("parent_checkpoint"))
    assert re.search(match, text), text
    store.atomic_write_json(paths.run_dir(ID) / store.MANIFEST, base)


def _fields(sha, rid=ID, parent_run=NATIVE, ckpt=None, **over):
    cfg = protocol_config("iw", iw_config(store.parse_run_id(rid).arm), sha,
                          parent_run=parent_run, **over)
    return {"config": cfg, "testset_hash": sha, "final": True,
            "contract_kind": "iw-protocol",
            "parent_checkpoint": ckpt if ckpt is not None else parent_checkpoint(rid)}


def test_the_two_pretrainings_give_their_tests_different_ids():
    """A test from the native pretraining and one from the transplant differ
    in the last token of the model part; each reads only its own parent."""
    sha = registered_testset()
    native = _fields(sha)
    transplant = _fields(sha, FROM_TRANSPLANT, parent_run=TRANSPLANT,
                         ckpt=parent_checkpoint(FROM_TRANSPLANT, TRANSPLANT))
    assert ID != FROM_TRANSPLANT
    store.plan_run(ID, "protocol", native)
    store.plan_run(FROM_TRANSPLANT, "protocol", transplant)
    for rid in (ID, FROM_TRANSPLANT):
        assert store.validate(rid, write=False).valid, rid
    assert store.read_manifest(FROM_TRANSPLANT)["parent_checkpoint"] == str(
        paths.run_dir(TRANSPLANT) / "ckpts" / "navigate_final.pt")
    # The same test of the same method from the other parent: refused.
    with pytest.raises(store.StoreError, match="must end in -ahc"):
        store.plan_run(ID.replace("--p0", "--p1"), "protocol", transplant)


def test_a_protocol_run_without_its_own_training_names_its_parent():
    """No guessing: refused without parent_run even when one training fits."""
    sha = registered_testset()
    f = _fields(sha)
    del f["config"]["parent_run"]
    _refused(ID, f, "names the training the run reads in parent_run")


def test_the_named_parent_is_a_store_training_of_the_ids_lineage():
    sha = registered_testset()
    good = _fields(sha)
    ckpt = good["parent_checkpoint"]
    cases = {
        "T2-iw-gone-noxi-s42": "is not in the store",
        "smoke--T2-iw-pre-noxi-s42": "is a smoke id",
        "not an id": "fits none of",
    }
    for parent, match in cases.items():
        _refused(ID, _fields(sha, parent_run=parent, ckpt=ckpt), match)
    lineage = {
        "T3-iw-pre-noxi-s42": "has thread 'T3'",
        "T2-iw-pre-xi-s42": "has arm 'xi'",
        "T2-iw-pre-noxi-s43": "has seed 43",
    }
    for parent, match in lineage.items():
        other = parent_checkpoint(ID, parent)
        _refused(ID, _fields(sha, parent_run=parent, ckpt=other), match)
    store.plan_run(ID, "protocol", good)
    assert store.validate(ID, write=False).valid


def test_the_ids_model_part_ends_in_its_parents_name():
    sha = registered_testset()
    tx = parent_checkpoint(FROM_TRANSPLANT, TRANSPLANT)
    _refused(ID, _fields(sha, parent_run=TRANSPLANT, ckpt=tx), "must end in -ahc")
    bare = "T2-iw-noxi-s42"
    _refused(ID, _fields(sha, parent_run=bare, ckpt=parent_checkpoint(ID, bare)),
             "has no name after 'iw'")
    # Two store trainings whose names both end the id: it does not say which.
    longer = "T2-iw-x-pre-noxi-s42"
    rid = "T2-iw-ewc-x-pre-noxi-s42@final--10x100--p0"
    parent_checkpoint(ID)                                  # plans the native one
    parent_checkpoint(rid, longer)
    _refused(rid, _fields(sha, rid, parent_run=longer,
                          ckpt=str(paths.run_dir(longer) / "ckpts" / "navigate_final.pt")),
             r"also ends in the name of T2-iw-pre-noxi-s42")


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
    cfg = {"parent_run": NATIVE}
    # The parent's run directory holds it too; a step-target label names
    # B13's file; a label B13 does not write fails.
    assert store._parent_problems(
        rid, cfg, str(paths.run_dir(NATIVE) / "navigate_final.pt")) == []
    at16 = store.parse_run_id(ID.replace("@final", "@16M"))
    assert store._parent_problems(
        at16, cfg, str(paths.run_dir(NATIVE) / "ckpts" / "navigate_s16M.pt")) == []
    assert any("neither final nor a step target" in p for p in store._parent_problems(
        store.parse_run_id(ID.replace("@final", "@u500")), cfg, good))
    store.plan_run(ID, "protocol", _fields(sha))
    assert store.validate(ID, write=False).valid


def test_a_store_training_under_the_ids_training_part_is_the_parent():
    """When the id's training part is itself a store training, that training
    is the parent: parent_run may be left out, and must name it if given."""
    sha = registered_testset()
    store.plan_run(ID, "protocol", _protocol_fields(sha))  # before that training exists
    own = "T2-iw-ewc-pre-noxi-s42"
    cfg = iw_config()
    cfg["save_dir"] = str(paths.run_dir(own) / "ckpts")
    store.plan_run(own, "training", {"config": cfg, "contract_kind": "iw-pretrain"})
    mine = str(paths.run_dir(own) / "ckpts" / "navigate_final.pt")
    _refused(ID, _fields(sha, ckpt=mine), "own training T2-iw-ewc-pre-noxi-s42")
    _refused(ID, _fields(sha, parent_run=None, ckpt=parent_checkpoint(ID)),
             "of the parent training T2-iw-ewc-pre-noxi-s42")
    v = store.validate(ID, write=False)                    # it named the native one
    assert not v.valid and any("own training" in x for x in v.problems)
    p1 = ID.replace("--p0", "--p1")
    sha1 = registered_testset(seed=1)
    store.plan_run(p1, "protocol", _fields(sha1, p1, parent_run=None, ckpt=mine))
    assert store.validate(p1, write=False).valid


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
    store.set_status(rid, "failed", reason="node failure")
    m = store.plan_run(rid, "smoke", {"config": {"lr": 1}})
    assert m["status"] == "planned"
    assert [h["status"] for h in m["history"]] == ["planned", "running", "failed", "planned"]
    store.set_status(rid, "running", job="2")
    store.set_status(rid, "complete", env_steps=5)
    with pytest.raises(store.StoreError, match="exists as complete"):
        store.plan_run(rid, "smoke", {"config": {"lr": 1}})


def test_a_rerun_keeps_its_code():
    rid = "smoke--T2-iw-pre-noxi-s42"
    store.plan_run(rid, "smoke", {"config": {}, "code": {"sha": "aaa", "snapshot": "s"}})
    store.set_status(rid, "killed", reason="preempted")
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
    """Stands in for subprocess.run(["squeue", ...]): each call takes the next
    answer, a (returncode, stdout, stderr) triple or an exception to raise."""

    def __init__(self, *answers):
        self.answers, self.calls = list(answers), 0

    def __call__(self, cmd, **kw):
        import subprocess
        assert cmd[:2] == ["squeue", "-h"] and cmd[-2:] == ["-o", "%T"]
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
        monkeypatch.setattr(store.subprocess, "run", _Squeue((0, f"{state}\n", "")))
        assert store._slurm_job_alive("111") is False, state
    for state in LIVE:
        monkeypatch.setattr(store.subprocess, "run", _Squeue((0, f"{state}\n", "")))
        assert store._slurm_job_alive("111") is True, state
    for answer in ((0, "", ""),
                   (1, "", "slurm_load_jobs error: Invalid job id specified\n")):
        monkeypatch.setattr(store.subprocess, "run", _Squeue(answer))
        assert store._slurm_job_alive("111") is False, answer
    # squeue fails once, then answers: asked twice.
    sq = _Squeue(subprocess.TimeoutExpired("squeue", 30), (0, "RUNNING\n", ""))
    monkeypatch.setattr(store.subprocess, "run", sq)
    assert store._slurm_job_alive("111") is True and sq.calls == 2
    # squeue fails twice: it cannot tell.
    sq = _Squeue((1, "", "slurm_load_jobs error: Socket timed out\n"), OSError("no squeue"))
    monkeypatch.setattr(store.subprocess, "run", sq)
    assert store._slurm_job_alive("111") is None and sq.calls == 2
    assert store._slurm_job_alive(None) is None


def test_a_quick_resubmission_after_the_job_ended_starts(monkeypatch):
    """The watchdog's cancel-and-resubmit: the old job's heartbeat says
    running a minute ago, and squeue still lists the job as CANCELLED."""
    import time
    contract.install()
    rid = "smoke--T0-toy-noxi-s7"
    store.plan_run(rid, "smoke", {"config": {"anything": 1}})
    d = store.run_path(rid)
    store.set_status(rid, "running", job="111")
    store.atomic_write_json(d / store.HEARTBEAT, {
        "unix": time.time() - 60, "every_s": 120.0, "state": "running", "job": "111"})
    monkeypatch.setenv("SLURM_JOB_ID", "222")
    for state, busy in (("RUNNING", True), ("CANCELLED", False)):
        monkeypatch.setattr(store.subprocess, "run", _Squeue((0, state + "\n", "")))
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
    assert "writable" in text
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
    store.set_status(rid2, "failed", reason="out of memory")
    assert store.validate(rid2).valid                  # its record is consistent
    assert store.read_manifest(rid2)["validation"]["verdict"] == "valid"


def test_validator_checks_contract_runs_against_the_contract():
    sha = registered_testset()
    rid = "T2-iw-ewc-pre-noxi-s42@final--10x100--p0"
    cfg = protocol_config("iw", iw_config(), sha, parent_run=pretraining_id(rid))
    store.plan_run(rid, "protocol", {"config": cfg, "testset_hash": sha, "final": True,
                                     "contract_kind": "iw-protocol",
                                     "parent_checkpoint": parent_checkpoint(rid)})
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
    store.set_status(rid2, "killed", reason="preempted")
    store.validate(rid2)
    # Each protocol run planned its pretraining (T2-iw-pre-noxi-s42, -xi-s42).
    bad = paths.run_dir("T9-broken-noxi-s1")
    bad.mkdir(parents=True)
    (bad / "manifest.json").write_text("{not json")
    assert cli.main(["index"]) == 0
    df = results.runs()
    assert len(df) == 5
    assert set(df["status"]) == {"complete", "killed", "planned", "unreadable"}
    assert df.set_index("run_id").loc[rid2, "reason"] == "preempted"
    assert results.runs(kind="protocol", arm="xi")["run_id"].tolist() == [rid2]
    assert results.runs(schedule=10, n_arenas=10, valid=True)["run_id"].tolist() == [rid, rid2]
    assert set(df["model"].dropna()) == {"iw"}
    assert results.runs(seed=[42], status="complete")["run_id"].tolist() == [rid]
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
