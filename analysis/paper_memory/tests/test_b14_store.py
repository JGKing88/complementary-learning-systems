"""B14: in-context protocol runs through the store, and the k10pass records (CPU).

The parent trainings are store trainings that recorded a checkpoint: a
stand-in file under a paper id (the contract-passing ictx configs of
``fixtures_b4b5``, run with a small model), or a real small ictx checkpoint
under a smoke id, which ``ictx_run`` loads itself.
"""
from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from analysis.paper_memory import contract, paths, score, store
from analysis.paper_memory import incontext_adapter as IC
from analysis.paper_memory import protocol as P
from analysis.paper_memory.tests import b14_store_proposal
from analysis.paper_memory.tests.fake_agenthash import fake_specs
from analysis.paper_memory.tests.fixtures_b4b5 import (  # noqa: F401 (fixture)
    make_parent, mint_fake_testset, repo_contract)
from analysis.paper_memory.tests.test_b14_incontext import (
    EMBED, raw_config, small_cfg, small_model, stub_xi)

CLEAN = {"sha": "0123456789abcdef", "snapshot": "/snapshots/x", "dirty": False}
TRAINING = "T4-ictx-gru512-xi-s42"
K10 = f"{TRAINING}@final--10xk10pass--p0"


def _registered_fake_set(n: int = 10):
    specs = fake_specs(n)
    body = json.dumps({"stream": 42, "kind": "test", "protocol_seed": 0, "n": n,
                       "arenas": [s.to_json() for s in specs]})
    contract.install()
    mint_fake_testset(42, "test", 0, 30, body=body)
    contract.register_testsets(42)
    return specs


def _parent(tid: str = TRAINING, label: str = "final", kind: str | None = "ictx-train",
            status: str = "complete") -> str:
    arm = store.parse_run_id(tid).arm
    return make_parent(tid, label, status=status, kind=kind,
                       cfg=raw_config(arm, kind or "ictx-train"))


def _stand_in(tid: str, ckpt: str, kind: str = "ictx-train") -> IC.InContextModel:
    arm = store.parse_run_id(tid).arm
    return small_model(arm, kind, raw=store.read_manifest(tid)["config"], checkpoint=ckpt)


def _args(n: int = 10, episodes=10, stream: int = 42, **kw):
    return dict(stream=stream, protocol_seed=0, n_arenas=n, episodes=episodes,
                driver_args=["--device", "cpu"], **kw)


# ---------------------------------------------------------------------------
# Paper runs
# ---------------------------------------------------------------------------

@pytest.mark.usefixtures("repo_contract")
def test_a_paper_run_end_to_end_from_the_launchers_plan(monkeypatch):
    """plan_fields (as the launcher calls it), plan_run, ictx_run (plans
    again, checks the model and adapter against the plan, contract kind
    ictx-protocol), validate and score."""
    specs = _registered_fake_set()
    ckpt = _parent()
    rid = f"{TRAINING}@final--10x10--p0"
    fields = IC.plan_fields(rid, **_args())
    assert fields["contract_kind"] == "ictx-protocol" and fields["model"] == "ictx"
    cfg = fields["config"]
    assert cfg["carry_state"] is True and cfg["blockend_from_state_copies"] is True
    assert cfg["train_kind"] == "ictx-train" and cfg["learner"] == "none"
    assert cfg["adapter"]["name"] == "incontext"
    assert "encoded_state" in cfg["adapter"]["inputs"]
    planned = store.plan_run(rid, "protocol", fields)
    monkeypatch.setattr(P, "_git_code", lambda: dict(CLEAN))
    m = IC.ictx_run(rid, model=_stand_in(TRAINING, ckpt), xi=stub_xi(specs), **_args())
    assert m["status"] == "complete" and m["config_hash"] == planned["config_hash"]
    rec = json.loads((paths.run_dir(rid) / "adapter.json").read_text())
    assert rec["adapter"]["name"] == "incontext" and rec["record"]["checkpoint"] == ckpt
    v = store.validate(rid)
    assert v.valid, v.problems
    assert {"P", "ACC", "forgetting"} <= set(score.score(rid))


@pytest.mark.usefixtures("repo_contract")
def test_a_step_target_checkpoint_and_the_ppo_arm_plan():
    """A run at a step target reads the file the parent recorded for it (a
    running parent may give one), and the PPO arm plans under ictx-protocol
    with its own training kind."""
    _registered_fake_set()
    ckpt = _parent(label="16M", status="running")
    assert ckpt.endswith("navigate_s16M.pt")
    f = IC.plan_fields(f"{TRAINING}@16M--10x100--p0", **_args(episodes=100))
    assert f["parent_checkpoint"] == ckpt and f["config"]["checkpoint"] == ckpt
    tid = "T4-ictx-gru512-ppo-noxi-s42"
    _parent(tid, kind="ictx-ppo-train")
    f = IC.plan_fields(f"{tid}@final--10x200--p0", **_args(episodes=200))
    assert f["config"]["train_kind"] == "ictx-ppo-train"
    assert "encoded_state" not in f["config"]["adapter"]["inputs"]
    contract.check("ictx-protocol", "noxi", f["config"], run_model="ictx")


@pytest.mark.usefixtures("repo_contract")
def test_the_run_id_and_the_parent_must_fit():
    _registered_fake_set()
    _parent()
    with pytest.raises(P.ProtocolError, match="schedule 50"):
        IC.plan_fields(f"{TRAINING}@final--10x10--p0", **_args(episodes=50))
    with pytest.raises(P.ProtocolError, match="not 'iw'"):
        IC.plan_fields("T2-iw-ewc-pre-xi-s42@final--10x10--p0", **_args())
    with pytest.raises(P.ProtocolError, match="not this driver's flags"):
        IC.plan_fields(f"{TRAINING}@final--10x10--p0",
                       **{**_args(), "driver_args": ["--grid-config", "c00"]})
    with pytest.raises(P.ProtocolError, match="neither a positive number"):
        IC.parse_episodes("k5pass")
    assert IC.parse_episodes("200") == 200 and IC.parse_episodes("k10pass") == "k10pass"


@pytest.mark.usefixtures("repo_contract")
def test_a_parent_of_a_kind_the_protocol_does_not_test_is_refused():
    """The decode pretraining (ictx-decode-pretrain) is an ictx training,
    but not one of ictx-protocol's train kinds."""
    from analysis.paper_memory.tests.fixtures_b4b5 import DPRE_ID, make_dpre

    _registered_fake_set()
    make_dpre()
    with pytest.raises(P.ProtocolError, match="trained under 'ictx-decode-pretrain'"):
        IC.plan_fields(f"{DPRE_ID}@final--10x10--p0", **_args())


# ---------------------------------------------------------------------------
# Loading the recorded file; parent_changed; cause-tagged ends
# ---------------------------------------------------------------------------

def smoke_parent(tid: str, cfg, seed: int = 0, embed: int = 0) -> str:
    """A smoke training that recorded a real small ictx checkpoint."""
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


def _rewrite_parent(parent: str, f: str, seed: int) -> str:
    """The parent's file written again and its new bytes recorded (B11's
    probe). Returns the new sha256."""
    from hopfield_nav.evaluation.checkpoint_io import load_agent

    d = paths.run_dir(parent)
    for p in (d, d / "ckpts", Path(f)):
        os.chmod(p, os.stat(p).st_mode | 0o200)
    torch.manual_seed(seed)
    other = load_agent(small_cfg("noxi"), None, 0, torch.device("cpu"))
    torch.save({"agent_state_dict": other.state_dict(),
                "config": store.read_manifest(parent)["config"]}, f)
    old, new = None, store.file_sha256(Path(f))
    pm = store.read_manifest(parent)
    for e in pm["checkpoints"].values():
        if Path(e["path"]) == Path(f):
            old, e["sha256"] = e["sha256"], new
    assert old is not None and old != new
    store.atomic_write_json(d / store.MANIFEST, pm)
    return new


PARENT = "smoke--T4-ictx-gru16-noxi-s42"
RID = "smoke--T4-ictx-gru16-noxi-s42@final--3x2--p0"
SMOKE_ARGS = dict(pretraining=f"{PARENT}@final", stream=42, protocol_seed=0, n_arenas=3,
                  episodes=2, driver_args=["--device", "cpu"])


@pytest.mark.usefixtures("repo_contract")
@pytest.mark.parametrize("arm", ["noxi", "xi"])
def test_ictx_run_loads_the_recorded_checkpoint_file(arm):
    specs = _registered_fake_set()
    parent = f"smoke--T4-ictx-gru16-{arm}-s42"
    f = smoke_parent(parent, small_cfg(arm), embed=EMBED if arm == "xi" else 0)
    rid = f"{parent}@final--3x2--p0"
    m = IC.ictx_run(rid, xi=stub_xi(specs[:3]) if arm == "xi" else None,
                    **{**SMOKE_ARGS, "pretraining": f"{parent}@final"})
    assert m["status"] == "complete" and m["parent_checkpoint"] == f
    assert m["contract"] is None or not (m.get("contract") or {}).get("kind")
    rec = json.loads((paths.run_dir(rid) / "adapter.json").read_text())
    assert rec["record"]["checkpoint"] == f and ("xi_tables" in rec["record"]) == (arm == "xi")
    assert store.validate(rid).valid


@pytest.mark.usefixtures("repo_contract")
def test_ictx_run_refuses_xi_tables_of_another_scaffold():
    """S1: the xi tables' recorded scaffold must be the checkpoint config's;
    the run refuses before anything runs and stays as it was."""
    specs = _registered_fake_set()
    parent = "smoke--T4-ictx-gru16-xi-s42"
    smoke_parent(parent, small_cfg("xi"), embed=EMBED)
    rid = f"{parent}@final--3x2--p0"
    bad = stub_xi(specs[:3])
    bad.meta["scaffold"] = dict(bad.meta["scaffold"], lambdas=[11, 12, 14])
    with pytest.raises(P.ProtocolError, match="lambdas"):
        IC.ictx_run(rid, xi=bad, **{**SMOKE_ARGS, "pretraining": f"{parent}@final"})
    assert not (paths.run_dir(rid) / store.MANIFEST).exists()


@pytest.mark.parametrize("planned_first", [True, False])
@pytest.mark.usefixtures("repo_contract")
def test_a_parent_written_again_after_the_load_ends_the_run_parent_changed(
        monkeypatch, planned_first):
    """Planned by the launcher first: the plan holds the old sha256, so
    ictx_run ends the run failed (parent_changed) before it starts. Not yet
    planned: execute's loaded_sha256 check ends it the same way. No episode
    runs either way."""
    _registered_fake_set()
    f = smoke_parent(PARENT, small_cfg("noxi"))
    if planned_first:
        store.plan_run(RID, "smoke", IC.plan_fields(RID, **SMOKE_ARGS))
    model = IC.InContextModel.load(f, device="cpu")
    new = _rewrite_parent(PARENT, f, 99)
    if planned_first:
        with pytest.raises(store.ParentChanged, match="written again after the plan"):
            IC.ictx_run(RID, model=model, **SMOKE_ARGS)
    else:
        with pytest.raises(P.ParentChanged, match="written again after the load"):
            IC.ictx_run(RID, model=model, **SMOKE_ARGS)
    m = store.read_manifest(RID)
    assert m["status"] == "failed" and store.end_cause(m) == "parent_changed"
    if not planned_first:
        assert m["parent_checkpoint_sha256"] == new != model.checkpoint_sha256
    assert not (paths.run_dir(RID) / store.BLOCKEND).exists()


@pytest.mark.usefixtures("repo_contract")
def test_a_fingerprint_failure_ends_the_run_failed_with_its_cause(monkeypatch):
    _registered_fake_set()
    smoke_parent(PARENT, small_cfg("noxi"))
    real = IC.InContextAdapter.end_eval_batch

    def carries(self, results):
        self.h = self._batch["h"][:, :1].clone()      # an evaluation row's state kept
        real(self, results)
    monkeypatch.setattr(IC.InContextAdapter, "end_eval_batch", carries)
    with pytest.raises(P.FingerprintChanged):
        IC.ictx_run(RID, **SMOKE_ARGS)
    m = store.read_manifest(RID)
    assert m["status"] == "failed" and "FingerprintChanged" in m["reason"]
    assert store.end_cause(m) == "refused"


@pytest.mark.usefixtures("repo_contract")
def test_the_adapter_is_checked_against_the_stores_planned_config():
    _registered_fake_set()
    smoke_parent(PARENT, small_cfg("noxi"))
    fields = IC.plan_fields(RID, **SMOKE_ARGS)
    fields["config"]["adapter"]["state"] = "another state rule"
    store.plan_run(RID, "smoke", fields)
    with pytest.raises(P.ProtocolError, match="the config planned"):
        IC.ictx_run(RID, **SMOKE_ARGS)
    assert store.read_manifest(RID)["status"] == "planned"


# ---------------------------------------------------------------------------
# k10pass through the store
# ---------------------------------------------------------------------------

def _k10pass_run(monkeypatch, specs):
    ckpt = _parent()
    fields = IC.plan_fields(K10, **_args(episodes="k10pass"))
    cfg = fields["config"]
    assert cfg["schedule"] == "k10pass" and cfg["trials_per_new_arena"] == 10
    assert cfg["pass_over_earlier"] is True and cfg["trial_rule"] == P.K10PASS_TRIAL_RULE
    assert cfg["blockend_update_rule"] == P.K10PASS_BLOCKEND_RULE
    contract.check("ictx-protocol", "xi", cfg, run_model="ictx")
    store.plan_run(K10, "protocol", fields)
    monkeypatch.setattr(P, "_git_code", lambda: dict(CLEAN))
    return IC.ictx_run(K10, model=_stand_in(TRAINING, ckpt), xi=stub_xi(specs),
                       **_args(episodes="k10pass"))


@pytest.mark.usefixtures("repo_contract")
def test_a_k10pass_paper_run_completes_validates_and_scores_with_the_store_change(
        monkeypatch):
    b14_store_proposal.install(monkeypatch)
    specs = _registered_fake_set()
    m = _k10pass_run(monkeypatch, specs)
    assert m["status"] == "complete"
    pu = store.load_record(K10, store.PER_UPDATE)
    assert pu["block"].shape == (145,)
    assert np.bincount(pu["block"]).tolist() == [10 + k for k in range(10)]
    v = store.validate(K10)
    assert v.valid, v.problems
    assert {"P", "ACC"} <= set(score.score(K10))
    hb = json.loads((paths.run_dir(K10) / "heartbeat.json").read_text())
    assert hb["update"] == 145
    # the plan's guard checked the record the run then wrote
    fields = store.read_manifest(K10)
    assert P.k10pass_store_problems(fields) == []
    assert np.array_equal(pu["block"], [b for b, _ in P.k10pass_trials(10)])


@pytest.mark.xfail(not b14_store_proposal.applied(), strict=True, raises=store.StoreError,
                   reason="store.py refuses a k10pass per_update record until B4/B5 "
                          "apply tests/b14_store_proposal.CHANGES")
@pytest.mark.usefixtures("repo_contract")
def test_a_k10pass_run_on_the_store_as_it_is(monkeypatch):
    """With the plan's guard turned off, the run reaches its end and the store
    refuses the record it writes, which is the failure the guard prevents."""
    monkeypatch.setattr(P, "k10pass_store_problems", lambda fields: [])
    specs = _registered_fake_set()
    _k10pass_run(monkeypatch, specs)


@pytest.mark.skipif(b14_store_proposal.applied(), reason="store.py holds the k10pass change")
@pytest.mark.usefixtures("repo_contract")
def test_the_store_as_it_is_refuses_a_k10pass_plan_before_any_gpu_time(monkeypatch):
    """G1: plan_fields, and so ictx_run before it loads a model, refuses k10pass
    on the store as it is, naming the store's own complaint."""
    specs = _registered_fake_set()
    _parent()
    with pytest.raises(P.ProtocolError, match="(?s)refuses the per_update record.*eval_steps"):
        IC.plan_fields(K10, **_args(episodes="k10pass"))
    loads = []
    monkeypatch.setattr(IC.InContextModel, "load", classmethod(
        lambda cls, *a, **k: loads.append(a) or pytest.fail("loaded a model")))
    with pytest.raises(P.ProtocolError, match="refuses the per_update record"):
        IC.ictx_run(K10, xi=stub_xi(specs), **_args(episodes="k10pass"))
    assert loads == [] and not (paths.run_dir(K10) / store.MANIFEST).exists()
    b14_store_proposal.install(monkeypatch)
    assert IC.plan_fields(K10, **_args(episodes="k10pass"))["schedule"] == "k10pass"


@pytest.mark.usefixtures("repo_contract")
def test_the_k10pass_guard_refuses_whatever_the_store_refuses(monkeypatch):
    """G1, independent of which store change B4/B5 land: the plan refuses k10pass
    exactly when the store refuses the record, and leaves numbered schedules alone."""
    _registered_fake_set()
    _parent()
    seen = []

    def refuse(name, arrays, **dims):
        seen.append((name, arrays["block"].shape, dims.get("K")))
        return ["per_update: a complaint"]
    monkeypatch.setattr(store, "record_problems", refuse)
    with pytest.raises(P.ProtocolError, match="a complaint"):
        IC.plan_fields(K10, **_args(episodes="k10pass"))
    assert seen == [(store.PER_UPDATE, (145,), 10)]
    seen.clear()
    IC.plan_fields(f"{TRAINING}@final--10x10--p0", **_args(episodes=10))
    assert seen == []
    monkeypatch.setattr(store, "record_problems", lambda name, arrays, **dims: [])
    assert IC.plan_fields(K10, **_args(episodes="k10pass"))["schedule"] == "k10pass"


@pytest.mark.usefixtures("repo_contract")
def test_the_store_change_checks_k10pass_records_and_leaves_numbered_ones_alone(
        monkeypatch):
    b14_store_proposal.install(monkeypatch)
    m = {"n_arenas": 3, "schedule": "k10pass", "config": {"trials_per_new_arena": 10}}
    dims = store.record_dims(m)
    assert dims["T"] == 33 and dims["per_update_eval"] is False
    assert dims["block_sizes"] == [10, 11, 12]
    rec = store.empty_record(store.PER_UPDATE, 3, T=33)
    rec["block"][:] = [0] * 10 + [1] * 11 + [2] * 12
    assert store.record_problems(store.PER_UPDATE, rec, **dims) == []
    bad = {k: v.copy() for k, v in rec.items()}
    bad["eval_steps"][5, 0] = 3
    assert any("eval_steps must hold -1" in p
               for p in store.record_problems(store.PER_UPDATE, bad, **dims))
    bad = {k: v.copy() for k, v in rec.items()}
    bad["block"][:] = [0] * 11 + [1] * 10 + [2] * 12
    assert any("blocks must hold" in p
               for p in store.record_problems(store.PER_UPDATE, bad, **dims))
    # a numbered schedule: the same checks as before the change
    m2 = {"n_arenas": 2, "schedule": 2, "config": {}}
    d2 = store.record_dims(m2)
    assert d2["per_update_eval"] is True and d2["block_sizes"] is None and d2["T"] == 4
    rec2 = store.empty_record(store.PER_UPDATE, 2, T=4)
    rec2["block"][:] = [0, 0, 1, 1]
    rec2["eval_steps"][:, 0] = 5
    rec2["eval_path_len"][:, 0] = 1.0
    rec2["eval_optimal_len"][:, 0] = 1.0
    rec2["eval_start_cell"][:, 0] = 1
    rec2["eval_steps"][2:, 1] = 5
    rec2["eval_path_len"][2:, 1] = 1.0
    rec2["eval_optimal_len"][2:, 1] = 1.0
    rec2["eval_start_cell"][2:, 1] = 1
    assert store.record_problems(store.PER_UPDATE, rec2, **d2) == []
    rec2["eval_steps"][3, 1] = -1
    assert store.record_problems(store.PER_UPDATE, rec2, **d2) != []


def test_the_store_proposal_still_applies_to_store_py():
    """CHANGES still finds the text it edits (or store.py holds it already)."""
    assert b14_store_proposal.applied() or b14_store_proposal.proposed_source()


def test_the_launcher_knows_the_ictx_driver():
    from analysis.paper_memory import launcher
    d = launcher.DRIVERS["ictx"]
    assert d.module == "analysis.paper_memory.incontext_adapter" and d.models == ("ictx",)
    assert callable(getattr(IC, launcher.PLAN_FUNCTION))


def test_the_launcher_sends_ictx_runs_to_the_ictx_driver_by_default():
    """S9: DEFAULT_DRIVER names ictx, so a tranche need not say driver: ictx."""
    from analysis.paper_memory import launcher
    assert launcher.DEFAULT_DRIVER["ictx"] == "ictx"
    specs = launcher.expand({"tranche": "t", "profile": "worker", "runs": [
        {"pretraining": f"{TRAINING}@final", "schedules": ["k10pass", 10], "n_arenas": 10,
         "protocol_seeds": [0]}]})
    assert [(s.run_id, s.driver, s.module, s.episodes) for s in specs] == [
        (K10, "ictx", "analysis.paper_memory.incontext_adapter", "k10pass"),
        (f"{TRAINING}@final--10x10--p0", "ictx", "analysis.paper_memory.incontext_adapter",
         10)]


@pytest.mark.usefixtures("repo_contract")
def test_an_ictx_run_with_a_method_token_is_refused():
    """The store lets T4-ictx-ewc-gru512 read T4-ictx-gru512 (a method test's
    naming rule); the in-context agent has no method, so its driver refuses."""
    _registered_fake_set()
    _parent()
    rid = "T4-ictx-ewc-gru512-xi-s42@final--10x10--p0"
    with pytest.raises(P.ProtocolError, match="takes no method"):
        IC.plan_fields(rid, pretraining=f"{TRAINING}@final", **_args())
    assert IC.plan_fields(f"{TRAINING}@final--10x10--p0", **_args())["schedule"] == 10
