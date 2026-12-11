"""Shared pieces for the contract (B4) and results-store (B5) tests."""
from __future__ import annotations

import copy
import functools
import json
import shutil
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from analysis.paper_memory import contract, paths, store

DATA = Path(__file__).resolve().parent / "data"
STEP_TARGETS = [1_000_000, 2_000_000, 4_000_000, 8_000_000, 16_000_000,
                32_000_000, 64_000_000, 128_000_000, 160_000_000]


@pytest.fixture
def repo_contract(tmp_path, monkeypatch):
    """A copy of the tree's contract directory, so registering test sets never
    writes the real git copy of the registry.

    The copy's registry starts empty. Git's copy holds the real store's sets
    (streams 42 to 44), and a test that mints its own sets for those streams
    would otherwise be refused as changing a registered set."""
    d = tmp_path / "contract_repo"
    shutil.copytree(contract.HERE, d)
    monkeypatch.setattr(contract, "HERE", d)
    monkeypatch.setattr(contract, "CONTRACT_PATH", d / contract.CONTRACT_NAME)
    contract.repo_registry_path().write_text(
        json.dumps({"version": contract.VERSION, "entries": []}, indent=2) + "\n")
    return d


def agenthash_config() -> dict:
    """Agent-HaSH's own config: run.json's `config` for seed 42."""
    return json.loads((DATA / "agenthash_s42_config.json").read_text())


def stream_file(seed: int = 42) -> str:
    """The temporary store's stream file for ``seed``: the path the contract
    and the store require of a training's arena_stream."""
    return str(contract.stream_path(seed))


def train_config(model: str = "iw", arm: str = "noxi") -> dict:
    """A training config that passes the contract for ``model`` and ``arm``.

    Agent-HaSH's config with the memory off, plus the fields later builds add:
    B2's arena_stream and B13's ckpt_step_targets and stop_at_last_step_target
    at the top level, B13's encoded_state_unit_var in the agent block. The
    in-context agent gets its three-layer GRU at width 512 and B13's
    lifetime_order "stream". grid-aided uses what it is allowed (the
    auxiliary losses and the grid code). xi-aided is an aided lifetimes
    config (contract kind ictx-aided-train): the displacement loss at 2.0, the
    goal loss off, Adam at lr 3e-4 (ppo.lr, round 12 item 7b), and the
    stand-in decode pretraining file ``dpre_file()`` by path and sha256; a
    store test that ties it to a real pretraining overrides those two fields
    (``aided_parent``). The PPO arm's kinds take ``ppo_config``."""
    cfg = copy.deepcopy(agenthash_config())
    ag = cfg["agent"]
    xi = arm in ("xi", "xi-aided")
    ag.update(memory_backend="none", input_hopfield_signal=False,
              input_hopfield_multistep=[], input_encoded_state=xi)
    if xi:
        ag["encoded_state_unit_var"] = True
    if model == "ictx":
        ag.update(rnn_cell="gru", num_rnn_layers=3, hidden_size=512)
        cfg["lifetime_order"] = "stream"            # B13's field; frozen for ictx
    if arm == "grid-aided":
        ag.update(aux_goal_weight=1.0, aux_disp_weight=1.0, input_grid_code=True)
    if arm == "grid":
        # B23: the grid code the encoder reads, at unit variance, no xi.
        ag.update(input_grid_code=True, grid_code_unit_var=True, grid_code_dim=434,
                  grid_lambdas=[11, 12, 13])
    if arm == "xi-aided":
        ag.update(aux_goal_weight=0.0, aux_disp_weight=2.0)
        cfg["ppo"]["lr"] = 3e-4
        f = dpre_file()
        cfg.update(decode_pretrain_steps=0, decode_pretrain_parent=str(f),
                   decode_pretrain_parent_sha256=contract.file_sha256(f))
    cfg["arena_stream"] = stream_file(42)
    cfg["ckpt_step_targets"] = list(STEP_TARGETS)
    cfg["stop_at_last_step_target"] = True
    return cfg


def iw_config(arm: str = "noxi") -> dict:
    return train_config("iw", arm)


PPO_SCHEDULE = "lifetime:20000,envs=10,k=10"
TUNING_BUDGET = 16_000_000


def ppo_config(arm: str = "noxi", tuning: bool = False) -> dict:
    """An in-context PPO arm config (ictx-ppo-train; ictx-ppo-tune with
    ``tuning``): train_config("ictx", arm) with B16's lifetimes (one lifetime
    stage, envs=10, k=10, no sup; 200-step trials; 8 rows per lifetime; the
    gate at 0.9 over 200 lifetimes from 2 arenas; advantages normalised over
    the alive steps) and, for a tuning run, the stop at 16M at the tuning
    seed 44 on its stream (the kind's contract seeds; a final run keeps
    train_config's seed 42). The PPO arm is noxi and xi only.
    stop_at_env_steps and ppo.adv_norm_real_steps are written out, so the
    fixture does not lean on TrainConfig's defaults for B16's fields."""
    cfg = train_config("ictx", arm)
    cfg.update(training_mode="ppo", schedule=PPO_SCHEDULE, steps_per_rollout=200,
               batch_envs=8, lifetime_gate=0.9, lifetime_gate_window=200,
               lifetime_gate_start=2,
               stop_at_env_steps=TUNING_BUDGET if tuning else None)
    if tuning:
        cfg.update(seed=44, arena_stream=stream_file(44))
    cfg["ppo"]["adv_norm_real_steps"] = True
    return cfg


def kind_config(kind: str, model: str, arm: str = "noxi") -> dict:
    """A config that passes training kind ``kind`` of ``model`` for ``arm``."""
    if kind in ("ictx-ppo-train", "ictx-ppo-tune"):
        return ppo_config(arm, tuning=kind == "ictx-ppo-tune")
    return train_config(model, arm)


DPRE_ID = "T4-ictx-gru512-dpre-xi-aided-s42"
AIDED_ID = "T4-ictx-gru512-xi-aided-s43"


def dpre_file() -> Path:
    """A stand-in for a decode pretraining's navigate_final.pt, outside any
    run directory of the temporary store."""
    f = paths.root() / "stand_in" / "navigate_final.pt"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"a decode pretraining's zero-update checkpoint")
    return f


def dpre_config(seed: int = 42) -> dict:
    """B15's decode pretraining (contract kind ictx-decode-pretrain): the
    aided lifetimes' own flags with the contract's recipe, at the kind's seed
    42, keeping clear of seed 43's stream, with no step targets."""
    cfg = train_config("ictx", "xi-aided")
    for k in ("decode_pretrain_parent", "decode_pretrain_parent_sha256"):
        cfg.pop(k)
    cfg.update(seed=seed, arena_stream=stream_file(seed), decode_pretrain_steps=20000,
               decode_pretrain_batch=256, decode_pretrain_seq=400,
               decode_pretrain_visit=200, decode_pretrain_lr=1e-3,
               decode_pretrain_exclude_streams=[stream_file(43)],
               ckpt_step_targets=[], stop_at_last_step_target=False)
    return cfg


DPRE_RECORD = {"steps": 20000, "batch": 256, "seq": 400, "visit": 200, "lr": 1e-3,
               "grad_clip": 1.0,
               "view_columns_zeroed": [40, 72]}


def make_dpre(tid: str = DPRE_ID, status: str = "complete", record: dict | None = None,
              body: bytes = b"decode pretraining checkpoint") -> Path:
    """The decode pretraining ``tid`` as B15's train_navigate leaves it: its
    save_dir the run's ckpts/, decode_pretrain.json there (``record``, or
    DPRE_RECORD), navigate_final.pt written and recorded, ended at 0
    environment steps. Returns navigate_final.pt."""
    t = store.parse_run_id(tid)
    ckpts = paths.run_dir(tid) / "ckpts"
    cfg = dpre_config(t.seed)
    cfg["save_dir"] = str(ckpts)
    store.plan_run(tid, "training", {"config": cfg,
                                      "contract_kind": "ictx-decode-pretrain"})
    store.set_status(tid, "running", job="100")
    ckpts.mkdir(parents=True, exist_ok=True)
    (ckpts / "decode_pretrain.json").write_text(json.dumps(
        DPRE_RECORD if record is None else record))
    f = ckpts / "navigate_final.pt"
    f.write_bytes(body)
    store.record_checkpoint(tid, f)
    if status == "complete":
        store.set_status(tid, "complete", env_steps=0)
    elif status != "running":
        store.set_status(tid, status, reason="test: an infrastructure failure",
                         cause="signal" if status == "killed" else "lost")
    return f


def aided_config(seed: int = 43, parent: Path | None = None) -> dict:
    """An aided lifetimes config (ictx-aided-train) at ``seed`` whose
    decode_pretrain_parent is ``parent`` (by default the stand-in file) by
    path and sha256."""
    cfg = train_config("ictx", "xi-aided")
    f = dpre_file() if parent is None else Path(parent)
    cfg.update(seed=seed, arena_stream=stream_file(seed), decode_pretrain_parent=str(f),
               decode_pretrain_parent_sha256=contract.file_sha256(f))
    return cfg


TRAIN_KINDS = {"iw": "iw-pretrain", "meta": "meta-train", "ictx": "ictx-train"}
K10PASS = {"trials_per_new_arena": 10, "pass_over_earlier": True, "carry_state": True,
           "blockend_from_state_copies": True}


def mint_fake_testset(stream: int = 42, kind: str = "test", seed: int = 0,
                      n: int = 30, body: str | None = None) -> Path:
    """Write a set file and its line in sha256.json, as B3's mint does."""
    d = paths.testsets_dir(stream)
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{kind}_p{seed}_n{n}.json"
    p.write_text(body if body is not None else json.dumps(
        {"stream": stream, "kind": kind, "protocol_seed": seed, "arenas": []}))
    write_sha_list(stream, {p.name: contract.file_sha256(p)})
    return p


def write_sha_list(stream: int, entries: dict) -> Path:
    """Merge ``entries`` into the stream's sha256.json."""
    f = paths.testsets_dir(stream) / "sha256.json"
    have = json.loads(f.read_text()) if f.exists() else {}
    f.write_text(json.dumps({**have, **entries}, indent=1, sort_keys=True))
    return f


def registered_testset(stream: int = 42, kind: str = "test", seed: int = 0,
                       n: int = 30) -> str:
    """Install the contract, mint and register one set; return its sha256."""
    contract.install()
    p = mint_fake_testset(stream, kind, seed, n)
    contract.register_testsets(stream)
    return contract.file_sha256(p)


def protocol_config(model: str, train_config: dict, testset_hash: str, **over) -> dict:
    c = {"goal_radius": 1.0, "sampled": True, "store_cap": 200, "eval_cap": 100,
         "blockend_episodes": 20, "ends_on_arrival": True,
         "start_cells": "testsets.start_cell", "n_arenas": 10, "schedule": 100,
         "stream": 42, "testset_hash": testset_hash, "final": True,
         "train_config": train_config}
    entry = contract.testset_entry(testset_hash)
    c["testset_file"] = str(paths.testsets_dir(entry["stream"]) / entry["file"]
                            if entry else "/nonexistent/testset.json")
    if model == "agenthash":
        c.update(oracle_store_at_goal=True, lock_store_after_goal=True)
    if model in ("iw", "meta"):
        c["learner"] = "cloning"
    if model == "iw":
        # The method token the adapter records (config_keys), which an iw
        # protocol id names; the fixtures' iw tests are ewc tests.
        c["method"] = "ewc"
    if model in TRAIN_KINDS:
        c["train_kind"] = TRAIN_KINDS[model]
    if over.get("schedule") == "k10pass":
        c.update(K10PASS)
    c.update(over)
    return c


# A 3-block record with 4 block-end episodes, small enough to score by hand
# (test_score.py). reached[k, j] for j <= k; lengths give SPL ratios of 1 on
# arena 0's own block and on one episode of block 2, 0.5 elsewhere.
REACHED = {
    (0, 0): [1, 1, 0, 1],
    (1, 0): [1, 0, 0, 1], (1, 1): [1, 1, 1, 1],
    (2, 0): [0, 0, 0, 1], (2, 1): [1, 1, 0, 0], (2, 2): [1, 1, 1, 0],
}


def synthetic_blockend() -> dict[str, np.ndarray]:
    K, E = 3, 4
    rec = store.empty_record(store.BLOCKEND, K, E)
    for (k, j), r in REACHED.items():
        rec["reached"][k, j] = np.array(r, dtype=bool)
        rec["steps"][k, j] = np.where(rec["reached"][k, j], 10, 100)
        rec["optimal_len"][k, j] = 2.0
        rec["path_len"][k, j] = 4.0
        rec["start_cell"][k, j] = [[1, 2]] * E
    rec["path_len"][0, 0] = 2.0
    rec["path_len"][2, 2, 0] = 1.0      # shorter than optimal: ratio caps at 1
    rec["arena_ids"][:] = [17, 3, 25]
    return rec


def patterned_blockend(K: int, E: int) -> dict[str, np.ndarray]:
    """A valid record of any size: a fixed pattern on and below the diagonal."""
    rec = store.empty_record(store.BLOCKEND, K, E)
    for k in range(K):
        for j in range(k + 1):
            r = (np.arange(E) + k + j) % 3 != 0
            rec["reached"][k, j] = r
            rec["steps"][k, j] = np.where(r, 10, 100)
            rec["optimal_len"][k, j] = 2.0
            rec["path_len"][k, j] = 3.0
            rec["start_cell"][k, j] = [[1, 2]] * E
    rec["arena_ids"][:] = np.arange(K) + 100
    return rec


def synthetic_per_update(K: int = 3, schedule: int = 2) -> dict[str, np.ndarray]:
    T = K * schedule
    rec = store.empty_record(store.PER_UPDATE, K, T=T)
    rec["block"][:] = np.repeat(np.arange(K), schedule)
    rec["store_reached"][:] = True
    rec["store_steps"][:] = 50
    rec["store_stored"][:] = True
    rec["store_start_cell"][:] = [3, 4]
    for t in range(T):
        b = rec["block"][t]
        rec["eval_reached"][t, :b + 1] = True
        rec["eval_steps"][t, :b + 1] = 12
        rec["eval_path_len"][t, :b + 1] = 6.0
        rec["eval_optimal_len"][t, :b + 1] = 5.0
        rec["eval_start_cell"][t, :b + 1] = [5, 6]
    return rec


def complete_protocol_run(run_id: str = "smoke--T2-iw-ewc-noxi-s42@final--3x2--p0",
                          final: bool = True) -> str:
    """A complete, non-contract protocol-shaped run with both records written:
    a smoke or regression id, since a paper protocol run needs a contract kind
    (contract_protocol_run)."""
    contract.install()
    rid = store.parse_run_id(run_id)
    store.plan_run(run_id, rid.kind, {"config": {"blockend_episodes": 4},
                                       "model": rid.model.split("-")[0],
                                       "method": "ewc", "final": final})
    store.write_record(run_id, store.BLOCKEND, synthetic_blockend())
    store.write_record(run_id, store.PER_UPDATE, synthetic_per_update())
    store.set_status(run_id, "running", job="101")
    store.set_status(run_id, "complete")
    return run_id


PAPER_RUN = "T2-iw-ewc-pre-noxi-s42@final--10x10--p0"


def pretraining_id(protocol_run: str) -> str:
    """The iw training an iw protocol run reads, named by the last token of
    its model part: ``T2-iw-ewc-pre-noxi-s42@...`` reads ``T2-iw-pre-noxi-s42``
    (the native pretraining), ``T2-iw-ewc-ahc-noxi-s42@...`` reads
    ``T2-iw-ahc-noxi-s42``."""
    rid = store.parse_run_id(protocol_run)
    name = rid.model.split("-")[-1]
    return store.training_id(rid.thread, f"iw-{name}", rid.arm, rid.seed)


def make_parent(tid: str, label: str = "final", status: str = "complete",
                kind: str | None = "iw-pretrain", cfg: dict | None = None,
                body: bytes | None = None, record: bool = True) -> str:
    """Plan the training ``tid`` under contract kind ``kind`` (its save_dir
    the run's ckpts/), move it to running, write the checkpoint file of
    ``label`` there and record its sha256 as the trainer does (unless
    ``record`` is False), move it to ``status`` and return the file's path.
    Already planned: the file is written and recorded while the training
    can still record it, and the path returned."""
    t = store.parse_run_id(tid)
    ckpts = paths.run_dir(tid) / "ckpts"
    f = ckpts / store.checkpoint_file(label, t.thread)
    if not (paths.run_dir(tid) / store.MANIFEST).exists():
        if cfg is None:
            cfg = transplant_config(t.arm) if kind == "iw-transplant" else iw_config(t.arm)
        cfg["seed"], cfg["arena_stream"] = t.seed, stream_file(t.seed)
        cfg["save_dir"] = str(ckpts)
        store.plan_run(tid, "training", {"config": cfg, **(
            {"contract_kind": kind} if kind else {})})
    if store.read_manifest(tid)["status"] == "planned":
        store.set_status(tid, "running", job="100")
    if store.read_manifest(tid)["status"] == "running":
        if not f.exists():
            ckpts.mkdir(parents=True, exist_ok=True)
            f.write_bytes(body if body is not None else f"checkpoint {tid} {label}".encode())
        if record:
            store.record_checkpoint(tid, f)
    m = store.read_manifest(tid)
    if status != m["status"]:
        if status == "complete":
            store.set_status(tid, "complete",
                             env_steps=0 if kind == "iw-transplant" else 1_000_000)
        elif status in ("failed", "killed"):
            store.set_status(tid, status, reason="test: an infrastructure failure",
                             cause="signal" if status == "killed" else "lost")
    return str(f)


def parent_checkpoint(protocol_run: str, parent: str | None = None,
                      status: str = "complete") -> str:
    """Make ``parent`` (by default the protocol run's ``pretraining_id``) an
    iw training (``make_parent``: iw-pretrain, or iw-transplant for an ahc
    parent) holding the checkpoint the protocol run's label names, and
    return that file's path."""
    rid = store.parse_run_id(protocol_run)
    tid = parent or pretraining_id(protocol_run)
    kind = "iw-transplant" if store.parse_run_id(tid).model.endswith("-ahc") else "iw-pretrain"
    return make_parent(tid, rid.checkpoint, status=status, kind=kind)


def parent_config(protocol_run: str, parent: str | None = None) -> dict:
    """The config the parent training's manifest holds: a protocol run's
    train_config."""
    return store.read_manifest(parent or pretraining_id(protocol_run))["config"]


def pretraining(protocol_run: str, parent: str | None = None) -> str:
    """The config's ``pretraining`` for ``protocol_run``, as the tranche file
    writes it: ``{training id}@{label}``."""
    rid = store.parse_run_id(protocol_run)
    return f"{parent or pretraining_id(protocol_run)}@{rid.checkpoint}"


# The second pretraining's source (contract kind iw-transplant): seed 42's
# Agent-HaSH checkpoint, which the contract pins by path and sha256.
TRANSPLANT_SOURCE = ("/orcd/pool/003/jackking/cls_runs/agent_ckpts/"
                     "navigate_embw_E4a95m2p_gseh_s42/navigate_final.pt")


def transplant_config(arm: str = "noxi") -> dict:
    """The config of B12's transplant run: the in-weights agent started from
    Agent-HaSH's controller (``warm_start_controller``) and ended before any
    update (``warm_start_only``), with no step targets."""
    cfg = iw_config(arm)
    cfg.update(warm_start_controller=TRANSPLANT_SOURCE, warm_start_only=True,
               ckpt_step_targets=[], stop_at_last_step_target=False)
    return cfg


def contract_protocol_run(run_id: str = PAPER_RUN, complete: bool = True) -> str:
    """A paper iw protocol run under contract kind iw-protocol: the id's arena
    count and schedule, 20 block-end episodes, on the registered set the id
    names (a test set, or a tuning set, final False, for protocol seeds from
    9001)."""
    rid = store.parse_run_id(run_id)
    final = rid.protocol_seed < 9001
    sha = (registered_testset(stream=rid.seed, seed=rid.protocol_seed) if final else
           registered_testset(stream=rid.seed, kind="tune", seed=rid.protocol_seed, n=10))
    ckpt = parent_checkpoint(run_id)
    cfg = protocol_config("iw", parent_config(run_id), sha, n_arenas=rid.n_arenas,
                          schedule=rid.schedule, final=final, stream=rid.seed,
                          pretraining=pretraining(run_id),
                          **({"grid_point": int(rid.grid)} if rid.grid else {}))
    store.plan_run(run_id, "protocol", {"config": cfg, "testset_hash": sha,
                                         "final": final, "method": "ewc",
                                         "contract_kind": "iw-protocol",
                                         "parent_checkpoint": ckpt})
    if complete:
        store.write_record(run_id, store.BLOCKEND, patterned_blockend(rid.n_arenas, 20))
        store.write_record(run_id, store.PER_UPDATE,
                           synthetic_per_update(rid.n_arenas, rid.schedule))
        store.set_status(run_id, "running", job="102")
        store.set_status(run_id, "complete")
    return run_id


# ---------------------------------------------------------------------------
# Top-level keys of protocol and probe configs (round 19 nit 6, round 20)
# ---------------------------------------------------------------------------

# The top-level keys of protocol and probe configs that protocol_config does
# not give on its fig3 path: the k10pass schedule's keys (protocol_config),
# the adapters' config_keys (describe_model in agenthash_adapter,
# incontext_adapter and inweights_adapter), the in-context probe's own keys
# (ictx_probe.probe_run) and a pooled probe's (ictx_probe.pool_run). The
# tests that build real configs check their keys against this set
# (assert_config_keys_listed), so a key a later build adds fails a test
# until it is listed here.
OTHER_PROTOCOL_AND_PROBE_KEYS = frozenset({
    "trials_per_new_arena", "pass_over_earlier", "trial_rule",
    "oracle_store_at_goal", "lock_store_after_goal", "oracle_lock_store_not_at_goal",
    "carry_state", "blockend_from_state_copies",
    "learner", "method", "grid_point", "arm", "learner_config",
    "probe", "probe_version", "design", "protocol_seeds", "lifetimes_per_set",
    "train_lifetimes", "n_permutations", "primary", "testset_hashes", "weights_sha256",
    "pooled", "parts"})


@functools.lru_cache(maxsize=1)
def protocol_and_probe_keys() -> frozenset[str]:
    """The top-level keys a protocol or probe config can have: the real
    protocol_config's (its fig3 path, which needs no test set) and
    OTHER_PROTOCOL_AND_PROBE_KEYS. set_numerics is replaced by its keys for
    the build, so calling this changes no torch flag. test_store.py refuses
    to register an added config field whose first part is one of these."""
    from analysis.paper_memory import protocol as P

    with mock.patch.object(P, "set_numerics", lambda: dict.fromkeys(P.NUMERICS_KEYS)):
        cfg = P.protocol_config(stream=42, protocol_seed=0, n_arenas=2, schedule=3,
                                train_config={}, checkpoint="x", adapter={},
                                checkpoint_sha256="0" * 64, regression="fig3")
    return frozenset(cfg) | OTHER_PROTOCOL_AND_PROBE_KEYS


def assert_config_keys_listed(config) -> None:
    """Fail when a protocol or probe config a test built has a top-level key
    that protocol_and_probe_keys() lacks (round 20: ictx_probe's pool added
    ``pooled`` and ``parts`` unlisted)."""
    missing = sorted(set(config) - protocol_and_probe_keys())
    assert not missing, (
        f"the built config has top-level keys {missing} that "
        "OTHER_PROTOCOL_AND_PROBE_KEYS in fixtures_b4b5.py lacks; list them there, so "
        "test_store.py refuses to register an added config field by that name")
