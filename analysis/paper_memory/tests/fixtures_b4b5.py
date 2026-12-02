"""Shared pieces for the contract (B4) and results-store (B5) tests."""
from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from analysis.paper_memory import contract, paths, store

DATA = Path(__file__).resolve().parent / "data"
STEP_TARGETS = [1_000_000, 2_000_000, 4_000_000, 8_000_000, 16_000_000,
                32_000_000, 64_000_000, 128_000_000, 160_000_000]


@pytest.fixture
def repo_contract(tmp_path, monkeypatch):
    """A copy of the tree's contract directory, so registering test sets never
    writes the real git copy of the registry."""
    d = tmp_path / "contract_repo"
    shutil.copytree(contract.HERE, d)
    monkeypatch.setattr(contract, "HERE", d)
    monkeypatch.setattr(contract, "CONTRACT_PATH", d / contract.CONTRACT_NAME)
    return d


def agenthash_config() -> dict:
    """Agent-HaSH's own config: run.json's `config` for seed 42."""
    return json.loads((DATA / "agenthash_s42_config.json").read_text())


def iw_config(arm: str = "noxi") -> dict:
    """Agent-HaSH's config with the memory off, as the in-weights agent's
    trainer would have it, plus B13's two fields at the top level."""
    cfg = copy.deepcopy(agenthash_config())
    ag = cfg["agent"]
    ag.update(memory_backend="none", input_hopfield_signal=False,
              input_hopfield_multistep=[], input_encoded_state=(arm == "xi"))
    if arm == "xi":
        cfg["encoded_state_unit_var"] = True
    cfg["ckpt_step_targets"] = list(STEP_TARGETS)
    return cfg


def mint_fake_testset(stream: int = 42, kind: str = "test", seed: int = 0,
                      n: int = 30, body: str | None = None) -> Path:
    d = paths.testsets_dir(stream)
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{kind}_p{seed}_n{n}.json"
    p.write_text(body if body is not None else json.dumps(
        {"stream": stream, "kind": kind, "protocol_seed": seed, "arenas": []}))
    return p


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
    if model == "agenthash":
        c.update(oracle_store_at_goal=True, lock_store_after_goal=True)
    if model in ("iw", "meta"):
        c["learner"] = "cloning"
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


def complete_protocol_run(run_id: str = "T2-iw-ewc-noxi-s42@final--3x2--p0") -> str:
    """A complete, non-contract protocol run with both records written."""
    contract.install()
    store.plan_run(run_id, "protocol", {"config": {"blockend_episodes": 4},
                                         "model": "iw", "method": "ewc"})
    store.write_record(run_id, store.BLOCKEND, synthetic_blockend())
    store.write_record(run_id, store.PER_UPDATE, synthetic_per_update())
    store.set_status(run_id, "running", job="101")
    store.set_status(run_id, "complete")
    return run_id
