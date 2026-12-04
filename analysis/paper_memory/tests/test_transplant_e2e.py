"""B4/B5 round 7 item 1: the transplant run end to end through the store.

``train_navigate --warm_start_only --pm_run_dir`` on a planned
``T2-iw-ahc-{noxi,xi}-s42`` in a temporary store, from Agent-HaSH's real s42
checkpoint (read only), ends complete at 0 environment steps and valid, and
an iw protocol run of it plans against its navigate_final.pt.

The trainer builds the real scaffold (about 5 GB) in both arms, so these run
on a GPU node in an sbatch job, never on the login node; without CUDA they
are skipped.
"""
from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import pytest
import torch

from analysis.paper_memory import contract, paths, store
from analysis.paper_memory.tests.fixtures_b4b5 import (  # noqa: F401 (fixture)
    TRANSPLANT_SOURCE, protocol_config, registered_testset, repo_contract,
)
from hopfield_nav.tests.golden_task_run import REPO_ROOT

pytestmark = [
    pytest.mark.usefixtures("repo_contract"), pytest.mark.slow,
    pytest.mark.skipif(not torch.cuda.is_available(),
                       reason="builds the real 5 GB scaffold: run on a GPU node (sbatch)"),
]

SOURCE_DIR = Path(TRANSPLANT_SOURCE).parent
SOURCE_SHA = "dca67d2d189d9a7a4ca2548e7d080c4dfff126ed67e41f8025004efd89ec398e"
# Agent-HaSH's memory inputs, which the transplant removes; its interleave
# schedule, which an agent without memory may not run; and the run's own
# outputs and logging, which the transplant run names for itself.
DROP_FLAGS = {"--input_hopfield_signal": 0, "--input_hopfield_multistep": 1,
              "--schedule": 1, "--save_dir": 1, "--wandb_project": 1, "--use_wandb": 0}
# B9's in-weights schedule and teacher settings. --warm_start_only ends the run
# before its first update, so these only have to be settings an in-weights
# agent may run (train_navigate's preflight).
IW_FLAGS = ["--schedule", "lifetime:1000,envs=1,k=1,sup=1,beta=0",
            "--lifetime_order", "stream", "--teacher_mode", "goal",
            "--label_speed_frac", "0.9", "--sup_value_targets", "ppo"]


@pytest.fixture(autouse=True)
def _writable_tmp(pm_root):
    yield
    for dirpath, _dirs, _files in os.walk(pm_root):
        os.chmod(dirpath, os.stat(dirpath).st_mode | stat.S_IWUSR)


def _transplant_argv(run_dir: Path, xi: bool) -> list[str]:
    """s42's own command line (run.json), with its memory inputs off, the
    store's stream file for seed 42, and the transplant flags."""
    src = json.loads((SOURCE_DIR / "run.json").read_text())["argv"][1:]
    out, i = [], 0
    while i < len(src):
        if src[i] in DROP_FLAGS:
            i += 1 + DROP_FLAGS[src[i]]
            continue
        out.append(src[i])
        i += 1
    out += [*IW_FLAGS, "--no-input_hopfield_signal", "--memory_backend", "none",
            "--arena_stream", str(contract.stream_path(42)),
            "--warm_start_controller", TRANSPLANT_SOURCE, "--warm_start_only",
            "--save_dir", str(run_dir / "ckpts"), "--pm_run_dir", str(run_dir)]
    if xi:
        out += ["--input_encoded_state", "--encoded_state_unit_var", "--encoded_state_last"]
    return out


def _install_stream():
    """The temporary store's seed-42 stream: a copy of the real store's."""
    real = Path("/orcd/pool/003/jackking/cls_runs/paper_memory/streams")
    paths.streams_dir().mkdir(parents=True, exist_ok=True)
    for name in ("stream_42.jsonl.gz", "stream_42.meta.json"):
        shutil.copyfile(real / name, paths.streams_dir() / name)


@pytest.mark.parametrize("xi", [False, True], ids=["noxi", "xi"])
def test_the_transplant_run_ends_complete_and_valid(tmp_path, pm_root, xi):
    import hopfield_nav.train_navigate as tn

    contract.install()
    _install_stream()
    rid = f"T2-iw-ahc-{'xi' if xi else 'noxi'}-s42"
    d = paths.run_dir(rid)
    argv = _transplant_argv(d, xi)
    cfg = asdict(tn.build_run(argv)[0])
    store.plan_run(rid, "training", {"config": cfg, "contract_kind": "iw-transplant"})
    env = dict(os.environ, PM_ROOT=str(pm_root), CLS_RUNS=str(tmp_path / "cls_runs"),
               WANDB_MODE="disabled",
               PYTHONPATH=str(REPO_ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    proc = subprocess.run([sys.executable, "-m", "hopfield_nav.train_navigate", *argv],
                          cwd=REPO_ROOT, env=env, capture_output=True, text=True,
                          timeout=1800)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    assert "TRAINING_DONE reason=warm_start_only u=0 cum_env_steps=0" in proc.stdout
    m = store.read_manifest(rid)
    assert (m["status"], m["env_steps"]) == ("complete", 0)
    assert [h["status"] for h in m["history"]] == ["planned", "running", "complete"]
    assert m["derived"]["save_dir"] == str(d / "ckpts")
    hb = json.loads((d / store.HEARTBEAT).read_text())
    assert (hb["state"], hb["env_steps"]) == ("complete", 0)
    final = d / "ckpts" / "navigate_final.pt"
    assert sorted(p.name for p in (d / "ckpts").glob("*.pt")) == ["navigate_final.pt"]
    # Round 8 item 5: the warm-start-only run records its file's sha256.
    rec = m["checkpoints"]["navigate_final.pt"]
    assert (rec["path"], rec["sha256"], rec["update"]) == (
        os.path.realpath(final), contract.file_sha256(final), 0)
    assert sorted(m["checkpoints"]) == ["navigate_final.pt"]
    ck = torch.load(final, map_location="cpu", weights_only=False)
    assert ck["config"]["warm_start_only"] is True
    assert ck["config"]["agent"]["input_encoded_state"] is xi
    v = store.validate(rid)
    assert v.valid, v.problems
    assert store.writable_paths(d) == []
    assert contract.file_sha256(Path(TRANSPLANT_SOURCE)) == SOURCE_SHA   # read only
    # A test of the transplant names it and reads its navigate_final.pt.
    sha = registered_testset()
    prot = f"T2-iw-ewc-ahc-{'xi' if xi else 'noxi'}-s42@final--10x100--p0"
    pcfg = protocol_config("iw", m["config"], sha, train_kind="iw-transplant",
                           pretraining=f"{rid}@final")
    store.plan_run(prot, "protocol", {"config": pcfg, "testset_hash": sha, "final": True,
                                      "method": "ewc", "contract_kind": "iw-protocol",
                                      "parent_checkpoint": str(final)})
    pm = store.set_status(prot, "running", job="1")
    assert pm["parent"] == rid
    assert pm["parent_checkpoint_sha256"] == contract.file_sha256(final)
    assert store.validate(prot, write=False).valid
