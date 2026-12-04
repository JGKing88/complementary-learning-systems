"""A stand-in for B6's protocol driver, for the launcher's tests and smoke runs.

It takes B6's command line (``--run-id --checkpoint --stream --protocol-seed
--n-arenas --episodes [--device] [--scaffold-cache] [--log]``) plus the
``--pretraining`` the launcher asks B6 for, and does with
the store what B6's ``execute`` does: plans the run (a no-op when the launcher
planned it with the same config), links the log, moves the run to running,
writes heartbeats, writes ``per_update.npz`` and ``blockend.npz`` that pass the
store's schemas, and marks the run complete. SIGTERM marks it killed and exits
143; an error marks it failed. No model is loaded: the records hold seeded
random outcomes, so they say nothing about any agent.

Every end it records has its cause (``store.END_CAUSES``), as B6's driver
does: killed by a signal ``signal``, its own error ``raised``. SIGTERM's
handler is a copy of B6's ``protocol._sigterm_handler``: the first signal
ends the run killed, and a later one, or any while the end is written, is
ignored.

Extra flags, for the tests: ``--fake-seconds`` (the run's length),
``--fake-mode`` (``ok``; ``fail``, an error after start; ``refuse``, exit 2
before start; ``refuse-start``, a check refuses the move to running, which
it logs as B6's driver does (``store.refuse_start``: the run stays planned
until START_REFUSALS refusals in a row, then ends failed, cause
``refused``) and exits 1; ``crash``, SIGKILL itself after start;
``parent-retired``, end failed as the store ends a paper run whose parent
retired its file during the run, ``store.ParentRetired``, cause
``parent_retired``; ``parent-changed``, end failed as B6's driver ends a run
whose parent file was written again after the load,
``protocol.ParentChanged``, cause ``parent_changed``; a smoke run meets
neither), ``--fake-gpu`` (a small
matrix product on the GPU every update, so a smoke shows the GPU is reached),
``--fake-blockend`` (block-end episodes per arena, 4 by default),
``--fake-kill-delay`` (seconds it waits after SIGTERM before it writes its
killed record, so a second SIGTERM can land while it does, as Slurm's and
the worker's can), ``--fake-planned`` (a run already planned is run as its
manifest stands, without planning it: B6's plan of a run the launcher
planned with the same config is a no-op, and the fake cannot build a paper
run's config, so this lets a test run a paper protocol run to its end).

    python -m analysis.paper_memory.tests.fake_driver --run-id smoke--T0-fake-noxi-s0@u0--2x3--p0 \\
        --checkpoint <file> --stream 0 --protocol-seed 0 --n-arenas 2 --episodes 3
"""
from __future__ import annotations

import argparse
import os
import signal
import socket
import sys
import time

import numpy as np

from analysis.paper_memory import store

FAKE_VERSION = 1


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m analysis.paper_memory.tests.fake_driver")
    p.add_argument("--run-id", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--pretraining", default=None)
    p.add_argument("--stream", type=int, required=True)
    p.add_argument("--protocol-seed", type=int, required=True)
    p.add_argument("--n-arenas", type=int, required=True)
    p.add_argument("--episodes", type=int, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--scaffold-cache", default=None)
    p.add_argument("--log", default=None)
    p.add_argument("--fake-seconds", type=float, default=0.5)
    p.add_argument("--fake-mode", choices=("ok", "fail", "refuse", "refuse-start", "crash",
                                           "parent-retired", "parent-changed"), default="ok")
    p.add_argument("--fake-gpu", action="store_true")
    p.add_argument("--fake-blockend", type=int, default=4)
    p.add_argument("--fake-kill-delay", type=float, default=0.0)
    p.add_argument("--fake-planned", action="store_true")
    return p


def _driver_opts(driver_args) -> argparse.Namespace:
    """The fake's own flags from a queue spec's driver args."""
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--fake-seconds", type=float, default=0.5)
    p.add_argument("--fake-mode", default="ok")
    p.add_argument("--fake-gpu", action="store_true")
    p.add_argument("--fake-blockend", type=int, default=4)
    return p.parse_known_args(list(driver_args))[0]


def plan_fields(run_id: str, *, checkpoint: str, pretraining: str | None, stream: int,
                protocol_seed: int, n_arenas: int, episodes: int, driver_args=()) -> dict:
    """The manifest fields this driver plans: the launcher's interface."""
    o = _driver_opts(driver_args)
    config = {
        "driver": "fake", "fake_version": FAKE_VERSION,
        "stream": int(stream), "protocol_seed": int(protocol_seed),
        "n_arenas": int(n_arenas), "schedule": int(episodes),
        "checkpoint": str(checkpoint), "checkpoint_sha256": store.file_sha256(checkpoint),
        "pretraining": pretraining,
        "store_cap": 200, "eval_cap": 100, "blockend_episodes": int(o.fake_blockend),
        "fake_seconds": float(o.fake_seconds), "fake_mode": o.fake_mode,
        "fake_gpu": bool(o.fake_gpu), "final": False,
    }
    rid = store.parse_run_id(run_id)
    return {"config": config, "model": store.model_family(rid.model), "method": "fake",
            "stream": int(stream), "protocol_seed": int(protocol_seed),
            "schedule": int(episodes), "n_arenas": int(n_arenas),
            "parent_checkpoint": str(checkpoint), "final": False,
            "note": "fake driver (analysis/paper_memory/tests/fake_driver.py): no model; "
                    "the records are seeded random outcomes"}


class _Killed(BaseException):
    pass


def _sigterm_handler(stopping: dict):
    """A copy of B6's ``protocol._sigterm_handler`` (store round 13 item 4):
    the first signal raises _Killed, which ends the run killed; every later
    one is ignored (counted in ``stopping["ignored"]``), and so is any signal
    once the run's end is being written (``stopping["ending"]``), so a second
    SIGTERM cannot interrupt the write and leave the run running."""
    def on_sigterm(signum, frame):
        if stopping.get("signal") is not None or stopping.get("ending"):
            stopping["ignored"] = stopping.get("ignored", 0) + 1
            return
        stopping["signal"] = signum
        raise _Killed(f"signal {signum} (Slurm time limit or scancel)")
    return on_sigterm


def _records(K: int, E: int, schedule: int, seed: int) -> tuple[dict, dict]:
    rng = np.random.default_rng(seed)
    T = K * schedule
    pu = store.empty_record(store.PER_UPDATE, K, T=T)
    pu["block"][:] = np.repeat(np.arange(K), schedule)
    pu["store_reached"][:] = rng.random(T) < 0.8
    pu["store_steps"][:] = rng.integers(1, 200, T)
    pu["store_stored"][:] = pu["store_reached"]
    pu["store_start_cell"][:] = rng.integers(0, 20, (T, 2))
    be = store.empty_record(store.BLOCKEND, K, E=E)
    be["arena_ids"][:] = np.arange(K)
    for t in range(T):
        for j in range(pu["block"][t] + 1):
            pu["eval_reached"][t, j] = rng.random() < 0.7
            pu["eval_steps"][t, j] = rng.integers(1, 100)
            pu["eval_optimal_len"][t, j] = 5.0
            pu["eval_path_len"][t, j] = 5.0 + rng.random() * 5
            pu["eval_start_cell"][t, j] = rng.integers(0, 20, 2)
    for k in range(K):
        for j in range(k + 1):
            be["reached"][k, j] = rng.random(E) < 0.7
            be["steps"][k, j] = rng.integers(1, 100, E)
            be["optimal_len"][k, j] = 5.0
            be["path_len"][k, j] = 5.0 + rng.random(E) * 5
            be["start_cell"][k, j] = rng.integers(0, 20, (E, 2))
    return pu, be


def main(argv=None) -> int:
    a = _parser().parse_args(argv)
    # What the launcher let through of the allocator's settings (B7 round 16:
    # a value from the submitting shell never reaches a driver).
    print(f"fake driver: PYTORCH_CUDA_ALLOC_CONF={os.environ.get('PYTORCH_CUDA_ALLOC_CONF')}",
          flush=True)
    extra = [f"--fake-seconds={a.fake_seconds}", f"--fake-mode={a.fake_mode}",
             f"--fake-blockend={a.fake_blockend}"] + (["--fake-gpu"] if a.fake_gpu else [])
    fields = plan_fields(a.run_id, checkpoint=a.checkpoint, pretraining=a.pretraining,
                         stream=a.stream,
                         protocol_seed=a.protocol_seed, n_arenas=a.n_arenas,
                         episodes=a.episodes, driver_args=extra)
    rid = store.parse_run_id(a.run_id)
    planned = store.manifest_path(a.run_id).exists()
    if planned:
        old = store.read_manifest(a.run_id)
        if old["status"] in store.STOPPED:
            # B6 (round 3): a failed or killed run is never planned again by
            # the driver; whoever reruns it plans it again with a reason.
            print(f"fake driver: {a.run_id} is {old['status']}; not planned again here",
                  file=sys.stderr)
            return 2
    if not (a.fake_planned and planned):
        store.plan_run(a.run_id, rid.kind, fields)
    if a.fake_mode == "refuse":
        print("fake driver: refusing before start", file=sys.stderr)
        return 2
    d = store.run_path(a.run_id)
    if a.log:
        store.link_log(d, a.log)
    gpu_name, x = None, None
    if a.fake_gpu:
        import torch
        dev = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(dev)
        x = torch.randn(256, 256, device=dev)
    if a.fake_mode == "refuse-start":
        # As B6's _stop: a check refused the move to running (a StoreError
        # other than RunBusy); the refusal is logged and counted, and the
        # driver exits 1 with the error.
        after = store.refuse_start(d, "fake driver: a check refused the start (test)",
                                   job=os.environ.get("SLURM_JOB_ID"))
        print(f"fake driver: the start was refused; the run is {after['status']}",
              file=sys.stderr)
        return 1
    store.set_status(d, "running", job=os.environ.get("SLURM_JOB_ID"),
                     host=socket.gethostname(), gpu=gpu_name)
    stopping: dict = {}
    signal.signal(signal.SIGTERM, _sigterm_handler(stopping))
    hb = store.Heartbeat(d, every_s=5)
    K, E, S = a.n_arenas, a.fake_blockend, a.episodes
    T = K * S
    steps = 0
    try:
        hb.beat(update=0, env_steps=0, force=True, phase="start")
        for t in range(1, T + 1):
            time.sleep(a.fake_seconds / T)
            if x is not None:
                x = (x @ x.T) / 256.0
            steps += 100
            hb.beat(update=t, env_steps=steps)
            if a.fake_mode == "fail" and t == max(1, T // 2):
                raise RuntimeError("fake driver: failing on purpose")
            if a.fake_mode == "crash" and t == max(1, T // 2):
                os.kill(os.getpid(), signal.SIGKILL)
        pu, be = _records(K, E, S, a.protocol_seed)
        store.write_record(d, store.PER_UPDATE, pu)
        store.write_record(d, store.BLOCKEND, be)
        hb.beat(update=T, env_steps=steps, force=True, phase="done")
        stopping["ending"] = True
        if a.fake_mode == "parent-retired":
            why = ("parent checkpoint retired during the run: (fake driver) the run read "
                   f"{os.path.basename(a.checkpoint)}, and its parent no longer records it")
            store.set_status(d, "failed", reason=why, env_steps=steps, cause="parent_retired")
            raise store.ParentRetired(f"{a.run_id} did not end complete: {why}")
        if a.fake_mode == "parent-changed":
            why = (f"(fake driver) the parent file {os.path.basename(a.checkpoint)} was "
                   "written again after the model's load")
            store.set_status(d, "failed", reason=why, env_steps=steps, cause="parent_changed")
            raise RuntimeError(f"{a.run_id}: {why}")
        m = store.set_status(d, "complete", env_steps=steps)
    except _Killed as exc:
        stopping["ending"] = True
        if a.fake_kill_delay:
            time.sleep(a.fake_kill_delay)
        store.set_status(d, "killed", reason=str(exc), env_steps=steps, cause="signal")
        return 143
    except BaseException as exc:
        stopping["ending"] = True
        if store.read_manifest(d)["status"] in ("planned", "running"):
            store.set_status(d, "failed", reason=f"{type(exc).__name__}: {exc}",
                             env_steps=steps, cause=store.end_cause_of(exc))
        raise
    print(f"[fake protocol] {a.run_id}  {m['status']}  env_steps={steps}  gpu={gpu_name}",
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
