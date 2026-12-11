"""GPU measurement jobs for the in-context agent (B14), outside the real store.

``g2``: one protocol run of ``InContextAdapter`` on one set (``protocol.
run_protocol``, batched evaluation, the protocol's caps and numerics), with
no store, and one JSON line: wall time, updates, environment steps, forward
passes (rows), and the GPU's peak allocated and reserved memory. Runbook
G2 asks for a 30 x 200 run at widths 512 and 2048; the job script starts
several at once for the GPU-sharing check (K).

``smoke-parent``: a smoke training in the store at ``PM_ROOT`` (a scratch
root) that recorded a copy of a checkpoint as its ``navigate_final.pt``, so
that a smoke protocol run or probe can read it under the store's rules.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import torch

from . import paths, store, testsets
from . import protocol as P
from .incontext_adapter import InContextAdapter, InContextModel, reads_grid, reads_xi


def g2(checkpoint: str, *, stream: int, protocol_seed: int, n_arenas: int, schedule: int,
       device: str = "cuda", progress_every: int = 500) -> dict:
    numerics = P.set_numerics()
    t_load = time.time()
    model = InContextModel.load(checkpoint, device=device)
    kind = testsets.kind_of(protocol_seed)
    specs = testsets.load(stream, protocol_seed, kind, n_arenas)
    xi = grid = None
    if reads_xi(model.cfg):
        from . import xi_tables
        xi = xi_tables.load(stream, kind, protocol_seed, n_arenas)
    if reads_grid(model.cfg):
        from . import grid_tables
        grid = grid_tables.load(stream, kind, protocol_seed, n_arenas)
    arenas = P.build_arenas(specs, model.cfg.env, model.cfg.agent.movement_mode,
                            P.GOAL_RADIUS)
    adapter = InContextAdapter(model, xi=xi, grid=grid)
    load_s = time.time() - t_load
    rows = {"n": 0, "calls": 0}
    orig = adapter._forward

    def counting(x, h):
        rows["n"] += int(x.shape[0])
        rows["calls"] += 1
        return orig(x, h)
    adapter._forward = counting
    if model.device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()

    def on_update(info):
        if info["update"] % progress_every == 0:
            print(f"[g2] update {info['update']} block {info['block']} env_steps "
                  f"{info['env_steps']} elapsed {time.time() - t0:.1f}s", flush=True)

    rec = P.run_protocol(adapter, arenas, schedule=int(schedule),
                         keys=P.Keys(stream, protocol_seed), store_cap=P.STORE_CAP,
                         eval_cap=P.EVAL_CAP, blockend_episodes=P.BLOCKEND_EPISODES,
                         batched=True, on_update=on_update)
    if model.device.type == "cuda":
        torch.cuda.synchronize()
    wall = time.time() - t0
    out = {"checkpoint": checkpoint, "checkpoint_sha256": model.checkpoint_sha256,
           "hidden": int(model.cfg.agent.hidden_size),
           "layers": int(model.cfg.agent.num_rnn_layers), "reads_xi": reads_xi(model.cfg),
           "stream": stream, "protocol_seed": protocol_seed, "n_arenas": n_arenas,
           "schedule": int(schedule), "updates": n_arenas * int(schedule),
           "env_steps": int(rec["env_steps"]), "forward_calls": rows["calls"],
           "forward_rows": rows["n"], "wall_s": round(wall, 1), "load_s": round(load_s, 1),
           "env_steps_per_s": round(rec["env_steps"] / wall, 1), **numerics}
    if model.device.type == "cuda":
        out.update({"gpu": torch.cuda.get_device_name(model.device),
                    "max_allocated_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 4),
                    "max_reserved_gb": round(torch.cuda.max_memory_reserved() / 2 ** 30, 4)})
    return out


def smoke_parent(training: str, checkpoint: str) -> str:
    """Plan, record and complete smoke training ``training`` (``smoke--...``)
    in the store at PM_ROOT, with a copy of ``checkpoint`` as its
    navigate_final.pt. Returns the copy's path.

    The manifest's ``derived`` holds the copied checkpoint's DERIVED_FIELDS, as
    a first link writes them (``store.TrainingHook.record_derived``). The
    planned config names the copy's directory as save_dir, so without that
    record a protocol run refuses the checkpoint's own save_dir (round 2, S8;
    the reviewer's patch, which ran a 10x10 protocol run end to end)."""
    if not training.startswith("smoke--"):
        raise SystemExit(f"{training} is not a smoke id")
    if "PM_ROOT" not in os.environ:
        raise SystemExit("set PM_ROOT to a scratch store")
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    ckpts = paths.run_dir(training) / "ckpts"
    ckpts.mkdir(parents=True, exist_ok=False)
    raw = dict(ck["config"])
    raw["save_dir"] = str(ckpts)
    store.plan_run(training, "smoke", {"config": raw, "note": f"copy of {checkpoint}"})
    flat = store.flatten(ck["config"])
    m = store.read_manifest(training)
    m["derived"] = {k: flat.get(k) for k in store.DERIVED_FIELDS}
    store.atomic_write_json(store.manifest_path(paths.run_dir(training)), m)
    store.set_status(training, "running", job="smoke")
    f = ckpts / "navigate_final.pt"
    shutil.copyfile(checkpoint, f)
    store.record_checkpoint(training, f)
    store.set_status(training, "complete", env_steps=int(ck.get("cum_env_steps") or 0))
    return str(f)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m analysis.paper_memory.ictx_jobs")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("g2")
    a.add_argument("--checkpoint", required=True)
    a.add_argument("--stream", type=int, default=42)
    a.add_argument("--protocol-seed", type=int, default=0)
    a.add_argument("--n-arenas", type=int, default=30)
    a.add_argument("--episodes", type=int, default=200)
    a.add_argument("--device", default="cuda")
    a.add_argument("--tag", default="")
    a.add_argument("--out", default=None)
    s = sub.add_parser("smoke-parent")
    s.add_argument("--training", required=True)
    s.add_argument("--checkpoint", required=True)
    args = p.parse_args(argv)
    if args.cmd == "smoke-parent":
        print(smoke_parent(args.training, args.checkpoint), flush=True)
        return 0
    r = g2(args.checkpoint, stream=args.stream, protocol_seed=args.protocol_seed,
           n_arenas=args.n_arenas, schedule=args.episodes, device=args.device)
    r["tag"] = args.tag
    line = json.dumps(r)
    print(f"[g2-result] {line}", flush=True)
    if args.out:
        Path(args.out).write_text(line + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
