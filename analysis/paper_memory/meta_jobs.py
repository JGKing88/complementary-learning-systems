"""B17's measurements on real arenas: gates G1 and G3 and the G2 timing run.

    python -m analysis.paper_memory.meta_jobs g1 --arm noxi [--checkpoint CKPT] --out J
    python -m analysis.paper_memory.meta_jobs g2-args --tranche T --training ID [...]
    python -m analysis.paper_memory.meta_jobs g3 --meta CKPT --plain CKPT --out J

``g1`` (gate G1, runbook 4.3): one lifetime of the inner loop on the first 2
arenas of a tuning set (k = 10: 21 trials, 20 inner steps per row) at the
checkpoint's width, then each row's adapted weights against B11's learner
(``meta.g1_rows``): the inner loop replayed in float64 against B11's learner
in float64 on the same batches, and the live float32 run against B11's
learner in float32. The collector's xi comes from the set's xi tables
(``ictx_equivalence.TableField`` over a stub field), so no scaffold loads.
In the grid arm (B23) the collector computes the grid code itself
(``memory_backend.grid_code_for``, a few small tables), as in training.
``--checkpoint`` starts from a checkpoint's weights (read only); without it
the start is a fresh initialisation of the same config.

``g2-args`` prints a tranche training's trainer flags with the timing run's
changes (``--lifetime_gate_start 10`` so the first update runs 10 arenas, a
short schedule, a scratch save directory, the stream file copied to scratch,
and no ``--pm_run_dir``), so the timing job runs the tranche's own flags.

``g3`` (gate G3's measurement): the in-weights protocol on tuning sets only
(it refuses a test set), naive with the inner learner, for a meta-trained
checkpoint and a plain pretraining checkpoint, and the success on each
arena's block-end evaluation after its 10 store episodes (10 inner steps),
paired over (protocol seed, arena).
"""
from __future__ import annotations

import argparse
import copy
import json
import shlex
import sys
import time
from pathlib import Path

import numpy as np
import torch

from . import meta as M
from . import protocol as P


def _stub_field(xi=None, specs=None):
    from hopfield_nav.tests.fixtures import StubVectorHash

    from .ictx_equivalence import TableField
    stub = StubVectorHash(Npos=16, embed_dim=8)
    return stub if xi is None else TableField(stub, xi, specs)


def _load(checkpoint: str | None, arm: str, device):
    """``(cfg, agent, embed_dim)``: a checkpoint's in-weights agent, after
    checking that its xi and grid-code inputs match ``arm``."""
    from hopfield_nav.training.clone_methods import load_inweights_agent
    cfg, agent, _ = load_inweights_agent(checkpoint, device)
    embed = int(cfg.agent.encoded_state_dim or 0) if cfg.agent.input_encoded_state else 0
    grid = bool(getattr(cfg.agent, "input_grid_code", False))
    if (arm == "xi") != bool(embed) or (arm == "grid") != grid:
        raise ValueError(f"{checkpoint} is not the {arm} arm")
    return cfg, agent, embed


def g1(checkpoint: str, *, arm: str, fresh: bool, stream: int, protocol_seed: int,
       n_arenas: int, k: int, rows: int, device: str, inner: str) -> dict:
    from hopfield_nav.evaluation.checkpoint_io import load_agent
    from hopfield_nav.rollout.collector import RolloutCollector

    from . import testsets, xi_tables

    kind = testsets.kind_of(protocol_seed)
    if kind == "test":
        raise ValueError(f"protocol seed {protocol_seed} names a test set; G1 reads tuning "
                         "sets only")
    P.set_numerics()
    dev = torch.device(device)
    cfg, agent, embed = _load(checkpoint, arm, dev)
    if fresh:
        torch.manual_seed(0)
        agent = load_agent(cfg, None, embed, dev)
        if embed or arm == "grid":
            src = _load(checkpoint, arm, dev)[1]
            with torch.no_grad():
                for buf in ("encoded_state_scale", "grid_code_scale"):
                    if hasattr(src, buf):
                        getattr(agent, buf).copy_(getattr(src, buf))
    agent.eval()
    cfg = copy.deepcopy(cfg)
    cfg.meta_inner_config = inner
    cfg.batch_envs = rows
    cfg.steps_per_rollout = P.STORE_CAP
    cfg.teacher_mode = "goal"
    specs = testsets.load(stream, protocol_seed, kind, n_arenas)
    arenas = P.build_arenas(specs, cfg.env, cfg.agent.movement_mode, P.GOAL_RADIUS)
    xi = xi_tables.load(stream, kind, protocol_seed, n_arenas) if embed else None
    field = _stub_field(xi, specs)
    collector = RolloutCollector(field, cfg, embed, dev)
    trainer = M.MetaTrainer(cfg, agent)
    trainer.records = []
    envs = [copy.deepcopy(a.env) for a in arenas]
    torch.manual_seed(1)
    np.random.seed(1)
    t0 = time.time()
    rollouts, order = trainer.run_lifetime(collector, agent, envs, [a.offset for a in arenas],
                                           n_envs=n_arenas, iters=None, epsilon=0.0,
                                           teacher_beta=0.0, k=k)
    t_life = time.time() - t0
    stats = trainer.outer_step(torch.optim.Adam(
        [p for p in agent.parameters() if p.requires_grad], lr=0.0))
    rec = trainer.records[0]
    t0 = time.time()
    rows_out = M.g1_rows(trainer, rec, dtype=torch.float64, device=dev)
    return {"checkpoint": checkpoint, "fresh": fresh, "arm": arm, "stream": stream,
            "protocol_seed": protocol_seed, "n_arenas": n_arenas, "k": k, "rows": rows,
            "order": order, "hidden": int(cfg.agent.hidden_size), "inner": trainer.inner,
            "device": str(dev), "gpu": (torch.cuda.get_device_name(dev)
                                       if dev.type == "cuda" else None),
            "torch": torch.__version__, "lifetime_s": round(t_life, 1),
            "compare_s": round(time.time() - t0, 1), "outer_stats": stats,
            "steps_alive": int(sum(int(r.alive_mask.sum()) for r in rollouts)),
            "g1": rows_out,
            "max_replay_over_lr": max(r["replay_vs_b11"]["max_over_lr"] for r in rows_out),
            "max_live_over_lr": max(r["live_vs_b11"]["max_over_lr"] for r in rows_out),
            "max_b11_live_vs_b11_over_lr": max(r["b11_live_vs_b11"]["max_over_lr"]
                                               for r in rows_out)}


# ---------------------------------------------------------------------------
# G2: the tranche's flags for a timing run
# ---------------------------------------------------------------------------

def g2_args(tranche: str, training: str, *, save_dir: str, stream_copy: str,
            updates: int = 3, gate_start: int = 10) -> list[str]:
    """The trainer flags of ``training`` in ``tranche`` for a timing run.
    Raises if the tranche's flags already hold what this sets."""
    import yaml

    t = yaml.safe_load(Path(tranche).read_text())
    runs = [r for r in t["runs"] if r.get("training") == training]
    if len(runs) != 1:
        raise ValueError(f"{tranche} has {len(runs)} trainings {training}")
    args = shlex.split(runs[0]["args"])
    for flag in ("--save_dir", "--pm_run_dir", "--device"):
        if flag in args:
            raise ValueError(f"the tranche sets {flag}")

    def setv(flag, *vals):
        i = args.index(flag)
        j = i + 1
        while j < len(args) and not args[j].startswith("--"):
            j += 1
        args[i + 1:j] = list(vals)

    sched = args[args.index("--schedule") + 1]
    setv("--schedule", f"lifetime:{updates}," + sched.split(",", 1)[1])
    setv("--lifetime_gate_start", str(gate_start))
    setv("--arena_stream", stream_copy)
    setv("--eval_every", "1000000")
    if "--ckpt_every" in args:
        setv("--ckpt_every", "0")
    else:
        args += ["--ckpt_every", "0"]
    return ["hopfield_nav.train_navigate", *args, "--device", "cuda",
            "--save_dir", save_dir, "--resume_every", "1000000"]


# ---------------------------------------------------------------------------
# G3: success after 10 inner steps on held-out tuning arenas
# ---------------------------------------------------------------------------

def g3_run(checkpoint: str, *, stream: int, protocol_seed: int, n_arenas: int,
           episodes: int, inner: str, device: str) -> dict:
    """One in-weights protocol run on a tuning set: naive with ``inner``.
    Returns per arena k the block-end success on arena k after block k
    (``episodes`` inner steps on it) and on the earlier arenas."""
    from . import inweights_adapter as IW
    from . import testsets, xi_tables

    kind = testsets.kind_of(protocol_seed)
    if kind != "tune":
        raise ValueError(f"protocol seed {protocol_seed} names a {kind} set; G3 reads "
                         "tuning sets only")
    model = IW.InWeightsModel.load(checkpoint, device=device)
    arm = ("xi" if model.cfg.agent.input_encoded_state
           else "grid" if getattr(model.cfg.agent, "input_grid_code", False) else "noxi")
    rid = (f"smoke--T2-iw-naive-pre-{arm}-s{stream}@final--{n_arenas}x{episodes}"
           f"--p{protocol_seed}")
    spec = IW.learner_spec(rid, model.raw_config, protocol_seed=protocol_seed,
                           n_arenas=n_arenas, driver_args=["--grid-config", inner],
                           parent_name=("pre",))
    xi = xi_tables.load(stream, kind, protocol_seed, n_arenas) if arm == "xi" else None
    grid = None
    if arm == "grid":
        from . import grid_tables
        grid = grid_tables.load(stream, kind, protocol_seed, n_arenas)
    adapter = IW.InWeightsAdapter(model, spec, stream=stream, protocol_seed=protocol_seed,
                                  xi=xi, grid=grid)
    specs = testsets.load(stream, protocol_seed, kind, n_arenas)
    arenas = P.build_arenas(specs, model.cfg.env, model.cfg.agent.movement_mode,
                            P.GOAL_RADIUS)
    t0 = time.time()
    rec = P.run_protocol(adapter, arenas, schedule=episodes,
                         keys=P.Keys(stream, protocol_seed))
    adapter.close()
    be = rec["blockend"]["reached"].astype(float)          # (K, K, E)
    cur = [float(be[k, k].mean()) for k in range(n_arenas)]
    older = [float(be[k, :k].mean()) if k else float("nan") for k in range(n_arenas)]
    return {"checkpoint": checkpoint, "arm": arm, "protocol_seed": protocol_seed,
            "current": cur, "earlier": older, "wall_s": round(time.time() - t0, 1),
            "env_steps": rec["env_steps"], "n_stored": rec["n_stored"]}


def paired(a: list[float], b: list[float]) -> dict:
    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[np.isfinite(d)]
    n = int(d.size)
    se = float(d.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    return {"n_pairs": n, "mean_diff": float(d.mean()) if n else float("nan"), "se": se}


def g3(meta_ckpt: str, plain_ckpt: str, *, stream: int, protocol_seeds, n_arenas: int,
       episodes: int, inner: str, device: str) -> dict:
    out = {"meta": [], "plain": [], "stream": stream, "episodes": episodes,
           "n_arenas": n_arenas, "inner": inner}
    for p in protocol_seeds:
        for name, ck in (("meta", meta_ckpt), ("plain", plain_ckpt)):
            r = g3_run(ck, stream=stream, protocol_seed=p, n_arenas=n_arenas,
                       episodes=episodes, inner=inner, device=device)
            out[name].append(r)
            print(json.dumps({k: r[k] for k in ("checkpoint", "protocol_seed", "wall_s")}
                             | {"current_mean": float(np.mean(r["current"]))}), flush=True)
    a = [x for r in out["meta"] for x in r["current"]]
    b = [x for r in out["plain"] for x in r["current"]]
    out["current_meta_minus_plain"] = paired(a, b)
    a = [x for r in out["meta"] for x in r["earlier"]]
    b = [x for r in out["plain"] for x in r["earlier"]]
    out["earlier_meta_minus_plain"] = paired(a, b)
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m analysis.paper_memory.meta_jobs")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("g1")
    a.add_argument("--checkpoint", required=True,
                   help="the in-weights checkpoint whose config (and, without --fresh, "
                        "weights) the lifetime runs")
    a.add_argument("--arm", choices=("noxi", "xi", "grid"), required=True)
    a.add_argument("--fresh", action="store_true")
    a.add_argument("--stream", type=int, default=42)
    a.add_argument("--protocol-seed", type=int, default=9001)
    a.add_argument("--n-arenas", type=int, default=2)
    a.add_argument("--k", type=int, default=10)
    a.add_argument("--rows", type=int, default=8)
    a.add_argument("--inner", default=M.DEFAULT_INNER_CONFIG)
    a.add_argument("--device", default="cuda")
    a.add_argument("--out", required=True)
    b = sub.add_parser("g2-args")
    b.add_argument("--tranche", required=True)
    b.add_argument("--training", required=True)
    b.add_argument("--save-dir", required=True)
    b.add_argument("--stream-copy", required=True)
    b.add_argument("--updates", type=int, default=3)
    b.add_argument("--gate-start", type=int, default=10)
    c = sub.add_parser("g3")
    c.add_argument("--meta", required=True)
    c.add_argument("--plain", required=True)
    c.add_argument("--stream", type=int, default=42)
    c.add_argument("--protocol-seeds", type=int, nargs="+", default=[9001, 9002])
    c.add_argument("--n-arenas", type=int, default=10)
    c.add_argument("--episodes", type=int, default=10)
    c.add_argument("--inner", default=M.DEFAULT_INNER_CONFIG)
    c.add_argument("--device", default="cuda")
    c.add_argument("--out", required=True)
    args = p.parse_args(argv)
    if args.cmd == "g2-args":
        print(shlex.join(g2_args(args.tranche, args.training, save_dir=args.save_dir,
                                 stream_copy=args.stream_copy, updates=args.updates,
                                 gate_start=args.gate_start)))
        return 0
    if args.cmd == "g1":
        res = g1(args.checkpoint, arm=args.arm, fresh=args.fresh, stream=args.stream,
                 protocol_seed=args.protocol_seed, n_arenas=args.n_arenas, k=args.k,
                 rows=args.rows, device=args.device, inner=args.inner)
    else:
        res = g3(args.meta, args.plain, stream=args.stream,
                 protocol_seeds=args.protocol_seeds, n_arenas=args.n_arenas,
                 episodes=args.episodes, inner=args.inner, device=args.device)
    Path(args.out).write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: v for k, v in res.items() if k not in ("g1", "meta", "plain")},
                     default=str)[:4000], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
