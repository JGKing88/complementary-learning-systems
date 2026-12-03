"""The driver's regression test against Cosyne Fig 3 (runbook §3.3, acceptance 1).

Cosyne Fig 3's Agent-HaSH runs are job 31281724
(``cosyne2027/run_agenthash_heldout.sh`` with ``CKPT`` the final checkpoint
of ``navigate_embw_E4a95m2p_gseh_s42``; log ``logs/cosyne_hash_31281724.out``):
protocol seeds 1 to 8, 5 arenas built from ``--env_seed`` = seed, 200
store-allowed episodes per arena (cap 200), one evaluation episode per seen
arena per update (cap 100), goal radius 0.5, sampled actions, the oracle store
at the first arrival, locked after. Its histories are
``results/embed_width/embw_E4a95m2p_gseh_s42/agenthash_s{1..8}.json``.

``run`` plays the same eight protocol seeds through this driver
(``protocol.agenthash_run(..., regression="fig3")``) into the store under
``PM_ROOT``, as runs outside the contract under ``regression--`` ids. They
read ``navigate_final.pt`` as the registered training
``T1-agenthash-noxi-s42`` recorded it (``scripts/pm register-finished``);
its agent weights and config are those of the job's ``navigate_u1000.pt``.
``compare`` turns each run's ``per_update.npz`` into a history in Fig 3's
schema and scores both sets with Fig 3's own scorer
(``cosyne2027/cl_results.summarise``: success within 100 steps, a[k, j] over
the last 20% of block k's updates, P, ACC, F = P - ACC, path ratio on the last
block's successes). It reports each difference against one standard error
over the eight seeds (the pre-registered criterion) and, since a seed's five
arenas are the same in both sets, the mean of the per-seed differences with
its standard error (the paired comparison). The start cells and action noise
come from other generators, so the two agree in distribution only.

    python -m analysis.paper_memory.fig3_regression run [--checkpoint <ckpt>]
    python -m analysis.paper_memory.fig3_regression compare --out <dir>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from . import protocol, store

REFERENCE_JOB = "31281724"
REFERENCE_DIR = Path("/orcd/pool/003/jackking/cls_runs/results/embed_width/"
                     "embw_E4a95m2p_gseh_s42")
SEEDS = tuple(range(1, 9))
STREAM = 42
METRICS = ("P", "ACC", "F")


TRAINING = f"T1-agenthash-noxi-s{STREAM}"


def run_id(seed: int) -> str:
    return f"regression--{TRAINING}@final--5x200--p{int(seed)}"


def _cl_results():
    here = Path(__file__).resolve().parents[2] / "cosyne2027"
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))
    import cl_results
    return cl_results


def history_from_run(rid: str) -> dict:
    """A run's per-update record as a Fig 3 history (``trace``, ``blocks`` and
    the store-allowed episodes' ``train_trace``, steps numbered from 1), so Fig
    3's scorer reads it unchanged. The run must be complete."""
    m = store.read_manifest(rid)
    if m["status"] != "complete":
        raise store.StoreError(f"{rid} is {m['status']}, not complete; only a complete "
                               "run's record is compared")
    pu = store.load_record(rid, store.PER_UPDATE)
    S, K = int(m["schedule"]), int(m["n_arenas"])
    trace, train_trace = [], []
    for t in range(K * S):
        k = int(pu["block"][t])
        sr = bool(pu["store_reached"][t])
        train_trace.append([t + 1, k, {"reached": int(sr),
                                       "steps_to_goal": int(pu["store_steps"][t]) if sr else None,
                                       "stored_at_goal": int(pu["store_stored"][t])}])
        inner = {}
        for j in range(k + 1):
            r = bool(pu["eval_reached"][t, j])
            inner[str(j)] = {
                "reached": int(r),
                "steps_to_goal": int(pu["eval_steps"][t, j]) if r else None,
                "path_to_goal": float(pu["eval_path_len"][t, j]) if r else None,
                "optimal_to_goal": float(pu["eval_optimal_len"][t, j]) if r else None,
                "optimal_all": float(pu["eval_optimal_len"][t, j]),
            }
        trace.append([t + 1, k, inner])
    blocks = [[k * S + 1, (k + 1) * S, k] for k in range(K)]
    return {"metadata": {"run_id": rid, "source": "paper_memory protocol driver"},
            "trace": trace, "blocks": blocks, "train_trace": train_trace}


def _summary(paths) -> dict:
    s = _cl_results().summarise([str(p) for p in paths])
    return {k: v for k, v in s.items()
            if k not in ("matrix", "seen_curve", "seen_curve_sem", "env_curves")} | {
        "matrix": s["matrix"]}


def compare(out_dir: Path, seeds=SEEDS) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    new_paths = []
    for s in seeds:
        p = out_dir / f"driver_s{s}.json"
        p.write_text(json.dumps(history_from_run(run_id(s))))
        new_paths.append(p)
    ref = _summary([REFERENCE_DIR / f"agenthash_s{s}.json" for s in seeds])
    new = _summary(new_paths)
    rows = {}
    for k in METRICS:
        d = new[k] - ref[k]
        se_ref, se_new = ref[f"{k}_sem"], new[f"{k}_sem"]
        se_diff = float(np.hypot(se_ref, se_new))
        rows[k] = {"reference": ref[k], "reference_se": se_ref, "driver": new[k],
                   "driver_se": se_new, "diff": d,
                   "within_reference_se": bool(abs(d) <= se_ref + 1e-12),
                   "within_driver_se": bool(abs(d) <= se_new + 1e-12),
                   "within_se_of_difference": bool(abs(d) <= se_diff + 1e-12),
                   "se_of_difference": se_diff}
    for k in ("retained", "current", "path_ratio_median", "path_ratio_mean"):
        rows[k] = {"reference": ref[k], "driver": new[k]}
    per_seed = {}
    for s, p in zip(seeds, new_paths):
        cl = _cl_results()
        _c, a_new, _r = cl.seed_record(json.loads(p.read_text()))
        _c, a_ref, _r = cl.seed_record(json.loads(
            (REFERENCE_DIR / f"agenthash_s{s}.json").read_text()))
        r = {"P_ref": float(np.mean(np.diag(a_ref))),
             "P_driver": float(np.mean(np.diag(a_new))),
             "ACC_ref": float(np.mean(a_ref[-1])),
             "ACC_driver": float(np.mean(a_new[-1]))}
        r["F_ref"], r["F_driver"] = r["P_ref"] - r["ACC_ref"], r["P_driver"] - r["ACC_driver"]
        per_seed[s] = r
    for k in METRICS:
        d = np.array([per_seed[s][f"{k}_driver"] - per_seed[s][f"{k}_ref"] for s in seeds])
        rows[k].update(paired_mean=float(d.mean()),
                       paired_se=float(np.std(d, ddof=1) / np.sqrt(len(d))),
                       paired_per_seed=[float(v) for v in d])
    result = {"reference_job": REFERENCE_JOB, "reference_dir": str(REFERENCE_DIR),
              "driver_runs": [run_id(s) for s in seeds], "metrics": rows,
              "per_seed": per_seed, "reference_matrix": ref["matrix"],
              "driver_matrix": new["matrix"]}
    (out_dir / "fig3_regression.json").write_text(json.dumps(result, indent=1))
    return result


def _print(result: dict) -> None:
    print(f"reference: job {result['reference_job']}  {result['reference_dir']}")
    print(f"{'metric':8s} {'reference':>18s} {'driver':>18s} {'diff':>9s}  "
          "within: ref SE / driver SE / SE of diff   paired mean +- paired SE")
    for k in METRICS:
        r = result["metrics"][k]
        print(f"{k:8s} {r['reference']:9.4f} +- {r['reference_se']:.4f} "
              f"{r['driver']:9.4f} +- {r['driver_se']:.4f} {r['diff']:+9.4f}  "
              f"{r['within_reference_se']} / {r['within_driver_se']} / "
              f"{r['within_se_of_difference']}   {r['paired_mean']:+.4f} +- "
              f"{r['paired_se']:.4f}")
    for k in ("retained", "current", "path_ratio_median", "path_ratio_mean"):
        r = result["metrics"][k]
        print(f"{k:18s} reference {r['reference']}  driver {r['driver']}")
    for s, r in result["per_seed"].items():
        print(f"  seed {s}: P ref {r['P_ref']:.3f} driver {r['P_driver']:.3f}   "
              f"ACC ref {r['ACC_ref']:.3f} driver {r['ACC_driver']:.3f}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m analysis.paper_memory.fig3_regression")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--checkpoint", default=None,
                   help="must be the file the registered training recorded, if given")
    r.add_argument("--seeds", default="1-8")
    r.add_argument("--device", default="cuda")
    r.add_argument("--unbatched", action="store_true")
    c = sub.add_parser("compare")
    c.add_argument("--out", required=True)
    c.add_argument("--seeds", default="1-8")
    args = p.parse_args(argv)
    from .testsets import parse_seeds
    seeds = parse_seeds(args.seeds)
    if args.cmd == "run":
        from .agenthash_adapter import AgentHashModel
        parent = protocol.resolve_parent(run_id(seeds[0]), checkpoint=args.checkpoint)
        model = AgentHashModel.load(parent.path, device=args.device)
        for s in seeds:
            t0 = time.time()
            m = protocol.agenthash_run(run_id(s), checkpoint=args.checkpoint, stream=STREAM,
                                       protocol_seed=s, n_arenas=5, episodes=200,
                                       regression="fig3", batched=not args.unbatched,
                                       model=model)
            print(f"[fig3] seed {s}: {m['status']}  env_steps={m['env_steps']}  "
                  f"{time.time() - t0:.1f}s", flush=True)
        return 0
    result = compare(Path(args.out), seeds)
    _print(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
