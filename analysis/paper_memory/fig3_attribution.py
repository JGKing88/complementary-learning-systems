"""Does the zeroed episode start explain the Fig 3 regression's small shift?

The driver starts every episode with no previous move. The old protocol
(``analysis/continual/agenthash.py``, Cosyne Fig 3's job 31281724) carried the
env's last move into the next episode's first ``prev_displacement`` input.
Against job 31281724 the driver's last-block path ratio was 0.04 lower and its
success 0.003 higher (``smoke/pm_build/B6/fig3_regression/fig3_regression.json``).

``run-old`` runs the old protocol with ``fresh_prev_displacement`` forced on
(``--fresh 1``), which zeroes that input at every episode start and changes
nothing else, or forced off (``--fresh 0``), the protocol job 31281724 ran.
It forces the keyword on every call to
``evaluation.protocols.run_mini_episode`` and then runs ``agenthash.main``
with the arguments after ``--``, so no shared code changes. Both run on this
code, so their difference is the zeroed start alone; ``old_carry`` against
the reference shows how far this code and machine reproduce job 31281724.

``compare`` scores four sets of eight seeds with Fig 3's scorer
(``cosyne2027/cl_results.seed_record``): the reference (job 31281724), the old
protocol here with the carried start (``old_carry``) and with a zeroed start
(``old_fresh``), and the driver's regression runs. Per seed: P, ACC, F, the
median path ratio on the last block's successes, overall success (every
per-update evaluation episode), and first-find episodes (the store-allowed
episode, 1 to 200, of an arena's first arrival, averaged over the arenas
found). For each pair of sets it reports the pre-registered comparison (the
difference of means against one standard error over seeds) and the paired
one (the mean of per-seed differences and its standard error). Seeds pair
arenas: a seed's five arenas are the same in every set.

    python -m analysis.paper_memory.fig3_attribution run-old --fresh 1 -- <agenthash args>
    python -m analysis.paper_memory.fig3_attribution compare --old-dir <dir> --out <dir>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from . import fig3_regression as reg

SETS = ("reference", "old_carry", "old_fresh", "driver")
PAIRS = (("driver", "old_fresh"), ("old_fresh", "old_carry"), ("old_carry", "reference"),
         ("driver", "reference"))
METRICS = ("P", "ACC", "F", "path_ratio_median", "success", "first_find")


def run_old(fresh: bool, argv: list[str]) -> None:
    from hopfield_nav.evaluation import protocols

    from analysis.continual import agenthash

    original = protocols.run_mini_episode

    def forced(*args, **kwargs):
        kwargs["fresh_prev_displacement"] = bool(fresh)
        return original(*args, **kwargs)

    protocols.run_mini_episode = forced
    print(f"[fig3_attribution] old protocol, fresh_prev_displacement={bool(fresh)} "
          "on every run_mini_episode call", flush=True)
    sys.argv = ["analysis.continual.agenthash"] + list(argv)
    try:
        agenthash.main()
    finally:
        protocols.run_mini_episode = original


def seed_metrics(hist: dict) -> dict:
    """One seed's numbers, Fig 3's scorer for P, ACC, F and the path ratio."""
    curve, a, ratios = reg._cl_results().seed_record(hist)
    P = float(np.mean(np.diag(a)))
    ACC = float(np.mean(a[-1]))
    first, never = [], 0
    for b0, b1, _k in hist["blocks"]:
        hits = [s - b0 + 1 for s, _i, v in hist["train_trace"]
                if b0 <= s <= b1 and v["reached"]]
        if hits:
            first.append(hits[0])
        else:
            never += 1
    return {"P": P, "ACC": ACC, "F": P - ACC,
            "path_ratio_median": float(np.median(ratios)) if ratios else float("nan"),
            "success": float(np.nanmean(curve)),
            "first_find": float(np.mean(first)) if first else float("nan"),
            "never_found": never, "ratios": [float(r) for r in ratios]}


def _sem(x) -> float:
    x = np.asarray(x, dtype=float)
    return float(np.std(x, ddof=1) / np.sqrt(len(x)))


def compare(old_dir: Path, out_dir: Path, seeds=reg.SEEDS) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    hists = {
        "reference": [json.loads((reg.REFERENCE_DIR / f"agenthash_s{s}.json").read_text())
                      for s in seeds],
        "old_carry": [json.loads((old_dir / f"old_carry_s{s}.json").read_text())
                      for s in seeds],
        "old_fresh": [json.loads((old_dir / f"old_fresh_s{s}.json").read_text())
                      for s in seeds],
        "driver": [reg.history_from_run(reg.run_id(s)) for s in seeds],
    }
    per_seed = {name: [seed_metrics(h) for h in hs] for name, hs in hists.items()}
    pooled = {}
    for name in SETS:
        ratios = [x for r in per_seed[name] for x in r.pop("ratios")]
        pooled[name] = {"path_ratio_median": float(np.median(ratios)),
                        "path_ratio_mean": float(np.mean(ratios)), "n": len(ratios)}
    sets = {}
    for name in SETS:
        sets[name] = {m: {"mean": float(np.mean([r[m] for r in per_seed[name]])),
                          "se": _sem([r[m] for r in per_seed[name]])} for m in METRICS}
        sets[name]["never_found"] = int(sum(r["never_found"] for r in per_seed[name]))
    pairs = {}
    for a, b in PAIRS:
        rows = {}
        for m in METRICS:
            xa = np.array([r[m] for r in per_seed[a]])
            xb = np.array([r[m] for r in per_seed[b]])
            d = float(xa.mean() - xb.mean())
            se_a, se_b = _sem(xa), _sem(xb)
            pd = xa - xb
            rows[m] = {"diff": d, "se_" + a: se_a, "se_" + b: se_b,
                       f"within_se_{b}": bool(abs(d) <= se_b + 1e-12),
                       f"within_se_{a}": bool(abs(d) <= se_a + 1e-12),
                       "within_se_of_difference": bool(abs(d) <= np.hypot(se_a, se_b) + 1e-12),
                       "paired_mean": float(pd.mean()), "paired_se": _sem(pd),
                       "paired_per_seed": [float(v) for v in pd]}
        pairs[f"{a} - {b}"] = rows
    r, c = hists["reference"], hists["old_carry"]
    control = {"seeds_with_identical_trace": [
        s for s, x, y in zip(seeds, c, r)
        if x["trace"] == y["trace"] and x["train_trace"] == y["train_trace"]]}
    result = {"reference_job": reg.REFERENCE_JOB, "old_dir": str(old_dir),
              "driver_runs": [reg.run_id(s) for s in seeds], "seeds": list(seeds),
              "sets": sets, "pairs": pairs, "pooled_path_ratio": pooled,
              "per_seed": per_seed, "control": control}
    (out_dir / "attribution.json").write_text(json.dumps(result, indent=1))
    return result


def _print(res: dict) -> None:
    print(f"{'metric':18s}" + "".join(f"{n:>22s}" for n in SETS))
    for m in METRICS:
        print(f"{m:18s}" + "".join(
            f"{res['sets'][n][m]['mean']:13.4f} +- {res['sets'][n][m]['se']:.4f}" for n in SETS))
    print("never found (arenas): " + ", ".join(
        f"{n} {res['sets'][n]['never_found']}" for n in SETS))
    for pair, rows in res["pairs"].items():
        a, b = pair.split(" - ")
        print(f"\n{pair}: diff of means [within 1 SE of {b} / {a} / difference]   "
              "paired mean +- paired SE")
        for m, r in rows.items():
            print(f"  {m:18s} {r['diff']:+.4f} [{r['within_se_' + b]} / {r['within_se_' + a]}"
                  f" / {r['within_se_of_difference']}]   {r['paired_mean']:+.4f} +- "
                  f"{r['paired_se']:.4f}")
    print("\npooled path ratio, last block successes of all seeds: " + json.dumps(res["pooled_path_ratio"]))
    print("old_carry seeds whose traces equal job 31281724's exactly: "
          f"{res['control']['seeds_with_identical_trace']}")


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    rest = []
    if "--" in argv:
        i = argv.index("--")
        argv, rest = argv[:i], argv[i + 1:]
    p = argparse.ArgumentParser(prog="python -m analysis.paper_memory.fig3_attribution")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run-old")
    r.add_argument("--fresh", type=int, choices=[0, 1], required=True)
    c = sub.add_parser("compare")
    c.add_argument("--old-dir", required=True)
    c.add_argument("--out", required=True)
    args = p.parse_args(argv)
    if args.cmd == "run-old":
        run_old(bool(args.fresh), rest)
        return 0
    _print(compare(Path(args.old_dir), Path(args.out)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
