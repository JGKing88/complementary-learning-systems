"""Held-out navigation success against embedding half-width.

Reads the outputs of ``hopfield_nav/run_embed_width.sh`` (one directory of
``agenthash_s*.json`` per trained agent under ``$CLS_RUNS/results/embed_width``)
and d0_base u725's from the Cosyne run, and scores each with
``cosyne2027.cl_results.summarise``: P is success on the current arena, ACC
success on all five arenas at the end, both over the last 20% of a block and
within 100 steps. ``w / E`` is the measured half-width (``half_width.py``) over
the arena diagonal.

    python -m analysis.hopfield_probe.embed_width_summary [--out file.json]
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from cosyne2027.cl_results import summarise

RUNS = Path("/orcd/pool/003/jackking/cls_runs")
RESULTS = RUNS / "results/embed_width"
ENCODERS = RUNS / "encoders/ideal_threshold"
D0_RESULTS = RUNS / "results/cosyne2027/agenthash_heldout"
D0_W_OVER_E = 0.64        # half_width.py on d0_base's trained encoder, gain 100


def score(run_dir: Path):
    paths = sorted(run_dir.glob("agenthash_s*.json"))
    if not paths:
        return None
    s = summarise(paths)
    return {k: s[k] for k in ("n_seeds", "P", "P_sem", "ACC", "ACC_sem",
                              "path_ratio_median")}


def encoder_width(tag: str):
    for d in ENCODERS.glob(f"{tag}_r*"):
        f = d / "half_width.json"
        if f.exists():
            return json.load(open(f))["curves"]["emitted"]["w_over_E"]
    return None


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--prefix", default="embw")
    p.add_argument("--out", default=None)
    a = p.parse_args()

    rows = []
    for d in sorted(RESULTS.glob(f"{a.prefix}_*_s*")):
        m = re.fullmatch(rf"{a.prefix}_(\w+?)_s(\d+)", d.name)
        s = score(d) if m else None
        # A run name may carry the recall's alpha, "q" (raw q once, no
        # multi-step slot) and "p" (distal panorama) after the width: E6a95,
        # Erefa95q, E6f10a95qp. "d0" is d0_base's trained encoder.
        # A recipe suffix may follow: _gse, _gseh (generated arenas, the
        # sample-efficient variants).
        tag = re.sub(r"(a\d+)?(q|m\d+)?p?(_g?se?h?)?$", "", m.group(1)) if m else None
        w = D0_W_OVER_E if tag == "d0" else encoder_width(tag) if m else None
        if s is None or w is None:          # no results yet, or a smoke run
            continue
        rows.append({"run": d.name, "width": m.group(1), "train_seed": int(m.group(2)),
                     "w_over_E": w, **s})
    rows.sort(key=lambda r: (r["w_over_E"] or 0, r["train_seed"]))
    d0 = score(D0_RESULTS)
    if d0 is not None:
        rows.append({"run": "d0_base u725", "width": "trained", "train_seed": 42,
                     "w_over_E": D0_W_OVER_E, **d0})

    print(f"{'run':18s} {'w/E':>5s} {'eval seeds':>10s} {'P':>13s} {'ACC':>13s} {'path ratio':>10s}")
    for r in rows:
        ratio = r["path_ratio_median"]
        print(f"{r['run']:18s} {r['w_over_E']:5.2f} {r['n_seeds']:10d} "
              f"{r['P']:6.3f} +-{r['P_sem']:.3f} {r['ACC']:6.3f} +-{r['ACC_sem']:.3f} "
              f"{'' if ratio is None else format(ratio, '10.2f')}")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(rows, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
