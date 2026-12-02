"""Probe table for run_probe.sh outputs: one row per (encoder, region), mean and range over seeds.

    python -m analysis.learn_e4.probe_summary OUT [OUT ...]

OUT is a run_probe.sh output directory (it holds probe/t*/). Labels are "encoder | region | seed N".
Columns are ideal_summary's (K = 5, one recall step): direction error, share within 45 degrees,
exact retrieval, basin, discrete and continuous reach, and dead goals at K = 1/3/5/10/20.
"""
from __future__ import annotations

import glob
import json
import sys
from collections import defaultdict

import numpy as np

from analysis.hopfield_probe.ideal_summary import row

COLS = ("err", "acc", "exact", "basin", "disc", "cont")


def collect(outs) -> dict:
    rows = defaultdict(list)
    for out in outs:
        for f in glob.glob(f"{out}/probe/t*/*.json"):
            if f.endswith("manifest.json"):
                continue
            r = json.load(open(f))
            parts = [p.strip() for p in r["header"]["label"].split("|")]
            enc, reg = parts[0], parts[1] if len(parts) > 1 else "whole"
            try:
                rows[(enc, reg)].append(row(r))
            except KeyError as e:
                print(f"  skip {f}: missing {e}")
    return rows


def fmt(vals, w=6, p=3):
    v = np.array([x for x in vals if isinstance(x, (int, float)) and x == x], float)
    if len(v) == 0:
        return f"{'-':>{w}}"
    if len(v) == 1:
        return f"{v[0]:{w}.{p}f}"
    return f"{v.mean():{w}.{p}f}({v.min():.{p}f}-{v.max():.{p}f})"


def main() -> int:
    rows = collect(sys.argv[1:])
    print(f"{'encoder':<34}{'region':<8}{'n':>2}  " + "  ".join(f"{c:>6}" for c in COLS)
          + "  dead@1/3/5/10/20 (mean)")
    for (enc, reg) in sorted(rows):
        rs = rows[(enc, reg)]
        cells = []
        for c in COLS:
            p = 2 if c in ("err", "basin") else 3
            cells.append(fmt([r[c] for r in rs], p=p))
        dead = " ".join(f"{np.mean([r['dead'].get(k, np.nan) for r in rs]):.2f}"
                        for k in ("1", "3", "5", "10", "20"))
        print(f"{enc:<34}{reg:<8}{len(rs):>2}  " + "  ".join(cells) + f"  {dead}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
