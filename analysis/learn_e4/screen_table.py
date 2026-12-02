"""Merge analysis.learn_e4.screen JSON outputs into one markdown table, seeds averaged.

    python -m analysis.learn_e4.screen_table SCREEN.json [...] [--per_seed]

A row is one run directory with its ``_seed=N`` suffix removed, prefixed by its sweep (the
directory above it). Columns: half-width, RMS against E4's kernel to 28 cells, similarity at
7.2 cells (E4 0.50), far pairs (200+ cells apart) above 0.25 and their 99th percentile, and the
largest revival cosine over the six one-module shifts the screen measures (E4 0.02). Several
seeds give the mean, then the range in brackets.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import OrderedDict
from pathlib import Path

E4_ROW = dict(hw=7.19, rms28=0.006, k72=0.50, far=0.0, p99=0.080, rev=0.02)


def _row(rec: dict) -> dict:
    return dict(hw=rec["hw"], rms28=rec["rms28"], k72=rec["k_at"]["7.2"],
                far=rec["far"]["share_gt_0.25"], p99=rec["far"]["p99"],
                rev=max(rec["revival"].values()))


def _label(ckpt: str) -> str:
    p = Path(ckpt).parent
    name = re.sub(r"^\d{3}_", "", re.sub(r"_seed=\d+$", "", p.name))   # sweep index, seed
    return f"{p.parent.name}/{name}"


def _fmt(vals: list[float], spec: str) -> str:
    m = sum(vals) / len(vals)
    if len(vals) == 1:
        return format(m, spec)
    return f"{format(m, spec)} [{format(min(vals), spec)}, {format(max(vals), spec)}]"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("files", nargs="+")
    p.add_argument("--per_seed", action="store_true", help="one row per run, no averaging")
    a = p.parse_args()

    groups: "OrderedDict[str, list[dict]]" = OrderedDict()
    for f in a.files:
        for rec in json.load(open(f)):
            key = str(Path(rec["ckpt"]).parent) if a.per_seed else _label(rec["ckpt"])
            groups.setdefault(key, []).append(_row(rec))

    cols = [("hw", "Half-width", ".2f"), ("rms28", "RMS to E4", ".3f"), ("k72", "k(7.2)", ".2f"),
            ("far", "Far > 0.25", ".4f"), ("p99", "Far p99", ".3f"), ("rev", "Max revival", ".2f")]
    print("| Encoder | n | " + " | ".join(c[1] for c in cols) + " |")
    print("|---|---|" + "---|" * len(cols))
    print("| E4 | | " + " | ".join(format(E4_ROW[k], s) for k, _, s in cols) + " |")
    for key, rows in groups.items():
        cells = [_fmt([r[k] for r in rows], s) for k, _, s in cols]
        print(f"| {key} | {len(rows)} | " + " | ".join(cells) + " |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
