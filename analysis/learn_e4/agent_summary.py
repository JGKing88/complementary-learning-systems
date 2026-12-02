"""Agent-HaSH results for the learn-E4 runs next to the paper run, as one markdown table.

    python -m analysis.learn_e4.agent_summary [NAME ...]

NAME is a run name such as ``embw_E4a95m2p_gseh_s42`` or ``le4_r45s43a95m2p_gseh_s42``; the
default is the paper run and every ``le4_*`` run with held-out results. Held out: P, ACC (mean
+- sem over the 8 evaluation seeds) and the median path ratio, by
``cosyne2027.cl_results.summarise`` on ``$CLS_RESULTS/embed_width/NAME/agenthash_s*.json``
(EMBED_WIDTH section 1.4). In training: success and steps to goal with no distractors, mean of
the last four evaluations, and the first update at which success reached 1.0, read from the
``[navigate_uN] nav=`` lines of the training log that ``run.json`` names.
"""
from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

import numpy as np

RUNS = Path("/orcd/pool/003/jackking/cls_runs")
RESULTS = RUNS / "results/embed_width"
CKPTS = RUNS / "agent_ckpts"
LOGS = RUNS / "logs"
PAPER = ("embw_E4a95m2p_gseh_s42", "embw_E4a95m2p_gseh_s43")
NAV = re.compile(r"\[navigate_u(\d+)\] nav=(\{.*\})\s*$")


def held_out(name: str):
    paths = sorted((RESULTS / name).glob("agenthash_s*.json"))
    if not paths:
        return None
    from cosyne2027.cl_results import summarise
    return summarise(paths)


def in_training(name: str):
    run = CKPTS / f"navigate_{name}" / "run.json"
    if not run.exists():
        return None
    job = json.load(open(run)).get("slurm_job_id")
    log = LOGS / f"nav_p2_{job}.out"
    if not log.exists():
        return None
    evals = []
    for line in open(log):
        m = NAV.search(line)
        if m:
            nav = ast.literal_eval(m.group(2))
            evals.append((int(m.group(1)), nav[0]["success_rate"], nav[0]["mean_steps"]))
    if not evals:
        return None
    last = evals[-4:]
    first_full = next((u for u, s, _ in evals if s >= 1.0), None)
    return {"last_update": evals[-1][0], "success": float(np.mean([s for _, s, _ in last])),
            "steps": float(np.mean([t for _, _, t in last])), "first_full": first_full}


def main() -> int:
    names = sys.argv[1:] or list(PAPER) + sorted(
        d.name for d in RESULTS.glob("le4_*") if any(d.glob("agenthash_s*.json")))
    print("| Run | Held-out seeds | ACC | P | Path ratio | Last update | In-training success | "
          "Steps to goal | First success 1.0 |")
    print("|---|---|---|---|---|---|---|---|---|")
    for name in names:
        h, t = held_out(name), in_training(name)
        cells = [name]
        cells += ([str(h["n_seeds"]), f"{h['ACC']:.3f} +- {h['ACC_sem']:.3f}", f"{h['P']:.3f}",
                   f"{h['path_ratio_median']:.2f}"] if h else [""] * 4)
        cells += ([str(t["last_update"]), f"{t['success']:.3f}", f"{t['steps']:.1f}",
                   str(t["first_full"])] if t else [""] * 4)
        print("| " + " | ".join(cells) + " |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
