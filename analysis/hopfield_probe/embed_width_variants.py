"""Would a change to the memory or the readout widen the direction radius?

Same measurement as ``embed_width_direction.py`` (K goals stored one per 20 x 20
arena, the direction signal q at every cell, error against the bearing to the
arena's goal), on the thresholded code at one kernel width, for variants of
what the agent runs (Hebbian storage, one recall step with alpha = 1, q from
the projection of recalled - current onto forward differences of the code):

    units       the same code with more units
    central     q from central differences of the match to the recalled vector,
                q_i = <recalled, z(p + e_i) - z(p - e_i)> / |z(p + e_i) - z(p - e_i)|
                (the "potential" readout of potential_readout_check.py)
    proj        projection-rule storage in place of Hebbian
    alpha       one recall step with alpha < 1, x' = normalize((1 - a) x + a tanh(beta W x))

Per variant: the share of cells within 45 degrees by distance, the distance at
which that share falls to 0.9 and to 0.5, the median error next to the goal,
and the length of q far from the goal over its largest binned mean (how well
the length separates a usable direction from none).

CPU only.

    python -m analysis.hopfield_probe.embed_width_variants [--r 5.0] [--out f.json]
"""
from __future__ import annotations

import argparse
import dataclasses
import json

import numpy as np
import torch
from scipy.stats import rankdata

from . import ideal_threshold as it
from .encode import Field
from .harness import (ProbeConfig, build_memory, local_cells, recall_trajectory,
                      sample_worlds)

EDGES = np.arange(0.0, 22.1, 2.0)
THETA = 0.64


def crossing(mid, acc, level):
    """First distance at which acc falls to level (linear between bin centres)."""
    for i in range(1, len(acc)):
        if acc[i] < level <= acc[i - 1]:
            return float(mid[i - 1] + (acc[i - 1] - level) * (mid[i] - mid[i - 1])
                         / (acc[i - 1] - acc[i]))
    return None


def summarise(dist, err, qlen):
    mid, acc, ql = [], [], []
    for a, b in zip(EDGES[:-1], EDGES[1:]):
        m = (dist > a) & (dist <= b)
        mid.append(0.5 * (a + b))
        acc.append(float((err[m] < 45).mean()))
        ql.append(float(qlen[m].mean()))
    mid, acc, ql = map(np.array, (mid, acc, ql))
    far = ql[mid > 14].mean()
    # How well the length of q tells a usable direction from an unusable one:
    # the probability that a cell within 45 degrees has a longer q than one
    # that is not (area under the ROC curve; 0.5 is no information).
    good = err < 45
    ranks = rankdata(qlen)
    n1, n0 = good.sum(), (~good).sum()
    auc = float((ranks[good].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else None
    return {"acc45": acc.tolist(), "q_len": ql.tolist(), "gate_auc": auc,
            "r90": crossing(mid, acc, 0.9),
            "r50": crossing(mid, acc, 0.5),
            "err_near": float(np.median(err[dist <= 2])),
            "acc45_all": float((err < 45).mean()),
            "q_peak": float(ql.max()), "q_far": float(far),
            "q_far_over_peak": float(far / ql.max())}


def run(r: float, n_freq: int, variants: dict, n_worlds: int, k: int,
        theta: float = THETA) -> dict:
    enc = it.from_config(it.model_config(r=r, theta=theta, n_freq=n_freq))
    enc.eval().requires_grad_(False)
    base = ProbeConfig(n_worlds=n_worlds, n_envs_per_world=k, k_values=(k,),
                       steps=(1,), env_size=20)
    field = Field(encoder=enc, lambdas=[11, 12, 13], fwhm_ratio=0.25, gain=100.0,
                  Npos=base.Npos)
    cells = local_cells(20)
    acc = {name: ([], [], []) for name in variants}
    for w in sample_worlds(base):
        mems = {}
        for name, (rule, alpha, readout, *_) in variants.items():
            cfg = dataclasses.replace(base, storage_rule=rule, alpha=alpha,
                                      zero_diag=(rule == "hebb"))
            if rule not in mems:
                mems[rule] = build_memory(field, w, k, cfg,
                                          np.random.RandomState(w.seed * 17 + k))
        for e in range(k):
            off = w.specs[e].offset
            gx, gy = cells[:, 0] + off[0], cells[:, 1] + off[1]
            cues = field.encode(gx, gy)
            basis = field.local_basis(cells, off)
            east = field.encode(gx + 1, gy) - field.encode(gx - 1, gy)
            north = field.encode(gx, gy + 1) - field.encode(gx, gy - 1)
            east /= np.linalg.norm(east, axis=1, keepdims=True)
            north /= np.linalg.norm(north, axis=1, keepdims=True)
            goal = w.specs[e].goal
            dx, dy = goal[0] - cells[:, 0], goal[1] - cells[:, 1]
            d = np.hypot(dx, dy)
            keep = d > 0
            bear = np.arctan2(dy, dx)
            for name, (rule, alpha, readout, *depth) in variants.items():
                cfg = dataclasses.replace(base, storage_rule=rule, alpha=alpha,
                                          zero_diag=(rule == "hebb"))
                n = depth[0] if depth else 1      # recall steps
                rec = recall_trajectory(mems[rule], cues, (n,), cfg)[n]
                if readout == "forward":
                    q = np.einsum("bij,bj->bi", basis, rec - cues)
                else:
                    q = np.stack([(rec * east).sum(1), (rec * north).sum(1)], 1)
                diff = np.arctan2(q[:, 1], q[:, 0]) - bear
                diff = np.degrees(np.abs((diff + np.pi) % (2 * np.pi) - np.pi))
                acc[name][0].append(d[keep])
                acc[name][1].append(diff[keep])
                acc[name][2].append(np.linalg.norm(q[keep], axis=1))
    return {name: summarise(*map(np.concatenate, v)) for name, v in acc.items()}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--r", type=float, default=5.0)
    p.add_argument("--theta", type=float, default=THETA,
                   help="threshold in standard deviations (0.64 is 26%% active, "
                        "1.2816 is 10%%)")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--n_worlds", type=int, default=16)
    p.add_argument("--units", type=int, nargs="+", default=[1024, 4096])
    p.add_argument("--alphas", type=float, nargs="+", default=None,
                   help="sweep alpha with Hebbian storage and the forward "
                        "projection, in place of the variant list")
    p.add_argument("--depths", type=int, nargs="+", default=[1],
                   help="with --alphas: recall steps to read q at (the "
                        "agent's input_hopfield_multistep)")
    p.add_argument("--out", default=None)
    a = p.parse_args()
    torch.set_num_threads(4)
    # name: (storage rule, alpha, readout)
    variants = {
        "as run (hebb, alpha 1, forward)": ("hebb", 1.0, "forward"),
        "central readout": ("hebb", 1.0, "central"),
        "proj storage": ("proj", 1.0, "forward"),
        "proj storage, central": ("proj", 1.0, "central"),
        "alpha 0.9": ("hebb", 0.9, "forward"),
        "alpha 0.5": ("hebb", 0.5, "forward"),
        "alpha 0.1": ("hebb", 0.1, "forward"),
        "alpha 0.5, central": ("hebb", 0.5, "central"),
    }
    if a.alphas:
        variants = {f"alpha {al:g}, {n} step{'s' if n > 1 else ''}":
                    ("hebb", al, "forward", n) for al in a.alphas for n in a.depths}
    res = {}
    for units in a.units:
        res[str(units)] = run(a.r, units // 2, variants, a.n_worlds, a.k, a.theta)
        print(f"\nr = {a.r:g} cells, theta = {a.theta:g}, {units} units, K = {a.k}")
        print(f"  {'variant':34s} {'r90':>5s} {'r50':>5s} {'all':>5s} {'near':>5s} "
              f"{'|q| peak':>9s} {'far/peak':>8s} {'gate':>5s} {'step':>7s}")
        for name, s in res[str(units)].items():
            f = lambda v: "  n/a" if v is None else f"{v:5.1f}"
            al = variants[name][1]
            # recalled = normalize(current + step * match * goal) for one goal;
            # n steps compound to (1 + step)^n - 1 while the recall is linear
            n = variants[name][3] if len(variants[name]) > 3 else 1
            one = al * 100.0 / ((1 - al) * units) if al < 1 else float("inf")
            step = "inf" if al >= 1 else f"{(1 + one) ** n - 1:7.3f}"
            print(f"  {name:34s} {f(s['r90'])} {f(s['r50'])} {s['acc45_all']:5.2f} "
                  f"{s['err_near']:5.1f} {s['q_peak']:9.4f} {s['q_far_over_peak']:8.2f} "
                  f"{s['gate_auc']:5.2f} {step:>7s}")
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"r": a.r, "theta": a.theta, "k": a.k, "edges": EDGES.tolist(),
                       "results": res},
                      f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
