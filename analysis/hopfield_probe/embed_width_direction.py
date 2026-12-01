"""Recall direction error against distance from the goal, per embedding width.

For the encoders of ``hopfield_nav/run_embed_width.sh`` and d0_base's: store K
goals, one per 20 x 20 arena as the held-out protocol does, and at every cell
of an arena compute the direction signal ``q`` the agent receives (one Hebbian
recall step, then the projection onto the local scaffold axes), with the probe
harness's own functions. The error is the angle between ``q`` and the bearing
to the arena's goal. Binned by distance to the goal:

    err     median absolute error, degrees (90 is chance)
    acc45   share of cells within 45 degrees (0.25 is chance)
    away    share of cells more than 135 degrees off (0.25 is chance)
    |q|     mean length of q, the quantity the policy gates on
    acc45*  acc45 with the readout's offset removed

The offset: q is the projection of (recalled - current) onto forward
differences of the code, and the projection of -current alone is a constant
vector of about sqrt((1 - k(1)) / 2) on each axis, pointing North-East, whatever
is stored. Near the goal it is part of the exact chord. Far from the goal it is
all that is left. Its size is fixed by one cell of movement, so it is larger
relative to the signal for a narrower kernel.

CPU only.

    python -m analysis.hopfield_probe.embed_width_direction [--out file.json]
"""
from __future__ import annotations

import argparse
import json
import math

import numpy as np
import torch

from hopfield_nav.encoder_io import load_encoder

from .encode import Field
from .harness import ProbeConfig, build_memory, local_cells, sample_worlds
from .qfield import cell_q_field

RUNS = "/orcd/pool/003/jackking/cls_runs"
ENCODERS = {
    "E/6": f"{RUNS}/encoders/ideal_threshold/E6_r5.0_t0.64_n1024/encoder_final.pt",
    "E/4": f"{RUNS}/encoders/ideal_threshold/E4_r7.5_t0.64_n1024/encoder_final.pt",
    "E/3": f"{RUNS}/encoders/ideal_threshold/E3_r10.0_t0.64_n1024/encoder_final.pt",
    "r=19": f"{RUNS}/encoders/ideal_threshold/Eref_r19.0_t0.64_n1024/encoder_final.pt",
    "d0_base": f"{RUNS}/sweeps/w52_attract_fwhm/001_att0.5_seed=43/encoder_final.pt",
}
# Measured half-widths in cells (half_width.py)
HALF_WIDTH = {"E/6": 4.81, "E/4": 7.18, "E/3": 9.56, "r=19": 18.26, "d0_base": 18.17}
EDGES = np.arange(0.0, 28.1, 2.0)


def measure(name: str, path: str, cfg: ProbeConfig) -> dict:
    encoder, enc_cfg, gain = load_encoder(path, "cpu", 100.0)
    field = Field(encoder=encoder, lambdas=list(enc_cfg.lambdas), fwhm_ratio=0.25,
                  gain=float(gain), Npos=cfg.Npos)
    cells = local_cells(cfg.env_size)
    out = {}
    for k in cfg.k_values:
        dist, err, qlen, err_c, offs = [], [], [], [], []
        for w in sample_worlds(cfg):
            rng = np.random.RandomState(w.seed * 17 + k)
            mem = build_memory(field, w, k, cfg, rng)
            for e in range(k):
                qd, cues, basis = cell_q_field(field, w, e, mem, cfg)
                q = qd[1]
                off = np.einsum("bij,bj->bi", basis, -cues)
                goal = w.specs[e].goal
                dx, dy = goal[0] - cells[:, 0], goal[1] - cells[:, 1]
                d = np.hypot(dx, dy)
                keep = d > 0
                bear = np.arctan2(dy, dx)
                diff = np.arctan2(q[:, 1], q[:, 0]) - bear
                diff = np.abs((diff + np.pi) % (2 * np.pi) - np.pi)
                qc = q - off
                diff_c = np.arctan2(qc[:, 1], qc[:, 0]) - bear
                diff_c = np.abs((diff_c + np.pi) % (2 * np.pi) - np.pi)
                dist.append(d[keep])
                err.append(np.degrees(diff[keep]))
                err_c.append(np.degrees(diff_c[keep]))
                qlen.append(np.linalg.norm(q[keep], axis=1))
                offs.append(off)
        dist, err, qlen, err_c = map(np.concatenate, (dist, err, qlen, err_c))
        offs = np.concatenate(offs)
        rows = []
        for a, b in zip(EDGES[:-1], EDGES[1:]):
            m = (dist > a) & (dist <= b)
            if m.sum() < 50:
                continue
            rows.append({"lo": float(a), "hi": float(b), "n": int(m.sum()),
                         "err_median": float(np.median(err[m])),
                         "acc45": float((err[m] < 45).mean()),
                         "away": float((err[m] > 135).mean()),
                         "acc45_no_offset": float((err_c[m] < 45).mean()),
                         "q_len": float(qlen[m].mean())})
        out[str(k)] = {"bins": rows, "acc45_all_cells": float((err < 45).mean()),
                       "offset_east_north": [float(offs[:, 0].mean()),
                                             float(offs[:, 1].mean())],
                       "offset_length": float(np.hypot(*offs.mean(0)))}
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--n_worlds", type=int, default=24)
    p.add_argument("--out", default=None)
    a = p.parse_args()
    torch.set_num_threads(4)
    cfg = ProbeConfig(n_worlds=a.n_worlds, n_envs_per_world=5, k_values=(1, 5),
                      steps=(1,), env_size=20)
    res = {}
    for name, path in ENCODERS.items():
        res[name] = measure(name, path, cfg)
        w = HALF_WIDTH[name]
        for k, r in res[name].items():
            print(f"\n{name} (w = {w:.1f} cells), K = {k} stored goals, "
                  f"within 45 deg over all cells: {r['acc45_all_cells']:.3f}, "
                  f"offset length {r['offset_length']:.3f}")
            print("  distance   d/w     n    err   acc45  away    |q|  acc45*")
            for b in r["bins"]:
                mid = 0.5 * (b["lo"] + b["hi"])
                print(f"  {b['lo']:4.0f}-{b['hi']:<4.0f} {mid / w:5.2f} {b['n']:6d} "
                      f"{b['err_median']:6.1f} {b['acc45']:6.2f} {b['away']:5.2f} "
                      f"{b['q_len']:7.4f} {b['acc45_no_offset']:6.2f}")
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"half_width": HALF_WIDTH, "results": res}, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
