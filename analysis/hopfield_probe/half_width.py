"""Half-width of an encoder checkpoint: similarity against distance.

For any checkpoint ``hopfield_nav.encoder_io.load_encoder`` reads. Pairs of
scaffold positions at random displacements (length uniform in ``[0, d_max]``,
direction uniform, rounded to whole cells) are encoded from the smoothed grid
code, and the similarity is averaged in bins of the true distance. Two
similarities:

    emitted   cosine of the two outputs, which is what the Hopfield compares;
    centred   the same after subtracting each unit's mean over ``n_mean`` random
              positions and renormalising.

``w`` is the first distance where the binned mean falls to one half (linear
interpolation between bin means). The active share is the fraction of units
above threshold for an ``ideal_threshold`` checkpoint and the fraction of
positive outputs otherwise. CPU only.

    python -m analysis.hopfield_probe.half_width --ckpt <encoder.pt> [--size 20]
"""
from __future__ import annotations

import argparse
import json
import math

import numpy as np
import torch

from encoder_training.eval_unique_radius import grid_code_batch
from hopfield_nav.encoder_io import load_encoder


def encode(encoder, lambdas, xs, ys, fwhm, drive=False, batch=4096):
    out = []
    with torch.no_grad():
        for i in range(0, len(xs), batch):
            g = torch.from_numpy(grid_code_batch(lambdas, xs[i:i + batch],
                                                 ys[i:i + batch], fwhm))
            y = encoder.drive(g) if drive else encoder(g)
            out.append(y.double().numpy())
    return np.concatenate(out)


def rows_cosine(a, b):
    num = (a * b).sum(1)
    return num / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))


def binned(dist, sim, width):
    """Mean distance, mean similarity and count per bin; distance 0 is its own bin."""
    idx = np.where(dist == 0, 0, 1 + np.floor(dist / width)).astype(int)
    d, s, n = [], [], []
    for k in np.unique(idx):
        m = idx == k
        d.append(float(dist[m].mean()))
        s.append(float(sim[m].mean()))
        n.append(int(m.sum()))
    return np.array(d), np.array(s), np.array(n)


def half_crossing(d, s):
    """First distance where ``s`` falls to 0.5, or None if it never does."""
    below = np.nonzero(s < 0.5)[0]
    if len(below) == 0 or below[0] == 0:
        return None
    j = int(below[0])
    return float(d[j - 1] + (s[j - 1] - 0.5) * (d[j] - d[j - 1]) / (s[j - 1] - s[j]))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--ckpt", required=True)
    p.add_argument("--gain", type=float, default=None,
                   help="encoder gain override, as the trainer's --encoder_gain")
    p.add_argument("--fwhm", type=float, default=0.25)
    p.add_argument("--n_pairs", type=int, default=40000)
    p.add_argument("--n_mean", type=int, default=20000)
    p.add_argument("--d_max", type=float, default=45.0)
    p.add_argument("--bin", type=float, default=0.5)
    p.add_argument("--size", type=float, default=20.0,
                   help="arena side in cells; E is its diagonal")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None, help="write the curves as json")
    a = p.parse_args()

    torch.set_num_threads(4)
    encoder, cfg, gain = load_encoder(a.ckpt, "cpu", a.gain)
    lambdas = list(cfg.lambdas)
    npos = int(np.prod(lambdas))
    rng = np.random.default_rng(a.seed)
    border = int(math.ceil(a.d_max)) + 1

    x0 = rng.integers(border, npos - border, a.n_pairs)
    y0 = rng.integers(border, npos - border, a.n_pairs)
    rad = rng.uniform(0.0, a.d_max, a.n_pairs)
    ang = rng.uniform(0.0, 2 * np.pi, a.n_pairs)
    dx = np.rint(rad * np.cos(ang)).astype(int)
    dy = np.rint(rad * np.sin(ang)).astype(int)
    dist = np.hypot(dx, dy)

    za = encode(encoder, lambdas, x0, y0, a.fwhm)
    zb = encode(encoder, lambdas, x0 + dx, y0 + dy, a.fwhm)
    xm = rng.integers(0, npos, a.n_mean)
    ym = rng.integers(0, npos, a.n_mean)
    zm = encode(encoder, lambdas, xm, ym, a.fwhm)
    mu = zm.mean(0)

    if hasattr(encoder, "drive"):
        active = float((encode(encoder, lambdas, xm, ym, a.fwhm, drive=True)
                        > encoder.theta).mean())
        active_kind = "units above threshold"
    else:
        active = float((zm > 0).mean())
        active_kind = "positive outputs"

    E = a.size * math.sqrt(2.0)
    res = {"ckpt": a.ckpt, "encoder_type": cfg.encoder_type, "units": int(zm.shape[1]),
           "gain": float(gain), "active": active, "active_kind": active_kind,
           "norm_of_unit_means": float(np.linalg.norm(mu)), "E": E,
           "n_pairs": a.n_pairs, "curves": {}}
    for name, sim in (("emitted", rows_cosine(za, zb)),
                      ("centred", rows_cosine(za - mu, zb - mu))):
        d, s, n = binned(dist, sim, a.bin)
        w = half_crossing(d, s)
        far = float(s[d > 0.8 * a.d_max].mean())
        res["curves"][name] = {"d": d.tolist(), "sim": s.tolist(), "n": n.tolist(),
                               "w": w, "w_over_E": None if w is None else w / E,
                               "far_mean": far}

    print(f"{a.ckpt}")
    print(f"  type {cfg.encoder_type}, {res['units']} units, gain {gain:g}, "
          f"active {active:.3f} ({active_kind}), |unit means| {res['norm_of_unit_means']:.3f}")
    for name, c in res["curves"].items():
        w = c["w"]
        tail = "no crossing" if w is None else f"w = {w:.2f} cells = {w / E:.3f} E"
        print(f"  {name:8s} {tail}   similarity beyond {0.8 * a.d_max:g} cells {c['far_mean']:+.3f}")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f)
        print(f"  wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
