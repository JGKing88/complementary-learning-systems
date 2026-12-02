"""Screen trained encoders against E4: near curve, far field, revival displacements.

    python -m analysis.learn_e4.screen CKPT [CKPT ...] [--json OUT]

For each checkpoint (any file hopfield_nav.encoder_io.load_encoder reads; the input bump is read
from its train_config, 0.25 if absent):

  hw          half-width of the emitted cosine against distance (half_width.py's estimator)
  rms28       rms difference from E4's expected similarity (threshold_kernel) over 0-28 cells
  k_at        mean similarity at 0.9 / 0.5 / 0.25 / 0.1 crossing distances of E4 (2.7, 7.2, 10.6, 14.5)
  far>0.25    share of random pairs at least 200 cells apart with cosine above 0.25 (the probe
              doc's reach predictor, section 10.5), and their mean and 99th percentile
  revival     mean cosine at the displacements 143, 780, 792, 924, 936 along x and 792 along y,
              over 2,000 positions (the one-module aliases of trained codes)
  ur          the unique-radius summary stored in the checkpoint, if any

CPU, about a minute per encoder.
"""
from __future__ import annotations

import argparse
import json
import math

import numpy as np
import torch

from analysis.hopfield_probe.half_width import binned, encode, half_crossing, rows_cosine
from encoder_training.threshold_kernel import KernelTable
from hopfield_nav.encoder_io import load_encoder

E4 = ("/orcd/pool/003/jackking/cls_runs/encoders/ideal_threshold/"
      "E4_r7.5_t0.64_n1024/encoder_final.pt")
REVIVALS = [(143, 0), (780, 0), (792, 0), (924, 0), (936, 0), (0, 792)]
L = 1716


def screen(path: str, n_pairs=40000, n_far=20000, n_rev=2000, seed=0) -> dict:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    fwhm = float((ck.get("train_config") or {}).get("fwhm_ratio", 0.25))
    enc, cfg, _ = load_encoder(path, "cpu")
    enc.eval()
    lam = list(cfg.lambdas)
    rng = np.random.default_rng(seed)

    d_max = 30.0
    x0 = rng.integers(0, L, n_pairs); y0 = rng.integers(0, L, n_pairs)
    rad = rng.uniform(0, d_max, n_pairs); ang = rng.uniform(0, 2 * np.pi, n_pairs)
    dx = np.rint(rad * np.cos(ang)).astype(int); dy = np.rint(rad * np.sin(ang)).astype(int)
    dist = np.hypot(dx, dy)
    za = encode(enc, lam, x0, y0, fwhm)
    zb = encode(enc, lam, (x0 + dx) % L, (y0 + dy) % L, fwhm)
    d, s, _n = binned(dist, rows_cosine(za, zb), 0.5)
    target = KernelTable("threshold:r=7.5,theta=0.64")(torch.tensor(d, dtype=torch.float32)).numpy()
    m28 = d <= 28
    k_at = {f"{c:g}": float(np.interp(c, d, s)) for c in (2.7, 7.2, 10.6, 14.5)}

    xa = rng.integers(0, L, n_far); ya = rng.integers(0, L, n_far)
    xb = rng.integers(0, L, n_far); yb = rng.integers(0, L, n_far)
    ddx = np.abs(xa - xb); ddx = np.minimum(ddx, L - ddx)
    ddy = np.abs(ya - yb); ddy = np.minimum(ddy, L - ddy)
    far = np.hypot(ddx, ddy) >= 200
    cf = rows_cosine(encode(enc, lam, xa, ya, fwhm), encode(enc, lam, xb, yb, fwhm))[far]

    xr = rng.integers(0, L, n_rev); yr = rng.integers(0, L, n_rev)
    zr = encode(enc, lam, xr, yr, fwhm)
    rev = {}
    for (a, b) in REVIVALS:
        zs = encode(enc, lam, (xr + a) % L, (yr + b) % L, fwhm)
        rev[f"{a},{b}"] = float(rows_cosine(zr, zs).mean())

    ur = ck.get("unique_radius") or {}
    return {
        "ckpt": path, "encoder_type": cfg.encoder_type, "output": cfg.output_nonlinearity,
        "fwhm": fwhm, "hw": half_crossing(d, s), "rms28": float(np.sqrt(((s - target)[m28] ** 2).mean())),
        "k_at": k_at,
        "far": {"share_gt_0.25": float((cf > 0.25).mean()), "mean": float(cf.mean()),
                "p99": float(np.quantile(cf, 0.99)), "max": float(cf.max())},
        "revival": rev,
        "ur": {k: ur.get(k) for k in ("r_min", "r_median", "alias_ceiling") if k in ur},
        "curve": {"d": d.tolist(), "sim": s.tolist()},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--with_e4", action="store_true", help="screen E4 itself first")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    torch.set_num_threads(4)
    paths = ([E4] if a.with_e4 else []) + a.ckpts
    rows = []
    for pth in paths:
        r = screen(pth)
        rows.append(r)
        hw = "none" if r["hw"] is None else f"{r['hw']:.2f}"
        rv = r["revival"]
        print(f"{pth.split('/')[-2][:40]:>40}  hw {hw:>5}  rms28 {r['rms28']:.3f}  "
              f"k@2.7/7.2/10.6/14.5 " + "/".join(f"{v:.2f}" for v in r["k_at"].values()) +
              f"  far>.25 {r['far']['share_gt_0.25']:.4f} p99 {r['far']['p99']:.3f}  "
              f"rev792 {rv['792,0']:.2f} rev143 {rv['143,0']:.2f}  ur {r['ur']}", flush=True)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rows, f)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
