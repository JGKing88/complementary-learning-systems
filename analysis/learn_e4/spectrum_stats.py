"""Summary numbers from trained_spectrum.py outputs, for any kernel width.

    python -m analysis.learn_e4.spectrum_stats --r 7.5 LABEL [LABEL ...] [--data DIR] [--json OUT]

Reads DIR/S_<label>.npy (power per wave over the 1716 x 1716 torus) and DIR/ti_<label>.npz
(similarity at fixed displacements from 20,000 random positions), both written by
analysis.hopfield_probe.trained_spectrum. For each label it reports:

  half_width        where the position-averaged kernel k(D) along x first falls to 0.5 (cells)
  k_at              k at the revival displacements 143, 780, 792, 924, 936, along x and along y
  far_max_3r        the largest k more than 3 r away, and where (r = --r)
  far_max_50        the same beyond 50 cells
  low_j_share       per module, the share of power whose x harmonic |j| is 0 or 1 (x marginal of S,
                    constant wave included; the definition of IDEAL_ENCODER section 24, where the
                    uniform share is 3 / lambda)
  effective_waves   (sum S)^2 / sum S^2 over non-constant waves
  translation_sd    the spread over positions of z(x).z(x + D) at the stored displacements
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

L = 1716
LAMS = (11, 12, 13)
INV = (6, -1, 7)              # x harmonic of wave n on module m: INV_m * n mod lambda_m
REVIVALS = (143, 780, 792, 924, 936)
DATA = Path("/orcd/pool/003/jackking/cls_runs/results/hopfield_probe/spectrum")

_n = np.arange(L)
SIGNED = np.where(_n > L // 2, _n - L, _n)
N1, N2 = np.meshgrid(SIGNED, SIGNED, indexing="ij")
RAD = np.hypot(N1, N2)


def kernel(S: np.ndarray) -> np.ndarray:
    """Position-averaged similarity k(D) = L^2 ifft2(S), indexed by displacement mod L."""
    return np.real(np.fft.ifft2(S)) * L * L


def half_width(k: np.ndarray) -> float:
    row = k[0, :200]
    i = int(np.argmax(row < 0.5))
    if i == 0:
        return float("nan")
    return float(np.interp(0.5, [row[i], row[i - 1]], [i, i - 1]))


def low_j_share(S: np.ndarray) -> dict:
    sx = S.sum(1)
    out = {}
    for lam, inv in zip(LAMS, INV):
        j = (inv * _n) % lam
        j = np.minimum(j, lam - j)
        out[str(lam)] = float(sx[j <= 1].sum() / sx.sum())
    return out


def far_max(k: np.ndarray, d: float) -> dict:
    masked = np.where(RAD > d, k, -np.inf)
    i = np.unravel_index(int(np.argmax(masked)), k.shape)
    return {"value": float(masked[i]), "at": [int(SIGNED[i[0]]), int(SIGNED[i[1]])]}


def gaussian_target(r: float) -> np.ndarray:
    """Expected power of the ideal code at kernel width r: a discretised Gaussian over n."""
    from scipy.special import ndtr
    s = L / (2 * np.pi * r)
    p1 = ndtr((SIGNED + 0.5) / s) - ndtr((SIGNED - 0.5) / s)
    P = np.outer(p1, p1)
    return P / P.sum()


def summarise(S: np.ndarray, r: float, ti_path: Path | None = None) -> dict:
    k = kernel(S)
    nz = S.copy()
    nz[0, 0] = 0.0
    out = {
        "constant_share": float(S[0, 0]),
        "effective_waves": float(nz.sum() ** 2 / (nz ** 2).sum()),
        "half_width": half_width(k),
        "k_at": {f"{d},0": float(k[d % L, 0]) for d in REVIVALS}
        | {f"0,{d}": float(k[0, d % L]) for d in REVIVALS},
        "far_max_3r": far_max(k, 3 * r),
        "far_max_50": far_max(k, 50),
        "low_j_share": low_j_share(S),
    }
    if ti_path is not None and ti_path.exists():
        ti = np.load(ti_path)
        out["translation_sd"] = {f"{a},{b}": float(ti["dots"][i].std())
                                 for i, (a, b) in enumerate(ti["shifts"])}
        out["unit_purity_median"] = float(np.median(ti["purity"]))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("labels", nargs="+")
    ap.add_argument("--r", type=float, required=True, help="kernel width that sets '3 r' (cells)")
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--json", default=None, help="write the table here as JSON")
    a = ap.parse_args()
    data = Path(a.data)
    res = {"target": summarise(gaussian_target(a.r), a.r)}
    for lab in a.labels:
        p = data / f"S_{lab}.npy"
        if not p.exists():
            print(f"{lab}: no {p}")
            continue
        res[lab] = summarise(np.load(p), a.r, data / f"ti_{lab}.npz")
    for lab, s in res.items():
        lj = s["low_j_share"]
        print(f"{lab:>14}  hw {s['half_width']:6.2f}  waves {s['effective_waves']:7.0f}  "
              f"|j|<=1 {lj['11']:.2f}/{lj['12']:.2f}/{lj['13']:.2f}  "
              f"k(792,0) {s['k_at']['792,0']:+.3f}  k(143,0) {s['k_at']['143,0']:+.3f}  "
              f"far>3r {s['far_max_3r']['value']:.3f} at {s['far_max_3r']['at']}")
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
