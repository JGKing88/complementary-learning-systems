"""Fit the model to CA3 on the 18 m track (Kjelstrup et al. 2008) by simulation.

Usage, from the repo root:
    python analysis/recorded_kernels/ca3_track_fit.py OUT.json

Published numbers per dorsoventral level: the mean, over cells with fields, of
each cell's widest field (0.98, 3.73, 5.52 m) and the mean number of fields per
running direction among cells with fields (1.5, 1.7, 1.6), on 16.5 m of track.
Fields were contiguous regions firing above 20% of the cell's peak rate.

The model is a thresholded Gaussian process with Gaussian covariance
exp(-d^2 / 2 r^2) and rate max(u - theta, 0). Cells are simulated on a 16.5 m
track by filtering white noise, fields are found with the 20%-of-peak rule, and
(r, theta) are adjusted until the two published numbers are matched. The same
white noise is used for every (r, theta), so the fitted statistics vary smoothly.
For comparison the fit is repeated with the published length read as the mean
over all fields, and the analytic inversion used before is reported.
"""
import json
import sys

import numpy as np
from scipy import fft as sfft
from scipy import optimize
from scipy.stats import norm

TRACK, DX, NPAD, NCELLS = 16.5, 0.05, 2048, 6000
NPTS = int(round(TRACK / DX))
LEVELS = {"dorsal": (0.98, 1.5), "intermediate": (3.73, 1.7), "ventral": (5.52, 1.6)}
rng = np.random.default_rng(0)
WHITE = sfft.rfft(rng.standard_normal((NCELLS, NPAD)), axis=1, workers=1)
K = 2 * np.pi * sfft.rfftfreq(NPAD, DX)


def simulate(r, theta):
    filt = np.sqrt(np.sqrt(2 * np.pi) * (r / DX) * np.exp(-(K * r) ** 2 / 2))
    u = sfft.irfft(WHITE * filt, NPAD, axis=1, workers=1)[:, :NPTS]
    rate = np.maximum(u - theta, 0.0)
    peak = rate.max(axis=1)
    on = rate > 0.2 * peak[:, None]
    on[peak <= 0] = False
    widest, counts, lengths = [], [], []
    for a in on:
        if not a.any():
            continue
        d = np.diff(np.concatenate(([0], a.astype(np.int8), [0])))
        seg = (np.flatnonzero(d == -1) - np.flatnonzero(d == 1)) * DX
        widest.append(seg.max())
        counts.append(seg.size)
        lengths.extend(seg.tolist())
    return dict(share_with_field=len(counts) / NCELLS, mean_widest=float(np.mean(widest)),
                mean_all=float(np.mean(lengths)), mean_count=float(np.mean(counts)))


def fit(length, count, key):
    def err(p):
        s = simulate(np.exp(p[0]), p[1])
        return [np.log(s[key] / length), np.log(s["mean_count"] / count)]
    best = None
    for r0 in (0.5 * length, 0.25 * length):
        for t0 in (0.5, 1.5):
            sol = optimize.least_squares(err, [np.log(r0), t0], bounds=([np.log(0.05), -1.0], [np.log(8.0), 3.0]),
                                         diff_step=0.03, xtol=1e-4, ftol=1e-6)
            if best is None or sol.cost < best.cost:
                best = sol
    r, th = float(np.exp(best.x[0])), float(best.x[1])
    return dict(r_m=r, theta=th, active_share=float(norm.sf(th)), residual=[float(v) for v in best.fun],
                model=simulate(r, th))


def analytic(length, count):
    """Infinite-track formulas with a zero-truncated Poisson correction (the earlier route)."""
    mu = optimize.brentq(lambda m: m / (1 - np.exp(-m)) - count, 1e-6, 50)
    f = mu / (TRACK / length + 1)
    th = float(norm.isf(f))
    return dict(r_m=float(length / (2 * np.pi * f * np.exp(th ** 2 / 2))), theta=th, active_share=float(f))


out = {}
for name, (length, count) in LEVELS.items():
    out[name] = dict(published=dict(length_m=length, fields_among_active=count),
                     widest_field=fit(length, count, "mean_widest"),
                     all_fields=fit(length, count, "mean_all"),
                     analytic_inversion=analytic(length, count))
    for k in ("widest_field", "all_fields", "analytic_inversion"):
        v = out[name][k]
        extra = "" if "model" not in v else (f"  model widest {v['model']['mean_widest']:.2f} all {v['model']['mean_all']:.2f} "
                                             f"count {v['model']['mean_count']:.2f} with field {v['model']['share_with_field']:.2f}")
        print(f"{name:13s} {k:19s} r {v['r_m']:.3f} m  theta {v['theta']:.3f}  active {v['active_share']:.3f}{extra}")
if len(sys.argv) > 1:
    with open(sys.argv[1], "w") as fh:
        json.dump(out, fh, indent=1)
