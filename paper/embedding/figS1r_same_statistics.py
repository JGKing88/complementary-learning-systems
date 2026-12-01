"""Supplementary figure of the reduced draft: units of the code have the field
statistics of independent thresholded Gaussian-process cells.

Run from the repo root:
    python paper/embedding/figS1r_same_statistics.py           (reuses stored simulations)
    python paper/embedding/figS1r_same_statistics.py --sim     (reruns them, about two minutes)

Two thresholds, the ones Mainali et al. (2025) fitted to bat CA1 in a 200 m
tunnel (theta = 1.1) and a 6 m tunnel (theta = 2.4). For each, the distribution
of field lengths and of gaps along a track, in units of the correlation length:
  code         rows of whole-torus maps of rotated units that share 512 waves
  independent  cells drawn one by one from a Gaussian process with the same
               Gaussian covariance, made by filtering white noise, on closed
               tracks of the same length as a row of the torus
  analytic     a Rayleigh law (fields) and an exponential law (gaps) with the
               exact means, the forms that hold at high threshold
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import fft as sfft
from scipy.stats import ks_2samp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import emb
import figstyle as fs

Q = emb.Q
R_FIELDS, R_GAPS, M, ROW_STEP = 16.0, 5.0, 512, 39   # a closed track is 107 r and 343 r long
THETAS = {1.1: 14, 2.4: 60}                 # threshold: number of code units simulated
STORE = fs.FIGDIR / "figS1r_runs.json"


def runs(rows):
    """Lengths of the runs above threshold (fields) and below (gaps) along
    circular rows of a boolean array."""
    fields, gaps = [], []
    for a in rows:
        if a.all() or not a.any():
            continue
        a = np.roll(a, -int(np.argmin(a)))                 # start on a gap
        edge = np.flatnonzero(np.diff(a.astype(np.int8)))
        bounds = np.concatenate(([0], edge + 1, [a.size]))
        seg = np.diff(bounds)
        gaps.extend(seg[0::2].tolist())                    # segments alternate gap, field, ...
        fields.extend(seg[1::2].tolist())
    return np.array(fields, float), np.array(gaps, float)


def code_runs(r, th, n_units, rng):
    n = emb.draw_frequencies(M, r, seed=0)
    f, g = [], []
    for _ in range(n_units):
        q = rng.standard_normal(2 * M)
        q /= np.linalg.norm(q)
        a, b = runs(emb.unit_map(n, q)[::ROW_STEP] > th)
        f.append(a)
        g.append(b)
    return np.concatenate(f) / r, np.concatenate(g) / r


def independent_runs(r, th, n_fields, rng):
    """Independent cells on closed tracks of the same length as a row of the torus."""
    L = emb.L
    k = 2 * np.pi * sfft.rfftfreq(L)
    filt = np.sqrt(np.sqrt(2 * np.pi) * r * np.exp(-(k * r) ** 2 / 2))
    f, g, got = [], [], 0
    while got < n_fields:
        h = sfft.irfft(sfft.rfft(rng.standard_normal((64, L)), axis=1, workers=1) * filt, L,
                       axis=1, workers=1)
        a, b = runs(h > th)                      # filt gives unit variance
        f.append(a)
        g.append(b)
        got += a.size
    return np.concatenate(f) / r, np.concatenate(g) / r


def simulate():
    rng = np.random.default_rng(1)
    res = {}
    for th, n_units in THETAS.items():
        # fields at a fine scale, gaps at a coarse one so that a closed track is long
        f_c, _ = code_runs(R_FIELDS, th, n_units, rng)
        f_i, _ = independent_runs(R_FIELDS, th, f_c.size, rng)
        _, g_c = code_runs(R_GAPS, th, max(4, n_units // 4), rng)
        _, g_i = independent_runs(R_GAPS, th, g_c.size, rng)
        res[str(th)] = dict(code_fields=f_c.round(3).tolist(), code_gaps=g_c.round(3).tolist(),
                            ind_fields=f_i.round(3).tolist(), ind_gaps=g_i.round(3).tolist())
        print(f"theta {th}: {f_c.size} code fields, {f_i.size} independent fields, "
              f"{g_c.size} code gaps, {g_i.size} independent gaps")
    STORE.write_text(json.dumps(res))
    return res


sim = simulate() if "--sim" in sys.argv or not STORE.exists() else json.loads(STORE.read_text())

out = {}
fs.apply()
fig, axs = plt.subplots(2, 2, figsize=(5.4, 3.7))
plt.subplots_adjust(left=0.1, right=0.985, bottom=0.12, top=0.93, wspace=0.3, hspace=0.5)
for i, th in enumerate(THETAS):
    d = {k: np.array(v) for k, v in sim[str(th)].items()}
    mean_field = 2 * np.pi * Q(th) * np.exp(th ** 2 / 2)                 # Rice, in units of r
    mean_gap = 2 * np.pi * (1 - Q(th)) * np.exp(th ** 2 / 2)
    ks_f, ks_g = ks_2samp(d["code_fields"], d["ind_fields"]), ks_2samp(d["code_gaps"], d["ind_gaps"])
    out[str(th)] = dict(
        n_code_fields=int(d["code_fields"].size),
        mean_field_code=float(d["code_fields"].mean()), mean_field_independent=float(d["ind_fields"].mean()),
        mean_field_rice=float(mean_field),
        mean_gap_code=float(d["code_gaps"].mean()), mean_gap_independent=float(d["ind_gaps"].mean()),
        mean_gap_rice=float(mean_gap),
        ks_fields=float(ks_f.statistic), ks_fields_p=float(ks_f.pvalue),
        ks_gaps=float(ks_g.statistic), ks_gaps_p=float(ks_g.pvalue),
        field_quantiles_code=[float(v) for v in np.percentile(d["code_fields"], [10, 50, 90])],
        field_quantiles_independent=[float(v) for v in np.percentile(d["ind_fields"], [10, 50, 90])])
    for j, (kind, mean, xmax) in enumerate((("fields", mean_field, 3.2 * mean_field),
                                           ("gaps", mean_gap, 4.5 * mean_gap))):
        ax = axs[i, j]
        # lengths are whole numbers of cells, so bin edges sit between whole numbers
        r_here = R_FIELDS if kind == "fields" else R_GAPS
        step = max(1, int(round(xmax * r_here / 24)))
        bins = (np.arange(0, int(xmax * r_here) + step, step) + 0.5) / r_here
        bins[0] = 0.0
        mid = (bins[1:] + bins[:-1]) / 2
        hc, _ = np.histogram(d[f"code_{kind}"], bins=bins, density=True)
        hi, _ = np.histogram(d[f"ind_{kind}"], bins=bins, density=True)
        xs = np.linspace(0, xmax, 300)
        if kind == "fields":
            law = np.pi * xs / (2 * mean ** 2) * np.exp(-np.pi * xs ** 2 / (4 * mean ** 2))
        else:
            law = np.exp(-xs / mean) / mean
        ax.plot(xs, law, color=fs.INK_MUTED, lw=0.9, ls=(0, (3, 2)),
                label="Rayleigh" if kind == "fields" else "exponential")
        ax.stairs(hi, bins, color=fs.INK, lw=0.9, label="independent cells")
        ax.plot(mid, hc, "o", ms=3.2, color=fs.ORANGE, mec="white", mew=0.4, label="the code", zorder=4)
        ax.set_xlim(0, xmax)
        ax.set_ylim(0, None)
        ax.set_xlabel(("field length" if kind == "fields" else "gap") + r" $/\ r$")
        ax.set_ylabel("density")
        ax.legend(loc="upper right", fontsize=6.3, borderaxespad=0.1, handlelength=1.4)
        if j == 0:
            ax.set_title(rf"$\theta = {th}$, {100 * Q(th):.2g}% active", loc="left", pad=3)
            fs.panel_label(ax, "ab"[i], dx=-0.2, dy=1.08)

fs.save(fig, "figS1r_same_statistics")
(fs.FIGDIR / "figS1r_numbers.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
