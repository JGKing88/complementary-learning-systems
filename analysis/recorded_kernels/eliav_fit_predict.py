"""Fit-then-predict test of the thresholded Gaussian place-code model on bat CA1
fields in the 200 m tunnel (Eliav et al. 2021), after Mainali, Azeredo da
Silveira and Burak (2025).

Run from the repo root (about 15 minutes on one core, under 2 GB):

    OMP_NUM_THREADS=2 ~/.conda/envs/cls/bin/python -I \
        analysis/recorded_kernels/eliav_fit_predict.py DATA_DIR OUT_DIR \
        --emb-dir paper/embedding

DATA_DIR holds Fig_2.mat, Fig_3.mat and Fig_4.mat of Zenodo record 4646727.
The script writes OUT_DIR/eliav_fit_predict.json and eliav_fit_predict.png.
``--quick`` runs a small version for testing.

The model. A cell's input along the track is a Gaussian random function of unit
variance with covariance exp(-d^2 / 2 r^2), and its rate is max(u - theta, 0).
Two generators draw it:

  shared       our code. The cells of one population share M = 512 plane
               waves (``emb.draw_frequencies``) and the track is one line of
               the torus; a cell is a random unit vector q over the 2M waves.
               ``emb.ideal_code(n, X) @ q * sqrt(2M)`` equals the row of
               ``emb.unit_map(n, q)`` (checked at start-up).
  independent  white noise per cell, filtered along the line.

The data. The public lists hold, for 331 cell-directions with at least one
field, every field size and every "gap". ``eliav_explore_lists.py`` shows what
they are: a field size is the distance from the 5th to the 95th percentile of
the spikes inside the field's 20%-of-peak edges, and a gap is the distance
between the peaks of two neighbouring fields. Fields come from the whole valid
rate map (about 185.8 m), and the coverage share divides by 177.5 m.

Three ways to cut model rate maps into fields (``DEFS``):

  eliav          Eliav's rule on 0.2 m bins: smooth the rate with a Gaussian of
                 sd 0.5 m, take local maxima, drop a peak whose 50%-of-peak
                 edges overlap a higher peak's, set edges at 20% of the peak,
                 clip neighbours at the valley, size = 5% to 95% of the rate
                 mass inside the edges. Not reproduced: the 1 Hz minimum peak
                 (the model has no Hz), the spike-count, stability and shuffle
                 tests of a field, and the selection of significant cells.
  eliav_minpeak  the same with a minimum peak. The 99 fields of the example
                 cells of Fig. 2A have a median peak of 4.81 Hz, so 1 Hz is
                 taken as 1 / 4.81 of the model's median kept peak.
  excursion      Mainali's rule: a field is a run of non-zero rate. The gap is
                 still peak to peak, to match the public list.

For each rule the script fits (r, theta) so that the simulated mean field size
and mean gap equal the data's, then compares everything else.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from scipy import stats
from scipy.io import loadmat
from scipy.ndimage import gaussian_filter1d

BIN = 0.2               # m, bin of Eliav's rate maps (PARAMS_GetAll.m)
N_BINS = 929            # 185.8 m, median valid length of the public example maps
COVER_NORM = 177.5      # m, the length the public coverage share divides by
SMOOTH_SD = 0.5         # m, Eliav's smoothing kernel
M = 512                 # waves of the shared code
PEAK_HZ_MEDIAN = 4.81   # Hz, median in-field peak of the example fields
DEFS = ("eliav", "eliav_minpeak", "excursion")
PAD = 240               # bins of margin for the independent generator


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------

def load_data(data_dir):
    f2 = loadmat(os.path.join(data_dir, "Fig_2.mat"))["fig_data"][0, 0]
    f3 = loadmat(os.path.join(data_dir, "Fig_3.mat"))["fig_data"][0, 0]
    f4 = loadmat(os.path.join(data_dir, "Fig_4.mat"))["fig_data"][0, 0]
    size = f2["panel_H"][0, 0]["fields_size"].ravel().astype(float)
    cover = f2["panel_D"][0, 0]["coverage_in_prc"].ravel().astype(float)
    cover_m = f2["panel_D"][0, 0]["coverage_in_meters"].ravel().astype(float)
    gaps = f3["panel_C"][0, 0]["gaps_between_fields"].ravel().astype(float)
    # Fig. 4B lists the counts in the order of the size list and of the
    # coverage list; Fig. 2G lists the same counts in another order.
    nf = f4["panel_B"][0, 0]["number_of_fields_per_direction"][0, 0].ravel().astype(int)
    cell = np.repeat(np.arange(nf.size), nf)
    sums = np.bincount(cell, weights=size)
    assert np.allclose(sums, cover_m, atol=1e-6), "size list does not split by Fig. 4B"
    return dict(size=size, gaps=gaps, counts=nf, cover=cover, cell=cell)


# ----------------------------------------------------------------------------
# Generators
# ----------------------------------------------------------------------------

def shared_cells(emb, r_m, n_cells, seed):
    """One population of our code on one line of the torus, (n_cells, N_BINS)."""
    n = emb.draw_frequencies(M, r_m / BIN, seed)
    rng = np.random.default_rng([int(seed), 1])
    x0 = rng.integers(0, emb.L, 2)
    X = np.stack([np.full(N_BINS, x0[0]), (x0[1] + np.arange(N_BINS)) % emb.L], 1)
    Z = emb.ideal_code(n, X)
    q = rng.standard_normal((n_cells, 2 * M)).astype(np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return (q @ Z.T) * np.float32(np.sqrt(2.0 * M))


def check_unit_map(emb, r_m=4.0, seed=3):
    """Largest difference between ``shared_cells`` and a row of ``unit_map``."""
    n = emb.draw_frequencies(M, r_m / BIN, seed)
    rng = np.random.default_rng([int(seed), 1])
    x0 = rng.integers(0, emb.L, 2)
    q = rng.standard_normal((1, 2 * M)).astype(np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    full = emb.unit_map(n, q[0].astype(np.float64))
    row = full[x0[0], (x0[1] + np.arange(N_BINS)) % emb.L]
    var = float(full.var())
    del full
    mine = shared_cells(emb, r_m, 1, seed)[0]
    return float(np.abs(row - mine).max()), var


def indep_cells(emb, r_m, n_cells, seed):
    """Independent cells: white noise filtered to covariance exp(-d^2/2r^2)."""
    s = r_m / BIN / np.sqrt(2.0)
    rng = np.random.default_rng([int(seed), 2])
    w = rng.standard_normal((n_cells, N_BINS + 2 * PAD)).astype(np.float32)
    u = gaussian_filter1d(w, s, axis=1, mode="wrap", truncate=6.0)[:, PAD:-PAD]
    d = np.zeros(8 * PAD + 1)
    d[4 * PAD] = 1.0
    k = gaussian_filter1d(d, s, mode="constant", truncate=6.0)
    return u / np.float32(np.sqrt((k * k).sum()))


GENS = dict(shared=shared_cells, independent=indep_cells)


# ----------------------------------------------------------------------------
# Field rules
# ----------------------------------------------------------------------------

def _edges(f, p, lvl):
    """Eliav's fields_calc_width_edges for one peak, in bin-centre indices."""
    n = f.size
    seg = f[p + 1:] <= lvl
    j = int(seg.argmax()) if seg.size else 0
    if seg.size and seg[j]:
        i = p + 1 + j
        right = (i - 1) + (f[i - 1] - lvl) / (f[i - 1] - f[i])
    else:
        right = float(n - 1)
    seg = f[:p][::-1] <= lvl
    j = int(seg.argmax()) if seg.size else 0
    if seg.size and seg[j]:
        i = p - 1 - j
        left = i + (lvl - f[i]) / (f[i + 1] - f[i])
    else:
        left = 0.0
    return left, right


def stage_a(fs):
    """Peaks of every smoothed map that survive the 50% overlap rule, with
    their 20%-of-peak edges. Returns arrays (cell, peak bin, height, left,
    right), ordered by cell and then by position."""
    n_cells, n = fs.shape
    pad = np.pad(fs, ((0, 0), (1, 1)))
    ismax = (fs > pad[:, :-2]) & (fs >= pad[:, 2:]) & (fs > 0)
    cells, pks = np.nonzero(ismax)
    bounds = np.searchsorted(cells, np.arange(n_cells + 1))
    oc, op, oh, ol, orr = [], [], [], [], []
    for c in range(n_cells):
        a, b = bounds[c], bounds[c + 1]
        if a == b:
            continue
        f = fs[c].astype(np.float64)
        p = pks[a:b]
        h = f[p]
        if p.size == 1:
            kept = [0]
        else:
            e50 = [_edges(f, int(pi), 0.5 * hi) for pi, hi in zip(p, h)]
            kept = []
            for j in np.argsort(-h, kind="stable"):
                x0, x1 = e50[j]
                clash = False
                for k in kept:
                    y0, y1 = e50[k]
                    if (y0 < x0 < y1) or (y0 < x1 < y1) or (x0 < y0 < x1) or (x0 < y1 < x1):
                        clash = True
                        break
                if not clash:
                    kept.append(int(j))
            kept.sort()
        for j in kept:
            lo, hi = _edges(f, int(p[j]), 0.2 * h[j])
            oc.append(c); op.append(int(p[j])); oh.append(h[j]); ol.append(lo); orr.append(hi)
    return (np.array(oc, dtype=np.int64), np.array(op, dtype=np.int64),
            np.array(oh), np.array(ol), np.array(orr))


def stage_b(A, fs, fr, min_peak):
    """Clip neighbouring fields at the valley and measure each field as the
    5% to 95% span of the unsmoothed rate mass inside its edges."""
    cell, pk, h, left, right = A
    sel = h > min_peak
    cell, pk, h, left, right = cell[sel], pk[sel], h[sel], left[sel].copy(), right[sel].copy()
    n = fs.shape[1]
    grid = np.arange(n + 1, dtype=np.float64)
    size = np.zeros(cell.size)
    starts = np.flatnonzero(np.diff(np.concatenate([[-1], cell])))
    ends = np.concatenate([starts[1:], [cell.size]])
    for a, b in zip(starts, ends):
        c = cell[a]
        if b - a > 1:
            f = fs[c]
            over = left[a + 1:b] < right[a:b - 1]
            for i in np.flatnonzero(over):
                i0 = a + i
                v = pk[i0] + int(np.argmin(f[pk[i0]:pk[i0 + 1] + 1]))
                if v < right[i0]:
                    right[i0] = v
                if v > left[i0 + 1]:
                    left[i0 + 1] = v
        Fe = np.concatenate([[0.0], np.cumsum(fr[c], dtype=np.float64)])
        for i in range(a, b):
            xa = min(max(left[i] + 0.5, 0.0), n)
            xb = min(max(right[i] + 0.5, 0.0), n)
            Fa, Fb = np.interp([xa, xb], grid, Fe)
            m = Fb - Fa
            if m <= 0:
                continue
            lo, hi = int(np.floor(xa)), int(np.ceil(xb))
            x = np.interp([Fa + 0.05 * m, Fa + 0.95 * m], Fe[lo:hi + 1], grid[lo:hi + 1])
            size[i] = (x[1] - x[0]) * BIN
    ok = size > 0
    return dict(size=size[ok], pos=(pk[ok] + 0.5) * BIN, cell=cell[ok], height=h[ok])


def excursion_fields(fr):
    """Mainali's rule: every run of non-zero rate is a field."""
    n_cells, n = fr.shape
    oc, osz, op, oh = [], [], [], []
    for c in range(n_cells):
        f = fr[c]
        m = f > 0
        d = np.diff(np.concatenate([[0], m.view(np.int8), [0]]))
        s = np.flatnonzero(d == 1)
        e = np.flatnonzero(d == -1)
        for a, b in zip(s, e):
            j = a + int(np.argmax(f[a:b]))
            oc.append(c); osz.append((b - a) * BIN); op.append((j + 0.5) * BIN); oh.append(f[j])
    return dict(size=np.array(osz), pos=np.array(op), cell=np.array(oc, dtype=np.int64),
                height=np.array(oh))


def min_peak_fixed_point(h):
    """Smallest kept peak when 1 Hz is 1 / PEAK_HZ_MEDIAN of the median kept peak."""
    t = 0.0
    for _ in range(50):
        t_new = float(np.median(h[h > t])) / PEAK_HZ_MEDIAN
        if abs(t_new - t) < 1e-6:
            break
        t = t_new
    return t


def cut_fields(U, theta, defn):
    fr = np.maximum(U - np.float32(theta), 0)
    if defn == "excursion":
        return excursion_fields(fr), 0.0
    fs = gaussian_filter1d(fr, SMOOTH_SD / BIN, axis=1, mode="reflect", truncate=2.6)
    A = stage_a(fs)
    t = min_peak_fixed_point(A[2]) if defn == "eliav_minpeak" else 0.0
    return stage_b(A, fs, fr, t), t


def gaps_of(F):
    """Peak-to-peak distances of neighbouring fields of one cell."""
    same = np.diff(F["cell"]) == 0
    return np.diff(F["pos"])[same]


# ----------------------------------------------------------------------------
# Statistics
# ----------------------------------------------------------------------------

def icc_log(size, cell):
    """One-way intraclass correlation of log size over cells with two or more
    fields, with the within-cell and between-cell sd."""
    cnt = np.bincount(cell)
    ok = cnt[cell] >= 2
    x, c = np.log(size[ok]), cell[ok]
    _, c = np.unique(c, return_inverse=True)
    n_i = np.bincount(c)
    k, N = n_i.size, x.size
    if k < 3:
        return np.nan, np.nan, np.nan
    m_i = np.bincount(c, weights=x) / n_i
    msb = np.sum(n_i * (m_i - x.mean()) ** 2) / (k - 1)
    msw = np.sum((x - m_i[c]) ** 2) / (N - k)
    n0 = (N - np.sum(n_i ** 2) / N) / (k - 1)
    icc = (msb - msw) / (msb + (n0 - 1) * msw)
    return float(icc), float(np.sqrt(msw)), float(np.sqrt(max(msb - msw, 0) / n0))


def sample_stats(size, gaps, counts, cover, cell):
    """Summary numbers of one sample: the data, or one model population."""
    ls = np.log(size)
    q = lambda x, p: float(np.quantile(x, p))
    out = dict(
        n_fields=float(size.size),
        mean_size=float(size.mean()), median_size=q(size, .5), q10_size=q(size, .1),
        q90_size=q(size, .9), cv_size=float(size.std() / size.mean()),
        share_size_below_2m=float((size < 2).mean()),
        share_size_above_15m=float((size > 15).mean()),
        log_size_sd=float(ls.std()), log_size_skew=float(stats.skew(ls)),
        log_size_excess_kurtosis=float(stats.kurtosis(ls)),
        mean_gap=float(gaps.mean()), median_gap=q(gaps, .5), q10_gap=q(gaps, .1),
        q90_gap=q(gaps, .9), cv_gap=float(gaps.std() / gaps.mean()),
        ks_gap_vs_exponential=float(stats.kstest(gaps, "expon", args=(0, gaps.mean())).statistic),
        mean_count=float(counts.mean()), median_count=q(counts, .5),
        var_count=float(counts.var()), fano_count=float(counts.var() / counts.mean()),
        share_count_1=float((counts == 1).mean()), share_count_ge10=float((counts >= 10).mean()),
        max_count=float(counts.max()),
        mean_cover=float(cover.mean()), median_cover=q(cover, .5), sd_cover=float(cover.std()),
        q10_cover=q(cover, .1), q90_cover=q(cover, .9), max_cover=float(cover.max()),
    )
    # Mean gap if each cell-direction's peaks fell uniformly on the track, given
    # the counts: n uniform points on T span T (n - 1) / (n + 1) on average.
    # The ratio to the measured mean gap is below 1 if fields cluster within a cell.
    c2 = counts[counts >= 2].astype(float)
    uni = N_BINS * BIN * np.sum((c2 - 1) / (c2 + 1)) / np.sum(c2 - 1)
    out["mean_gap_if_peaks_uniform_given_counts"] = float(uni)
    out["mean_gap_over_uniform"] = float(gaps.mean() / uni)
    icc, sd_w, sd_b = icc_log(size, cell)
    out.update(icc_log_size=icc, sd_log_size_within_cell=sd_w, sd_log_size_between_cells=sd_b)
    cnt = np.bincount(cell)
    idx = np.flatnonzero(cnt >= 2)
    order = np.argsort(cell, kind="stable")
    parts = np.split(size[order], np.cumsum(cnt[cnt > 0])[:-1])
    ids = np.flatnonzero(cnt > 0)
    ratio = np.array([p.max() / p.min() for p, i in zip(parts, ids) if cnt[i] >= 2])
    mlog = np.array([np.log(p).mean() for p in parts])
    out["median_max_min_ratio"] = float(np.median(ratio)) if ratio.size else np.nan
    out["share_max_min_ratio_above_5"] = float((ratio > 5).mean()) if ratio.size else np.nan
    out["spearman_count_vs_mean_log_size"] = float(
        stats.spearmanr(cnt[ids], mlog).statistic) if ids.size > 3 else np.nan
    out["n_cells_ge2"] = float(idx.size)
    return out, ratio


EDGES = dict(
    size=np.geomspace(0.2, 80.0, 49),
    gap=np.arange(0.0, 188.0, 2.0),
    count=np.arange(0.5, 41.5, 1.0),
    cover=np.linspace(0.0, 1.0, 41),
    ratio=np.geomspace(1.0, 100.0, 41),
)


def hist(x, key):
    return np.histogram(x, EDGES[key])[0]


def split_populations(F, n_pop, n_sim, n_keep):
    """Per population: the first n_keep cells with a field, as a sample."""
    out = []
    counts_all = np.bincount(F["cell"], minlength=n_pop * n_sim)
    cover_all = np.bincount(F["cell"], weights=F["size"], minlength=n_pop * n_sim) / COVER_NORM
    pop_of_field = F["cell"] // n_sim
    b = np.searchsorted(pop_of_field, np.arange(n_pop + 1))
    for p in range(n_pop):
        cells = p * n_sim + np.flatnonzero(counts_all[p * n_sim:(p + 1) * n_sim] > 0)
        short = cells.size < n_keep
        cells = cells[:n_keep]
        last = cells[-1]
        sl = slice(b[p], b[p + 1])
        keep = F["cell"][sl] <= last
        sub = dict(size=F["size"][sl][keep], pos=F["pos"][sl][keep], cell=F["cell"][sl][keep])
        out.append(dict(size=sub["size"], gaps=gaps_of(sub), counts=counts_all[cells],
                        cover=cover_all[cells], cell=sub["cell"], short=short,
                        silent_share=float((counts_all[p * n_sim:(p + 1) * n_sim] == 0).mean())))
    return out


def predict(emb, gen, r, theta, defn, seeds, n_sim, n_keep, data):
    """Simulate populations at fixed parameters and compare with the data."""
    U = np.concatenate([GENS[gen](emb, r, n_sim, s) for s in seeds])
    F, t = cut_fields(U, theta, defn)
    del U
    pops = split_populations(F, len(seeds), n_sim, n_keep)
    per, ratios = [], []
    for P in pops:
        s, ratio = sample_stats(P["size"], P["gaps"], P["counts"], P["cover"], P["cell"])
        per.append(s); ratios.append(ratio)
    pooled = {k: np.concatenate([P[k] for P in pops]) for k in ("size", "gaps", "counts", "cover")}
    pooled["ratio"] = np.concatenate(ratios)
    keys = list(per[0].keys())
    summary = {}
    for k in keys:
        v = np.array([s[k] for s in per])
        summary[k] = dict(mean=float(np.nanmean(v)), sd=float(np.nanstd(v, ddof=1)),
                          lo=float(np.nanquantile(v, 0.025)), hi=float(np.nanquantile(v, 0.975)))
    ks = {}
    pairs = dict(size=("size", data["size"]), gap=("gaps", data["gaps"]),
                 count=("counts", data["counts"]), cover=("cover", data["cover"]))
    for name, (k, dv) in pairs.items():
        null = np.array([stats.ks_2samp(P[k], pooled[k]).statistic for P in pops])
        res = stats.ks_2samp(dv, pooled[k])
        ks[name] = dict(ks_data_vs_model=float(res.statistic), p_value=float(res.pvalue),
                        ks_model_population_vs_model_mean=float(null.mean()),
                        ks_model_population_vs_model_q975=float(np.quantile(null, 0.975)),
                        ks_model_population_vs_model_max=float(null.max()))
    count_pmf = np.array([hist(P["counts"], "count") / P["counts"].size for P in pops])
    pooled_stats = dict(
        n_fields=int(pooled["size"].size),
        median_size=float(np.median(pooled["size"])),
        q10_size=float(np.quantile(pooled["size"], .1)),
        q90_size=float(np.quantile(pooled["size"], .9)),
        log_size_skew=float(stats.skew(np.log(pooled["size"]))),
        log_size_excess_kurtosis=float(stats.kurtosis(np.log(pooled["size"]))),
        mean_gap=float(pooled["gaps"].mean()), cv_gap=float(pooled["gaps"].std() / pooled["gaps"].mean()),
        ks_gap_vs_exponential=float(stats.kstest(
            pooled["gaps"], "expon", args=(0, pooled["gaps"].mean())).statistic),
        silent_share=float(np.mean([P["silent_share"] for P in pops])),
        populations_short_of_cells=int(sum(P["short"] for P in pops)),
        height_quantiles_10_50_90=np.quantile(F["height"], [.1, .5, .9]).tolist(),
    )
    hists = dict(size=hist(pooled["size"], "size").tolist(), gap=hist(pooled["gaps"], "gap").tolist(),
                 count=hist(pooled["counts"], "count").tolist(),
                 cover=hist(pooled["cover"], "cover").tolist(),
                 ratio=hist(pooled["ratio"], "ratio").tolist(),
                 count_pmf_mean=count_pmf.mean(0).tolist(),
                 count_pmf_lo=np.quantile(count_pmf, 0.025, 0).tolist(),
                 count_pmf_hi=np.quantile(count_pmf, 0.975, 0).tolist())
    return dict(n_populations=len(seeds), cells_per_population=n_keep, min_peak_sd_units=t,
                per_population=summary, pooled=pooled_stats, ks=ks, hist=hists), pooled


# ----------------------------------------------------------------------------
# Fit
# ----------------------------------------------------------------------------

class Fitter:
    """Solves two means for (r, theta) by Newton steps. It uses independent
    cells with one fixed set of white-noise draws, so the simulated means are
    smooth in r and theta. (The shared code rounds its frequencies to integers,
    which makes its means jump as r changes.) ``second`` names the mean fitted
    next to the mean field size: ``gap`` or ``count``."""

    def __init__(self, emb, defn, second, seeds, n_sim, target, log):
        self.emb, self.defn, self.second = emb, defn, second
        self.seeds, self.n_sim = seeds, n_sim
        self.target, self.log = np.array(target), log
        self.cache = {}
        self.n_eval = 0

    def U(self, r):
        key = round(float(r), 9)
        if key not in self.cache:
            if len(self.cache) >= 2:
                self.cache.pop(next(iter(self.cache)))
            self.cache[key] = np.concatenate(
                [indep_cells(self.emb, r, self.n_sim, s) for s in self.seeds])
        return self.cache[key]

    def means(self, r, theta):
        F, _ = cut_fields(self.U(r), theta, self.defn)
        self.n_eval += 1
        if self.second == "gap":
            other = gaps_of(F).mean()
        else:
            other = F["size"].size / np.unique(F["cell"]).size
        return np.array([F["size"].mean(), other])

    def solve(self, r, theta, max_iter=12):
        tol = (0.005, 0.02) if self.second == "gap" else (0.005, 0.005)
        trace = []
        m = self.means(r, theta)
        for it in range(max_iter):
            err = m - self.target
            trace.append(dict(r=float(r), theta=float(theta), mean_size=float(m[0]),
                              second=float(m[1])))
            self.log(f"  [{self.defn}, size+{self.second}] it {it}: r={r:.4f} "
                     f"theta={theta:.4f} size={m[0]:.3f} {self.second}={m[1]:.3f}")
            if abs(err[0]) < tol[0] and abs(err[1]) < tol[1]:
                break
            dr, dth = 0.03, 0.04
            m_r = self.means(r * np.exp(dr), theta)
            m_t = self.means(r, theta + dth)
            J = np.stack([(m_r - m) / dr, (m_t - m) / dth], 1)
            step = np.linalg.solve(J, -err)
            step = np.clip(step, [-0.35, -0.4], [0.35, 0.4])
            r, theta = r * np.exp(step[0]), theta + step[1]
            m = self.means(r, theta)
        ok = bool(abs(m[0] - self.target[0]) < tol[0] and abs(m[1] - self.target[1]) < tol[1])
        return float(r), float(theta), m, trace, ok


# ----------------------------------------------------------------------------
# Mainali's own measurement, reimplemented from their code as read
# ----------------------------------------------------------------------------

def mainali_own(sigma_m, theta, n_cells, seed, length=200.0, n_bins=1000):
    """Their generator (gp_model/utils.py, GaussField: scipy gaussian_filter with
    sd sigma, mode reflect, each cell divided by its own rms) and their field
    rule (place_fields_1d.py, _segment_field: runs of non-zero rate are fields,
    runs of zero rate are gaps, the two end runs included)."""
    res = length / n_bins
    rng = np.random.default_rng([int(seed), 3])
    w = rng.standard_normal((n_cells, n_bins))
    u = gaussian_filter1d(w, sigma_m / res, axis=1, mode="reflect")
    u /= np.sqrt((u * u).mean(1, keepdims=True))
    m = (u - theta) > 0
    d = np.diff(np.pad(m.astype(np.int8), ((0, 0), (1, 1))), axis=1)
    n_runs = int((d == 1).sum())
    z = ~m
    dz = np.diff(np.pad(z.astype(np.int8), ((0, 0), (1, 1))), axis=1)
    n_zero_runs = int((dz == 1).sum())
    return dict(sigma_m=sigma_m, theta=theta, n_cells=n_cells,
                mean_field_m=float(m.sum() * res / n_runs),
                mean_zero_run_m=float(z.sum() * res / n_zero_runs),
                nonzero_share=float(m.mean()), fields_per_cell=float(n_runs / n_cells))


def analytic(emb, r, theta, track=N_BINS * BIN):
    q = float(emb.Q(theta))
    period = 2 * np.pi * r * np.exp(theta ** 2 / 2)
    return dict(active_share=q, mean_field_m=float(r * emb.field_length_1d(theta)),
                mean_period_m=float(period), mean_empty_gap_m=float(period * (1 - q)),
                fields_on_track=float(track / period))


# ----------------------------------------------------------------------------
# Plot
# ----------------------------------------------------------------------------

def plot(path, data, dstats, dratio, R, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, mute, grid = "#0b0b0b", "#6b6b6b", "#e7e7e7"
    col = dict(shared="#257de0", independent="#f47230")
    sty = dict(shared="-", independent=(0, (4, 2)))
    lab = dict(shared="model, shared waves (our code)", independent="model, independent cells")
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": mute, "axes.labelcolor": ink,
                         "xtick.color": mute, "ytick.color": mute, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": grid,
                         "grid.linewidth": 0.6, "axes.axisbelow": True})
    fig, ax = plt.subplots(2, 3, figsize=(13.5, 7.6))

    def dens(h, e, log=False):
        w = np.diff(np.log10(e)) if log else np.diff(e)
        h = np.asarray(h, float)
        return h / h.sum() / w

    def steps(a, e, y, **kw):
        a.plot(np.repeat(e, 2)[1:-1], np.repeat(y, 2), **kw)

    a = ax[0, 0]
    e = EDGES["size"]
    a.fill_between(np.repeat(e, 2)[1:-1], np.repeat(dens(hist(data["size"], "size"), e, True), 2),
                   color="#c9c9c9", lw=0, label="bats, 1629 fields")
    for g in ("shared", "independent"):
        steps(a, e, dens(R[g]["hist"]["size"], e, True), color=col[g], ls=sty[g], lw=1.8, label=lab[g])
    a.set_xscale("log"); a.set_xlabel("field size (m)"); a.set_ylabel("density per decade")
    a.set_title("Field size (mean fitted)", loc="left", color=ink)
    a.legend(frameon=False, fontsize=8)

    a = ax[0, 1]
    e = EDGES["gap"]

    def surv(h):
        h = np.asarray(h, float)
        return 1 - np.concatenate([[0], np.cumsum(h)]) / h.sum()

    a.plot(e, surv(hist(data["gaps"], "gap")), color=ink, lw=1.8, label="bats, 1298 gaps")
    for g in ("shared", "independent"):
        a.plot(e, surv(R[g]["hist"]["gap"]), color=col[g], ls=sty[g], lw=1.8, label=lab[g])
    a.plot(e, np.exp(-e / data["gaps"].mean()), color=mute, ls=":", lw=1.5,
           label="exponential, same mean")
    a.set_yscale("log"); a.set_ylim(1e-3, 1.2)
    a.set_xlabel("distance between neighbouring field peaks (m)"); a.set_ylabel("share above")
    a.set_title("Gap between field peaks", loc="left", color=ink)
    a.legend(frameon=False, fontsize=8)

    a = ax[0, 2]
    k = np.arange(1, 41)
    a.bar(k, hist(data["counts"], "count") / data["counts"].size, width=0.8, color="#c9c9c9",
          label="bats, 331 cell-directions")
    for g in ("shared", "independent"):
        H = R[g]["hist"]
        a.fill_between(k, H["count_pmf_lo"], H["count_pmf_hi"], color=col[g], alpha=0.18, lw=0)
        a.plot(k, H["count_pmf_mean"], color=col[g], ls=sty[g], lw=1.8, marker="o", ms=3,
               label=lab[g] + ", 95% of populations")
    a.set_xlim(0, 34); a.set_xlabel("fields per cell-direction"); a.set_ylabel("share")
    a.set_title("Number of fields", loc="left", color=ink)
    a.legend(frameon=False, fontsize=8)

    a = ax[1, 0]
    e = EDGES["cover"]
    a.fill_between(np.repeat(e, 2)[1:-1], np.repeat(dens(hist(data["cover"], "cover"), e), 2),
                   color="#c9c9c9", lw=0, label="bats")
    for g in ("shared", "independent"):
        steps(a, e, dens(R[g]["hist"]["cover"], e), color=col[g], ls=sty[g], lw=1.8, label=lab[g])
    a.set_xlim(0, 0.8); a.set_xlabel("coverage per cell-direction (share of 177.5 m)")
    a.set_ylabel("density"); a.set_title("Coverage", loc="left", color=ink)
    a.legend(frameon=False, fontsize=8)

    a = ax[1, 1]
    e = EDGES["ratio"]
    a.fill_between(np.repeat(e, 2)[1:-1], np.repeat(dens(hist(dratio, "ratio"), e, True), 2),
                   color="#c9c9c9", lw=0, label=f"bats, {dratio.size} cell-directions")
    for g in ("shared", "independent"):
        steps(a, e, dens(R[g]["hist"]["ratio"], e, True), color=col[g], ls=sty[g], lw=1.8, label=lab[g])
    a.set_xscale("log"); a.set_xlabel("largest / smallest field of a cell-direction (2+ fields)")
    a.set_ylabel("density per decade"); a.set_title("Field-size ratio within a cell",
                                                    loc="left", color=ink)
    a.legend(frameon=False, fontsize=8)

    a = ax[1, 2]
    a.axis("off")
    f = R["fit"]
    rows = [("", "bats", "shared", "indep."),
            ("mean field (m)", "mean_size"), ("mean gap (m)", "mean_gap"),
            ("median field (m)", "median_size"), ("10th pct field (m)", "q10_size"),
            ("90th pct field (m)", "q90_size"), ("skew of log size", "log_size_skew"),
            ("excess kurt. of log size", "log_size_excess_kurtosis"),
            ("CV of gap", "cv_gap"), ("fields per cell-dir.", "mean_count"),
            ("variance of count", "var_count"), ("share with 1 field", "share_count_1"),
            ("mean coverage", "mean_cover"), ("sd of coverage", "sd_cover"),
            ("ICC of log size", "icc_log_size")]
    y = 0.98
    a.text(0.0, y, f"{title}: r = {f['r_m']:.2f} m, theta = {f['theta']:.2f}",
           color=ink, fontsize=9, weight="bold", va="top")
    y -= 0.075
    for row in rows:
        if len(row) == 4:
            vals = row[1:]
        else:
            vals = (f"{dstats[row[1]]:.3g}", f"{R['shared']['per_population'][row[1]]['mean']:.3g}",
                    f"{R['independent']['per_population'][row[1]]['mean']:.3g}")
        a.text(0.0, y, row[0], color=ink, va="top", fontsize=8.5)
        for x, v in zip((0.56, 0.72, 0.88), vals):
            a.text(x, y, v, color=ink, va="top", fontsize=8.5)
        y -= 0.06
    fig.suptitle("Bat CA1 fields in the 200 m tunnel (Eliav et al. 2021) against the thresholded "
                 "Gaussian model, two parameters fitted to two means", x=0.01, ha="left",
                 color=ink, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--emb-dir", required=True)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--defs", default=",".join(DEFS))
    args = ap.parse_args()
    sys.path.insert(0, args.emb_dir)
    import emb
    t0 = time.time()

    def log(msg):
        print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    data = load_data(args.data_dir)
    dstats, dratio = sample_stats(data["size"], data["gaps"], data["counts"], data["cover"],
                                  data["cell"])
    target = (dstats["mean_size"], dstats["mean_gap"])
    log(f"data: mean size {target[0]:.3f} m, mean gap {target[1]:.3f} m")

    # Is the between-cell spread of log size in the data more than a shuffle gives?
    rng = np.random.default_rng(0)
    null = np.array([icc_log(rng.permutation(data["size"]), data["cell"])[0] for _ in range(2000)])
    dstats_extra = dict(icc_shuffle_mean=float(null.mean()), icc_shuffle_q975=float(np.quantile(null, .975)),
                        icc_shuffle_p=float((null >= dstats["icc_log_size"]).mean()))

    n_fit_pop, n_fit_sim = (6, 200) if args.quick else (40, 400)
    n_pop, n_sim, n_keep = (8, 400, 331) if args.quick else (60, 400, 331)
    diff, var = check_unit_map(emb)
    log(f"shared_cells against unit_map row: max abs diff {diff:.2e}; map variance {var:.4f}")

    res = dict(
        meta=dict(bin_m=BIN, track_bins=N_BINS, track_m=N_BINS * BIN, coverage_divides_by_m=COVER_NORM,
                  smoothing_sd_m=SMOOTH_SD, waves_M=M, fit_populations=n_fit_pop,
                  fit_cells_per_population=n_fit_sim, predict_populations=n_pop,
                  predict_cells_simulated=n_sim, predict_cells_kept=n_keep,
                  shared_vs_unit_map_max_abs_diff=diff, unit_map_variance=var,
                  peak_hz_median_of_example_fields=PEAK_HZ_MEDIAN,
                  note="per_population gives mean, sd and the central 95% over simulated "
                       "populations of 331 cell-directions with a field; hist counts use "
                       "the bin edges in hist_edges"),
        hist_edges={k: v.tolist() for k, v in EDGES.items()},
        data=dict(stats=dstats, icc_shuffle=dstats_extra,
                  hist=dict(size=hist(data["size"], "size").tolist(),
                            gap=hist(data["gaps"], "gap").tolist(),
                            count=hist(data["counts"], "count").tolist(),
                            cover=hist(data["cover"], "cover").tolist(),
                            ratio=hist(dratio, "ratio").tolist()),
                  size=data["size"].tolist(), gaps=data["gaps"].tolist(),
                  counts=data["counts"].tolist(), cover=data["cover"].tolist()),
    )

    # Analytic inversions, all reading the published size as a threshold-crossing length
    S, G, C = target[0], target[1], dstats["mean_cover"]
    inv = {}
    for name, share, note in (
            ("size_and_coverage", C, "active share = mean coverage"),
            ("size_and_gap_as_period", S / G, "gap read as peak-to-peak period, share = size / gap"),
            ("size_and_gap_as_empty_stretch", S / (S + G), "gap read as empty stretch")):
        th = float(emb.QINV(share))
        inv[name] = dict(note=note, theta=th, r_m=float(S / emb.field_length_1d(th)))
    res["analytic_inversion"] = inv

    # Mainali's published fit
    sig, th_m = 2.4, 1.1
    r_m = sig * np.sqrt(2.0)
    n_own = 2000 if args.quick else 20000
    res["mainali"] = dict(
        sigma=sig, theta=th_m, r_equivalent_m=float(r_m),
        analytic_if_sigma_were_r=analytic(emb, sig, th_m, 200.0),
        analytic_with_r_sqrt2_sigma=analytic(emb, r_m, th_m, 200.0),
        their_code_kac_rice_mean_m=float(
            200.0 * emb.Q(th_m) / (200.0 * np.sqrt(0.5 / sig ** 2) / (2 * np.pi)
                                   * np.exp(-th_m ** 2 / 2) + emb.Q(th_m))),
        own_measurement_sigma2p4_theta1p1=mainali_own(sig, th_m, n_own, 11),
        own_measurement_readme_sigma2p5_theta1p0=mainali_own(2.5, 1.0, n_own, 12),
    )
    log("mainali own measurement: " + json.dumps(res["mainali"]["own_measurement_sigma2p4_theta1p1"]))
    log("readme check: " + json.dumps(res["mainali"]["own_measurement_readme_sigma2p5_theta1p0"]))

    res["definitions"] = {}
    start = dict(eliav=(3.8, 0.4), eliav_minpeak=(3.8, 0.5), excursion=(3.0, 0.7))
    targets = dict(size_gap=("gap", dstats["mean_gap"]),
                   size_count=("count", dstats["mean_count"]))
    seeds = list(range(5000, 5000 + n_pop))
    out_json = os.path.join(args.out_dir, "eliav_fit_predict.json")
    for defn in args.defs.split(","):
        res["definitions"][defn] = {}
        for tname, (second, tval) in targets.items():
            log(f"== {defn}, {tname}: fit ==")
            fit = Fitter(emb, defn, second, list(range(1000, 1000 + n_fit_pop)), n_fit_sim,
                         (dstats["mean_size"], tval), log)
            r, theta, m, trace, ok = fit.solve(*start[defn])
            fit.cache.clear()
            D = dict(fit=dict(r_m=r, theta=theta, fitted="mean field size and mean " + second,
                              target=[dstats["mean_size"], tval], converged=ok,
                              means_on_fit_sample=m.tolist(), evaluations=fit.n_eval,
                              trace=trace, analytic_at_fit=analytic(emb, r, theta)))
            pooled = {}
            for gen in ("shared", "independent"):
                D[gen], pooled[gen] = predict(emb, gen, r, theta, defn, seeds, n_sim, n_keep, data)
                pp = D[gen]["per_population"]
                log(f"  {gen}: size {pp['mean_size']['mean']:.3f} gap {pp['mean_gap']['mean']:.3f} "
                    f"count {pp['mean_count']['mean']:.3f} cover {pp['mean_cover']['mean']:.4f} "
                    f"fields {D[gen]['pooled']['n_fields']}")
            # data against each generator, and the generators against each other
            cmp_data, cmp_gen = {}, {}
            for k, dv in dstats.items():
                row = {"data": dv}
                for gen in ("shared", "independent"):
                    s = D[gen]["per_population"][k]
                    row[gen] = s["mean"]
                    row[gen + "_sd"] = s["sd"]
                    row[gen + "_z_of_data"] = (float((dv - s["mean"]) / s["sd"])
                                               if s["sd"] > 0 else None)
                    row[gen + "_ratio_data_over_model"] = (float(dv / s["mean"])
                                                           if s["mean"] else None)
                cmp_data[k] = row
                a, b = D["shared"]["per_population"][k], D["independent"]["per_population"][k]
                se = np.sqrt((a["sd"] ** 2 + b["sd"] ** 2) / n_pop)
                cmp_gen[k] = dict(
                    shared=a["mean"], independent=b["mean"],
                    z_difference=float((a["mean"] - b["mean"]) / se) if se > 0 else None,
                    sd_ratio_shared_over_independent=(float(a["sd"] / b["sd"])
                                                      if b["sd"] > 0 else None))
            for name, k in (("size", "size"), ("gap", "gaps"), ("count", "counts"),
                            ("cover", "cover")):
                cmp_gen["ks_pooled_" + name] = float(
                    stats.ks_2samp(pooled["shared"][k], pooled["independent"][k]).statistic)
            D["data_vs_model"] = cmp_data
            D["shared_vs_independent"] = cmp_gen
            res["definitions"][defn][tname] = D
            del pooled
        # Mainali's published parameters under this rule
        mp, _ = predict(emb, "independent", float(r_m), th_m, defn, seeds[:max(8, n_pop // 3)],
                        n_sim, n_keep, data)
        res["definitions"][defn]["mainali_parameters_under_this_rule"] = dict(
            r_m=float(r_m), theta=th_m,
            **{k: mp["per_population"][k]["mean"]
               for k in ("mean_size", "mean_gap", "mean_count", "mean_cover", "median_size")},
            ks_size=mp["ks"]["size"]["ks_data_vs_model"], silent_share=mp["pooled"]["silent_share"])
        log("  mainali parameters under this rule: "
            + json.dumps(res["definitions"][defn]["mainali_parameters_under_this_rule"]))
        with open(out_json, "w") as fh:
            json.dump(res, fh, indent=1)

    for i, defn in enumerate(args.defs.split(",")):
        for j, tname in enumerate(targets):
            name = ("eliav_fit_predict.png" if (i, j) == (0, 0)
                    else f"eliav_fit_predict_{defn}_{tname}.png")
            plot(os.path.join(args.out_dir, name), data, dstats, dratio,
                 res["definitions"][defn][tname],
                 f"{defn}, fitted {tname.replace('_', ' and ')}")
    log("done")


if __name__ == "__main__":
    main()
