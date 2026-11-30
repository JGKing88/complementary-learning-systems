"""Fit the thresholded Gaussian-process place code to one recording, then
compare what was not fitted.

Usage (one recording and one map setting per run, a few minutes each):
    python -I fit_predict.py EXTRACT.npz OUT_DIR --label NAME --emb-dir DIR
        [--maps 4:8] [--noise none|poisson] [--gain common|percell]
        [--pops 24] [--no-indep] [--earlier EARLIER.json]
        [--fixed R_M,THETA] [--tag SUFFIX]

EXTRACT.npz comes from `extract_tanni.py`, DIR holds the paper's `emb.py`.
The run writes OUT_DIR/parts/NAME_<maps>_<noise>_<gain>.json.
`fit_predict_report.py` merges the parts into one JSON and draws the figures.

Data. Cells, rate maps, halves, fields and similarity are computed by the
functions of `analyze_arena.py`, unchanged. Fields use the rule "peak20" with
the check in each half; every putative pyramidal cell counts, also those
without a field.

Model. A cell's input is u(x) = sqrt(2M) z(x) . q with z the M = 512 plane
waves of `emb.draw_frequencies(M, r)` and q a random unit vector, so u is a
Gaussian random function with covariance exp(-d^2 / 2 r^2) and unit variance.
The cells of one population share the waves. The rate is g max(u - theta, 0)
in Hz. One map cell is one bin of the recording. The gain g is the data's mean
rate over cells and bins divided by `emb.mean_rate(theta)`; with `--gain
percell` each model cell takes the mean rate of one recorded cell instead.

Processing of the model. Expected spike counts are rate times the rat's
occupancy in each half (`--noise none`), or Poisson draws with that mean
(`--noise poisson`). From there the model goes through the same smoothing,
valid-bin mask, field detection and similarity code as the data.

Fit. (r, theta) are chosen so that simulated populations of the recording's
size match two numbers of the data: the mean field area and the number of
fields per cell. A coarse grid finds the region, then Newton steps on
(log r, theta) with the same random numbers at every evaluation.

Prediction. With (r, theta) fixed, `--pops` fresh populations give the
similarity curves, the field sizes, the fields per cell and the share of the
arena covered per cell. The same is done for cells that each draw their own
waves (independent Gaussian processes) unless `--no-indep` is given.
"""
import argparse
import json
import os
import sys
import time

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "2")

import numpy as np  # noqa: E402
from scipy import fft as sfft  # noqa: E402
from scipy import ndimage, optimize, stats  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze_arena as an  # noqa: E402

M_WAVES = 512
STRUCT = np.zeros((3, 3, 3), dtype=int)
STRUCT[1] = [[0, 1, 0], [1, 1, 1], [0, 1, 0]]
FAR_CM = 200.0


# ----------------------------------------------------------------------------
# Shared measurement code
# ----------------------------------------------------------------------------

def detect_fast(full, valid, nx, ny, bin_cm, halves):
    """`an.detect_fields(..., "peak20", halves)` for all cells in one pass.

    Returns one array of field areas (cm^2) per cell. `check_detector` tests
    that the two functions agree."""
    n_cells = full.shape[0]
    min_bins = int(np.ceil(an.MIN_FIELD_CM2 / bin_cm ** 2))
    peak = full[:, valid].max(1)
    thr = 0.2 * peak
    mask = (full > thr[:, None]) & valid[None, :] & (peak >= 1.0)[:, None]
    lab, n = ndimage.label(mask.reshape(n_cells, nx, ny), structure=STRUCT)
    if n == 0:
        return [np.zeros(0) for _ in range(n_cells)]
    lab = lab.ravel()
    size = np.bincount(lab, minlength=n + 1)[1:]
    cell = np.zeros(n + 1, dtype=np.int64)
    cell[lab] = np.repeat(np.arange(n_cells), nx * ny)
    cell = cell[1:]
    top = ndimage.maximum(full.ravel(), lab, np.arange(1, n + 1))
    ok = (size >= min_bins) & (top >= 1.0)
    for h in halves:
        mean_h = np.bincount(lab, weights=h.ravel(), minlength=n + 1)[1:] / size
        ok &= mean_h > thr[cell]
    areas = size[ok] * bin_cm ** 2
    cell = cell[ok]
    order = np.argsort(cell, kind="stable")
    cuts = np.searchsorted(cell[order], np.arange(n_cells + 1))
    return [areas[order[cuts[i]:cuts[i + 1]]].astype(float) for i in range(n_cells)]


def check_detector(full, valid, nx, ny, bin_cm, halves):
    slow = an.detect_fields(full, valid, nx, ny, bin_cm, "peak20", halves)
    fast = detect_fast(full, valid, nx, ny, bin_cm, halves)
    for a, b in zip(slow, fast):
        if not np.array_equal(np.sort(a), np.sort(b)):
            raise RuntimeError("detect_fast disagrees with analyze_arena.detect_fields")


class Curve:
    """Similarity against distance, as `an.Geometry.curve`, by FFT.

    `c[i, j]` is the similarity of place i in the first half and place j in the
    second. Its sum over all pairs at one displacement is a cross-correlation of
    the column-normalised maps, so one FFT per cell replaces the matrix of all
    pairs. Distance bins are `rint(d / bin)`, the same as `an.Geometry`."""

    def __init__(self, valid, nx, ny, bin_cm):
        self.valid_idx = np.flatnonzero(valid)
        self.nx, self.ny, self.bin_cm = nx, ny, bin_cm
        self.shape = (2 * nx, 2 * ny)
        dx = np.fft.fftfreq(2 * nx, 1.0 / (2 * nx))
        dy = np.fft.fftfreq(2 * ny, 1.0 / (2 * ny))
        self.dist = np.hypot(dx[:, None], dy[None, :]) * bin_cm
        self.k = np.rint(self.dist / bin_cm).astype(np.int64).ravel()
        self.nk = int(self.k.max()) + 1

    def _corr(self, a, b):
        fa = sfft.rfft2(a.reshape(-1, self.nx, self.ny), s=self.shape, workers=1)
        fb = sfft.rfft2(b.reshape(-1, self.nx, self.ny), s=self.shape, workers=1)
        return sfft.irfft2((np.conj(fa) * fb).sum(0), s=self.shape, workers=1)

    def __call__(self, ra, rb, kind):
        """`ra`, `rb`: (cells, valid bins). Returns distance, similarity, pairs."""
        a, b, good = an.prepare(ra, rb, kind)
        n_cells = a.shape[0]
        fa = np.zeros((n_cells, self.nx * self.ny))
        fb = np.zeros((n_cells, self.nx * self.ny))
        fg = np.zeros((1, self.nx * self.ny))
        idx = self.valid_idx[good]
        fa[:, idx] = a[:, good]
        fb[:, idx] = b[:, good]
        fg[0, idx] = 1.0
        cc = self._corr(fa, fb).ravel()
        gg = np.rint(self._corr(fg, fg)).ravel()
        n = np.bincount(self.k, weights=gg, minlength=self.nk)
        s = np.bincount(self.k, weights=cc, minlength=self.nk)
        dm = np.bincount(self.k, weights=self.dist.ravel() * gg, minlength=self.nk)
        ok = n > 0
        return dm[ok] / n[ok], s[ok] / n[ok], n[ok]


def curve_numbers(d, c, n):
    """Half-width, first distance at a tenth of the zero value, far level."""
    c0 = float(c[0])
    far = d > FAR_CM
    return dict(c0=c0,
                half_width_cm=an.first_crossing(d, c, 0.5 * c0),
                tenth_cm=an.first_crossing(d, c, 0.1 * c0),
                zero_crossing_cm=an.first_crossing(d, c, 0.0),
                far_level=float((c[far] * n[far]).sum() / n[far].sum() / c0),
                minimum=float(c.min() / c0))


def field_numbers(areas, valid_area):
    """The two fitted numbers and the per-cell arrays of one population."""
    flat = np.concatenate(areas) if len(areas) else np.zeros(0)
    count = np.array([len(a) for a in areas])
    cover = np.array([a.sum() for a in areas]) / valid_area
    mean_area = float(flat.mean()) if len(flat) else float("nan")
    return dict(areas=flat, count=count, cover=cover, mean_area=mean_area,
                fields_per_cell=float(count.mean()))


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------

def load_data(path, bin_cm, sigma_cm, speed):
    s = an.load_session(path)
    units, _, _, unit_info = an.select_units(s)
    counts, occ, nx, ny = an.bin_maps(s, units, bin_cm, speed)
    sig = sigma_cm / bin_cm
    floor_half = 0.1 * (bin_cm / 10.0) ** 2
    full, valid_full = an.smooth_rate(counts.sum(0), occ.sum(0), nx, ny, sig,
                                      2 * floor_half)
    ra, va = an.smooth_rate(counts[0], occ[0], nx, ny, sig, floor_half)
    rb, vb = an.smooth_rate(counts[1], occ[1], nx, ny, sig, floor_half)
    valid = va & vb & valid_full
    return dict(full=full, ra=ra, rb=rb, valid=valid, occ=occ, nx=nx, ny=ny,
                bin_cm=bin_cm, sig=sig, floor_half=floor_half,
                n_cells=len(units), unit_info=unit_info,
                valid_area=float(valid.sum() * bin_cm ** 2),
                arena_cm=[s["width"], s["height"]])


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------

class Model:
    def __init__(self, emb, data, noise, gain):
        self.emb, self.D, self.noise, self.gain = emb, data, noise, gain
        nx, ny = data["nx"], data["ny"]
        ix, iy = np.divmod(np.arange(nx * ny), ny)
        self.X = np.stack([ix, iy], 1)
        self.xs, self.ys = np.arange(nx), np.arange(ny)
        self.data_mean_rate = float(data["full"][:, data["valid"]].mean())
        self.cell_mean_rate = data["full"][:, data["valid"]].mean(1)

    def inputs_shared(self, r_cells, n_cells, seed):
        """(cells, bins) inputs of one population that shares its waves."""
        emb = self.emb
        n = emb.draw_frequencies(M_WAVES, r_cells, seed)
        z = emb.ideal_code(n, self.X)
        q = np.random.default_rng([seed, 1]).standard_normal((n_cells, 2 * M_WAVES))
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        return (np.sqrt(2.0 * M_WAVES) * (z @ q.T.astype(np.float32))).T.astype(
            np.float64)

    def inputs_independent(self, r_cells, n_cells, seed):
        """The same, each cell with its own waves. cos(ax + by) is expanded so
        that a cell costs two products of (nx, M) with (M, ny)."""
        emb = self.emb
        L = emb.L
        rng = np.random.default_rng([seed, 2])
        out = np.empty((n_cells, self.D["nx"], self.D["ny"]))
        for i in range(n_cells):
            n = emb.draw_frequencies(M_WAVES, r_cells, int(rng.integers(2 ** 31)))
            q = rng.standard_normal(2 * M_WAVES)
            q /= np.linalg.norm(q)
            a, b = q[:M_WAVES], q[M_WAVES:]
            px = 2 * np.pi * np.mod(np.outer(self.xs, n[:, 0]), L) / L
            py = 2 * np.pi * np.mod(np.outer(self.ys, n[:, 1]), L) / L
            cx, sx, cy, sy = np.cos(px), np.sin(px), np.cos(py), np.sin(py)
            out[i] = (cx * a + sx * b) @ cy.T + (cx * b - sx * a) @ sy.T
        return np.sqrt(2.0) * out.reshape(n_cells, -1)

    def population(self, r_m, theta, seed, shared=True):
        """Rate maps (whole session, two halves) of one model population."""
        D = self.D
        n_cells = D["n_cells"]
        r_cells = r_m * 100.0 / D["bin_cm"]
        u = (self.inputs_shared if shared else self.inputs_independent)(
            r_cells, n_cells, seed)
        rng = np.random.default_rng([seed, 3])
        if self.gain == "percell":
            g = rng.permutation(self.cell_mean_rate) / self.emb.mean_rate(theta)
        else:
            g = np.full(n_cells, self.data_mean_rate / self.emb.mean_rate(theta))
        rate = np.maximum(u - theta, 0.0) * g[:, None]
        counts = rate[None] * D["occ"][:, None, :]
        if self.noise == "poisson":
            counts = rng.poisson(counts).astype(np.float64)
        nx, ny, sig, fl = D["nx"], D["ny"], D["sig"], D["floor_half"]
        full, _ = an.smooth_rate(counts.sum(0), D["occ"].sum(0), nx, ny, sig, 2 * fl)
        ra, _ = an.smooth_rate(counts[0], D["occ"][0], nx, ny, sig, fl)
        rb, _ = an.smooth_rate(counts[1], D["occ"][1], nx, ny, sig, fl)
        return full, ra, rb

    def fields(self, r_m, theta, seed, shared=True):
        D = self.D
        full, ra, rb = self.population(r_m, theta, seed, shared)
        areas = detect_fast(full, D["valid"], D["nx"], D["ny"], D["bin_cm"], (ra, rb))
        return areas, (full, ra, rb)

    def fitted_numbers(self, r_m, theta, seeds):
        """Mean field area and fields per cell, pooled over populations."""
        total_area, n_fields, n_cells = 0.0, 0, 0
        for seed in seeds:
            areas, _ = self.fields(r_m, theta, seed)
            total_area += sum(a.sum() for a in areas)
            n_fields += sum(len(a) for a in areas)
            n_cells += len(areas)
        if n_fields == 0:
            return float("nan"), 0.0
        return total_area / n_fields, n_fields / n_cells


def fit(model, target_area, target_fpc, log):
    """Coarse grid, then Newton steps on (log r, theta)."""
    def residual(x, seeds):
        area, fpc = model.fitted_numbers(float(np.exp(x[0])), float(x[1]), seeds)
        if not np.isfinite(area) or fpc == 0:
            return np.array([5.0, 5.0]), area, fpc
        return np.array([np.log(area / target_area),
                         np.log(fpc / target_fpc)]), area, fpc

    r_grid = np.arange(0.15, 0.851, 0.1)
    t_grid = np.arange(0.0, 2.11, 0.3)
    loss = np.zeros((len(r_grid), len(t_grid)))
    g_area, g_fpc = np.zeros_like(loss), np.zeros_like(loss)
    for i, r in enumerate(r_grid):
        for j, t in enumerate(t_grid):
            f, g_area[i, j], g_fpc[i, j] = residual(np.array([np.log(r), t]), [1000])
            loss[i, j] = float((f ** 2).sum())
    i, j = np.unravel_index(np.argmin(loss), loss.shape)
    log(f"coarse grid best r {r_grid[i]:.2f} theta {t_grid[j]:.2f} "
        f"loss {loss[i, j]:.4f}")
    # Local minima of the coarse grid, to see whether the answer is unique.
    minima = []
    for a in range(len(r_grid)):
        for b in range(len(t_grid)):
            nb = loss[max(a - 1, 0):a + 2, max(b - 1, 0):b + 2]
            if loss[a, b] <= nb.min() and loss[a, b] < 0.05:
                minima.append(dict(r_m=float(r_grid[a]), theta=float(t_grid[b]),
                                   loss=float(loss[a, b])))

    seeds = list(range(2000, 2008))
    x = np.array([np.log(r_grid[i]), t_grid[j]])
    h = np.array([0.10, 0.20])
    lo, hi = np.array([np.log(0.08), -0.5]), np.array([np.log(1.2), 2.6])
    best, jac = None, None
    trace, evals = [], []
    for it in range(7):
        f, area, fpc = residual(x, seeds)
        evals.append((x.copy(), f.copy()))
        if it in (0, 2):
            # Slope by forward differences, kept for the following steps.
            jac = np.zeros((2, 2))
            for k in range(2):
                xp = x.copy()
                xp[k] += h[k]
                fp_ = residual(xp, seeds)[0]
                evals.append((xp, fp_))
                jac[:, k] = (fp_ - f) / h[k]
        err = float(np.abs(f).max())
        trace.append(dict(r_m=float(np.exp(x[0])), theta=float(x[1]),
                          area=area, fields_per_cell=fpc, max_log_error=err))
        log(f"newton {it}: r {np.exp(x[0]):.4f} theta {x[1]:.4f} "
            f"area {area:.0f} fpc {fpc:.3f} err {err:.4f}")
        if best is None or err < best[0]:
            best = (err, x.copy())
        if err < 0.006:
            break
        step = -np.linalg.solve(jac, f)
        step = np.clip(step, [-0.2, -0.35], [0.2, 0.35])
        x = np.clip(x + step, lo, hi)
    err, x = best
    # A plane through every evaluation near the best one, and its root. With
    # Poisson counts the evaluations are noisy and this averages over them.
    xs = np.array([e[0] for e in evals])
    fs = np.array([e[1] for e in evals])
    near = (np.abs(xs[:, 0] - x[0]) < 0.25) & (np.abs(xs[:, 1] - x[1]) < 0.45)
    if near.sum() >= 5:
        design = np.column_stack([np.ones(near.sum()), xs[near] - x])
        coef = np.linalg.lstsq(design, fs[near], rcond=None)[0]
        plane_jac = coef[1:].T
        if abs(np.linalg.det(plane_jac)) > 1e-3:
            shift = -np.linalg.solve(plane_jac, coef[0])
            if np.abs(shift).max() < 0.1:
                x, jac = x + shift, plane_jac
                log(f"plane through {int(near.sum())} evaluations: "
                    f"r {np.exp(x[0]):.4f} theta {x[1]:.4f}")
    return dict(r_m=float(np.exp(x[0])), theta=float(x[1]),
                best_newton_max_log_error=err,
                jacobian=jac.tolist(), newton=trace, coarse_minima=minima,
                coarse=dict(r_m=r_grid.tolist(), theta=t_grid.tolist(),
                            loss=loss.tolist(), area=g_area.tolist(),
                            fields_per_cell=g_fpc.tolist()))


def predict(model, curve, r_m, theta, seeds, shared, kinds):
    """Unfitted quantities of `len(seeds)` populations at fixed (r, theta)."""
    D = model.D
    valid = D["valid"]
    pops = []
    for seed in seeds:
        areas, (full, ra, rb) = model.fields(r_m, theta, seed, shared)
        fn = field_numbers(areas, D["valid_area"])
        row = dict(areas=fn["areas"], count=fn["count"], cover=fn["cover"],
                   mean_area=fn["mean_area"], fields_per_cell=fn["fields_per_cell"],
                   curves={})
        for kind in kinds:
            d, c, n = curve(ra[:, valid], rb[:, valid], kind)
            row["curves"][kind] = (d, c, n)
        pops.append(row)
    return pops


# ----------------------------------------------------------------------------
# Comparisons
# ----------------------------------------------------------------------------

def diam(area):
    return 2.0 * np.sqrt(np.asarray(area) / np.pi)


def ks_block(data, pops_values):
    """Two-sample KS of the data against the pooled model, with the same
    statistic for each model population against the other populations."""
    pooled = np.concatenate(pops_values)
    res = stats.ks_2samp(data, pooled)
    ref = []
    for i, v in enumerate(pops_values):
        rest = np.concatenate([w for j, w in enumerate(pops_values) if j != i])
        ref.append(stats.ks_2samp(v, rest).statistic)
    ref = np.array(ref)
    return dict(ks=float(res.statistic), ks_p=float(res.pvalue),
                ks_model_populations_p5_p50_p95=np.quantile(
                    ref, [0.05, 0.5, 0.95]).tolist(),
                share_of_model_populations_with_larger_ks=float(
                    (ref >= res.statistic).mean()))


def quantile_block(data, pops_values, qs=(0.1, 0.25, 0.5, 0.75, 0.9)):
    pooled = np.concatenate(pops_values)
    dq = np.quantile(data, qs)
    mq = np.quantile(pooled, qs)
    per_pop = np.array([np.quantile(v, qs) for v in pops_values])
    return dict(quantiles=list(qs), data=dq.tolist(), model=mq.tolist(),
                model_populations_p5=np.quantile(per_pop, 0.05, 0).tolist(),
                model_populations_p95=np.quantile(per_pop, 0.95, 0).tolist(),
                ratio_data_over_model=(dq / np.where(mq > 0, mq, np.nan)).tolist())


def curve_block(curves_data, pops, kind, analytic=None):
    """Data and model curves of one similarity, each divided by its value at
    zero distance, and the numbers read from them."""
    d, c, n = curves_data[kind]
    out = dict(distance_cm=d.tolist(), n_pairs=n.tolist(),
               data=(c / c[0]).tolist(), data_numbers=curve_numbers(d, c, n))
    norm = np.array([p["curves"][kind][1] / p["curves"][kind][1][0] for p in pops])
    nums = [curve_numbers(*p["curves"][kind]) for p in pops]
    out.update(model_mean=norm.mean(0).tolist(),
               model_p5=np.quantile(norm, 0.05, 0).tolist(),
               model_p95=np.quantile(norm, 0.95, 0).tolist(),
               model_sd=norm.std(0).tolist())
    out["model_numbers"] = {
        key: dict(mean=float(np.nanmean([q[key] for q in nums])),
                  p5=float(np.nanquantile([q[key] for q in nums], 0.05)),
                  p95=float(np.nanquantile([q[key] for q in nums], 0.95)),
                  share_without_crossing=float(
                      np.mean(~np.isfinite([q[key] for q in nums]))))
        for key in nums[0]}
    out["model_mean_curve_numbers"] = curve_numbers(d, norm.mean(0), n)
    if analytic is not None:
        out["analytic"] = analytic(d).tolist()
        out["analytic_numbers"] = curve_numbers(d, analytic(d), n)
    return out, norm


def tail_block(blk, norm):
    """How far the data's curve sits above the model's beyond the half-width."""
    d = np.array(blk["distance_cm"])
    data, mean = np.array(blk["data"]), np.array(blk["model_mean"])
    p5, p95, sd = (np.array(blk[k]) for k in ("model_p5", "model_p95", "model_sd"))
    out = dict(at_distance=[])
    for x in (25, 50, 75, 100, 125, 150, 200, 250, 300):
        row = dict(distance_cm=x, data=float(np.interp(x, d, data)),
                   model_mean=float(np.interp(x, d, mean)),
                   model_p5=float(np.interp(x, d, p5)),
                   model_p95=float(np.interp(x, d, p95)))
        row["data_minus_model"] = row["data"] - row["model_mean"]
        row["in_model_sd"] = row["data_minus_model"] / float(np.interp(x, d, sd))
        if "analytic" in blk:
            row["analytic"] = float(np.interp(x, d, np.array(blk["analytic"])))
        out["at_distance"].append(row)
    wd = blk["data_numbers"]["half_width_cm"]
    wm = blk["model_mean_curve_numbers"]["half_width_cm"]
    out["in_own_half_widths"] = [
        dict(multiple=m, data=float(np.interp(m * wd, d, data)),
             model=float(np.interp(m * wm, d, mean)))
        for m in (0.5, 1.5, 2.0, 2.5, 3.0, 4.0)]
    # Area between the curves from the data's half-width to 150 cm, on a 1 cm grid.
    grid = np.arange(wd, 150.0 + 1e-9, 1.0)
    gd, gm = np.interp(grid, d, data), np.interp(grid, d, mean)
    out["area_half_width_to_150cm"] = dict(
        data_cm=float(gd.sum()), model_cm=float(gm.sum()),
        ratio=float(gd.sum() / gm.sum()))
    per_pop = np.array([np.interp(grid, d, row).sum() for row in norm])
    out["area_half_width_to_150cm"]["model_populations_p5_p95"] = np.quantile(
        per_pop, [0.05, 0.95]).tolist()
    above = (data > p95) & (d <= 300)
    below = (data < p5) & (d <= 300)
    out["distances_above_model_p95_cm"] = d[above].round(1).tolist()
    out["distances_below_model_p5_cm"] = d[below].round(1).tolist()
    i = int(np.argmax(np.where(d <= 300, data - mean, -np.inf)))
    out["largest_excess"] = dict(distance_cm=float(d[i]),
                                 data_minus_model=float(data[i] - mean[i]))
    return out


def compare(data_fn, data_curves, pops, valid_area, analytic, kinds):
    """Everything that was not fitted, data against one set of populations."""
    out = {}
    out["fitted_numbers"] = dict(
        mean_field_area_cm2=dict(
            data=data_fn["mean_area"],
            model_mean=float(np.mean([p["mean_area"] for p in pops])),
            model_sd=float(np.std([p["mean_area"] for p in pops]))),
        fields_per_cell=dict(
            data=data_fn["fields_per_cell"],
            model_mean=float(np.mean([p["fields_per_cell"] for p in pops])),
            model_sd=float(np.std([p["fields_per_cell"] for p in pops]))))
    pooled_area = np.concatenate([p["areas"] for p in pops])
    out["fitted_numbers"]["mean_field_area_cm2"]["model_pooled"] = float(
        pooled_area.mean())
    out["fitted_numbers"]["field_diameter_cm"] = dict(
        data=float(diam(data_fn["mean_area"])),
        model_pooled=float(diam(pooled_area.mean())))

    # b. Field size as the diameter of the disc with the field's area.
    dd = diam(data_fn["areas"])
    md = [diam(p["areas"]) for p in pops]
    edges = np.arange(0.0, 340.1, 10.0)
    b = dict(variable="equivalent diameter 2 sqrt(area / pi), cm",
             n_data=int(len(dd)), n_model=int(sum(len(v) for v in md)),
             hist_edges_cm=edges.tolist(),
             hist_data=np.histogram(dd, edges)[0].tolist(),
             hist_model=np.histogram(np.concatenate(md), edges)[0].tolist(),
             data_diameters_cm=np.sort(dd).round(2).tolist(),
             model_diameters_cm=np.sort(np.concatenate(md)).round(2).tolist())
    b.update(ks_block(dd, md))
    b["diameter"] = quantile_block(dd, md)
    b["area"] = quantile_block(data_fn["areas"], [p["areas"] for p in pops])
    b["mean_of_diameters_cm"] = dict(data=float(dd.mean()),
                                     model=float(np.concatenate(md).mean()))
    b["share_of_fields_at_minimum_size_to_30cm"] = dict(
        data=float((dd < 30).mean()), model=float((np.concatenate(md) < 30).mean()))
    out["field_size"] = b

    # c. Fields per cell, zero included.
    kmax = int(max(data_fn["count"].max(), max(p["count"].max() for p in pops)))
    hd = np.bincount(data_fn["count"], minlength=kmax + 1) / len(data_fn["count"])
    hp = np.array([np.bincount(p["count"], minlength=kmax + 1) / len(p["count"])
                   for p in pops])
    hm = hp.mean(0)
    tv_ref = []
    for i in range(len(pops)):
        rest = np.delete(hp, i, 0).mean(0)
        tv_ref.append(0.5 * np.abs(hp[i] - rest).sum())
    pc = np.concatenate([p["count"] for p in pops])
    out["fields_per_cell"] = dict(
        values=list(range(kmax + 1)), data_share=hd.tolist(),
        model_share=hm.tolist(),
        model_share_p5=np.quantile(hp, 0.05, 0).tolist(),
        model_share_p95=np.quantile(hp, 0.95, 0).tolist(),
        total_variation=float(0.5 * np.abs(hd - hm).sum()),
        total_variation_model_populations_p5_p50_p95=np.quantile(
            tv_ref, [0.05, 0.5, 0.95]).tolist(),
        share_of_model_populations_with_larger_tv=float(
            (np.array(tv_ref) >= 0.5 * np.abs(hd - hm).sum()).mean()),
        share_without_field=dict(
            data=float(hd[0]), model=float(hm[0]),
            model_p5=float(np.quantile(hp[:, 0], 0.05)),
            model_p95=float(np.quantile(hp[:, 0], 0.95))),
        variance=dict(data=float(data_fn["count"].var()), model=float(pc.var())),
        largest=dict(data=int(data_fn["count"].max()), model=int(pc.max())),
        **{k: v for k, v in ks_block(data_fn["count"],
                                     [p["count"] for p in pops]).items()})

    # d. Share of the valid arena inside a cell's fields.
    mc = [p["cover"] for p in pops]
    edges = np.linspace(0.0, 1.0, 41)
    d_blk = dict(variable="summed field area of the cell / valid area",
                 hist_edges=edges.tolist(),
                 hist_data=np.histogram(data_fn["cover"], edges)[0].tolist(),
                 hist_model=np.histogram(np.concatenate(mc), edges)[0].tolist(),
                 data_values=np.sort(data_fn["cover"]).round(4).tolist(),
                 model_values=np.sort(np.concatenate(mc)).round(4).tolist(),
                 mean=dict(data=float(data_fn["cover"].mean()),
                           model=float(np.concatenate(mc).mean()),
                           model_populations_p5_p95=np.quantile(
                               [v.mean() for v in mc], [0.05, 0.95]).tolist()),
                 sd=dict(data=float(data_fn["cover"].std()),
                         model=float(np.concatenate(mc).std())),
                 share_above_half=dict(
                     data=float((data_fn["cover"] > 0.5).mean()),
                     model=float((np.concatenate(mc) > 0.5).mean())))
    d_blk.update(ks_block(data_fn["cover"], mc))
    d_blk["quantile"] = quantile_block(data_fn["cover"], mc)
    out["coverage_per_cell"] = d_blk

    # a. Similarity curves.
    out["similarity"] = {}
    for kind in kinds:
        blk, norm = curve_block(data_curves, pops, kind,
                                analytic if kind == "zcell" else None)
        blk["tail"] = tail_block(blk, norm)
        out["similarity"][kind] = blk
    return out


def bootstrap_parameters(areas, jac, r_m, theta, rng, n_boot=2000):
    """Spread of (r, theta) from resampling the recorded cells, through the
    local slope of the simulated numbers."""
    count = np.array([len(a) for a in areas])
    total = np.array([a.sum() for a in areas])
    idx = rng.integers(0, len(areas), size=(n_boot, len(areas)))
    nf, ta = count[idx].sum(1), total[idx].sum(1)
    f = np.stack([np.log(ta / nf) - np.log(total.sum() / count.sum()),
                  np.log(nf / count.sum())], 1)
    dx = np.linalg.solve(np.array(jac), f.T).T
    r = r_m * np.exp(dx[:, 0])
    t = theta + dx[:, 1]
    return dict(r_m_p2_5_p97_5=np.quantile(r, [0.025, 0.975]).tolist(),
                theta_p2_5_p97_5=np.quantile(t, [0.025, 0.975]).tolist(),
                r_m_sd=float(r.std()), theta_sd=float(t.std()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("extract")
    ap.add_argument("out_dir")
    ap.add_argument("--label", required=True)
    ap.add_argument("--emb-dir", required=True)
    ap.add_argument("--maps", default="4:8")
    ap.add_argument("--noise", default="none", choices=("none", "poisson"))
    ap.add_argument("--gain", default="common", choices=("common", "percell"))
    ap.add_argument("--pops", type=int, default=24)
    ap.add_argument("--speed", type=float, default=10.0)
    ap.add_argument("--no-indep", action="store_true")
    ap.add_argument("--fixed", default=None, metavar="R_M,THETA",
                    help="skip the fit and predict at these parameters")
    ap.add_argument("--tag", default="", help="suffix of the output file name")
    ap.add_argument("--earlier", default=None,
                    help="JSON of analyze_arena.py for this recording, to check "
                         "that the data numbers are reproduced")
    args = ap.parse_args()
    sys.path.insert(0, args.emb_dir)
    import emb

    t0 = time.time()

    def log(msg):
        print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)

    bin_cm, sigma_cm = (float(v) for v in args.maps.split(":"))
    maps = f"bin{bin_cm:g}_sigma{sigma_cm:g}"
    D = load_data(args.extract, bin_cm, sigma_cm, args.speed)
    valid, nx, ny = D["valid"], D["nx"], D["ny"]
    halves = (D["ra"], D["rb"])
    check_detector(D["full"], valid, nx, ny, bin_cm, halves)
    areas = detect_fast(D["full"], valid, nx, ny, bin_cm, halves)
    data_fn = field_numbers(areas, D["valid_area"])
    summary = an.field_summary([list(a) for a in areas], D["valid_area"], emb)
    log(f"{args.label} {maps}: {D['n_cells']} cells, {summary['n_fields']} fields, "
        f"mean area {data_fn['mean_area']:.0f} cm2, "
        f"{data_fn['fields_per_cell']:.3f} fields per cell")

    kinds = ("zcell", "pearson")
    curve = Curve(valid, nx, ny, bin_cm)
    data_curves = {k: curve(D["ra"][:, valid], D["rb"][:, valid], k) for k in kinds}

    checks = {}
    if args.earlier:
        with open(args.earlier) as fh:
            old = json.load(fh)["configs"][maps]
        fs = old["fields"]["peak20"]["all_cells"]
        checks["n_fields_earlier"] = fs["n_fields"]
        checks["n_fields_now"] = summary["n_fields"]
        checks["mean_field_area_difference_cm2"] = (
            data_fn["mean_area"] - fs["mean_field_area_cm2"])
        for k in kinds:
            oc = np.array(old["similarity"][k]["curve"]["similarity"])
            checks[f"curve_{k}_largest_difference"] = float(
                np.abs(oc - data_curves[k][1]).max())
        log(f"against the earlier file: {checks}")

    model = Model(emb, D, args.noise, args.gain)
    # The fast detector must also agree on a model population.
    full, ra, rb = model.population(0.4, 1.0, 1)
    check_detector(full, valid, nx, ny, bin_cm, (ra, rb))

    if args.fixed:
        r_m, theta = (float(v) for v in args.fixed.split(","))
        fitted = dict(r_m=r_m, theta=theta, fixed_not_fitted=True)
    else:
        fitted = fit(model, data_fn["mean_area"], data_fn["fields_per_cell"], log)
        r_m, theta = fitted["r_m"], fitted["theta"]
        fitted["bootstrap_over_cells"] = bootstrap_parameters(
            areas, fitted["jacobian"], r_m, theta, np.random.default_rng(0))
    fitted["active_share"] = float(emb.Q(theta))
    fitted["gain_hz_per_unit"] = model.data_mean_rate / float(emb.mean_rate(theta))
    fitted["analytic_inversion"] = dict(
        r_m=summary["r_cm"] / 100.0, theta=summary["theta"],
        active_share=summary["active_share"])
    if not args.fixed:
        # What the processed model gives at the analytic parameters.
        area_a, fpc_a = model.fitted_numbers(
            summary["r_cm"] / 100.0, summary["theta"], list(range(3000, 3008)))
        fitted["analytic_inversion"]["simulated_mean_field_area_cm2"] = area_a
        fitted["analytic_inversion"]["simulated_fields_per_cell"] = fpc_a
        log(f"model at the analytic parameters: area {area_a:.0f} fpc {fpc_a:.3f}")
    log(f"fit r {r_m:.4f} m theta {theta:.4f} share {fitted['active_share']:.4f}; "
        f"analytic r {summary['r_cm'] / 100:.4f} theta {summary['theta']:.4f}")

    tm = emb.ThresholdMap(theta)
    r_cm = 100.0 * r_m

    def analytic(d):
        return tm.pearson(np.exp(-np.asarray(d) ** 2 / (2.0 * r_cm ** 2)))

    rho10 = optimize.brentq(lambda x: tm.pearson(x) - 0.1, 1e-12, 1 - 1e-9)
    analytic_numbers = dict(half_width_cm=tm.w_over_r() * r_cm,
                            tenth_cm=float(np.sqrt(-2 * np.log(rho10)) * r_cm),
                            field_diameter_cm=float(emb.field_diameter(theta) * r_cm),
                            fields_per_cell=float(
                                emb.field_density(theta) / r_cm ** 2 * D["valid_area"]))

    res = dict(label=args.label, maps=maps, bin_cm=bin_cm, sigma_cm=sigma_cm,
               noise=args.noise, gain=args.gain, n_cells=D["n_cells"],
               arena_cm=D["arena_cm"], valid_area_m2=D["valid_area"] / 1e4,
               n_waves=M_WAVES, n_populations=args.pops,
               data_mean_rate_hz=model.data_mean_rate,
               data=dict(n_fields=summary["n_fields"],
                         cells_with_field=summary["cells_with_field"],
                         mean_field_area_cm2=data_fn["mean_area"],
                         field_diameter_cm=summary["field_diameter_cm"],
                         fields_per_cell=data_fn["fields_per_cell"],
                         active_share_in_fields=summary["active_share"]),
               checks=checks, fit=fitted, analytic_numbers=analytic_numbers)

    seeds = list(range(5000, 5000 + args.pops))
    pops = predict(model, curve, r_m, theta, seeds, True, kinds)
    res["shared_waves"] = compare(data_fn, data_curves, pops, D["valid_area"],
                                  analytic, kinds)
    log("shared-wave populations done")
    if not args.no_indep:
        pops_i = predict(model, curve, r_m, theta, seeds, False, kinds)
        res["independent_cells"] = compare(data_fn, data_curves, pops_i,
                                           D["valid_area"], analytic, kinds)
        log("independent-cell populations done")

    part_dir = os.path.join(args.out_dir, "parts")
    os.makedirs(part_dir, exist_ok=True)
    path = os.path.join(
        part_dir, f"{args.label}_{maps}_{args.noise}_{args.gain}{args.tag}.json")
    with open(path, "w") as fh:
        json.dump(res, fh)
    sw = res["shared_waves"]
    log(f"fitted numbers, fresh populations: {sw['fitted_numbers']}")
    for kind in kinds:
        blk = sw["similarity"][kind]
        log(f"{kind}: data {blk['data_numbers']}")
        log(f"{kind}: model {blk['model_mean_curve_numbers']}")
    log(f"wrote {path}")


if __name__ == "__main__":
    main()
