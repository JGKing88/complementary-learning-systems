"""Figure 3 of the reduced draft: field sizes in grid periods.

Run from the repo root:
    python paper/embedding/fig3g_grid_periods.py           (reuses stored simulations)
    python paper/embedding/fig3g_grid_periods.py --sim     (reruns them, about a minute)

Panels
  a  our code: the distribution of field lengths on a track, in units of the
     largest grid period (13 cells here), at four half-widths and three active
     shares. Fields are runs above threshold along rows of whole-torus unit
     maps. White dots are means. On the right, the mean field length of CA3 at
     three dorsoventral levels on an 18 m track (Kjelstrup et al. 2008), with
     the largest grid period taken as 3.7 m (marker; Brun et al. 2008) and as
     10 m to 2.7 m (line).
  b  the grid spacing a direct readout of grid cells would need to give each
     rat recording's fields, against measured rat grid spacings: five modules
     in boxes (Stensola et al. 2012) and the intermediate and ventral sites on
     the 18 m track (Brun et al. 2008).

Panel b rests on one inequality. A random projection of a population gives each
cell an input whose covariance is the population's kernel. For grid cells on a
hexagonal lattice of spacing lam, with the mean rate removed, that kernel has
correlation length at most sqrt(3) lam / (2 sqrt(2) pi) = 0.195 lam, with
equality when each grid cell's tuning has only the lowest harmonics. A recording
whose fields imply a correlation length r therefore needs lam >= r / 0.195.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import optimize
from scipy.stats import gaussian_kde

sys.path.insert(0, str(Path(__file__).resolve().parent))
import emb
import figstyle as fs

Q, QINV = emb.Q, emb.QINV
L = emb.L
PERIOD = float(max(emb.PERIODS))               # largest grid period of the model, cells
SIGMA_MAX = np.sqrt(3) / (2 * np.sqrt(2) * np.pi)   # correlation length over hexagonal spacing
W_SET = [0.5, 1.0, 2.0, 4.0]                   # half-widths, largest grid periods
F_SET = [0.26, 0.10, 0.02]
N_UNITS, M, ROW_STEP = 10, 512, 39
STORE = fs.FIGDIR / "fig3g_field_lengths.json"
_c = {}


def c(theta):
    key = round(float(theta), 4)
    if key not in _c:
        _c[key] = emb.ThresholdMap(theta).w_over_r()
    return _c[key]


def run_lengths(mask_rows):
    """Lengths of the runs of True along each circular row."""
    out = []
    for a in mask_rows:
        if a.all() or not a.any():
            continue
        a = np.roll(a, -int(np.argmin(a)))            # start on a False
        d = np.diff(a.astype(np.int8))
        start, stop = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
        if stop.size < start.size:                     # last run reaches the end of the row
            stop = np.append(stop, a.size - 1)
        out.extend((stop - start).tolist())
    return np.array(out, dtype=float)


def simulate():
    rng = np.random.default_rng(0)
    res = {}
    for w in W_SET:
        for f in F_SET:
            th = QINV(f)
            r = w * PERIOD / c(th)
            n = emb.draw_frequencies(M, r, seed=0)
            lens = []
            for _ in range(N_UNITS):
                q = rng.standard_normal(2 * M)
                q /= np.linalg.norm(q)
                lens.append(run_lengths(emb.unit_map(n, q)[::ROW_STEP] > th))
            lens = np.concatenate(lens) / PERIOD
            res[f"{w:g}|{f:g}"] = dict(
                r_cells=float(r), n_fields=int(lens.size), mean=float(lens.mean()),
                mean_theory=float(emb.field_length_1d(th) * r / PERIOD),
                quantiles=[float(v) for v in np.percentile(lens, [5, 25, 50, 75, 95])],
                log10_lengths=[round(float(v), 3) for v in np.log10(lens)])
            print(f"w {w:g}  f {f:g}  r {r:5.1f}  fields {lens.size:5d}  mean {lens.mean():.3f}"
                  f"  theory {res[f'{w:g}|{f:g}']['mean_theory']:.3f}")
    STORE.write_text(json.dumps(res))
    return res


sim = simulate() if "--sim" in sys.argv or not STORE.exists() else json.loads(STORE.read_text())


def from_track(length, rate):
    theta = QINV(length * rate)
    return length / emb.field_length_1d(theta), theta


def rate_from_count_among_active(count, track, length):
    mu = optimize.brentq(lambda m: m / (1 - np.exp(-m)) - count, 1e-6, 50)
    return mu / (track + length)


# CA3 on the 18 m track: mean field length (m), fields per direction among active cells
CA3 = {"dorsal": (0.98, 1.5), "intermediate": (3.73, 1.7), "ventral": (5.52, 1.6)}
LAM_MEASURED, LAM_RANGE = 3.70, (10.0, 2.69)
MODULES = [(0.39, 0.49), (0.48, 0.60), (0.65, 0.93), (0.97, 1.28), (1.36, 1.72)]
TRACK_BAND, ESTIMATE = (2.02, 3.70), 10.0
S2 = np.sqrt(2.0)       # Mainali et al. report a filter width sigma; r = sqrt(2) sigma
ARENAS = {0.5: S2 * 0.1, 2.2: S2 * 0.2, 8.2: S2 * 0.3, 18.6: S2 * 0.4}   # area (m^2): r (m)

out = {"a": {k: {a: b for a, b in v.items() if a != "log10_lengths"} for k, v in sim.items()},
       "a_ca3_field_over_period": {}, "b_spacing_needed_m": {},
       "sigma_max_over_spacing": float(SIGMA_MAX)}

fs.apply()
fig = plt.figure(figsize=(7.0, 2.9))
ax = fig.add_axes([0.07, 0.17, 0.42, 0.74])
bx = fig.add_axes([0.72, 0.17, 0.27, 0.66])

# -- a: distributions of field length ----------------------------------------------
cols = dict(zip(F_SET, fs.ramp(fs.ORANGE, len(F_SET), lo=0.62)[::-1]))
grid = np.linspace(-1.6, 1.62, 220)
for i, w in enumerate(W_SET):
    for j, f in enumerate(F_SET):
        d = sim[f"{w:g}|{f:g}"]
        v = np.array(d["log10_lengths"])
        dens = gaussian_kde(v, bw_method=0.25)(grid)
        dens = dens / dens.max() * 0.13
        keep = dens > 0.004
        x0 = i + (j - 1) * 0.29
        ax.fill_betweenx(grid[keep], x0 - dens[keep], x0 + dens[keep], color=cols[f], lw=0,
                         zorder=2, label=f"{100 * f:g}%" if i == 0 else None)
        ax.plot([x0], [np.log10(d["mean"])], "o", ms=2.6, color="white", mec=fs.INK, mew=0.5,
                zorder=3)
ax.legend(loc="upper left", fontsize=6.3, title="active", title_fontsize=6.3, handlelength=1.0,
          labelspacing=0.2, borderaxespad=0.3)
x_ca3 = {"dorsal": 4.3, "intermediate": 5.05, "ventral": 5.8}
for name, (length, _) in CA3.items():
    xc = x_ca3[name]
    ax.plot([xc, xc], np.log10([length / LAM_RANGE[0], length / LAM_RANGE[1]]), color=fs.INK,
            lw=0.9, zorder=3)
    ax.plot([xc], [np.log10(length / LAM_MEASURED)], "o", ms=4.6, color=fs.INK, mec="white",
            mew=0.6, zorder=4)
    out["a_ca3_field_over_period"][name] = dict(at_3p7m=float(length / LAM_MEASURED),
                                                at_10m=float(length / 10.0),
                                                at_2p7m=float(length / LAM_RANGE[1]))
ax.axvline(3.75, color=fs.RULE, lw=0.8, zorder=0)
ax.set_xticks(list(range(len(W_SET))) + list(x_ca3.values()))
ax.set_xticklabels([f"{w:g}" for w in W_SET] + ["dorsal", "interm.", "ventral"], fontsize=6.8)
ax.text(1.5, -0.15, r"half-width $w$ (largest grid periods)", transform=ax.get_xaxis_transform(),
        ha="center", va="top", fontsize=8)
ax.text(5.05, -0.15, "CA3, 18 m track", transform=ax.get_xaxis_transform(), ha="center",
        va="top", fontsize=8)
ax.set_xlim(-0.55, 6.2)
ax.set_ylim(-1.45, 1.62)
ax.set_yticks([-1, 0, 1])
ax.set_yticklabels(["0.1", "1", "10"])
ax.set_yticks(np.log10([0.05, 0.2, 0.3, 0.5, 2, 3, 5, 20]), minor=True)
ax.set_ylabel("field length (largest grid periods)")
ax.set_title("field sizes of the code, in grid periods", loc="left", pad=3)
fs.panel_label(ax, "a", dx=-0.14, dy=1.06)

# -- b: the grid spacing a direct readout would need ---------------------------------
rows = []
CA3FIT = json.loads((fs.FIGDIR / "ca3_track_fit.json").read_text())
for name in CA3:
    rr = [CA3FIT[name][k]["r_m"] for k in ("widest_field", "all_fields", "analytic_inversion")]
    rows.append((f"rat CA3 {name}, 18 m track", (min(rr), max(rr)), fs.INK))   # three ways of fitting
r48, _ = from_track(0.65, 0.074)
rows.append(("rat CA1, 48 m track", (r48, r48), fs.BLUE))
rows.append(("rat CA1, 3.5 x 2.5 m arena", (0.32, 0.64), fs.BLUE))   # two smoothings
for area, r in ARENAS.items():
    rows.append((f"rat CA1, {area} m$^2$ arena", (r / S2, r), fs.BLUE))        # two readings
rows.sort(key=lambda q: -q[1][1])
y = np.arange(len(rows))[::-1]
top = len(rows) - 0.35
for i, (lo, hi) in enumerate(MODULES):
    bx.axvspan(lo, hi, color=fs.RULE, alpha=0.95 if i < 4 else 0.5, lw=0, zorder=0)
bx.axvspan(*TRACK_BAND, color=fs.RULE, alpha=0.95, lw=0, zorder=0)
bx.axvline(ESTIMATE, color=fs.INK_MUTED, lw=0.9, ls=(0, (3, 2)), zorder=0)
for xc, s in ((np.sqrt(0.39 * 1.72), "modules 1 to 5,\nboxes"),
              (np.sqrt(TRACK_BAND[0] * TRACK_BAND[1]), "18 m\ntrack"), (ESTIMATE, "estimated")):
    bx.text(xc, top + 0.25, s, fontsize=6, ha="center", va="bottom", color=fs.INK_2,
            linespacing=1.0)
for yi, (name, (lo, hi), col) in zip(y, rows):
    if hi / lo > 1.08:
        bx.plot([lo / SIGMA_MAX, hi / SIGMA_MAX], [yi, yi], color=col, lw=3,
                solid_capstyle="butt", zorder=4)
    else:
        bx.plot([lo / SIGMA_MAX], [yi], "|", color=col, ms=7, mew=2.2, zorder=4)
    out["b_spacing_needed_m"][name] = [float(lo / SIGMA_MAX), float(hi / SIGMA_MAX)]
bx.set_yticks(y)
bx.set_yticklabels([q[0] for q in rows], fontsize=6.5)
bx.set_xscale("log")
bx.set_xlim(0.3, 30)
bx.set_xticks([0.3, 1, 3, 10, 30])
bx.set_xticklabels(["0.3", "1", "3", "10", "30"])
bx.set_ylim(-0.7, top)
bx.set_xlabel("grid spacing a direct\nreadout would need (m)")
bx.tick_params(axis="y", length=0)
bx.spines["left"].set_visible(False)
fs.panel_label(bx, "b", dx=-0.98, dy=1.2)

fs.save(fig, "fig3g_grid_periods")
(fs.FIGDIR / "fig3g_numbers.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: out[k] for k in ("a_ca3_field_over_period", "b_spacing_needed_m")}, indent=1))
