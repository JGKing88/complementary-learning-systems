"""Figure 1: the ideal code, its kernel, and how accurate it is.

Run from the repo root:
    python paper/embedding/fig1_ideal_code.py

Panels
  a  similarity against distance for the grid code, the scaffold's
     hippocampal layer and the ideal code
  b  the ideal code at three r
  c  frozen kernel error against distance, three M, with (1 - k^2)/sqrt(2M)
  d  largest far similarity against M, with the excursion estimate and the
     Hoeffding bound
  e  position error of the maximum-similarity decoder against unit noise
  f  error of the direction to a goal against distance, four noise levels
The numbers quoted in the text are written to figures/fig1_numbers.json.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import optimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import emb
import figstyle as fs
from analysis.hopfield_probe.encode import grid_codes

L, LAM = emb.L, emb.LAM
rng = np.random.default_rng(0)
out = {}


# -- a: populations ----------------------------------------------------------
def population_kernel(encode, dists, n_ref=300, n_dir=8):
    ref = rng.integers(0, L, size=(n_ref, 2))
    A = encode(ref)
    res = []
    for d in dists:
        acc = []
        for off in emb.ring_offsets(d, n_dir, rng):
            acc.append(emb.cosine_rows(A, encode(ref + off)))
        res.append(np.mean(acc))
    return np.array(res)


def enc_grid(X):
    return grid_codes(list(emb.PERIODS), X[:, 0], X[:, 1], 0.25)


W_hpc = (np.random.default_rng(1).standard_normal((400, 434))
         * (np.random.default_rng(2).random((400, 434)) < 0.5))


def enc_hpc(X):
    g = grid_codes(list(emb.PERIODS), X[:, 0], X[:, 1], 0.0)
    return np.maximum(g @ W_hpc.T - 2.0, 0.0)


n16 = emb.draw_frequencies(512, 16.0, seed=0)


def enc_ideal(X):
    return emb.ideal_code(n16, X)


dists = np.arange(0, 97, 1)
pops = {
    "grid": population_kernel(enc_grid, dists),
    "hpc": population_kernel(enc_hpc, dists),
    "ideal": population_kernel(enc_ideal, dists),
}
out["a_half_width_cells"] = {
    k: float(dists[np.argmax(v < 0.5 * (1 + v[40:].mean()))]) for k, v in pops.items()}


# -- b: three r --------------------------------------------------------------
def radial_profile(K, dmax):
    """Mean, min and max of K over rings of integer radius."""
    ax = np.minimum(np.arange(L), L - np.arange(L))
    half = int(dmax) + 2
    idx = np.r_[0:half, L - half:L]
    sub = K[np.ix_(idx, idx)]
    dd = np.hypot(ax[idx][:, None], ax[idx][None, :])
    rad = np.arange(0, int(dmax) + 1)
    mean = np.array([sub[np.abs(dd - q) < 0.5].mean() for q in rad])
    lo = np.array([sub[np.abs(dd - q) < 0.5].min() for q in rad])
    hi = np.array([sub[np.abs(dd - q) < 0.5].max() for q in rad])
    return rad, mean, lo, hi


R_SET = [8.0, 16.0, 32.0]
prof = {}
for r in R_SET:
    K = emb.kernel_map(emb.draw_frequencies(512, r, seed=0))
    prof[r] = radial_profile(K, 96)


# -- c: frozen error against distance ---------------------------------------
M_SET = [32, 128, 512]
rho = np.linspace(0, 4, 41)
err_sd = {}
for M in M_SET:
    vals = []
    for seed in range(300):
        n = emb.draw_frequencies(M, 16.0, seed=1000 + seed)
        D = np.rint(np.stack([rho * 16.0, 0 * rho], 1)).astype(np.int64)
        vals.append(np.cos(2 * np.pi * (D @ n.T) / L).mean(1))
    err_sd[M] = np.std(np.array(vals), axis=0)


# -- d: largest far similarity ----------------------------------------------
def u_star(L, r):
    """Level with one expected excursion of the far error on half the torus."""
    c = (L * L / 2) / (r * r * (2 * np.pi) ** 1.5)
    return optimize.brentq(lambda u: c * u * np.exp(-u * u / 2) - 1, 1.0, 10.0)


M_FAR = [32, 64, 128, 256, 512, 1024, 2048, 4096]
far = {r: [] for r in R_SET}
ax_d = np.minimum(np.arange(L), L - np.arange(L))
dist2 = ax_d[:, None] ** 2 + ax_d[None, :] ** 2
for r in R_SET:
    mask = dist2 > (3 * r) ** 2
    for M in M_FAR:
        v = [emb.kernel_map(emb.draw_frequencies(M, r, seed=50 + s))[mask].max()
             for s in range(6)]
        far[r].append((np.mean(v), np.std(v)))
    far[r] = np.array(far[r])
out["d_ustar"] = {str(r): u_star(L, r) for r in R_SET}
out["d_far_M512"] = {str(r): float(far[r][M_FAR.index(512), 0]) for r in R_SET}
out["d_far_M512_pred"] = {str(r): u_star(L, r) / np.sqrt(1024) for r in R_SET}


# -- e: decoder under unit noise --------------------------------------------
ETAS = np.array([0.025, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4])
dec = {}
for r in (8.0, 16.0):
    n = emb.draw_frequencies(512, r, seed=0)
    M = n.shape[0]
    K = emb.kernel_map(n)
    loc, glob = [[] for _ in ETAS], np.zeros(len(ETAS))
    T = 150
    for t in range(T):
        g = rng.standard_normal((2, M)) / np.sqrt(M)
        F = emb.wave_sum_map(n, g[0], g[1])
        for i, eta in enumerate(ETAS):
            S = K + eta * F
            ix, iy = np.unravel_index(np.argmax(S), S.shape)
            ex = (ix + L // 2) % L - L // 2
            ey = (iy + L // 2) % L - L // 2
            if np.hypot(ex, ey) > 3 * r:
                glob[i] += 1
                continue
            # sub-cell refinement: a parabola through three points per axis
            sub = []
            for axis, i0 in ((0, ix), (1, iy)):
                a = S[(ix - 1) % L, iy] if axis == 0 else S[ix, (iy - 1) % L]
                c = S[(ix + 1) % L, iy] if axis == 0 else S[ix, (iy + 1) % L]
                b = S[ix, iy]
                sub.append(0.5 * (a - c) / (a - 2 * b + c))
            loc[i].append((ex + sub[0], ey + sub[1]))
    rms = np.array([np.sqrt(np.mean(np.square(v))) if len(v) else np.nan
                    for v in loc])
    dec[r] = dict(rms=rms, glob=glob / T)
out["e_rms_over_eta_r"] = {str(r): (dec[r]["rms"] / (ETAS * r)).tolist()
                           for r in dec}
out["e_global"] = {str(r): dec[r]["glob"].tolist() for r in dec}


def p_global(eta, r):
    """Chance that some far position beats the true one (excursion count of
    the noise field above 1/eta + F(0), averaged over F(0))."""
    g = np.linspace(-6, 6, 2001)
    w = emb.PHI(g)
    u = np.maximum(1.0 / eta + g, 0.0)
    nexc = (L * L) / (r * r * (2 * np.pi) ** 1.5) * u * np.exp(-u * u / 2)
    return float(np.trapezoid((1 - np.exp(-nexc)) * w, g))


# -- f: direction to a goal --------------------------------------------------
ETA_DIR = [0.0, 0.05, 0.1, 0.2]
rho_dir = np.array([0.25, 0.5, 0.75, 1, 1.5, 2, 2.5, 3, 3.5, 4])
r = 16.0
# The frozen error is correlated over a distance r, so one ring around the
# goal holds few independent samples of it. Average over several draws of
# the frequencies.
N_DRAWS, N_POS = 8, 200
acc = {eta: np.zeros(len(rho_dir)) for eta in ETA_DIR}
for seed in range(N_DRAWS):
    n = emb.draw_frequencies(512, r, seed=seed)
    z0 = emb.ideal_code(n, np.zeros((1, 2), dtype=np.int64))[0].astype(np.float64)
    for j, q in enumerate(rho_dir):
        X = emb.ring_offsets(q * r, N_POS, rng)
        bx = (emb.ideal_code(n, X + [1, 0]).astype(np.float64)
              - emb.ideal_code(n, X - [1, 0])) / 2
        by = (emb.ideal_code(n, X + [0, 1]).astype(np.float64)
              - emb.ideal_code(n, X - [0, 1])) / 2
        true = np.arctan2(-X[:, 1], -X[:, 0])
        for eta in ETA_DIR:
            goal = z0[None, :] + eta * rng.standard_normal(bx.shape)
            gx, gy = (goal * bx).sum(1), (goal * by).sum(1)
            d = np.angle(np.exp(1j * (np.arctan2(gy, gx) - true)))
            acc[eta][j] += np.degrees(np.mean(np.abs(d))) / N_DRAWS
dir_err = {eta: list(acc[eta]) for eta in ETA_DIR}


def dir_theory(q, eta, M=512, n_mc=200000):
    s = q * np.exp(-q * q / 2)
    k = np.exp(-q * q / 2)
    # the frozen error's gradient across the line to the goal has variance
    # (1 - k^4) / (2 M r^2); unit noise adds eta^2 / r^2
    noise = np.sqrt(eta ** 2 + (1 - k ** 4) / (2 * M))
    g = np.random.default_rng(5).standard_normal((n_mc, 2))
    return np.degrees(np.mean(np.abs(np.arctan2(noise * g[:, 1],
                                                s + noise * g[:, 0]))))


out["f_dir_err_deg"] = {str(e): [float(x) for x in v] for e, v in dir_err.items()}
out["f_rho"] = rho_dir.tolist()


# -- draw --------------------------------------------------------------------
fs.apply()
fig, axs = plt.subplots(2, 3, figsize=(7.0, 4.3))
plt.subplots_adjust(wspace=0.42, hspace=0.55)

ax = axs[0, 0]
names = {"grid": "grid code", "hpc": "hippocampal layer", "ideal": "ideal code"}
for key in ("grid", "hpc", "ideal"):
    ax.plot(dists / LAM, pops[key], color=fs.POP[key], label=names[key],
            lw=1.4 if key == "ideal" else 1.0)
ax.set_xlabel("distance (grid periods)")
ax.set_ylabel("similarity (cosine)")
ax.set_xlim(0, 8)
ax.set_ylim(-0.05, 1.02)
ax.legend(loc="upper right", borderaxespad=0.1)
fs.panel_label(ax, "a")

ax = axs[0, 1]
cols = fs.ramp(fs.ORANGE, 3)
for r_, c in zip(R_SET, cols):
    rad, mean, lo, hi = prof[r_]
    ax.fill_between(rad / LAM, lo, hi, color=c, alpha=0.25, lw=0)
    ax.plot(rad / LAM, mean, color=c, label=f"r = {r_:g}")
    ax.plot(rad / LAM, np.exp(-rad ** 2 / (2 * r_ ** 2)), color=fs.INK,
            lw=0.6, ls=(0, (3, 2)))
    R = emb.R_over_r_linear() * r_
    ax.plot([R / LAM], [0.5], marker="o", ms=3.5, color=c, mec="white",
            mew=0.6, zorder=5)
ax.axhline(0.5, color=fs.RULE, lw=0.6, zorder=0)
ax.set_xlabel("distance (grid periods)")
ax.set_ylabel(r"dot product $K_M$")
ax.set_xlim(0, 8)
ax.set_ylim(-0.15, 1.02)
ax.legend(loc="upper right", borderaxespad=0.1, title="cells")
fs.panel_label(ax, "b")

ax = axs[0, 2]
cols = fs.ramp(fs.ORANGE, 3)
kk = np.exp(-rho ** 2 / 2)
for M, c in zip(M_SET, cols):
    ax.plot(rho, err_sd[M], "o", ms=2.2, color=c, label=f"M = {M}")
    ax.plot(rho, (1 - kk ** 2) / np.sqrt(2 * M), color=c, lw=0.9)
    ax.text(3.9, 1 / np.sqrt(2 * M) + 0.004, f"M = {M}", color=fs.INK,
            fontsize=7, va="bottom", ha="right")
ax.set_xlabel(r"distance $/\ r$")
ax.set_ylabel(r"s.d. of $K_M - k$")
ax.set_xlim(0, 4)
ax.set_ylim(0, None)
fs.panel_label(ax, "c")

ax = axs[1, 0]
Ms = np.array(M_FAR)
cols = fs.ramp(fs.ORANGE, 3)
for r_, c in zip(R_SET, cols):
    ax.errorbar(Ms, far[r_][:, 0], yerr=far[r_][:, 1], fmt="o", ms=2.5,
                color=c, lw=0.6, label=f"r = {r_:g}")
    ax.plot(Ms, u_star(L, r_) / np.sqrt(2 * Ms), color=c, lw=0.9)
ax.plot(Ms, np.sqrt(2 / Ms * np.log(L * L / (2 * 0.5))), color=fs.INK_MUTED,
        lw=0.9, ls=(0, (3, 2)))
ax.text(0.97, 0.93, "Hoeffding bound", color=fs.INK_2, fontsize=7,
        transform=ax.transAxes, ha="right", va="top")
ax.set_xscale("log", base=2)
ax.set_yscale("log")
ax.set_xlabel(r"waves $M$")
ax.set_ylabel("largest far similarity")
ax.legend(loc="lower left", borderaxespad=0.1)
fs.panel_label(ax, "d")

ax = axs[1, 1]
cols = {8.0: fs.ramp(fs.ORANGE, 3)[0], 16.0: fs.ramp(fs.ORANGE, 3)[1]}
for r_ in dec:
    ok = dec[r_]["glob"] < 0.5
    ax.plot(ETAS[ok], dec[r_]["rms"][ok], "o", ms=3, color=cols[r_],
            label=f"r = {r_:g}")
    ee = np.linspace(0, 0.42, 50)
    ax.plot(ee, ee * r_, color=cols[r_], lw=0.9)
ax.set_xlabel(r"unit noise $\eta$")
ax.set_ylabel("position error (cells)")
ax.set_xlim(0, 0.42)
ax.set_ylim(0, None)
ax.legend(loc="upper left", borderaxespad=0.1)
ins = ax.inset_axes([0.62, 0.12, 0.36, 0.34])
for r_ in dec:
    ins.plot(ETAS, dec[r_]["glob"], "o", ms=2, color=cols[r_])
    ee = np.linspace(0.05, 0.42, 60)
    ins.plot(ee, [p_global(e, r_) for e in ee], color=cols[r_], lw=0.8)
ins.set_title("far errors", fontsize=6.5, pad=2)
ins.tick_params(labelsize=6, length=2)
ins.set_xlim(0, 0.42)
ins.set_ylim(-0.03, 1.03)
fs.panel_label(ax, "e")

ax = axs[1, 2]
cols = fs.ramp(fs.ORANGE, 4, lo=0.75)
qq = np.linspace(0.15, 4, 60)
for eta, c in zip(ETA_DIR, cols):
    ax.plot(rho_dir, dir_err[eta], "o", ms=2.5, color=c,
            label=fr"$\eta$ = {eta:g}")
    ax.plot(qq, [dir_theory(q, eta) for q in qq], color=c, lw=0.9)
ax.axhline(90, color=fs.RULE, lw=0.6, zorder=0)
ax.set_xlabel(r"distance to goal $/\ r$")
ax.set_ylabel("direction error (deg)")
ax.set_xlim(0, 4)
ax.set_ylim(0, 128)
ax.set_yticks([0, 30, 60, 90])
ax.legend(loc="upper left", borderaxespad=0.1, ncol=2, columnspacing=0.8,
          handletextpad=0.3)
fs.panel_label(ax, "f")

fs.save(fig, "fig1_ideal_code")
(fs.FIGDIR / "fig1_numbers.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
