"""Figure 1: the ideal code, its kernel, its radius and its accuracy.

Run from the repo root:
    python paper/embedding/fig1_ideal_code.py

Panels
  a  similarity against distance for the grid code, the scaffold's
     hippocampal layer and the ideal code
  b  the ideal code at three r, with the half-height distance w and the
     radius R marked
  c  frozen kernel error against distance, three M, with (1 - k^2)/sqrt(2M)
  d  largest far similarity A against M, with the excursion estimate and the
     Hoeffding bound
  e  radius R over r against M
  f  share of places at each distance that are more similar to the origin
     than every far place, with R marked
  g  radius R over r against unit noise
  h  radius against the number of units at four noise levels: with many
     units the noise alone sets it
  i  radius of the thresholded code against unit noise (whole-torus
     simulation from sim_threshold_radius.py, and the estimate)
Position and direction accuracy are in figS1_supplement.py.
The numbers quoted in the text are written to figures/fig1_numbers.json.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import emb
import figstyle as fs
from analysis.hopfield_probe.encode import grid_codes

L, LAM = emb.L, emb.LAM
rng = np.random.default_rng(0)
out = {}

ax_d = np.minimum(np.arange(L), L - np.arange(L))
dist = np.hypot(ax_d[:, None], ax_d[None, :])
rad = np.rint(dist).astype(np.int64).ravel()
DMAX = 100
ring_n = np.bincount(rad, minlength=DMAX + 1)[:DMAX + 1]


def ring_mean(Z):
    return np.bincount(rad, weights=Z.ravel(), minlength=DMAX + 1)[:DMAX + 1] / ring_n


def gauss(r):
    return np.exp(-dist ** 2 / (2 * r * r))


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
out["a_half_height_cells"] = {
    k: float(dists[np.argmax(v < 0.5 * (1 + v[40:].mean()))]) for k, v in pops.items()}

# -- b: three r, with w and R --------------------------------------------------
R_SET = [8.0, 16.0, 32.0]
prof, marks = {}, {}
for r in R_SET:
    K = emb.kernel_map(emb.draw_frequencies(512, r, seed=0))
    A_draw = float((K - gauss(r)).max())
    pred = emb.radius_linear(1024, r)
    prof[r] = ring_mean(K)
    marks[r] = dict(w=emb.w_over_r_linear() * r, R=pred["R_over_r"] * r,
                    A=pred["A"], A_draw=A_draw)
out["b_marks"] = {str(r): v for r, v in marks.items()}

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

# -- d, e, f: far maximum, radius, and what the radius means -----------------
M_FAR = [32, 64, 128, 256, 512, 1024, 2048, 4096]
M_SHARE = [32, 512, 4096]
far = {r: [] for r in R_SET}
share = {M: np.zeros(DMAX + 1) for M in M_SHARE}
N_DRAW = 6
for r in R_SET:
    k_r = gauss(r)
    for M in M_FAR:
        v = []
        for s in range(N_DRAW):
            K = emb.kernel_map(emb.draw_frequencies(M, r, seed=50 + s))
            a = float((K - k_r).max())
            v.append(a)
            if r == 16.0 and M in share:
                share[M] += np.bincount(
                    rad, weights=(K > a).ravel().astype(float),
                    minlength=DMAX + 1)[:DMAX + 1] / ring_n / N_DRAW
        far[r].append((np.mean(v), np.std(v)))
    far[r] = np.array(far[r])
out["d_ustar"] = {str(r): emb.radius_linear(1024, r)["u"] for r in R_SET}
out["d_far_M512"] = {str(r): float(far[r][M_FAR.index(512), 0]) for r in R_SET}
out["d_far_M512_pred"] = {str(r): emb.radius_linear(1024, r)["A"] for r in R_SET}
out["e_R_over_r_measured"] = {
    str(r): [float(np.sqrt(2 * np.log(1 / a))) for a in far[r][:, 0]] for r in R_SET}
out["e_R_over_r_pred"] = {
    str(r): [emb.radius_linear(2 * M, r)["R_over_r"] for M in M_FAR] for r in R_SET}
out["e_M"] = M_FAR
# distance at which half of the places beat every far place
out["f_half_share_distance_over_r"] = {
    str(M): float((np.argmax(share[M] < 0.5) - 1
                   + (share[M][np.argmax(share[M] < 0.5) - 1] - 0.5)
                   / (share[M][np.argmax(share[M] < 0.5) - 1]
                      - share[M][np.argmax(share[M] < 0.5)])) / 16.0)
    for M in M_SHARE}

# -- g: radius under unit noise -------------------------------------------------
# A noisy read of a far place is the frozen error plus eta F, with F a
# unit-variance field with the kernel's correlation function.
ETAS = np.array([0.025, 0.05, 0.1, 0.15, 0.2, 0.25])
noisy = {}
for r in (8.0, 16.0):
    n = emb.draw_frequencies(512, r, seed=0)
    M = n.shape[0]
    E0 = emb.kernel_map(n) - gauss(r)
    amax = np.zeros(len(ETAS))
    T = 150
    for t in range(T):
        g = rng.standard_normal((2, M)) / np.sqrt(M)
        F = emb.wave_sum_map(n, g[0], g[1])
        for i, eta in enumerate(ETAS):
            amax[i] += (E0 + eta * F).max() / T
    R_eta = np.where(amax < 1, np.sqrt(2 * np.log(1 / np.minimum(amax, 1))), 0.0)
    noisy[r] = dict(amax=amax, R=R_eta)
out["g_etas"] = ETAS.tolist()
out["g_far_max_measured"] = {str(r): noisy[r]["amax"].tolist() for r in noisy}
out["g_R_over_r_measured"] = {str(r): noisy[r]["R"].tolist() for r in noisy}
out["g_R_over_r_pred"] = {
    str(r): [emb.radius_linear(1024, r, eta)["R_over_r"] for eta in ETAS] for r in noisy}

# -- h: the ceiling that noise sets ----------------------------------------------
ETA_CEIL = [0.0, 0.02, 0.05, 0.1]
N_CEIL = np.geomspace(64, 1e6, 60)
ceil = {eta: [emb.radius_linear(int(nn), 16.0, eta)["R_over_r"] for nn in N_CEIL]
        for eta in ETA_CEIL}
out["h_ceiling_R_over_r"] = {
    str(eta): emb.radius_linear(10 ** 12, 16.0, eta)["R_over_r"] for eta in ETA_CEIL[1:]}
out["h_R_over_r_at_1024"] = {str(eta): emb.radius_linear(1024, 16.0, eta)["R_over_r"]
                             for eta in ETA_CEIL}

# -- i: noise after a threshold, from the whole-torus simulation -----------------
thr_path = fs.FIGDIR / "threshold_radius_N1024.json"
thr = json.loads(thr_path.read_text())["codes"] if thr_path.exists() else None
F_THR = [0.5, 0.2, 0.1, 0.05]
eta_line = np.linspace(0.0, 0.13, 14)
thr_line = {f: [emb.radius_threshold(emb.QINV(f), 1024, 16.0, eta=e)["R_over_r"]
                for e in eta_line] for f in F_THR}
if thr is not None:
    out["i_R_over_r"] = {
        str(f): dict(measured=[thr[str(f)]["R_over_r"]]
                     + [thr[str(f)]["noise"][e]["R_over_r"] for e in ("0.05", "0.1")],
                     estimate=[thr[str(f)]["R_over_r_pred"]]
                     + [thr[str(f)]["noise"][e]["R_over_r_pred"] for e in ("0.05", "0.1")])
        for f in F_THR}

# -- draw --------------------------------------------------------------------
fs.apply()
fig, axs = plt.subplots(3, 3, figsize=(7.0, 6.45))
plt.subplots_adjust(wspace=0.42, hspace=0.55)
ramp3 = fs.ramp(fs.ORANGE, 3)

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
dd = np.arange(DMAX + 1)
for r_, c in zip(R_SET, ramp3):
    ax.plot(dd / LAM, prof[r_], color=c, label=f"r = {r_:g}")
    ax.plot(dd / LAM, np.exp(-dd ** 2 / (2 * r_ ** 2)), color=fs.INK,
            lw=0.6, ls=(0, (3, 2)))
    m = marks[r_]
    ax.plot([m["w"] / LAM], [0.5], marker="o", ms=4, color=c, mec="white",
            mew=0.6, zorder=5)
    ax.plot([m["R"] / LAM], [m["A"]], marker="D", ms=3.6, color=c, mec=fs.INK,
            mew=0.6, zorder=6)
ax.axhline(0.5, color=fs.RULE, lw=0.6, zorder=0)
ax.axhline(marks[16.0]["A"], color=fs.RULE, lw=0.6, zorder=0)
ax.text(marks[32.0]["w"] / LAM + 0.2, 0.53, "w", fontsize=7.5, style="italic")
ax.text(marks[32.0]["R"] / LAM + 0.15, marks[32.0]["A"] + 0.045, "R",
        fontsize=7.5, style="italic")
ax.set_xlabel("distance (grid periods)")
ax.set_ylabel(r"dot product $K_M$")
ax.set_xlim(0, 8)
ax.set_ylim(-0.05, 1.02)
ax.legend(loc="upper right", borderaxespad=0.1, title="cells")
fs.panel_label(ax, "b")

ax = axs[0, 2]
kk = np.exp(-rho ** 2 / 2)
for M, c in zip(M_SET, ramp3):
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
for r_, c in zip(R_SET, ramp3):
    ax.errorbar(Ms, far[r_][:, 0], yerr=far[r_][:, 1], fmt="o", ms=2.5,
                color=c, lw=0.6, label=f"r = {r_:g}")
    ax.plot(Ms, [emb.radius_linear(2 * M, r_)["A"] for M in Ms], color=c, lw=0.9)
ax.plot(Ms, np.sqrt(2 / Ms * np.log(L * L / (2 * 0.5))), color=fs.INK_MUTED,
        lw=0.9, ls=(0, (3, 2)))
ax.text(0.97, 0.93, "Hoeffding bound", color=fs.INK_2, fontsize=7,
        transform=ax.transAxes, ha="right", va="top")
ax.set_xscale("log", base=2)
ax.set_yscale("log")
ax.set_xlabel(r"waves $M$")
ax.set_ylabel(r"far maximum $A$")
ax.legend(loc="lower left", borderaxespad=0.1)
fs.panel_label(ax, "d")

ax = axs[1, 1]
Mfine = np.geomspace(24, 6000, 60)
for r_, c in zip(R_SET, ramp3):
    ax.plot(Ms, np.sqrt(2 * np.log(1 / far[r_][:, 0])), "o", ms=2.5, color=c,
            label=f"r = {r_:g}")
    ax.plot(Mfine, [emb.radius_linear(2 * M, r_)["R_over_r"] for M in Mfine],
            color=c, lw=0.9)
ax.axhline(emb.w_over_r_linear(), color=fs.INK, lw=0.8)
ax.text(5200, emb.w_over_r_linear() - 0.05, r"$w\ /\ r$", fontsize=6.5,
        va="top", ha="right")
ax.set_xscale("log", base=2)
ax.set_xlabel(r"waves $M$")
ax.set_ylabel(r"radius $R\ /\ r$")
ax.set_ylim(0.8, 2.8)
ax.legend(loc="upper left", borderaxespad=0.1)
fs.panel_label(ax, "e")

ax = axs[1, 2]
for M, c in zip(M_SHARE, ramp3):
    ax.plot(dd / 16.0, share[M], color=c, lw=1.1, label=f"M = {M}")
    ax.axvline(emb.radius_linear(2 * M, 16.0)["R_over_r"], color=c, lw=0.7,
               ls=(0, (3, 2)))
ax.axhline(0.5, color=fs.RULE, lw=0.6, zorder=0)
ax.set_xlabel(r"distance $/\ r$")
ax.set_ylabel("share above every far place")
ax.set_xlim(0, 4)
ax.set_ylim(-0.03, 1.03)
ax.legend(loc="upper right", borderaxespad=0.2, handlelength=0.9,
          handletextpad=0.4)
fs.panel_label(ax, "f")

ax = axs[2, 0]
cols = {8.0: ramp3[0], 16.0: ramp3[1]}
ee = np.linspace(0.0, 0.3, 80)
for r_ in noisy:
    ax.plot(ETAS, noisy[r_]["R"], "o", ms=3, color=cols[r_], label=f"r = {r_:g}")
    ax.plot(ee, [emb.radius_linear(1024, r_, e)["R_over_r"] for e in ee],
            color=cols[r_], lw=0.9)
ax.set_xlabel(r"unit noise $\eta$")
ax.set_ylabel(r"radius $R\ /\ r$")
ax.set_xlim(0, 0.3)
ax.set_ylim(0, 2.3)
ax.legend(loc="upper right", borderaxespad=0.1)
fs.panel_label(ax, "g")

ax = axs[2, 1]
cols4 = fs.ramp(fs.ORANGE, 4, lo=0.75)[::-1]
for eta, c in zip(ETA_CEIL, cols4):
    ax.plot(N_CEIL, ceil[eta], color=c, lw=1.1,
            label=("no noise" if eta == 0 else fr"$\eta$ = {eta:g}"))
ax.plot(2 * Ms, np.sqrt(2 * np.log(1 / far[16.0][:, 0])), "o", ms=2.5, color=cols4[0])
ax.set_xscale("log")
ax.set_xlabel(r"units $N$")
ax.set_ylabel(r"radius $R\ /\ r$")
ax.set_ylim(0.6, 4.4)
ax.legend(loc="upper left", borderaxespad=0.1, ncol=2, columnspacing=0.8,
          handlelength=1.2)
fs.panel_label(ax, "h")

ax = axs[2, 2]
cols4b = fs.ramp(fs.ORANGE, 4, lo=0.75)[::-1]
for f, c in zip(F_THR, cols4b):
    ax.plot(eta_line, thr_line[f], color=c, lw=1.0, label=f"{100 * f:g}% active")
    if thr is not None:
        ax.plot([0, 0.05, 0.1], out["i_R_over_r"][str(f)]["measured"], "o", ms=3,
                color=c)
ax.set_xlabel(r"unit noise $\eta$")
ax.set_ylabel(r"radius $R\ /\ r$, thresholded")
ax.set_xlim(-0.005, 0.135)
ax.set_ylim(0, 3.1)
ax.legend(loc="upper right", borderaxespad=0.1, ncol=2, columnspacing=0.8,
          handlelength=1.2)
fs.panel_label(ax, "i")

fs.save(fig, "fig1_ideal_code")
(fs.FIGDIR / "fig1_numbers.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: out[k] for k in ("g_R_over_r_measured", "g_R_over_r_pred",
                                      "h_ceiling_R_over_r", "h_R_over_r_at_1024")}, indent=1))
