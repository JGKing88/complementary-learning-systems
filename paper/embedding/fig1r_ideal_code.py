"""Figure 1 of the reduced draft: the ideal code and its kernel.

Run from the repo root:
    python paper/embedding/fig1r_ideal_code.py

Panels
  a  similarity against distance for the grid code, the scaffold's
     hippocampal layer and the ideal code
  b  the ideal code at three r, with the half-width w marked
  c  the ideal code at three M: M sets how closely the kernel is realised,
     not its width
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
rad = np.rint(np.hypot(ax_d[:, None], ax_d[None, :])).astype(np.int64).ravel()
DMAX = 100
ring_n = np.bincount(rad, minlength=DMAX + 1)[:DMAX + 1]


def ring_mean(Z):
    return np.bincount(rad, weights=Z.ravel(), minlength=DMAX + 1)[:DMAX + 1] / ring_n


def ring_range(Z):
    v = Z.ravel()
    lo = np.full(DMAX + 1, np.inf)
    hi = np.full(DMAX + 1, -np.inf)
    keep = rad <= DMAX
    np.minimum.at(lo, rad[keep], v[keep])
    np.maximum.at(hi, rad[keep], v[keep])
    return lo, hi


# -- a: populations -------------------------------------------------------------
def population_kernel(encode, dists, n_ref=300, n_dir=8):
    ref = rng.integers(0, L, size=(n_ref, 2))
    A = encode(ref)
    return np.array([np.mean([emb.cosine_rows(A, encode(ref + off))
                              for off in emb.ring_offsets(d, n_dir, rng)])
                     for d in dists])


def enc_grid(X):
    return grid_codes(list(emb.PERIODS), X[:, 0], X[:, 1], 0.25)


W_hpc = (np.random.default_rng(1).standard_normal((400, 434))
         * (np.random.default_rng(2).random((400, 434)) < 0.5))


def enc_hpc(X):
    g = grid_codes(list(emb.PERIODS), X[:, 0], X[:, 1], 0.0)
    return np.maximum(g @ W_hpc.T - 2.0, 0.0)


n16 = emb.draw_frequencies(512, 16.0, seed=0)
dists = np.arange(0, 97, 1)
pops = {"grid": population_kernel(enc_grid, dists),
        "hpc": population_kernel(enc_hpc, dists),
        "ideal": population_kernel(lambda X: emb.ideal_code(n16, X), dists)}

# -- b: three r -------------------------------------------------------------------
R_SET = [8.0, 16.0, 32.0]
prof = {r: ring_mean(emb.kernel_map(emb.draw_frequencies(512, r, seed=0))) for r in R_SET}
out["b_half_width_cells"] = {str(r): emb.w_over_r_linear() * r for r in R_SET}

# -- c: three M -------------------------------------------------------------------
M_SET = [32, 128, 512]
byM = {}
for M in M_SET:
    K = emb.kernel_map(emb.draw_frequencies(M, 16.0, seed=0))
    lo, hi = ring_range(K)
    byM[M] = (ring_mean(K), lo, hi)
    far = slice(64, DMAX + 1)
    out[f"c_far_sd_M{M}"] = float(np.sqrt(np.mean(K.ravel()[rad > 64] ** 2)))
    out[f"c_far_sd_pred_M{M}"] = float(1 / np.sqrt(2 * M))

fs.apply()
fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.25))
plt.subplots_adjust(left=0.07, right=0.995, bottom=0.2, top=0.9, wspace=0.42)
ramp3 = fs.ramp(fs.ORANGE, 3)
dd = np.arange(DMAX + 1)

ax = axs[0]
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

ax = axs[1]
for r_, c in zip(R_SET, ramp3):
    ax.plot(dd / LAM, prof[r_], color=c, label=f"r = {r_:g} cells")
    ax.plot(dd / LAM, np.exp(-dd ** 2 / (2 * r_ ** 2)), color=fs.INK, lw=0.6,
            ls=(0, (3, 2)))
    ax.plot([emb.w_over_r_linear() * r_ / LAM], [0.5], marker="o", ms=4, color=c,
            mec="white", mew=0.6, zorder=5)
ax.axhline(0.5, color=fs.RULE, lw=0.6, zorder=0)
ax.text(emb.w_over_r_linear() * 32 / LAM + 0.2, 0.53, "w", fontsize=7.5, style="italic")
ax.set_xlabel("distance (grid periods)")
ax.set_ylabel(r"dot product $K_M$")
ax.set_xlim(0, 8)
ax.set_ylim(-0.05, 1.02)
ax.legend(loc="upper right", borderaxespad=0.1, labelspacing=0.25)
fs.panel_label(ax, "b")

ax = axs[2]
for M, c in zip(M_SET, ramp3):
    mean, lo, hi = byM[M]
    ax.fill_between(dd / LAM, lo, hi, color=c, alpha=0.3, lw=0)
    ax.plot(dd / LAM, mean, color=c, label=f"M = {M}")
ax.plot(dd / LAM, np.exp(-dd ** 2 / (2 * 16.0 ** 2)), color=fs.INK, lw=0.6,
        ls=(0, (3, 2)))
ax.axhline(0.5, color=fs.RULE, lw=0.6, zorder=0)
ax.set_xlabel("distance (grid periods)")
ax.set_ylabel(r"dot product $K_M$")
ax.set_xlim(0, 8)
ax.set_ylim(-0.5, 1.02)
ax.legend(loc="upper right", borderaxespad=0.1)
fs.panel_label(ax, "c")

fs.save(fig, "fig1r_ideal_code")
(fs.FIGDIR / "fig1r_numbers.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
