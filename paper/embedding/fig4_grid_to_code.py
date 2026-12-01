"""Figure 4: from the grid code to the ideal code.

Run from the repo root:
    python paper/embedding/fig4_grid_to_code.py

Panels
  a  the network, as a diagram
  b  wavelengths available to a linear readout of the grid code against the
     wavelengths the ideal code uses
  c  two module phases and the long wave their difference makes
  d  similarity along one axis for a thresholded random projection of the grid
     code and for the network's code after rotation and threshold
  e  example units of both
The numbers quoted in the text are written to figures/fig4_numbers.json.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

torch.set_num_threads(2)
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import emb
import figstyle as fs
from analysis.hopfield_probe.encode import grid_codes
from analysis.hopfield_probe.ideal_net import IdealNet

L, LAM = emb.L, emb.LAM
PER = list(emb.PERIODS)
F = 0.10
TH = emb.QINV(F)
TM = emb.ThresholdMap(TH)
W_TARGET = 18.0                           # half-height distance, 1.5 grid periods
r = W_TARGET / TM.w_over_r()
M = 512
N = 2 * M
rng = np.random.default_rng(0)
out = {"r": r}

net = IdealNet(r=r, n_freq=M, seed=0, lambdas=PER).eval()
Qrot = emb.haar_rotation(N, seed=0)
W = np.random.default_rng(3).standard_normal((N, 434))


def grid(X):
    return grid_codes(PER, X[:, 0], X[:, 1], 0.25)


def net_code(X):
    with torch.no_grad():
        return net(torch.from_numpy(grid(X)).double()).numpy()


# the network reproduces the closed form
Xc = rng.integers(0, L, size=(2000, 2))
closed = emb.ideal_code(net.freqs.numpy(), Xc).astype(np.float64)
out["max_abs_network_minus_closed_form"] = float(
    np.abs(net_code(Xc) - closed).max())
onehot = grid_codes(PER, Xc[:, 0], Xc[:, 1], 0.0)
with torch.no_grad():
    out["max_abs_network_onehot_minus_closed_form"] = float(np.abs(
        net(torch.from_numpy(onehot).double()).numpy() - closed).max())

# -- b: wavelengths ------------------------------------------------------------
line = np.stack([np.arange(L), np.zeros(L, dtype=np.int64)], 1)
G_line = grid(line).astype(np.float64)
proj = G_line @ W[:64].T
proj -= proj.mean(0)
P = (np.abs(np.fft.rfft(proj, axis=0)) ** 2).mean(1)
P /= P.sum()
freq = np.arange(P.size)
keep = P > 1e-6
wl_grid, p_grid = L / freq[keep], P[keep]
out["b_longest_wavelength_grid_readout"] = float(wl_grid.max())
out["b_power_at_or_below_13"] = float(p_grid[wl_grid <= 13.0 + 1e-9].sum())
n_ideal = np.abs(net.freqs.numpy()).ravel()
wl_ideal = L / n_ideal[n_ideal > 0]
out["b_ideal_wavelength_quartiles"] = [float(q) for q in
                                       np.percentile(wl_ideal, [25, 50, 75])]
out["b_ideal_share_longer_than_13"] = float((wl_ideal > 13).mean())

# -- c: beats ------------------------------------------------------------------
xs = np.arange(0, 330)
ph12 = 2 * np.pi * (xs % 12) / 12
ph13 = 2 * np.pi * (xs % 13) / 13

# -- d: similarity along one axis ---------------------------------------------
ref = rng.integers(0, L, size=(600, 2))
dists = np.arange(0, 73)


def rates_proj(X, mu, sd):
    return np.maximum((grid(X) @ W.T - mu) / sd - TH, 0.0)


def rates_net(X):
    return np.maximum(net_code(X) @ Qrot.T * np.sqrt(N) - TH, 0.0)


big = rng.integers(0, L, size=(6000, 2))
h = grid(big) @ W.T
mu, sd = h.mean(0), h.std(0)
A_p, A_n = rates_proj(ref, mu, sd), rates_net(ref)
G0 = grid(ref).astype(np.float64)
sim_p, sim_n, rho_g = [], [], []
for d in dists:
    X1 = ref + np.array([d, 0])
    sim_p.append(emb.pooled_similarity(A_p, rates_proj(X1, mu, sd))[1])
    sim_n.append(emb.pooled_similarity(A_n, rates_net(X1))[1])
    rho_g.append(emb.pooled_similarity(G0, grid(X1).astype(np.float64))[1])
sim_p, sim_n, rho_g = map(np.array, (sim_p, sim_n, rho_g))
out["d_grid_input_corr_at_12_13_156"] = [float(rho_g[12]), float(rho_g[13]),
                                         float(emb.pooled_similarity(
                                             G0, grid(ref + [156, 0]).astype(np.float64))[1])]
out["d_proj_half_height_cells"] = float(np.argmax(sim_p < 0.5))
out["d_net_half_height_cells"] = float(np.argmax(sim_n < 0.5))
# correlation length sqrt(-rho(0)/rho''(0)) of the grid input, by finite
# differences at one cell
out["d_grid_input_corr_length_cells"] = float(
    1.0 / np.sqrt(2 * (1 - rho_g[1])))

# -- e: example units -----------------------------------------------------------
PATCH = 216                                # 18 grid periods
gx, gy = np.meshgrid(np.arange(PATCH), np.arange(PATCH), indexing="ij")
Xp = np.stack([gx.ravel(), gy.ravel()], 1)
units_p = [rates_proj(Xp, mu, sd)[:, i].reshape(PATCH, PATCH) for i in (0, 1)]
Yn = net_code(Xp) @ Qrot[[3, 5]].T * np.sqrt(N)
units_n = [np.maximum(Yn[:, i] - TH, 0).reshape(PATCH, PATCH) for i in (0, 1)]

# field sizes over more units, on a larger patch
BIG = 432
gx, gy = np.meshgrid(np.arange(BIG), np.arange(BIG), indexing="ij")
Xb = np.stack([gx.ravel(), gy.ravel()], 1)
Gb = grid(Xb)
diam = {"proj": [], "net": []}
from scipy import ndimage

# Projected units have fields of a few cells, so a patch is enough. Fields cut
# by the patch edge are a small share.
Hp = (Gb @ W[:24].T - mu[:24]) / sd[:24]
for i in range(24):
    lab, nlab = ndimage.label((Hp[:, i] > TH).reshape(BIG, BIG))
    diam["proj"].append(np.bincount(lab.ravel())[1:])
# Network units have fields of tens of cells, so they are measured on the
# whole torus. The network equals the closed form (checked above), which
# gives the whole map in one FFT.
for i in range(12):
    hmap = emb.unit_map(net.freqs.numpy(), Qrot[i])
    diam["net"].append(emb.label_torus(hmap > TH))
side = {"proj": BIG, "net": L}
for k in diam:
    a = np.concatenate(diam[k]).astype(float)
    out[f"e_mean_field_diameter_cells_{k}"] = float(2 * np.sqrt(a.mean() / np.pi))
    out[f"e_fields_per_unit_per_100_periods2_{k}"] = float(
        len(a) / len(diam[k]) / (side[k] / LAM) ** 2 * 100)
out["e_predicted_diameter_cells_net"] = float(emb.field_diameter(TH) * r)

# -- draw ------------------------------------------------------------------------
fs.apply()
cmap_rate = LinearSegmentedColormap.from_list(
    "rate", ["#ffffff", "#f6b79c", fs.ORANGE, "#7a2c0d"])
cmap_rate_b = LinearSegmentedColormap.from_list(
    "rateb", ["#ffffff", "#a9c8ef", fs.BLUE, "#123a6b"])

fig = plt.figure(figsize=(7.0, 5.5))

# a: the network
ax = fig.add_axes([0.065, 0.855, 0.93, 0.135])
ax.set_xlim(0, 100)
ax.set_ylim(0, 10)
ax.axis("off")
boxes = [("grid code", "3 modules, 434 cells"),
         ("module phases", r"$\psi_\ell$, one per axis"),
         ("integer sums", r"$\vartheta_k=\sum_\ell\, j_{k\ell}\!\cdot\!\psi_\ell$"),
         ("waves", r"$\cos\vartheta_k,\ \sin\vartheta_k$"),
         ("rotation", r"$Q$"),
         ("threshold", r"$[\,\cdot-\theta\,]_+$")]
bw, gap, x0, y0, bh = 14.2, 2.9, 0.5, 4.3, 5.2
edges = []
for i, (top, bot) in enumerate(boxes):
    x = x0 + i * (bw + gap)
    ax.add_patch(FancyBboxPatch((x, y0), bw, bh,
                                boxstyle="round,pad=0,rounding_size=0.6",
                                fc="white", ec=fs.INK_2, lw=0.7))
    ax.text(x + bw / 2, y0 + bh * 0.68, top, ha="center", va="center",
            fontsize=7.5)
    ax.text(x + bw / 2, y0 + bh * 0.27, bot, ha="center", va="center",
            fontsize=6.5, color=fs.INK_2)
    edges.append((x, x + bw))
    if i:
        ax.annotate("", xy=(x, y0 + bh / 2), xytext=(x - gap, y0 + bh / 2),
                    arrowprops=dict(arrowstyle="-|>", lw=0.7, color=fs.INK_2,
                                    shrinkA=0, shrinkB=0, mutation_scale=7))
for (i0, i1, label) in ((0, 3, "builds a population with correlation length r"),
                        (4, 5, "random projection, place fields")):
    xa, xb = edges[i0][0], edges[i1][1]
    ax.plot([xa, xa, xb, xb], [3.4, 2.7, 2.7, 3.4], color=fs.INK_MUTED, lw=0.7)
    ax.text((xa + xb) / 2, 1.9, label, ha="center", va="top", fontsize=6.5,
            color=fs.INK_2)
fs.panel_label(ax, "a", dx=-0.035, dy=0.78)

gs = fig.add_gridspec(1, 3, left=0.065, right=0.995, top=0.775, bottom=0.50,
                      wspace=0.36)

ax = fig.add_subplot(gs[0, 0])
ax.vlines(wl_grid / LAM, 0, p_grid, color=fs.POP["grid"], lw=1.4,
          label="readout of the grid code")
# octave bins, so each of the longest wavelengths L/1, L/2 has its own bin
bins = L / LAM * 2.0 ** (0.5 - np.arange(0, 10))[::-1]
hist, _ = np.histogram(wl_ideal / LAM, bins=bins)
ax.stairs(hist / hist.sum(), bins, color=fs.POP["ideal"], lw=0, fill=True,
          alpha=0.3)
ax.stairs(hist / hist.sum(), bins, color=fs.POP["ideal"], lw=1.1,
          label="waves of the ideal code")
ax.axvline(13 / LAM, color=fs.INK_2, lw=0.7, ls=(0, (3, 2)))
ax.set_xscale("log")
ax.set_xlim(0.3, 220)
ax.set_ylim(0, 0.52)
ax.set_xticks([1, 10, 100])
ax.set_xticklabels(["1", "10", "100"])
ax.set_xlabel("wavelength (grid periods)")
ax.set_ylabel("share of power")
ax.legend(loc="upper right", borderaxespad=0.0, fontsize=6.5)
fs.panel_label(ax, "b", dx=-0.16)

ax = fig.add_subplot(gs[0, 1])
ax.plot(xs / LAM, np.cos(ph12) + 3.4, color=fs.ramp(fs.BLUE, 2)[0], lw=0.8)
ax.plot(xs / LAM, np.cos(ph13) + 3.4, color=fs.BLUE, lw=0.8)
ax.plot(xs / LAM, np.cos(ph12 - ph13), color=fs.ORANGE, lw=1.4)
ax.text(0, 4.7, "phases of modules 12 and 13", fontsize=6.5, va="bottom")
ax.text(0, 1.2, r"$\cos(\psi_{12}-\psi_{13})$", fontsize=6.5, va="bottom")
ax.annotate("", xy=(0, -1.35), xytext=(13, -1.35),
            arrowprops=dict(arrowstyle="<->", lw=0.6, color=fs.INK_2,
                            shrinkA=0, shrinkB=0))
ax.text(6.5, -1.6, "13 periods", fontsize=6.5, ha="center", va="top",
        color=fs.INK_2)
ax.set_xlim(0, 27.4)
ax.set_ylim(-2.4, 5.7)
ax.set_yticks([])
ax.spines["left"].set_visible(False)
ax.set_xlabel("position (grid periods)")
fs.panel_label(ax, "c", dx=-0.02)

ax = fig.add_subplot(gs[0, 2])
ax.plot(dists / LAM, sim_p, color=fs.POP["grid"], lw=1.0,
        label="grid code, projected")
ax.plot(dists / LAM, sim_n, color=fs.POP["ideal"], lw=1.4,
        label="network code")
ax.plot(dists / LAM, TM.pearson(np.exp(-dists ** 2 / (2 * r * r))),
        color=fs.INK, lw=0.6, ls=(0, (3, 2)))
ax.set_xlabel("distance (grid periods)")
ax.set_ylabel("similarity")
ax.set_xlim(0, 6)
ax.set_ylim(-0.08, 1.02)
ax.legend(loc="upper right", borderaxespad=0.0, fontsize=6.5)
fs.panel_label(ax, "d", dx=-0.16)

gs2 = fig.add_gridspec(1, 4, left=0.065, right=0.995, top=0.375, bottom=0.045,
                       wspace=0.06)
maps4 = [(units_p[0], cmap_rate_b), (units_p[1], cmap_rate_b),
         (units_n[0], cmap_rate), (units_n[1], cmap_rate)]
for j, (img, cm) in enumerate(maps4):
    ax = fig.add_subplot(gs2[0, j])
    ax.imshow(img.T, cmap=cm, vmin=0, vmax=max(img.max(), 1e-6),
              origin="lower", interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_linewidth(0.4)
        s.set_color(fs.INK_MUTED)
    if j == 0:
        fs.panel_label(ax, "e", dx=-0.06, dy=1.05)
        ax.set_title("random projection of the grid code, 10% active",
                     loc="left", pad=3)
        lim = (ax.get_xlim(), ax.get_ylim())
        ax.plot([0, 5 * LAM], [-9, -9], color=fs.INK, lw=1.5, clip_on=False,
                solid_capstyle="butt")
        ax.text(5 * LAM + 6, -9, "5 grid periods", fontsize=6.5, va="center")
        ax.set_xlim(lim[0])
        ax.set_ylim(lim[1])
    if j == 2:
        ax.set_title("network, rotation and threshold, 10% active",
                     loc="left", pad=3)

fs.save(fig, "fig4_grid_to_code")
(fs.FIGDIR / "fig4_numbers.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))

