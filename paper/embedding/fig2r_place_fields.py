"""Figure 2 of the reduced draft: rotation and threshold turn the ideal code
into place fields. Rows hold the half-width w fixed.

Run from the repo root:
    python paper/embedding/fig2r_place_fields.py

Panels
  a  one unit before the rotation, after it, and at four thresholds, for
     three values of R (each row holds R fixed by setting r = R / c(theta))
  b  similarity against distance at fixed r: unrotated, rotated, thresholded
  c  R / r against the active share
  d  field diameter, field length on a track and field spacing, all over the
     kernel's full width 2w, against the active share
  e  distribution of field areas against the exponential law
The numbers quoted in the text are written to figures/fig2_numbers.json.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, str(Path(__file__).resolve().parent))
import emb
import figstyle as fs

L, LAM = emb.L, emb.LAM
M = 512
N = 2 * M
rng = np.random.default_rng(0)
out = {}

Qrot = emb.haar_rotation(N, seed=0)
F_SET = [0.5, 0.2, 0.1, 0.02]
TMAP = {f: emb.ThresholdMap(emb.QINV(f)) for f in
        [0.5, 0.35, 0.2, 0.1, 0.05, 0.02, 0.01]}
C_LIN = emb.w_over_r_linear()

# -- a: maps -----------------------------------------------------------------
R_ROWS = [9.0, 18.0, 36.0]          # cells: 0.75, 1.5 and 3 grid periods
PATCH = 360                          # 30 grid periods
UNIT = 3
maps = {}
for R in R_ROWS:
    row = []
    n = emb.draw_frequencies(M, R / C_LIN, seed=0)
    wave = np.sqrt(2) * emb.wave_sum_map(n[:1], np.ones(1), np.zeros(1))
    row.append(("wave", wave[:PATCH, :PATCH]))
    row.append(("rot", emb.unit_map(n, Qrot[UNIT])[:PATCH, :PATCH]))
    for f in F_SET:
        r = R / TMAP[f].w_over_r()
        n = emb.draw_frequencies(M, r, seed=0)
        h = emb.unit_map(n, Qrot[UNIT])[:PATCH, :PATCH]
        row.append((f, np.maximum(h - emb.QINV(f), 0.0)))
    maps[R] = row

# -- b, c: population kernel at fixed r ---------------------------------------
r0 = 16.0
n0 = emb.draw_frequencies(M, r0, seed=0)
ref = rng.integers(0, L, size=(500, 2))
ref = ref[:125]                     # 125 places x 16 directions, the same number of pairs as before
Y0 = emb.ideal_code(n0, ref) @ Qrot.T * np.sqrt(N)
# The same 16 directions at every distance. The dot product of a finite draw depends
# slightly on direction, so a few directions drawn afresh per distance give a jagged curve.
ANGLES = 2 * np.pi * (np.arange(16) + 0.37) / 16
dists = np.arange(0, 57, 1)
F_ALL = [0.5, 0.35, 0.2, 0.1, 0.05, 0.02]
kern = {f: [] for f in F_ALL}
kern_cos = {f: [] for f in F_ALL}
kern["raw"], kern["rot"] = [], []
Z0 = emb.ideal_code(n0, ref)
for d in dists:
    emb.ring_offsets(d, 4, rng)     # unused; keeps the random stream of the later panels unchanged
    offs = np.rint(d * np.stack([np.cos(ANGLES), np.sin(ANGLES)], axis=1)).astype(int)
    Z1 = np.concatenate([emb.ideal_code(n0, ref + off) for off in offs])
    Y1 = Z1 @ Qrot.T * np.sqrt(N)
    Z0r, Y0r = np.tile(Z0, (len(offs), 1)), np.tile(Y0, (len(offs), 1))
    kern["raw"].append(np.mean((Z0r * Z1).sum(1)))
    kern["rot"].append(np.mean((Y0r * Y1).sum(1)) / N)
    for f in F_ALL:
        th = emb.QINV(f)
        cos, cen = emb.pooled_similarity(np.maximum(Y0r - th, 0),
                                         np.maximum(Y1 - th, 0))
        kern[f].append(cen)
        kern_cos[f].append(cos)
kern = {k: np.array(v) for k, v in kern.items()}
kern_cos = {k: np.array(v) for k, v in kern_cos.items()}
out["b_max_abs_raw_minus_rot"] = float(np.abs(kern["raw"] - kern["rot"]).max())


def half_height(d, y):
    i = np.argmax(y < 0.5)
    return float(d[i - 1] + (y[i - 1] - 0.5) / (y[i - 1] - y[i]))


# Lengths are compared in units of the nominal r. The scale implied by this draw's own
# half-width is recorded for reference (16.3 cells with 16 directions per distance).
out["c_kernel_scale_from_half_width"] = half_height(dists, kern["raw"]) / C_LIN
r_eff = r0
out["c_r_eff"] = r_eff
meas_R = {f: half_height(dists, kern[f]) / r_eff for f in F_ALL}
meas_Rc = {f: half_height(dists, kern_cos[f]) / r_eff for f in F_ALL}
out["c_w_over_r_measured"] = {str(f): v for f, v in meas_R.items()}
out["c_w_over_r_theory"] = {str(f): TMAP[f].w_over_r() for f in F_ALL}
# the same prediction through this draw's own kernel K_M instead of k
out["c_w_over_r_theory_own_kernel"] = {
    str(f): half_height(dists, TMAP[f].pearson(np.clip(kern["raw"], 0, 1)))
    / r_eff for f in F_ALL}
out["c_w_over_r_cos_measured"] ={str(f): v for f, v in meas_Rc.items()}
out["c_w_over_r_cos_theory"] = {str(f): TMAP[f].w_over_r("cosine") for f in F_ALL}
out["c_floor_theory"] = {str(f): TMAP[f].m2 / TMAP[f].G1 for f in F_ALL}
out["c_floor_measured"] = {str(f): float(kern_cos[f][-8:].mean()) for f in F_ALL}

# -- d, e: fields of whole-torus unit maps -------------------------------------
N_UNITS = 16
F_FIELDS = [0.2, 0.1, 0.05, 0.02]
field = {f: dict(areas=[], cover=[], len1=[]) for f in F_FIELDS}
kurt, var = [], []
for u in range(N_UNITS):
    h = emb.unit_map(n0, Qrot[u])
    var.append(h.var())
    kurt.append(((h - h.mean()) ** 4).mean() / h.var() ** 2 - 3)
    for f in F_FIELDS:
        A = h > emb.QINV(f)
        field[f]["areas"].append(emb.label_torus(A))
        field[f]["cover"].append(A.mean())
        ups = (np.diff(A.astype(np.int8), axis=1) == 1).sum()
        field[f]["len1"].append(A.sum() / ups)
out["unit_variance"] = [float(np.mean(var)), float(np.std(var))]
out["unit_excess_kurtosis_M512"] = float(np.mean(kurt))
n32 = emb.draw_frequencies(32, r0, seed=0)
Q32 = emb.haar_rotation(64, seed=0)
k32 = []
for u in range(16):
    h = emb.unit_map(n32, Q32[u])
    k32.append(((h - h.mean()) ** 4).mean() / h.var() ** 2 - 3)
out["unit_excess_kurtosis_M32"] = float(np.mean(k32))

meas = {}
for f in F_FIELDS:
    areas = np.concatenate(field[f]["areas"]).astype(float)
    n_per_unit = np.mean([len(a) for a in field[f]["areas"]])
    th = emb.QINV(f)
    meas[f] = dict(
        cover=float(np.mean(field[f]["cover"])),
        density=float(n_per_unit / L ** 2 * r_eff ** 2),
        density_theory=float(emb.field_density(th)),
        area=float(areas.mean() / r_eff ** 2),
        area_theory=float(emb.field_area(th)),
        diam=float(2 * np.sqrt(areas.mean() / np.pi) / r_eff),
        diam_theory=float(emb.field_diameter(th)),
        len1=float(np.mean(field[f]["len1"]) / r_eff),
        len1_theory=float(emb.field_length_1d(th)),
        spacing=float((n_per_unit / L ** 2) ** -0.5 / r_eff),
        spacing_theory=float(emb.field_spacing(th)),
        fields_per_unit=float(n_per_unit),
        w_over_r=TMAP[f].w_over_r(),
    )
out["d_fields"] = {str(f): v for f, v in meas.items()}

# -- draw --------------------------------------------------------------------
fs.apply()
cmap_rate = LinearSegmentedColormap.from_list(
    "rate", ["#ffffff", "#f6b79c", fs.ORANGE, "#7a2c0d"])
cmap_div = LinearSegmentedColormap.from_list(
    "div", [fs.BLUE, "#eeeeec", fs.ORANGE])

fig = plt.figure(figsize=(7.0, 6.3))
gs_top = fig.add_gridspec(3, 6, left=0.07, right=0.995, top=0.955, bottom=0.44,
                          wspace=0.06, hspace=0.06)
titles = ["one wave", "rotated", "50% active", "20%", "10%", "2%"]
for i, R in enumerate(R_ROWS):
    for j, (key, img) in enumerate(maps[R]):
        ax = fig.add_subplot(gs_top[i, j])
        if key in ("wave", "rot"):
            v = 3.0 if key == "rot" else 1.5
            ax.imshow(img.T, cmap=cmap_div, vmin=-v, vmax=v, origin="lower",
                      interpolation="nearest")
        else:
            ax.imshow(img.T, cmap=cmap_rate, vmin=0,
                      vmax=max(img.max(), 1e-6), origin="lower",
                      interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True)
            s.set_linewidth(0.4)
            s.set_color(fs.INK_MUTED)
        if i == 0:
            ax.set_title(titles[j], pad=3)
        if j == 0:
            ax.set_ylabel(f"w = {R / LAM:g}", labelpad=3)
            if i == 0:
                fs.panel_label(ax, "a", dx=-0.18, dy=1.05)
        if i == 2 and j == 0:
            lim = (ax.get_xlim(), ax.get_ylim())
            ax.plot([0, 5 * LAM], [-22, -22], color=fs.INK, lw=1.5,
                    clip_on=False, solid_capstyle="butt")
            ax.text(5 * LAM + 12, -22, "5 grid periods", ha="left",
                    va="center", fontsize=7)
            ax.set_xlim(lim[0])
            ax.set_ylim(lim[1])
fig.text(0.012, 0.70, "half-width w (grid periods)", rotation=90,
         va="center", ha="center", fontsize=fs.FONT_PT)

gs_bot = fig.add_gridspec(1, 4, left=0.07, right=0.995, top=0.33, bottom=0.07,
                          wspace=0.52)
ax = fig.add_subplot(gs_bot[0, 0])
x = dists / r_eff
ax.plot(x, kern["raw"], color=fs.INK, lw=1.6, label="ideal code")
ax.plot(x[::3], kern["rot"][::3], "o", ms=2.6, color="white", mec=fs.INK,
        mew=0.7, label="rotated")
cols = fs.ramp(fs.ORANGE, 3)
for f, c in zip([0.5, 0.1, 0.02], cols):
    ax.plot(x[::2], kern[f][::2], "o", ms=2.2, color=c,
            label=f"{100 * f:g}% active")
    ax.plot(x, TMAP[f].pearson(np.clip(kern["raw"], 0, 1)), color=c, lw=0.9)
ax.axhline(0.5, color=fs.RULE, lw=0.6, zorder=0)
# mark each curve's half-width, the distance where it crosses one half
for key_, col_ in zip(["raw", 0.5, 0.1, 0.02], [fs.INK] + list(cols)):
    xh = half_height(dists, kern[key_]) / r_eff
    ax.plot([xh, xh], [-0.05, 0.5], color=col_, lw=0.7, ls=(0, (2, 2)), zorder=1)
    ax.plot([xh], [0.5], "o", ms=4.2, color=col_, mec="white", mew=0.6, zorder=6)
ax.text(half_height(dists, kern["raw"]) / r_eff + 0.07, 0.53, "half-width $w$", fontsize=6.5,
        ha="left", va="bottom")
ax.set_xlabel(r"distance $/\ r$")
ax.set_ylabel("similarity")
ax.set_xlim(0, 3.5)
ax.set_ylim(-0.05, 1.02)
ax.legend(loc="upper right", borderaxespad=0.0, handletextpad=0.4,
          fontsize=6.5)
fs.panel_label(ax, "b", dx=-0.2)

ax = fig.add_subplot(gs_bot[0, 1])
ff = np.geomspace(0.005, 0.5, 40)
tm = [emb.ThresholdMap(emb.QINV(f), n=1501) for f in ff]
ax.plot(100 * ff, [t.w_over_r() for t in tm], color=fs.ORANGE, lw=1.1)
ax.plot(100 * ff, [t.w_over_r("cosine") for t in tm], color=fs.ORANGE, lw=0.9,
        ls=(0, (3, 2)))
ax.plot([100 * f for f in F_ALL], [meas_R[f] for f in F_ALL], "o", ms=3,
        color=fs.ORANGE)
ax.plot([100 * f for f in F_ALL], [meas_Rc[f] for f in F_ALL], "o", ms=3,
        color="white", mec=fs.ORANGE, mew=0.8)
ax.axhline(C_LIN, color=fs.INK, lw=0.8)
ax.text(0.6, C_LIN + 0.02, "no threshold", fontsize=6.5, va="bottom")
ax.text(1.2, 0.51, "mean removed", fontsize=6.5, color=fs.INK_2)
ax.text(11, 1.28, "raw", fontsize=6.5, color=fs.INK_2)
ax.set_xscale("log")
ax.set_xticks([1, 10, 50])
ax.set_xticklabels(["1", "10", "50"])
ax.set_xlabel("active share (%)")
ax.set_ylabel(r"$w\ /\ r$")
ax.set_ylim(0.45, 1.55)
fs.panel_label(ax, "c", dx=-0.2)

ax = fig.add_subplot(gs_bot[0, 2])
ff = np.geomspace(0.007, 0.25, 40)
th = emb.QINV(ff)
two_R = np.array([2 * emb.ThresholdMap(t, n=1501).w_over_r() for t in th])
series = [("spacing", emb.field_spacing(th), "spacing", fs.INK),
          ("diam", emb.field_diameter(th), "diameter", fs.ORANGE),
          ("len1", emb.field_length_1d(th), "length on a track", fs.BLUE)]
for key, y, name, c in series:
    ax.plot(100 * ff, y / two_R, color=c, lw=1.1)
    ax.plot([100 * f for f in F_FIELDS],
            [meas[f][key] / (2 * meas[f]["w_over_r"]) for f in F_FIELDS],
            "o", ms=3, color=c)
ax.text(2.6, 7.6, "field spacing", fontsize=6.5)
ax.text(0.9, 1.25, "field diameter", fontsize=6.5, color=fs.INK)
ax.text(0.9, 0.52, "length on a track", fontsize=6.5, color=fs.INK)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xticks([1, 10])
ax.set_xticklabels(["1", "10"])
ax.set_yticks([0.5, 1, 2, 5, 10])
ax.set_yticklabels(["0.5", "1", "2", "5", "10"])
ax.set_ylim(0.4, 12)
ax.set_xlabel("active share (%)")
ax.set_ylabel(r"size $/\ 2w$")
fs.panel_label(ax, "d", dx=-0.2)

ax = fig.add_subplot(gs_bot[0, 3])
bins = np.linspace(0, 6, 25)
mid = 0.5 * (bins[1:] + bins[:-1])
cols = fs.ramp(fs.ORANGE, 2, lo=0.5)
for f, c in zip([0.1, 0.02], cols):
    a = np.concatenate(field[f]["areas"]) / r_eff ** 2 / emb.field_area(emb.QINV(f))
    hist, _ = np.histogram(a, bins=bins, density=True)
    ax.plot(mid, hist, "o", ms=2.6, color=c, label=f"{100 * f:g}% active")
ax.plot(mid, np.exp(-mid), color=fs.INK, lw=0.9, label="exponential")
ax.set_yscale("log")
ax.set_xlabel("area / predicted mean")
ax.set_ylabel("density")
ax.set_xlim(0, 6)
ax.set_ylim(2e-3, 2)
ax.legend(loc="upper right", borderaxespad=0.0, fontsize=6.5)
fs.panel_label(ax, "e", dx=-0.2)

fs.save(fig, "fig2r_place_fields")

# -- main-text version: example units, similarity, and field sizes ---------------
fig = plt.figure(figsize=(7.0, 6.3))
gs_top = fig.add_gridspec(3, 6, left=0.07, right=0.995, top=0.955, bottom=0.44,
                          wspace=0.06, hspace=0.06)
titles = ["one wave", "rotated", "50% active", "20%", "10%", "2%"]
for i, R in enumerate(R_ROWS):
    for j, (key, img) in enumerate(maps[R]):
        ax = fig.add_subplot(gs_top[i, j])
        if key in ("wave", "rot"):
            v = 3.0 if key == "rot" else 1.5
            ax.imshow(img.T, cmap=cmap_div, vmin=-v, vmax=v, origin="lower",
                      interpolation="nearest")
        else:
            ax.imshow(img.T, cmap=cmap_rate, vmin=0,
                      vmax=max(img.max(), 1e-6), origin="lower",
                      interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True)
            s.set_linewidth(0.4)
            s.set_color(fs.INK_MUTED)
        if i == 0:
            ax.set_title(titles[j], pad=3)
        if j == 0:
            ax.set_ylabel(f"w = {R / LAM:g}", labelpad=3)
            if i == 0:
                fs.panel_label(ax, "a", dx=-0.18, dy=1.05)
        if i == 2 and j == 0:
            lim = (ax.get_xlim(), ax.get_ylim())
            ax.plot([0, 5 * LAM], [-22, -22], color=fs.INK, lw=1.5,
                    clip_on=False, solid_capstyle="butt")
            ax.text(5 * LAM + 12, -22, "5 grid periods", ha="left",
                    va="center", fontsize=7)
            ax.set_xlim(lim[0])
            ax.set_ylim(lim[1])
fig.text(0.012, 0.70, "half-width w (grid periods)", rotation=90,
         va="center", ha="center", fontsize=fs.FONT_PT)

gs_bot = fig.add_gridspec(1, 2, left=0.07, right=0.995, top=0.33, bottom=0.07,
                          wspace=0.22)
ax = fig.add_subplot(gs_bot[0, 0])
x = dists / r_eff
ax.plot(x, kern["raw"], color=fs.INK, lw=1.6, label="ideal code")
ax.plot(x[::3], kern["rot"][::3], "o", ms=2.6, color="white", mec=fs.INK,
        mew=0.7, label="rotated")
cols = fs.ramp(fs.ORANGE, 3)
for f, c in zip([0.5, 0.1, 0.02], cols):
    ax.plot(x[::2], kern[f][::2], "o", ms=2.2, color=c,
            label=f"{100 * f:g}% active")
    ax.plot(x, TMAP[f].pearson(np.clip(kern["raw"], 0, 1)), color=c, lw=0.9)
ax.axhline(0.5, color=fs.RULE, lw=0.6, zorder=0)
# mark each curve's half-width, the distance where it crosses one half
for key_, col_ in zip(["raw", 0.5, 0.1, 0.02], [fs.INK] + list(cols)):
    xh = half_height(dists, kern[key_]) / r_eff
    ax.plot([xh, xh], [-0.05, 0.5], color=col_, lw=0.7, ls=(0, (2, 2)), zorder=1)
    ax.plot([xh], [0.5], "o", ms=4.2, color=col_, mec="white", mew=0.6, zorder=6)
ax.text(half_height(dists, kern["raw"]) / r_eff + 0.07, 0.53, "half-width $w$", fontsize=6.5,
        ha="left", va="bottom")
ax.set_xlabel(r"distance $/\ r$")
ax.set_ylabel("similarity")
ax.set_xlim(0, 3.5)
ax.set_ylim(-0.05, 1.02)
ax.legend(loc="upper right", borderaxespad=0.0, handletextpad=0.4,
          fontsize=6.5)
fs.panel_label(ax, "b", dx=-0.1)

ax = fig.add_subplot(gs_bot[0, 1])
ff = np.geomspace(0.007, 0.25, 40)
th = emb.QINV(ff)
two_R = np.array([2 * emb.ThresholdMap(t, n=1501).w_over_r() for t in th])
series = [("spacing", emb.field_spacing(th), "spacing", fs.INK),
          ("diam", emb.field_diameter(th), "diameter", fs.ORANGE),
          ("len1", emb.field_length_1d(th), "length on a track", fs.BLUE)]
for key, y, name, c in series:
    ax.plot(100 * ff, y / two_R, color=c, lw=1.1)
    ax.plot([100 * f for f in F_FIELDS],
            [meas[f][key] / (2 * meas[f]["w_over_r"]) for f in F_FIELDS],
            "o", ms=3, color=c)
ax.text(2.6, 7.6, "field spacing", fontsize=6.5)
ax.text(0.9, 1.25, "field diameter", fontsize=6.5, color=fs.INK)
ax.text(0.9, 0.52, "length on a track", fontsize=6.5, color=fs.INK)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xticks([1, 10])
ax.set_xticklabels(["1", "10"])
ax.set_yticks([0.5, 1, 2, 5, 10])
ax.set_yticklabels(["0.5", "1", "2", "5", "10"])
ax.set_ylim(0.4, 12)
ax.set_xlabel("active share (%)")
ax.set_ylabel(r"size $/\ 2w$")
fs.panel_label(ax, "c", dx=-0.1)

fs.save(fig, "figM2_place_fields")

(fs.FIGDIR / "fig2r_numbers.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
