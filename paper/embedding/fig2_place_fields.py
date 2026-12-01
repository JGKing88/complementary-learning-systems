"""Figure 2: rotation and threshold turn the ideal code into place fields.

Run from the repo root, after sim_threshold_radius.py (which writes the
whole-torus measurements of the radius that panels c and d plot):
    python paper/embedding/sim_threshold_radius.py
    python paper/embedding/sim_threshold_radius.py 2048      # optional, N = 4096
    python paper/embedding/fig2_place_fields.py

Panels
  a  one unit before the rotation, after it, and at four thresholds, for
     three values of the radius R (each row holds R fixed by choosing r)
  b  similarity against distance at fixed r: unrotated, rotated, thresholded
  c  half-height distance w and radius R, over r, against the active share
  d  field diameter, field length on a track and field spacing, each over R,
     against the active share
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
F_MAPS = [0.5, 0.2, 0.1, 0.05]
TMAP = {f: emb.ThresholdMap(emb.QINV(f)) for f in
        [0.5, 0.35, 0.2, 0.1, 0.05, 0.02, 0.01]}
C_LIN = emb.w_over_r_linear()

sim = {}
for n_units in (1024, 4096):
    path = fs.FIGDIR / f"threshold_radius_N{n_units}.json"
    if path.exists():
        sim[n_units] = json.loads(path.read_text())["codes"]
if 1024 not in sim:
    raise SystemExit("run paper/embedding/sim_threshold_radius.py first")

# -- a: maps -----------------------------------------------------------------
R_ROWS = [12.0, 24.0, 48.0]          # cells: 1, 2 and 4 grid periods
PATCH = 480                          # 40 grid periods
UNIT = 3
maps, r_used = {}, {}
for R in R_ROWS:
    row = []
    r_lin = emb.r_for_radius(R, N)
    r_used[R] = {"none": r_lin}
    n = emb.draw_frequencies(M, r_lin, seed=0)
    wave = np.sqrt(2) * emb.wave_sum_map(n[:1], np.ones(1), np.zeros(1))
    row.append(("wave", wave[:PATCH, :PATCH]))
    row.append(("rot", emb.unit_map(n, Qrot[UNIT])[:PATCH, :PATCH]))
    for f in F_MAPS:
        r = emb.r_for_radius(R, N, emb.QINV(f))
        r_used[R][str(f)] = r
        n = emb.draw_frequencies(M, r, seed=0)
        h = emb.unit_map(n, Qrot[UNIT])[:PATCH, :PATCH]
        row.append((f, np.maximum(h - emb.QINV(f), 0.0)))
    maps[R] = row
out["a_r_cells_for_each_R"] = {str(R): v for R, v in r_used.items()}

# -- b, c: population kernel at fixed r ---------------------------------------
r0 = 16.0
n0 = emb.draw_frequencies(M, r0, seed=0)
ref = rng.integers(0, L, size=(500, 2))
Y0 = emb.ideal_code(n0, ref) @ Qrot.T * np.sqrt(N)
dists = np.arange(0, 57, 1)
F_ALL = [0.5, 0.35, 0.2, 0.1, 0.05, 0.02]
kern = {f: [] for f in F_ALL}
kern["raw"], kern["rot"] = [], []
Z0 = emb.ideal_code(n0, ref)
for d in dists:
    offs = emb.ring_offsets(d, 4, rng)
    Z1 = np.concatenate([emb.ideal_code(n0, ref + off) for off in offs])
    Y1 = Z1 @ Qrot.T * np.sqrt(N)
    Z0r, Y0r = np.tile(Z0, (len(offs), 1)), np.tile(Y0, (len(offs), 1))
    kern["raw"].append(np.mean((Z0r * Z1).sum(1)))
    kern["rot"].append(np.mean((Y0r * Y1).sum(1)) / N)
    for f in F_ALL:
        th = emb.QINV(f)
        kern[f].append(emb.pooled_similarity(np.maximum(Y0r - th, 0),
                                             np.maximum(Y1 - th, 0))[1])
kern = {k: np.array(v) for k, v in kern.items()}
out["b_max_abs_raw_minus_rot"] = float(np.abs(kern["raw"] - kern["rot"]).max())


def half_height(d, y):
    i = np.argmax(y < 0.5)
    return float(d[i - 1] + (y[i - 1] - 0.5) / (y[i - 1] - y[i]))


# the draw's own width, so the comparison is with this draw's kernel
r_eff = half_height(dists, kern["raw"]) / C_LIN
out["c_r_eff"] = r_eff
meas_w = {f: half_height(dists, kern[f]) / r_eff for f in F_ALL}
out["c_w_over_r_measured"] = {str(f): v for f, v in meas_w.items()}
out["c_w_over_r_theory"] = {str(f): TMAP[f].w_over_r() for f in F_ALL}
# the same prediction through this draw's own kernel K_M instead of k
out["c_w_over_r_theory_own_kernel"] = {
    str(f): half_height(dists, TMAP[f].pearson(np.clip(kern["raw"], 0, 1)))
    / r_eff for f in F_ALL}
out["c_floor_theory"] = {str(f): TMAP[f].m2 / TMAP[f].G1 for f in F_ALL}

# radius: theory at N = 1024 and 4096, and the whole-torus measurements
F_SIM = [0.5, 0.2, 0.1, 0.05, 0.02]
F_LINE = np.array([0.5, 0.4, 0.3, 0.2, 0.14, 0.1, 0.07, 0.05, 0.035, 0.025])
rad_line = {n_units: [emb.radius_threshold(emb.QINV(f), n_units, r0)["R_over_r"]
                      for f in F_LINE] for n_units in (1024, 4096)}
out["c_radius"] = {}
for n_units, codes in sim.items():
    out["c_radius"][str(n_units)] = {
        f: dict(R_over_r=codes[f]["R_over_r"], R_over_r_pred=codes[f]["R_over_r_pred"],
                R_over_r_gauss=codes[f].get("R_over_r_gauss"),
                A=codes[f]["A"], A_pred=codes[f]["A_pred"],
                A_gauss=codes[f].get("A_gauss"), far_sd=codes[f]["far_sd"],
                far_sd_pred=codes[f]["far_sd_pred"])
        for f in (str(x) for x in F_SIM)}
    out["c_radius"][str(n_units)]["none"] = {
        k: float(codes["none"][k]) for k in
        ("R_over_r", "R_over_r_pred", "A", "A_pred", "far_sd", "far_sd_pred")}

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
    pred = emb.radius_threshold(th, N, r0)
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
        R_over_r_theory=pred["R_over_r"],
        R_over_r_measured=sim[1024][str(f)]["R_over_r"],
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
titles = ["one wave", "rotated", "50% active", "20%", "10%", "5%"]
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
            ax.set_ylabel(f"R = {R / LAM:g}", labelpad=3)
            if i == 0:
                fs.panel_label(ax, "a", dx=-0.18, dy=1.05)
        if i == 2 and j == 0:
            lim = (ax.get_xlim(), ax.get_ylim())
            ax.plot([0, 5 * LAM], [-30, -30], color=fs.INK, lw=1.5,
                    clip_on=False, solid_capstyle="butt")
            ax.text(5 * LAM + 16, -30, "5 grid periods", ha="left",
                    va="center", fontsize=7)
            ax.set_xlim(lim[0])
            ax.set_ylim(lim[1])
fig.text(0.012, 0.70, "radius R (grid periods)", rotation=90,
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
ax.set_xlabel(r"distance $/\ r$")
ax.set_ylabel("similarity")
ax.set_xlim(0, 3.5)
ax.set_ylim(-0.05, 1.02)
ax.legend(loc="upper right", borderaxespad=0.0, handletextpad=0.4,
          fontsize=6.5)
fs.panel_label(ax, "b", dx=-0.2)

ax = fig.add_subplot(gs_bot[0, 1])
ff = np.geomspace(0.02, 0.5, 40)
tm = [emb.ThresholdMap(emb.QINV(f), n=1501) for f in ff]
ax.plot(100 * ff, [t.w_over_r() for t in tm], color=fs.ORANGE, lw=1.1)
ax.plot([100 * f for f in F_ALL], [meas_w[f] for f in F_ALL], "o", ms=3,
        color=fs.ORANGE)
ax.plot(100 * F_LINE, rad_line[1024], color=fs.INK, lw=1.1)
ax.plot(100 * F_LINE, rad_line[4096], color=fs.INK, lw=0.9, ls=(0, (3, 2)))
ax.plot([100 * f for f in F_SIM],
        [sim[1024][str(f)]["R_over_r"] for f in F_SIM], "o", ms=3, color=fs.INK)
if 4096 in sim:
    ax.plot([100 * f for f in F_SIM],
            [sim[4096][str(f)]["R_over_r"] for f in F_SIM], "o", ms=3,
            color="white", mec=fs.INK, mew=0.8)
ax.text(33, 0.74, "w", fontsize=7.5, style="italic", color=fs.INK)
ax.text(9.5, 1.07, "R, N = 1024", fontsize=6.5, ha="left")
ax.text(2.1, 1.85, "R, N = 4096", fontsize=6.5, ha="left")
ax.set_xscale("log")
ax.set_xticks([2, 5, 10, 20, 50])
ax.set_xticklabels(["2", "5", "10", "20", "50"])
ax.set_xlim(1.8, 55)
ax.set_xlabel("active share (%)")
ax.set_ylabel(r"length $/\ r$")
ax.set_ylim(0.3, 2.45)
fs.panel_label(ax, "c", dx=-0.2)

ax = fig.add_subplot(gs_bot[0, 3 - 1])
F_D = F_LINE[F_LINE <= 0.2]
th = emb.QINV(F_D)
R_line = np.array(rad_line[1024])[F_LINE <= 0.2]
series = [("spacing", emb.field_spacing(th), fs.INK),
          ("diam", emb.field_diameter(th), fs.ORANGE),
          ("len1", emb.field_length_1d(th), fs.BLUE)]
for key, y, c in series:
    ax.plot(100 * F_D, y / R_line, color=c, lw=1.1)
    ax.plot([100 * f for f in F_FIELDS],
            [meas[f][key] / meas[f]["R_over_r_measured"] for f in F_FIELDS],
            "o", ms=3, color=c)
ax.text(5.5, 9.0, "field spacing", fontsize=6.5)
ax.text(2.0, 2.75, "field diameter", fontsize=6.5)
ax.text(6.5, 0.72, "length on a track", fontsize=6.5)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xticks([2, 5, 10, 20])
ax.set_xticklabels(["2", "5", "10", "20"])
ax.set_xlim(1.8, 22)
ax.set_yticks([0.5, 1, 2, 5, 10, 20])
ax.set_yticklabels(["0.5", "1", "2", "5", "10", "20"])
ax.set_ylim(0.5, 25)
ax.set_xlabel("active share (%)")
ax.set_ylabel(r"size $/\ R$")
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

fs.save(fig, "fig2_place_fields")
(fs.FIGDIR / "fig2_numbers.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: out[k] for k in ("a_r_cells_for_each_R", "c_radius")}, indent=1))
print({f: {k: round(v, 3) for k, v in meas[f].items()
           if k in ("diam", "len1", "spacing", "R_over_r_theory", "R_over_r_measured")}
       for f in F_FIELDS})
