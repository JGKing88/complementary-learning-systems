"""Figure 3: the model against recordings.

Run from the repo root:
    python paper/embedding/fig3_recordings.py

Panels
  a  field size against the full width at half height of the
     population-vector kernel (2w), for every study that reports both on a
     track, with the model's band and the widest kernel a readout of grid
     cells can have
  b  for each recording, as shares of the environment size E: field size,
     kernel width 2w, and the distance at which the correlation reaches zero
     (the nearest reported quantity to the radius R). The model row has
     R = E / 2
  c  field length the model predicts on a track once the kernel width is
     fixed to the measured one, against the active share, for the three CA3
     levels of Kjelstrup et al. (2008)

E is the longest distance between two places in the environment: the length
of a track, half the length of a closed belt.

Every number below is taken from the literature review in
docs/LITERATURE_PLACE_FIELDS_POPULATION_SIMILARITY.md (branch
worktree-tuning-viewer). Kernel distances were read from published figures
there.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import emb
import figstyle as fs

# name: environment size E, kernel full width at 0.5 (lo, hi), field size
# (lo, hi), distance at which the correlation reaches zero (lo, hi), all in
# metres, and the region.
PAIRS = {
    # Kjelstrup et al. 2008, 18 m track, 16.5 m analysed. Kernel: dorsal 0.5
    # at about 0.4 m and below 0.1 by about 1 m; intermediate and ventral full
    # widths 3.71 and 6.66 m, zero at about 7 and 10.5 m. Fields: mean +- s.e.m.
    # of 0.98 +- 0.03, 3.73 +- 0.43, 5.52 +- 0.54 m.
    "CA3 ventral": dict(E=16.5, fw=(6.66, 6.66), size=(4.98, 6.06),
                        zero=(10.5, 10.5), region="CA3"),
    "CA3 intermediate": dict(E=16.5, fw=(3.71, 3.71), size=(3.30, 4.16),
                             zero=(7.0, 7.0), region="CA3"),
    "CA3 dorsal": dict(E=16.5, fw=(0.8, 0.8), size=(0.95, 1.01),
                       zero=(1.0, 1.0), region="CA3"),
    # Resnik et al. 2012, mouse, 1.4 m track: 0.5 at 9.0 cm, zero at 26-29 cm,
    # median field 19 cm.
    "CA1 dorsal, 1.4 m": dict(E=1.4, fw=(0.18, 0.18), size=(0.19, 0.19),
                              zero=(0.26, 0.29), region="CA1"),
    # Mao et al. 2017, mouse, closed 1.5 m belt: 0.5 at 13.4 cm, zero at 33 cm;
    # fields 37.0 +- 0.8 cm.
    "CA1 dorsal, 0.75 m": dict(E=0.75, fw=(0.268, 0.268), size=(0.362, 0.378),
                               zero=(0.33, 0.33), region="CA1"),
    # Mao et al. 2017, retrosplenial cortex, same belt: 0.5 at 13.2 cm, zero at
    # 37.8 cm; fields 39.6 +- 1.2 cm.
    "retrosplenial, 0.75 m": dict(E=0.75, fw=(0.264, 0.264), size=(0.384, 0.408),
                                  zero=(0.378, 0.378), region="RSC"),
}
REGION_COL = {"CA3": fs.INK, "CA1": fs.BLUE, "RSC": fs.AQUA}
REGION_NAME = {"CA3": "CA3, three levels", "CA1": "dorsal CA1",
               "RSC": "retrosplenial"}

# Largest grid spacing on the 18 m track (Brun et al. 2008, ventral sites).
LAM_MAX = (2.69, 3.70)

out = {}
ratio = {}
for f in (0.01, 0.02, 0.05, 0.10, 0.20, 0.35, 0.50):
    th = emb.QINV(f)
    two_w = 2 * emb.ThresholdMap(th).w_over_r()
    ratio[f] = dict(track=emb.field_length_1d(th) / two_w,
                    diam=(emb.field_diameter(th) / two_w if f < 0.5 else None),
                    spacing=(emb.field_spacing(th) / two_w if f < 0.5 else None))
out["ratio_size_over_kernel_width"] = {str(k): v for k, v in ratio.items()}
out["observed_field_over_kernel"] = {
    k: [v["size"][0] / v["fw"][1], v["size"][1] / v["fw"][0]] for k, v in PAIRS.items()}
out["observed_kernel_over_E"] = {
    k: [v["fw"][0] / v["E"], v["fw"][1] / v["E"]] for k, v in PAIRS.items()}
out["observed_field_over_E"] = {
    k: [v["size"][0] / v["E"], v["size"][1] / v["E"]] for k, v in PAIRS.items()}
out["observed_zero_over_E"] = {
    k: [v["zero"][0] / v["E"], v["zero"][1] / v["E"]] for k, v in PAIRS.items()}
out["observed_zero_over_w"] = {
    k: [2 * v["zero"][0] / v["fw"][1], 2 * v["zero"][1] / v["fw"][0]]
    for k, v in PAIRS.items()}

# The model with R = E / 2 at 10% active, for populations of 10^3 to 10^5
# units. The ratio R / w grows with the number of units, so a larger
# population reaches the same radius with a narrower kernel.
TH10 = emb.QINV(0.10)
model = {}
for n_units in (1024, 10 ** 4, 10 ** 5):
    d = emb.radius_threshold(TH10, n_units, 16.0)
    model[n_units] = dict(
        R_over_w=d["R_over_r"] / d["w_over_r"],
        kernel_over_E=d["w_over_r"] / d["R_over_r"],           # 2w / E, R = E/2
        field_over_E=emb.field_length_1d(TH10) / (2 * d["R_over_r"]))
out["model_R_is_half_E"] = {str(k): v for k, v in model.items()}

fs.apply()
fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.55),
                        gridspec_kw=dict(width_ratios=[1.05, 1.0, 1.0]))
plt.subplots_adjust(left=0.07, right=0.995, bottom=0.17, top=0.9, wspace=0.62)

# -- a ------------------------------------------------------------------------
ax = axs[0]
x = np.geomspace(0.1, 20, 50)
# every pair was recorded on a track, so the band is the model's field length
# on a track over the kernel width, for 1 to 50% active
lo, hi = ratio[0.01]["track"], ratio[0.5]["track"]
ax.fill_between(x, lo * x, hi * x, color=fs.ORANGE, alpha=0.22, lw=0)
ax.plot(x, ratio[0.1]["track"] * x, color=fs.ORANGE, lw=0.9)
# a readout of grid cells cannot give a kernel wider than half the largest
# grid period
ax.axvspan(LAM_MAX[0] / 2, LAM_MAX[1] / 2, color=fs.RULE, alpha=0.7, lw=0)
ax.text(np.sqrt(LAM_MAX[0] * LAM_MAX[1]) / 2 * 0.93, 0.125,
        "half the largest\ngrid period", fontsize=6, ha="right", va="bottom",
        color=fs.INK_2)
seen = set()
for name, v in PAIRS.items():
    fw, sz = v["fw"], v["size"]
    xm, ym = np.sqrt(fw[0] * fw[1]), np.sqrt(sz[0] * sz[1])
    col = REGION_COL[v["region"]]
    ax.plot([fw[0], fw[1]], [ym, ym], color=col, lw=0.9)
    ax.plot([xm, xm], [sz[0], sz[1]], color=col, lw=0.9)
    ax.plot([xm], [ym], "o", ms=4, color=col, mec="white", mew=0.6, zorder=5,
            label=None if v["region"] in seen else REGION_NAME[v["region"]])
    seen.add(v["region"])
for lx, ly, s in ((1.0, 0.68, "dorsal"), (4.6, 2.6, "intermediate"),
                  (7.9, 4.3, "ventral")):
    ax.text(lx, ly, s, fontsize=6.5, ha="left", va="center")
ax.fill_between([], [], [], color=fs.ORANGE, alpha=0.22, lw=0,
                label="model, 1 to 50% active")
ax.legend(loc="upper left", borderaxespad=0.0, fontsize=6.5,
          handletextpad=0.4, labelspacing=0.3)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(0.1, 20)
ax.set_ylim(0.1, 20)
ax.set_xticks([0.1, 1, 10])
ax.set_xticklabels(["0.1", "1", "10"])
ax.set_yticks([0.1, 1, 10])
ax.set_yticklabels(["0.1", "1", "10"])
ax.set_xlabel(r"kernel full width at half height, $2w$ (m)")
ax.set_ylabel("field size (m)")
ax.set_aspect("equal")
fs.panel_label(ax, "a", dx=-0.2)

# -- b ------------------------------------------------------------------------
ax = axs[1]
names = list(PAIRS) + ["model, R = E / 2"]
y = np.arange(len(names))[::-1]


def mark(vals, yy, col, marker="|", **kw):
    if vals[1] / vals[0] > 1.08:
        ax.plot(vals, [yy] * 2, color=col, lw=3, solid_capstyle="butt")
    else:
        ax.plot([np.sqrt(vals[0] * vals[1])], [yy], marker, color=col, **kw)


for yi, (name, v) in zip(y, PAIRS.items()):
    E = v["E"]
    mark((v["size"][0] / E, v["size"][1] / E), yi + 0.22, fs.ORANGE, ms=6.5, mew=2.2)
    mark((v["fw"][0] / E, v["fw"][1] / E), yi, fs.INK, ms=6.5, mew=2.2)
    z = np.sqrt(v["zero"][0] * v["zero"][1]) / E
    ax.plot([z], [yi - 0.22], "D", ms=3.6, color="white", mec=fs.INK, mew=0.8)
# model at 10% active: bands over 10^3 to 10^5 units, radius at E / 2
ks = [m["kernel_over_E"] for m in model.values()]
fl = [m["field_over_E"] for m in model.values()]
ax.plot([min(fl), max(fl)], [y[-1] + 0.22] * 2, color=fs.ORANGE, lw=3,
        solid_capstyle="butt")
ax.plot([min(ks), max(ks)], [y[-1]] * 2, color=fs.INK, lw=3, solid_capstyle="butt")
ax.plot([0.5], [y[-1] - 0.22], "D", ms=3.6, color=fs.INK, mec=fs.INK, mew=0.8)
ax.axvline(0.5, color=fs.RULE, lw=0.6, zorder=0)
ax.axhline(0.5, color=fs.RULE, lw=0.6)
ax.set_yticks(y)
ax.set_yticklabels(names, fontsize=6.5)
ax.set_xscale("log")
ax.set_xlim(0.035, 1.3)
ax.set_xticks([0.05, 0.1, 0.2, 0.5, 1])
ax.set_xticklabels(["0.05", "0.1", "0.2", "0.5", "1"])
ax.set_xlabel("size / environment size E")
ax.plot([], [], color=fs.ORANGE, lw=3, label="field")
ax.plot([], [], color=fs.INK, lw=3, label=r"$2w$")
ax.plot([], [], "D", ms=3.6, color="white", mec=fs.INK, mew=0.8, label="reaches zero")
ax.legend(loc="lower left", bbox_to_anchor=(-0.55, 1.0), ncol=3,
          borderaxespad=0.0, fontsize=6.5, columnspacing=0.9, handletextpad=0.4)
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
fs.panel_label(ax, "b", dx=-0.62)

# -- c ------------------------------------------------------------------------
ax = axs[2]
ff = np.geomspace(0.01, 0.5, 60)
rat = np.array([emb.field_length_1d(emb.QINV(f))
                / (2 * emb.ThresholdMap(emb.QINV(f), n=1501).w_over_r())
                for f in ff])
levels = [("CA3 ventral", "ventral", 2), ("CA3 intermediate", "intermediate", 1),
          ("CA3 dorsal", "dorsal", 0)]
cols = fs.ramp(fs.ORANGE, 3)
pred = {}
for name, short, ci in levels:
    fw = PAIRS[name]["fw"][0]
    sz = PAIRS[name]["size"]
    ax.plot(100 * ff, fw * rat, color=cols[ci], lw=1.2)
    ax.fill_between([1, 50], [sz[0]] * 2, [sz[1]] * 2, color=fs.INK, alpha=0.13,
                    lw=0)
    ax.text(54, fw * rat[-1], short, fontsize=6.5, va="center", ha="left",
            clip_on=False)
    # active share at which the curve meets the observed mean
    mean = {"CA3 dorsal": 0.98, "CA3 intermediate": 3.73, "CA3 ventral": 5.52}[name]
    i = np.argmin(np.abs(fw * rat - mean))
    pred[name] = dict(kernel_width_m=fw, observed_mean_m=mean,
                      predicted_at_2pct=float(fw * ratio[0.02]["track"]),
                      predicted_at_20pct=float(fw * ratio[0.20]["track"]),
                      active_share_matching_mean=float(ff[i]))
out["c_predictions"] = pred
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(1, 50)
ax.set_ylim(0.45, 14)
ax.set_xticks([1, 10, 50])
ax.set_xticklabels(["1", "10", "50"])
ax.set_yticks([0.5, 1, 2, 5, 10])
ax.set_yticklabels(["0.5", "1", "2", "5", "10"])
ax.set_xlabel("active share (%)")
ax.set_ylabel("field length on a track (m)")
fs.panel_label(ax, "c", dx=-0.2)

fs.save(fig, "fig3_recordings")
(fs.FIGDIR / "fig3_numbers.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: out[k] for k in ("model_R_is_half_E", "observed_zero_over_E",
                                      "observed_zero_over_w", "observed_kernel_over_E",
                                      "observed_field_over_E")}, indent=1))
