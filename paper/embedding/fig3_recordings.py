"""Figure 3: the constrained family against recordings.

Run from the repo root:
    python paper/embedding/fig3_recordings.py

Panels
  a  field size against the full width of the population-vector kernel, for
     every population where both were measured, with the model's band
  b  field size and kernel width in units of the local grid spacing
  c  field length the model predicts on a track once the kernel width is
     fixed, against the active share, with the three CA3 levels of
     Kjelstrup et al. (2008)

Every number below is taken from the literature review in
docs/LITERATURE_PLACE_FIELDS_POPULATION_SIMILARITY.md (branch
worktree-tuning-viewer). Values marked "fig" were read from published
figures there.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import emb
import figstyle as fs

# (kernel full width at 0.5 [lo, hi], field size [lo, hi]) in metres
PAIRS = {
    # Kjelstrup et al. 2008, 18 m track. Kernel: dorsal 0.5 at about 0.4 m
    # (fig); intermediate and ventral full widths 3.71 and 6.66 m. Fields:
    # mean +- s.e.m. of 0.98 +- 0.03, 3.73 +- 0.43, 5.52 +- 0.54 m.
    "CA3 dorsal": dict(fw=(0.8, 0.8), size=(0.95, 1.01), region="CA3"),
    "CA3 intermediate": dict(fw=(3.71, 3.71), size=(3.30, 4.16), region="CA3"),
    "CA3 ventral": dict(fw=(6.66, 6.66), size=(4.98, 6.06), region="CA3"),
    # Dorsal CA1, each from one study that measured both on a track.
    # Resnik et al. 2012, mouse, 1.4 m track: 0.5 at 9.0 cm, median field 19 cm.
    "Resnik": dict(fw=(0.18, 0.18), size=(0.19, 0.19), region="CA1"),
    # Mao et al. 2017, mouse, 1.5 m belt: 0.5 at 13.4 cm; fields 37.0 +- 0.8 cm.
    "Mao CA1": dict(fw=(0.268, 0.268), size=(0.362, 0.378), region="CA1"),
    # Blair et al. 2023, rat, 2.5 m path: 0.5 at 15-17 cm; fields about 45 cm
    # at half of the peak.
    "Blair": dict(fw=(0.30, 0.34), size=(0.45, 0.45), region="CA1"),
    # Mao et al. 2017, mouse retrosplenial cortex, same belt: 0.5 at 13.2 cm;
    # fields 39.6 +- 1.2 cm.
    "Mao RSC": dict(fw=(0.264, 0.264), size=(0.384, 0.408), region="RSC"),
}
REGION_COL = {"CA3": fs.INK, "CA1": fs.BLUE, "RSC": fs.AQUA}
REGION_NAME = {"CA3": "CA3, three levels", "CA1": "dorsal CA1",
               "RSC": "retrosplenial"}

# Sizes over the local grid spacing: (field [lo, hi], kernel width [lo, hi]).
# CA3 levels are paired with Brun et al. 2008 on the same track (dorsal
# 0.91-1.71 m, intermediate 2.02-3.01 m, ventral 2.69-3.70 m). None where a
# quantity was not measured.
BRUN = {"dorsal": (0.91, 1.71), "intermediate": (2.02, 3.01),
        "ventral": (2.69, 3.70)}


def over(x, spacing):
    return (x / spacing[1], x / spacing[0])


GRID_UNITS = [
    ("CA3 ventral", over(5.52, BRUN["ventral"]), over(6.66, BRUN["ventral"])),
    ("CA3 intermediate", over(3.73, BRUN["intermediate"]),
     over(3.71, BRUN["intermediate"])),
    ("CA3 dorsal", over(0.98, BRUN["dorsal"]), over(0.8, BRUN["dorsal"])),
    # mouse dorsal CA1 fields of 19 to 37 cm (Resnik 2012, Mao 2017) over the
    # 36 cm mouse grid spacing of Mallory et al. 2018
    ("CA1 dorsal (mouse)", (0.52, 1.02), None),
    ("MEC non-grid (rat)", (0.40, 0.50), None),
    ("MEC non-grid (mouse)", (1.55, 1.55), None),
]

out = {}
F_BAND = (0.01, 0.20)
ratio = {}
for f in (0.01, 0.02, 0.05, 0.10, 0.20, 0.35, 0.50):
    th = emb.QINV(f)
    two_R = 2 * emb.ThresholdMap(th).R_over_r()
    ratio[f] = dict(track=emb.field_length_1d(th) / two_R,
                    diam=(emb.field_diameter(th) / two_R if f < 0.5 else None),
                    spacing=(emb.field_spacing(th) / two_R if f < 0.5 else None))
out["ratio_size_over_kernel_width"] = {str(k): v for k, v in ratio.items()}
out["observed_ratio"] = {k: [v["size"][0] / v["fw"][1], v["size"][1] / v["fw"][0]]
                         for k, v in PAIRS.items()}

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
ax.axvspan(2 * BRUN["ventral"][0], 3 * BRUN["ventral"][1], color=fs.RULE,
           alpha=0.6, lw=0)
ax.text(np.sqrt(2 * 2.69 * 3 * 3.70), 0.125, "2 to 3 of the\nlargest grid\nperiods",
        fontsize=6, ha="center", va="bottom", color=fs.INK_2)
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
                  (2.2, 7.6, "ventral")):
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
ax.set_xlabel("kernel full width at half height (m)")
ax.set_ylabel("field size (m)")
ax.set_aspect("equal")
fs.panel_label(ax, "a", dx=-0.2)

# -- b ------------------------------------------------------------------------
ax = axs[1]
names = [g[0] for g in GRID_UNITS] + ["model"]
y = np.arange(len(names))[::-1]
th10, th02 = emb.QINV(0.10), emb.QINV(0.02)
for yi, (name, field, kern) in zip(y, GRID_UNITS):
    ax.plot(field, [yi + 0.14] * 2, color=fs.ORANGE, lw=3, solid_capstyle="butt")
    if field[0] == field[1]:
        ax.plot([field[0]], [yi + 0.14], "|", color=fs.ORANGE, ms=6, mew=2)
    if kern is not None:
        ax.plot(kern, [yi - 0.14] * 2, color=fs.INK, lw=3, solid_capstyle="butt")
# model: kernel full width of 2 to 4 periods; fields from the 2D diameter at
# 2 to 20% active
kern_m = (2.0, 4.0)
r_lo = min(ratio[0.02]["diam"], ratio[0.20]["diam"])
r_hi = max(ratio[0.02]["diam"], ratio[0.20]["diam"])
field_m = (kern_m[0] * r_lo, kern_m[1] * r_hi)
ax.plot(field_m, [y[-1] + 0.14] * 2, color=fs.ORANGE, lw=3, solid_capstyle="butt")
ax.plot(kern_m, [y[-1] - 0.14] * 2, color=fs.INK, lw=3, solid_capstyle="butt")
ax.axhline(0.5, color=fs.RULE, lw=0.6)
ax.set_yticks(y)
ax.set_yticklabels(names, fontsize=6.5)
ax.set_xscale("log")
ax.set_xlim(0.2, 8)
ax.set_xticks([0.25, 0.5, 1, 2, 4])
ax.set_xticklabels(["0.25", "0.5", "1", "2", "4"])
ax.set_xlabel("size / local grid spacing")
ax.plot([], [], color=fs.ORANGE, lw=3, label="field")
ax.plot([], [], color=fs.INK, lw=3, label="kernel width")
ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2,
          borderaxespad=0.0, fontsize=6.5, columnspacing=1.0)
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
fs.panel_label(ax, "b", dx=-0.52)
out["model_field_over_period"] = field_m

# -- c ------------------------------------------------------------------------
ax = axs[2]
ff = np.geomspace(0.01, 0.5, 60)
rat = np.array([emb.field_length_1d(emb.QINV(f))
                / (2 * emb.ThresholdMap(emb.QINV(f), n=1501).R_over_r())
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
print(json.dumps(out, indent=1))
