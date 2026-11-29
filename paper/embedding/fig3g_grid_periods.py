"""Figure 3 of the reduced draft: the code and the recordings in grid periods.

Run from the repo root:
    python paper/embedding/fig3g_grid_periods.py

Panels
  a  our code: field length on a track against the half-width w, both over the
     largest grid period, for active shares from 1 to 50%. The three CA3
     levels of Kjelstrup et al. (2008) are placed at their measured half-width
     and mean field length. Their position along the band depends on the
     largest grid period, which is not known: the marker uses 3.7 m, the
     largest spacing measured on that track (Brun et al. 2008), and the line
     runs from 10 m (extrapolated, Stensola et al. 2012) to 2.7 m.
  b  the grid period a direct readout of grid cells would need, 4 w, for each
     rat recording, against measured rat grid spacings: five modules in boxes
     (Stensola et al. 2012) and the intermediate and ventral sites on the 18 m
     track (Brun et al. 2008).

The limit behind panel b is that a grid module's kernel has half-width at most
a quarter of its period (Section 4 of the draft), so 4 w is a lower bound.
Data and conversions are those of fig3r_recordings.py.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import optimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import emb
import figstyle as fs

Q, QINV = emb.Q, emb.QINV
_c = {}


def c(theta):
    key = round(float(theta), 4)
    if key not in _c:
        _c[key] = emb.ThresholdMap(theta).w_over_r()
    return _c[key]


def from_track(length, rate):
    theta = QINV(length * rate)
    return length / emb.field_length_1d(theta), theta


def rate_from_count_among_active(count, track, length):
    mu = optimize.brentq(lambda m: m / (1 - np.exp(-m)) - count, 1e-6, 50)
    return mu / (track + length)


# CA3 on the 18 m track: measured half-width (m), mean field length (m), count among active
CA3 = {"dorsal": (0.405, 0.98, 1.5), "intermediate": (1.855, 3.73, 1.7), "ventral": (3.33, 5.52, 1.6)}
LAM_MEASURED = 3.70          # largest interpeak distance group, ventral MEC, 18 m track (m)
LAM_RANGE = (10.0, 2.69)     # extrapolated ventral pole; lower end of the ventral group
# rat grid spacings (m)
MODULES = [(0.39, 0.49), (0.48, 0.60), (0.65, 0.93), (0.97, 1.28), (1.36, 1.72)]
TRACK_BAND = (2.02, 3.70)    # intermediate and ventral sites, 18 m track
EXTRAP = (8.0, 10.0)
ARENAS = {0.5: (0.1, 2.2), 2.2: (0.2, 1.6), 8.2: (0.3, 1.2), 18.6: (0.4, 1.2)}

out = {"a_field_over_w_by_active_share": {}, "a_ca3": {}, "b_period_needed_m": {}}

fs.apply()
fig = plt.figure(figsize=(7.0, 2.85))
ax = fig.add_axes([0.075, 0.17, 0.33, 0.74])
bx = fig.add_axes([0.66, 0.17, 0.33, 0.66])

# -- a: the code in grid periods ----------------------------------------------------
x = np.geomspace(0.03, 5, 50)
F_ISO = [0.5, 0.2, 0.1, 0.05, 0.01]
ratio = {f: emb.field_length_1d(QINV(f)) / c(QINV(f)) for f in F_ISO}
ax.fill_between(x, x * ratio[0.01], x * ratio[0.5], color=fs.ORANGE, alpha=0.13, lw=0, zorder=1)
for f, col in zip(F_ISO, fs.ramp(fs.ORANGE, len(F_ISO), lo=0.6)[::-1]):
    ax.plot(x, x * ratio[f], color=col, lw=1.1, zorder=2, label=f"{100 * f:g}%")
    out["a_field_over_w_by_active_share"][str(f)] = float(ratio[f])
ax.legend(loc="upper left", fontsize=6.3, title="active", title_fontsize=6.3, handlelength=1.3,
          labelspacing=0.2, borderaxespad=0.3)
for name, (w, length, _) in CA3.items():
    xs = np.array([w / LAM_RANGE[0], w / LAM_RANGE[1]])
    ax.plot(xs, xs * length / w, color=fs.INK, lw=0.9, zorder=4, solid_capstyle="round")
    ax.plot([w / LAM_MEASURED], [length / LAM_MEASURED], "o", ms=4.6, color=fs.INK,
            mec="white", mew=0.6, zorder=5)
    out["a_ca3"][name] = dict(field_over_w=float(length / w),
                              w_over_period_at_3p7m=float(w / LAM_MEASURED),
                              w_over_period_at_10m=float(w / 10.0),
                              field_over_period_at_3p7m=float(length / LAM_MEASURED))
ax.text(0.405 / LAM_MEASURED * 0.82, 0.98 / LAM_MEASURED * 1.25, "CA3 dorsal", fontsize=6.5,
        ha="right", va="center")
ax.text(1.855 / LAM_MEASURED * 0.82, 3.73 / LAM_MEASURED * 1.25, "intermediate", fontsize=6.5,
        ha="right", va="center")
ax.text(3.33 / LAM_MEASURED * 0.82, 5.52 / LAM_MEASURED * 1.3, "ventral", fontsize=6.5,
        ha="right", va="center")
# say what the line through each marker is, once
wv, lv, _ = CA3["ventral"]
ax.annotate("largest period 10 m", xy=(wv / 10.0, lv / 10.0), xytext=(0.55, 0.16),
            fontsize=6, color=fs.INK_2, ha="left", va="center",
            arrowprops=dict(arrowstyle="-", lw=0.5, color=fs.INK_MUTED, shrinkA=1, shrinkB=2))
ax.annotate("2.7 m", xy=(wv / 2.69, lv / 2.69), xytext=(2.0, 0.95),
            fontsize=6, color=fs.INK_2, ha="left", va="center",
            arrowprops=dict(arrowstyle="-", lw=0.5, color=fs.INK_MUTED, shrinkA=1, shrinkB=2))
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(0.03, 5)
ax.set_ylim(0.05, 16)
ax.set_xticks([0.1, 1])
ax.set_xticklabels(["0.1", "1"])
ax.set_yticks([0.1, 1, 10])
ax.set_yticklabels(["0.1", "1", "10"])
ax.set_xlabel(r"half-width $w\ /$ largest grid period")
ax.set_ylabel("field length / largest grid period")
ax.set_title("the code, in grid periods", loc="left", pad=3)
fs.panel_label(ax, "a", dx=-0.2, dy=1.06)

# -- b: the grid period a direct readout would need ----------------------------------
rows = []
for name, (w, length, cnt) in CA3.items():
    r, th = from_track(length, rate_from_count_among_active(cnt, 16.5, length))
    rows.append((f"rat CA3 {name}, 18 m track", c(th) * r, w, fs.INK))
r48, th48 = from_track(0.65, 0.074)
rows.append(("rat CA1, 48 m track", c(th48) * r48, None, fs.BLUE))
rows.append(("rat CA1, 3.5 x 2.5 m arena", (0.35, 0.39), np.sqrt(0.34 * 0.37), fs.BLUE))
for area, (r, th) in ARENAS.items():
    rows.append((f"rat CA1, {area} m$^2$ arena", c(th) * r, None, fs.BLUE))


def mid(v):
    return float(np.sqrt(v[0] * v[1])) if isinstance(v, tuple) else float(v)


rows.sort(key=lambda q: -max(mid(q[1]), q[2] or 0))
y = np.arange(len(rows))[::-1]
top = len(rows) - 0.35
for i, (lo, hi) in enumerate(MODULES):
    bx.axvspan(lo, hi, color=fs.RULE, alpha=0.95 if i < 4 else 0.5, lw=0, zorder=0)
bx.axvspan(*TRACK_BAND, color=fs.RULE, alpha=0.95, lw=0, zorder=0)
bx.axvline(EXTRAP[1], color=fs.INK_MUTED, lw=0.9, ls=(0, (3, 2)), zorder=0)
for xc, s in ((np.sqrt(0.39 * 1.72), "modules 1 to 5,\nboxes"),
              (np.sqrt(TRACK_BAND[0] * TRACK_BAND[1]), "18 m\ntrack"),
              (EXTRAP[1], "estimated")):
    bx.text(xc, top + 0.25, s, fontsize=6, ha="center", va="bottom", color=fs.INK_2,
            linespacing=1.0)
for yi, (name, implied, measured, col) in zip(y, rows):
    lo, hi = implied if isinstance(implied, tuple) else (implied, implied)
    if hi / lo > 1.08:
        bx.plot([4 * lo, 4 * hi], [yi, yi], color=col, lw=3, solid_capstyle="butt", zorder=4)
    else:
        bx.plot([4 * lo], [yi], "|", color=col, ms=7, mew=2.2, zorder=4)
    if measured is not None:
        bx.plot([4 * measured], [yi], "D", ms=3.8, color="white", mec=col, mew=0.9, zorder=5)
    out["b_period_needed_m"][name] = dict(
        from_fields=[float(4 * lo), float(4 * hi)],
        measured=None if measured is None else float(4 * measured))
bx.plot([], [], "|", color=fs.INK_2, ms=7, mew=2.2, label="from fields")
bx.plot([], [], "D", ms=3.8, color="white", mec=fs.INK_2, mew=0.9, label="measured kernel")
bx.legend(loc="lower right", fontsize=6.3, handletextpad=0.3, borderaxespad=0.2, frameon=True,
          framealpha=0.9, edgecolor="none", facecolor="white")
bx.set_yticks(y)
bx.set_yticklabels([q[0] for q in rows], fontsize=6.5)
bx.set_xscale("log")
bx.set_xlim(0.2, 25)
bx.set_xticks([0.3, 1, 3, 10])
bx.set_xticklabels(["0.3", "1", "3", "10"])
bx.set_ylim(-0.7, top)
bx.set_xlabel(r"grid period a direct readout needs, $4w$ (m)")
bx.tick_params(axis="y", length=0)
bx.spines["left"].set_visible(False)
fs.panel_label(bx, "b", dx=-0.78, dy=1.2)

fs.save(fig, "fig3g_grid_periods")
(fs.FIGDIR / "fig3g_numbers.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
