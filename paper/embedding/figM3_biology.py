"""Main-text figure: the code against recordings.

Run from the repo root, after fig3g_grid_periods.py and fig3m_family_map.py:
    python paper/embedding/figM3_biology.py

Panels
  a  population-vector band width at a correlation of one half, on one 18 m
     track, for entorhinal cells (Brun et al. 2008) and CA3 (Kjelstrup et al.
     2008) at three dorsoventral levels
  b  the code's field lengths on a track in units of the largest grid period,
     at four half-widths and three active shares (stored simulations of
     fig3g_grid_periods.py), with the CA3 mean of each cell's widest field
  c  tracks: field length over the environment size E against fields per cell,
     with lines of one half-width and of one active share, and recordings
  d  for each recording, field size as a share of E (left) and half-width as a
     share of E (right), from fields (bars) and measured (diamonds)
Panels b to d redraw panels of figures 3 and 4 of the supplement from their
stored numbers.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde

sys.path.insert(0, str(Path(__file__).resolve().parent))
import emb
import figstyle as fs

Q, QINV = emb.Q, emb.QINV
G = json.loads((fs.FIGDIR / "fig3g_field_lengths.json").read_text())
M = json.loads((fs.FIGDIR / "fig3m_numbers.json").read_text())
_c = {}


def c(theta):
    key = round(float(theta), 4)
    if key not in _c:
        _c[key] = emb.ThresholdMap(theta).w_over_r()
    return _c[key]


out = {}
fs.apply()
fig = plt.figure(figsize=(7.0, 5.0))
ax_a = fig.add_axes([0.075, 0.585, 0.24, 0.35])
ax_b = fig.add_axes([0.43, 0.585, 0.56, 0.35])
ax_c = fig.add_axes([0.075, 0.09, 0.36, 0.34])
ax_d = fig.add_axes([0.715, 0.09, 0.125, 0.31])
ax_e = fig.add_axes([0.865, 0.09, 0.125, 0.31])

# -- a: CA3 against entorhinal cells on the same track -------------------------------
levels = ["dorsal", "intermediate", "ventral"]
mec = [0.32, 0.47, 0.67]          # m, Brun et al. 2008
ca3 = [0.81, 3.71, 6.66]          # m, Kjelstrup et al. 2008
x = np.arange(3)
ax_a.plot(x, mec, "o-", color=fs.BLUE, ms=4.6, mec="white", mew=0.6, lw=1.1, label="entorhinal cells")
ax_a.plot(x, ca3, "o-", color=fs.INK, ms=4.6, mec="white", mew=0.6, lw=1.1, label="CA3")
for xi, m_, c_ in zip(x, mec, ca3):
    ax_a.text(xi, np.sqrt(m_ * c_), f"{c_ / m_:.1f}x", fontsize=6.5, ha="center", va="center",
              color=fs.INK_2, bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
ax_a.set_yscale("log")
ax_a.set_ylim(0.2, 12)
ax_a.set_yticks([0.3, 1, 3, 10])
ax_a.set_yticklabels(["0.3", "1", "3", "10"])
ax_a.set_xlim(-0.4, 2.4)
ax_a.set_xticks(x)
ax_a.set_xticklabels(["dorsal", "interm.", "ventral"])
ax_a.set_ylabel("width of the correlated band (m)")
ax_a.set_title("one 18 m track", loc="left", pad=3)
ax_a.legend(loc="upper left", fontsize=6.5, borderaxespad=0.1, handlelength=1.4)
fs.panel_label(ax_a, "a", dx=-0.3, dy=1.08)
out["a_ratio"] = [c_ / m_ for m_, c_ in zip(mec, ca3)]

# -- b: field lengths of the code in grid periods ---------------------------------------
W_SET, F_SET = [0.5, 1.0, 2.0, 4.0], [0.26, 0.10, 0.02]
cols = dict(zip(F_SET, fs.ramp(fs.ORANGE, len(F_SET), lo=0.62)[::-1]))
grid = np.linspace(-1.6, 1.62, 220)
for i, w in enumerate(W_SET):
    for j, f in enumerate(F_SET):
        d = G[f"{w:g}|{f:g}"]
        dens = gaussian_kde(np.array(d["log10_lengths"]), bw_method=0.25)(grid)
        dens = dens / dens.max() * 0.13
        keep = dens > 0.004
        x0 = i + (j - 1) * 0.29
        ax_b.fill_betweenx(grid[keep], x0 - dens[keep], x0 + dens[keep], color=cols[f], lw=0,
                           zorder=2, label=f"{100 * f:g}%" if i == 0 else None)
        ax_b.plot([x0], [np.log10(d["mean"])], "o", ms=2.6, color="white", mec=fs.INK, mew=0.5, zorder=3)
ax_b.legend(loc="upper left", fontsize=6.3, title="active", title_fontsize=6.3, handlelength=1.0,
            labelspacing=0.2, borderaxespad=0.3)
x_ca3 = {"dorsal": 4.3, "intermediate": 5.05, "ventral": 5.8}
for name, length in zip(levels, (0.98, 3.73, 5.52)):
    xc = x_ca3[name]
    ax_b.plot([xc, xc], np.log10([length / 10.0, length / 2.69]), color=fs.INK, lw=0.9, zorder=3)
    ax_b.plot([xc], [np.log10(length / 3.70)], "o", ms=4.6, color=fs.INK, mec="white", mew=0.6, zorder=4)
ax_b.axvline(3.75, color=fs.RULE, lw=0.8, zorder=0)
ax_b.set_xticks(list(range(4)) + list(x_ca3.values()))
ax_b.set_xticklabels(["0.5", "1", "2", "4", "dorsal", "interm.", "ventral"], fontsize=6.8)
ax_b.text(1.5, -0.17, r"half-width $w$ of the code (largest grid periods)",
          transform=ax_b.get_xaxis_transform(), ha="center", va="top", fontsize=8)
ax_b.text(5.05, -0.17, "CA3, 18 m track", transform=ax_b.get_xaxis_transform(), ha="center",
          va="top", fontsize=8)
ax_b.set_xlim(-0.55, 6.2)
ax_b.set_ylim(-1.45, 1.62)
ax_b.set_yticks([-1, 0, 1])
ax_b.set_yticklabels(["0.1", "1", "10"])
ax_b.set_ylabel("field length (largest grid periods)")
fs.panel_label(ax_b, "b", dx=-0.1, dy=1.08)

# -- c: the family as a map, tracks -------------------------------------------------------
def track_point(f, w_over_E):
    th = QINV(f)
    return (emb.field_length_1d(th) * w_over_E / c(th),
            c(th) / w_over_E * np.exp(-th ** 2 / 2) / (2 * np.pi) + Q(th))


KS = [3, 6, 12, 25, 50, 100]
for k, col in zip(KS, fs.ramp(fs.ORANGE, len(KS), lo=0.72)[::-1]):
    xy = np.array([track_point(f, 1 / k) for f in np.geomspace(0.5, 0.01, 40)])
    ax_c.plot(xy[:, 0], xy[:, 1], color=col, lw=1.5, zorder=3, solid_capstyle="round")
    ax_c.text(xy[-1, 0] * 0.98, xy[-1, 1] * 0.8, f"E/{k}", fontsize=6.3, ha="right", va="top")
for f in (0.5, 0.2, 0.1, 0.05, 0.01):
    xy = np.array([track_point(f, 1 / k) for k in np.geomspace(3, 100, 30)])
    ax_c.plot(xy[:, 0], xy[:, 1], color=fs.INK_MUTED, lw=0.6, ls=(0, (3, 2)), zorder=2)
    ax_c.text(xy[0, 0] * 1.1, xy[0, 1], f"{100 * f:g}%", fontsize=6, va="center", ha="left", color=fs.INK_2)
BACK = dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.85)
lab = {"bat CA1, 6 m": ("bat, 6 m", 1.25, 1.35, "left", fs.BLUE),
       "bat CA1, 130 m": ("bat, 130 m", 1.25, 0.68, "left", fs.BLUE),
       "bat CA1, 200 m": ("bat, 200 m", 1.3, 1.25, "left", fs.BLUE),
       "rat CA1, 48 m": ("rat, 48 m", 0.82, 1.0, "right", fs.BLUE),
       "rat CA3 dorsal, 18 m": ("CA3 dorsal", 0.84, 1.3, "right", fs.INK),
       "rat CA3 intermediate": ("interm.", 0.95, 1.6, "right", fs.INK),
       "rat CA3 ventral": ("ventral", 1.1, 1.5, "left", fs.INK)}
for name, d in M["tracks"].items():
    s_, fx, fy, ha, col = lab[name]
    if "alt" in d:
        ax_c.plot([d["alt"]["field_over_E"], d["field_over_E"]],
                  [d["alt"]["fields_per_cell"], d["fields_per_cell"]], color=col, lw=1.6, zorder=5)
        ax_c.plot([d["alt"]["field_over_E"]], [d["alt"]["fields_per_cell"]], "o", ms=3.4, color="white",
                  mec=col, mew=0.9, zorder=6)
    ax_c.plot([d["field_over_E"]], [d["fields_per_cell"]], "o", ms=4.4, color=col, mec="white",
              mew=0.6, zorder=6)
    ax_c.text(d["field_over_E"] * fx, d["fields_per_cell"] * fy, s_, fontsize=6.5, ha=ha, va="center",
              zorder=7, bbox=BACK)
ax_c.text(0.0075, 0.03, "half-width $w$", fontsize=6.5, color=fs.INK_2, ha="left")
ax_c.text(1.1, 1.9, "active", fontsize=6.5, color=fs.INK_2, ha="left")
ax_c.set_xscale("log")
ax_c.set_yscale("log")
ax_c.set_xlim(0.006, 2.6)
ax_c.set_ylim(0.012, 20)
ax_c.set_xticks([0.01, 0.1, 1])
ax_c.set_xticklabels(["0.01", "0.1", "1"])
ax_c.set_yticks([0.1, 1, 10])
ax_c.set_yticklabels(["0.1", "1", "10"])
ax_c.set_xlabel(r"field length $/\ E$")
ax_c.set_ylabel("fields per cell in the environment")
ax_c.set_title("tracks", loc="left", pad=3)
fs.panel_label(ax_c, "c", dx=-0.19, dy=1.1)

# -- d: field size and half-width as shares of the environment -------------------------
# Field size over E is table 2's column: recorded where a study reports it, and the
# model's range at the fitted parameters for the rows taken from Mainali et al.
T, A = M["tracks"], M["arenas"]
bat6, bat130, bat200 = T["bat CA1, 6 m"], T["bat CA1, 130 m"], T["bat CA1, 200 m"]
# name, field size / E, half-width from fields / E, measured half-width / E, colour
rows = [("rat CA3 ventral", 5.52 / 16.5, T["rat CA3 ventral"]["w_over_E"], 3.33 / 16.5, fs.INK),
        ("mouse CA1, 1.5 m belt", 0.37 / 0.75, None, 0.134 / 0.75, fs.BLUE),
        ("mouse retrosplenial, belt", 0.396 / 0.75, None, 0.132 / 0.75, fs.AQUA),
        ("rat CA3 intermediate", 3.73 / 16.5, T["rat CA3 intermediate"]["w_over_E"], 1.855 / 16.5, fs.INK),
        ("bat CA1, 6 m", (bat6["alt"]["field_over_E"], bat6["field_over_E"]),
         (bat6["alt"]["w_over_E"], bat6["w_over_E"]), None, fs.BLUE),
        ("rat CA1, 3.5 x 2.5 m arena", (0.19, 0.26), (0.28 / 4.30, 0.602 / 4.30), 0.597 / 4.30, fs.BLUE),
        ("rat CA1, 0.5 to 18.6 m$^2$", (min(v["alt"]["diameter_over_E"] for v in A.values()),
                                         max(v["diameter_over_E"] for v in A.values())),
         (min(v["alt"]["w_over_E"] for v in A.values()), max(v["w_over_E"] for v in A.values())), None, fs.BLUE),
        ("mouse CA1, 1.4 m track", 0.19 / 1.4, None, 0.09 / 1.4, fs.BLUE),
        ("rat CA3 dorsal, 18 m", 0.98 / 16.5, T["rat CA3 dorsal, 18 m"]["w_over_E"], 0.405 / 16.5, fs.INK),
        ("bat CA1, 130 and 200 m", (bat200["alt"]["field_over_E"], bat130["field_over_E"]),
         (bat200["alt"]["w_over_E"], bat130["w_over_E"]), None, fs.BLUE),
        ("rat CA1, 48 m", 0.65 / 48.0, T["rat CA1, 48 m"]["w_over_E"], None, fs.BLUE)]
y = np.arange(len(rows))[::-1]


def mark(ax, yi, val, col, marker="s"):
    if val is None:
        return
    lo, hi = (val, val) if np.isscalar(val) else val
    if hi / lo > 1.08:
        ax.plot([lo, hi], [yi, yi], color=col, lw=3, solid_capstyle="butt", zorder=4)
    elif marker == "|":
        ax.plot([lo], [yi], "|", color=col, ms=7, mew=2.2, zorder=4)
    else:
        ax.plot([lo], [yi], marker, ms=4.2, color=col, mec="white", mew=0.5, zorder=4)


ax_e.axvline(0.25, color=fs.ORANGE, lw=1.0, zorder=1)
ax_e.text(0.25, len(rows) - 0.25, "agent\nnavigates", fontsize=6, ha="center", va="bottom",
          color=fs.INK_2, linespacing=1.0)
for yi, (name, size, implied, measured, col) in zip(y, rows):
    mark(ax_d, yi, size, col, "s")
    mark(ax_e, yi, implied, col, "|")
    if measured is not None:
        ax_e.plot([measured], [yi], "D", ms=3.8, color="white", mec=col, mew=0.9, zorder=5)
    out.setdefault("d_field_over_E", {})[name] = size if np.isscalar(size) else list(size)
ax_e.plot([], [], "|", color=fs.INK_2, ms=7, mew=2.2, label="from fields")
ax_e.plot([], [], "D", ms=3.8, color="white", mec=fs.INK_2, mew=0.9, label="measured")
ax_e.legend(loc="lower right", fontsize=6.0, handletextpad=0.3, borderaxespad=0.1, frameon=True,
            framealpha=0.9, edgecolor="none", facecolor="white")
for ax_, label in ((ax_d, "field size $/\\ E$"), (ax_e, "half-width $w\\ /\\ E$")):
    ax_.set_xscale("log")
    ax_.set_xlim(0.006, 0.8)
    ax_.set_xticks([0.01, 0.1])
    ax_.set_xticklabels(["0.01", "0.1"])
    ax_.set_ylim(-0.7, len(rows) - 0.3)
    ax_.set_xlabel(label)
    ax_.tick_params(axis="y", length=0)
    ax_.spines["left"].set_visible(False)
    for yy in y:
        ax_.axhline(yy, color=fs.RULE, lw=0.4, zorder=0)
ax_d.set_yticks(y)
ax_d.set_yticklabels([r_[0] for r_ in rows], fontsize=6.5)
ax_e.set_yticks([])
fs.panel_label(ax_d, "d", dx=-2.1, dy=1.2)

fs.save(fig, "figM3_biology")
(fs.FIGDIR / "figM3_numbers.json").write_text(json.dumps(out, indent=1))
print(out)
