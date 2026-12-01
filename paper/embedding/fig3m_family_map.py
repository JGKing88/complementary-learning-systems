"""Proposed Figure 3 without a fixed half-width rule: the whole family of codes
as a map, with recordings placed on it.

Run from the repo root:
    python paper/embedding/fig3m_family_map.py

Panels
  a  tracks: field length over the environment size E against the number of
     fields a cell has in the environment. Solid lines are codes of one
     half-width (w = E/3 to E/100), each traced by the active share. Dashed
     lines join codes of one active share. Dots are recordings, so each dot's
     position reads off a half-width and an active share.
  b  the same for two-dimensional arenas, with field diameter
  c  each recording's half-width as a share of E: implied by its field sizes
     and gaps (bars), and measured from the population-vector correlation
     where that exists (diamonds)

Data and counting rules are those of fig3r_recordings.py.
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


def count_track(theta, E_over_r):
    return E_over_r * np.exp(-theta ** 2 / 2) / (2 * np.pi) + Q(theta)


def count_arena(theta, side_over_r):
    return (emb.field_density(theta) * side_over_r ** 2
            + 2 * side_over_r * np.exp(-theta ** 2 / 2) / (2 * np.pi) + Q(theta))


def track_point(f, w_over_E):
    th = QINV(f)
    return emb.field_length_1d(th) * w_over_E / c(th), count_track(th, c(th) / w_over_E)


def arena_point(f, w_over_E):
    th = QINV(f)
    return (emb.field_diameter(th) * w_over_E / c(th),
            count_arena(th, c(th) / w_over_E / np.sqrt(2)))


# Mainali et al. report the width sigma of the Gaussian filter that generates their
# process (their code: gaussian_filter(white noise, sigma), derivative variance
# 0.5 / sigma^2). Its covariance is exp(-d^2 / 4 sigma^2), so r = sqrt(2) sigma.
S2 = np.sqrt(2.0)
# CA3 on the 18 m track: fitted by simulation on the finite track with the study's
# field rule (analysis/recorded_kernels/ca3_track_fit.py), widest-field reading
CA3FIT = {k: v["widest_field"] for k, v in
          json.loads((fs.FIGDIR / "ca3_track_fit.json").read_text()).items()}
# arena sides in m (Harland et al. 2021), keyed by the area label
ARENA_DIMS = {0.5: (0.9, 0.6), 2.2: (1.8, 1.2), 8.2: (3.5, 2.35), 18.6: (5.3, 3.5)}
# name: (r in m, theta, E in m, region)
TRACKS = {
    "bat CA1, 6 m": (S2 * 1.0, 2.4, 6.0, "CA1"),
    "bat CA1, 130 m": (S2 * 2.2, 1.2, 130.0, "CA1"),
    "bat CA1, 200 m": (S2 * 2.4, 1.1, 200.0, "CA1"),
    "rat CA1, 48 m": (*from_track(0.65, 0.074), 48.0, "CA1"),
    "rat CA3 dorsal, 18 m": (CA3FIT["dorsal"]["r_m"], CA3FIT["dorsal"]["theta"], 16.5, "CA3"),
    "rat CA3 intermediate": (CA3FIT["intermediate"]["r_m"], CA3FIT["intermediate"]["theta"], 16.5, "CA3"),
    "rat CA3 ventral": (CA3FIT["ventral"]["r_m"], CA3FIT["ventral"]["theta"], 16.5, "CA3"),
}
ARENAS = {0.5: (S2 * 0.1, 2.2), 2.2: (S2 * 0.2, 1.6), 8.2: (S2 * 0.3, 1.2), 18.6: (S2 * 0.4, 1.2)}
# our analysis of Tanni et al. (2022), four rats: diameter / E, fields per cell
TANNI = ((0.19, 0.26), (1.6, 2.1))
MEASURED = {
    "rat CA3 ventral": 3.33 / 16.5,
    "rat CA3 intermediate": 1.855 / 16.5,
    "rat CA3 dorsal, 18 m": 0.4 / 16.5,
    "rat CA1, 3.5 x 2.5 m arena": 0.597 / 4.30,          # rates in Hz, mean over rats
    "mouse CA1, 0.75 m belt": 0.134 / 0.75,
    "mouse RSC, 0.75 m belt": 0.132 / 0.75,
    "mouse CA1, 1.4 m track": 0.09 / 1.4,
}
REGION_COL = {"CA3": fs.INK, "CA1": fs.BLUE}
BACK = dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.85)

out = {"tracks": {}, "arenas": {}}
for name, (r, th, E, _) in TRACKS.items():
    out["tracks"][name] = dict(
        r_m=float(r), theta=float(th), E_m=float(E),
        active_share=float(Q(th)), E_over_w=float(E / (c(th) * r)),
        field_over_E=float(emb.field_length_1d(th) * r / E),
        fields_per_cell=float(count_track(th, E / r)), w_over_E=float(c(th) * r / E))
# CA3 dots are the published widest-field mean and the fitted model's count per cell
_ca3 = json.loads((fs.FIGDIR / "ca3_track_fit.json").read_text())
for key, name in (("dorsal", "rat CA3 dorsal, 18 m"), ("intermediate", "rat CA3 intermediate"),
                  ("ventral", "rat CA3 ventral")):
    m = _ca3[key]["widest_field"]["model"]
    out["tracks"][name]["field_over_E"] = _ca3[key]["published"]["length_m"] / 16.5
    out["tracks"][name]["fields_per_cell"] = m["share_with_field"] * m["mean_count"]
for area, (r, th) in ARENAS.items():
    a_, b_ = ARENA_DIMS[area]
    E = float(np.hypot(a_, b_))
    out["arenas"][str(area)] = dict(
        r_m=float(r), theta=float(th), E_m=float(E),
        active_share=float(Q(th)), E_over_w=float(E / (c(th) * r)),
        diameter_over_E=float(emb.field_diameter(th) * r / E),
        fields_per_cell=float(emb.field_density(th) * a_ * b_ / r ** 2
                              + (a_ + b_) / r * np.exp(-th ** 2 / 2) / (2 * np.pi) + Q(th)),
        w_over_E=float(c(th) * r / E))

W_TRACK = [3, 6, 12, 25, 50, 100]          # the lines are w = E / k
W_ARENA = [3, 6, 12, 25]
F_LINE = np.geomspace(0.5, 0.01, 40)
F_LINE_A = np.geomspace(0.3, 0.01, 40)
F_ISO_T = [0.5, 0.2, 0.1, 0.05, 0.01]
F_ISO_A = [0.3, 0.1, 0.05, 0.01]

# The other reading of Mainali's length: the reported value is r itself.
BATS = ("bat CA1, 6 m", "bat CA1, 130 m", "bat CA1, 200 m")
for name in BATS:
    r, th, E, _ = TRACKS[name]
    r = r / S2
    out["tracks"][name]["alt"] = dict(
        r_m=float(r), field_over_E=float(emb.field_length_1d(th) * r / E),
        fields_per_cell=float(count_track(th, E / r)), w_over_E=float(c(th) * r / E))
for area, (r, th) in ARENAS.items():
    a_, b_ = ARENA_DIMS[area]
    E = float(np.hypot(a_, b_))
    r = r / S2
    out["arenas"][str(area)]["alt"] = dict(
        r_m=float(r), diameter_over_E=float(emb.field_diameter(th) * r / E),
        fields_per_cell=float(emb.field_density(th) * a_ * b_ / r ** 2
                              + (a_ + b_) / r * np.exp(-th ** 2 / 2) / (2 * np.pi) + Q(th)),
        w_over_E=float(c(th) * r / E))

fs.apply()
fig = plt.figure(figsize=(7.0, 3.0))
axs = [fig.add_axes(box) for box in ([0.075, 0.16, 0.255, 0.72],
                                     [0.405, 0.16, 0.235, 0.72],
                                     [0.825, 0.16, 0.17, 0.72])]


def draw_map(ax, ks, point, f_line, f_iso, k_span):
    ramp = fs.ramp(fs.ORANGE, len(ks), lo=0.72)[::-1]     # wide kernels dark
    cols = {}
    for k, col in zip(ks, ramp):
        xy = np.array([point(f, 1 / k) for f in f_line])
        ax.plot(xy[:, 0], xy[:, 1], color=col, lw=1.5, zorder=3, solid_capstyle="round")
        x1, y1 = xy[-1]
        ax.text(x1 * 0.98, y1 * 0.8, f"E/{k}", fontsize=6.3, ha="right", va="top", color=fs.INK)
        cols[k] = col
    for f in f_iso:
        xy = np.array([point(f, 1 / k) for k in np.geomspace(*k_span, 30)])
        ax.plot(xy[:, 0], xy[:, 1], color=fs.INK_MUTED, lw=0.6, ls=(0, (3, 2)), zorder=2)
        ax.text(xy[0, 0] * 1.1, xy[0, 1], f"{100 * f:g}%", fontsize=6, va="center",
                ha="left", color=fs.INK_2)
    return cols


ax = axs[0]
cols_t = draw_map(ax, W_TRACK, track_point, F_LINE, F_ISO_T, (3, 100))
lab = {"bat CA1, 6 m": ("bat, 6 m", 1.25, 1.35, "left"),
       "bat CA1, 130 m": ("bat, 130 m", 1.25, 1.0, "left"),
       "bat CA1, 200 m": ("bat, 200 m", 1.25, 1.12, "left"),
       "rat CA1, 48 m": ("rat, 48 m", 0.82, 1.0, "right"),
       "rat CA3 dorsal, 18 m": ("CA3 dorsal", 0.84, 1.3, "right"),
       "rat CA3 intermediate": ("interm.", 0.86, 1.4, "right"),
       "rat CA3 ventral": ("ventral", 1.1, 1.5, "left")}
for name, d in out["tracks"].items():
    if "alt" in d:           # a line between the two readings of the fitted length
        ax.plot([d["alt"]["field_over_E"], d["field_over_E"]],
                [d["alt"]["fields_per_cell"], d["fields_per_cell"]],
                color=REGION_COL[TRACKS[name][3]], lw=1.6, zorder=5, solid_capstyle="round")
        ax.plot([d["alt"]["field_over_E"]], [d["alt"]["fields_per_cell"]], "o", ms=3.4,
                color="white", mec=REGION_COL[TRACKS[name][3]], mew=0.9, zorder=6)
    ax.plot([d["field_over_E"]], [d["fields_per_cell"]], "o", ms=4.4,
            color=REGION_COL[TRACKS[name][3]], mec="white", mew=0.6, zorder=6)
    s, fx, fy, ha = lab[name]
    ax.text(d["field_over_E"] * fx, d["fields_per_cell"] * fy, s, fontsize=6.5,
            ha=ha, va="center", zorder=7, bbox=BACK)
ax.text(0.0075, 0.03, "half-width $w$", fontsize=6.5, color=fs.INK_2, ha="left")
ax.text(1.1, 1.9, "active", fontsize=6.5, color=fs.INK_2, ha="left")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(0.006, 2.6)
ax.set_ylim(0.012, 20)
ax.set_xticks([0.01, 0.1, 1])
ax.set_xticklabels(["0.01", "0.1", "1"])
ax.set_yticks([0.1, 1, 10])
ax.set_yticklabels(["0.1", "1", "10"])
ax.set_xlabel(r"field length $/\ E$")
ax.set_ylabel("fields per cell in the environment")
ax.set_title("tracks", loc="left", pad=3)
fs.panel_label(ax, "a", dx=-0.2, dy=1.06)

ax = axs[1]
draw_map(ax, W_ARENA, arena_point, F_LINE_A, F_ISO_A, (3, 25))
for area, d in out["arenas"].items():
    ax.plot([d["alt"]["diameter_over_E"], d["diameter_over_E"]],
            [d["alt"]["fields_per_cell"], d["fields_per_cell"]],
            color=fs.BLUE, lw=1.6, zorder=5, solid_capstyle="round")
    ax.plot([d["alt"]["diameter_over_E"]], [d["alt"]["fields_per_cell"]], "o", ms=3.4,
            color="white", mec=fs.BLUE, mew=0.9, zorder=6)
    ax.plot([d["diameter_over_E"]], [d["fields_per_cell"]], "o", ms=4.4,
            color=fs.BLUE, mec="white", mew=0.6, zorder=6)
    a_ = float(area)
    if a_ == 0.5:
        pos, ha, va = (d["diameter_over_E"] * 1.2, d["fields_per_cell"]), "left", "center"
    elif a_ == 8.2:
        pos, ha, va = (d["diameter_over_E"] * 1.2, d["fields_per_cell"] * 0.92), "left", "center"
    else:
        pos, ha, va = (d["diameter_over_E"] * 0.85, d["fields_per_cell"] * 1.1), "right", "center"
    ax.text(*pos, f"{area} m$^2$", fontsize=6.5, ha=ha, va=va, zorder=7, bbox=BACK)
(tx0, tx1), (ty0, ty1) = TANNI
tx, ty = np.sqrt(tx0 * tx1), np.sqrt(ty0 * ty1)
ax.errorbar([tx], [ty], xerr=[[tx - tx0], [tx1 - tx]], yerr=[[ty - ty0], [ty1 - ty]],
            fmt="o", ms=4.4, color="white", mec=fs.BLUE, mew=1.0, ecolor=fs.BLUE,
            elinewidth=0.8, zorder=6)
ax.text(tx1 * 1.12, ty * 0.78, "3.5 x 2.5 m", fontsize=6.5, ha="left", va="center", zorder=7,
        bbox=BACK)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(0.03, 2.6)
ax.set_ylim(0.012, 20)
ax.set_xticks([0.1, 1])
ax.set_xticklabels(["0.1", "1"])
ax.set_yticks([0.1, 1, 10])
ax.set_yticklabels(["0.1", "1", "10"])
ax.set_xlabel(r"field diameter $/\ E$")
ax.set_ylabel("fields per cell in the environment")
ax.set_title("arenas, rat CA1", loc="left", pad=3)
fs.panel_label(ax, "b", dx=-0.2, dy=1.06)

# -- c: half-width as a share of the environment -------------------------------
ax = axs[2]
rows = [("rat CA3 ventral", out["tracks"]["rat CA3 ventral"]["w_over_E"], fs.INK),
        ("mouse CA1, 0.75 m belt", None, fs.BLUE),
        ("mouse RSC, 0.75 m belt", None, fs.AQUA),
        ("rat CA3 intermediate", out["tracks"]["rat CA3 intermediate"]["w_over_E"], fs.INK),
        ("bat CA1, 6 m", (out["tracks"]["bat CA1, 6 m"]["alt"]["w_over_E"],
                          out["tracks"]["bat CA1, 6 m"]["w_over_E"]), fs.BLUE),
        ("rat CA1, 3.5 x 2.5 m arena", (0.28 / 4.30, 0.602 / 4.30), fs.BLUE),   # two smoothings
        ("rat CA1, 0.5 to 18.6 m$^2$", (min(d["alt"]["w_over_E"] for d in out["arenas"].values()),
                                         max(d["w_over_E"] for d in out["arenas"].values())), fs.BLUE),
        ("mouse CA1, 1.4 m track", None, fs.BLUE),
        ("rat CA3 dorsal, 18 m", out["tracks"]["rat CA3 dorsal, 18 m"]["w_over_E"], fs.INK),
        ("bat CA1, 130 and 200 m", (out["tracks"]["bat CA1, 200 m"]["alt"]["w_over_E"],
                                    out["tracks"]["bat CA1, 130 m"]["w_over_E"]), fs.BLUE),
        ("rat CA1, 48 m", out["tracks"]["rat CA1, 48 m"]["w_over_E"], fs.BLUE)]
y = np.arange(len(rows))[::-1]
for k, col in cols_t.items():
    ax.axvline(1 / k, color=col, lw=1.0, zorder=1)
    ax.text(1 / k, len(rows) - 0.2, f"E/{k}", fontsize=5.6, ha="center", va="bottom",
            color=fs.INK_2, rotation=90)
for yi, (name, implied, col) in zip(y, rows):
    if implied is not None:
        lo, hi = (implied, implied) if np.isscalar(implied) else implied
        if hi / lo > 1.08:
            ax.plot([lo, hi], [yi, yi], color=col, lw=3, solid_capstyle="butt", zorder=4)
        else:
            ax.plot([lo], [yi], "|", color=col, ms=7, mew=2.2, zorder=4)
    if name in MEASURED:
        ax.plot([MEASURED[name]], [yi], "D", ms=3.8, color="white", mec=col, mew=0.9, zorder=5)
ax.plot([], [], "|", color=fs.INK_2, ms=7, mew=2.2, label="from fields")
ax.plot([], [], "D", ms=3.8, color="white", mec=fs.INK_2, mew=0.9, label="measured")
leg = ax.legend(loc="upper left", fontsize=6.5, handletextpad=0.3, borderaxespad=0.2,
                frameon=True, framealpha=0.9, edgecolor="none", facecolor="white")
leg.set_zorder(8)
ax.set_yticks(y)
ax.set_yticklabels([r_[0] for r_ in rows], fontsize=6.5)
ax.set_xscale("log")
ax.set_xlim(0.006, 0.6)
ax.set_xticks([0.01, 0.1])
ax.set_xticklabels(["0.01", "0.1"])
ax.set_ylim(-0.7, len(rows) - 0.3)
ax.set_xlabel(r"half-width $w\ /\ E$", labelpad=1)
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
fs.panel_label(ax, "c", dx=-1.08, dy=1.06)

fs.save(fig, "fig3m_family_map")
(fs.FIGDIR / "fig3m_numbers.json").write_text(json.dumps(out, indent=1))
for k in ("tracks", "arenas"):
    for name, d in out[k].items():
        print(name, {a: round(b, 3) for a, b in d.items() if not isinstance(b, dict)})
