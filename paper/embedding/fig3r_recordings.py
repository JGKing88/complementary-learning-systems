"""Figure 3 of the reduced draft: the family of codes with half-width a quarter
of the environment, against recorded field sizes and gaps.

Run from the repo root:
    python paper/embedding/fig3r_recordings.py

Panels
  a  tracks: field length over the environment size E against the number of
     fields a cell has in the environment. The line is every code with
     half-width w = E / 4, traced by the active share. Dots are recordings.
  b  the same for two-dimensional arenas, with field diameter
  c  each recording's half-width as a share of E: implied by its field sizes
     and gaps (bars), and measured from the population-vector correlation
     where that exists (diamonds). The line is w = E / 4.

Field size and gaps fix r and theta as in fig3_recordings.py, whose data and
counting rules this file shares. The implied half-width is c(theta) r.
Measured half-widths: Kjelstrup et al. (2008) for CA3; our analysis of the
Tanni et al. (2022) recordings for rat CA1 in a 3.5 x 2.5 m arena
(analysis/recorded_kernels; 34 to 37 cm in four rats); Mao et al. (2017) for
mouse CA1 and retrosplenial cortex on a closed 1.5 m belt; Resnik et al.
(2012) for mouse CA1 on a 1.4 m track.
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
RULE = 0.25                      # half-width over environment size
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


# name: (r in m, theta, E in m, region)
TRACKS = {
    "bat CA1, 6 m": (1.0, 2.4, 6.0, "CA1"),
    "bat CA1, 130 m": (2.2, 1.2, 130.0, "CA1"),
    "bat CA1, 200 m": (2.4, 1.1, 200.0, "CA1"),
    "rat CA1, 48 m": (*from_track(0.65, 0.074), 48.0, "CA1"),
    "rat CA3 dorsal, 18 m": (*from_track(0.98, rate_from_count_among_active(1.5, 16.5, 0.98)), 16.5, "CA3"),
    "rat CA3 intermediate": (*from_track(3.73, rate_from_count_among_active(1.7, 16.5, 3.73)), 16.5, "CA3"),
    "rat CA3 ventral": (*from_track(5.52, rate_from_count_among_active(1.6, 16.5, 5.52)), 16.5, "CA3"),
}
ARENAS = {0.5: (0.1, 2.2), 2.2: (0.2, 1.6), 8.2: (0.3, 1.2), 18.6: (0.4, 1.2)}
# measured half-widths as a share of E: (lo, hi)
MEASURED = {
    "rat CA3 ventral": (3.33 / 16.5, 3.33 / 16.5),
    "rat CA3 intermediate": (1.855 / 16.5, 1.855 / 16.5),
    "rat CA3 dorsal, 18 m": (0.4 / 16.5, 0.4 / 16.5),
    "rat CA1, 3.5 x 2.5 m arena": (0.34 / 4.30, 0.37 / 4.30),
    "mouse CA1, 0.75 m belt": (0.134 / 0.75, 0.134 / 0.75),
    "mouse RSC, 0.75 m belt": (0.132 / 0.75, 0.132 / 0.75),
    "mouse CA1, 1.4 m track": (0.09 / 1.4, 0.09 / 1.4),
}
REGION_COL = {"CA3": fs.INK, "CA1": fs.BLUE}

out = {"tracks": {}, "arenas": {}}
for name, (r, th, E, _) in TRACKS.items():
    out["tracks"][name] = dict(
        r_m=float(r), theta=float(th), active_share=float(Q(th)), E_m=E,
        field_over_E=float(emb.field_length_1d(th) * r / E),
        fields_per_cell=float(count_track(th, E / r)),
        w_m=float(c(th) * r), w_over_E=float(c(th) * r / E))
for area, (r, th) in ARENAS.items():
    E = float(np.sqrt(2 * area))
    out["arenas"][str(area)] = dict(
        r_m=r, theta=th, active_share=float(Q(th)), E_m=E,
        diameter_over_E=float(emb.field_diameter(th) * r / E),
        fields_per_cell=float(count_arena(th, np.sqrt(area) / r)),
        w_m=float(c(th) * r), w_over_E=float(c(th) * r / E))
out["measured_w_over_E"] = {k: list(v) for k, v in MEASURED.items()}

# The family with w = RULE * E: r = RULE * E / c(theta), so E / r = c / RULE.
F_TRACK = np.array([0.5, 0.4, 0.3, 0.2, 0.14, 0.1, 0.07, 0.05, 0.03, 0.02, 0.01])
F_ARENA = F_TRACK[F_TRACK <= 0.3]
fam_t = [(f, emb.field_length_1d(QINV(f)) * RULE / c(QINV(f)),
          count_track(QINV(f), c(QINV(f)) / RULE)) for f in F_TRACK]
fam_a = [(f, emb.field_diameter(QINV(f)) * RULE / c(QINV(f)),
          count_arena(QINV(f), c(QINV(f)) / RULE / np.sqrt(2))) for f in F_ARENA]
out["family_tracks"] = [dict(f=float(f), field_over_E=float(x), fields_per_cell=float(y))
                        for f, x, y in fam_t]
out["family_arenas"] = [dict(f=float(f), diameter_over_E=float(x), fields_per_cell=float(y))
                        for f, x, y in fam_a]

fs.apply()
fig = plt.figure(figsize=(7.0, 2.7))
axs = [fig.add_axes(box) for box in ([0.075, 0.17, 0.235, 0.72],
                                     [0.395, 0.17, 0.235, 0.72],
                                     [0.815, 0.17, 0.18, 0.72])]


def draw_family(ax, fam, marks=(0.5, 0.2, 0.1, 0.05, 0.01), dx=1.12):
    ax.plot([q[1] for q in fam], [q[2] for q in fam], color=fs.ORANGE, lw=1.6, zorder=3)
    for f, x, y in fam:
        if any(abs(f - m) < 1e-9 for m in marks):
            ax.plot([x], [y], "o", ms=3, color=fs.ORANGE, mec="white", mew=0.5, zorder=4)
            ax.text(x * dx, y, f"{100 * f:g}%", fontsize=6, va="center", ha="left",
                    color=fs.INK_2)


ax = axs[0]
draw_family(ax, fam_t)
lab = {"bat CA1, 6 m": ("bat, 6 m", 0.8, 1.0, "right"),
       "bat CA1, 130 m": ("bat, 130 m", 1.3, 0.62, "left"),
       "bat CA1, 200 m": ("bat, 200 m", 0.85, 1.35, "left"),
       "rat CA1, 48 m": ("rat, 48 m", 0.85, 0.55, "left"),
       "rat CA3 dorsal, 18 m": ("CA3 dorsal", 0.85, 0.62, "right"),
       "rat CA3 intermediate": ("interm.", 0.8, 1.45, "right"),
       "rat CA3 ventral": ("ventral", 0.82, 0.62, "right")}
for name, d in out["tracks"].items():
    ax.plot([d["field_over_E"]], [d["fields_per_cell"]], "o", ms=4.2,
            color=REGION_COL[TRACKS[name][3]], mec="white", mew=0.6, zorder=5)
    s, fx, fy, ha = lab[name]
    ax.text(d["field_over_E"] * fx, d["fields_per_cell"] * fy, s, fontsize=6.5,
            ha=ha, va="center")
ax.text(0.33, 0.2, "codes with\n$w = E/4$", fontsize=6.5, ha="right", va="center",
        color=fs.INK_2)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(0.008, 1.6)
ax.set_ylim(0.025, 14)
ax.set_xticks([0.01, 0.1, 1])
ax.set_xticklabels(["0.01", "0.1", "1"])
ax.set_yticks([0.1, 1, 10])
ax.set_yticklabels(["0.1", "1", "10"])
ax.set_xlabel(r"field length $/\ E$")
ax.set_ylabel("fields per cell in the environment")
ax.set_title("tracks", loc="left", pad=3)
fs.panel_label(ax, "a", dx=-0.2, dy=1.06)

ax = axs[1]
draw_family(ax, fam_a, marks=(0.3, 0.1, 0.05, 0.01))
for area, d in out["arenas"].items():
    ax.plot([d["diameter_over_E"]], [d["fields_per_cell"]], "o", ms=4.2,
            color=fs.BLUE, mec="white", mew=0.6, zorder=5)
    left = float(area) != 8.2
    ax.text(d["diameter_over_E"] * (0.83 if left else 1.2), d["fields_per_cell"],
            f"{area} m$^2$", fontsize=6.5, ha="right" if left else "left", va="center")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(0.03, 2.0)
ax.set_ylim(0.025, 14)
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
        ("bat CA1, 6 m", out["tracks"]["bat CA1, 6 m"]["w_over_E"], fs.BLUE),
        ("rat CA1, 3.5 x 2.5 m arena", None, fs.BLUE),
        ("rat CA1, 0.5 to 18.6 m$^2$", (min(d["w_over_E"] for d in out["arenas"].values()),
                                         max(d["w_over_E"] for d in out["arenas"].values())), fs.BLUE),
        ("mouse CA1, 1.4 m track", None, fs.BLUE),
        ("rat CA3 dorsal, 18 m", out["tracks"]["rat CA3 dorsal, 18 m"]["w_over_E"], fs.INK),
        ("bat CA1, 130 and 200 m", (out["tracks"]["bat CA1, 200 m"]["w_over_E"],
                                    out["tracks"]["bat CA1, 130 m"]["w_over_E"]), fs.BLUE),
        ("rat CA1, 48 m", out["tracks"]["rat CA1, 48 m"]["w_over_E"], fs.BLUE)]
y = np.arange(len(rows))[::-1]
for yi, (name, implied, col) in zip(y, rows):
    if implied is not None:
        lo, hi = (implied, implied) if np.isscalar(implied) else implied
        if hi / lo > 1.08:
            ax.plot([lo, hi], [yi, yi], color=col, lw=3, solid_capstyle="butt")
        else:
            ax.plot([lo], [yi], "|", color=col, ms=7, mew=2.2)
    if name in MEASURED:
        m = np.sqrt(MEASURED[name][0] * MEASURED[name][1])
        ax.plot([m], [yi], "D", ms=3.8, color="white", mec=col, mew=0.9, zorder=5)
ax.axvline(RULE, color=fs.ORANGE, lw=1.0)
ax.text(RULE * 1.08, y[0] + 0.45, "$w = E/4$", fontsize=6.5, va="center", ha="left")
ax.plot([], [], "|", color=fs.INK_2, ms=7, mew=2.2, label="from fields")
ax.plot([], [], "D", ms=3.8, color="white", mec=fs.INK_2, mew=0.9, label="measured")
ax.legend(loc="upper left", fontsize=6.5, handletextpad=0.3, borderaxespad=0.0)
ax.set_yticks(y)
ax.set_yticklabels([r_[0] for r_ in rows], fontsize=6.5)
ax.set_xscale("log")
ax.set_xlim(0.006, 0.6)
ax.set_xticks([0.01, 0.1])
ax.set_xticklabels(["0.01", "0.1"])
ax.set_ylim(-0.7, len(rows) - 0.3)
ax.set_xlabel(r"half-width $w\ /\ E$")
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
fs.panel_label(ax, "c", dx=-1.0, dy=1.06)

fs.save(fig, "fig3r_recordings")
(fs.FIGDIR / "fig3r_numbers.json").write_text(json.dumps(out, indent=1))
print(json.dumps({"family_tracks": [(round(q["f"], 2), round(q["field_over_E"], 2), round(q["fields_per_cell"], 2)) for q in out["family_tracks"]],
                  "family_arenas": [(round(q["f"], 2), round(q["diameter_over_E"], 2), round(q["fields_per_cell"], 2)) for q in out["family_arenas"]]}))
for k in ("tracks", "arenas"):
    for name, d in out[k].items():
        print(name, {a: round(b, 3) for a, b in d.items()})
