"""Figure 3: the family of codes at a radius of half the environment, against
recorded field sizes and gaps.

Run from the repo root:
    python paper/embedding/fig3_recordings.py

Panels
  a  tracks: field length over the environment size E against the number of
     fields a cell has in the environment. The shaded region is every code
     with radius R = E / 2. Dots are recordings.
  b  the same for two-dimensional arenas, with field diameter
  c  for each recording, the radius the code would have given the recording's
     own length scale and threshold, as a share of E, for 10^3 to 10^6 units

Field size and gaps fix the length scale r and the threshold theta of a
recording without reference to the radius:
  - where Mainali et al. (2025) fitted a correlation length and a threshold to
    field sizes and gaps or counts, those are r and theta (their Fig. 4A)
  - Rich et al. (2014), 48 m track: mean field length 0.65 m and 0.074 fields
    per metre per cell
  - Kjelstrup et al. (2008), 18 m track (16.5 m analysed): mean field length,
    and the mean number of fields per running direction among cells with
    fields (1.5, 1.7, 1.6 from dorsal to ventral), converted to a rate per
    cell with a zero-truncated Poisson. The authors call the counts
    overestimates, and their field length may be each cell's largest field.
E is the longest distance in the environment: track length, or the diagonal
of a square arena of the stated area.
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
N_SET = [1024, 10 ** 4, 10 ** 5, 10 ** 6]
R0 = 16.0
_rho = {}


def rho(theta, n_units):
    """Radius over r for the thresholded code (equation Rthr)."""
    key = (round(float(theta), 4), int(n_units))
    if key not in _rho:
        _rho[key] = emb.radius_threshold(theta, int(n_units), R0)["R_over_r"]
    return _rho[key]


def from_track(length, rate):
    """Mean field length (m) and fields per metre per cell give r and theta:
    a cell is active on a share f = length * rate of the track."""
    theta = QINV(length * rate)
    return length / emb.field_length_1d(theta), theta


def rate_from_count_among_active(count, track):
    mu = optimize.brentq(lambda m: m / (1 - np.exp(-m)) - count, 1e-6, 50)
    return mu / track


# name: (r in m, theta, E in m, region)
TRACKS = {
    "bat CA1, 6 m": (1.0, 2.4, 6.0, "CA1"),
    "bat CA1, 130 m": (2.2, 1.2, 130.0, "CA1"),
    "bat CA1, 200 m": (2.4, 1.1, 200.0, "CA1"),
    "rat CA1, 48 m": (*from_track(0.65, 0.074), 48.0, "CA1"),
    "rat CA3 dorsal, 18 m": (*from_track(0.98, rate_from_count_among_active(1.5, 16.5)), 16.5, "CA3"),
    "rat CA3 intermediate": (*from_track(3.73, rate_from_count_among_active(1.7, 16.5)), 16.5, "CA3"),
    "rat CA3 ventral": (*from_track(5.52, rate_from_count_among_active(1.6, 16.5)), 16.5, "CA3"),
}
# rat CA1 in square arenas (Harland et al. 2021), Mainali et al. fits:
# area in m^2: (r, theta)
ARENAS = {0.5: (0.1, 2.2), 2.2: (0.2, 1.6), 8.2: (0.3, 1.2), 18.6: (0.4, 1.2)}
REGION_COL = {"CA3": fs.INK, "CA1": fs.BLUE}

out = {"tracks": {}, "arenas": {}}
for name, (r, th, E, _) in TRACKS.items():
    out["tracks"][name] = dict(
        r_m=float(r), theta=float(th), active_share=float(Q(th)), E_m=E,
        field_over_E=float(emb.field_length_1d(th) * r / E),
        fields_per_cell=float(E * np.exp(-th * th / 2) / (2 * np.pi * r)),
        radius_over_E={str(n): float(rho(th, n) * r / E) for n in N_SET})
for area, (r, th) in ARENAS.items():
    E = float(np.sqrt(2 * area))
    out["arenas"][str(area)] = dict(
        r_m=r, theta=th, active_share=float(Q(th)), E_m=E,
        diameter_over_E=float(emb.field_diameter(th) * r / E),
        fields_per_cell=float(emb.field_density(th) / r ** 2 * area),
        radius_over_E={str(n): float(rho(th, n) * r / E) for n in N_SET})

# The family with R = E / 2: r = E / (2 rho). On a track a cell has
# E * exp(-theta^2 / 2) / (2 pi r) = rho exp(-theta^2 / 2) / pi fields. In a
# square arena of diagonal E it has (E^2 / 2) * density = 2 rho^2 theta
# exp(-theta^2 / 2) / (2 pi)^1.5 fields.
F_TRACK = [0.5, 0.35, 0.2, 0.1, 0.05, 0.02]
F_ARENA = [0.2, 0.1, 0.05, 0.02]
fam_t, fam_a = {}, {}
for n in N_SET:
    fam_t[n] = [(f, emb.field_length_1d(QINV(f)) / (2 * rho(QINV(f), n)),
                 rho(QINV(f), n) * np.exp(-QINV(f) ** 2 / 2) / np.pi)
                for f in F_TRACK if not (n < 2000 and f < 0.05)]
    fam_a[n] = [(f, emb.field_diameter(QINV(f)) / (2 * rho(QINV(f), n)),
                 2 * rho(QINV(f), n) ** 2 * QINV(f) * np.exp(-QINV(f) ** 2 / 2)
                 / (2 * np.pi) ** 1.5)
                for f in F_ARENA if not (n < 2000 and f < 0.05)]
out["family_tracks"] = {str(n): [dict(f=f, field_over_E=x, fields_per_cell=y) for f, x, y in v]
                        for n, v in fam_t.items()}
out["family_arenas"] = {str(n): [dict(f=f, diameter_over_E=x, fields_per_cell=y) for f, x, y in v]
                        for n, v in fam_a.items()}

fs.apply()
fig = plt.figure(figsize=(7.0, 2.7))
axs = [fig.add_axes(box) for box in ([0.075, 0.17, 0.235, 0.72],
                                     [0.395, 0.17, 0.235, 0.72],
                                     [0.80, 0.17, 0.195, 0.72])]
ncols = fs.ramp(fs.ORANGE, len(N_SET), lo=0.7)
n_names = {1024: r"$10^3$", 10 ** 4: r"$10^4$", 10 ** 5: r"$10^5$", 10 ** 6: r"$10^6$"}


def draw_family(ax, fam):
    lo, hi = fam[N_SET[0]], fam[N_SET[-1]]
    ax.fill([q[1] for q in lo] + [q[1] for q in hi][::-1],
            [q[2] for q in lo] + [q[2] for q in hi][::-1],
            color=fs.ORANGE, alpha=0.12, lw=0, zorder=1)
    for (n, pts), c in zip(fam.items(), ncols):
        ax.plot([q[1] for q in pts], [q[2] for q in pts], color=c, lw=1.3,
                zorder=3, label=n_names[n])


# -- a: tracks ---------------------------------------------------------------
ax = axs[0]
draw_family(ax, fam_t)
lab = {"bat CA1, 6 m": ("bat, 6 m", 0.8, 1.0, "right"),
       "bat CA1, 130 m": ("bat, 130 m", 1.3, 0.62, "left"),
       "bat CA1, 200 m": ("bat, 200 m", 0.85, 1.35, "left"),
       "rat CA1, 48 m": ("rat, 48 m", 0.75, 0.6, "right"),
       "rat CA3 dorsal, 18 m": ("CA3 dorsal", 0.85, 0.62, "right"),
       "rat CA3 intermediate": ("interm.", 0.8, 1.45, "right"),
       "rat CA3 ventral": ("ventral", 1.25, 1.3, "left")}
for name, d in out["tracks"].items():
    col = REGION_COL[TRACKS[name][3]]
    ax.plot([d["field_over_E"]], [d["fields_per_cell"]], "o", ms=4.2, color=col,
            mec="white", mew=0.6, zorder=5)
    s, fx, fy, ha = lab[name]
    ax.text(d["field_over_E"] * fx, d["fields_per_cell"] * fy, s, fontsize=6.5,
            ha=ha, va="center")
ax.text(0.4, 0.03, "codes with $R = E/2$", fontsize=6.5, ha="center",
        va="bottom", color=fs.INK_2)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(0.008, 1.3)
ax.set_ylim(0.025, 14)
ax.set_xticks([0.01, 0.1, 1])
ax.set_xticklabels(["0.01", "0.1", "1"])
ax.set_yticks([0.1, 1, 10])
ax.set_yticklabels(["0.1", "1", "10"])
ax.set_xlabel(r"field length $/\ E$")
ax.set_ylabel("fields per cell in the environment")
ax.set_title("tracks", loc="left", pad=3)
fs.panel_label(ax, "a", dx=-0.2, dy=1.06)

# -- b: arenas ---------------------------------------------------------------
ax = axs[1]
draw_family(ax, fam_a)
for area, d in out["arenas"].items():
    ax.plot([d["diameter_over_E"]], [d["fields_per_cell"]], "o", ms=4.2,
            color=fs.BLUE, mec="white", mew=0.6, zorder=5)
    ax.text(d["diameter_over_E"] * 0.83, d["fields_per_cell"],
            f"{area} m$^2$", fontsize=6.5, ha="right", va="center")
ax.legend(loc="upper right", borderaxespad=0.2, fontsize=6.5, title="units N",
          title_fontsize=6.5, handlelength=1.2, labelspacing=0.25)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(0.03, 1.3)
ax.set_ylim(0.025, 14)
ax.set_xticks([0.1, 1])
ax.set_xticklabels(["0.1", "1"])
ax.set_yticks([0.1, 1, 10])
ax.set_yticklabels(["0.1", "1", "10"])
ax.set_xlabel(r"field diameter $/\ E$")
ax.set_ylabel("fields per cell in the environment")
ax.set_title("arenas, rat CA1", loc="left", pad=3)
fs.panel_label(ax, "b", dx=-0.2, dy=1.06)

# -- c: the radius each recording's own r and theta would give ----------------
ax = axs[2]
rows = ([("rat CA3 ventral", out["tracks"]["rat CA3 ventral"], fs.INK),
         ("rat CA3 intermediate", out["tracks"]["rat CA3 intermediate"], fs.INK),
         ("bat CA1, 6 m", out["tracks"]["bat CA1, 6 m"], fs.BLUE)]
        + [(f"rat CA1, {a} m$^2$", d, fs.BLUE) for a, d in out["arenas"].items()]
        + [("rat CA3 dorsal, 18 m", out["tracks"]["rat CA3 dorsal, 18 m"], fs.INK),
           ("bat CA1, 130 m", out["tracks"]["bat CA1, 130 m"], fs.BLUE),
           ("bat CA1, 200 m", out["tracks"]["bat CA1, 200 m"], fs.BLUE),
           ("rat CA1, 48 m", out["tracks"]["rat CA1, 48 m"], fs.BLUE)])
y = np.arange(len(rows))[::-1]
for yi, (name, d, col) in zip(y, rows):
    vals = [d["radius_over_E"][str(n)] for n in N_SET]
    pos = [v for v in vals if v > 0]
    ax.plot([min(pos), max(pos)], [yi, yi], color=col, lw=3, solid_capstyle="butt")
    if vals[0] == 0:                      # no radius at 10^3 units
        ax.plot([min(pos)], [yi], "<", ms=3.5, color=col)
ax.axvline(0.5, color=fs.ORANGE, lw=1.0)
ax.text(0.53, y[0] + 0.35, "$R = E/2$", fontsize=6.5, color=fs.INK, va="center",
        ha="left")
ax.set_yticks(y)
ax.set_yticklabels([r_[0] for r_ in rows], fontsize=6.5)
ax.set_xscale("log")
ax.set_xlim(0.008, 1.3)
ax.set_xticks([0.01, 0.1, 1])
ax.set_xticklabels(["0.01", "0.1", "1"])
ax.set_ylim(-0.7, len(rows) - 0.3)
ax.set_xlabel(r"radius the code would have $/\ E$")
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
fs.panel_label(ax, "c", dx=-0.75, dy=1.06)

fs.save(fig, "fig3_recordings")
(fs.FIGDIR / "fig3_numbers.json").write_text(json.dumps(out, indent=1))
for k in ("tracks", "arenas"):
    for name, d in out[k].items():
        print(name, {a: (round(b, 3) if isinstance(b, float) else
                         {n: round(v, 3) for n, v in b.items()} if isinstance(b, dict) else b)
                     for a, b in d.items()})
